// Linear, RmsNorm, Embedding, rope frequencies, and loading Attention, FeedForward and Block

use super::tiny_gguf::{TinyGguf, F32, Q4_1, Q8_0};
use crate::model::design::backend::backend::{Backend, RopeStyle};
use crate::model::design::backend::cpu::Cpu;
use crate::model::design::layout::attention::{load_rope_freqs, rope_freqs, Attention};
use crate::model::design::layout::block::{Block, Embedding, Linear, RmsNorm};
use crate::model::design::layout::config::Config;
use crate::model::design::layout::ffn::FeedForward;

/* ------------------------------ the small parts ------------------------------ */

#[test]
fn correct_tensors_load() {
    let layout = TinyGguf::llama().parse("basic-ok").unwrap();
    let mut cpu = Cpu;
    assert!(Linear::load(&mut cpu, &layout, "blk.0.attn_q.weight", 64, 64).is_ok());
    assert!(Linear::load(&mut cpu, &layout, "blk.0.attn_k.weight", 64, 32).is_ok());
    assert!(Linear::load(&mut cpu, &layout, "blk.0.ffn_down.weight", 128, 64).is_ok());
    assert!(RmsNorm::load(&mut cpu, &layout, "blk.0.attn_norm.weight", 64, 1e-5).is_ok());
    assert!(Embedding::load(&mut cpu, &layout, "token_embd.weight", 64, 32).is_ok());
}

#[test]
fn wrong_tensors_are_refused() {
    let file = TinyGguf::llama()
        .tensor("blk.0.attn_q.weight", &[64, 64], Q4_1)
        .tensor("blk.0.attn_norm.weight", &[64], Q8_0)
        .tensor("output_norm.weight", &[32], F32);
    let layout = file.parse("basic-wrong").unwrap();
    let mut cpu = Cpu;

    let error = |result: Result<(), String>| result.unwrap_err();
    let linear = |cpu: &mut Cpu, name: &str, input, output| {
        Linear::load(cpu, &layout, name, input, output).map(|_| ()).map_err(|e| e.to_string())
    };
    let norm = |cpu: &mut Cpu, name: &str, size| {
        RmsNorm::load(cpu, &layout, name, size, 1e-5).map(|_| ()).map_err(|e| e.to_string())
    };

    // the shape the model expects is not the one in the file
    assert!(error(linear(&mut cpu, "blk.0.attn_k.weight", 64, 64)).contains("has 32 rows of 64, expected 64 rows of 64"));
    assert!(error(norm(&mut cpu, "output_norm.weight", 64)).contains("has 1 rows of 32"));
    // a type the backend can't read
    assert!(error(linear(&mut cpu, "blk.0.attn_q.weight", 64, 64)).contains("GGML_TYPE_Q4_1, lmt can't read that yet"));
    // a norm that is not F32
    assert!(error(norm(&mut cpu, "blk.0.attn_norm.weight", 64)).contains("a norm has to be F32"));
    // not in the file
    assert!(error(linear(&mut cpu, "blk.9.attn_q.weight", 64, 64)).contains("no tensor called blk.9.attn_q.weight"));
}

// forward is wired to the right backend call, which is still todo!()
#[test]
#[should_panic(expected = "not yet implemented: matmul")]
fn linear_calls_matmul() {
    let layout = TinyGguf::llama().parse("basic-linear").unwrap();
    let mut cpu = Cpu;
    let linear = Linear::load(&mut cpu, &layout, "blk.0.attn_q.weight", 64, 64).unwrap();
    let (x, mut out) = (cpu.buffer(64), cpu.buffer(64));
    linear.forward(&mut cpu, &x, &mut out);
}

#[test]
#[should_panic(expected = "not yet implemented: rms_norm")]
fn rms_norm_calls_rms_norm() {
    let layout = TinyGguf::llama().parse("basic-norm").unwrap();
    let mut cpu = Cpu;
    let norm = RmsNorm::load(&mut cpu, &layout, "output_norm.weight", 64, 1e-5).unwrap();
    let (x, mut out) = (cpu.buffer(64), cpu.buffer(64));
    norm.forward(&mut cpu, &x, &mut out);
}

#[test]
#[should_panic(expected = "not yet implemented: get_row")]
fn embedding_calls_get_row() {
    let layout = TinyGguf::llama().parse("basic-embedding").unwrap();
    let mut cpu = Cpu;
    let embedding = Embedding::load(&mut cpu, &layout, "token_embd.weight", 64, 32).unwrap();
    let mut out = cpu.buffer(64);
    embedding.forward(&mut cpu, 5, &mut out);
}

/* ------------------------------ attention, ffn, block ------------------------------ */

#[test]
fn rope_frequencies() {
    // head_dim 4: 1 / 10000^0 and 1 / 10000^(2/4)
    assert_eq!(rope_freqs(4, 10000.0, None), [1.0, 0.01]);
    assert_eq!(rope_freqs(4, 10000.0, Some(&[1.0, 2.0])), [1.0, 0.005]);
    assert_eq!(rope_freqs(48, 10000.0, None).len(), 24);
}

#[test]
fn rope_factors_from_the_file() {
    // no rope_freqs.weight: plain frequencies
    let layout = TinyGguf::llama().parse("rope-plain").unwrap();
    let c = Config::from_gguf(&layout).unwrap();
    assert_eq!(load_rope_freqs(&layout, &c).unwrap(), rope_freqs(16, 10000.0, None));

    // there, with head_dim / 2 = 8 numbers (all 0 in the tiny file, so the result is infinite)
    let layout = TinyGguf::llama().tensor("rope_freqs.weight", &[8], F32).parse("rope-factors").unwrap();
    assert!(load_rope_freqs(&layout, &c).unwrap().iter().all(|f| f.is_infinite()));

    // wrong length or type
    for (i, (size, type_id)) in [(4, F32), (32, Q8_0)].into_iter().enumerate() {
        let layout = TinyGguf::llama().tensor("rope_freqs.weight", &[size], type_id)
            .parse(&format!("rope-bad-{i}")).unwrap();
        let error = load_rope_freqs(&layout, &c).unwrap_err().to_string();
        assert!(error.contains("has to be 8 F32 numbers"), "{error}");
    }
}

#[test]
fn every_layer_loads() {
    let layout = TinyGguf::llama().parse("block-ok").unwrap();
    let c = Config::from_gguf(&layout).unwrap();
    let freqs = load_rope_freqs(&layout, &c).unwrap();
    let mut cpu = Cpu;
    for i in 0..c.n_layers {
        assert!(Block::load(&mut cpu, &layout, &c, i, &freqs, RopeStyle::Interleaved).is_ok(), "layer {i}");
    }
    // there is no layer 2
    let error = Block::load(&mut cpu, &layout, &c, 2, &freqs, RopeStyle::Interleaved).err().unwrap();
    assert!(error.to_string().contains("blk.2.attn_norm.weight"));
}

#[test]
fn a_missing_tensor_names_itself() {
    let layout = TinyGguf::llama().without_tensor("blk.1.ffn_up.weight").parse("block-missing").unwrap();
    let c = Config::from_gguf(&layout).unwrap();
    let mut cpu = Cpu;
    let error = Block::load(&mut cpu, &layout, &c, 1, &[], RopeStyle::Interleaved).err().unwrap().to_string();
    assert!(error.contains("no tensor called blk.1.ffn_up.weight"), "{error}");
}

// forward is wired: the first backend call of each part is the expected one
#[test]
#[should_panic(expected = "not yet implemented: matmul")]
fn attention_starts_with_matmul() {
    let layout = TinyGguf::llama().parse("attention-forward").unwrap();
    let c = Config::from_gguf(&layout).unwrap();
    let mut cpu = Cpu;
    let mut attention = Attention::load(&mut cpu, &layout, &c, 0, &[0.0; 8], RopeStyle::Interleaved).unwrap();
    let (xb, mut xb2) = (cpu.buffer(64), cpu.buffer(64));
    attention.forward(&mut cpu, &xb, &mut xb2, 0);
}

#[test]
#[should_panic(expected = "not yet implemented: matmul")]
fn ffn_starts_with_matmul() {
    let layout = TinyGguf::llama().parse("ffn-forward").unwrap();
    let c = Config::from_gguf(&layout).unwrap();
    let mut cpu = Cpu;
    let mut ffn = FeedForward::load(&mut cpu, &layout, &c, 0).unwrap();
    let (xb, mut xb2) = (cpu.buffer(64), cpu.buffer(64));
    ffn.forward(&mut cpu, &xb, &mut xb2);
}

#[test]
#[should_panic(expected = "not yet implemented: rms_norm")]
fn block_starts_with_the_norm() {
    let layout = TinyGguf::llama().parse("block-forward").unwrap();
    let c = Config::from_gguf(&layout).unwrap();
    let mut cpu = Cpu;
    let mut block = Block::load(&mut cpu, &layout, &c, 0, &[0.0; 8], RopeStyle::Interleaved).unwrap();
    let (mut x, mut xb, mut xb2) = (cpu.buffer(64), cpu.buffer(64), cpu.buffer(64));
    block.forward(&mut cpu, &mut x, &mut xb, &mut xb2, 0);
}
