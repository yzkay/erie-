// rope frequencies, and loading Attention, FeedForward and Block

use super::tiny_gguf::{TinyGguf, F32, Q8_0};
use crate::model::design::backend::backend::{Backend, RopeStyle};
use crate::model::design::backend::cpu::Cpu;
use crate::model::design::layout::attention::{load_rope_freqs, rope_freqs, Attention};
use crate::model::design::layout::block::Block;
use crate::model::design::layout::config::Config;
use crate::model::design::layout::ffn::FeedForward;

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
