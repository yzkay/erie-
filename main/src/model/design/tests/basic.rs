// the load checks of Linear, RmsNorm and Embedding

use super::tiny_gguf::{TinyGguf, F32, Q4_1, Q8_0};
use crate::model::design::backend::backend::Backend;
use crate::model::design::backend::cpu::Cpu;
use crate::model::design::layout::basic::{Embedding, Linear, RmsNorm};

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
