// the setup part of the Cpu backend, the math is not written yet

use crate::model::design::backend::backend::Backend;
use crate::model::design::backend::cpu::Cpu;
use crate::model::gguf::gguf_layout::GGMLType::*;

#[test]
fn cpu_makes_buffers() {
    let mut cpu = Cpu;
    assert_eq!(cpu.buffer(4), [0.0; 4]);
    let freqs = cpu.upload(&[1.0, 0.5]);
    assert_eq!(Cpu::view(&freqs), [1.0, 0.5]);
    assert!(cpu.finish().is_ok());
}

#[test]
fn cpu_reads_the_types_it_has_math_for() {
    let cpu = Cpu;
    for tensor_type in [GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0] {
        assert!(cpu.supports(tensor_type), "{tensor_type:?}");
    }
    for tensor_type in [GGML_TYPE_F16, GGML_TYPE_Q4_1, GGML_TYPE_Q6_K] {
        assert!(!cpu.supports(tensor_type), "{tensor_type:?}");
    }
}

// shows where the work is left: this test changes when add is written
#[test]
#[should_panic(expected = "not yet implemented: add")]
fn cpu_math_is_still_to_write() {
    let mut cpu = Cpu;
    let (mut x, y) = (cpu.buffer(2), cpu.buffer(2));
    cpu.add(&mut x, &y);
}
