// the CPU backend: memory is a Vec<f32>, weights are read straight from the mmap
// the math is still to write

use crate::error::ModelError;
use crate::model::design::backend::backend::{Backend, RopeStyle};
use crate::model::design::layout::tensor::Tensor;
use crate::model::gguf::gguf_layout::GGMLType::{self, *};

pub struct Cpu;

// the math methods don't use their arguments until they are written
#[allow(unused_variables)]
impl Backend for Cpu {
    type Buffer = Vec<f32>;
    type Weights = Tensor;

    fn supports(&self, tensor_type: GGMLType) -> bool {
        matches!(tensor_type, GGML_TYPE_F32 | GGML_TYPE_Q4_0 | GGML_TYPE_Q8_0)
    }

    fn buffer(&mut self, len: usize) -> Vec<f32> {
        vec![0.0; len]
    }

    fn upload(&mut self, data: &[f32]) -> Vec<f32> {
        data.to_vec()
    }

    // the Tensor already points into the mmap, nothing to do
    fn weights(&mut self, tensor: Tensor) -> Tensor {
        tensor
    }

    fn view(buffer: &Vec<f32>) -> &[f32] {
        buffer
    }

    fn get_row(&mut self, out: &mut Vec<f32>, table: &Tensor, row: usize) {
        todo!("get_row")
    }

    fn matmul(&mut self, out: &mut Vec<f32>, out_at: usize, x: &Vec<f32>, w: &Tensor) {
        todo!("matmul")
    }

    fn rms_norm(&mut self, out: &mut Vec<f32>, x: &Vec<f32>, weight: &Tensor, eps: f32) {
        todo!("rms_norm")
    }

    fn rope(&mut self, x: &mut Vec<f32>, at: usize, len: usize, pos: usize, freqs: &Vec<f32>, style: RopeStyle) {
        todo!("rope")
    }

    fn attention(
        &mut self,
        out: &mut Vec<f32>,
        scores: &mut Vec<f32>,
        q: &Vec<f32>,
        keys: &Vec<f32>,
        values: &Vec<f32>,
        pos: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) {
        todo!("attention")
    }

    fn silu_mul(&mut self, a: &mut Vec<f32>, b: &Vec<f32>) {
        todo!("silu_mul")
    }

    fn add(&mut self, x: &mut Vec<f32>, y: &Vec<f32>) {
        todo!("add")
    }

    fn finish(&mut self) -> Result<(), ModelError> {
        Ok(())
    }
}
