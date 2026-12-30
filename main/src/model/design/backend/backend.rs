// the only place that knows the device: the parts call these, a backend runs them
// Cpu runs each one right away, Metal will add one kernel per call to a command buffer

use crate::error::ModelError;
use crate::model::design::layout::tensor::Tensor;
use crate::model::gguf::gguf_layout::GGMLType;

// which numbers of a head are turned together by rope
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RopeStyle {
    Interleaved,    // (0, 1), (2, 3), ...                 Llama, Mistral
    Halves,         // (0, half), (1, half + 1), ...       Qwen
}

pub trait Backend {
    // memory that changes on every token: activations, the KV cache
    // Cpu: Vec<f32>, Metal: a buffer in GPU memory
    type Buffer;
    // a weight from the file, read but never written
    // Cpu: the Tensor itself, Metal: the wrapped mmap and the offset of the tensor
    type Weights;

    /* ------------------------------ setup, while loading ------------------------------ */

    // the number types this backend can read, load refuses every other one
    fn supports(&self, tensor_type: GGMLType) -> bool;
    // len numbers, all 0
    fn buffer(&mut self, len: usize) -> Self::Buffer;
    // a buffer with these numbers in it, for things calculated once like the rope frequencies
    fn upload(&mut self, data: &[f32]) -> Self::Buffer;
    // makes a tensor usable for the math below, without copying its bytes
    fn weights(&mut self, tensor: Tensor) -> Self::Weights;
    // the numbers of a buffer, for the logits. CPU and GPU share memory, so no copy
    fn view(buffer: &Self::Buffer) -> &[f32];

    /* ------------------------------ the math, one kernel each ------------------------------ */

    // out = row `row` of the table, unpacked to f32 (the embedding of one token)
    fn get_row(&mut self, out: &mut Self::Buffer, table: &Self::Weights, row: usize);

    // out[out_at..out_at + rows] = w * x
    // out_at is 0, except when k and v are written straight into row pos of the KV cache
    fn matmul(&mut self, out: &mut Self::Buffer, out_at: usize, x: &Self::Buffer, w: &Self::Weights);

    // out = x / rms(x) * weight, weight is always F32
    fn rms_norm(&mut self, out: &mut Self::Buffer, x: &Self::Buffer, weight: &Self::Weights, eps: f32);

    // turns x[at..at + len] for the token at pos, head by head
    // freqs has head_dim / 2 numbers: how fast each pair turns
    fn rope(&mut self, x: &mut Self::Buffer, at: usize, len: usize, pos: usize, freqs: &Self::Buffer, style: RopeStyle);

    // every query head looks at the tokens 0..=pos and mixes their values
    //   q:      n_heads * head_dim          keys, values: seq_len * n_kv_heads * head_dim
    //   scores: n_heads * seq_len           out:          n_heads * head_dim
    fn attention(
        &mut self,
        out: &mut Self::Buffer,
        scores: &mut Self::Buffer,
        q: &Self::Buffer,
        keys: &Self::Buffer,
        values: &Self::Buffer,
        pos: usize,
        n_kv_heads: usize,
        head_dim: usize,
    );

    // a = silu(a) * b, the gate of the feed-forward
    fn silu_mul(&mut self, a: &mut Self::Buffer, b: &Self::Buffer);

    // x += y, the residual connection
    fn add(&mut self, x: &mut Self::Buffer, y: &Self::Buffer);

    // the end of one forward pass
    // Cpu: everything already ran. Metal: submit the command buffer and wait for it, once per pass
    fn finish(&mut self) -> Result<(), ModelError>;
}
