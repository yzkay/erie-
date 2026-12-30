// the CPU backend: memory is a Vec<f32>, weights are read straight from the mmap
// every function says the shapes that go in and come out, and the PyTorch call it does the same as
// all buffers are flat: a shape like [n_heads, head_dim] means head h starts at h * head_dim
// the inner loops of matmul, attention and rms_norm are in simd.rs

use crate::error::ModelError;
use crate::model::design::backend::backend::{Backend, RopeStyle};
use crate::model::design::backend::simd::{self, dot};
use crate::model::design::layout::tensor::Tensor;
use crate::model::gguf::gguf_layout::GGMLType::{self, *};

pub struct Cpu;

impl Backend for Cpu {
    type Buffer = Vec<f32>;
    type Weights = Tensor;

    fn supports(&self, tensor_type: GGMLType) -> bool {
        matches!(tensor_type, GGML_TYPE_F32 | GGML_TYPE_Q4_0 | GGML_TYPE_Q4_1 | GGML_TYPE_Q8_0 | GGML_TYPE_Q6_K)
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
    // 
    fn view(buffer: &Vec<f32>) -> &[f32] {
        buffer
    }

    // table: [output_size, input_size]  (vocab_size rows of dim)
    // out:   [input_size]               the row, as f32
    // PyTorch: out = F.embedding(torch.tensor(row), table), or table[row]
    fn get_row(&mut self, out: &mut Vec<f32>, table: &Tensor, row: usize) {
        assert!(row < table.output_size, "row {row} of a table with {} rows", table.output_size);
        let n = table.input_size;
        let bytes = row_bytes(table, row);
        let out = &mut out[..n];
        match table.tensor_type {
            GGML_TYPE_F32 => out.copy_from_slice(bytemuck::cast_slice(bytes)),
            GGML_TYPE_Q4_0 => {
                for (block, out) in bytes.chunks_exact(Q4_0_BYTES).zip(out.chunks_exact_mut(BLOCK)) {
                    out.copy_from_slice(&q4_0_block(block));
                }
            }
            GGML_TYPE_Q8_0 => {
                for (block, out) in bytes.chunks_exact(Q8_0_BYTES).zip(out.chunks_exact_mut(BLOCK)) {
                    out.copy_from_slice(&q8_0_block(block));
                }
            }
            GGML_TYPE_Q4_1 => {
                for (block, out) in bytes.chunks_exact(Q4_1_BYTES).zip(out.chunks_exact_mut(BLOCK)) {
                    out.copy_from_slice(&q4_1_block(block));
                }
            }
            GGML_TYPE_Q6_K => {
                for (block, out) in bytes.chunks_exact(Q6_K_BYTES).zip(out.chunks_exact_mut(SUPER_BLOCK)) {
                    out.copy_from_slice(&q6_k_block(block));
                }
            }
            other => panic!("get_row can't read {other:?}, load should have refused it"),
        }
    }

    // x:   [input_size]
    // w:   [output_size, input_size]     one row per number that comes out
    // out: out[out_at..out_at + output_size] is written, the rest stays as it was
    // PyTorch: out[out_at:out_at + rows] = F.linear(x, w), which is w @ x (x @ w.T for a batch)
    fn matmul(&mut self, out: &mut Vec<f32>, out_at: usize, x: &Vec<f32>, w: &Tensor) {
        let x = &x[..w.input_size];
        let out = &mut out[out_at..out_at + w.output_size];
        for (row, o) in out.iter_mut().enumerate() {
            *o = dot_row(w, row, x);
        }
    }

    // x, out: [n]          weight: [n], F32
    // out = x / sqrt(mean(x^2) + eps) * weight
    // PyTorch: out = F.rms_norm(x, (n,), weight, eps)
    fn rms_norm(&mut self, out: &mut Vec<f32>, x: &Vec<f32>, weight: &Tensor, eps: f32) {
        let weight = weight.as_f32();
        let n = weight.len();
        let x = &x[..n];
        let mean_square = dot(x, x) / n as f32;
        let scale = 1.0 / (mean_square + eps).sqrt();
        for ((o, &v), &w) in out[..n].iter_mut().zip(x).zip(weight) {
            *o = v * scale * w;
        }
    }

    // x[at..at + len]: [len / head_dim, head_dim], the heads of one token, turned in place
    // freqs:           [head_dim / 2], how fast each pair turns
    // pair j of every head turns by the angle pos * freqs[j]:
    //   a' = a * cos - b * sin
    //   b' = a * sin + b * cos
    // which numbers make pair j:
    //   Interleaved: (2j, 2j + 1)          PyTorch: Meta's llama apply_rotary_emb, torch.view_as_complex(x.reshape(-1, 2)) * e^(i * angle)
    //   Halves:      (j, j + head_dim/2)   PyTorch: Hugging Face apply_rotary_pos_emb, x * cos + rotate_half(x) * sin
    fn rope(&mut self, x: &mut Vec<f32>, at: usize, len: usize, pos: usize, freqs: &Vec<f32>, style: RopeStyle) {
        let half = freqs.len();
        let head_dim = 2 * half;
        assert_eq!(len % head_dim, 0, "rope of {len} numbers, heads of {head_dim}");
        for head in x[at..at + len].chunks_exact_mut(head_dim) {
            for (j, &freq) in freqs.iter().enumerate() {
                let (sin, cos) = (pos as f32 * freq).sin_cos();
                let (i0, i1) = match style {
                    RopeStyle::Interleaved => (2 * j, 2 * j + 1),
                    RopeStyle::Halves => (j, j + half),
                };
                let (a, b) = (head[i0], head[i1]);
                head[i0] = a * cos - b * sin;
                head[i1] = a * sin + b * cos;
            }
        }
    }

    // q:      [n_heads, head_dim]                      the query of the token at pos
    // keys:   [seq_len, n_kv_heads, head_dim]          the cache, only rows 0..=pos are read
    // values: [seq_len, n_kv_heads, head_dim]
    // scores: [n_heads, seq_len]                       scratch, row h holds the weights of head h
    // out:    [n_heads, head_dim]
    // query head h reads kv head h / (n_heads / n_kv_heads), the way repeat_interleave copies them
    // for each head:
    //   scores = softmax(q . k_t / sqrt(head_dim))  over t in 0..=pos
    //   out    = sum of scores[t] * v_t
    // PyTorch: F.scaled_dot_product_attention(q, k[:pos+1], v[:pos+1], enable_gqa=True)
    //   the tokens after pos are not there yet, so the causal mask is just stopping at pos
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
        let n_heads = q.len() / head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let seq_len = keys.len() / kv_dim;
        assert!(pos < seq_len, "pos {pos} is past the cache of {seq_len} tokens");
        // how many query heads share one kv head
        let group = n_heads / n_kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();

        for h in 0..n_heads {
            let q_h = &q[h * head_dim..(h + 1) * head_dim];
            let kv_at = (h / group) * head_dim;
            let scores_h = &mut scores[h * seq_len..h * seq_len + pos + 1];

            // how well the query fits each key
            for (t, score) in scores_h.iter_mut().enumerate() {
                let k_t = &keys[t * kv_dim + kv_at..][..head_dim];
                *score = dot(q_h, k_t) * scale;
            }
            softmax(scores_h);

            // the values, mixed by the scores
            let out_h = &mut out[h * head_dim..(h + 1) * head_dim];
            out_h.fill(0.0);
            for (t, &score) in scores_h.iter().enumerate() {
                let v_t = &values[t * kv_dim + kv_at..][..head_dim];
                for (o, &v) in out_h.iter_mut().zip(v_t) {
                    *o += score * v;
                }
            }
        }
    }

    // a, b: [hidden_dim], a is overwritten
    // a = silu(a) * b, silu(x) = x * sigmoid(x) = x / (1 + e^-x)
    // PyTorch: a = F.silu(a) * b
    fn silu_mul(&mut self, a: &mut Vec<f32>, b: &Vec<f32>) {
        for (a, &b) in a.iter_mut().zip(b) {
            *a = *a / (1.0 + (-*a).exp()) * b;
        }
    }

    // x, y: [dim], x is overwritten
    // PyTorch: x.add_(y), or x += y
    fn add(&mut self, x: &mut Vec<f32>, y: &Vec<f32>) {
        for (x, &y) in x.iter_mut().zip(y) {
            *x += y;
        }
    }

    fn finish(&mut self) -> Result<(), ModelError> {
        Ok(())
    }
}

/* ------------------------------ helpers ------------------------------ */

// Q4_0 and Q8_0 keep 32 numbers per block
const BLOCK: usize = 32;
// Q4_0 block: scale (f16, 2 bytes), then 16 bytes with two 4 bit numbers each
const Q4_0_BYTES: usize = 2 + BLOCK / 2;
// Q8_0 block: scale (f16, 2 bytes), then 32 i8
const Q8_0_BYTES: usize = 2 + BLOCK;
// Q4_1 block: scale (f16), minimum (f16), then 16 bytes with two 4 bit numbers each
const Q4_1_BYTES: usize = 2 + 2 + BLOCK / 2;
// the K types keep 256 numbers per block (a "super block" of 16 groups of 16)
const SUPER_BLOCK: usize = 256;
// Q6_K block: 128 bytes of low 4 bits, 64 bytes of high 2 bits, 16 i8 scales, then the scale d (f16)
const Q6_K_BYTES: usize = SUPER_BLOCK / 2 + SUPER_BLOCK / 4 + SUPER_BLOCK / 16 + 2;

// the bytes of one row of w
fn row_bytes(w: &Tensor, row: usize) -> &[u8] {
    let n = w.input_size;
    // (numbers per block, bytes per block)
    let (block, block_bytes) = match w.tensor_type {
        GGML_TYPE_F32 => (1, 4),
        GGML_TYPE_Q4_0 => (BLOCK, Q4_0_BYTES),
        GGML_TYPE_Q4_1 => (BLOCK, Q4_1_BYTES),
        GGML_TYPE_Q8_0 => (BLOCK, Q8_0_BYTES),
        GGML_TYPE_Q6_K => (SUPER_BLOCK, Q6_K_BYTES),
        other => panic!("the Cpu backend can't read {other:?}, load should have refused it"),
    };
    assert_eq!(n % block, 0, "rows of {n} numbers don't split into blocks of {block}");
    let size = n / block * block_bytes;
    &w.bytes()[row * size..(row + 1) * size]
}

// row `row` of w . x
fn dot_row(w: &Tensor, row: usize, x: &[f32]) -> f32 {
    let bytes = row_bytes(w, row);
    match w.tensor_type {
        GGML_TYPE_F32 => dot(bytemuck::cast_slice(bytes), x),
        GGML_TYPE_Q4_0 => simd::dot_q4_0(bytes, x),
        GGML_TYPE_Q8_0 => simd::dot_q8_0(bytes, x),
        // no SIMD loop for these yet: unpack a block, then dot it with its piece of x
        GGML_TYPE_Q4_1 => bytes.chunks_exact(Q4_1_BYTES).zip(x.chunks_exact(BLOCK))
            .map(|(block, x)| dot(&q4_1_block(block), x))
            .sum(),
        GGML_TYPE_Q6_K => bytes.chunks_exact(Q6_K_BYTES).zip(x.chunks_exact(SUPER_BLOCK))
            .map(|(block, x)| dot(&q6_k_block(block), x))
            .sum(),
        other => panic!("matmul can't read {other:?}, load should have refused it"),
    }
}

// x = e^(x - max) / sum, the max is taken away first so e^x can't overflow
// PyTorch: torch.softmax(x, dim=-1)
pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

// the 32 numbers of a Q4_0 block
// byte j holds number j in its low 4 bits and number j + 16 in its high 4 bits,
// each one is 0..=15 and stands for (n - 8) * scale
pub fn q4_0_block(block: &[u8]) -> [f32; BLOCK] {
    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let mut out = [0.0; BLOCK];
    for (j, &byte) in block[2..Q4_0_BYTES].iter().enumerate() {
        out[j] = ((byte & 0x0F) as i32 - 8) as f32 * scale;
        out[j + BLOCK / 2] = ((byte >> 4) as i32 - 8) as f32 * scale;
    }
    out
}

// the 32 numbers of a Q8_0 block: each i8 times the scale
pub fn q8_0_block(block: &[u8]) -> [f32; BLOCK] {
    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let mut out = [0.0; BLOCK];
    for (o, &byte) in out.iter_mut().zip(&block[2..Q8_0_BYTES]) {
        *o = byte as i8 as f32 * scale;
    }
    out
}

// the 32 numbers of a Q4_1 block
// like Q4_0, but the 4 bit number n stands for n * scale + min (no - 8)
// from dequantize_row_q4_1 in llama.cpp's ggml-quants.c
pub fn q4_1_block(block: &[u8]) -> [f32; BLOCK] {
    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let min = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let mut out = [0.0; BLOCK];
    for (j, &byte) in block[4..Q4_1_BYTES].iter().enumerate() {
        out[j] = (byte & 0x0F) as f32 * scale + min;
        out[j + BLOCK / 2] = (byte >> 4) as f32 * scale + min;
    }
    out
}

// the 256 numbers of a Q6_K block
// each number has 6 bits: the low 4 are in ql, the high 2 in qh. 0..=63 stands for (q - 32)
// every group of 16 numbers has its own i8 scale, and all of them are times d
// the bits are spread out: the 256 numbers are two halves of 128, and in each half byte l of ql and qh
// hold a piece of the numbers l, l + 32, l + 64 and l + 96
// from dequantize_row_q6_K in llama.cpp's ggml-quants.c
pub fn q6_k_block(block: &[u8]) -> [f32; SUPER_BLOCK] {
    let (ql, rest) = block.split_at(SUPER_BLOCK / 2);
    let (qh, rest) = rest.split_at(SUPER_BLOCK / 4);
    let (scales, d) = rest.split_at(SUPER_BLOCK / 16);
    let d = f16_to_f32(u16::from_le_bytes([d[0], d[1]]));
    let mut out = [0.0; SUPER_BLOCK];
    for half in 0..2 {
        // this half's 64 bytes of ql, 32 of qh, 8 scales and 128 numbers
        let ql = &ql[half * 64..];
        let qh = &qh[half * 32..];
        let scales = &scales[half * 8..];
        let out = &mut out[half * 128..];
        for l in 0..32 {
            let group = l / 16;
            let q1 = (ql[l] & 0xF) | ((qh[l] & 3) << 4);
            let q2 = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
            let q3 = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            let q4 = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
            for (k, q) in [q1, q2, q3, q4].into_iter().enumerate() {
                let scale = d * scales[group + 2 * k] as i8 as f32;
                out[l + 32 * k] = scale * (q as i32 - 32) as f32;
            }
        }
    }
    out
}

// half precision to f32, done by hand because Rust has no stable f16 yet
// f16: 1 sign bit, 5 exponent bits (bias 15), 10 fraction bits
// f32: 1 sign bit, 8 exponent bits (bias 127), 23 fraction bits
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exponent = ((h >> 10) & 0x1F) as u32;
    let fraction = (h & 0x3FF) as u32;
    let bits = match exponent {
        // 0 and the very small numbers (subnormal): fraction * 2^-24
        0 => {
            let value = fraction as f32 / (1 << 24) as f32;
            return if sign == 0 { value } else { -value };
        }
        // infinity and NaN
        0x1F => sign | 0x7F80_0000 | (fraction << 13),
        // a normal number: move the exponent to the f32 bias, widen the fraction
        _ => sign | ((exponent + 127 - 15) << 23) | (fraction << 13),
    };
    f32::from_bits(bits)
}
