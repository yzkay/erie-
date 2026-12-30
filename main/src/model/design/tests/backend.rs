// the Cpu backend: setup, every math function next to what PyTorch gives for the same input,
// and the SIMD loops next to the scalar ones
// the expected numbers were made with torch 2.16, the line above each one says how

use std::sync::Arc;
use memmap2::MmapMut;
use crate::model::design::backend::backend::{Backend, RopeStyle};
use crate::model::design::backend::cpu::{f16_to_f32, softmax, Cpu};
use crate::model::design::backend::simd::{self, scalar};
use crate::model::design::layout::tensor::Tensor;
use crate::model::gguf::gguf_layout::GGMLType::{self, *};

/* ------------------------------ helpers ------------------------------ */

// a tensor with these bytes, in memory instead of a file
fn tensor(bytes: &[u8], tensor_type: GGMLType, input_size: usize, output_size: usize) -> Tensor {
    let mut map = MmapMut::map_anon(bytes.len()).unwrap();
    map.copy_from_slice(bytes);
    Tensor {
        mmap: Arc::new(map.make_read_only().unwrap()),
        range: 0..bytes.len(),
        tensor_type,
        input_size,
        output_size,
    }
}

fn f32_tensor(values: &[f32], input_size: usize, output_size: usize) -> Tensor {
    tensor(bytemuck::cast_slice(values), GGML_TYPE_F32, input_size, output_size)
}

// a Q8_0 block: the scale as f16 bits, then 32 i8
fn q8_0_block(scale: u16, numbers: impl Fn(usize) -> i8) -> Vec<u8> {
    let mut block = scale.to_le_bytes().to_vec();
    block.extend((0..32).map(|j| numbers(j) as u8));
    block
}

// a Q4_0 block: the scale as f16 bits, then byte j = number j (low 4 bits) and number j + 16 (high 4 bits)
fn q4_0_block(scale: u16, numbers: impl Fn(usize) -> u8) -> Vec<u8> {
    let mut block = scale.to_le_bytes().to_vec();
    block.extend((0..16).map(|j| numbers(j) | numbers(j + 16) << 4));
    block
}

// the same Q8_0 table as in the torch script: 2 rows of 32
//   row 0: scale 0.5,  numbers j - 16
//   row 1: scale 0.25, numbers (3j % 17) - 8
fn q8_0_table() -> Tensor {
    let mut bytes = q8_0_block(0x3800, |j| j as i8 - 16);
    bytes.extend(q8_0_block(0x3400, |j| ((j * 3) % 17) as i8 - 8));
    tensor(&bytes, GGML_TYPE_Q8_0, 32, 2)
}

// the same Q4_0 table as in the torch script: 2 rows of 32
//   number j is j for j < 16 and 31 - j after, so the bytes hold (j, 15 - j)
//   row 0: scale 2.0, row 1: scale -1.0
fn q4_0_table() -> Tensor {
    let numbers = |j: usize| if j < 16 { j as u8 } else { 31 - j as u8 };
    let mut bytes = q4_0_block(0x4000, numbers);
    bytes.extend(q4_0_block(0xBC00, numbers));
    tensor(&bytes, GGML_TYPE_Q4_0, 32, 2)
}

// a Q4_1 block, the same bytes as in the gguf script below:
//   scale 0.5 (0x3800), min -1.0 (0xBC00), number j = (5j + 3) % 16, byte j = number j | number j + 16 << 4
fn q4_1_table() -> Tensor {
    let numbers = |j: usize| ((5 * j + 3) % 16) as u8;
    let mut bytes = vec![0x00, 0x38, 0x00, 0xBC];
    bytes.extend((0..16).map(|j| numbers(j) | numbers(j + 16) << 4));
    tensor(&bytes, GGML_TYPE_Q4_1, 32, 1)
}

// a Q6_K block, the same bytes as in the gguf script below:
//   ql[i] = (7i + 1) % 256, qh[i] = (13i + 5) % 256, scales[i] = 3i - 20, d = 0.125 (0x3000)
fn q6_k_table() -> Tensor {
    let mut bytes: Vec<u8> = (0..128).map(|i| ((7 * i + 1) % 256) as u8).collect();
    bytes.extend((0..64).map(|i| ((13 * i + 5) % 256) as u8));
    bytes.extend((0..16).map(|i| (3 * i - 20) as i8 as u8));
    bytes.extend([0x00, 0x30]);
    tensor(&bytes, GGML_TYPE_Q6_K, 256, 1)
}

#[track_caller]
fn assert_close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "got {got:?}, want {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= 1e-5 * w.abs().max(1.0), "got {got:?}, want {want:?}");
    }
}

/* ------------------------------ setup ------------------------------ */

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
    for tensor_type in [GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K] {
        assert!(cpu.supports(tensor_type), "{tensor_type:?}");
    }
    for tensor_type in [GGML_TYPE_F16, GGML_TYPE_Q5_0, GGML_TYPE_Q4_K] {
        assert!(!cpu.supports(tensor_type), "{tensor_type:?}");
    }
}

/* ------------------------------ number formats ------------------------------ */

// torch.tensor([0x3C00, 0xC000, ...], dtype=torch.int16).view(torch.float16).float()
#[test]
fn f16_turns_into_f32() {
    assert_eq!(f16_to_f32(0x3C00), 1.0);
    assert_eq!(f16_to_f32(0xC000), -2.0);
    assert_eq!(f16_to_f32(0x3555), 0.333251953125);
    assert_eq!(f16_to_f32(0x7BFF), 65504.0);              // the biggest f16
    assert_eq!(f16_to_f32(0x0001), 5.960464477539063e-08); // the smallest, 2^-24
    assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
    assert!(f16_to_f32(0x7E00).is_nan());
}

/* ------------------------------ get_row ------------------------------ */

// table[1]
#[test]
fn get_row_reads_one_row() {
    let mut cpu = Cpu;
    let table = f32_tensor(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0], 4, 3);
    let mut out = cpu.buffer(4);
    cpu.get_row(&mut out, &table, 1);
    assert_eq!(out, [4.0, 5.0, 6.0, 7.0]);
}

#[test]
fn get_row_unpacks_q8_0() {
    let mut cpu = Cpu;
    let mut out = cpu.buffer(32);
    cpu.get_row(&mut out, &q8_0_table(), 0);
    let want: Vec<f32> = (0..32).map(|j| (j as f32 - 16.0) * 0.5).collect();
    assert_eq!(out, want);
}

#[test]
fn get_row_unpacks_q4_0() {
    let mut cpu = Cpu;
    let mut out = cpu.buffer(32);
    cpu.get_row(&mut out, &q4_0_table(), 1);
    // row 1 has scale -1, number j is (n - 8) * -1
    let want: Vec<f32> = (0..32).map(|j| if j < 16 { 8.0 - j as f32 } else { j as f32 - 23.0 }).collect();
    assert_eq!(out, want);
}

// Q4_1 and Q6_K: the expected numbers come from llama.cpp's own unpacking, the gguf Python package
// (pip install gguf), on the same bytes as q4_1_table and q6_k_table:
//   from gguf.quants import dequantize; from gguf import GGMLQuantizationType as T
//   dequantize(np.frombuffer(block, dtype=np.uint8), T.Q4_1)      (or T.Q6_K)
#[test]
fn get_row_unpacks_q4_1() {
    let mut cpu = Cpu;
    let mut out = cpu.buffer(32);
    cpu.get_row(&mut out, &q4_1_table(), 0);
    let first_16 = [0.5, 3.0, 5.5, 0.0, 2.5, 5.0, -0.5, 2.0, 4.5, -1.0, 1.5, 4.0, 6.5, 1.0, 3.5, 6.0];
    // numbers j and j + 16 are the same here, (5j + 3) % 16 repeats after 16
    assert_eq!(out, [first_16, first_16].concat());
}

#[test]
fn get_row_unpacks_q6_k() {
    let mut cpu = Cpu;
    let mut out = cpu.buffer(256);
    cpu.get_row(&mut out, &q6_k_table(), 0);
    // one or two numbers from each group of 16, and from both halves of 128
    let want = [
        (0, 37.5), (1, -20.0), (15, 55.0), (16, 31.875), (31, 46.75), (32, 26.25), (47, -17.5), (63, -13.75),
        (64, 32.0), (95, 1.875), (96, 4.5), (127, 1.375), (128, -7.5), (160, -18.75), (200, -34.0), (255, -78.125),
    ];
    for (i, value) in want {
        assert_eq!(out[i], value, "number {i}");
    }
}

#[test]
#[should_panic(expected = "row 3 of a table with 3 rows")]
fn get_row_past_the_end_is_refused() {
    let mut cpu = Cpu;
    let mut out = cpu.buffer(4);
    cpu.get_row(&mut out, &f32_tensor(&[0.0; 12], 4, 3), 3);
}

/* ------------------------------ matmul ------------------------------ */

// F.linear(torch.tensor([2., 1.]), torch.tensor([[1., 2.], [3., 4.], [5., 6.]]))
#[test]
fn matmul_f32() {
    let mut cpu = Cpu;
    let w = f32_tensor(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3);
    let mut out = cpu.buffer(3);
    cpu.matmul(&mut out, 0, &vec![2.0, 1.0], &w);
    assert_eq!(out, [4.0, 10.0, 16.0]);
}

// out_at puts the result further in, like a row of the KV cache, and leaves the rest alone
#[test]
fn matmul_writes_at_out_at() {
    let mut cpu = Cpu;
    let w = f32_tensor(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3);
    let mut out = vec![9.0; 6];
    cpu.matmul(&mut out, 2, &vec![2.0, 1.0], &w);
    assert_eq!(out, [9.0, 9.0, 4.0, 10.0, 16.0, 9.0]);
}

// x = (j % 5) - 2, F.linear(x, the table unpacked)
#[test]
fn matmul_q8_0() {
    let mut cpu = Cpu;
    let x: Vec<f32> = (0..32).map(|j| (j % 5) as f32 - 2.0).collect();
    let mut out = cpu.buffer(2);
    cpu.matmul(&mut out, 0, &x, &q8_0_table());
    assert_close(&out, &[8.5, -8.75]);
}

// x = ((37j % 101) - 50) / 50, dequantize(...) @ x in the gguf script
#[test]
fn matmul_q6_k() {
    let mut cpu = Cpu;
    let x: Vec<f32> = (0..256).map(|j| ((j * 37 % 101) as f32 - 50.0) / 50.0).collect();
    let mut out = cpu.buffer(1);
    cpu.matmul(&mut out, 0, &x, &q6_k_table());
    assert_close(&out, &[-309.5575]);
}

#[test]
fn matmul_q4_0() {
    let mut cpu = Cpu;
    let x: Vec<f32> = (0..32).map(|j| (j % 5) as f32 - 2.0).collect();
    let mut out = cpu.buffer(2);
    cpu.matmul(&mut out, 0, &x, &q4_0_table());
    assert_close(&out, &[48.0, -24.0]);
}

// a quantized matmul has to give the same as unpacking each row and doing the dot by hand
#[test]
fn matmul_is_the_dot_with_each_row() {
    let mut cpu = Cpu;
    let x: Vec<f32> = (0..32).map(|j| (j as f32 * 0.37).sin()).collect();
    for w in [q8_0_table(), q4_0_table(), q4_1_table()] {
        let rows = w.output_size;
        let mut out = cpu.buffer(rows);
        cpu.matmul(&mut out, 0, &x, &w);
        for row in 0..rows {
            let mut unpacked = cpu.buffer(32);
            cpu.get_row(&mut unpacked, &w, row);
            let want: f32 = unpacked.iter().zip(&x).map(|(a, b)| a * b).sum();
            assert_close(&out[row..row + 1], &[want]);
        }
    }
}

/* ------------------------------ rms_norm ------------------------------ */

// F.rms_norm(torch.tensor([1., 2., 3., 4.]), (4,), torch.tensor([1., 1., 2., .5]), 1e-5)
#[test]
fn rms_norm_matches_torch() {
    let mut cpu = Cpu;
    let weight = f32_tensor(&[1.0, 1.0, 2.0, 0.5], 4, 1);
    let mut out = cpu.buffer(4);
    cpu.rms_norm(&mut out, &vec![1.0, 2.0, 3.0, 4.0], &weight, 1e-5);
    assert_close(&out, &[0.365148, 0.730296, 2.190889, 0.730296]);
}

// x = 0 would be 0 / 0 without eps
#[test]
fn rms_norm_of_zeros_is_zeros() {
    let mut cpu = Cpu;
    let mut out = vec![1.0; 4];
    cpu.rms_norm(&mut out, &vec![0.0; 4], &f32_tensor(&[1.0; 4], 4, 1), 1e-5);
    assert_eq!(out, [0.0; 4]);
}

/* ------------------------------ rope ------------------------------ */

const ROPE_X: [f32; 8] = [1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, -3.0];

// 2 heads of 4, freqs [1, .01], pos 3
// torch.view_as_real(torch.view_as_complex(x.reshape(2, 2, 2)) * torch.polar(ones, 3 * freqs))
#[test]
fn rope_interleaved_matches_meta_llama() {
    let mut cpu = Cpu;
    let mut x = ROPE_X.to_vec();
    cpu.rope(&mut x, 0, 8, 3, &vec![1.0, 0.01], RopeStyle::Interleaved);
    assert_close(&x, &[-1.272233, -1.838865, 2.878668, 4.088187, 0.919433, -0.636116, 2.089087, -2.938659]);
}

// the same with Hugging Face: x * cos + rotate_half(x) * sin, cos and sin of cat([angles, angles])
#[test]
fn rope_halves_matches_hugging_face() {
    let mut cpu = Cpu;
    let mut x = ROPE_X.to_vec();
    cpu.rope(&mut x, 0, 8, 3, &vec![1.0, 0.01], RopeStyle::Halves);
    assert_close(&x, &[-1.413352, 1.879118, -2.828857, 4.058191, 0.707752, 0.589761, -2.121105, -2.983652]);
}

// the first token is not turned at all
#[test]
fn rope_at_pos_0_changes_nothing() {
    let mut cpu = Cpu;
    for style in [RopeStyle::Interleaved, RopeStyle::Halves] {
        let mut x = ROPE_X.to_vec();
        cpu.rope(&mut x, 0, 8, 0, &vec![1.0, 0.01], style);
        assert_eq!(x, ROPE_X);
    }
}

// only x[at..at + len] is turned, like one row of the KV cache
#[test]
fn rope_turns_only_at_to_at_plus_len() {
    let mut cpu = Cpu;
    let mut x = vec![7.0; 4];
    x.extend(ROPE_X);
    x.extend([7.0; 4]);
    cpu.rope(&mut x, 4, 8, 3, &vec![1.0, 0.01], RopeStyle::Interleaved);
    assert_eq!(x[..4], [7.0; 4]);
    assert_eq!(x[12..], [7.0; 4]);
    assert_close(&x[4..12], &[-1.272233, -1.838865, 2.878668, 4.088187, 0.919433, -0.636116, 2.089087, -2.938659]);
}

/* ------------------------------ attention ------------------------------ */

// 4 query heads, 2 kv heads, head_dim 2, a cache of 3 tokens
const N_HEADS: usize = 4;
const N_KV_HEADS: usize = 2;
const HEAD_DIM: usize = 2;
const SEQ_LEN: usize = 3;

fn attention_inputs() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let q = (0..N_HEADS * HEAD_DIM).map(|i| ((i * 7) % 11) as f32 / 5.0 - 1.0).collect();
    let keys = (0..SEQ_LEN * N_KV_HEADS * HEAD_DIM).map(|i| ((i * 5) % 13) as f32 / 6.0 - 1.0).collect();
    let values = (0..SEQ_LEN * N_KV_HEADS * HEAD_DIM).map(|i| ((i * 3) % 7) as f32 / 3.0 - 1.0).collect();
    (q, keys, values)
}

// q: [1, 4, 1, 2], k and v: the first pos + 1 rows of the cache as [1, 2, pos + 1, 2]
// F.scaled_dot_product_attention(q, k, v, enable_gqa=True) at pos 1
#[test]
fn attention_matches_torch_sdpa() {
    let mut cpu = Cpu;
    let (q, keys, values) = attention_inputs();
    let (mut out, mut scores) = (cpu.buffer(N_HEADS * HEAD_DIM), cpu.buffer(N_HEADS * SEQ_LEN));
    cpu.attention(&mut out, &mut scores, &q, &keys, &values, 1, N_KV_HEADS, HEAD_DIM);
    assert_close(&out, &[-0.368796, -0.252482, 0.035463, -0.414185, 0.769292, -0.564041, 0.758511, -0.574822]);
    // every head's weights add up to 1, and the token after pos got none
    for h in 0..N_HEADS {
        let row = &scores[h * SEQ_LEN..(h + 1) * SEQ_LEN];
        assert_close(&[row[0] + row[1]], &[1.0]);
        assert_eq!(row[2], 0.0);
    }
}

// with one token there is nothing to mix: each head gets the value of its kv head
// heads 0 and 1 share kv head 0, heads 2 and 3 share kv head 1
#[test]
fn attention_at_pos_0_is_the_first_value() {
    let mut cpu = Cpu;
    let (q, keys, values) = attention_inputs();
    let (mut out, mut scores) = (cpu.buffer(N_HEADS * HEAD_DIM), cpu.buffer(N_HEADS * SEQ_LEN));
    cpu.attention(&mut out, &mut scores, &q, &keys, &values, 0, N_KV_HEADS, HEAD_DIM);
    let (v0, v1) = (&values[0..2], &values[2..4]);
    assert_eq!(out, [v0, v0, v1, v1].concat());
}

/* ------------------------------ silu_mul, add, softmax ------------------------------ */

// F.silu(torch.tensor([-2., -.5, 0., 1., 3.])) * torch.tensor([1., 2., 3., 4., .5])
#[test]
fn silu_mul_matches_torch() {
    let mut cpu = Cpu;
    let mut a = vec![-2.0, -0.5, 0.0, 1.0, 3.0];
    cpu.silu_mul(&mut a, &vec![1.0, 2.0, 3.0, 4.0, 0.5]);
    assert_close(&a, &[-0.238406, -0.377541, 0.0, 2.924234, 1.428861]);
}

#[test]
fn add_adds() {
    let mut cpu = Cpu;
    let mut x = vec![1.0, -2.0, 0.5];
    cpu.add(&mut x, &vec![0.5, 2.0, -3.0]);
    assert_eq!(x, [1.5, 0.0, -2.5]);
}

// torch.softmax(torch.tensor([1000., 1000.]), 0): e^1000 alone would be inf
#[test]
fn softmax_does_not_overflow() {
    let mut x = [1000.0, 1000.0];
    softmax(&mut x);
    assert_eq!(x, [0.5, 0.5]);
}

/* ------------------------------ simd ------------------------------ */

// the same random numbers every run (xorshift)
struct Random(u64);

impl Random {
    fn byte(&mut self) -> u8 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 24) as u8
    }
    // -1..1
    fn number(&mut self) -> f32 {
        self.byte() as f32 / 127.5 - 1.0
    }
    fn numbers(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.number()).collect()
    }
}

// SIMD adds in another order than the scalar loop, so the last bits can differ
// the error is measured against the sum of |a * b|, not the result, because the result can be close to 0
#[track_caller]
fn assert_same_sum(got: f32, want: f32, size: f32) {
    assert!((got - want).abs() <= 1e-5 * size.max(1.0), "simd {got}, scalar {want}");
}

// lengths that don't fill the last 16 too, so the leftover loop runs
#[test]
fn simd_dot_is_the_scalar_dot() {
    let mut random = Random(1);
    for n in [0, 1, 3, 4, 15, 16, 17, 31, 32, 33, 64, 100, 288, 1000] {
        let (a, b) = (random.numbers(n), random.numbers(n));
        let size = scalar::dot(&a.iter().map(|v| v.abs()).collect::<Vec<_>>(), &b.iter().map(|v| v.abs()).collect::<Vec<_>>());
        assert_same_sum(simd::dot(&a, &b), scalar::dot(&a, &b), size);
    }
}

// random bytes hit every i8 (-128 too) and every 4 bit number, the scale bytes are kept to small normal f16
#[test]
fn simd_quantized_dots_are_the_scalar_ones() {
    let mut random = Random(2);
    for n_blocks in [1, 2, 3, 8, 24] {
        let x = random.numbers(32 * n_blocks);
        for (block_bytes, simd_dot, scalar_dot, unpack) in [
            (34, simd::dot_q8_0 as fn(&[u8], &[f32]) -> f32, scalar::dot_q8_0 as fn(&[u8], &[f32]) -> f32, GGML_TYPE_Q8_0),
            (18, simd::dot_q4_0, scalar::dot_q4_0, GGML_TYPE_Q4_0),
        ] {
            let mut blocks = Vec::new();
            for _ in 0..n_blocks {
                // f16 with exponent 6 or 7: scales from about 0.002 to 0.016, positive and negative
                blocks.extend([random.byte(), 0x18 | (random.byte() & 0x07) | (random.byte() & 0x80)]);
                blocks.extend((2..block_bytes).map(|_| random.byte()));
            }
            // the size of the sum, from the unpacked weights
            let w = tensor(&blocks, unpack, 32 * n_blocks, 1);
            let mut unpacked = vec![0.0; 32 * n_blocks];
            Cpu.get_row(&mut unpacked, &w, 0);
            let size: f32 = unpacked.iter().zip(&x).map(|(w, x)| (w * x).abs()).sum();
            assert_same_sum(simd_dot(&blocks, &x), scalar_dot(&blocks, &x), size);
        }
    }
}

// a whole matmul with many rows, against the dot of each unpacked row
#[test]
fn matmul_of_random_rows() {
    let mut random = Random(3);
    let (rows, cols) = (20, 96);
    let x = random.numbers(cols);
    let f32_numbers = random.numbers(rows * cols);
    // scale 0x2C00 = 1/16, the numbers are random
    let (mut q8, mut q4) = (Vec::new(), Vec::new());
    for _ in 0..rows * cols / 32 {
        let numbers: Vec<u8> = (0..32).map(|_| random.byte()).collect();
        q8.extend(q8_0_block(0x2C00, |j| numbers[j] as i8));
        q4.extend(q4_0_block(0x2C00, |j| numbers[j] & 0x0F));
    }
    for w in [
        f32_tensor(&f32_numbers, cols, rows),
        tensor(&q8, GGML_TYPE_Q8_0, cols, rows),
        tensor(&q4, GGML_TYPE_Q4_0, cols, rows),
    ] {
        let mut out = vec![0.0; rows];
        Cpu.matmul(&mut out, 0, &x, &w);
        for row in 0..rows {
            let mut unpacked = vec![0.0; cols];
            Cpu.get_row(&mut unpacked, &w, row);
            let size: f32 = unpacked.iter().zip(&x).map(|(w, x)| (w * x).abs()).sum();
            assert_same_sum(out[row], scalar::dot(&unpacked, &x), size);
        }
    }
}
