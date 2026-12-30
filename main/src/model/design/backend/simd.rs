// the inner loops of the Cpu backend, with SIMD: one instruction works on several numbers at once
// matmul spends almost all of its time in these, attention and rms_norm use dot too
//
// aarch64 (every Apple chip) has NEON: 32 registers of 128 bits, so 4 f32 or 16 i8 each
//   vld1q_f32(p)       loads 4 f32 from p
//   vfmaq_f32(a, b, c) a + b * c, on all 4 lanes
//   vaddvq_f32(a)      adds the 4 lanes into one number
// other chips get the scalar versions, which are also the answer key for the tests
//
// the NEON functions are unsafe fn with #[target_feature(enable = "neon")]: Rust only lets them run
// on a chip that has NEON. every aarch64 chip has it, so the calls below are always fine

use crate::model::design::backend::cpu::{f16_to_f32, q4_0_block, q8_0_block};

// a . b
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: aarch64 always has NEON
    return unsafe { neon::dot(a, b) };
    #[cfg(not(target_arch = "aarch64"))]
    return scalar::dot(a, b);
}

// a row of Q8_0 blocks . x, x has 32 numbers per block
pub fn dot_q8_0(blocks: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: aarch64 always has NEON
    return unsafe { neon::dot_q8_0(blocks, x) };
    #[cfg(not(target_arch = "aarch64"))]
    return scalar::dot_q8_0(blocks, x);
}

// a row of Q4_0 blocks . x, x has 32 numbers per block
pub fn dot_q4_0(blocks: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: aarch64 always has NEON
    return unsafe { neon::dot_q4_0(blocks, x) };
    #[cfg(not(target_arch = "aarch64"))]
    return scalar::dot_q4_0(blocks, x);
}

/* ------------------------------ scalar: one number at a time ------------------------------ */

pub mod scalar {
    use super::*;

    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(a, b)| a * b).sum()
    }

    // unpack each block to 32 f32, then a normal dot
    pub fn dot_q8_0(blocks: &[u8], x: &[f32]) -> f32 {
        let (blocks, x) = (blocks.as_chunks::<34>().0, x.as_chunks::<32>().0);
        blocks.iter().zip(x).map(|(block, x)| dot(&q8_0_block(block), x)).sum()
    }

    pub fn dot_q4_0(blocks: &[u8], x: &[f32]) -> f32 {
        let (blocks, x) = (blocks.as_chunks::<18>().0, x.as_chunks::<32>().0);
        blocks.iter().zip(x).map(|(block, x)| dot(&q4_0_block(block), x)).sum()
    }
}

/* ------------------------------ NEON: 4 f32 at a time ------------------------------ */

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use std::arch::aarch64::*;

    // 16 numbers per step, in 4 registers that each keep their own sum
    // one sum would make every fma wait for the one before it (about 4 cycles),
    // with 4 the chip can run them at the same time
    #[target_feature(enable = "neon")]
    pub unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let steps = n / 16;
        // SAFETY: step s reads a[16s..16s + 16] and b[16s..16s + 16], and 16 * steps <= n
        let mut sum = unsafe {
            let (a, b) = (a.as_ptr(), b.as_ptr());
            let mut acc = [vdupq_n_f32(0.0); 4];
            for s in 0..steps {
                for k in 0..4 {
                    let at = 16 * s + 4 * k;
                    acc[k] = vfmaq_f32(acc[k], vld1q_f32(a.add(at)), vld1q_f32(b.add(at)));
                }
            }
            vaddvq_f32(vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3])))
        };
        // the last n % 16 numbers, one at a time
        for i in 16 * steps..n {
            sum += a[i] * b[i];
        }
        sum
    }

    // q: 16 i8, x: 16 f32 -> q[0..16] * x[0..16], left in 4 lanes, added at the very end
    // i8 can't be multiplied with f32 directly, so they are widened in two steps:
    //   16 i8 -> 2 x 8 i16 -> 4 x 4 i32 -> 4 x 4 f32
    // SAFETY: x has to point at 16 f32
    #[target_feature(enable = "neon")]
    unsafe fn dot_16(q: int8x16_t, x: *const f32) -> float32x4_t {
        unsafe {
            let low = vmovl_s8(vget_low_s8(q));         // numbers 0..8 as i16
            let high = vmovl_high_s8(q);                // numbers 8..16 as i16
            let q0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(low)));
            let q1 = vcvtq_f32_s32(vmovl_high_s16(low));
            let q2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(high)));
            let q3 = vcvtq_f32_s32(vmovl_high_s16(high));
            // two sums, so the fmas don't all wait on each other
            let a = vfmaq_f32(vmulq_f32(q0, vld1q_f32(x)), q2, vld1q_f32(x.add(8)));
            let b = vfmaq_f32(vmulq_f32(q1, vld1q_f32(x.add(4))), q3, vld1q_f32(x.add(12)));
            vaddq_f32(a, b)
        }
    }

    // a Q8_0 block is a f16 scale and 32 i8: one register for numbers 0..16, one for 16..32
    // the scale is the same for the whole block, so it is used once per block instead of 32 times
    #[target_feature(enable = "neon")]
    pub unsafe fn dot_q8_0(blocks: &[u8], x: &[f32]) -> f32 {
        let (blocks, x) = (blocks.as_chunks::<34>().0, x.as_chunks::<32>().0);
        let mut total = vdupq_n_f32(0.0);
        for (block, x) in blocks.iter().zip(x) {
            let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            // SAFETY: the loads read block[2..18] and block[18..34], dot_16 gets x[0..16] and x[16..32]
            unsafe {
                let q_low = vld1q_s8(block.as_ptr().add(2) as *const i8);
                let q_high = vld1q_s8(block.as_ptr().add(18) as *const i8);
                let sum = vaddq_f32(dot_16(q_low, x.as_ptr()), dot_16(q_high, x.as_ptr().add(16)));
                total = vfmaq_n_f32(total, sum, scale);
            }
        }
        vaddvq_f32(total)
    }

    // a Q4_0 block is a f16 scale and 16 bytes: byte j has number j in its low 4 bits, number j + 16 in its high 4 bits
    // one load gets all 16 bytes, then
    //   bytes & 0x0F  -> numbers 0..16      bytes >> 4 -> numbers 16..32
    // each one is 0..=15 and stands for n - 8, which fits in i8, so the rest is the same as Q8_0
    #[target_feature(enable = "neon")]
    pub unsafe fn dot_q4_0(blocks: &[u8], x: &[f32]) -> f32 {
        let (blocks, x) = (blocks.as_chunks::<18>().0, x.as_chunks::<32>().0);
        let mut total = vdupq_n_f32(0.0);
        let (mask, eight) = (vdupq_n_u8(0x0F), vdupq_n_s8(8));
        for (block, x) in blocks.iter().zip(x) {
            let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            // SAFETY: the load reads block[2..18], dot_16 gets x[0..16] and x[16..32]
            unsafe {
                let bytes = vld1q_u8(block.as_ptr().add(2));
                let q_low = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes, mask)), eight);
                let q_high = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(bytes)), eight);
                let sum = vaddq_f32(dot_16(q_low, x.as_ptr()), dot_16(q_high, x.as_ptr().add(16)));
                total = vfmaq_n_f32(total, sum, scale);
            }
        }
        vaddvq_f32(total)
    }
}
