// math utilities like matmul, softmax, rmsnor
// math utilities tries to follow the spec of pytorch ASAP
/*

y_i = x_i * (1/RMS(x)) * g_i
RMS(X) = sqrt((e + 1/n * sum(1, n, x_i^2)) ** 0.5)
RMS norm is taken over the last D dimensions, where D is of normalized_shape
+ if normalized_shape = (3 5) -> RMS computes over the last 
*/

use rayon::prelude::*;

const EPSILON: f32 = 1e-5_f32;

// how many sums are kept side by side, so the compiler can use SIMD on them
const LANES: usize = 16;

// matmul only uses several cores for matrices with at least this many weights,
// because waking the other cores takes longer than a small matmul
const PARALLEL_MIN_WEIGHTS: usize = 1_000_000;
// the fewest rows handed to a core at once
const PARALLEL_MIN_ROWS: usize = 64;

// sum(1, n, x_i^2)
// one running sum forces the additions to happen one after another,
// separate sums don't depend on each other, so several are done at once
fn sum_squares(x: &[f32]) -> f32 {
    let mut sums = [0.0f32; LANES];
    let chunks = x.chunks_exact(LANES);
    let leftover = chunks.remainder();
    for chunk in chunks {
        for i in 0..LANES {
            sums[i] += chunk[i] * chunk[i];
        }
    }
    let mut total: f32 = sums.iter().sum();
    // the last few numbers when the length isn't a multiple of LANES
    for v in leftover {
        total += v * v;
    }
    total
}

// rms_norm
// follows pytorch spec exactly
pub fn rms_norm(
    o: &mut [f32],
    x: &[f32],
    weight: &[f32],
) {
    let size = x.len();
    // same length for all three, so the loop below needs no bounds checks
    let o = &mut o[..size];
    let weight = &weight[..size];

    // calculate the sum of squares
    let mut ss = sum_squares(x);
    ss /= size as f32;
    ss += EPSILON;
    ss = 1.0 / ss.sqrt();

    // normalize and scale
    for i in 0..size {
        o[i] = weight[i] * (ss * x[i])
    }
}

// biggest value in x, same idea as sum_squares: keep LANES maxes side by side,
// then take the biggest of those
fn max_value(x: &[f32]) -> f32 {
    let mut maxes = [f32::NEG_INFINITY; LANES];
    let chunks = x.chunks_exact(LANES);
    let leftover = chunks.remainder();
    for chunk in chunks {
        for i in 0..LANES {
            if chunk[i] > maxes[i] {
                maxes[i] = chunk[i];
            }
        }
    }
    let mut max_val = f32::NEG_INFINITY;
    for &v in maxes.iter().chain(leftover) {
        if v > max_val {
            max_val = v;
        }
    }
    max_val
}

// sum(1, n, x_i), with LANES sums side by side
fn sum(x: &[f32]) -> f32 {
    let mut sums = [0.0f32; LANES];
    let chunks = x.chunks_exact(LANES);
    let leftover = chunks.remainder();
    for chunk in chunks {
        for i in 0..LANES {
            sums[i] += chunk[i];
        }
    }
    let mut total: f32 = sums.iter().sum();
    for v in leftover {
        total += v;
    }
    total
}

// follows pytorch description of softmax
// changes x in place: afterwards every value is between 0 and 1 and they add up to 1
pub fn soft_max(
    x: &mut [f32]
) {
    // find the max value for stability
    let max_val = max_value(x);

    // exp and sum
    // exp is a function call per number, so this loop is not SIMD
    for v in x.iter_mut() {
        *v = (*v - max_val).exp();
    }
    let total = sum(x);

    // normalization
    // each value stands alone, so the compiler uses SIMD here by itself
    for v in x.iter_mut() {
        *v /= total;
    }
}

// sum(1, n, a_i * b_i), same idea as sum_squares 
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0.0f32; LANES];
    let a_chunks = a.chunks_exact(LANES);
    let b_chunks = b.chunks_exact(LANES);
    let a_leftover = a_chunks.remainder();
    let b_leftover = b_chunks.remainder();
    for (a, b) in a_chunks.zip(b_chunks) {
        for i in 0..LANES {
            sums[i] += a[i] * b[i];
        }
    }
    let mut total: f32 = sums.iter().sum();
    for (a, b) in a_leftover.iter().zip(b_leftover) {
        total += a * b;
    }
    total
}

// o = w * x
// w is a matrix stored row after row: o.len() rows, x.len() columns
// each output is the dot product of one row with x
// by far the most time is spent here
pub fn matmul(
    xout: &mut [f32],
    x: &[f32],
    w: &[f32],
) {
    // W (d,n) @ x (n,) -> xout (d,)
    let n = x.len();
    let d = xout.len();
    // the loops below would silently stop early if the sizes didn't fit together
    assert_eq!(w.len(), d * n, "matmul: w must have d * n values");

    if w.len() < PARALLEL_MIN_WEIGHTS {
        // small matrix: one core, SIMD inside dot
        for (out, row) in xout.iter_mut().zip(w.chunks_exact(n)) {
            *out = dot(row, x);
        }
    } else {
        // big matrix: the rows are split across cores (#pragma omp parallel for in run.c),
        // and every core uses SIMD inside dot
        xout.par_iter_mut()
            .zip(w.par_chunks_exact(n))
            .with_min_len(PARALLEL_MIN_ROWS)
            .for_each(|(out, row)| *out = dot(row, x));
    }
}
