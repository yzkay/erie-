// helpers shared by the benchmarks

/// n numbers between -0.5 and 0.5, the same ones on every run
pub fn random_vec(n: usize) -> Vec<f32> {
    // xorshift, good enough for test data
    let mut state = 0x9E3779B9u32;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as f32 / u32::MAX as f32 - 0.5
        })
        .collect()
}
