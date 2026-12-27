// math utilities like matmul, softmax, rmsnor
// math utilities tries to follow the spec of pytorch ASAP
/*

y_i = x_i * (1/RMS(x)) * g_i
RMS(X) = (e + 1/n * sum(1, n, x_i^2)) ** 0.5
RMS norm is taken over the last D dimensions, where D is of normalized_shape
+ if normalized_shape = (3 5) -> RMS computes over the last 

*/


// rms_norm
/* 
pub fn rms_norm(o: &f32, x: &f32, weight: &f32, size: i32) {
    // calculate the sum of squares
    let acc: f32 = 0.0;
    for i in 1..size {
        acc += x[i] ** 2;
    }
}
*/
