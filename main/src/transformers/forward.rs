// the forward pass

use crate::{config::CONFIG_SIZE, utilities::{matmul, rms_norm}};

use super::Transformer;

impl Transformer { 
    pub fn forward(&mut self, token: usize, pos: usize) {
        // short hand for convenience
        let p = &self.config;
        // w, s tells where the shit are, we still needs to access the shit
        let w = &self.transformer_weight;
        let s = &self.run_state;
        // get the other stuff in config
        let dim = p.dim;
        let kv_dim = (p.dim * p.n_kv_heads) / p.n_heads;
        let kv_mul = p.n_heads / p.n_kv_heads;
        let hidden_dim = p.hidden_dim;
        let head_size = dim / p.n_heads;

        // get the actual data
        let weights: &[f32] = bytemuck::cast_slice(&self.data[CONFIG_SIZE..]);
        // cut the buffer into named pieces, must be the same order as memmap_run_state
        // we do this beause our utilities expect a slice
        let cache_size = p.n_layers * p.seq_len * kv_dim;
        let (x, rest) = self.buffer.split_at_mut(dim);
        let (xb, rest) = rest.split_at_mut(dim);
        let (xb2, rest) = rest.split_at_mut(dim);
        let (hb, rest) = rest.split_at_mut(hidden_dim);
        let (hb2, rest) = rest.split_at_mut(hidden_dim);
        let (q, rest) = rest.split_at_mut(dim);
        let (k, rest) = rest.split_at_mut(kv_dim);
        let (v, rest) = rest.split_at_mut(kv_dim);
        let (att_v, rest) = rest.split_at_mut(p.n_heads * p.seq_len);
        let (logits, rest) = rest.split_at_mut(p.vocab_size as usize);
        let (key_cache, value_cache) = rest.split_at_mut(cache_size);

        // copy the token embedding into x
        // recall that the token_embedding_table is technically a position
        // token*dim should give the first row after config
        let content_row = w.token_embedding_table + (token * dim);
        // do the copying since we need these number to wor with
        x.copy_from_slice(&weights[content_row..content_row+dim]);
        // now we forward all everything
        for i in 0..p.n_layers {

            // attention rsm norm
            // reads x and writes xb, every layer has its own dim weights
            let att_norm = w.rms_att_weight + i * dim;
            rms_norm(xb, x, &weights[att_norm..att_norm+dim]);

            // key and value point to the kv cache since we are implementing a kv cache
            let loff = i * p.seq_len * kv_dim; // kv cache layer offset
            let slot = loff + pos * kv_dim;    // this token's place inside the layer
            let k = &mut key_cache[slot..slot+kv_dim];
            let v = &mut value_cache[slot..slot+kv_dim];

            // where the matrices of this layer start
            let wq = w.wq + i * dim * dim;
            let wk = w.wk + i * kv_dim * dim;
            let wv = w.wv + i * kv_dim * dim;
            // reads xb and writes q, k, v (k and v go straight into the cache)
            matmul(q, xb, &weights[wq..wq+dim*dim]);
            matmul(k, xb, &weights[wk..wk+kv_dim*dim]);
            matmul(v, xb, &weights[wv..wv+kv_dim*dim]);

            // put the position into q and k, v is not rotated
            Self::rope(q, pos, head_size);
            Self::rope(k, pos, head_size);
        }
    }   
    /// rotary position embedding: rotates every pair of numbers by an angle that grows with pos.
    /// works for q and k, both are made of heads with head_size numbers each.
    fn rope(vec: &mut [f32], pos: usize, head_size: usize) {
        for head in vec.chunks_exact_mut(head_size) {
            for (j, pair) in head.chunks_exact_mut(2).enumerate() {
                // the first pairs turn fast, the last pairs turn slowly
                let freq = 1.0 / 10000.0f32.powf((2 * j) as f32 / head_size as f32);
                let (sin, cos) = (pos as f32 * freq).sin_cos();
                let (a, b) = (pair[0], pair[1]);
                pair[0] = a * cos - b * sin;
                pair[1] = a * sin + b * cos;
            }
        }
    }
    // parallel computing to be done in here
    fn handle_MHA(&mut self, crit: usize) {

    }
}
