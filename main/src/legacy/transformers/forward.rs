// the forward pass

use crate::legacy::{config::{CONFIG_SIZE, ModelConfig}, utilities::{dot, matmul, rms_norm, soft_max}};

use rayon::prelude::*;

use super::Transformer;

// attention only uses several cores when dim * (tokens so far) is at least this much,
// because waking the other cores takes longer than a small attention (measured on an M5 Pro)
const ATT_PARALLEL_MIN_WORK: usize = 350_000;

impl Transformer { 
    /// runs one token through the whole model.
    /// token is its id, pos is its place in the text (0 for the first token).
    /// returns the logits: one score per token in the vocab, higher means more likely to come next.
    pub fn forward(&mut self, token: usize, pos: usize) -> &[f32] {
        // short hand for convenience
        let p = &self.config;
        // a bigger pos would write into the kv cache of the next layer
        assert!(pos < p.seq_len, "pos must be smaller than seq_len");
        // w, s tells where the shit are, we still needs to access the shit
        let w = &self.transformer_weight;
        let s = &self.run_state;
        // get the other stuff in config
        let dim = p.dim;
        let kv_dim = (p.dim * p.n_kv_heads) / p.n_heads;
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

            // multi head attention, only needs the part of the caches that belongs to this layer
            let keys = &key_cache[loff..loff + p.seq_len * kv_dim];
            let values = &value_cache[loff..loff + p.seq_len * kv_dim];
            Self::handle_mha(p, pos, q, keys, values, att_v, xb);

            // final matmul to get the output of the attention
            // xb has the outputs of all heads side by side, wo mixes them together
            let wo = w.wo + i * dim * dim;
            matmul(xb2, xb, &weights[wo..wo+dim*dim]);
            // residual connection back to x
            for l in 0..dim {
                x[l] += xb2[l];
            }

            // ffn rms norm, reads x and writes xb
            let ffn_norm = w.rms_ffn_weight + i * dim;
            rms_norm(xb, x, &weights[ffn_norm..ffn_norm+dim]);

            // feed forward (SWIGLU): w2(silu(w1(xb)) * w3(xb))
            // w1 and w3 go up from dim to hidden_dim, w2 goes back down to dim
            let w1 = w.w1 + i * hidden_dim * dim;
            let w2 = w.w2 + i * dim * hidden_dim;
            let w3 = w.w3 + i * hidden_dim * dim;
            matmul(hb, xb, &weights[w1..w1+hidden_dim*dim]);
            matmul(hb2, xb, &weights[w3..w3+hidden_dim*dim]);
            for l in 0..hidden_dim {
                // silu(z) = z * sigmoid(z), it decides how much of hb2 gets through
                let silu = hb[l] * (1.0 / (1.0 + (-hb[l]).exp()));
                hb[l] = silu * hb2[l];
            }
            matmul(xb, hb, &weights[w2..w2+dim*hidden_dim]);
            // residual connection back to x
            for l in 0..dim {
                x[l] += xb[l];
            }
        }

        // final rms norm, there is only one so no layer offset
        rms_norm(xb, x, &weights[w.rms_final_weight..w.rms_final_weight+dim]);
        // compare the result with every token in the vocab to get the logits
        matmul(logits, xb, &weights[w.wcls..w.wcls+logits.len()*dim]);
        return logits;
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
    /// multi head attention for one layer: every head looks at all tokens up to pos.
    /// reads q, keys and values, writes the scores to att_v and the result to xb.
    fn handle_mha(
        p: &ModelConfig,
        pos: usize,
        q: &[f32],              // query of the current token          (dim, )
        keys: &[f32],           // key cache of this layer             (seq_len, kv_dim)
        values: &[f32],         // value cache of this layer           (seq_len, kv_dim)
        att_v: &mut [f32],      // attention scores                    (n_heads, seq_len)
        xb: &mut [f32],         // output, all heads side by side      (dim, )
    ) {
        let head_size = p.dim / p.n_heads;
        let kv_dim = p.n_kv_heads * head_size;
        let kv_mul = p.n_heads / p.n_kv_heads; // how many query heads share one kv head

        // the work of one head: att is its row of scores, xb is its part of the output
        // no two heads share either of them, so they can run at the same time
        let one_head = |(head, (att, xb)): (usize, (&mut [f32], &mut [f32]))| {
            // obtain q for this head
            // obtaining follows the spec of the dimensions
            let q = &q[head*head_size..(head+1)*head_size];
            // only the tokens up to pos exist, the rest of the row is unused
            let att = &mut att[..pos + 1];
            // iterate over the time steps
            for t in 0..=pos {
                // get the key vector for the current head at the current time stamp
                let start = (t * kv_dim) + (head / kv_mul) * head_size;
                let key = &keys[start..start + head_size];
                
                // calculate the attention score as the dot product of q and key
                // dividing by sqrt(head_size) keeps the scores from growing with the head size
                let score = dot(q, key) / (head_size as f32).sqrt();
                att[t] = score; // save the attention score to the current time token
            }
            // turn the scores into shares that add up to 1
            soft_max(att);
            // weighted sum of the values then store back to xb
            // set the activation for the current residual branch all to 0
            xb.fill(0.0);
            // perform a weighted sum
            for t in 0..=pos {
                // value vector for the current head
                let start = t * kv_dim + (head / kv_mul) * head_size;
                let value = &values[start..start + head_size];
                // get the attention weight for this step
                for l in 0..head_size {
                    xb[l] += att[t] * value[l];
                }
            }
        };

        if p.dim * (pos + 1) < ATT_PARALLEL_MIN_WORK {
            // little work: one core, SIMD inside dot
            att_v.chunks_mut(p.seq_len)
                .zip(xb.chunks_mut(head_size))
                .enumerate()
                .for_each(one_head);
        } else {
            // a lot of work: the heads are split across cores
            att_v.par_chunks_mut(p.seq_len)
                .zip(xb.par_chunks_mut(head_size))
                .enumerate()
                .for_each(one_head);
        }
    }
}
