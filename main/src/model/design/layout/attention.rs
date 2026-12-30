// attention, with its own buffers and KV cache

use crate::error::ModelError;
use crate::model::design::backend::backend::{Backend, RopeStyle};
use crate::model::design::layout::basic::Linear;
use crate::model::design::layout::config::Config;
use crate::model::gguf::gguf_layout::{GGMLType, GGUFLayoutType};

// how fast each pair of numbers turns in rope: head_dim / 2 numbers, calculated once while loading
// Llama 3.2 slows some pairs down with rope_freqs.weight, the other models don't have it
pub fn load_rope_freqs(layout: &GGUFLayoutType, c: &Config) -> Result<Vec<f32>, ModelError> {
    let factors = match layout.has_tensor("rope_freqs.weight") {
        true => Some(layout.move_to_tensor("rope_freqs.weight")?),
        false => None,
    };
    if let Some(factors) = &factors {
        if factors.tensor_type != GGMLType::GGML_TYPE_F32 || factors.input_size != c.head_dim / 2 {
            return Err(ModelError::Load(format!(
                "rope_freqs.weight has to be {} F32 numbers", c.head_dim / 2)));
        }
    }
    let factors = factors.as_ref().map(|tensor| tensor.as_f32());
    Ok(rope_freqs(c.head_dim, c.rope_base, factors))
}

// freq j = 1 / base^(2j / head_dim), divided by factor j if there are factors
pub fn rope_freqs(head_dim: usize, base: f32, factors: Option<&[f32]>) -> Vec<f32> {
    let mut freqs = Vec::with_capacity(head_dim / 2);
    for j in 0..head_dim / 2 {
        let mut freq = 1.0 / base.powf((2 * j) as f32 / head_dim as f32);
        if let Some(factors) = factors {
            freq /= factors[j];
        }
        freqs.push(freq);
    }
    freqs
}

// k and v of every token so far, seq_len * kv_dim numbers each
pub struct KvCache<B: Backend> {
    pub k: B::Buffer,
    pub v: B::Buffer,
}

pub struct Attention<B: Backend> {
    // weights
    wq: Linear<B>,
    wk: Linear<B>,
    wv: Linear<B>,
    wo: Linear<B>,
    // sizes
    n_kv_heads: usize,
    head_dim: usize,
    q_dim: usize,           // n_heads * head_dim
    kv_dim: usize,          // n_kv_heads * head_dim
    // rope
    freqs: B::Buffer,
    rope_style: RopeStyle,
    // its own memory
    q: B::Buffer,           // q_dim
    scores: B::Buffer,      // n_heads * seq_len
    out: B::Buffer,         // q_dim, all heads side by side
    cache: KvCache<B>,
}

impl<B: Backend> Attention<B> {
    pub fn load(
        b: &mut B,
        layout: &GGUFLayoutType,
        c: &Config,
        i: usize,
        freqs: &[f32],
        rope_style: RopeStyle,
    ) -> Result<Self, ModelError> {
        let q_dim = c.n_heads * c.head_dim;
        let kv_dim = c.n_kv_heads * c.head_dim;
        Ok(Attention {
            // name, input size, output size
            wq: Linear::load(b, layout, &format!("blk.{i}.attn_q.weight"), c.dim, q_dim)?,
            wk: Linear::load(b, layout, &format!("blk.{i}.attn_k.weight"), c.dim, kv_dim)?,
            wv: Linear::load(b, layout, &format!("blk.{i}.attn_v.weight"), c.dim, kv_dim)?,
            wo: Linear::load(b, layout, &format!("blk.{i}.attn_output.weight"), q_dim, c.dim)?,
            n_kv_heads: c.n_kv_heads,
            head_dim: c.head_dim,
            q_dim,
            kv_dim,
            freqs: b.upload(freqs),
            rope_style,
            q: b.buffer(q_dim),
            scores: b.buffer(c.n_heads * c.seq_len),
            out: b.buffer(q_dim),
            cache: KvCache { k: b.buffer(c.seq_len * kv_dim), v: b.buffer(c.seq_len * kv_dim) },
        })
    }

    // reads xb, writes xb2
    pub fn forward(&mut self, b: &mut B, xb: &B::Buffer, xb2: &mut B::Buffer, pos: usize) {
        // where this token's k and v go in the cache
        let at = pos * self.kv_dim;

        // q into its own buffer, k and v straight into the cache
        self.wq.forward(b, xb, &mut self.q);
        self.wk.forward_at(b, xb, &mut self.cache.k, at);
        self.wv.forward_at(b, xb, &mut self.cache.v, at);

        // put the position into q and k, v is not turned
        b.rope(&mut self.q, 0, self.q_dim, pos, &self.freqs, self.rope_style);
        b.rope(&mut self.cache.k, at, self.kv_dim, pos, &self.freqs, self.rope_style);

        // every head looks at the tokens 0..=pos
        b.attention(&mut self.out, &mut self.scores, &self.q, &self.cache.k, &self.cache.v,
                    pos, self.n_kv_heads, self.head_dim);

        // mixes the heads together, back to dim
        self.wo.forward(b, &self.out, xb2);
    }
}
