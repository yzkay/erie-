// the feed-forward part (SwiGLU): down(silu(gate(x)) * up(x))

use crate::error::ModelError;
use crate::model::design::backend::backend::Backend;
use crate::model::design::layout::block::Linear;
use crate::model::design::layout::config::Config;
use crate::model::gguf::gguf_layout::GGUFLayoutType;

pub struct FeedForward<B: Backend> {
    gate: Linear<B>,        // w1 in llama2.c, dim -> hidden_dim
    up: Linear<B>,          // w3, dim -> hidden_dim
    down: Linear<B>,        // w2, hidden_dim -> dim
    hb: B::Buffer,          // hidden_dim
    hb2: B::Buffer,         // hidden_dim
}

impl<B: Backend> FeedForward<B> {
    pub fn load(b: &mut B, layout: &GGUFLayoutType, c: &Config, i: usize) -> Result<Self, ModelError> {
        Ok(FeedForward {
            gate: Linear::load(b, layout, &format!("blk.{i}.ffn_gate.weight"), c.dim, c.hidden_dim)?,
            up: Linear::load(b, layout, &format!("blk.{i}.ffn_up.weight"), c.dim, c.hidden_dim)?,
            down: Linear::load(b, layout, &format!("blk.{i}.ffn_down.weight"), c.hidden_dim, c.dim)?,
            hb: b.buffer(c.hidden_dim),
            hb2: b.buffer(c.hidden_dim),
        })
    }

    // reads xb, writes xb2
    pub fn forward(&mut self, b: &mut B, xb: &B::Buffer, xb2: &mut B::Buffer) {
        self.gate.forward(b, xb, &mut self.hb);
        self.up.forward(b, xb, &mut self.hb2);
        b.silu_mul(&mut self.hb, &self.hb2);
        self.down.forward(b, &self.hb, xb2);
    }
}
