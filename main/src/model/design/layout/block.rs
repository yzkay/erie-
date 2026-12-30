// block for defining the layer
// one layer: the order of its parts, reads like the paper
//   x = x + attention(norm(x))
//   x = x + ffn(norm(x))

use crate::error::ModelError;
use crate::model::design::backend::backend::{Backend, RopeStyle};
use crate::model::design::layout::attention::Attention;
use crate::model::design::layout::basic::RmsNorm;
use crate::model::design::layout::config::Config;
use crate::model::design::layout::ffn::FeedForward;
use crate::model::gguf::gguf_layout::GGUFLayoutType;

pub struct Block<B: Backend> {
    attn_norm: RmsNorm<B>,
    attn: Attention<B>,
    ffn_norm: RmsNorm<B>,
    ffn: FeedForward<B>,
}

impl<B: Backend> Block<B> {
    pub fn load(
        b: &mut B,
        layout: &GGUFLayoutType,
        c: &Config,
        i: usize,
        freqs: &[f32],
        rope_style: RopeStyle,
    ) -> Result<Self, ModelError> {
        Ok(Block {
            attn_norm: RmsNorm::load(b, layout, &format!("blk.{i}.attn_norm.weight"), c.dim, c.norm_eps)?,
            attn: Attention::load(b, layout, c, i, freqs, rope_style)?,
            ffn_norm: RmsNorm::load(b, layout, &format!("blk.{i}.ffn_norm.weight"), c.dim, c.norm_eps)?,
            ffn: FeedForward::load(b, layout, c, i)?,
        })
    }

    // x is the residual: the parts never overwrite it, their result is added to it
    // xb and xb2 are passed from part to part
    pub fn forward(&mut self, b: &mut B, x: &mut B::Buffer, xb: &mut B::Buffer, xb2: &mut B::Buffer, pos: usize) {
        self.attn_norm.forward(b, x, xb);
        self.attn.forward(b, xb, xb2, pos);
        b.add(x, xb2);

        self.ffn_norm.forward(b, x, xb);
        self.ffn.forward(b, xb, xb2);
        b.add(x, xb2);
    }
}
