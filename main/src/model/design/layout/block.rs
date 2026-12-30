// block for defining the layer
// first the small parts a layer is built from (Linear, RmsNorm, Embedding),
// then the layer itself: the order of its parts, reads like the paper
//   x = x + attention(norm(x))
//   x = x + ffn(norm(x))

use crate::error::ModelError;
use crate::model::design::backend::backend::{Backend, RopeStyle};
use crate::model::design::layout::attention::Attention;
use crate::model::design::layout::config::Config;
use crate::model::design::layout::ffn::FeedForward;
use crate::model::design::layout::tensor::Tensor;
use crate::model::gguf::gguf_layout::{GGMLType, GGUFLayoutType};

/* ------------------------------ the small parts: one weight, one backend call ------------------------------ */

// takes a tensor from the file and checks that its shape and type are what the model expects
// after this, forward can't fail
fn load_checked<B: Backend>(
    b: &B,
    layout: &GGUFLayoutType,
    name: &str,
    input_size: usize,
    output_size: usize,
) -> Result<Tensor, ModelError> {
    let tensor = layout.move_to_tensor(name)?;
    if (tensor.input_size, tensor.output_size) != (input_size, output_size) {
        return Err(ModelError::Load(format!(
            "{name} has {} rows of {}, expected {output_size} rows of {input_size}",
            tensor.output_size, tensor.input_size,
        )));
    }
    if !b.supports(tensor.tensor_type) {
        return Err(ModelError::Load(format!("{name} is {:?}, lmt can't read that yet", tensor.tensor_type)));
    }
    Ok(tensor)
}

// out = weight * x
pub struct Linear<B: Backend> {
    weight: B::Weights,
}

impl<B: Backend> Linear<B> {
    pub fn load(b: &mut B, layout: &GGUFLayoutType, name: &str, input_size: usize, output_size: usize) -> Result<Self, ModelError> {
        let tensor = load_checked(b, layout, name, input_size, output_size)?;
        Ok(Linear { weight: b.weights(tensor) })
    }

    pub fn forward(&self, b: &mut B, x: &B::Buffer, out: &mut B::Buffer) {
        b.matmul(out, 0, x, &self.weight);
    }

    // same, but the result goes to out[out_at..], used to write k and v into row pos of the cache
    pub fn forward_at(&self, b: &mut B, x: &B::Buffer, out: &mut B::Buffer, out_at: usize) {
        b.matmul(out, out_at, x, &self.weight);
    }
}

// out = x / rms(x) * weight
pub struct RmsNorm<B: Backend> {
    weight: B::Weights,
    eps: f32,
}

impl<B: Backend> RmsNorm<B> {
    pub fn load(b: &mut B, layout: &GGUFLayoutType, name: &str, size: usize, eps: f32) -> Result<Self, ModelError> {
        // a vector is a tensor with 1 row
        let tensor = load_checked(b, layout, name, size, 1)?;
        if tensor.tensor_type != GGMLType::GGML_TYPE_F32 {
            return Err(ModelError::Load(format!("{name} is {:?}, a norm has to be F32", tensor.tensor_type)));
        }
        Ok(RmsNorm { weight: b.weights(tensor), eps })
    }

    pub fn forward(&self, b: &mut B, x: &B::Buffer, out: &mut B::Buffer) {
        b.rms_norm(out, x, &self.weight, self.eps);
    }
}

// one row per token: the vector a token starts with
pub struct Embedding<B: Backend> {
    table: B::Weights,
}

impl<B: Backend> Embedding<B> {
    pub fn load(b: &mut B, layout: &GGUFLayoutType, name: &str, dim: usize, vocab_size: usize) -> Result<Self, ModelError> {
        let tensor = load_checked(b, layout, name, dim, vocab_size)?;
        Ok(Embedding { table: b.weights(tensor) })
    }

    pub fn forward(&self, b: &mut B, token: usize, out: &mut B::Buffer) {
        b.get_row(out, &self.table, token);
    }
}

/* ------------------------------ the layer ------------------------------ */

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
