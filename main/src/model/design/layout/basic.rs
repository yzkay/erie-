// the three small parts: Linear, RmsNorm, Embedding
// load takes a tensor from the file and checks it, forward is one call to the backend

use crate::error::ModelError;
use crate::model::design::backend::backend::Backend;
use crate::model::design::layout::tensor::Tensor;
use crate::model::gguf::gguf_layout::{GGMLType, GGUFLayoutType};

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
