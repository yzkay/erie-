// specifies the layout of the model
// what every model can do, and how the right one is picked

use crate::error::ModelError;
use crate::model::design::backend::backend::Backend;
use crate::model::design::layout::families::llama_layouts::Llama;
use crate::model::gguf::gguf_layout::GGUFLayoutType;

// load is not part of the trait: it needs to know the backend, and every family has its own
// once loaded, every model looks the same from the outside: Box<dyn Model>
pub trait Model {
    // runs the tokens at pos, pos + 1, ... and returns the logits of the last one
    fn forward(&mut self, tokens: &[usize], pos: usize) -> Result<&[f32], ModelError>;
    // provide basic information about the model itself
    fn info(&self) -> &ModelInfo;
}

// an layout for a basic information about a model
#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    pub name: String,
    pub architecture: String,
    pub layers: usize,
    pub context: usize,
    pub vocab_size: usize,
}

// the only place that matches on the architecture
pub fn load_model<B: Backend + 'static>(layout: &GGUFLayoutType, backend: B) -> Result<Box<dyn Model>, ModelError> {
    match layout.header.get_str("general.architecture")? {
        // Llama 2, Llama 3, TinyLlama, stories15M, Mistral 7B
        "llama" => Ok(Box::new(Llama::load(layout, backend)?)),
        other => Err(ModelError::Load(format!("{other} models are not supported yet"))),
    }
}
