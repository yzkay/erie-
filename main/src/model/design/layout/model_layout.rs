// specifies the layout of the mod

use crate::{error::ModelError, model::gguf::gguf_layout::GGUFLayoutType};

pub trait Model {
    fn load(gguf_instance: GGUFLayoutType) -> Result<(), ModelError>;
    fn forward(&mut self, tokens: &[usize], pos: usize) -> &[f32];
    // provide basic information about the model itself 
    fn info(&self) -> &ModelInfo;
}

// an layout for a basic information about a model
pub struct ModelInfo {
    pub name: String,
    pub architecture: String, 
    pub layers: usize,
    pub context: usize,
    pub vocab_size: usize,
}




