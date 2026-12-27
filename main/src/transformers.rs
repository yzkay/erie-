/*
layouts for the transformer
*/

use std::io;
use std::path::Path;

use crate::config::ModelConfig;
use crate::state::RunState;

/// Where each tensor starts in the weights, counted in f32s after the header.
pub struct TransformerWeights {
    pub token_embedding_table: usize,
    pub rms_att_weight: usize,
    pub wq: usize,
    pub wk: usize,
    pub wv: usize,
    pub wo: usize,
    pub rms_ffn_weight: usize,
    pub w1: usize,
    pub w2: usize,
    pub w3: usize,
    pub rms_final_weight: usize,
    pub wcls: usize,
}

impl TransformerWeights {
    /// Works out where each tensor starts. See memory_map_weights, run.c lines 111-140.
    pub fn from_config(_config: &ModelConfig, _shared_weights: bool) -> TransformerWeights {
        todo!("compute the offsets")
    }
}

/// Reads a model file: the config, the tensor offsets, and every f32 after the header.
/// Returns an error if the file is missing or too short for its config.
pub fn read_model(_path: &Path) -> io::Result<(ModelConfig, TransformerWeights, Vec<f32>)> {
    todo!("read the file")
}

struct Transformer {
    config: ModelConfig,
    transformer_weight: TransformerWeights,
    run_state: RunState,
    fd: i32,
    data: f32,
    size: isize,
}