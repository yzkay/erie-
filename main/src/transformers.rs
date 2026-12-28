// layouts for transformer 

// the functions of Transformer are split over these two files
mod forward;    // src/transformers/forward.rs, the forward pass
mod init;       // src/transformers/init.rs, reads the checkpoint and sets everything up

use crate::config::ModelConfig;
use crate::state::RunState;
// for mmap
use memmap2::Mmap;

// each field stores a position not a weight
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

impl Default for TransformerWeights {
    fn default() -> Self {
        Self {
            token_embedding_table: 0,
            rms_att_weight: 0,
            wq: 0,
            wk: 0,
            wv: 0,
            wo: 0,
            rms_ffn_weight: 0,
            w1: 0,
            w2: 0,
            w3: 0,
            rms_final_weight: 0,
            wcls: 0,
        }
    }
}

pub struct Transformer {
    pub(crate) config: ModelConfig,
    pub(crate) transformer_weight: TransformerWeights,
    pub(crate) run_state: RunState,
    pub(crate) buffer: Vec<f32>,        // the memory that the run_state positions point into
    pub(crate) data: Mmap,
}
