// layouts for transformer 

// the functions of Transformer are split over these two files
mod forward;    // src/transformers/forward.rs, the forward pass
mod init;       // src/transformers/init.rs, reads the checkpoint and sets everything up

use crate::config::ModelConfig;
use crate::state::RunState;
// for mmap
use memmap2::Mmap;

// each field stores a position not a weight
// matrices are (rows, columns) = (output size, input size), same as matmul
// kv_dim = dim * n_kv_heads / n_heads
pub struct TransformerWeights {
    pub token_embedding_table: usize,       // one row per token                          (vocab_size, dim)
    pub rms_att_weight: usize,              // norm before attention                      (layer, dim)
    pub wq: usize,                          // x -> query                                 (layer, dim, dim)
    pub wk: usize,                          // x -> key                                   (layer, kv_dim, dim)
    pub wv: usize,                          // x -> value                                 (layer, kv_dim, dim)
    pub wo: usize,                          // attention output -> x                      (layer, dim, dim)
    pub rms_ffn_weight: usize,              // norm before feed forward                   (layer, dim)
    pub w1: usize,                          // SWIGLU, the gate                           (layer, hidden_dim, dim)
    pub w2: usize,                          // SWIGLU, back down to dim                   (layer, dim, hidden_dim)
    pub w3: usize,                          // SWIGLU, multiplied with the gate           (layer, hidden_dim, dim)
    pub rms_final_weight: usize,            // norm after the last layer                  (dim, )
    pub wcls: usize,                        // x -> logits, can be the embedding again    (vocab_size, dim)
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
