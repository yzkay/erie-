/*
layouts for the transformer
*/

use crate::config::ModelConfig;
use crate::state::RunState;

struct TransformerWeights {}

struct Transformer {
    config: ModelConfig,
    transformer_weight: TransformerWeights,
    run_state: RunState,
    fd: i32,
    data: f32,
    size: isize,
}