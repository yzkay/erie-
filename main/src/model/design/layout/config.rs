// layout of the config
// the sizes of the model, read once from the metadata, every part takes its sizes from here

use crate::error::ModelError;
use crate::model::gguf::gguf_layout::GGUFLayoutType;

// the KV cache grows with seq_len: Llama 3.2 allows 131072 tokens, that is 8.6 GB in F32
// later this comes from the command line
pub const MAX_SEQ_LEN: usize = 4096;

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,        // from the file, otherwise dim / n_heads
    pub vocab_size: usize,
    pub seq_len: usize,         // our limit, at most MAX_SEQ_LEN. Llama 3.2 says 131072 (8.6 GB of KV cache)
    pub norm_eps: f32,
    pub rope_base: f32,
}

impl Config {
    pub fn from_gguf(layout: &GGUFLayoutType) -> Result<Config, ModelError> {
        let header = &layout.header;
        // every key starts with the architecture: llama.block_count, qwen3.block_count
        let arch = header.get_str("general.architecture")?;
        let key = |name: &str| format!("{arch}.{name}");

        let dim = header.get_number(&key("embedding_length"))?;
        let n_heads = header.get_number(&key("attention.head_count"))?;
        // without it, every query head has its own kv head (Llama 2 7B, stories15M)
        let n_kv_heads = header.get_number_or(&key("attention.head_count_kv"), n_heads)?;
        if n_heads == 0 || n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
            return Err(ModelError::Load(format!("{n_heads} query heads can't share {n_kv_heads} kv heads")));
        }

        Ok(Config {
            dim,
            hidden_dim: header.get_number(&key("feed_forward_length"))?,
            n_layers: header.get_number(&key("block_count"))?,
            n_heads,
            n_kv_heads,
            // Qwen3 stores its own, for Llama it is dim / n_heads
            head_dim: header.get_number_or(&key("attention.key_length"), dim / n_heads)?,
            // the embedding has one row per token
            vocab_size: layout.move_to_tensor("token_embd.weight")?.output_size,
            seq_len: header.get_number(&key("context_length"))?.min(MAX_SEQ_LEN),
            norm_eps: header.get_f32_or(&key("attention.layer_norm_rms_epsilon"), 1e-5)?,
            rope_base: header.get_f32_or(&key("rope.freq_base"), 10000.0)?,
        })
    }
}
