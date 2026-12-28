// layouts for transformer 

use crate::config::ModelConfig;
use crate::config::CONFIG_SIZE;
use crate::state::RunState;
// for mmap
use memmap2::Mmap;

use std::fs::File;
use std::io::{self, Error, ErrorKind};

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

impl Transformer {
    // note that build_transformer both read the check points and also build the transformer
    pub fn build_transformer (
        checkpoint: &String,
    ) -> Result<Transformer, std::io::Error>{
        // check if file is a bin
        if !checkpoint.contains(".bin") {
            return Err(Error::new(ErrorKind::InvalidInput, "File must end in .bin"));
        }
        let file = File::open(checkpoint)?;
        let data = unsafe { Mmap::map(&file)? };
        // check for valid data
        if data.len() < CONFIG_SIZE {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "file is too short"));
        }
        // ith config number in the file
        let int = |i: usize| i32::from_le_bytes(data[i * 4..][..4].try_into().unwrap());
        // build the config files
        let mut config = ModelConfig {
            // the index is the position in the file, where n_layers comes before n_heads
            dim: int(0) as usize,
            hidden_dim: int(1) as usize,
            n_layers: int(2) as usize,
            n_heads: int(3) as usize,
            n_kv_heads: int(4) as usize,
            // take the abs
            vocab_size: int(5),
            seq_len: int(6) as usize,
        };
        // check if the weight is shared
        let weight_shared = if config.vocab_size < 0 {0} else {1};
        // abs vocab_size since it technically cannot be neg
        config.vocab_size = config.vocab_size.abs();
        let transformer_weight = Self::memmap_weights(&config, weight_shared);
        let run_state = Self::memmap_run_state(&config);
        // value_cache is the last buffer and is as big as key_cache
        let cache_size = run_state.value_cache - run_state.key_cache;
        let buffer = vec![0.0f32; run_state.value_cache + cache_size];
        return Ok(Transformer { config, transformer_weight, run_state, buffer, data })
    }
    // method for getting the weights 
    pub fn weights(&self) -> &[f32]{
        return bytemuck::cast_slice(&self.data[CONFIG_SIZE..]);
    }
    /// fills in where each tensor starts, counted in f32s from the first weight.
    /// it only does addition: save the current position, then step over that tensor.
    pub fn memmap_weights(
        p: &ModelConfig,                   
        shared_weights: i32
    ) -> TransformerWeights {
        // usize is 64 bit here, so the multiplications below fit the param counts of 13B+ models
        // quick hand instead of manually assigning everything
        // as well as making a default transformer weights, then we start adding stuff in
        let mut w = TransformerWeights::default();
        let dim = p.dim;
        let hidden_dim = p.hidden_dim;
        let n_layers = p.n_layers;
        let n_heads = p.n_heads;
        let n_kv_heads = p.n_kv_heads;
        // only vocab size is i32 and not usize
        let vocab_size = p.vocab_size as usize;
        let seq_len = p.seq_len;
        let head_size = dim / n_heads;

        let mut ptr: usize = 0;

        w.token_embedding_table = ptr;
        ptr += vocab_size * dim;
        w.rms_att_weight = ptr;
        ptr += n_layers * dim;

        // attention, repeatedly stores the location, while defining the types
        w.wq = ptr;
        ptr += n_layers * dim * (n_heads * head_size);
        w.wk = ptr;
        ptr += n_layers * dim * (n_kv_heads * head_size);
        w.wv = ptr;
        ptr += n_layers * dim * (n_kv_heads * head_size);
        w.wo = ptr;
        ptr += n_layers * (n_heads * head_size) * dim;
        // feed forward
        w.rms_ffn_weight = ptr;
        ptr += n_layers * dim;
        w.w1 = ptr;
        ptr += n_layers * dim * hidden_dim;
        w.w2 = ptr;
        ptr += n_layers * hidden_dim * dim;
        w.w3 = ptr;
        ptr += n_layers * dim * hidden_dim;
        w.rms_final_weight = ptr;
        ptr += dim;
        // skip the old RoPE tables (cos and sin), they are in the file but unused
        ptr += seq_len * head_size / 2;
        ptr += seq_len * head_size / 2;
        // the output matrix is either the embedding again, or stored here at the end
        w.wcls = if shared_weights != 0 { w.token_embedding_table } else { ptr };
        // return the final transformer
        return w;
    }
    /// same idea as memory_map_weights, but for the run state buffers.
    fn memmap_run_state(
        p: &ModelConfig
    ) -> RunState {
        let mut s = RunState::default();
        let dim = p.dim;
        let hidden_dim = p.hidden_dim;
        // keys and values are smaller than dim when n_kv_heads < n_heads
        let kv_dim = (p.dim * p.n_kv_heads) / p.n_heads;
        let vocab_size = p.vocab_size as usize;
        let mut ptr: usize = 0;
        // activations
        s.x = ptr;
        ptr += dim;
        s.xb = ptr;
        ptr += dim;
        s.xb2 = ptr;
        ptr += dim;
        // feed forward
        s.hb = ptr;
        ptr += hidden_dim;
        s.hb2 = ptr;
        ptr += hidden_dim;
        // attention
        s.q = ptr;
        ptr += dim;
        s.k = ptr;
        ptr += kv_dim;
        s.v = ptr;
        ptr += kv_dim;
        s.att_v = ptr;
        ptr += p.n_heads * p.seq_len;
        // output
        s.logits = ptr;
        ptr += vocab_size;
        // kv caching
        s.key_cache = ptr;
        ptr += p.n_layers * p.seq_len * kv_dim;
        // last buffer, it takes another n_layers * seq_len * kv_dim
        s.value_cache = ptr;
        return s;
    }

    /* **
    
    forward pass function is done here

    ** */ 



}
