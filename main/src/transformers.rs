/*
layouts for the transformer
*/

use crate::config::ModelConfig;
use crate::config::CONFIG_SIZE;
use crate::state::RunState;
// for mmap
use memmap2::Mmap;
use std::mem::size_of;

use std::fs::File;
use std::io::{self, Read, Error, ErrorKind};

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

struct Transformer {
    config: ModelConfig,
    transformer_weight: TransformerWeights,
    run_state: RunState,
    fd: i32,
    data: f32,
    size: isize,
}

impl Transformer {
    pub fn read_checkpoint(
        self,
        checkpoint: &String,
        config: &mut ModelConfig,
        weights: &mut TransformerWeights,
        file_size: &usize,
    ) -> Result<(), std::io::Error>{
        // check if file is a bin
        if !checkpoint.contains(".bin") {
            return Err(Error::new(ErrorKind::InvalidInput, "File must end in .bin"));
        }
        // otherwise read file as binary
        let mut file: File = File::open(checkpoint)?;

        // read into the buffer, so that the contents is already in the file itself
        let mut buffer = vec![0u8; CONFIG_SIZE as usize];
        file.read_exact(&mut buffer)?;
        // determine if the weights can be share (crapy ahh approach)
        let shared_weights: i32 = if config.vocab_size < 0 {0} else {1};
        config.vocab_size = config.vocab_size.abs();
        // figuring out the file size
        let size_in_bytes: u64 = file.metadata()?.len();
        // mmap, prefered NUll with file size
        let data = unsafe {
            Mmap::map(&file)?
        };
        // sizeof(ModelConfig) / sizeof(f32) = 28 / 4 = 7 -> how many floats fit into element occupied by Config
        // here we attempt to skip an entire config to lands on the first weights 
        let weights_ptr = unsafe { data.as_ptr().cast::<f32>().add(7) };
        Self::memory_map_weights(weights, config, shared_weights);
        return Ok(())
    }

    /// fills in where each tensor starts, counted in f32s from the first weight.
    /// it only does addition: save the current position, then step over that tensor.
    pub fn memory_map_weights(
        w: &mut TransformerWeights,         // the positions to fill in
        p: &ModelConfig,                    // the sizes, with vocab_size already made positive
        shared_weights: i32
    ) {
        // usize is 64 bit here, so the multiplications below fit the param counts of 13B+ models
        // quick hand instead of manually assigning everything
        let dim = p.dim as usize;
        let hidden_dim = p.hidden_dim as usize;
        let n_layers = p.n_layers as usize;
        let n_heads = p.n_heads as usize;
        let n_kv_heads = p.n_kv_heads as usize;
        let vocab_size = p.vocab_size as usize;
        let seq_len = p.seq_len as usize;
        let head_size = dim / n_heads;

        // position 0 is the first weight, right after the config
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
    }
}
