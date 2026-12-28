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
        weights:  &TransformerWeights,  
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
        self.memory_map_weights(weights, config, weights_ptr, shared_weights);
        return Ok(())
    }

    pub fn memory_map_weights(
        self,
        w: &TransformerWeights,         // the weights struct itself
        p: &mut ModelConfig,                // the model config struct (the first 7 floats)
        ptr: *const f32,
        shared_weights: i32
    ) {
        // get head size
        // make sure multiplications below are done in 64 bit to fit the param counts of 13B+ models
    }
}