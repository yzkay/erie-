pub struct ModelConfig {
    // model specification 
    pub dim: i32,                               // transformers dimension                 
    pub hidden_dim: i32,                        // for the FFN layers (SWIGLU implementation)
    // other stuff of the model    
    pub n_heads: i32,                           // number of layers
    pub n_layers: i32,                          // number of query heads
    pub n_kv_heads: i32,                        // number of KV heads (for KV caching)
    // input specifications
    pub vocab_size: i32,                        // size of the overall vocab (usually 256 in byte-level)
    pub seq_len: i32,                           // max sequence length
}

/// Bytes in the header at the start of the model file: seven i32 values.
pub const HEADER_BYTES: usize = 28;

impl ModelConfig {
    /// Turns the file header into a config.
    /// The bool is true when the output weights are shared with the token embeddings.
    /// See run.c lines 19-27 for the field order and lines 148-150 for the bool.
    pub fn from_bytes(_header: &[u8; HEADER_BYTES]) -> (ModelConfig, bool) {
        todo!("parse the header")
    }
}

