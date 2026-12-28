#[repr(C)]
pub struct ModelConfig {
    // model specification 
    pub dim: usize,                               // transformers dimension                 
    pub hidden_dim: usize,                        // for the FFN layers (SWIGLU implementation)
    // other stuff of the model    
    pub n_heads: usize,                           // number of layers
    pub n_layers: usize,                          // number of query heads
    pub n_kv_heads: usize,                        // number of KV heads (for KV caching)
    // input specifications
    pub vocab_size: i32,                        // size of the overall vocab (usually 256 in byte-level)
    pub seq_len: usize,                           // max sequence length
}

pub const CONFIG_SIZE: usize = 28;