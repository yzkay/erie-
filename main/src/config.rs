#[repr(C)]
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

pub const CONFIG_SIZE: i32 = 28;