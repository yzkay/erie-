pub(crate) struct ModelConfig {
    // model specification 
    dim: i32,                               // transformers dimension                 
    hidden_dim: i32,                        // for the FFN layers (SWIGLU implementation)
    // other stuff of the model    
    n_heads: i32,                           // number of layers
    n_layers: i32,                          // number of query heads
    n_kv_heads: i32,                        // number of KV heads (for KV caching)
    // input specifications
    vocab_size: i32,                        // size of the overall vocab (usually 256 in byte-level)
    seq_len: i32,                           // max sequence length
}

