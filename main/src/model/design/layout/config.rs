// layout of the config 

pub struct Config {
    pub dim: usize, 
    pub hidden_dim: usize, 
    pub n_layers: usize,
    pub n_heads: usize, 
    pub n_kv_heads: usize,
    pub head_dim: usize,        // from the file, otherwise dim / n_heads
    pub vocab_size: usize,
    pub seq_len: usize,         // our limit, Llama 3.2 says 131072 (8.6 GB of KV cache)
    pub norm_eps: f32, 
    pub rope_base: f32,
}