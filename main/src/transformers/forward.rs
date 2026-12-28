// the forward pass

use super::Transformer;

impl Transformer { 
    pub fn forward(&mut self, token: usize, pos: usize) {
        // short hand for convenience
        let p = self.config;
        let w = self.transformer_weight;
        let s = self.run_state;
        // x i the weight itself 
        let x = s.x;
        // get the other stuff in config
        let dim = p.dim;
        let kv_dim = (p.dim * p.n_kv_heads) / p.n_heads;
        let kv_mul = p.n_heads / p.n_kv_heads;
        let hidden_dim = p.hidden_dim;
        let head_size = dim / p.n_heads;

        // copy the token embedding into x
        // recall that the token_embedding_table is technically 
        content_row = w.token_embedding_table + (token * dim)
    }   
    // forward all for MHA architecture
    fn forward_all(&mut self) {

    }
}
