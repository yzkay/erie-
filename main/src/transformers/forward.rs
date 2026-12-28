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
        // recall that the token_embedding_table is technically a position
        // token*dim should give the first row after config
        let content_row = w.token_embedding_table + (token * dim);
        // do the copying
        
    }   
    // forward all for MHA architecture
    fn forward_all(&mut self, crit: usize)  {
        for i in 0..crit {

        }
    }  
    // parallel computing to be done in here
    fn handle_MHA(&mut self, crit: usize) {

    }
}
