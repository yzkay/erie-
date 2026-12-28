// the forward pass

use super::Transformer;

impl Transformer { 
    pub fn forward(&mut self, token: usize, pos: usize) {
        // short hand for convenience
        let p = self.config;
        let w = self.transformer_weight;
        let s = self.run_state;
        let dim = self.di
    }   
    // forward all for MHA architecture
    fn forward_all() {

    }
}
