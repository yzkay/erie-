#[derive(Default)]
pub struct RunState {
    // the current wave of activations
    // again, the struct only keeps the position of the memory not hold the memory

    // stuff for non hidden dim
    pub x: usize,                               // activation at a current 'time' stamp             (dim, )
    pub xb: usize,                              // an activation at a current residual brand        (dim, )
    pub xb2: usize,                             // additional buffer just for dimensions in FFN.    (dim, )

    // other stuff for hidden dim stuff
    pub hb: usize,                              // buffer for hidden dim in FFN                     (hidden_dim, )         
    pub hb2: usize,                             // buffer for hidden dim in FFN (follows SWIGLU)    (hidden_dim, )

    // QKV
    pub q: usize,                               // query (dim, )
    pub k: usize,                               // key (kv_dim, )
    pub v: usize,                               // value (kv_dim, )
    
    // the rest 
    pub att_v: usize,                           // buffer for scores/attention values               (n_heads, seq_len)   
    pub logits: usize,                          // output logits

    // kv caching 
    pub key_cache: usize,                       //                                                  (layer, seq_len, kv_dim)
    pub value_cache: usize                      //                                                  (layer, seq_len, kv_dim)
}


