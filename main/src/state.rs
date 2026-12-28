pub(crate) struct RunState {
    // the current wave of activations
    // again, the struct only keeps the position of the memory not hold the memory

    // stuff for non hidden dim
    x: usize,                               // activation at a current 'time' stamp             (dim, )
    xb: usize,                              // an activation at a current residual brand        (dim, )
    xb2: usize,                             // additional buffer just for dimensions in FFN.    (dim, )

    // other stuff for hidden dim stuff
    hb: usize,                              // buffer for hidden dim in FFN                     (hidden_dim, )         
    hb2: usize,                             // buffer for hidden dim in FFN (follows SWIGLU)    (hidden_dim, )

    // QKV
    q: usize,                               // query (dim, )
    k: usize,                               // key (dim, )
    v: usize,                               // value (dim, )
    
    // the rest 
    att_v: usize,                           // buffer for scores/attention values               (n_heads, seq_len)   
    logits: usize,                          // output logits

    // kv caching 
    key_cache: usize,                       //                                                  (layer, seq_len, dim)
    value_cache: usize                      //                                                  (layer, seq_len, dim)
}


impl Default for RunState {
    fn default() -> Self {
        Self {
            x: 0,
            xb: 0,
            xb2: 0,
            hb: 0,
            hb2: 0,
            q: 0,
            k: 0,
            v: 0,
            att_v: 0,
            logits: 0,
            key_cache: 0,
            value_cache: 0,
        }
    }
}
