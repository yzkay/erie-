// every folder in model/ gets a block here, with one line per file in it
// a file that is not named here does not exist for Rust

// reads a .gguf file
pub mod gguf {
    pub mod gguf;
    pub mod gguf_layout;
    pub mod gguf_utils;
    #[cfg(test)]
    mod tests {
        mod parse;          // gguf/tests/parse.rs
    }
}

// the new model structure, see notes.md
pub mod design {
    // the parts a model is built from
    pub mod layout {
        pub mod attention;
        pub mod block;
        pub mod config;
        pub mod ffn;
        pub mod model_layout;
        pub mod tensor;
        // one file per model family, each with its own struct
        pub mod families {
            pub mod deepseek_layouts;
            pub mod llama_layouts;
            pub mod mistral_layouts;
            pub mod qwen_layouts;
        }
    }
    // how the math runs: Cpu now, Metal later
    pub mod backend {
        pub mod backend;
        pub mod cpu;
        pub mod simd;       // the inner loops of cpu.rs, with NEON
    }
    #[cfg(test)]
    mod tests {
        mod tiny_gguf;      // builds small gguf files for the tests below
        mod backend;        // design/tests/backend.rs
        mod config;
        mod block;
        mod load;
        mod sampler;
        mod tokenizer;
    }
    // running a model
    pub mod inference {
        pub mod cli;
        pub mod forward;
        pub mod sampler;    // logits -> the next token
        pub mod tokenizer;  // text <-> token ids, with shimmytok
    }
}

pub mod latent {
    pub mod src;
}
