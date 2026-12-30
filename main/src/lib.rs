pub mod error;      // the errors, used by both engines
pub mod model;      // the new engine: GGUF, the parts, the backends
pub mod legacy;     // the old engine (the llama2.c port), the answer key for the new one
