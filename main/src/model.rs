// every folder in model/ gets a block here, with one line per file in it
pub mod gguf {
    pub mod gguf;
    pub mod gguf_layout;
    pub mod gguf_utils;
    #[cfg(test)]
    mod tests {
        mod parse;          // gguf/tests/parse.rs
    }
}
