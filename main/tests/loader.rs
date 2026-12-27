// Tests for loading a model file. Fill in the functions in this order:
//   1. ModelConfig::from_bytes          cargo test --test loader header
//   2. TransformerWeights::from_config  cargo test --test loader offsets
//   3. read_model                       cargo test --test loader file
//   4. the real stories15M.bin          cargo test --test loader stories15m -- --ignored

use std::fs;
use std::path::{Path, PathBuf};

use engine::config::{HEADER_BYTES, ModelConfig};
use engine::transformers::{TransformerWeights, read_model};

// File order: dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len.
// Every value is different, so mixing up two fields fails a test.
const TINY: [i32; 7] = [8, 12, 3, 4, 2, 10, 6];

// Floats after the header for TINY.
const TINY_SHARED_FLOATS: usize = 1588;
const TINY_SEPARATE_FLOATS: usize = 1588 + 10 * 8; // plus wcls (vocab_size * dim)

fn header(values: [i32; 7]) -> [u8; HEADER_BYTES] {
    let mut bytes = [0; HEADER_BYTES];
    for (chunk, value) in bytes.chunks_exact_mut(4).zip(values) {
        chunk.copy_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn tiny_config() -> ModelConfig {
    ModelConfig {
        dim: 8,
        hidden_dim: 12,
        n_layers: 3,
        n_heads: 4,
        n_kv_heads: 2,
        vocab_size: 10,
        seq_len: 6,
    }
}

fn assert_tiny_config(c: &ModelConfig) {
    assert_eq!(c.dim, 8, "dim");
    assert_eq!(c.hidden_dim, 12, "hidden_dim");
    assert_eq!(c.n_layers, 3, "n_layers");
    assert_eq!(c.n_heads, 4, "n_heads");
    assert_eq!(c.n_kv_heads, 2, "n_kv_heads");
    assert_eq!(c.vocab_size, 10, "vocab_size");
    assert_eq!(c.seq_len, 6, "seq_len");
}

/// A model file in the temp folder that is deleted when the test ends.
struct TempModel(PathBuf);

impl TempModel {
    /// Writes the header, then `floats` weights where weight number i has the value i.
    fn new(name: &str, values: [i32; 7], floats: usize) -> TempModel {
        let mut bytes = header(values).to_vec();
        for i in 0..floats {
            bytes.extend_from_slice(&(i as f32).to_le_bytes());
        }
        let path = std::env::temp_dir().join(format!("lm-metal-{}-{name}.bin", std::process::id()));
        fs::write(&path, bytes).unwrap();
        TempModel(path)
    }
}

impl Drop for TempModel {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

// 1. ModelConfig::from_bytes

#[test]
fn header_fields_are_read_in_file_order() {
    let (config, shared) = ModelConfig::from_bytes(&header(TINY));
    assert_tiny_config(&config);
    assert!(shared, "a positive vocab_size means shared output weights");
}

#[test]
fn header_negative_vocab_size_means_separate_output_weights() {
    let mut values = TINY;
    values[5] = -10;
    let (config, shared) = ModelConfig::from_bytes(&header(values));
    assert_tiny_config(&config);
    assert!(!shared, "a negative vocab_size means separate output weights");
}

// 2. TransformerWeights::from_config

#[test]
fn offsets_follow_the_file_layout() {
    let w = TransformerWeights::from_config(&tiny_config(), true);
    assert_eq!(w.token_embedding_table, 0, "token_embedding_table");
    assert_eq!(w.rms_att_weight, 80, "rms_att_weight");
    assert_eq!(w.wq, 104, "wq");
    assert_eq!(w.wk, 296, "wk");
    assert_eq!(w.wv, 392, "wv"); // wk and wv use n_kv_heads, so they are smaller than wq
    assert_eq!(w.wo, 488, "wo");
    assert_eq!(w.rms_ffn_weight, 680, "rms_ffn_weight");
    assert_eq!(w.w1, 704, "w1");
    assert_eq!(w.w2, 992, "w2");
    assert_eq!(w.w3, 1280, "w3");
    assert_eq!(w.rms_final_weight, 1568, "rms_final_weight");
}

#[test]
fn offsets_shared_output_weights_reuse_the_embeddings() {
    let w = TransformerWeights::from_config(&tiny_config(), true);
    assert_eq!(w.wcls, w.token_embedding_table);
}

#[test]
fn offsets_separate_output_weights_come_after_the_old_rope_tables() {
    let w = TransformerWeights::from_config(&tiny_config(), false);
    assert_eq!(w.wcls, 1588); // 1568 + dim (8) + the unused RoPE values (12)
}

// 3. read_model

#[test]
fn file_with_shared_weights_loads() {
    let file = TempModel::new("shared", TINY, TINY_SHARED_FLOATS);
    let (config, w, data) = read_model(&file.0).unwrap();
    assert_tiny_config(&config);
    assert_eq!(data.len(), TINY_SHARED_FLOATS);
    assert_eq!(data[0], 0.0, "the weights start right after the header");
    assert_eq!(data[w.wq], 104.0);
    assert_eq!(data[TINY_SHARED_FLOATS - 1], 1587.0);
    assert_eq!(w.wcls, 0);
}

#[test]
fn file_with_separate_output_weights_loads() {
    let mut values = TINY;
    values[5] = -10;
    let file = TempModel::new("separate", values, TINY_SEPARATE_FLOATS);
    let (config, w, data) = read_model(&file.0).unwrap();
    assert_tiny_config(&config);
    assert_eq!(data.len(), TINY_SEPARATE_FLOATS);
    assert_eq!(data[w.wcls], 1588.0);
}

#[test]
fn file_missing_is_an_error() {
    assert!(read_model(Path::new("no-such-model.bin")).is_err());
}

#[test]
fn file_of_ten_bytes_is_an_error() {
    let file = TempModel::new("short-header", TINY, 0);
    fs::write(&file.0, [0; 10]).unwrap();
    assert!(read_model(&file.0).is_err());
}

#[test]
fn file_with_missing_weights_is_an_error() {
    let file = TempModel::new("cut-off", TINY, TINY_SHARED_FLOATS - 1);
    assert!(read_model(&file.0).is_err());
}

// 4. The real model, expected at main/stories15M.bin

#[test]
#[ignore = "needs main/stories15M.bin"]
fn stories15m_loads() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("stories15M.bin");
    let (c, w, data) = read_model(&path).unwrap();

    assert_eq!(c.dim, 288, "dim");
    assert_eq!(c.hidden_dim, 768, "hidden_dim");
    assert_eq!(c.n_layers, 6, "n_layers");
    assert_eq!(c.n_heads, 6, "n_heads");
    assert_eq!(c.n_kv_heads, 6, "n_kv_heads");
    assert_eq!(c.vocab_size, 32000, "vocab_size");
    assert_eq!(c.seq_len, 256, "seq_len");

    assert_eq!(data.len(), 15_204_000);
    assert_eq!(w.wq, 9_217_728);
    assert_eq!(w.rms_final_weight, 15_191_424);
    assert_eq!(w.wcls, 0);

    // First value of three tensors, to about six digits.
    for (name, offset, expected) in [
        ("token_embedding_table", w.token_embedding_table, -0.0598246_f32),
        ("wq", w.wq, 0.0396327),
        ("rms_final_weight", w.rms_final_weight, 7.676849),
    ] {
        let got = data[offset];
        assert!((got - expected).abs() < 1e-5, "{name}: got {got}, expected {expected}");
    }
}
