// Config::from_gguf

use std::path::Path;
use super::tiny_gguf::{Meta, TinyGguf};
use crate::model::design::layout::config::{Config, MAX_SEQ_LEN};
use crate::model::gguf::gguf_layout::GGUFLayoutType;

#[test]
fn reads_the_sizes() {
    let layout = TinyGguf::llama().parse("config-sizes").unwrap();
    let c = Config::from_gguf(&layout).unwrap();
    assert_eq!((c.dim, c.hidden_dim, c.n_layers), (64, 128, 2));
    assert_eq!((c.n_heads, c.n_kv_heads, c.head_dim), (4, 2, 16));
    assert_eq!((c.vocab_size, c.seq_len), (32, 16));
    assert_eq!(c.norm_eps, 1e-6);
}

#[test]
fn optional_keys_get_their_default() {
    let file = TinyGguf::llama()
        .without_meta("llama.attention.head_count_kv")
        .without_meta("llama.attention.layer_norm_rms_epsilon");
    let c = Config::from_gguf(&file.parse("config-defaults").unwrap()).unwrap();
    assert_eq!(c.n_kv_heads, 4);            // as many as the query heads
    assert_eq!(c.head_dim, 64 / 4);
    assert_eq!(c.norm_eps, 1e-5);
    assert_eq!(c.rope_base, 10000.0);

    // keys that are there win over the default
    let file = TinyGguf::llama()
        .meta("llama.attention.key_length", Meta::U32(32))
        .meta("llama.rope.freq_base", Meta::F32(500000.0));
    let c = Config::from_gguf(&file.parse("config-given").unwrap()).unwrap();
    assert_eq!((c.head_dim, c.rope_base), (32, 500000.0));
}

#[test]
fn the_context_is_capped() {
    let file = TinyGguf::llama().meta("llama.context_length", Meta::U32(131072));
    let c = Config::from_gguf(&file.parse("config-cap").unwrap()).unwrap();
    assert_eq!(c.seq_len, MAX_SEQ_LEN);
}

#[test]
fn bad_files_give_an_error() {
    let cases = [
        (TinyGguf::llama().without_meta("general.architecture"), "general.architecture"),
        (TinyGguf::llama().without_meta("llama.block_count"), "llama.block_count"),
        (TinyGguf::llama().meta("llama.block_count", Meta::Str("six")), "not a whole number"),
        (TinyGguf::llama().meta("llama.attention.head_count_kv", Meta::U32(3)), "can't share"),
        (TinyGguf::llama().without_tensor("token_embd.weight"), "token_embd.weight"),
    ];
    for (i, (file, expected)) in cases.into_iter().enumerate() {
        let error = Config::from_gguf(&file.parse(&format!("config-bad-{i}")).unwrap()).unwrap_err().to_string();
        assert!(error.contains(expected), "expected '{expected}', got '{error}'");
    }
}

// the downloaded models, skipped when they are not in main/io
#[test]
fn real_models() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("io");
    let expected = [
        ("stories15M", Config { dim: 288, hidden_dim: 768, n_layers: 6, n_heads: 6, n_kv_heads: 6, head_dim: 48,
            vocab_size: 32000, seq_len: 128, norm_eps: 1e-5, rope_base: 10000.0 }),
        ("Llama-3.2-1B-Instruct-Q4_0", Config { dim: 2048, hidden_dim: 8192, n_layers: 16, n_heads: 32, n_kv_heads: 8,
            head_dim: 64, vocab_size: 128256, seq_len: MAX_SEQ_LEN, norm_eps: 1e-5, rope_base: 500000.0 }),
    ];
    for (name, config) in expected {
        if !folder.join(format!("{name}.gguf")).exists() {
            println!("{name} is not downloaded, skipped");
            continue;
        }
        let layout = GGUFLayoutType::parse(folder.join(name).to_str().unwrap()).unwrap();
        assert_eq!(Config::from_gguf(&layout).unwrap(), config, "{name}");
    }
}
