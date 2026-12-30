// loading a whole Llama, and the checks of forward that come before any math

use std::path::Path;
use super::tiny_gguf::{Meta, TinyGguf};
use crate::model::design::backend::cpu::Cpu;
use crate::model::design::layout::families::llama_layouts::Llama;
use crate::model::design::layout::model_layout::{load_model, Model, ModelInfo};
use crate::model::gguf::gguf_layout::GGUFLayoutType;

#[test]
fn a_tiny_llama_loads() {
    let layout = TinyGguf::llama().parse("load-tiny").unwrap();
    let model = load_model(&layout, Cpu).unwrap();
    assert_eq!(*model.info(), ModelInfo {
        name: "tiny".into(), architecture: "llama".into(), layers: 2, context: 16, vocab_size: 32,
    });
}

#[test]
fn the_layout_can_go_after_loading() {
    let layout = TinyGguf::llama().parse("load-drop").unwrap();
    let model = Llama::load(&layout, Cpu).unwrap();
    // the tensors keep the file open through the Arc
    drop(layout);
    assert_eq!(model.info().layers, 2);
}

#[test]
fn without_output_weight_the_embedding_is_used() {
    let layout = TinyGguf::llama().without_tensor("output.weight").parse("load-shared").unwrap();
    assert!(Llama::load(&layout, Cpu).is_ok());
}

#[test]
fn other_architectures_are_refused() {
    let layout = TinyGguf::llama().meta("general.architecture", Meta::Str("qwen3")).parse("load-qwen").unwrap();
    let error = load_model(&layout, Cpu).err().unwrap().to_string();
    assert_eq!(error, "could not load the model: qwen3 models are not supported yet");
}

#[test]
fn forward_checks_its_input_first() {
    let layout = TinyGguf::llama().parse("load-forward-checks").unwrap();
    let mut model = load_model(&layout, Cpu).unwrap();
    // context 16, vocab 32
    let cases: [(&[usize], usize, &str); 4] = [
        (&[], 0, "no tokens given"),
        (&[1], 16, "position 16 is past the end of the context (16 tokens)"),
        (&[1, 1], 15, "position 16 is past the end"),
        (&[1, 32], 0, "token 32 is not in the vocab"),
    ];
    for (tokens, pos, expected) in cases {
        let error = model.forward(tokens, pos).err().unwrap().to_string();
        assert!(error.contains(expected), "expected '{expected}', got '{error}'");
        assert!(error.starts_with("could not run the model"));
    }
}

// a correct call reaches the backend: the first thing it does is the embedding
#[test]
#[should_panic(expected = "not yet implemented: get_row")]
fn forward_starts_with_the_embedding() {
    let layout = TinyGguf::llama().parse("load-forward").unwrap();
    let mut model = load_model(&layout, Cpu).unwrap();
    let _ = model.forward(&[1, 2, 3], 0);
}

// the downloaded models, skipped when they are not in main/io
#[test]
fn real_models() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("io");
    // name, and the error it gives, None if it loads
    let models = [
        ("stories15M", None),
        ("stories15M-q4_0", None),
        ("tinyllama-1.1b-chat-v1.0.Q4_0", Some("output.weight is GGML_TYPE_Q6_K, lmt can't read that yet")),
        ("Llama-3.2-1B-Instruct-Q4_0", Some("token_embd.weight is GGML_TYPE_Q6_K, lmt can't read that yet")),
    ];
    for (name, expected) in models {
        if !folder.join(format!("{name}.gguf")).exists() {
            println!("{name} is not downloaded, skipped");
            continue;
        }
        let layout = GGUFLayoutType::parse(folder.join(name).to_str().unwrap()).unwrap();
        match (load_model(&layout, Cpu), expected) {
            (Ok(model), None) => {
                let info = model.info();
                assert_eq!((info.layers, info.vocab_size), (6, 32000), "{name}");
            }
            (Err(error), Some(expected)) => assert!(error.to_string().contains(expected), "{name}: {error}"),
            (Ok(_), Some(expected)) => panic!("{name} loaded, expected: {expected}"),
            (Err(error), None) => panic!("{name}: {error}"),
        }
    }
}
