// the .gguf tokenizer: same tokens as the old one, and the streaming decoder

use std::path::Path;
use super::tiny_gguf::TinyGguf;
use crate::legacy::tokenizer::Tokenizer as OldTokenizer;
use crate::model::design::inference::tokenizer::{Decoder, Tokenizer};
use crate::model::gguf::gguf_layout::GGUFLayoutType;

// None when the file is not downloaded
fn open(name: &str) -> Option<Tokenizer> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("io").join(format!("{name}.gguf"));
    if !path.exists() {
        println!("{name} is not downloaded, skipped");
        return None;
    }
    let layout = GGUFLayoutType::parse(path.with_extension("").to_str().unwrap()).unwrap();
    Some(Tokenizer::from_gguf(&layout).unwrap())
}

// decodes the way generate does: one token at a time
fn stream(tokenizer: &Tokenizer, ids: &[usize]) -> String {
    let mut decoder = Decoder::new();
    ids.iter().map(|&id| decoder.push(tokenizer, id)).collect()
}

const TEXTS: [&str; 7] = [
    "Once upon a time",
    "Tim's dog, Max, ran.\nThe end.",
    "café naïve 日本語 🙂",
    "1234567 + 89 = ?",
    "a",
    "Lily and Ben were friends. They liked to play in the park.",
    "two  spaces  inside",
];

#[test]
fn same_tokens_as_the_old_tokenizer() {
    let Some(tokenizer) = open("stories15M") else { return };
    let old_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("io/tokenizer.bin");
    let Ok(old) = OldTokenizer::build_tokenizer(old_path.to_str().unwrap(), 32000) else { return };
    for text in TEXTS {
        assert_eq!(tokenizer.encode(text).unwrap(), old.encode(text, true, false), "{text:?}");
    }
    assert_eq!((tokenizer.bos(), tokenizer.eos()), (1, 2));
}

#[test]
fn streaming_gives_back_the_text() {
    for name in ["stories15M", "Llama-3.2-1B-Instruct-Q4_0"] {
        let Some(tokenizer) = open(name) else { continue };
        for text in TEXTS {
            let ids = tokenizer.encode(text).unwrap();
            assert_eq!(ids[0], tokenizer.bos(), "{name}");
            // no broken emoji, no space in front, bos not shown
            assert_eq!(stream(&tokenizer, &ids), text, "{name}");
        }
    }
}

#[test]
fn an_emoji_waits_for_all_of_its_tokens() {
    let Some(tokenizer) = open("stories15M") else { return };
    let ids = tokenizer.encode("🙂").unwrap();
    // bos, the space, then 4 byte tokens
    assert_eq!(ids.len(), 6);
    let mut decoder = Decoder::new();
    let pieces: Vec<String> = ids.iter().map(|&id| decoder.push(&tokenizer, id)).collect();
    assert_eq!(pieces, ["", "", "", "", "", "🙂"]);
}

#[test]
fn a_file_without_a_tokenizer_is_an_error() {
    let layout = TinyGguf::llama().parse("no-tokenizer").unwrap();
    let error = Tokenizer::from_gguf(&layout).err().unwrap().to_string();
    assert!(error.starts_with("could not load the model: can't read the tokenizer"), "{error}");
}
