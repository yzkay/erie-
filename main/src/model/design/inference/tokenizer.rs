// text <-> token ids, for .gguf files
// the vocab and the rules come from the file, shimmytok does the BPE (llama and gpt2 kinds)
// it only reads the metadata, never the tensors, and runs on the CPU outside forward

use crate::error::ModelError;
use crate::model::gguf::gguf_layout::GGUFLayoutType;

pub struct Tokenizer {
    inner: shimmytok::Tokenizer,
    // the llama kind (sentencepiece) puts a space in front of the text, decode gives it back
    space_in_front: bool,
}

impl Tokenizer {
    // reads the tokenizer from the start of the file, through the mmap: no second open, no copy of the file
    pub fn from_gguf(layout: &GGUFLayoutType) -> Result<Self, ModelError> {
        let inner = shimmytok::Tokenizer::from_bytes(&layout.mmap)
            .map_err(|e| ModelError::Load(format!("can't read the tokenizer: {e}")))?;
        let space_in_front = inner.model_type() == "llama";
        Ok(Tokenizer { inner, space_in_front })
    }

    /// text -> token ids, with bos in front
    pub fn encode(&self, text: &str) -> Result<Vec<usize>, ModelError> {
        let ids = self.inner.encode(text, true)
            .map_err(|e| ModelError::Forward(format!("can't encode the text: {e}")))?;
        Ok(ids.into_iter().map(|id| id as usize).collect())
    }

    /// the token in front of every text
    pub fn bos(&self) -> usize {
        self.inner.bos_token() as usize
    }

    /// the token the model writes when the text is done
    pub fn eos(&self) -> usize {
        self.inner.eos_token() as usize
    }
}

/// turns token ids back into text one at a time, while they are generated
/// make a new one for every text, so the space in front is dropped again
pub struct Decoder {
    // tokens that are not printed yet: half of a character like an emoji
    pending: Vec<u32>,
    at_start: bool,
}

impl Decoder {
    pub fn new() -> Self {
        Decoder { pending: Vec::new(), at_start: true }
    }

    /// the text that is ready to print after this token, often a word, sometimes nothing
    pub fn push(&mut self, tokenizer: &Tokenizer, token: usize) -> String {
        self.pending.push(token as u32);
        // true: bos and eos are not shown
        let mut text = tokenizer.inner.decode(&self.pending, true).unwrap_or_default();
        // an emoji is 4 byte tokens, alone each one is a broken character.
        // wait for the rest, but at most 4 tokens, a character is never longer
        if text.ends_with('\u{FFFD}') && self.pending.len() < 4 {
            return String::new();
        }
        self.pending.clear();
        if self.at_start && !text.is_empty() {
            self.at_start = false;
            if tokenizer.space_in_front && text.starts_with(' ') {
                text.remove(0);
            }
        }
        text
    }
}
