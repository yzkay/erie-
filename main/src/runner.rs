// what generate and chat run on: the old engine for a .bin file, the new one for a .gguf file
// from the outside both look the same: encode, forward, decode one token at a time

use engine::legacy::{tokenizer::Tokenizer as BinTokenizer, transformers::Transformer};
use engine::model::design::backend::cpu::Cpu;
use engine::model::design::inference::tokenizer::{Decoder, Tokenizer as GgufTokenizer};
use engine::model::design::layout::model_layout::{load_model, Model};
use engine::model::gguf::gguf_layout::GGUFLayoutType;
use std::io;

pub enum Runner {
    // llama2.c: the weights in the .bin, the vocab in tokenizer.bin
    Bin { transformer: Transformer, tokenizer: BinTokenizer },
    // everything comes from one .gguf file
    Gguf { model: Box<dyn Model>, tokenizer: GgufTokenizer, decoder: Decoder },
}

impl Runner {
    /// opens io_dir/name. the end of the name decides the engine
    pub fn open(io_dir: &str, name: &str, tokenizer_path: &str) -> Result<Runner, String> {
        if let Some(stem) = name.strip_suffix(".gguf") {
            // parse looks in ./main/io by itself, unless it gets a full path
            let dir = std::fs::canonicalize(io_dir).map_err(|e| format!("can't open {io_dir}: {e}"))?;
            let layout = GGUFLayoutType::parse(&dir.join(stem).to_string_lossy())?;
            let tokenizer = GgufTokenizer::from_gguf(&layout)?;
            let model = load_model(&layout, Cpu)?;
            return Ok(Runner::Gguf { model, tokenizer, decoder: Decoder::new() });
        }
        let transformer = Transformer::build_transformer(&format!("{io_dir}/{name}"))
            .map_err(|e| format!("can't load the model {name}: {e}"))?;
        let tokenizer = BinTokenizer::build_tokenizer(tokenizer_path, transformer.vocab_size())
            .map_err(|e| format!("can't load the tokenizer {tokenizer_path}: {e}"))?;
        Ok(Runner::Bin { transformer, tokenizer })
    }

    /// how many tokens fit in the KV cache
    pub fn seq_len(&self) -> usize {
        match self {
            Runner::Bin { transformer, .. } => transformer.seq_len(),
            Runner::Gguf { model, .. } => model.info().context,
        }
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            Runner::Bin { transformer, .. } => transformer.vocab_size(),
            Runner::Gguf { model, .. } => model.info().vocab_size,
        }
    }

    /// the token that ends an answer in chat
    pub fn eos(&self) -> usize {
        match self {
            Runner::Bin { .. } => 2,
            Runner::Gguf { tokenizer, .. } => tokenizer.eos(),
        }
    }

    /// true if the model is done with the text.
    /// the .bin stories models write bos (1) between stories, so that one is kept as it was
    pub fn is_end(&self, token: usize) -> bool {
        match self {
            Runner::Bin { .. } => token == 1,
            Runner::Gguf { tokenizer, .. } => token == tokenizer.bos() || token == tokenizer.eos(),
        }
    }

    /// text -> token ids, with bos in front
    pub fn encode(&self, text: &str) -> io::Result<Vec<usize>> {
        match self {
            Runner::Bin { tokenizer, .. } => Ok(tokenizer.encode(text, true, false)),
            Runner::Gguf { tokenizer, .. } => tokenizer.encode(text).map_err(io::Error::other),
        }
    }

    /// runs one token at pos, gives the logits for the token after it
    pub fn forward(&mut self, token: usize, pos: usize) -> io::Result<&[f32]> {
        match self {
            Runner::Bin { transformer, .. } => Ok(transformer.forward(token, pos)),
            Runner::Gguf { model, .. } => model.forward(&[token], pos).map_err(io::Error::other),
        }
    }

    /// runs tokens whose logits are not needed (a prompt), from pos on.
    /// the new engine does them in one call
    pub fn read(&mut self, tokens: &[usize], pos: usize) -> io::Result<()> {
        match self {
            Runner::Bin { transformer, .. } => {
                for (i, &token) in tokens.iter().enumerate() {
                    transformer.forward(token, pos + i);
                }
            }
            Runner::Gguf { model, .. } => {
                if !tokens.is_empty() {
                    model.forward(tokens, pos).map_err(io::Error::other)?;
                }
            }
        }
        Ok(())
    }

    /// call before a new text (an answer in chat): its first space is dropped again
    pub fn new_text(&mut self) {
        if let Runner::Gguf { decoder, .. } = self {
            *decoder = Decoder::new();
        }
    }

    /// the text of next, which comes after token.
    /// bytes and not a String, because the old tokenizer can give half of a character
    pub fn decode(&mut self, token: usize, next: usize) -> Vec<u8> {
        match self {
            Runner::Bin { tokenizer, .. } => tokenizer.decode(token, next).to_vec(),
            Runner::Gguf { tokenizer, decoder, .. } => decoder.push(tokenizer, next).into_bytes(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::model::design::inference::sampler::sample_argmax;

    const IO: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/io");
    const TOKENIZER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/io/tokenizer.bin");

    // the first steps tokens of the most likely text, None if the model is not downloaded
    fn greedy(name: &str, prompt: &str, steps: usize) -> Option<String> {
        if !std::path::Path::new(IO).join(name).exists() {
            println!("{name} is not downloaded, skipped");
            return None;
        }
        let mut runner = Runner::open(IO, name, TOKENIZER).unwrap();
        let prompt = runner.encode(prompt).unwrap();
        let (mut token, mut text) = (prompt[0], vec![]);
        for pos in 0..steps {
            // every token goes through the model, also the prompt: that fills the KV cache
            let logits = runner.forward(token, pos).unwrap();
            let next = match prompt.get(pos + 1) {
                Some(&known) => known,
                None => sample_argmax(logits),
            };
            if runner.is_end(next) {
                break;
            }
            text.extend(runner.decode(token, next));
            token = next;
        }
        Some(String::from_utf8(text).unwrap())
    }

    #[test]
    fn gguf_and_bin_write_the_same_story() {
        let (Some(bin), Some(gguf)) = (greedy("stories15M.bin", "Once upon a time", 60), greedy("stories15M.gguf", "Once upon a time", 60)) else { return };
        assert!(bin.starts_with("Once upon a time, there was"), "{bin}");
        assert_eq!(gguf, bin);
    }

    #[test]
    fn q4_0_writes_a_story_too() {
        let Some(text) = greedy("stories15M-q4_0.gguf", "Once upon a time", 40) else { return };
        assert!(text.starts_with("Once upon a time, there was"), "{text}");
    }

    // only opened, not run: a 1B model is slow in a debug build
    #[test]
    fn tinyllama_and_llama_3_2_open() {
        for (name, seq_len, vocab_size, eos) in [
            ("tinyllama-1.1b-chat-v1.0.Q4_0.gguf", 2048, 32000, 2),
            ("Llama-3.2-1B-Instruct-Q4_0.gguf", 4096, 128256, 128009),
        ] {
            if !std::path::Path::new(IO).join(name).exists() {
                continue;
            }
            let runner = Runner::open(IO, name, TOKENIZER).unwrap();
            assert_eq!((runner.seq_len(), runner.vocab_size(), runner.eos()), (seq_len, vocab_size, eos), "{name}");
        }
    }
}
