// Llama 2, Llama 3, TinyLlama, stories15M, Mistral 7B
// they differ in numbers from the file, never in code

use crate::error::ModelError;
use crate::model::design::backend::backend::{Backend, RopeStyle};
use crate::model::design::layout::attention::load_rope_freqs;
use crate::model::design::layout::basic::{Embedding, Linear, RmsNorm};
use crate::model::design::layout::block::Block;
use crate::model::design::layout::config::Config;
use crate::model::design::layout::model_layout::{Model, ModelInfo};
use crate::model::gguf::gguf_layout::GGUFLayoutType;

pub struct Llama<B: Backend> {
    backend: B,
    info: ModelInfo,
    config: Config,
    embedding: Embedding<B>,
    blocks: Vec<Block<B>>,
    norm: RmsNorm<B>,
    output: Linear<B>,
    // passed from part to part
    x: B::Buffer,           // dim, the residual
    xb: B::Buffer,          // dim
    xb2: B::Buffer,         // dim
    logits: B::Buffer,      // vocab_size
}

impl<B: Backend> Llama<B> {
    pub fn load(layout: &GGUFLayoutType, mut backend: B) -> Result<Self, ModelError> {
        let c = Config::from_gguf(layout)?;
        let b = &mut backend;

        // calculated once, every layer gets the same
        let freqs = load_rope_freqs(layout, &c)?;

        let embedding = Embedding::load(b, layout, "token_embd.weight", c.dim, c.vocab_size)?;
        let mut blocks = Vec::with_capacity(c.n_layers);
        for i in 0..c.n_layers {
            blocks.push(Block::load(b, layout, &c, i, &freqs, RopeStyle::Interleaved)?);
        }
        let norm = RmsNorm::load(b, layout, "output_norm.weight", c.dim, c.norm_eps)?;
        // Llama 3.2 has no output.weight, it uses the embedding again
        let output_name = match layout.has_tensor("output.weight") {
            true => "output.weight",
            false => "token_embd.weight",
        };
        let output = Linear::load(b, layout, output_name, c.dim, c.vocab_size)?;

        let info = ModelInfo {
            name: layout.header.get_str("general.name").unwrap_or("unnamed").to_string(),
            architecture: "llama".to_string(),
            layers: c.n_layers,
            context: c.seq_len,
            vocab_size: c.vocab_size,
        };
        Ok(Llama {
            x: b.buffer(c.dim),
            xb: b.buffer(c.dim),
            xb2: b.buffer(c.dim),
            logits: b.buffer(c.vocab_size),
            info,
            config: c,
            embedding,
            blocks,
            norm,
            output,
            backend,
        })
    }
}

impl<B: Backend> Model for Llama<B> {
    fn forward(&mut self, tokens: &[usize], pos: usize) -> Result<&[f32], ModelError> {
        // check everything first, so a wrong call changes nothing
        if tokens.is_empty() {
            return Err(ModelError::Forward("no tokens given".to_string()));
        }
        if pos + tokens.len() > self.config.seq_len {
            return Err(ModelError::Forward(format!(
                "position {} is past the end of the context ({} tokens)",
                pos + tokens.len() - 1, self.config.seq_len)));
        }
        if let Some(token) = tokens.iter().find(|&&token| token >= self.config.vocab_size) {
            return Err(ModelError::Forward(format!("token {token} is not in the vocab")));
        }

        let b = &mut self.backend;
        for (i, &token) in tokens.iter().enumerate() {
            self.embedding.forward(b, token, &mut self.x);
            for block in &mut self.blocks {
                block.forward(b, &mut self.x, &mut self.xb, &mut self.xb2, pos + i);
            }
        }
        // only the last token needs logits, the output matrix is the biggest one
        self.norm.forward(b, &self.x, &mut self.xb);
        self.output.forward(b, &self.xb, &mut self.logits);

        // Cpu: everything already ran. Metal: until here it was only written down, now it runs
        b.finish()?;
        Ok(B::view(&self.logits))
    }

    fn info(&self) -> &ModelInfo {
        &self.info
    }
}
