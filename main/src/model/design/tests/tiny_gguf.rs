// builds tiny gguf files for the tests, so they don't need a downloaded model
//   let layout = TinyGguf::llama().parse("name").unwrap();
// tiny_llama is a complete Llama: dim 64, hidden 128, 2 layers, 4 heads, 2 kv heads, vocab 32, context 16

use std::{env, fs, process};
use crate::error::ReaderError;
use crate::model::gguf::gguf_layout::GGUFLayoutType;

pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q4_0: u32 = 2;
pub const Q4_1: u32 = 3;
pub const Q8_0: u32 = 8;
pub const Q6_K: u32 = 14;

pub enum Meta {
    U32(u32),
    F32(f32),
    Str(&'static str),
}

pub struct TinyGguf {
    metadata: Vec<(String, Meta)>,
    tensors: Vec<(String, Vec<u64>, u32)>,      // name, dimensions (row length first), type
}

impl TinyGguf {
    pub fn new() -> TinyGguf {
        TinyGguf { metadata: Vec::new(), tensors: Vec::new() }
    }

    // a key that is already there is replaced, so a test can change one value
    pub fn meta(mut self, key: &str, value: Meta) -> TinyGguf {
        self.metadata.retain(|(k, _)| k != key);
        self.metadata.push((key.to_string(), value));
        self
    }

    pub fn without_meta(mut self, key: &str) -> TinyGguf {
        self.metadata.retain(|(k, _)| k != key);
        self
    }

    // a tensor that is already there is replaced
    pub fn tensor(mut self, name: &str, dimensions: &[u64], type_id: u32) -> TinyGguf {
        self.tensors.retain(|(n, _, _)| n != name);
        self.tensors.push((name.to_string(), dimensions.to_vec(), type_id));
        self
    }

    pub fn without_tensor(mut self, name: &str) -> TinyGguf {
        self.tensors.retain(|(n, _, _)| n != name);
        self
    }

    pub fn llama() -> TinyGguf {
        let (dim, hidden, kv_dim, vocab) = (64, 128, 32, 32);
        let mut file = TinyGguf::new()
            .meta("general.architecture", Meta::Str("llama"))
            .meta("general.name", Meta::Str("tiny"))
            .meta("llama.embedding_length", Meta::U32(dim as u32))
            .meta("llama.feed_forward_length", Meta::U32(hidden as u32))
            .meta("llama.block_count", Meta::U32(2))
            .meta("llama.attention.head_count", Meta::U32(4))
            .meta("llama.attention.head_count_kv", Meta::U32(2))
            .meta("llama.context_length", Meta::U32(16))
            .meta("llama.attention.layer_norm_rms_epsilon", Meta::F32(1e-6))
            .tensor("token_embd.weight", &[dim, vocab], Q4_0)
            .tensor("output_norm.weight", &[dim], F32)
            .tensor("output.weight", &[dim, vocab], Q8_0);
        for i in 0..2 {
            file = file
                .tensor(&format!("blk.{i}.attn_norm.weight"), &[dim], F32)
                .tensor(&format!("blk.{i}.attn_q.weight"), &[dim, dim], Q4_0)
                .tensor(&format!("blk.{i}.attn_k.weight"), &[dim, kv_dim], Q4_0)
                .tensor(&format!("blk.{i}.attn_v.weight"), &[dim, kv_dim], Q4_0)
                .tensor(&format!("blk.{i}.attn_output.weight"), &[dim, dim], Q4_0)
                .tensor(&format!("blk.{i}.ffn_norm.weight"), &[dim], F32)
                .tensor(&format!("blk.{i}.ffn_gate.weight"), &[dim, hidden], Q4_0)
                .tensor(&format!("blk.{i}.ffn_up.weight"), &[dim, hidden], Q4_0)
                .tensor(&format!("blk.{i}.ffn_down.weight"), &[hidden, dim], Q4_0);
        }
        file
    }

    // the whole file as bytes, every tensor full of zeros
    pub fn bytes(&self) -> Vec<u8> {
        let mut file = Vec::new();
        file.extend(b"GGUF");
        file.extend(3u32.to_le_bytes());
        file.extend((self.tensors.len() as u64).to_le_bytes());
        file.extend((self.metadata.len() as u64).to_le_bytes());
        for (key, value) in &self.metadata {
            add_string(&mut file, key);
            match value {
                Meta::U32(n) => { file.extend(4u32.to_le_bytes()); file.extend(n.to_le_bytes()); }
                Meta::F32(n) => { file.extend(6u32.to_le_bytes()); file.extend(n.to_le_bytes()); }
                Meta::Str(text) => { file.extend(8u32.to_le_bytes()); add_string(&mut file, text); }
            }
        }
        let mut offset = 0u64;
        for (name, dimensions, type_id) in &self.tensors {
            add_string(&mut file, name);
            file.extend((dimensions.len() as u32).to_le_bytes());
            for d in dimensions {
                file.extend(d.to_le_bytes());
            }
            file.extend(type_id.to_le_bytes());
            file.extend(offset.to_le_bytes());
            offset = (offset + size(dimensions, *type_id) + 31) / 32 * 32;
        }
        while file.len() % 32 != 0 {
            file.push(0);
        }
        file.resize(file.len() + offset as usize, 0);
        file
    }

    // writes the file to a temporary place and parses it
    // every test needs its own name, because tests run at the same time
    pub fn parse(&self, name: &str) -> Result<GGUFLayoutType, ReaderError> {
        let path = env::temp_dir().join(format!("lmt-tiny-{}-{name}", process::id()));
        let file = format!("{}.gguf", path.display());
        fs::write(&file, self.bytes()).unwrap();
        let result = GGUFLayoutType::parse(path.to_str().unwrap());
        fs::remove_file(&file).unwrap();
        result
    }
}

fn add_string(file: &mut Vec<u8>, text: &str) {
    file.extend((text.len() as u64).to_le_bytes());
    file.extend(text.as_bytes());
}

fn size(dimensions: &[u64], type_id: u32) -> u64 {
    let weights: u64 = dimensions.iter().product();
    let (block_weights, block_bytes) = match type_id {
        F32 => (1, 4),
        F16 => (1, 2),
        Q4_0 => (32, 18),
        Q4_1 => (32, 20),
        Q8_0 => (32, 34),
        Q6_K => (256, 210),
        other => panic!("tiny_gguf doesn't know type {other}"),
    };
    weights / block_weights * block_bytes
}
