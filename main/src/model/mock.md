# Vision: how Llama 2 is defined in the end

Where the structure is heading once Metal, several tokens per pass and guessing are in.
Not checked by a compiler. It's the target, so every step until then moves toward it.

## The idea

```
families/llama.rs   WHAT Llama computes, in which order           about 80 lines, written once
parts/              Embedding, Linear, RmsNorm, Attention,        shared by every family
                    FeedForward, Block
backend/            HOW it runs: Cpu or Metal                     written once per device
session.rs          text in, text out: tokenizer, sampler,        knows nothing about layers
                    position, chat
```

A family never says "CPU" or "GPU", and a backend never says "Llama".
Llama on Metal is not a second struct, it's `Llama<Metal>`.

## families/llama.rs: the whole definition of Llama 2

```rust
/// Llama 2 (7B, 13B, 70B), and also Llama 3, TinyLlama, stories15M, Mistral 7B.
/// They differ in numbers from the file, never in code.
pub struct Llama<B: Backend> {
    backend: B,
    embedding: Embedding<B>,
    blocks: Vec<Block<B>>,
    norm: RmsNorm<B>,
    output: Linear<B>,
    act: Activations<B>,        // x, xb, xb2, logits: one row per token of a pass
}

impl<B: Backend> Llama<B> {
    pub fn load(file: &Gguf, mut backend: B, limits: &Limits) -> Result<Self, ModelError> {
        // Llama 2 7B: dim 4096, hidden 11008, 32 layers, 32 heads, 32 kv heads,
        //             vocab 32000, context 4096, rope base 10000, eps 1e-5
        let c = Config::from_gguf(file, limits)?;
        let rope = Rope::new(&c, RopeStyle::Interleaved, file.optional("rope_freqs.weight"));
        let b = &mut backend;

        Ok(Llama {
            embedding: Embedding::load(b, file, "token_embd.weight")?,
            blocks: (0..c.n_layers)
                .map(|i| Block::load(b, file, &c, &rope, i))
                .collect::<Result<_, _>>()?,
            norm: RmsNorm::load(b, file, "output_norm.weight", c.norm_eps)?,
            // Llama 3.2 has no output matrix, it uses the embedding again
            output: Linear::load(b, file, "output.weight")
                .or_else(|_| Linear::load(b, file, "token_embd.weight"))?,
            act: Activations::new(b, &c, limits.tokens_per_pass),
            backend,
        })
    }
}

impl<B: Backend> Model for Llama<B> {
    fn forward(&mut self, tokens: &[u32], pos: usize, wanted: Logits) -> Result<&[f32], ModelError> {
        let (b, a) = (&mut self.backend, &mut self.act);

        self.embedding.forward(b, tokens, &mut a.x);
        for block in &mut self.blocks {
            block.forward(b, a, pos);
        }
        self.norm.forward(b, &a.x, &mut a.xb);
        // usually only the last row: the output matrix is the biggest one
        self.output.forward_rows(b, &a.xb, wanted.rows(tokens.len()), &mut a.logits);

        // CPU: everything already ran. Metal: until here it was only written down, now it runs
        b.finish()?;
        Ok(B::view(&a.logits))
    }

    fn info(&self) -> &ModelInfo { ... }
}
```

That's all of Llama. Everything below is shared.

## parts/: the pieces every family is built from

```rust
pub struct Block<B: Backend> {
    attn_norm: RmsNorm<B>,
    attn: Attention<B>,
    ffn_norm: RmsNorm<B>,
    ffn: FeedForward<B>,
}

impl<B: Backend> Block<B> {
    // reads like the paper: x + attn(norm(x)), then x + ffn(norm(x))
    pub fn forward(&mut self, b: &mut B, a: &mut Activations<B>, pos: usize) {
        self.attn_norm.forward(b, &a.x, &mut a.xb);
        self.attn.forward(b, &a.xb, &mut a.xb2, pos);
        b.add(&mut a.x, &a.xb2);

        self.ffn_norm.forward(b, &a.x, &mut a.xb);
        self.ffn.forward(b, &a.xb, &mut a.xb2);
        b.add(&mut a.x, &a.xb2);
    }
}

pub struct Attention<B: Backend> {
    wq: Linear<B>, wk: Linear<B>, wv: Linear<B>, wo: Linear<B>,
    rope: Rope,
    q: B::Buffer,               // tokens_per_pass x (n_heads * head_dim)
    out: B::Buffer,
    cache: KvCache<B>,          // seq_len x kv_dim, in F16
}

impl<B: Backend> Attention<B> {
    // every row of xb is one token: pos, pos + 1, ...
    pub fn forward(&mut self, b: &mut B, xb: &B::Buffer, xb2: &mut B::Buffer, pos: usize) {
        self.wq.forward(b, xb, &mut self.q);
        // k and v of the new tokens go straight into the cache, from row pos on
        self.wk.forward(b, xb, &mut self.cache.k.rows_from(pos));
        self.wv.forward(b, xb, &mut self.cache.v.rows_from(pos));

        b.rope(&mut self.q, pos, &self.rope);
        b.rope(&mut self.cache.k.rows_from(pos), pos, &self.rope);

        // each token sees itself and everything before it
        b.attention(&mut self.out, &self.q, &self.cache, pos);
        self.wo.forward(b, &self.out, xb2);
    }
}

pub struct FeedForward<B: Backend> {
    gate: Linear<B>, up: Linear<B>, down: Linear<B>,
    hb: B::Buffer, hb2: B::Buffer,
}

impl<B: Backend> FeedForward<B> {
    // down(silu(gate(x)) * up(x))
    pub fn forward(&mut self, b: &mut B, xb: &B::Buffer, xb2: &mut B::Buffer) {
        self.gate.forward(b, xb, &mut self.hb);
        self.up.forward(b, xb, &mut self.hb2);
        b.silu_mul(&mut self.hb, &self.hb2);
        self.down.forward(b, &self.hb, xb2);
    }
}

pub struct Linear<B: Backend> {
    weight: B::Weights,
    bias: Option<B::Weights>,   // Qwen2.5 has one, Llama doesn't
}
```

Every part still owns its memory, only now the backend makes it: `Vec<f32>` on the CPU, a Metal buffer on the GPU.

## backend/: the only place that knows the device

```rust
pub trait Backend {
    type Buffer;        // Cpu: Vec<f32>.                Metal: a buffer in GPU memory
    type Weights;       // Cpu: a Tensor (range in mmap). Metal: the mmap wrapped once + an offset

    fn buffer(&mut self, rows: usize, cols: usize, number: Number) -> Self::Buffer;   // F32 or F16
    fn weights(&mut self, tensor: Tensor) -> Self::Weights;
    fn view(buffer: &Self::Buffer) -> &[f32];   // CPU and GPU share memory, so no copy

    // the math: Cpu calls math/, Metal adds one kernel to the command buffer
    fn get_rows(&mut self, out: &mut Self::Buffer, table: &Self::Weights, tokens: &[u32]);
    fn matmul(&mut self, out: &mut Self::Buffer, x: &Self::Buffer, w: &Self::Weights);
    fn rms_norm(&mut self, out: &mut Self::Buffer, x: &Self::Buffer, w: &Self::Weights, eps: f32);
    fn rope(&mut self, x: &mut Self::Buffer, pos: usize, rope: &Rope);
    fn attention(&mut self, out: &mut Self::Buffer, q: &Self::Buffer, cache: &KvCache<Self>, pos: usize)
        where Self: Sized;
    fn silu_mul(&mut self, a: &mut Self::Buffer, b: &Self::Buffer);
    fn add(&mut self, x: &mut Self::Buffer, y: &Self::Buffer);

    // Cpu: nothing to do. Metal: submit the command buffer, wait once per pass
    fn finish(&mut self) -> Result<(), ModelError>;
}
```

`matmul` picks the right kernel by the number type of the weights (F32, Q8_0, Q4_0, Q6_K).
With one token it's matrix x vector. With a prompt or guesses it's matrix x matrix, which is where `matmul2d` comes in.

## Picking a model

```rust
pub fn load_model(file: &Gguf, device: Device, limits: &Limits) -> Result<Box<dyn Model>, ModelError> {
    match device {
        Device::Cpu => load_family(file, Cpu::new(), limits),
        Device::Metal => load_family(file, Metal::new()?, limits),
    }
}

// the only place that matches on the architecture
fn load_family<B: Backend + 'static>(file: &Gguf, b: B, limits: &Limits) -> Result<Box<dyn Model>, ModelError> {
    match file.architecture()? {
        "llama" => Ok(Box::new(Llama::load(file, b, limits)?)),
        "qwen2" | "qwen3" => Ok(Box::new(Qwen::load(file, b, limits)?)),
        "deepseek2" => Ok(Box::new(DeepSeek::load(file, b, limits)?)),
        other => Err(ModelError::Load(format!("{other} is not supported yet"))),
    }
}

pub trait Model {
    fn forward(&mut self, tokens: &[u32], pos: usize, wanted: Logits) -> Result<&[f32], ModelError>;
    fn info(&self) -> &ModelInfo;
}

pub enum Logits { Last, All }
```

## session.rs: using it

```rust
pub struct Session {
    model: Box<dyn Model>,
    tokenizer: Tokenizer,
    sampler: Sampler,
    pos: usize,
}

impl Session {
    pub fn generate(&mut self, prompt: &str, mut show: impl FnMut(&str)) -> Result<(), ModelError> {
        let tokens = self.tokenizer.encode(prompt);
        // the whole prompt in one pass
        let mut logits = self.model.forward(&tokens, self.pos, Logits::Last)?;
        self.pos += tokens.len();

        loop {
            let next = self.sampler.sample(logits);
            if self.tokenizer.is_end(next) {
                return Ok(());
            }
            show(self.tokenizer.decode(next));
            logits = self.model.forward(&[next], self.pos, Logits::Last)?;
            self.pos += 1;
        }
    }
}
```

Guessing, for the 100 tokens/s:

```rust
// a small model guesses 4 tokens, the big one checks all 4 in one pass
let guesses = self.draft.guess(4)?;
let logits = self.model.forward(&guesses, self.pos, Logits::All)?;   // 4 rows
let kept = self.sampler.accept(&guesses, logits);
self.pos += kept;
```

A wrong guess costs nothing extra: `pos` simply doesn't move past it, and its rows in the KV cache get overwritten next time.

main.rs:

```rust
let file = Gguf::open("llama-2-7b.Q4_0")?;
let model = load_model(&file, Device::Metal, &limits)?;
let tokenizer = Tokenizer::from_gguf(&file)?;
drop(file);                                 // the weights keep the mmap alive
let mut session = Session::new(model, tokenizer, sampler);
session.generate("Once upon a time", |piece| print!("{piece}"))?;
```

## Compared to now

| Now | In the end | Why |
|---|---|---|
| `Llama` with `Vec<f32>` | `Llama<B>`, buffers come from the backend | one definition for CPU and Metal, no `MetalLlama` |
| `math/` called by the parts | `Cpu` calls `math/`, `Metal` runs kernels | the parts don't change when Metal arrives |
| one token per inner step | all tokens of a pass as rows | prompt and guesses in one pass, `matmul2d` |
| logits of the last token | `Logits::Last` or `Logits::All` | guessing needs every row |
| KV cache in F32 | F16 | attention reads half as much |
| `load` in the trait | `load` per family, the trait is `forward` + `info` | `load` needs to know the backend |
| `generate` in `main.rs` | `Session` | chat, guessing and `--bench` all use it |

What stays: `gguf.rs`, `Tensor`, `Config`, the parts owning their memory, every check in `load`,
and the order of operations in `Block::forward`.

## What other families add

- **Qwen:** `Linear` with `bias`, `q_norm` and `k_norm` in `Attention`, `RopeStyle::Halves`. The rest is Llama.
- **Mistral 3:** a different `Rope::new` (YaRN). The rest is Llama.
- **DeepSeek / Moonlight:** its own attention (MLA, a compressed cache) and a `Moe` instead of `FeedForward`.
  `Block` takes them as they are.
