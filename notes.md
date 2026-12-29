# Notes: stage 2

GGUF first, then a refactor for several models, then Metal, then `--bench`.
Change one thing at a time, and check the output before starting the next step.

## Where it is now
- The CPU version works: `lmt` generates and chats.
- The output on `stories15M.bin` is the same as `run.c` at temperature 0, at about 1,300 tokens/s.
- Not tested yet: a real chat model, or anything bigger than `stories15M`.

## Decided
- GGUF is the main format. The old `.bin` keeps working too.
- Q4_0 straight away.
- I write the Metal kernels, with guidance.
- The CPU version stays, as the answer key for the GPU.

## To do

### 0. Before the rewrite
- [ ] Test in the repo: the text of `stories15M` at temperature 0 must stay the same
- [ ] Download `stories15M.gguf` (F32) and `stories15M-q4_0.gguf` from `ggml-org/tiny-llamas`

### 1. GGUF on the CPU
- [ ] `Tensor` type: shape, number type, where the data is
- [ ] Reader for the header, the metadata and the tensor list
- [ ] Clear errors for damaged files, missing tensors and unknown types
- [ ] `dot` for Q4_0 and Q8_0, and unpacking of Q4_0 rows for the embedding
- [ ] Tokenizer from the metadata (only the `llama` type for now)
- [ ] Read the norm epsilon, rope theta, bos and eos from the file
- [ ] `--list` shows `.gguf` files
- [ ] Check: F32 GGUF gives the same text as the `.bin`
- [ ] Check: Q4_0 against llama.cpp on the same file

### 2. Refactor (the output must not change)
- [ ] `ModelSpec`: a model is a list of parts (attention, feed forward), one shared forward pass
- [ ] `Backend` trait: CPU now, Metal later
- [ ] `forward` takes several tokens at once
- [ ] `Session`: owns the KV cache, the position and the sampler. `generate` and `chat` both use it
- [ ] Chat format belongs to the family, not to `chat.rs`

### 3. Metal
- [ ] Setup with `objc2-metal`: queue, command buffer, argument table, residency set, waiting
- [ ] Test helper: run a kernel and the CPU function on the same random input
- [ ] Kernels, easiest first:
  - [ ] add
  - [ ] rms_norm
  - [ ] silu + multiply
  - [ ] rope
  - [ ] matmul: F32, then Q8_0, then Q4_0
  - [ ] attention with soft_max
  - [ ] embedding row
- [ ] Whole forward pass in one command buffer, compare the logits with the CPU
- [ ] `matmul2d` for reading the prompt

### 4. Measure
- [ ] `--bench`: prompt and generation tokens/s separately, saved so that slowdowns show up
- [ ] Llama 2 7B Q4_0 against `llama-bench`
- [ ] `--stats` and `--peek`

### 5. More models
- [ ] Qwen3: QK norm, `gpt2` tokenizer, its chat format
- [ ] MoE, then latent attention (MLA) for Kimi-style models

### Small things
- [ ] Check that the weights and the KV cache fit in memory before loading
- [ ] `lmt` works from any folder (now only from the repo root)
- [ ] CI that runs the CPU tests
- [ ] Chat: default to `-n 0`, because 256 tokens is short for a conversation
- [ ] Chat: the "conversation is full" message suggests `-n 0` even when it is already used
- [ ] `config.rs`: the comments of `n_heads` and `n_layers` are swapped

Not now: a server, several users at once, plugins, many crates.

## Structure

    formats/     gguf.rs, llama2c.rs            file -> metadata + named tensors
    families/    llama.rs, qwen.rs, ...         metadata -> ModelSpec
    model/       forward.rs, attention.rs ...   runs any ModelSpec
    backend/     cpu.rs, metal.rs               does the math

Each layer knows nothing about the ones above it. Only add a part when a model needs it.

## Good to know

**GGUF**
- `stories15M-q4_0.gguf` mixes three types: mostly Q4_0, F32 for the norms, Q8_0 for `output.weight`.
- Its context is 128 tokens, the `.bin` has 256. Compare them with `-n 128`.
- Shapes start with the row length: `[288, 768]` is 768 rows of 288.
- Q4_0 block, 18 bytes for 32 weights: f16 scale, then 16 bytes. A weight is `(nibble - 8) * scale`,
  the low nibbles are the first 16 weights.
- Q8_0 block, 34 bytes for 32 weights: f16 scale, then 32 `i8`.
- The tokenizer writes spaces as `▁`.

**Tokenizer**
- One BPE engine for all models, with the vocab and rules from the file. `tokenizer.ggml.model` says which kind.
- `llama`: best score wins, starts from characters. This is the current one.
- `gpt2` (Qwen, OpenAI, Kimi): earliest merge wins, starts from bytes, split by a regex first.
  The file only has the name of the regex (`tokenizer.ggml.pre`). Qwen's needs `fancy-regex`.
- Cut out special tokens like `<|im_start|>` before BPE.

**Metal**
- `matmul2d` is a shader function, not a part of objc2. It mostly helps with reading the prompt.
- In this SDK it computes `C = A*B + C`, so clear C first.
- It can't read Q4_0 blocks directly. Tensors with scales need macOS 27, this Mac has 26.6.2.
- Metal 4 needs a barrier when a kernel reads what the one before it wrote.
- Shaders can be compiled while the program runs, so the Metal toolchain is optional.

**Models**
- This Mac has 24 GB. Llama 2 7B is about 4 GB in Q4_0 and 13 GB in F16.
- Kimi K2 has about 1 trillion parameters and will not fit. Moonlight 16B is a smaller model of that kind.
