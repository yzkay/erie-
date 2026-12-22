based off this: https://arxiv.org/html/2310.11960v4
wgpu based inference engine + custom training engine with mtl-rs for the FMA attention with architecture + distilling pipeline for attention swapping
+ some other optimizations is also included, such as hierchical KV caching, MoE, fused kernels improvement, adaptice refinemen
+ the end goal of this project is to train a 150M parameter MoE transformer based model, and bench mark both compute and performance
    against if trained in pytorch and gpt-2 (200M ish parameter)

Stages
[] nanogpt implementation with karparthy
[] custom python autograd engine
[] kv cache implementation on nanogpt
[] Llama 2 + FMA with pytorch first -> training for comparision (should only take a few hours)
[] inference engine from scratch
[] training engine from scratch 
[] optimizations for the training engine
[] training for the final model

