import numpy as np 
import torch
import torch.nn as nn
import torch.nn.functional as F


block_size = 5
n_embed    = 10

# this is a decoder block since the future element cannot communicate with the last
class Head(nn.Module):
    # the one head of self attention
    # n_embedd a block size for now is just a global constant
    def __init__(self, head_size):
        super().__init__()
        self.query = nn.Linear(
            n_embed, head_size, bias=False
        )
        self.key = nn.Linear(
            n_embed, head_size, bias=False
        )
        self.value = nn.Linear(
            n_embed, head_size, bias=False
        )
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)     # (B T head_size)
        q = self.query(x)   # (B T head_size)
        v = self.value(x)   # (B T head_size)
        
        W = q @ k.transpose(-2, -1)   # (B T head_size)(B head_size T) = (B T T)
        W = W * (k.shape[-1] ** -0.5)    # divide by root of d_k
        W = W.masked_fill(self.tril[:T, :T] == 0, float("-inf")) # keeps the same dimension as last
        W = F.softmax(W, dim=-1)
        
        return W @ v

# multiple head attention
class MultiHeadAttention(nn.Module):
    # multiple head of attention in parallel
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList(
            [Head(head_size=head_size) for _ in range(num_heads+1)]
        )
    def forward(self, x):
        return torch.cat([h(x) for h in self.heads], dim=-1)

# position wise feed forward
class FNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, n_embed),
            nn.ReLU()
        )
    def forward(self):
        return self.net()
    
class Block(nn.Module):
    def __init__(self, n_embed, n_head):
        super().__init__()
        head_size = n_embed // n_embed
        self.self_attention = MultiHeadAttention(n_head, head_size)
        self.ffwd = FNN(n_embed)
    def forward(self, x):
        x = self.self_attention(x)
        x = self.ffwd(x)
        return x