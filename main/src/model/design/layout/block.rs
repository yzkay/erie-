// block for defining the layer
pub struct Block {
    attn_norm: RmsNorm,
    attn: Attention,
    ffn_norm: RmsNorm,
    ffn: FeedForward,
}

pub struct RmsNorm {}
pub struct Attention {}
pub struct KvCache {}
pub struct FeedForward {}
