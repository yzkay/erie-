// one weight matrix (or vector) of the model
// it holds no numbers itself, it only knows where they are in the file

use std::{ops::Range, sync::Arc};
use memmap2::Mmap;
use crate::model::gguf::gguf_layout::GGMLType;

pub struct Tensor {
    pub mmap: Arc<Mmap>,            // the whole file, shared by all tensors
    pub range: Range<usize>,        // where the bytes of this tensor are in the file
    pub tensor_type: GGMLType,      // how the bytes turn into numbers
    pub input_size: usize,          // how many numbers go in, the length of one row
    pub output_size: usize,         // how many numbers come out, the number of rows (1 for a vector)
}

impl Tensor {
    // the bytes of this tensor, read straight from the file
    pub fn bytes(&self) -> &[u8] {
        &self.mmap[self.range.clone()]
    }

    // the numbers of an F32 tensor, like the weights of a norm
    // the file keeps every tensor aligned to 32 bytes, so this never fails for F32
    pub fn as_f32(&self) -> &[f32] {
        bytemuck::cast_slice(self.bytes())
    }
}
