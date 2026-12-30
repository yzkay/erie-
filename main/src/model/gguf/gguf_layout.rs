// specifies what a gguf looks like
// to read the gguf file, we attempt to slice across the file itself
// follows this specification https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

use std::sync::Arc;
use memmap2::Mmap;
use crate::error::ReaderError;

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u8)]
#[allow(nonstandard_style)]
pub enum GGMLType {
    GGML_TYPE_F32     = 0,
    GGML_TYPE_F16     = 1,
    GGML_TYPE_Q4_0    = 2,
    GGML_TYPE_Q4_1    = 3,
    // GGML_TYPE_Q4_2 = 4, support has been removed
    // GGML_TYPE_Q4_3 = 5, support has been removed
    GGML_TYPE_Q5_0    = 6,
    GGML_TYPE_Q5_1    = 7,
    GGML_TYPE_Q8_0    = 8,
    GGML_TYPE_Q8_1    = 9,
    GGML_TYPE_Q2_K    = 10,
    GGML_TYPE_Q3_K    = 11,
    GGML_TYPE_Q4_K    = 12,
    GGML_TYPE_Q5_K    = 13,
    GGML_TYPE_Q6_K    = 14,
    GGML_TYPE_Q8_K    = 15,
    GGML_TYPE_IQ2_XXS = 16,
    GGML_TYPE_IQ2_XS  = 17,
    GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ1_S   = 19,
    GGML_TYPE_IQ4_NL  = 20,
    GGML_TYPE_IQ3_S   = 21,
    GGML_TYPE_IQ2_S   = 22,
    GGML_TYPE_IQ4_XS  = 23,
    GGML_TYPE_I8      = 24,
    GGML_TYPE_I16     = 25,
    GGML_TYPE_I32     = 26,
    GGML_TYPE_I64     = 27,
    GGML_TYPE_F64     = 28,
    GGML_TYPE_IQ1_M   = 29,
    GGML_TYPE_BF16    = 30,
    // GGML_TYPE_Q4_0_4_4 = 31, support has been removed from gguf files
    // GGML_TYPE_Q4_0_4_8 = 32,
    // GGML_TYPE_Q4_0_8_8 = 33,
    GGML_TYPE_TQ1_0   = 34,
    GGML_TYPE_TQ2_0   = 35,
    // GGML_TYPE_IQ4_NL_4_4 = 36,
    // GGML_TYPE_IQ4_NL_4_8 = 37,
    // GGML_TYPE_IQ4_NL_8_8 = 38,
    GGML_TYPE_MXFP4   = 39, // MXFP4 (1 block)
    GGML_TYPE_NVFP4   = 40, // NVFP4 (4 blocks, E4M3 scale)
    GGML_TYPE_Q1_0    = 41,
    GGML_TYPE_Q2_0    = 42,
    GGML_TYPE_F8_E4M3 = 43,
    GGML_TYPE_COUNT   = 44,
}

// one value from the metadata
// the C version is a union plus a separate type field, a Rust enum is both in one:
// it always knows which kind it holds
// the number is the id of the type in the file (stored there as a u32)
#[derive(Debug, Clone, PartialEq)]
pub enum GGUFMetadataValueType {
    Uint8(u8),                          // 0
    Int8(i8),                           // 1
    Uint16(u16),                        // 2
    Int16(i16),                         // 3
    Uint32(u32),                        // 4
    Int32(i32),                         // 5
    Float32(f32),                       // 6
    Bool(bool),                         // 7, one byte: 0 is false, 1 is true
    String(String),                     // 8, a u64 length, then the bytes
    // the length is not stored, Vec already knows it
    Array(Vec<GGUFMetadataValueType>),      // 9, type of the items (u32), how many (u64), then the items
    Uint64(u64),                        // 10
    Int64(i64),                         // 11
    Float64(f64),                       // 12
}

#[derive(Debug, PartialEq)]
pub struct GGUFMetadataKvType {
    pub key: String,
    // the value itself, also contains the information for the type itself
    pub val: GGUFMetadataValueType,     
}

#[derive(Debug, Default, PartialEq)]
pub struct GGUFHeaderType {
    pub magic_number: u32, 
    pub tensor_count: u64,
    pub gguf_version: u32,
    pub metadata_kv_count: u64,
    pub metadata_kv: Vec<GGUFMetadataKvType>, // max length = metadata_kv_count, vector size should be cap at initializastion
}   

#[derive(Debug, PartialEq)]
pub struct GGUFTensorInfoType  {
    pub name: String,
    // note that n_dim is at most 4, so we set dimensions as an array ofr 4 number
    pub n_dim: u64,
    pub dimensions: [u64; 4],
    pub tensor_type: GGMLType,
    pub offset: u64,
}

// everything we know about the file
// the mmap is shared with the tensors (Arc), the file stays open as long as one of them still uses it
pub struct GGUFLayoutType {
    pub header: GGUFHeaderType,
    pub tensor_infos: Vec<GGUFTensorInfoType>,
    pub alignment: u64,
    pub mmap: Arc<Mmap>,
    // where the tensor data starts in the file, it goes on until the end
    pub data_start: usize,
    // 
}

/* ----------------------------------------------------------------------------------------------

DEFAULT IMPLEMENTATIONS

---------------------------------------------------------------------------------------------- */ 

impl GGUFTensorInfoType {
    // how many bytes this tensor takes, the file doesn't store it
    // a damaged file can hold huge numbers, saturating stops at the maximum instead of overflowing
    pub fn size_in_bytes(&self) -> Result<usize, ReaderError> {
        use GGMLType::*;
        let mut weights: u64 = 1;
        for dimension in self.dimensions {
            weights = weights.saturating_mul(dimension);
        }
        // weights are stored in blocks: (weights per block, bytes per block)
        let (block_weights, block_bytes) = match self.tensor_type {
            GGML_TYPE_F32 => (1, 4),
            GGML_TYPE_F16 => (1, 2),
            GGML_TYPE_Q4_0 => (32, 18),
            GGML_TYPE_Q4_1 => (32, 20),
            GGML_TYPE_Q8_0 => (32, 34),
            GGML_TYPE_Q6_K => (256, 210),
            _ => return Err(ReaderError::new(format!("the type of {} is not supported", self.name))),
        };
        Ok((weights / block_weights).saturating_mul(block_bytes) as usize)
    }
}

impl Default for GGUFTensorInfoType {
    fn default() -> Self {
        return GGUFTensorInfoType {
            name: String::from(""),
            n_dim: 0,
            // 1 and not 0, so that multiplying all four gives the number of weights
            dimensions: [1; 4],
            // default tensor type is the first one
            tensor_type: GGMLType::GGML_TYPE_F32,
            offset: 0,
        }
    }
}