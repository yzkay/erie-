// specifies what a gguf looks like
// to read the gguf file, we attempt to slice across the file itself
// follows this specification https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

use std::{fs::File, path::Path};
use memmap2::Mmap;
use crate::error::ReaderError;
use crate::gguf_utils;

const DIR: &str = "./main/io";

#[repr(u8)]
#[allow(nonstandard_style)]
enum GGMLType {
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
enum GGUFMetadataValueType {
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

// reads one metadata value, value_type is the id that stands in front of it in the file
fn get_value_for_value_type(
    bytes: &[u8],
    ptr: &mut usize,
    value_type: u32,
) -> Result<GGUFMetadataValueType, ReaderError> {
    use GGUFMetadataValueType::*;
    Ok(match value_type {
        0 => Uint8(u8::from_le_bytes(gguf_utils::read::<1>(bytes, ptr)?)),
        1 => Int8(i8::from_le_bytes(gguf_utils::read::<1>(bytes, ptr)?)),
        2 => Uint16(u16::from_le_bytes(gguf_utils::read::<2>(bytes, ptr)?)),
        3 => Int16(i16::from_le_bytes(gguf_utils::read::<2>(bytes, ptr)?)),
        4 => Uint32(u32::from_le_bytes(gguf_utils::read::<4>(bytes, ptr)?)),
        5 => Int32(i32::from_le_bytes(gguf_utils::read::<4>(bytes, ptr)?)),
        6 => Float32(f32::from_le_bytes(gguf_utils::read::<4>(bytes, ptr)?)),
        7 => Bool(u8::from_le_bytes(gguf_utils::read::<1>(bytes, ptr)?) != 0),
        8 => String(gguf_utils::read_string(bytes, ptr)?),
        9 => {
            // the type is written once, all items share it
            let item_type = u32::from_le_bytes(gguf_utils::read::<4>(bytes, ptr)?);
            let count = u64::from_le_bytes(gguf_utils::read::<8>(bytes, ptr)?);
            let mut items = Vec::new();
            for _ in 0..count {
                items.push(get_value_for_value_type(bytes, ptr, item_type)?);
            }
            Array(items)
        }
        10 => Uint64(u64::from_le_bytes(gguf_utils::read::<8>(bytes, ptr)?)),
        11 => Int64(i64::from_le_bytes(gguf_utils::read::<8>(bytes, ptr)?)),
        12 => Float64(f64::from_le_bytes(gguf_utils::read::<8>(bytes, ptr)?)),
        other => return Err(ReaderError::at(*ptr, format!("unknown metadata value type {other}"))),
    })
}

// turns the type id from the file into a GGMLType
// only the types we plan to support, add a line here when a model needs another one
fn get_tensor_type(type_id: u32) -> Result<GGMLType, ReaderError> {
    use GGMLType::*;
    Ok(match type_id {
        0 => GGML_TYPE_F32,
        1 => GGML_TYPE_F16,
        2 => GGML_TYPE_Q4_0,
        3 => GGML_TYPE_Q4_1,
        8 => GGML_TYPE_Q8_0,
        14 => GGML_TYPE_Q6_K,
        other => return Err(ReaderError::new(format!("tensor type {other} is not supported"))),
    })
}

struct GGUFMetadataKvType {
    key: String,
    // the value itself, also contains the information for the type itself
    val: GGUFMetadataValueType,     
}

#[derive(Default)]
struct GGUFHeaderType {
    magic_number: u32, 
    tensor_count: u64,
    gguf_version: u32,
    metadata_kv_count: u64,
    metadata_kv: Vec<GGUFMetadataKvType>, // max length = metadata_kv_count, vector size should be cap at initializastion
}   

struct GGUFTensorInfoType  {
    name: String,
    // note that n_dim is at most 4, so we set dimensions as an array ofr 4 number
    n_dim: u64,
    dimensions: [u64; 4],
    tensor_type: GGMLType,
    offset: u64,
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

impl GGUFTensorInfoType {
    // how many bytes this tensor takes, the file doesn't store it
    // a damaged file can hold huge numbers, saturating stops at the maximum instead of overflowing
    fn size_in_bytes(&self) -> Result<usize, ReaderError> {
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

// everything we know about the file
// it owns the mmap, so the tensor data stays readable as long as the layout lives
struct GGUFLayoutType {
    header: GGUFHeaderType,
    tensor_infos: Vec<GGUFTensorInfoType>,
    alignment: u64,
    mmap: Mmap,
    // where the tensor data starts in the file, it goes on until the end
    data_start: usize,
}

impl GGUFLayoutType {
    pub fn parse(path: &str) -> Result<GGUFLayoutType, ReaderError> {
        // check if the gguf file exists within ./main/io
        let dir = Path::new(DIR);
        let file_path = dir.join(format!("{}.gguf", path));
        if !file_path.exists() {
            return Err(ReaderError::new(format!("{} does not exist, check the name", file_path.display())));
        }
        // open up the file and read to buffer
        // ? returns early if this fails, and turns the io error into a ReaderError
        let file = File::open(&file_path)?;
        // unsafe because the bytes would change under us if another program edits the file while we read it
        let mmap = unsafe { Mmap::map(&file)? };
        // now start loading
        let mut file_as_bytes: &[u8] = &mmap;
        let mut ptr: usize = 0;
        // following the diagram
        // take the magic number
        let magic = gguf_utils::take(file_as_bytes, &mut ptr, 4)?;
        if magic != b"GGUF" {
            return Err(ReaderError::new(format!("File: {} is not in correct gguf format", path)))
        }
        let mut header = GGUFHeaderType::default();
        header.gguf_version = u32::from_le_bytes(gguf_utils::read::<4>(file_as_bytes, &mut ptr)?);
        // check for version 3
        if header.gguf_version != 3 {
            return Err(ReaderError::new(format!("File: {} version is not 3", path)))
        }
        header.magic_number = u32::from_le_bytes(*b"GGUF");
        header.tensor_count = u64::from_le_bytes(gguf_utils::read::<8>(file_as_bytes, &mut ptr)?);
        header.metadata_kv_count = u64::from_le_bytes(gguf_utils::read::<8>(file_as_bytes, &mut ptr)?);
        // get metadata_kv
        // every entry is: key, type of the value, value. the next one starts right after it
        for _ in 0..header.metadata_kv_count {
            let key = gguf_utils::read_string(file_as_bytes, &mut ptr)?;
            let value_type = u32::from_le_bytes(gguf_utils::read::<4>(file_as_bytes, &mut ptr)?);
            let val = get_value_for_value_type(file_as_bytes, &mut ptr, value_type)?;
            header.metadata_kv.push(GGUFMetadataKvType { key, val });
        }
        // read the tensors info
        // every entry is: name, number of dimensions, the dimensions, type, offset
        // note than in the doc "n-th tensor to (n+1)"
        let mut tensor_infos: Vec<GGUFTensorInfoType> = Vec::new();
        for _ in 0..header.tensor_count {
            let mut tensor_t = GGUFTensorInfoType::default();
            tensor_t.name = gguf_utils::read_string(file_as_bytes, &mut ptr)?;
            // stored as a u32, not a u64
            tensor_t.n_dim = u32::from_le_bytes(gguf_utils::read::<4>(file_as_bytes, &mut ptr)?) as u64;
            if tensor_t.n_dim > 4 {
                return Err(ReaderError::at(ptr, format!("{} has {} dimensions, at most 4 are allowed", tensor_t.name, tensor_t.n_dim)));
            }
            // only n_dim numbers are in the file, the rest of the array stays 1
            for i in 0..tensor_t.n_dim as usize {
                tensor_t.dimensions[i] = u64::from_le_bytes(gguf_utils::read::<8>(file_as_bytes, &mut ptr)?);
            }
            let type_id = u32::from_le_bytes(gguf_utils::read::<4>(file_as_bytes, &mut ptr)?);
            tensor_t.tensor_type = get_tensor_type(type_id)?;
            // counted from the start of the tensor data, not from the start of the file
            tensor_t.offset = u64::from_le_bytes(gguf_utils::read::<8>(file_as_bytes, &mut ptr)?);
            tensor_infos.push(tensor_t);
        }
        // skip the padding, after this ptr is at the start of the tensor data
        // a tensor starts at data_start + its offset
        let alignment = Self::calculate_alignment(&header)?;
        let data_start = Self::align_offset(ptr as u64, alignment) as usize;
        let padding_len = data_start - ptr;
        gguf_utils::take(file_as_bytes, &mut ptr, padding_len)?;

        let layout = GGUFLayoutType {
            header, tensor_infos, alignment, mmap, data_start
        };
        Ok(layout)
    }
    // the bytes of one tensor, a view into the file, nothing is copied
    fn tensor_bytes(&self, name: &str) -> Result<&[u8], ReaderError> {
        for tensor_t in &self.tensor_infos {
            if tensor_t.name == name {
                let start = self.data_start.saturating_add(tensor_t.offset as usize);
                let end = start.saturating_add(tensor_t.size_in_bytes()?);
                return self.mmap.get(start..end)
                    .ok_or_else(|| ReaderError::new(format!("{name} goes past the end of the file")));
            }
        }
        Err(ReaderError::new(format!("the file has no tensor called {name}")))
    }
    // we have to loop over header since it is specified in the header
    // get the alignment, most files don't store it, then it is 32
    fn calculate_alignment(header: &GGUFHeaderType) -> Result<u64, ReaderError> {
        for kv in &header.metadata_kv {
            if kv.key == "general.alignment" {
                return match kv.val {
                    GGUFMetadataValueType::Uint32(n) if n > 0 => Ok(n as u64),
                    _ => Err(ReaderError::new("general.alignment has to be a u32 above 0")),
                };
            }
        }
        Ok(32)
    }
    // rounds offset up to the next multiple of alignment
    // the last % keeps an offset that is already a multiple where it is
    fn align_offset(offset: u64, alignment: u64) -> u64 {
        return offset + (alignment - (offset % alignment)) % alignment;
    }
}
/*
Usage:
let gguf_instance: GGUFLayout = GGUFLayout::parse(path);
*/