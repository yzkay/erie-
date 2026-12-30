// specifies what a gguf looks like
// to read the gguf file, we attempt to slice across the file itself
// follows this specification https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

use std::{fs::File, path::Path};
use memmap2::Mmap;
use crate::error::ReaderError;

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

// the next n bytes, and moves ptr past them
// every read goes through here, so only this function has to check for the end of the file
fn take<'a>(bytes: &'a [u8], ptr: &mut usize, n: usize) -> Result<&'a [u8], ReaderError> {
    let left = &bytes[*ptr..];
    if n > left.len() {
        return Err(ReaderError::at(*ptr, "the file ends too early"));
    }
    *ptr += n;
    Ok(&left[..n])
}

// same as take, but as an array, which is what from_le_bytes wants
// N is worked out by the compiler: u32::from_le_bytes needs [u8; 4], so N is 4
fn read<const N: usize>(bytes: &[u8], ptr: &mut usize) -> Result<[u8; N], ReaderError> {
    let mut array = [0; N];
    array.copy_from_slice(take(bytes, ptr, N)?);
    Ok(array)
}

// a string is its length (u64), then that many bytes
fn read_string(bytes: &[u8], ptr: &mut usize) -> Result<String, ReaderError> {
    let start = *ptr;
    let len = u64::from_le_bytes(read(bytes, ptr)?) as usize;
    let text = take(bytes, ptr, len)?;
    String::from_utf8(text.to_vec()).map_err(|_| ReaderError::at(start, "this string is not valid UTF-8"))
}

// reads one metadata value, value_type is the id that stands in front of it in the file
fn get_value_for_value_type(
    bytes: &[u8],
    ptr: &mut usize,
    value_type: u32,
) -> Result<GGUFMetadataValueType, ReaderError> {
    use GGUFMetadataValueType::*;
    Ok(match value_type {
        0 => Uint8(u8::from_le_bytes(read(bytes, ptr)?)),
        1 => Int8(i8::from_le_bytes(read(bytes, ptr)?)),
        2 => Uint16(u16::from_le_bytes(read(bytes, ptr)?)),
        3 => Int16(i16::from_le_bytes(read(bytes, ptr)?)),
        4 => Uint32(u32::from_le_bytes(read(bytes, ptr)?)),
        5 => Int32(i32::from_le_bytes(read(bytes, ptr)?)),
        6 => Float32(f32::from_le_bytes(read(bytes, ptr)?)),
        7 => Bool(u8::from_le_bytes(read(bytes, ptr)?) != 0),
        8 => String(read_string(bytes, ptr)?),
        9 => {
            // the type is written once, all items share it
            let item_type = u32::from_le_bytes(read(bytes, ptr)?);
            let count = u64::from_le_bytes(read(bytes, ptr)?);
            let mut items = Vec::new();
            for _ in 0..count {
                items.push(get_value_for_value_type(bytes, ptr, item_type)?);
            }
            Array(items)
        }
        10 => Uint64(u64::from_le_bytes(read(bytes, ptr)?)),
        11 => Int64(i64::from_le_bytes(read(bytes, ptr)?)),
        12 => Float64(f64::from_le_bytes(read(bytes, ptr)?)),
        other => return Err(ReaderError::at(*ptr, format!("unknown metadata value type {other}"))),
    })
}


struct GGUFMetadataKvType {
    key: String,
    // the value itself, also contains the information for the type itself
    val: GGUFMetadataValueType,     
}

struct GGUFHeaderType {
    magic_number: u32, 
    tensor_count: u64,
    gguf_version: u32,
    metadata_kv_count: u64,
    metadata_kv: Vec<GGUFMetadataKvType>, // max length = metadata_kv_count, vector size should be cap at initializastion
}   

struct GGUFTensorInfoType  {
    name: String,
    // note that n_dim is at most 4
    n_dim: u64,
    dimensions: [u64; 4],
    tensor_type: GGMLType,
    offset: u64,
}

// implements a gguf_layout_type layout lifetime.
struct GGUFLayoutType<'gguf_layout_type> {
    header: GGUFHeaderType,
    tensor_infos: Vec<GGUFTensorInfoType>,
    padding: &'gguf_layout_type[u8],
    tensor_data: &'gguf_layout_type[u8],
    alignment: u64,
}

impl<'gguf_layout_type> GGUFLayoutType<'gguf_layout_type>{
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
        let file_as_bytes: &[u8] = &mmap;
        let ptr: usize = 0;



        // TODO: return the finished layout instead of ()
        Ok()
    }
    fn calculate_alignment(&self) -> u64 {
        return 1;
    }
    fn align_offset(&self, offset: u64) -> u64 {
        return offset + (self.alignment - (offset % self.alignment)) & self.alignment;
    }
}
/*
Usage:
let gguf_instance: GGUFLayout = GGUFLayout::parse(path);
*/