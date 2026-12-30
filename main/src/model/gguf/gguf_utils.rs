use crate::error::ReaderError;
use super::gguf_layout::{GGMLType, GGUFMetadataValueType};

// utils for gguf realted stuff
// helper function for the sake of conviniency 
// the next n bytes, and moves ptr past them
// every read goes through here, so only this function has to check for the end of the file
pub fn take<'a>(bytes: &'a [u8], ptr: &mut usize, n: usize) -> Result<&'a [u8], ReaderError> {
    let left = &bytes[*ptr..];
    if n > left.len() {
        return Err(ReaderError::at(*ptr, "the file ends too early"));
    }
    *ptr += n;
    Ok(&left[..n])
}

// same as take, but as an array, which is what from_le_bytes wants
// N is worked out by the compiler: u32::from_le_bytes needs [u8; 4], so N is 4
pub fn read<const N: usize>(bytes: &[u8], ptr: &mut usize) -> Result<[u8; N], ReaderError> {
    let mut array = [0; N];
    array.copy_from_slice(take(bytes, ptr, N)?);
    Ok(array)
}

// a string is its length (u64), then that many bytes
pub fn read_string(bytes: &[u8], ptr: &mut usize) -> Result<String, ReaderError> {
    let start = *ptr;
    let len = u64::from_le_bytes(read(bytes, ptr)?) as usize;
    let text = take(bytes, ptr, len)?;
    String::from_utf8(text.to_vec()).map_err(|_| ReaderError::at(start, "this string is not valid UTF-8"))
}

// reads one metadata value, value_type is the id that stands in front of it in the file
pub fn get_value_for_value_type(
    bytes: &[u8],
    ptr: &mut usize,
    value_type: u32,
) -> Result<GGUFMetadataValueType, ReaderError> {
    use GGUFMetadataValueType::*;
    Ok(match value_type {
        0 => Uint8(u8::from_le_bytes(read::<1>(bytes, ptr)?)),
        1 => Int8(i8::from_le_bytes(read::<1>(bytes, ptr)?)),
        2 => Uint16(u16::from_le_bytes(read::<2>(bytes, ptr)?)),
        3 => Int16(i16::from_le_bytes(read::<2>(bytes, ptr)?)),
        4 => Uint32(u32::from_le_bytes(read::<4>(bytes, ptr)?)),
        5 => Int32(i32::from_le_bytes(read::<4>(bytes, ptr)?)),
        6 => Float32(f32::from_le_bytes(read::<4>(bytes, ptr)?)),
        7 => Bool(u8::from_le_bytes(read::<1>(bytes, ptr)?) != 0),
        8 => String(read_string(bytes, ptr)?),
        9 => {
            // the type is written once, all items share it
            let item_type = u32::from_le_bytes(read::<4>(bytes, ptr)?);
            let count = u64::from_le_bytes(read::<8>(bytes, ptr)?);
            let mut items = Vec::new();
            for _ in 0..count {
                items.push(get_value_for_value_type(bytes, ptr, item_type)?);
            }
            Array(items)
        }
        10 => Uint64(u64::from_le_bytes(read::<8>(bytes, ptr)?)),
        11 => Int64(i64::from_le_bytes(read::<8>(bytes, ptr)?)),
        12 => Float64(f64::from_le_bytes(read::<8>(bytes, ptr)?)),
        other => return Err(ReaderError::at(*ptr, format!("unknown metadata value type {other}"))),
    })
}

// turns the type id from the file into a GGMLType
// only the types we plan to support, add a line here when a model needs another one
pub fn get_tensor_type(type_id: u32) -> Result<GGMLType, ReaderError> {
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