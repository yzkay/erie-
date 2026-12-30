use crate::error::ReaderError;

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