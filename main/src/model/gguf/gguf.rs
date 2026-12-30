use std::{fs::File, ops::Range, path::Path, sync::Arc};
use memmap2::Mmap;
use crate::error::ReaderError;
use crate::model::design::layout::tensor::Tensor;
// super is the folder, so these are the two files next to this one
use super::gguf_layout::{
    GGUFHeaderType, GGUFLayoutType, GGUFMetadataKvType, GGUFMetadataValueType, GGUFTensorInfoType,
};
use super::gguf_utils::{self, get_tensor_type, get_value_for_value_type};

const DIR: &str = "./main/io";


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
        let file_as_bytes: &[u8] = &mmap;
        let mut ptr: usize = 0;
        // following the diagram
        // take the magic number
        let magic = gguf_utils::take(file_as_bytes, &mut ptr, 4)?;
        if magic != b"GGUF" {
            return Err(ReaderError::new(format!("File: {} is not in correct gguf format", path)))
        }
        let mut header = GGUFHeaderType::default();
        header.gguf_version = u32::from_le_bytes(gguf_utils::read::<4>(file_as_bytes, &mut ptr)?);
        // versions 2 and 3 have the same layout, 3 only added big endian files (which are not read here).
        // version 1 used u32 for the counts and lengths, so it can't be read with this code
        if header.gguf_version != 2 && header.gguf_version != 3 {
            return Err(ReaderError::new(format!("File: {} is GGUF version {}, only 2 and 3 can be read", path, header.gguf_version)))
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
            header, tensor_infos, alignment, mmap: Arc::new(mmap), data_start
        };
        Ok(layout)
    }
    // looks up a tensor by name: its entry in the list, and where its bytes are in the file
    fn find_tensor(&self, name: &str) -> Result<(&GGUFTensorInfoType, Range<usize>), ReaderError> {
        for tensor_t in &self.tensor_infos {
            if tensor_t.name == name {
                let start = self.data_start.saturating_add(tensor_t.offset as usize);
                let end = start.saturating_add(tensor_t.size_in_bytes()?);
                if end > self.mmap.len() {
                    return Err(ReaderError::new(format!("{name} goes past the end of the file")));
                }
                return Ok((tensor_t, start..end));
            }
        }
        Err(ReaderError::new(format!("the file has no tensor called {name}")))
    }
    // the bytes of one tensor, a view into the file, nothing is copied
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], ReaderError> {
        let (_, range) = self.find_tensor(name)?;
        Ok(&self.mmap[range])
    }
    // creates the Tensor that the model works with, call it once per tensor while loading
    // the weights are not copied, the clone below only shares the file
    pub fn move_to_tensor(&self, name: &str) -> Result<Tensor, ReaderError> {
        let (tensor_t, range) = self.find_tensor(name)?;
        // only a mixture of experts (Moonlight) has 3, that needs its own handling
        if tensor_t.n_dim > 2 {
            return Err(ReaderError::new(format!("{name} has {} dimensions, a Tensor can have at most 2", tensor_t.n_dim)));
        }
        Ok(Tensor {
            mmap: Arc::clone(&self.mmap),
            range,
            tensor_type: tensor_t.tensor_type,
            // the file lists the length of a row first
            input_size: tensor_t.dimensions[0] as usize,
            output_size: tensor_t.dimensions[1] as usize,
        })
    }
    // for tensors that only some models have, like output.weight or rope_freqs.weight
    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensor_infos.iter().any(|tensor_t| tensor_t.name == name)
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
// looking up metadata by its key, used by Config and later the tokenizer
impl GGUFHeaderType {
    // the value of a key, None if the file doesn't have it
    pub fn get(&self, key: &str) -> Option<&GGUFMetadataValueType> {
        for kv in &self.metadata_kv {
            if kv.key == key {
                return Some(&kv.val);
            }
        }
        None
    }

    // a whole number like block_count, files store it as u32 or u64
    pub fn get_number(&self, key: &str) -> Result<usize, ReaderError> {
        match self.get(key) {
            Some(GGUFMetadataValueType::Uint32(n)) => Ok(*n as usize),
            Some(GGUFMetadataValueType::Uint64(n)) => Ok(*n as usize),
            Some(_) => Err(ReaderError::new(format!("{key} is not a whole number"))),
            None => Err(ReaderError::new(format!("the file has no {key}"))),
        }
    }

    // same, but a missing key gives the default instead of an error
    // a key that is there but has the wrong type is still an error
    pub fn get_number_or(&self, key: &str, default: usize) -> Result<usize, ReaderError> {
        match self.get(key) {
            None => Ok(default),
            Some(_) => self.get_number(key),
        }
    }

    // a number with a fraction, like the norm epsilon, missing gives the default
    pub fn get_f32_or(&self, key: &str, default: f32) -> Result<f32, ReaderError> {
        match self.get(key) {
            None => Ok(default),
            Some(GGUFMetadataValueType::Float32(n)) => Ok(*n),
            Some(_) => Err(ReaderError::new(format!("{key} is not an f32"))),
        }
    }

    pub fn get_str(&self, key: &str) -> Result<&str, ReaderError> {
        match self.get(key) {
            Some(GGUFMetadataValueType::String(text)) => Ok(text),
            Some(_) => Err(ReaderError::new(format!("{key} is not a string"))),
            None => Err(ReaderError::new(format!("the file has no {key}"))),
        }
    }
}

/*
Usage:
let gguf_instance: GGUFLayout = GGUFLayout::parse(path);
*/