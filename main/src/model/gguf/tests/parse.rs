// tests for GGUFLayoutType::parse
// most of them build a tiny gguf file, so they also run without a downloaded model

use std::{env, fs, path::Path, process};
use crate::error::ReaderError;
use crate::model::gguf::gguf_layout::{
    GGMLType, GGUFHeaderType, GGUFLayoutType, GGUFMetadataKvType, GGUFMetadataValueType::*,
};

fn add_string(file: &mut Vec<u8>, text: &str) {
    file.extend((text.len() as u64).to_le_bytes());
    file.extend(text.as_bytes());
}

// a complete gguf file with 3 metadata entries and 2 tensors, and where its tensor data starts
// small_file(4, 2, 2) is a correct one, other numbers make a broken one
fn small_file(metadata_type: u32, n_dim: u32, tensor_type: u32) -> (Vec<u8>, usize) {
    let mut file = Vec::new();
    // header: magic, version, number of tensors, number of metadata entries
    file.extend(b"GGUF");
    file.extend(3u32.to_le_bytes());
    file.extend(2u64.to_le_bytes());
    file.extend(3u64.to_le_bytes());
    // metadata: a u32, a list of 2 strings, and an alignment that is not the usual 32
    add_string(&mut file, "test.layers");
    file.extend(metadata_type.to_le_bytes());
    file.extend(6u32.to_le_bytes());
    add_string(&mut file, "test.words");
    file.extend(9u32.to_le_bytes());
    file.extend(8u32.to_le_bytes());
    file.extend(2u64.to_le_bytes());
    add_string(&mut file, "a");
    add_string(&mut file, "bcd");
    add_string(&mut file, "general.alignment");
    file.extend(4u32.to_le_bytes());
    file.extend(64u32.to_le_bytes());
    // tensor 1: 2 rows of 32 weights in Q4_0, so 2 blocks of 18 bytes
    add_string(&mut file, "matrix");
    file.extend(n_dim.to_le_bytes());
    file.extend(32u64.to_le_bytes());
    file.extend(2u64.to_le_bytes());
    file.extend(tensor_type.to_le_bytes());
    file.extend(0u64.to_le_bytes());
    // tensor 2: 2 weights in F32
    add_string(&mut file, "norm");
    file.extend(1u32.to_le_bytes());
    file.extend(2u64.to_le_bytes());
    file.extend(0u32.to_le_bytes());
    file.extend(64u64.to_le_bytes());
    // padding, then the tensor data
    while file.len() % 64 != 0 {
        file.push(0);
    }
    let data_start = file.len();
    file.extend([7; 36]);
    file.extend([0; 28]);
    file.extend(1.5f32.to_le_bytes());
    file.extend((-2.0f32).to_le_bytes());
    (file, data_start)
}

// parse wants a file, so write the bytes to a temporary one
// every test needs its own name, because tests run at the same time
fn parse_bytes(name: &str, bytes: &[u8]) -> Result<GGUFLayoutType, ReaderError> {
    let path = env::temp_dir().join(format!("lmt-test-{}-{name}", process::id()));
    let file = format!("{}.gguf", path.display());
    fs::write(&file, bytes).unwrap();
    let result = GGUFLayoutType::parse(path.to_str().unwrap());
    fs::remove_file(&file).unwrap();
    result
}

#[test]
fn reads_everything_in_the_file() {
    let (file, data_start) = small_file(4, 2, 2);
    let layout = parse_bytes("everything", &file).unwrap();

    assert_eq!(layout.header.gguf_version, 3);
    assert_eq!(layout.alignment, 64);
    assert_eq!(layout.data_start, data_start);

    let metadata = &layout.header.metadata_kv;
    assert_eq!(metadata.len(), 3);
    assert_eq!(metadata[0].key, "test.layers");
    assert_eq!(metadata[0].val, Uint32(6));
    assert_eq!(metadata[1].key, "test.words");
    assert_eq!(metadata[1].val, Array(vec![String("a".into()), String("bcd".into())]));

    let tensors = &layout.tensor_infos;
    assert_eq!(tensors.len(), 2);
    assert_eq!(tensors[0].name, "matrix");
    assert_eq!(tensors[0].dimensions, [32, 2, 1, 1]);
    assert_eq!(tensors[0].tensor_type, GGMLType::GGML_TYPE_Q4_0);
    assert_eq!(tensors[1].name, "norm");
    assert_eq!(tensors[1].dimensions, [2, 1, 1, 1]);
    assert_eq!(tensors[1].offset, 64);

    assert_eq!(layout.tensor_bytes("matrix").unwrap(), [7; 36]);
    assert_eq!(layout.tensor_bytes("norm").unwrap(), [1.5f32.to_le_bytes(), (-2.0f32).to_le_bytes()].concat());
    assert!(layout.tensor_bytes("not there").is_err());
}

#[test]
fn a_tensor_shares_the_file() {
    let (file, data_start) = small_file(4, 2, 2);
    let layout = parse_bytes("tensor", &file).unwrap();
    let matrix = layout.move_to_tensor("matrix").unwrap();
    let norm = layout.move_to_tensor("norm").unwrap();
    assert!(layout.move_to_tensor("not there").is_err());

    // same place in memory, so nothing was copied
    assert_eq!(matrix.bytes().as_ptr(), layout.tensor_bytes("matrix").unwrap().as_ptr());

    // the tensors still work after the layout is gone
    drop(layout);
    assert_eq!(matrix.bytes(), [7; 36]);
    assert_eq!(matrix.range, data_start..data_start + 36);
    assert_eq!(matrix.tensor_type, GGMLType::GGML_TYPE_Q4_0);
    assert_eq!((matrix.input_size, matrix.output_size), (32, 2));
    assert_eq!((norm.input_size, norm.output_size), (2, 1));
}

#[test]
fn gives_the_same_result_every_time() {
    let (file, _) = small_file(4, 2, 2);
    let first = parse_bytes("same", &file).unwrap();
    for _ in 0..10 {
        let again = parse_bytes("same", &file).unwrap();
        assert_eq!(again.header, first.header);
        assert_eq!(again.tensor_infos, first.tensor_infos);
        assert_eq!(again.data_start, first.data_start);
    }
}

#[test]
fn broken_files_give_an_error() {
    let (good, data_start) = small_file(4, 2, 2);
    let mut wrong_magic = good.clone();
    wrong_magic[0] = b'X';
    let mut wrong_version = good.clone();
    wrong_version[4] = 1;
    // version 2 has the same layout as 3: older files, like TheBloke's Llama 2 ones
    let mut version_2 = good.clone();
    version_2[4] = 2;
    assert_eq!(parse_bytes("version-2", &version_2).unwrap().header.gguf_version, 2);

    // the file, and what the message has to say
    let cases = [
        (wrong_magic, "not in correct gguf format"),
        (wrong_version, "is GGUF version 1, only 2 and 3 can be read"),
        (small_file(13, 2, 2).0, "unknown metadata value type 13"),
        (small_file(4, 5, 2).0, "5 dimensions"),
        (small_file(4, 2, 4).0, "tensor type 4 is not supported"),
    ];
    for (file, expected) in cases {
        let error = parse_bytes("broken", &file).err().expect(expected).to_string();
        assert!(error.contains(expected), "expected '{expected}', got '{error}'");
    }

    // cut off anywhere before the tensor data
    for length in 0..data_start {
        assert!(parse_bytes("broken", &good[..length]).is_err(), "cut off after {length} bytes");
    }
    // cut off inside the last tensor: the list is fine, but that tensor can't be read
    let layout = parse_bytes("broken", &good[..good.len() - 1]).unwrap();
    assert!(layout.tensor_bytes("matrix").is_ok());
    assert!(layout.tensor_bytes("norm").is_err());

    assert!(GGUFLayoutType::parse("no such model").is_err());
}

// the downloaded models, the ones that are not in main/io are skipped
#[test]
fn real_models_give_the_known_numbers() {
    // name, metadata entries, tensors, start of the tensor data
    let models = [
        ("stories15M", 18, 57, 727072),
        ("stories15M-q4_0", 20, 57, 727136),
        ("tinyllama-1.1b-chat-v1.0.Q4_0", 23, 201, 1709440),
        ("Llama-3.2-1B-Instruct-Q4_0", 35, 147, 7831552),
    ];
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("io");
    for (name, metadata, tensors, data_start) in models {
        if !folder.join(format!("{name}.gguf")).exists() {
            println!("{name} is not downloaded, skipped");
            continue;
        }
        let layout = GGUFLayoutType::parse(folder.join(name).to_str().unwrap()).unwrap();
        assert_eq!(layout.header.metadata_kv.len(), metadata, "{name}");
        assert_eq!(layout.tensor_infos.len(), tensors, "{name}");
        assert_eq!(layout.data_start, data_start, "{name}");

        // the last tensor has to end exactly at the end of the file
        let last = layout.tensor_infos.iter().max_by_key(|tensor| tensor.offset).unwrap();
        let end = data_start + last.offset as usize + last.size_in_bytes().unwrap();
        assert_eq!(end, layout.mmap.len(), "{name}");
    }
}

#[test]
fn metadata_by_key() {
    let mut header = GGUFHeaderType::default();
    let entries = [
        ("small", Uint32(6)),
        ("big", Uint64(131072)),
        ("eps", Float32(1e-5)),
        ("arch", String("llama".into())),
        ("signed", Int32(-1)),
    ];
    for (key, val) in entries {
        header.metadata_kv.push(GGUFMetadataKvType { key: key.into(), val });
    }

    assert_eq!(header.get("small"), Some(&Uint32(6)));
    assert_eq!(header.get("missing"), None);

    // both sizes of whole numbers work
    assert_eq!(header.get_number("small").unwrap(), 6);
    assert_eq!(header.get_number("big").unwrap(), 131072);
    // missing, or the wrong type, is an error
    assert!(header.get_number("missing").unwrap_err().to_string().contains("has no missing"));
    assert!(header.get_number("signed").unwrap_err().to_string().contains("not a whole number"));

    // with a default: only a missing key takes it
    assert_eq!(header.get_number_or("missing", 32).unwrap(), 32);
    assert_eq!(header.get_number_or("small", 32).unwrap(), 6);
    assert!(header.get_number_or("arch", 32).is_err());

    assert_eq!(header.get_f32_or("eps", 1.0).unwrap(), 1e-5);
    assert_eq!(header.get_f32_or("missing", 10000.0).unwrap(), 10000.0);
    assert!(header.get_f32_or("small", 1.0).is_err());

    assert_eq!(header.get_str("arch").unwrap(), "llama");
    assert!(header.get_str("small").is_err());
    assert!(header.get_str("missing").is_err());
}

#[test]
fn optional_tensors_and_f32_numbers() {
    let (file, _) = small_file(4, 2, 2);
    let layout = parse_bytes("optional", &file).unwrap();
    assert!(layout.has_tensor("matrix"));
    assert!(layout.has_tensor("norm"));
    assert!(!layout.has_tensor("output.weight"));

    let norm = layout.move_to_tensor("norm").unwrap();
    assert_eq!(norm.as_f32(), [1.5, -2.0]);
}
