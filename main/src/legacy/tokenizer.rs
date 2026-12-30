// turns text into token ids (encode) and token ids back into text (decode)
// port of the tokenizer in run.c

use std::collections::HashMap;
use std::io::{self, Error, ErrorKind, Write};

pub struct Tokenizer {
    vocab: Vec<Vec<u8>>,                    // the text of each token, vocab[id]            (vocab_size, )
    vocab_scores: Vec<f32>,                 // how good a merge into this token is          (vocab_size, )
    token_ids: HashMap<Vec<u8>, usize>,     // the other way around, text -> id
    byte_pieces: [u8; 256],                 // every possible byte, decode hands out slices of it
}

impl Tokenizer {
    // the file is one i32 (the longest piece, not needed here), then for each token:
    // its score (f32), the length of its text (i32), and the text itself
    pub fn build_tokenizer(path: &str, vocab_size: usize) -> Result<Tokenizer, io::Error> {
        let data = std::fs::read(path)?;
        // what is still unread, every take cuts a piece off the front
        let mut rest = &data[..];
        let mut take = |n: usize| -> Result<&[u8], io::Error> {
            if n > rest.len() {
                return Err(Error::new(ErrorKind::InvalidData, "tokenizer file is too short or damaged"));
            }
            let (front, back) = rest.split_at(n);
            rest = back;
            Ok(front)
        };

        take(4)?;
        let mut vocab = Vec::with_capacity(vocab_size);
        let mut vocab_scores = Vec::with_capacity(vocab_size);
        let mut token_ids = HashMap::with_capacity(vocab_size);
        for id in 0..vocab_size {
            let score = f32::from_le_bytes(take(4)?.try_into().unwrap());
            // a negative length turns into a huge usize, which take then refuses
            let len = i32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
            let piece = take(len)?.to_vec();
            token_ids.insert(piece.clone(), id);
            vocab.push(piece);
            vocab_scores.push(score);
        }
        // byte_pieces[i] = i
        let byte_pieces = std::array::from_fn(|i| i as u8);
        Ok(Tokenizer { vocab, vocab_scores, token_ids, byte_pieces })
    }

    /// text -> token ids. bos puts token 1 in front, eos puts token 2 at the end.
    pub fn encode(&self, text: &str, bos: bool, eos: bool) -> Vec<usize> {
        let mut tokens = vec![];
        if bos {
            tokens.push(1);
        }
        // llama's tokenizer always puts a space in front of the text
        if !text.is_empty() {
            tokens.extend(self.token_ids.get(&b" "[..]));
        }

        // start with one token per character
        for c in text.chars() {
            let mut utf8 = [0u8; 4];
            let bytes = c.encode_utf8(&mut utf8).as_bytes();
            match self.token_ids.get(bytes) {
                Some(&id) => tokens.push(id),
                // not in the vocab, so one token per byte
                // + 3 because <unk>, <s> and </s> come before the byte tokens
                None => tokens.extend(bytes.iter().map(|&b| b as usize + 3)),
            }
        }

        // byte pair encoding: keep merging the neighbours with the best score
        // until no two neighbours make a token together
        let mut merged = vec![];        // buffer for the text of two neighbours
        loop {
            let mut best: Option<(f32, usize, usize)> = None;   // (score, position, new id)
            for i in 1..tokens.len() {
                merged.clear();
                merged.extend_from_slice(&self.vocab[tokens[i - 1]]);
                merged.extend_from_slice(&self.vocab[tokens[i]]);
                if let Some(&id) = self.token_ids.get(&merged) {
                    let score = self.vocab_scores[id];
                    // > and not >=, so the first one wins a tie
                    if best.is_none_or(|(best_score, _, _)| score > best_score) {
                        best = Some((score, i - 1, id));
                    }
                }
            }
            let Some((_, pos, id)) = best else { break };
            // two tokens become one
            tokens[pos] = id;
            tokens.remove(pos + 1);
        }

        if eos {
            tokens.push(2);
        }
        tokens
    }

    /// token id -> its text. prev_token is the token before it.
    /// returns bytes and not a &str, because a character like an emoji can be
    /// split over several tokens, and half a character is not a valid str
    pub fn decode(&self, prev_token: usize, token: usize) -> &[u8] {
        let piece = &self.vocab[token][..];
        // the space that encode put in front of the text
        if prev_token == 1 && piece.starts_with(b" ") {
            return &piece[1..];
        }
        // the byte tokens 3..=258 are written like <0x0A>, give back the byte itself
        if (3..3 + 256).contains(&token) {
            return &self.byte_pieces[token - 3..][..1];
        }
        piece
    }
}

/// writes a decoded piece to out (stdout, for example).
/// skips control bytes like the bell or backspace, which would mess up the terminal
pub fn write_piece(out: &mut impl Write, piece: &[u8]) -> io::Result<()> {
    if let [byte] = piece {
        if byte.is_ascii_control() && !byte.is_ascii_whitespace() {
            return Ok(());
        }
    }
    out.write_all(piece)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPACE: usize = 259;
    const A: usize = 260;
    const B: usize = 261;
    const AB: usize = 262;
    const SPACE_A: usize = 263;
    const E_ACUTE: usize = 264;
    const VOCAB_SIZE: usize = 265;

    // a tiny tokenizer.bin: the 3 special tokens, the 256 raw bytes, then a few pieces
    fn tiny_file() -> Vec<u8> {
        let mut pieces: Vec<(String, f32)> = vec![];
        for special in ["<unk>", "<s>", "</s>"] {
            pieces.push((special.to_string(), 0.0));
        }
        for byte in 0..256 {
            pieces.push((format!("<0x{byte:02X}>"), 0.0));
        }
        // "ab" has the higher score, so it wins over " a" when both are possible
        for (piece, score) in [(" ", -9.0), ("a", -9.0), ("b", -9.0), ("ab", -1.0), (" a", -2.0), ("é", -9.0)] {
            pieces.push((piece.to_string(), score));
        }
        let mut file = 6i32.to_le_bytes().to_vec();
        for (piece, score) in pieces {
            file.extend(score.to_le_bytes());
            file.extend((piece.len() as i32).to_le_bytes());
            file.extend(piece.as_bytes());
        }
        file
    }

    fn build(name: &str, bytes: &[u8]) -> Result<Tokenizer, io::Error> {
        let path = std::env::temp_dir().join(format!("lm_metal_{}_{name}.bin", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let result = Tokenizer::build_tokenizer(path.to_str().unwrap(), VOCAB_SIZE);
        std::fs::remove_file(&path).unwrap();
        result
    }

    #[test]
    fn encode_merges_the_best_scoring_pair_first() {
        let t = build("merge", &tiny_file()).unwrap();
        assert_eq!(t.encode("ab", false, false), [SPACE, AB]);
        assert_eq!(t.encode("aab", false, false), [SPACE_A, AB]);
    }

    #[test]
    fn encode_adds_bos_and_eos_when_asked() {
        let t = build("bos", &tiny_file()).unwrap();
        assert_eq!(t.encode("b", true, true), [1, SPACE, B, 2]);
        assert_eq!(t.encode("", true, false), [1]);
    }

    #[test]
    fn encode_uses_raw_bytes_for_unknown_characters() {
        let t = build("bytes", &tiny_file()).unwrap();
        assert_eq!(t.encode("é", false, false), [SPACE, E_ACUTE]);
        // ñ is the two bytes C3 B1, and byte tokens start at id 3
        assert_eq!(t.encode("ñ", false, false), [SPACE, 0xC3 + 3, 0xB1 + 3]);
    }

    #[test]
    fn decode_gives_back_the_text() {
        let t = build("decode", &tiny_file()).unwrap();
        assert_eq!(t.decode(A, SPACE_A), b" a");
        assert_eq!(t.decode(A, 0xC3 + 3), [0xC3]);
    }

    #[test]
    fn decode_drops_the_space_right_after_bos() {
        let t = build("space", &tiny_file()).unwrap();
        assert_eq!(t.decode(1, SPACE_A), b"a");
    }

    #[test]
    fn a_damaged_file_is_an_error() {
        let file = tiny_file();
        assert!(build("short", &file[..file.len() - 1]).is_err());
        assert!(build("empty", &[]).is_err());
        // a length of -1
        let mut bad_length = file.clone();
        bad_length[8..12].copy_from_slice(&(-1i32).to_le_bytes());
        assert!(build("length", &bad_length).is_err());
    }

    #[test]
    fn write_piece_skips_control_bytes() {
        let mut out = vec![];
        for piece in [&b"hi"[..], b"\n", b"\x07", b"", &[0xC3], &[0xB1]] {
            write_piece(&mut out, piece).unwrap();
        }
        assert_eq!(out, "hi\nñ".as_bytes());
    }
}
