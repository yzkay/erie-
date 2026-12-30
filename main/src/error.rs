// errors that lmt shows to the user
// every kind of error is its own struct, and implements LmErrors

use std::{error::Error, fmt, io};

/// what every error in lmt can do
pub trait LmErrors: Error {
    /// what went wrong, in plain words
    fn message(&self) -> &str;

    /// prints the error to the terminal
    fn announce(&self) {
        eprintln!("lmt: {self}");
    }
}

/// something went wrong while reading or parsing a file
#[derive(Debug)]
pub struct ReaderError {
    message: String,
    position: Option<usize>,    // the byte where it went wrong, if we know it
}

impl ReaderError {
    pub fn new(message: impl Into<String>) -> Self {
        Self { message: message.into(), position: None }
    }

    /// same as new, but also says at which byte of the file it happened
    pub fn at(position: usize, message: impl Into<String>) -> Self {
        Self { message: message.into(), position: Some(position) }
    }
}

impl LmErrors for ReaderError {
    fn message(&self) -> &str {
        &self.message
    }
}

// how the error looks when it is printed with {}
impl fmt::Display for ReaderError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self.position {
            Some(position) => write!(f, "{} (at byte {position})", self.message),
            None => write!(f, "{}", self.message),
        }
    }
}

impl Error for ReaderError {}

// lets ? turn an io error (like a missing file) into a ReaderError
impl From<io::Error> for ReaderError {
    fn from(error: io::Error) -> Self {
        Self::new(error.to_string())
    }
}

// lets ? work in main.rs, where the functions return Result<_, String>
impl From<ReaderError> for String {
    fn from(error: ReaderError) -> Self {
        error.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shows_the_position_only_if_known() {
        assert_eq!(ReaderError::new("not a GGUF file").to_string(), "not a GGUF file");
        assert_eq!(ReaderError::at(24, "file ends too early").to_string(), "file ends too early (at byte 24)");
        assert_eq!(ReaderError::at(24, "file ends too early").message(), "file ends too early");
    }

    #[test]
    fn question_mark_converts_errors() {
        fn open() -> Result<(), ReaderError> {
            std::fs::File::open("/no/such/file")?;
            Ok(())
        }
        fn run() -> Result<(), String> {
            open()?;
            Ok(())
        }
        assert!(run().unwrap_err().contains("No such file"));
    }
}
