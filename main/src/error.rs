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

/// something went wrong with a model, either while loading it or while running it
#[derive(Debug)]
pub enum ModelError {
    Load(String),       // a missing tensor, a wrong shape, an unknown architecture
    Forward(String),    // a position past the end of the context, an unknown token id
}

impl LmErrors for ModelError {
    fn message(&self) -> &str {
        match self {
            ModelError::Load(message) => message,
            ModelError::Forward(message) => message,
        }
    }
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            ModelError::Load(message) => write!(f, "could not load the model: {message}"),
            ModelError::Forward(message) => write!(f, "could not run the model: {message}"),
        }
    }
}

impl Error for ModelError {}

// the file is only read while loading, so a ReaderError always becomes a Load error
impl From<ReaderError> for ModelError {
    fn from(error: ReaderError) -> Self {
        ModelError::Load(error.to_string())
    }
}

impl From<ModelError> for String {
    fn from(error: ModelError) -> Self {
        error.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reader_error_becomes_a_load_error() {
        fn load() -> Result<(), ModelError> {
            Err(ReaderError::at(24, "file ends too early"))?
        }
        let error = load().unwrap_err();
        assert!(matches!(error, ModelError::Load(_)));
        assert_eq!(error.to_string(), "could not load the model: file ends too early (at byte 24)");

        let error = ModelError::Forward("position 256 is past the end".into());
        assert_eq!(error.message(), "position 256 is past the end");
        assert_eq!(error.to_string(), "could not run the model: position 256 is past the end");
    }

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
