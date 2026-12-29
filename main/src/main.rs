// the lmt command: reads the arguments, loads the model and runs it
// the spec is in design_choices.md

use clap::Parser;
use engine::{
    sampler::Sampler,
    tokenizer::{Tokenizer, write_piece},
    transformers::Transformer,
};
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

// these are relative, so lmt has to be run from the root of the repo
const IO_DIR: &str = "./main/io";
const TOKENIZER_PATH: &str = "./main/io/tokenizer.bin";
// --mp saves the name of the model in here, so that the next run still knows it
const CURRENT_MODEL_PATH: &str = "./main/io/current_model";
// used until --mp is set for the first time
const DEFAULT_MODEL: &str = "model.bin";

const EXAMPLES: &str = "\
examples:
  lmt --mp -b \"model.bin\"
  lmt --in \"Hi my name is john\" --config -t 0.5 -p 0.8 -s 42
  lmt --chat \"Hi my name is john\"";

// everything the user can set on the command line.
// clap reads the arguments into this struct, and the /// comments become the --help text
/// runs llama2.c models, use it from the root of the repo
#[derive(Parser, Debug)]
#[command(name = "lmt", arg_required_else_help = true, after_help = EXAMPLES)]
struct Args {
    // in an Option<Option<String>> the outer one says if the flag was given,
    // and the inner one if there was text after it
    /// choose the model in ./main/io, it is remembered for the next runs
    #[arg(long, value_name = "NAME")]
    mp: Option<Option<String>>,
    /// the model is a .bin file, the only kind for now. goes after --mp
    #[arg(short = 'b', value_name = "NAME", requires = "mp")]
    bin: Option<String>,
    /// show all of the models in ./main/io
    #[arg(long)]
    list: bool,

    /// run the model, TEXT is the start of the text
    #[arg(long = "in", value_name = "TEXT")]
    input: Option<Option<String>>,
    /// quick way to enter chat, same as --in TEXT -m 1
    #[arg(long, value_name = "TEXT", conflicts_with = "input")]
    chat: Option<Option<String>>,
    /// 0 = generate, 1 = chat
    #[arg(short = 'm', value_name = "INT", default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=1))]
    mode: u8,
    /// path to the tokenizer
    #[arg(short = 'z', value_name = "PATH", default_value = TOKENIZER_PATH)]
    tokenizer_path: String,
    /// system prompt, only for chat
    #[arg(short = 'y', value_name = "TEXT", default_value = "", hide_default_value = true)]
    system_prompt: String,

    /// run the model with the settings after it
    #[arg(long)]
    config: bool,
    /// temperature, 0 = always the most likely token
    #[arg(short = 't', value_name = "FLOAT", default_value_t = 1.0, value_parser = parse_temperature)]
    temperature: f32,
    /// p value for sampling, from 0 to 1
    #[arg(short = 'p', value_name = "FLOAT", default_value_t = 0.9, value_parser = parse_topp)]
    topp: f32,
    /// random seed
    #[arg(short = 's', value_name = "INT", default_value_t = 7777)]
    seed: u64,
    /// number of steps, 0 = as many as the model can
    #[arg(short = 'n', value_name = "INT", default_value_t = 256)]
    steps: usize,

    /// not written yet
    #[arg(long)]
    stats: bool,
    /// not written yet
    #[arg(long)]
    bench: bool,
    /// not written yet
    #[arg(long, value_name = "INT", num_args = 0..=1, default_missing_value = "5")]
    peek: Option<usize>,
}

fn parse_temperature(text: &str) -> Result<f32, String> {
    match text.parse::<f32>() {
        Ok(t) if t.is_finite() && t >= 0.0 => Ok(t),
        _ => Err("must be a number that is 0 or more".to_string()),
    }
}

fn parse_topp(text: &str) -> Result<f32, String> {
    match text.parse::<f32>() {
        Ok(p) if (0.0..=1.0).contains(&p) => Ok(p),
        _ => Err("must be a number from 0 to 1".to_string()),
    }
}

/// true if ./main/io/<model_name> exists and is a file, e.g. "model.bin"
fn check_point_exists(model_name: &str) -> bool {
    Path::new(IO_DIR).join(model_name).is_file()
}

/// --list: prints every model in ./main/io
fn list_models() -> Result<(), String> {
    let folder = std::fs::read_dir(IO_DIR)
        .map_err(|e| format!("can't open {IO_DIR}, run lmt from the root of the repo ({e})"))?;
    let mut names: Vec<String> = folder
        .flatten()
        .map(|file| file.file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".bin") && name != "tokenizer.bin")
        .collect();
    names.sort();
    if names.is_empty() {
        println!("no models in {IO_DIR}");
    }
    for name in names {
        println!("{name}");
    }
    Ok(())
}

/// the model from --mp, or else the one from last time, or else DEFAULT_MODEL
fn choose_model(from_args: &Option<String>) -> Result<String, String> {
    let name = match from_args {
        Some(name) => name.clone(),
        None => match std::fs::read_to_string(CURRENT_MODEL_PATH) {
            Ok(saved) => saved.trim().to_string(),
            Err(_) => DEFAULT_MODEL.to_string(),
        },
    };
    if !check_point_exists(&name) {
        return Err(format!(
            "there is no model {name:?} in {IO_DIR}\n\
             put it there, or choose another one with lmt --mp <name>, and run lmt from the root of the repo"
        ));
    }
    // only saved after the check, so a typo is not remembered
    if from_args.is_some() {
        std::fs::write(CURRENT_MODEL_PATH, &name)
            .map_err(|e| format!("can't save the model in {CURRENT_MODEL_PATH}: {e}"))?;
    }
    Ok(name)
}

/// writes text that continues the prompt, until steps tokens or until the model ends the text
fn generate(
    transformer: &mut Transformer,
    tokenizer: &Tokenizer,
    sampler: &mut Sampler,
    prompt: &str,
    steps: usize,
) -> io::Result<()> {
    // bos is on, so there is always at least one token
    let prompt_tokens = tokenizer.encode(prompt, true, false);
    let mut token = prompt_tokens[0];
    let mut out = io::stdout().lock();
    // the clock starts after the first token, which is slower because the file is still being read
    let mut start = None;
    let mut timed_tokens = 0;

    for pos in 0..steps {
        let logits = transformer.forward(token, pos);
        // inside the prompt the next token is already known, after it the sampler picks one
        let next = match prompt_tokens.get(pos + 1) {
            Some(&known) => known,
            None => sampler.sample(logits),
        };
        if start.is_some() {
            timed_tokens += 1;
        }
        // token 1 (bos) separates texts, so the model is done
        if next == 1 {
            break;
        }
        write_piece(&mut out, tokenizer.decode(token, next))?;
        // show it now, not when the line is full
        out.flush()?;
        token = next;
        start.get_or_insert_with(Instant::now);
    }
    writeln!(out)?;

    // stderr, so the text on stdout stays clean
    if let (Some(start), 1..) = (start, timed_tokens) {
        eprintln!("{:.1} tokens/s", timed_tokens as f64 / start.elapsed().as_secs_f64());
    }
    Ok(())
}

/// answers the user, then asks for the next message, until steps tokens are used up
#[allow(unused_variables)] // remove this line once chat is written
fn chat(
    transformer: &mut Transformer,
    tokenizer: &Tokenizer,
    sampler: &mut Sampler,
    user_prompt_cli: &str,
    system_prompt_cli: &str,
    steps: usize,
) -> io::Result<()> {
    Err(io::Error::other("chat is not written yet"))
}

fn run() -> Result<(), String> {
    // clap prints --help and the errors about wrong arguments by itself, then exits
    let args = Args::parse();
    if args.stats || args.bench || args.peek.is_some() {
        return Err("--stats, --bench and --peek are not written yet".to_string());
    }
    if args.list {
        return list_models();
    }

    // --mp <name> and --mp -b <name> mean the same
    let new_model = args.bin.or(args.mp.clone().flatten());
    if args.mp.is_some() && new_model.is_none() {
        return Err("--mp needs the name of a model after it".to_string());
    }
    // settings only make sense when the model runs, so --config starts it too
    let run_model = args.input.is_some() || args.chat.is_some() || args.config;
    if !run_model && new_model.is_none() {
        return Err("nothing to do, add --in or --chat (or see lmt --help)".to_string());
    }

    let model = choose_model(&new_model)?;
    // --mp alone only chooses the model
    if !run_model {
        println!("the model is now {model}");
        return Ok(());
    }

    let chat_mode = args.chat.is_some() || args.mode == 1;
    let prompt = args.chat.or(args.input).flatten().unwrap_or_default();

    let mut transformer = Transformer::build_transformer(&format!("{IO_DIR}/{model}"))
        .map_err(|e| format!("can't load the model {model}: {e}"))?;
    let vocab_size = transformer.vocab_size();
    let tokenizer = Tokenizer::build_tokenizer(&args.tokenizer_path, vocab_size)
        .map_err(|e| format!("can't load the tokenizer {}: {e}", args.tokenizer_path))?;
    let mut sampler = Sampler::build_sampler(vocab_size, args.temperature, args.topp, args.seed);

    // the kv cache only has room for seq_len tokens
    let seq_len = transformer.seq_len();
    let steps = if args.steps == 0 { seq_len } else { args.steps.min(seq_len) };

    let result = if chat_mode {
        chat(&mut transformer, &tokenizer, &mut sampler, &prompt, &args.system_prompt, steps)
    } else {
        generate(&mut transformer, &tokenizer, &mut sampler, &prompt, steps)
    };
    result.map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("lmt: {message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(words: &[&str]) -> Result<Args, clap::Error> {
        Args::try_parse_from([&["lmt"], words].concat())
    }

    #[test]
    fn mp_works_with_and_without_b() {
        assert_eq!(parse(&["--mp", "a.bin"]).unwrap().mp, Some(Some("a.bin".to_string())));
        assert_eq!(parse(&["--mp", "-b", "a.bin"]).unwrap().bin, Some("a.bin".to_string()));
        assert!(parse(&["--mp", "-b"]).is_err());
    }

    #[test]
    fn config_changes_only_what_is_given() {
        let args = parse(&["--in", "Hi", "--config", "-t", "0.5", "-s", "42"]).unwrap();
        assert_eq!(args.input, Some(Some("Hi".to_string())));
        assert_eq!((args.temperature, args.seed), (0.5, 42));
        assert_eq!((args.topp, args.steps, args.mode), (0.9, 256, 0));
    }

    #[test]
    fn the_text_is_optional() {
        // the next word is a flag and not the text
        let args = parse(&["--chat", "-t", "0"]).unwrap();
        assert_eq!((args.chat, args.temperature), (Some(None), 0.0));
        assert_eq!(parse(&["--in", "Hi", "--peek"]).unwrap().peek, Some(5));
    }

    #[test]
    fn wrong_input_is_an_error() {
        for words in [
            &["-s"][..], &["-s", "abc"], &["-t=-1"], &["-t", "nan"], &["-p", "1.5"],
            &["-n=-5"], &["-m", "2"], &["--wat"], &["-b", "a.bin"],
        ] {
            assert!(parse(words).is_err(), "{words:?}");
        }
    }
}
