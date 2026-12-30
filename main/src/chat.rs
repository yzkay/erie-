// the chat loop of lmt, for models that were trained with the llama 2 chat format

use crate::runner::Runner;
use engine::legacy::tokenizer::write_piece;
use engine::model::design::inference::sampler::Sampler;
use std::io::{self, Write};

/// answers the user, then asks for the next message, until steps tokens are used up.
/// user_prompt_cli is the first message, if it is empty the user is asked for one.
/// steps is for the whole conversation, because all of it has to fit in the kv cache
pub fn chat(
    runner: &mut Runner,
    sampler: &mut Sampler,
    user_prompt_cli: &str,
    system_prompt_cli: &str,
    steps: usize,
) -> io::Result<()> {
    let mut out = io::stdout().lock();
    let mut message = user_prompt_cli.trim().to_string();
    // the place in the conversation. it never goes back to 0,
    // that is how the model remembers the earlier messages
    let mut pos = 0;
    // the model writes this token when its answer is done
    let eos = runner.eos();

    'conversation: loop {
        while message.is_empty() {
            match read_message(&mut out)? {
                Some(line) => message = line,
                None => return Ok(()), // ctrl-d
            }
        }
        // the system prompt is only a part of the first message
        let system_prompt = if pos == 0 { system_prompt_cli } else { "" };
        let prompt_tokens = runner.encode(&render(&message, system_prompt))?;
        message.clear();
        // there has to be room for the message and at least one token of the answer
        if pos + prompt_tokens.len() >= steps {
            break;
        }

        // read the message. the last token is left for the loop below,
        // since its logits give the first token of the answer
        let (&last, before) = prompt_tokens.split_last().unwrap();
        runner.read(before, pos)?;
        pos += before.len();

        write!(out, "Assistant: ")?;
        out.flush()?;
        let mut token = last;
        let mut first = true;
        runner.new_text();
        loop {
            if pos == steps {
                writeln!(out)?;
                break 'conversation;
            }
            let logits = runner.forward(token, pos)?;
            pos += 1;
            // the end token went through the model too, because it belongs to the format
            if token == eos {
                break;
            }
            let next = sampler.sample(logits);
            if next == eos {
                writeln!(out)?;
            } else {
                let piece = runner.decode(token, next);
                // answers start with a space, but there already is one after "Assistant:".
                // some models (Llama 2 chat) first write a lone space token, so this goes on
                // until something is printed
                let piece = match first {
                    true => piece.strip_prefix(b" ").unwrap_or(&piece),
                    false => &piece,
                };
                write_piece(&mut out, piece)?;
                out.flush()?;
                if !piece.is_empty() {
                    first = false;
                }
            }
            token = next;
        }
    }
    eprintln!("the conversation is full ({steps} tokens), -n 0 gives the most room");
    Ok(())
}

/// asks for one line, None means that there is no more input
fn read_message(out: &mut impl Write) -> io::Result<Option<String>> {
    write!(out, "User: ")?;
    out.flush()?;
    let mut line = String::new();
    if io::stdin().read_line(&mut line)? == 0 {
        writeln!(out)?;
        return Ok(None);
    }
    Ok(Some(line.trim().to_string()))
}

/// puts a message into the llama 2 chat format, same as chat_completion in meta's generation.py.
/// the <s> in front of every message is added by encode
fn render(message: &str, system_prompt: &str) -> String {
    if system_prompt.is_empty() {
        format!("[INST] {message} [/INST]")
    } else {
        format!("[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{message} [/INST]")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_follows_the_llama_2_format() {
        assert_eq!(render("Hi", ""), "[INST] Hi [/INST]");
        assert_eq!(render("Hi", "Be nice"), "[INST] <<SYS>>\nBe nice\n<</SYS>>\n\nHi [/INST]");
    }
}
