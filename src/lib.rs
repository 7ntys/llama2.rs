use std::{
    io::{Error, Write},
    time::Instant,
};

use crate::{
    config::Config, sampler::Sampler, tokenizer::Tokenizer, transformer::Transformer,
    weights::Weights,
};

mod config;
mod kernels;
mod runstate;
mod sampler;
mod tokenizer;
mod transformer;
mod weights;

pub fn entry_point(
    weight_path: String,
    tokenizer_path: String,
    temperature: f32,
    seed: u64,
    top_p: f32,
    prompt: String,
) -> Result<(), Error> {
    let mut transformer = Transformer::build_transformer(weight_path.as_str())?;
    let tokenizer = Tokenizer::new(tokenizer_path.as_str(), &transformer.cfg)?;
    let mut sampler = Sampler::build_sampler(temperature, seed, top_p);

    let mut timer_decode: Option<Instant> = None;

    // Create a story :
    let mut token = 1;
    let mut pos = 0;
    let mut output = std::io::stdout();

    // Test encoding prompt:
    let prompt_tokens = tokenizer.encode(&prompt);

    // hard kv cache limit
    let prefill_timer: Instant = Instant::now();
    let mut time_elapsed_prefill: f64 = 0.0;
    while pos < transformer.cfg.seq_len {
        let logits = transformer.forward(token, pos);
        let next: usize;

        if pos == prompt_tokens.len() - 1 {
            time_elapsed_prefill = prefill_timer.elapsed().as_secs_f64();
            timer_decode = Some(Instant::now());
        }
        if pos < prompt_tokens.len() - 1 {
            next = prompt_tokens[pos + 1];
        } else {
            next = sampler.sample(logits);
        }

        if next == 1 {
            break;
        }

        let value = tokenizer.decode(token, next);
        output.write_all(value)?;
        output.flush()?;

        pos += 1;
        token = next;
    }

    if let Some(t) = timer_decode {
        let time_elapsed_decode = t.elapsed().as_secs_f64();

        let token_per_second_decode = (pos - prompt_tokens.len()) as f64 / time_elapsed_decode;
        let token_per_second_prefill = prompt_tokens.len() as f64 / time_elapsed_prefill;
        eprintln!(
            "Prefill toks/s: {token_per_second_prefill}\nDecode tok/s : {token_per_second_decode}"
        );
    }

    Ok(())
}
