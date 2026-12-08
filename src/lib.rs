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

    let mut output = std::io::stdout();

    // Encode prompt (starts with BOS = 1):
    let prompt_tokens = tokenizer.encode(&prompt);
    if prompt_tokens.len() > transformer.cfg.seq_len {
        return Err(Error::other("prompt is longer than seq_len"));
    }

    // Prefill: the whole prompt in one batched forward.
    let prefill_timer: Instant = Instant::now();
    let logits = transformer.forward_batch(&prompt_tokens, 0);
    let time_elapsed_prefill = prefill_timer.elapsed().as_secs_f64();
    let mut next = sampler.sample(logits);

    // Echo the prompt itself (BOS excluded).
    for i in 1..prompt_tokens.len() {
        output.write_all(tokenizer.decode(prompt_tokens[i - 1], prompt_tokens[i]))?;
    }
    output.flush()?;

    // Decode: one token at a time.
    let timer_decode = Instant::now();
    let mut pos = prompt_tokens.len() - 1;
    let mut token = prompt_tokens[pos];
    while next != 1 {
        output.write_all(tokenizer.decode(token, next))?;
        output.flush()?;

        pos += 1;
        token = next;
        if pos >= transformer.cfg.seq_len {
            break;
        }
        let logits = transformer.forward(token, pos);
        next = sampler.sample(logits);
    }

    let time_elapsed_decode = timer_decode.elapsed().as_secs_f64();
    let token_per_second_decode = pos.saturating_sub(prompt_tokens.len()) as f64 / time_elapsed_decode;
    let token_per_second_prefill = prompt_tokens.len() as f64 / time_elapsed_prefill;
    eprintln!(
        "Prefill toks/s: {token_per_second_prefill}\nDecode tok/s : {token_per_second_decode}"
    );

    Ok(())
}
