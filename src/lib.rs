use std::{
    io::{Error, Write},
    time::{self, Duration, Instant},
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

pub fn generate(
    tokenizer: &Tokenizer,
    prompt: &str,
    transformer: &mut Transformer,
    sampler: &mut Sampler,
    output: &mut impl Write,
    max_tokens: usize,
) -> Result<GenerateStats, Error> {
    let ttft_timer_start = Instant::now();
    // Encode prompt (starts with BOS = 1):
    let prompt_tokens = tokenizer.encode(&prompt);
    if prompt_tokens.len() > transformer.cfg.seq_len {
        return Err(Error::other("prompt is longer than seq_len"));
    }

    // Prefill: the whole prompt in one batched forward.
    let logits = transformer.forward_batch(&prompt_tokens, 0);
    let mut next = sampler.sample(logits);
    let ttft = ttft_timer_start.elapsed();

    // Echo the prompt itself (BOS excluded).
    for i in 1..prompt_tokens.len() {
        output.write_all(tokenizer.decode(prompt_tokens[i - 1], prompt_tokens[i]))?;
    }
    output.flush()?;

    // Decode: one token at a time.
    let mut itl: Vec<Duration> = vec![];
    let mut pos = prompt_tokens.len() - 1;
    let mut token = prompt_tokens[pos];
    let mut last_token_pushed: Option<Instant> = None;
    while next != 1 {
        output.write_all(tokenizer.decode(token, next))?;
        output.flush()?;
        let now = Instant::now();
        if let Some(last) = last_token_pushed {
            itl.push(now - last);
        }

        // Did we reach max_tokens ?
        if itl.len() + 1 == max_tokens {
            break;
        }

        last_token_pushed = Some(now);
        pos += 1;
        token = next;
        if pos >= transformer.cfg.seq_len {
            break;
        }
        let logits = transformer.forward(token, pos);
        next = sampler.sample(logits);
    }
    let decode_tokens = itl.len();
    let stats = GenerateStats {
        decode_tokens,
        prefill_tokens: prompt_tokens.len(),
        ttft,
        itl,
    };

    Ok(stats)
}

pub struct GenerateStats {
    pub decode_tokens: usize,
    pub prefill_tokens: usize,
    pub ttft: std::time::Duration,
    pub itl: Vec<std::time::Duration>,
}

pub fn entry_point(
    weight_path: String,
    tokenizer_path: String,
    temperature: f32,
    seed: u64,
    top_p: f32,
    prompt: String,
    max_tokens: usize,
) -> Result<(), Error> {
    let mut transformer = Transformer::build_transformer(weight_path.as_str())?;
    let tokenizer = Tokenizer::new(tokenizer_path.as_str(), &transformer.cfg)?;
    let mut sampler = Sampler::build_sampler(temperature, seed, top_p);
    let mut output = std::io::stdout();

    let stats = generate(
        &tokenizer,
        &prompt,
        &mut transformer,
        &mut sampler,
        &mut output,
        max_tokens,
    )?;

    let total_decode_duration: Duration = stats.itl.iter().sum();

    let prefill_toks = stats.prefill_tokens as f64 / stats.ttft.as_secs_f64();
    let decode_toks = stats.decode_tokens as f64 / total_decode_duration.as_secs_f64();

    eprintln!("Prefill toks/s: {prefill_toks}\nDecode tok/s : {decode_toks}");

    Ok(())
}
