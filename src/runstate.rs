use std::vec;

use crate::config::Config;

pub struct RunState {
    pub(crate) x: Vec<f32>,
    pub(crate) scratch: Vec<f32>,
    pub(crate) attention_out: Vec<f32>,
    pub(crate) ffn_gate: Vec<f32>,
    pub(crate) ffn_up: Vec<f32>,
    pub(crate) q: Vec<f32>,
    pub(crate) attention_scores: Vec<f32>,
    pub(crate) logits: Vec<f32>,
    pub(crate) key_cache: Vec<f32>,
    pub(crate) value_cache: Vec<f32>,
}

impl RunState {
    pub fn new(cfg: &Config) -> Self {
        let x: Vec<f32> = vec![0.0; cfg.transformer_dimension * cfg.seq_len];
        let scratch: Vec<f32> = vec![0.0; cfg.transformer_dimension * cfg.seq_len];
        let attention_out: Vec<f32> = vec![0.0; cfg.transformer_dimension * cfg.seq_len];

        let ffn_gate: Vec<f32> = vec![0.0; cfg.hidden_dimension * cfg.seq_len];
        let ffn_up: Vec<f32> = vec![0.0; cfg.hidden_dimension * cfg.seq_len];

        let q: Vec<f32> = vec![0.0; cfg.transformer_dimension * cfg.seq_len];
        let attention_scores: Vec<f32> = vec![0.0; cfg.n_heads * cfg.seq_len];

        let logits: Vec<f32> = vec![0.0; cfg.vocab_size];

        let key_cache: Vec<f32> = vec![0.0; cfg.n_layers * cfg.seq_len * cfg.kv_dim];
        let value_cache: Vec<f32> = vec![0.0; cfg.n_layers * cfg.seq_len * cfg.kv_dim];

        Self {
            x,
            scratch,
            attention_out,
            ffn_gate,
            ffn_up,
            q,
            attention_scores,
            logits,
            key_cache,
            value_cache,
        }
    }
}
