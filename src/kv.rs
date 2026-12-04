use crate::cache::KvConfig;
use crate::hash::{mix64, SplitMix64};
use crate::TokenId;

/// KV values for `num_tokens` tokens in token-major layout:
/// `[token][layer][head][dim]`, separate arrays for K and V.
#[derive(Clone, Debug)]
pub struct KvForTokens {
    pub kv: KvConfig,
    pub num_tokens: usize,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

impl KvForTokens {
    pub fn new(kv: KvConfig, num_tokens: usize) -> Self {
        let len = num_tokens * kv.num_layers * kv.head_elems();
        Self {
            kv,
            num_tokens,
            k: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    fn index(&self, token: usize, layer: usize) -> usize {
        (token * self.kv.num_layers + layer) * self.kv.head_elems()
    }

    pub fn k_slice(&self, token: usize, layer: usize) -> &[f32] {
        let i = self.index(token, layer);
        &self.k[i..i + self.kv.head_elems()]
    }

    pub fn v_slice(&self, token: usize, layer: usize) -> &[f32] {
        let i = self.index(token, layer);
        &self.v[i..i + self.kv.head_elems()]
    }

    pub fn k_slice_mut(&mut self, token: usize, layer: usize) -> &mut [f32] {
        let i = self.index(token, layer);
        &mut self.k[i..i + self.kv.head_elems()]
    }

    pub fn v_slice_mut(&mut self, token: usize, layer: usize) -> &mut [f32] {
        let i = self.index(token, layer);
        &mut self.v[i..i + self.kv.head_elems()]
    }

    /// Copy a contiguous token range into a new batch (for suffix writes).
    pub fn slice(&self, start: usize, len: usize) -> KvForTokens {
        assert!(start + len <= self.num_tokens);
        let he = self.kv.head_elems();
        let per_token = self.kv.num_layers * he;
        let mut out = KvForTokens::new(self.kv, len);
        let s = start * per_token;
        let e = (start + len) * per_token;
        out.k.copy_from_slice(&self.k[s..e]);
        out.v.copy_from_slice(&self.v[s..e]);
        out
    }
}

fn unit(seed: u64) -> f32 {
    ((mix64(seed) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

/// Cheap, deterministic KV whose values depend on the *entire token prefix*.
/// Used by the workload simulator: it catches wrongly shared blocks without
/// running the toy transformer for every request.
pub fn synthetic_kv(prompt: &[TokenId], start: usize, kv: KvConfig) -> KvForTokens {
    assert!(start <= prompt.len());
    let mut out = KvForTokens::new(kv, prompt.len() - start);
    let he = kv.head_elems();
    let mut prefix_hash = 0xCBF2_9CE4_8422_2325u64;
    for (pos, &tok) in prompt.iter().enumerate() {
        prefix_hash = mix64(prefix_hash ^ tok as u64);
        if pos < start {
            continue;
        }
        for layer in 0..kv.num_layers {
            for e in 0..he {
                let base = prefix_hash
                    ^ (layer as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (e as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
                let i = ((pos - start) * kv.num_layers + layer) * he + e;
                out.k[i] = unit(base ^ 0xA5A5_5A5A_1234_5678) * 0.25;
                out.v[i] = unit(base ^ 0x0123_4567_89AB_CDEF) * 0.25;
            }
        }
    }
    out
}

#[derive(Clone, Debug)]
struct LayerWeights {
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
}

/// Deterministic two-layer causal transformer used as a correctness oracle.
/// It is deliberately small; only the cached-vs-fresh comparison matters.
#[derive(Clone, Debug)]
pub struct ToyModel {
    kv: KvConfig,
    vocab: usize,
    max_pos: usize,
    d: usize,
    emb: Vec<f32>,
    pos: Vec<f32>,
    layers: Vec<LayerWeights>,
}

pub struct PrefillOutput {
    pub kv: KvForTokens,
    pub logits: Vec<f32>,
}

impl ToyModel {
    pub fn new(kv: KvConfig) -> Self {
        let vocab = 512usize;
        let max_pos = 4096usize;
        let d = kv.head_elems();
        let mut rng = SplitMix64::new(0x5EED_CAFE_D00D_1234);
        let emb = (0..vocab * d).map(|_| rng.next_f32() * 0.15).collect();
        let pos = (0..max_pos * d).map(|_| rng.next_f32() * 0.05).collect();
        let scale = 0.15 / (d as f32).sqrt();
        let mut layers = Vec::new();
        for _ in 0..kv.num_layers {
            let mat = |rng: &mut SplitMix64| {
                (0..d * d)
                    .map(|_| rng.next_f32() * scale)
                    .collect::<Vec<_>>()
            };
            let wq = mat(&mut rng);
            let wk = mat(&mut rng);
            let wv = mat(&mut rng);
            let wo = mat(&mut rng);
            layers.push(LayerWeights { wq, wk, wv, wo });
        }
        Self {
            kv,
            vocab,
            max_pos,
            d,
            emb,
            pos,
            layers,
        }
    }

    pub fn kv_config(&self) -> KvConfig {
        self.kv
    }

    pub fn prefill(&self, tokens: &[TokenId]) -> PrefillOutput {
        assert!(!tokens.is_empty(), "prefill needs at least one token");
        assert!(tokens.len() <= self.max_pos, "prompt exceeds toy context");
        let n = tokens.len();
        let d = self.d;
        let mut h = vec![0.0; n * d];
        for (i, &tok) in tokens.iter().enumerate() {
            let tok = tok as usize;
            assert!(tok < self.vocab, "token {tok} outside toy vocabulary");
            for j in 0..d {
                h[i * d + j] = self.emb[tok * d + j] + self.pos[i * d + j];
            }
        }
        let mut kv = KvForTokens::new(self.kv, n);
        for layer in 0..self.kv.num_layers {
            self.run_layer(&mut h, layer, &mut kv, true);
        }
        let logits = self.logits_from_hidden(&h, n);
        PrefillOutput { kv, logits }
    }

    /// Recompute logits while reading layer K/V from a (possibly cached) batch.
    pub fn logits_from_kv(&self, tokens: &[TokenId], cached: &KvForTokens) -> Vec<f32> {
        assert_eq!(tokens.len(), cached.num_tokens);
        assert_eq!(cached.kv, self.kv);
        let n = tokens.len();
        let d = self.d;
        let mut h = vec![0.0; n * d];
        for (i, &tok) in tokens.iter().enumerate() {
            let tok = tok as usize;
            for j in 0..d {
                h[i * d + j] = self.emb[tok * d + j] + self.pos[i * d + j];
            }
        }
        let mut kv = cached.clone();
        for layer in 0..self.kv.num_layers {
            self.run_layer(&mut h, layer, &mut kv, false);
        }
        self.logits_from_hidden(&h, n)
    }

    fn run_layer(&self, h: &mut [f32], layer: usize, kv: &mut KvForTokens, recompute_kv: bool) {
        let d = self.d;
        let n = h.len() / d;
        let mut x = vec![0.0; n * d];
        for i in 0..n {
            rmsnorm(&h[i * d..(i + 1) * d], &mut x[i * d..(i + 1) * d]);
        }
        let w = &self.layers[layer];
        let mut q = vec![0.0; n * d];
        matmul(&x, &w.wq, &mut q, n, d);
        if recompute_kv {
            let mut k = vec![0.0; n * d];
            let mut v = vec![0.0; n * d];
            matmul(&x, &w.wk, &mut k, n, d);
            matmul(&x, &w.wv, &mut v, n, d);
            for i in 0..n {
                kv.k_slice_mut(i, layer)
                    .copy_from_slice(&k[i * d..(i + 1) * d]);
                kv.v_slice_mut(i, layer)
                    .copy_from_slice(&v[i * d..(i + 1) * d]);
            }
        }
        let mut attn = vec![0.0; n * d];
        self.attention(&q, kv, layer, n, &mut attn);
        let mut proj = vec![0.0; n * d];
        matmul(&attn, &w.wo, &mut proj, n, d);
        for i in 0..n * d {
            h[i] += proj[i];
        }
    }

    fn attention(&self, q: &[f32], kv: &KvForTokens, layer: usize, n: usize, out: &mut [f32]) {
        let d = self.d;
        let heads = self.kv.num_heads;
        let hd = self.kv.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut scores = vec![0.0f32; n];
        for i in 0..n {
            for head in 0..heads {
                let qo = i * d + head * hd;
                for (j, score) in scores[..=i].iter_mut().enumerate() {
                    let ko = head * hd;
                    let mut dot = 0.0f32;
                    for e in 0..hd {
                        dot += q[qo + e] * kv.k_slice(j, layer)[ko + e];
                    }
                    *score = dot * scale;
                }
                let mut max = f32::NEG_INFINITY;
                for s in &scores[..=i] {
                    max = max.max(*s);
                }
                let mut sum = 0.0f32;
                for s in &mut scores[..=i] {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                for s in &mut scores[..=i] {
                    *s /= sum;
                }
                let oo = i * d + head * hd;
                for e in 0..hd {
                    let mut acc = 0.0f32;
                    for (j, &p) in scores[..=i].iter().enumerate() {
                        acc += p * kv.v_slice(j, layer)[head * hd + e];
                    }
                    out[oo + e] = acc;
                }
            }
        }
    }

    fn logits_from_hidden(&self, h: &[f32], n: usize) -> Vec<f32> {
        let d = self.d;
        let mut norm = vec![0.0; d];
        rmsnorm(&h[(n - 1) * d..n * d], &mut norm);
        let mut logits = vec![0.0f32; self.vocab];
        for (v, logit) in logits.iter_mut().enumerate() {
            let row = &self.emb[v * d..(v + 1) * d];
            let mut dot = 0.0f32;
            for j in 0..d {
                dot += norm[j] * row[j];
            }
            *logit = dot;
        }
        logits
    }
}

fn rmsnorm(src: &[f32], dst: &mut [f32]) {
    let mut mean_sq = 0.0f32;
    for &x in src {
        mean_sq += x * x;
    }
    mean_sq /= src.len() as f32;
    let scale = 1.0 / (mean_sq + 1e-5).sqrt();
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = s * scale;
    }
}

/// Row-major matmul: out[i, o] = sum_j x[i, j] * w[j, o].
fn matmul(x: &[f32], w: &[f32], out: &mut [f32], n: usize, d: usize) {
    for i in 0..n {
        for o in 0..d {
            let mut acc = 0.0f32;
            for j in 0..d {
                acc += x[i * d + j] * w[j * d + o];
            }
            out[i * d + o] = acc;
        }
    }
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}
