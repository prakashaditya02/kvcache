use std::time::Instant;

use crate::cache::{CacheError, PrefixCache};
use crate::kv::{max_abs_diff, synthetic_kv, KvForTokens};
use crate::sequence::Sequence;

use super::metrics::RunReport;
use super::workload::Workload;

/// Copy a sequence's KV out of the block table, following shares.
pub fn gather_kv(cache: &dyn PrefixCache, seq: &Sequence) -> KvForTokens {
    let cfg = cache.config();
    let bs = cfg.block_size;
    let mut out = KvForTokens::new(cfg.kv, seq.tokens.len());
    for pos in 0..seq.tokens.len() {
        let block = seq.blocks[pos / bs];
        let slot = pos % bs;
        for layer in 0..cfg.kv.num_layers {
            out.k_slice_mut(pos, layer)
                .copy_from_slice(cache.pool().k_slice(block, slot, layer));
            out.v_slice_mut(pos, layer)
                .copy_from_slice(cache.pool().v_slice(block, slot, layer));
        }
    }
    out
}

/// Replay a workload through one backend.
pub fn run_workload(
    strategy: &str,
    cache: &mut dyn PrefixCache,
    workload: &Workload,
    verify: bool,
) -> Result<RunReport, CacheError> {
    Ok(run_workload_verbose(strategy, cache, workload, verify)?.report)
}

/// Per-request match detail alongside the aggregate report.
pub struct VerboseReport {
    pub report: RunReport,
    /// Tokens served from cache per request.
    pub matched: Vec<usize>,
    /// Prompt length per request.
    pub prompt_lens: Vec<usize>,
}

impl VerboseReport {
    /// Hit rate excluding the first (cold) request.
    pub fn steady_state_hit_rate(&self) -> f64 {
        if self.matched.len() < 2 {
            return self.report.stats.hit_rate();
        }
        let matched: usize = self.matched[1..].iter().sum();
        let total: usize = self.prompt_lens[1..].iter().sum();
        if total == 0 {
            0.0
        } else {
            matched as f64 / total as f64
        }
    }
}

/// Replay a workload through one backend, keeping per-request match counts.
pub fn run_workload_verbose(
    strategy: &str,
    cache: &mut dyn PrefixCache,
    workload: &Workload,
    verify: bool,
) -> Result<VerboseReport, CacheError> {
    let kv_cfg = cache.config().kv;
    let started = Instant::now();
    let mut matched = Vec::with_capacity(workload.prompts.len());
    let mut prompt_lens = Vec::with_capacity(workload.prompts.len());
    for (req, prompt) in workload.prompts.iter().enumerate() {
        let (mut seq, matched_tokens) = cache.start_sequence(prompt);
        matched.push(matched_tokens);
        prompt_lens.push(prompt.len());
        if matched_tokens < prompt.len() {
            let suffix = synthetic_kv(prompt, matched_tokens, kv_cfg);
            cache.append(&mut seq, &prompt[matched_tokens..], &suffix)?;
        }
        if verify {
            let expected = synthetic_kv(prompt, 0, kv_cfg);
            let actual = gather_kv(cache, &seq);
            assert_eq!(actual.num_tokens, expected.num_tokens);
            assert_eq!(
                max_abs_diff(&actual.k, &expected.k),
                0.0,
                "{strategy}: K cache corruption in {} request {req}",
                workload.name
            );
            assert_eq!(
                max_abs_diff(&actual.v, &expected.v),
                0.0,
                "{strategy}: V cache corruption in {} request {req}",
                workload.name
            );
        }
        cache.assert_consistent();
        cache.release(seq);
    }
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let stats = cache.stats();
    Ok(VerboseReport {
        report: RunReport {
            workload: workload.name.clone(),
            strategy: strategy.to_string(),
            blocks: cache.config().num_blocks,
            block_size: cache.config().block_size,
            stats,
            elapsed_ms,
        },
        matched,
        prompt_lens,
    })
}
