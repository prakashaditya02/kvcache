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
    let kv_cfg = cache.config().kv;
    let started = Instant::now();
    for (req, prompt) in workload.prompts.iter().enumerate() {
        let (mut seq, matched) = cache.start_sequence(prompt);
        if matched < prompt.len() {
            let suffix = synthetic_kv(prompt, matched, kv_cfg);
            cache.append(&mut seq, &prompt[matched..], &suffix)?;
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
    Ok(RunReport {
        workload: workload.name.clone(),
        strategy: strategy.to_string(),
        blocks: cache.config().num_blocks,
        block_size: cache.config().block_size,
        stats,
        elapsed_ms,
    })
}
