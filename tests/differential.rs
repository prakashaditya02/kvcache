use kvcache::sim::{gather_kv, workload};
use kvcache::{
    kv::{max_abs_diff, synthetic_kv},
    CacheConfig, HashChainCache, KvConfig, PrefixCache, RadixCache,
};

fn run_pair(workload_name: &str, blocks: usize) {
    let wl = workload(workload_name, 7).expect("workload");
    let cfg = CacheConfig::new(16, blocks, KvConfig::new(2, 2, 8));
    let kv_cfg = cfg.kv;
    let mut hash = HashChainCache::new(cfg.clone());
    let mut radix = RadixCache::new(cfg);

    for (req, prompt) in wl.prompts.iter().enumerate() {
        let (mut hs, hm) = hash.start_sequence(prompt);
        let (mut rs, rm) = radix.start_sequence(prompt);
        assert_eq!(
            hm, rm,
            "{workload_name}/{blocks}: matched prefix diverged at request {req}"
        );
        if hm < prompt.len() {
            let suffix = synthetic_kv(prompt, hm, kv_cfg);
            hash.append(&mut hs, &prompt[hm..], &suffix).unwrap();
            radix.append(&mut rs, &prompt[hm..], &suffix).unwrap();
        }
        let expected = synthetic_kv(prompt, 0, kv_cfg);
        let hkv = gather_kv(&hash, &hs);
        let rkv = gather_kv(&radix, &rs);
        assert_eq!(
            max_abs_diff(&hkv.k, &expected.k),
            0.0,
            "hash-chain K mismatch {workload_name}/{blocks} request {req}"
        );
        assert_eq!(
            max_abs_diff(&rkv.k, &expected.k),
            0.0,
            "radix K mismatch {workload_name}/{blocks} request {req}"
        );
        hash.release(hs);
        radix.release(rs);
    }

    let hs = hash.stats();
    let rs = radix.stats();
    assert_eq!(
        hs.cached_tokens, rs.cached_tokens,
        "{workload_name}/{blocks}"
    );
    assert_eq!(hs.evictions, rs.evictions, "{workload_name}/{blocks}");
    assert_eq!(
        hash.pool().cached_count(),
        radix.pool().cached_count(),
        "{workload_name}/{blocks}"
    );
    hash.assert_consistent();
    radix.assert_consistent();
    hash.clear();
    radix.clear();
    hash.pool().assert_all_free();
    radix.pool().assert_all_free();
}

#[test]
fn backends_agree_on_all_workloads() {
    for name in ["system_prompt", "chat", "rag", "random", "prefix_storm"] {
        for blocks in [32usize, 40, 64, 256] {
            run_pair(name, blocks);
        }
    }
}
