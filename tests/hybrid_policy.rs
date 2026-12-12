use kvcache::sim::{run_workload, workload};
use kvcache::{CacheConfig, HashChainCache, HybridCache, KvConfig, PrefixCache, RadixCache};

fn hit_rate(
    make: &dyn Fn(CacheConfig) -> Box<dyn PrefixCache>,
    workload_name: &str,
    blocks: usize,
) -> f64 {
    let wl = workload(workload_name, 1).expect("workload");
    let cfg = CacheConfig::new(16, blocks, KvConfig::new(2, 2, 16));
    let mut cache = make(cfg);
    let report = run_workload("test", &mut *cache, &wl, true).expect("run");
    let rate = report.stats.hit_rate();
    cache.assert_consistent();
    cache.clear();
    cache.pool().assert_all_free();
    rate
}

fn hash(cfg: CacheConfig) -> Box<dyn PrefixCache> {
    Box::new(HashChainCache::new(cfg))
}

fn radix(cfg: CacheConfig) -> Box<dyn PrefixCache> {
    Box::new(RadixCache::new(cfg))
}

fn hybrid(cfg: CacheConfig) -> Box<dyn PrefixCache> {
    Box::new(HybridCache::new(cfg))
}

#[test]
fn hybrid_matches_parents_outside_the_contested_zone() {
    // Where policy cannot matter (thrash at 32, abundance at 256),
    // all three backends must agree closely.
    for workload in ["system_prompt", "chat", "rag", "random", "prefix_storm"] {
        for blocks in [32usize, 256] {
            let h = hit_rate(&hash, workload, blocks);
            let r = hit_rate(&radix, workload, blocks);
            let y = hit_rate(&hybrid, workload, blocks);
            assert!(
                (y - h).abs() < 0.02,
                "{workload}/{blocks}: hybrid {y:.3} vs hash {h:.3}"
            );
            assert!(
                (y - r).abs() < 0.02,
                "{workload}/{blocks}: hybrid {y:.3} vs radix {r:.3}"
            );
        }
    }
}

#[test]
fn hybrid_shields_shared_structure_in_the_contested_zone() {
    // At 128 blocks the working set partially fits: shielding shared
    // prefixes must beat (or equal) plain global LRU. Measured: hybrid
    // 81.1% vs hash 15.1% on rag; equal-best 72.9% on prefix_storm.
    let rag_hash = hit_rate(&hash, "rag", 128);
    let rag_hybrid = hit_rate(&hybrid, "rag", 128);
    assert!(
        rag_hybrid >= rag_hash,
        "rag/128: hybrid {rag_hybrid:.3} < hash {rag_hash:.3}"
    );

    let ps_radix = hit_rate(&radix, "prefix_storm", 128);
    let ps_hybrid = hit_rate(&hybrid, "prefix_storm", 128);
    assert!(
        ps_hybrid >= ps_radix,
        "prefix_storm/128: hybrid {ps_hybrid:.3} < radix {ps_radix:.3}"
    );
}
