use kvcache::sim::{run_workload, workload};
use kvcache::{CacheConfig, CostAwareCache, HashChainCache, KvConfig, PrefixCache, RadixCache};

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

fn cost(cfg: CacheConfig) -> Box<dyn PrefixCache> {
    Box::new(CostAwareCache::new(cfg))
}

#[test]
fn cost_aware_matches_everyone_outside_the_contested_zone() {
    for workload in ["system_prompt", "chat", "rag", "random", "prefix_storm"] {
        for blocks in [32usize, 256] {
            let h = hit_rate(&hash, workload, blocks);
            let c = hit_rate(&cost, workload, blocks);
            assert!(
                (c - h).abs() < 0.02,
                "{workload}/{blocks}: cost-aware {c:.3} vs hash {h:.3}"
            );
        }
    }
}

#[test]
fn cost_aware_never_loses_to_lru_in_the_contested_zone() {
    // Measured: prefix_storm@64 42.9% vs 27.7%, rag@128 81.5% vs 15.1%.
    for (workload, blocks) in [("rag", 128), ("prefix_storm", 64), ("prefix_storm", 128)] {
        let h = hit_rate(&hash, workload, blocks);
        let c = hit_rate(&cost, workload, blocks);
        assert!(
            c >= h,
            "{workload}/{blocks}: cost-aware {c:.3} < hash {h:.3}"
        );
    }
}

#[test]
fn cost_aware_beats_or_ties_leaf_lru_where_measured() {
    // Measured: rag@128 81.5% vs radix 63.6%; prefix_storm ties at 72.9%.
    let r = hit_rate(&radix, "rag", 128);
    let c = hit_rate(&cost, "rag", 128);
    assert!(c >= r, "rag/128: cost-aware {c:.3} < radix {r:.3}");

    let r = hit_rate(&radix, "prefix_storm", 128);
    let c = hit_rate(&cost, "prefix_storm", 128);
    assert!(c >= r, "prefix_storm/128: cost-aware {c:.3} < radix {r:.3}");
}
