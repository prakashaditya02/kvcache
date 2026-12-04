use kvcache::{
    kv::{max_abs_diff, synthetic_kv},
    CacheConfig, HashChainCache, KvConfig, KvForTokens, PrefixCache, RadixCache, Sequence, TokenId,
    ToyModel,
};

fn caches(cfg: CacheConfig) -> Vec<(&'static str, Box<dyn PrefixCache>)> {
    vec![
        ("hash-chain", Box::new(HashChainCache::new(cfg.clone()))),
        ("radix", Box::new(RadixCache::new(cfg))),
    ]
}

fn gather(cache: &dyn PrefixCache, seq: &Sequence) -> KvForTokens {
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

fn append_model(
    cache: &mut dyn PrefixCache,
    model: &ToyModel,
    seq: &mut Sequence,
    prompt: &[TokenId],
    matched: usize,
) -> Vec<f32> {
    let full = model.prefill(prompt);
    if matched < prompt.len() {
        let suffix = full.kv.slice(matched, prompt.len() - matched);
        cache
            .append(seq, &prompt[matched..], &suffix)
            .expect("append suffix");
    }
    full.logits
}

fn assert_kv_equal(a: &KvForTokens, b: &KvForTokens) {
    assert_eq!(a.kv, b.kv);
    assert_eq!(a.num_tokens, b.num_tokens);
    assert_eq!(max_abs_diff(&a.k, &b.k), 0.0, "K bytes diverged");
    assert_eq!(max_abs_diff(&a.v, &b.v), 0.0, "V bytes diverged");
}

#[test]
fn toy_oracle_agrees_with_itself() {
    let cfg = CacheConfig::new(4, 16, KvConfig::new(2, 2, 8));
    let model = ToyModel::new(cfg.kv);
    let prompt: Vec<TokenId> = (0..13).collect();
    let out = model.prefill(&prompt);
    let logits = model.logits_from_kv(&prompt, &out.kv);
    assert_eq!(max_abs_diff(&logits, &out.logits), 0.0);
}

#[test]
fn shared_prefix_reuses_kv_and_preserves_logits() {
    let cfg = CacheConfig::new(4, 64, KvConfig::new(2, 2, 8));
    let model = ToyModel::new(cfg.kv);
    let shared: Vec<TokenId> = (0..12).collect();
    let prompt_a: Vec<TokenId> = shared.iter().copied().chain(200..205).collect();
    let prompt_b: Vec<TokenId> = shared.iter().copied().chain(300..307).collect();

    for (name, mut cache) in caches(cfg.clone()) {
        let (mut seq_a, matched) = cache.start_sequence(&prompt_a);
        assert_eq!(matched, 0, "{name}");
        let logits_a = append_model(&mut *cache, &model, &mut seq_a, &prompt_a, matched);
        assert_eq!(
            max_abs_diff(&logits_a, &model.prefill(&prompt_a).logits),
            0.0
        );
        cache.release(seq_a);

        let (mut seq_b, matched) = cache.start_sequence(&prompt_b);
        assert_eq!(matched, 12, "{name}: shared full blocks should hit");
        let logits_b = append_model(&mut *cache, &model, &mut seq_b, &prompt_b, matched);

        let fresh = model.prefill(&prompt_b);
        let cached_kv = gather(&*cache, &seq_b);
        assert_kv_equal(&cached_kv, &fresh.kv);
        let from_cache = model.logits_from_kv(&prompt_b, &cached_kv);
        assert_eq!(max_abs_diff(&from_cache, &fresh.logits), 0.0);
        assert_eq!(max_abs_diff(&logits_b, &fresh.logits), 0.0);

        cache.assert_consistent();
        cache.release(seq_b);
        cache.clear();
        cache.pool().assert_all_free();
    }
}

#[test]
fn fork_copies_partial_block_and_branches_independently() {
    let cfg = CacheConfig::new(4, 64, KvConfig::new(2, 2, 8));
    let model = ToyModel::new(cfg.kv);
    let prefix: Vec<TokenId> = (0..10).collect(); // 2 full blocks + 2-token partial
    let branch_a: Vec<TokenId> = prefix.iter().copied().chain(400..405).collect();
    let branch_b: Vec<TokenId> = prefix.iter().copied().chain(450..457).collect();

    for (name, mut cache) in caches(cfg.clone()) {
        let (mut base, matched) = cache.start_sequence(&prefix);
        assert_eq!(matched, 0);
        append_model(&mut *cache, &model, &mut base, &prefix, 0);
        let stats_before = cache.stats();

        let mut fork = cache.fork(&base).expect("fork");
        assert_eq!(fork.tokens, base.tokens, "{name}");
        assert_eq!(fork.blocks.len(), base.blocks.len(), "{name}");
        // First two blocks are shared, the partial block was copied.
        assert_eq!(fork.blocks[0], base.blocks[0], "{name}");
        assert_eq!(fork.blocks[1], base.blocks[1], "{name}");
        assert_ne!(fork.blocks[2], base.blocks[2], "{name}");

        let logits_a = append_model(&mut *cache, &model, &mut base, &branch_a, 10);
        let logits_b = append_model(&mut *cache, &model, &mut fork, &branch_b, 10);

        let fresh_a = model.prefill(&branch_a);
        let fresh_b = model.prefill(&branch_b);
        assert_eq!(max_abs_diff(&logits_a, &fresh_a.logits), 0.0, "{name}");
        assert_eq!(max_abs_diff(&logits_b, &fresh_b.logits), 0.0, "{name}");
        assert_eq!(
            max_abs_diff(gather(&*cache, &base).k.as_slice(), &fresh_a.kv.k),
            0.0
        );
        assert_eq!(
            max_abs_diff(gather(&*cache, &fork).k.as_slice(), &fresh_b.kv.k),
            0.0
        );
        assert_eq!(
            cache.stats().partial_copies,
            stats_before.partial_copies + 1
        );

        cache.assert_consistent();
        cache.release(base);
        cache.release(fork);
        cache.clear();
        cache.pool().assert_all_free();
    }
}

fn synthetic_prompt(template: &[TokenId], unique: u32, len: usize) -> Vec<TokenId> {
    let mut out = template.to_vec();
    out.extend((0..len as u32).map(|i| 1000 + unique * 100 + i));
    out
}

#[test]
fn eviction_pressure_never_serves_wrong_kv() {
    let cfg = CacheConfig::new(4, 10, KvConfig::new(1, 2, 8));
    let kv_cfg = cfg.kv;
    // A handful of shared-prefix templates.
    let templates: Vec<Vec<TokenId>> = (0..3).map(|t| (0..8 + 4 * t as u32).collect()).collect();

    for (name, mut cache) in caches(cfg.clone()) {
        for req in 0..60u32 {
            let template = &templates[(req as usize * 7) % templates.len()];
            let unique_len = 5 + (req as usize % 9);
            let prompt = synthetic_prompt(template, req, unique_len);
            let (mut seq, matched) = cache.start_sequence(&prompt);
            assert!(matched <= prompt.len() / 4 * 4, "{name}");

            let fresh = synthetic_kv(&prompt, 0, kv_cfg);
            if matched < prompt.len() {
                let suffix = synthetic_kv(&prompt, matched, kv_cfg);
                cache
                    .append(&mut seq, &prompt[matched..], &suffix)
                    .expect("append");
            }
            let cached = gather(&*cache, &seq);
            assert_eq!(
                max_abs_diff(&cached.k, &fresh.k),
                0.0,
                "{name}: K mismatch on request {req}"
            );
            assert_eq!(
                max_abs_diff(&cached.v, &fresh.v),
                0.0,
                "{name}: V mismatch on request {req}"
            );
            cache.assert_consistent();
            cache.release(seq);
        }
        cache.assert_consistent();
        cache.clear();
        cache.pool().assert_all_free();
    }
}

#[test]
fn fork_under_capacity_pressure_preserves_branches() {
    let cfg = CacheConfig::new(4, 10, KvConfig::new(1, 1, 4));
    let kv_cfg = cfg.kv;
    for (name, mut cache) in caches(cfg.clone()) {
        let prefix: Vec<TokenId> = (0..10).collect();
        let (mut base, _) = cache.start_sequence(&prefix);
        let kv = synthetic_kv(&prefix, 0, kv_cfg);
        cache.append(&mut base, &prefix, &kv).unwrap();

        let mut forks = Vec::new();
        for branch in 0..3u32 {
            let mut fork = cache.fork(&base).expect("fork");
            let extra: Vec<TokenId> = (0..6).map(|i| 500 + branch * 20 + i).collect();
            let prompt: Vec<TokenId> = prefix
                .iter()
                .copied()
                .chain(extra.iter().copied())
                .collect();
            let fresh = synthetic_kv(&prompt, 0, kv_cfg);
            let suffix = synthetic_kv(&prompt, prefix.len(), kv_cfg);
            cache
                .append(&mut fork, &extra, &suffix)
                .expect("append branch");
            let cached = gather(&*cache, &fork);
            assert_eq!(
                max_abs_diff(&cached.k, &fresh.k),
                0.0,
                "{name} branch {branch}"
            );
            assert_eq!(
                max_abs_diff(&cached.v, &fresh.v),
                0.0,
                "{name} branch {branch}"
            );
            forks.push(fork);
        }
        cache.assert_consistent();
        cache.release(base);
        for fork in forks {
            cache.release(fork);
        }
        cache.clear();
        cache.pool().assert_all_free();
    }
}
