use kvcache::{
    kv::synthetic_kv, CacheConfig, CacheError, HashChainCache, KvConfig, PrefixCache, RadixCache,
    Sequence, TokenId,
};

fn make_caches(cfg: CacheConfig) -> Vec<(&'static str, Box<dyn PrefixCache>)> {
    vec![
        ("hash-chain", Box::new(HashChainCache::new(cfg.clone()))),
        ("radix", Box::new(RadixCache::new(cfg))),
    ]
}

fn append_synthetic(
    cache: &mut dyn PrefixCache,
    seq: &mut Sequence,
    prompt: &[TokenId],
    matched: usize,
) {
    let kv = synthetic_kv(prompt, matched, cache.config().kv);
    cache.append(seq, &prompt[matched..], &kv).unwrap();
}

#[test]
fn concurrent_identical_sequences_stay_correct() {
    let cfg = CacheConfig::new(4, 16, KvConfig::new(1, 1, 4));
    let prompt: Vec<TokenId> = (0..13).collect();
    for (name, mut cache) in make_caches(cfg) {
        let (mut a, ma) = cache.start_sequence(&prompt);
        let (mut b, mb) = cache.start_sequence(&prompt);
        assert_eq!((ma, mb), (0, 0), "{name}");
        append_synthetic(&mut *cache, &mut a, &prompt, 0);
        append_synthetic(&mut *cache, &mut b, &prompt, 0);

        cache.release(a);
        // b must be unaffected by a's release.
        let expected = synthetic_kv(&prompt, 0, cache.config().kv);
        let gathered = kvcache::sim::gather_kv(&*cache, &b);
        assert_eq!(gathered.k, expected.k, "{name}");
        assert_eq!(gathered.v, expected.v, "{name}");

        let (c, matched) = cache.start_sequence(&prompt);
        assert_eq!(matched, 12, "{name}");
        cache.release(c);
        cache.release(b);
        cache.assert_consistent();
        cache.clear();
        cache.pool().assert_all_free();
    }
}

#[test]
fn invalid_append_is_rejected() {
    let cfg = CacheConfig::new(4, 8, KvConfig::new(1, 1, 4));
    for (name, mut cache) in make_caches(cfg.clone()) {
        let (mut seq, _) = cache.start_sequence(&[1, 2, 3]);
        let short_kv = synthetic_kv(&[1, 2], 0, cfg.kv);
        let err = cache.append(&mut seq, &[1, 2, 3], &short_kv).unwrap_err();
        assert!(matches!(err, CacheError::InvalidAppend(_)), "{name}");
        cache.release(seq);
        assert!(cache.pool().all_free());
    }
}

#[test]
fn oversized_request_reports_out_of_memory_without_leaking() {
    let cfg = CacheConfig::new(4, 1, KvConfig::new(1, 1, 4));
    let prompt: Vec<TokenId> = (0..5).collect();
    for (name, mut cache) in make_caches(cfg.clone()) {
        let (mut seq, matched) = cache.start_sequence(&prompt);
        assert_eq!(matched, 0);
        let kv = synthetic_kv(&prompt, 0, cfg.kv);
        let err = cache.append(&mut seq, &prompt, &kv).unwrap_err();
        assert!(matches!(err, CacheError::OutOfMemory { .. }), "{name}");
        cache.release(seq);
        cache.assert_consistent();
        assert!(
            cache.pool().all_free(),
            "{name}: failed append leaked blocks"
        );
    }
}

#[test]
fn empty_sequence_fork_and_release() {
    let cfg = CacheConfig::new(4, 4, KvConfig::new(1, 1, 4));
    for (name, mut cache) in make_caches(cfg) {
        let (seq, matched) = cache.start_sequence(&[]);
        assert_eq!(matched, 0);
        let fork = cache.fork(&seq).expect("fork empty");
        assert!(fork.is_empty(), "{name}");
        cache.release(seq);
        cache.release(fork);
        cache.clear();
        cache.pool().assert_all_free();
    }
}

#[test]
fn releasing_one_of_many_sharers_keeps_data() {
    let cfg = CacheConfig::new(4, 32, KvConfig::new(1, 1, 4));
    let prompt: Vec<TokenId> = (0..16).collect();
    for (name, mut cache) in make_caches(cfg) {
        let (mut a, _) = cache.start_sequence(&prompt);
        append_synthetic(&mut *cache, &mut a, &prompt, 0);
        let mut seqs = Vec::new();
        seqs.push(a);
        // Create several sharers of the completed prefix.
        for _ in 0..4 {
            let (s, matched) = cache.start_sequence(&prompt);
            assert_eq!(matched, 16, "{name}");
            seqs.push(s);
        }
        let expected = synthetic_kv(&prompt, 0, cache.config().kv);
        for seq in &seqs {
            let got = kvcache::sim::gather_kv(&*cache, seq);
            assert_eq!(got.k, expected.k, "{name}");
        }
        for (i, seq) in seqs.into_iter().enumerate() {
            cache.release(seq);
            if i == 0 {
                let (probe, matched) = cache.start_sequence(&prompt);
                assert_eq!(matched, 16, "{name}: cache lost after first release");
                cache.release(probe);
            }
        }
        cache.assert_consistent();
        cache.clear();
        cache.pool().assert_all_free();
    }
}
