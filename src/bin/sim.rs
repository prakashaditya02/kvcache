use std::env;
use std::process::ExitCode;

use kvcache::sim::{
    all_workloads, build_text_workload, run_workload, run_workload_verbose, RunReport,
    WordTokenizer, Workload,
};
use kvcache::{
    CacheConfig, CostAwareCache, HashChainCache, HybridCache, KvConfig, PrefixCache, RadixCache,
};

struct Args {
    strategy: String,
    blocks: usize,
    block_size: usize,
    workload: String,
    seed: u64,
    verify: bool,
    csv: bool,
    debug: bool,
    prompts: Option<String>,
    text_file: Option<String>,
    repeat: usize,
    suffix_words: usize,
    show_tokens: bool,
}

fn usage() -> &'static str {
    "Usage: sim [OPTIONS]

Replay a deterministic workload through the KV prefix-cache backends and
report hit rate, wasted prefill, and eviction behaviour.

Options:
  --strategy hash|radix|hybrid|cost|both|all   Backend(s) to run (default: both)
  --blocks N                   Cache capacity in blocks (default: 256)
  --block-size N               Tokens per block (default: 16)
  --workload NAME|all          Workload to run (default: all)
  --seed N                     Workload seed (default: 1)
  --no-verify                  Skip per-request cached-KV verification
  --csv                        Emit CSV rows instead of a table
  --prompts STR                Comma-separated token lists for custom workload,
                             e.g. --prompts '0,1,2,3|4,5,6,7,8'
  --text-file PATH             Load a paragraph from a file, tokenize words to
                             IDs, and repeat it as the workload prefix
  --repeat N                   Requests to generate from --text-file (default: 30)
  --suffix-words N             Unique trailing words per text request (default: 0
                             = identical repeats, maximum hit rate)
  --show-tokens                Print the word -> token ID mapping and exit stats
  -h, --help                   Show this help

Workloads: system_prompt, chat, rag, random, prefix_storm

Custom prompts format:
  Use | to separate different sequences.
  Each sequence is a comma-separated list of token IDs (u32).
  Example: --prompts '0,1,2,3|4,5,6,7,8' creates 2 prompts.
  Token IDs are non-negative integers.

  Note on hit rate behavior:
  - With few prompts (2-3), hit rates will be 0% because shared blocks are
    released after each prompt and their refcounts drop to 0.
  - With many prompts (10+) sharing the same prefix, hit rates will increase
    as blocks accumulate in the cache.
  - For immediate hit rate demonstration, use the built-in workloads:
      --workload system_prompt  (79% hit rate)
      --workload rag           (84.4% hit rate)
      --workload chat          (71.3% hit rate)
  - Custom prompts are best for experimenting with different token sequences
    and observing cache behavior with --no-verify for faster runs.

  Text-file demo (presentation: large shared context, 95%+ hit rate):
  The file's paragraph is tokenized word by word (lowercased, punctuation
  stripped, identical words share one ID) and repeated --repeat times.
  Request 1 is always a cold miss; requests 2..N hit the cached prefix.
  Example:
    sim --text-file examples/large_context.txt --repeat 30"
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        strategy: "both".into(),
        blocks: 256,
        block_size: 16,
        workload: "all".into(),
        seed: 1,
        verify: true,
        csv: false,
        debug: false,
        prompts: None,
        text_file: None,
        repeat: 30,
        suffix_words: 0,
        show_tokens: false,
    };
    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{}", usage());
                std::process::exit(0);
            }
            "--strategy" => {
                args.strategy = it.next().ok_or_else(|| "--strategy requires a value")?;
            }
            "--blocks" => {
                let val = it.next().ok_or_else(|| "--blocks requires a value")?;
                args.blocks = val
                    .parse()
                    .map_err(|_| "--blocks expects a positive integer")?;
            }
            "--block-size" => {
                let val = it.next().ok_or_else(|| "--block-size requires a value")?;
                args.block_size = val
                    .parse()
                    .map_err(|_| "--block-size expects a positive integer")?;
            }
            "--workload" => {
                args.workload = it.next().ok_or_else(|| "--workload requires a value")?;
            }
            "--seed" => {
                let val = it.next().ok_or_else(|| "--seed requires a value")?;
                args.seed = val.parse().map_err(|_| "--seed expects an integer")?;
            }
            "--verify" => args.verify = true,
            "--no-verify" => args.verify = false,
            "--csv" => args.csv = true,
            "--debug" => args.debug = true,
            "--prompts" => {
                args.prompts = it.next();
            }
            "--text-file" => {
                args.text_file = Some(it.next().ok_or_else(|| "--text-file requires a value")?);
            }
            "--repeat" => {
                let val = it.next().ok_or_else(|| "--repeat requires a value")?;
                args.repeat = val
                    .parse()
                    .map_err(|_| "--repeat expects a positive integer")?;
            }
            "--suffix-words" => {
                let val = it.next().ok_or_else(|| "--suffix-words requires a value")?;
                args.suffix_words = val
                    .parse()
                    .map_err(|_| "--suffix-words expects an integer")?;
            }
            "--show-tokens" => args.show_tokens = true,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if args.blocks == 0 || args.block_size == 0 {
        return Err("--blocks and --block-size must be positive".into());
    }
    if args.repeat == 0 {
        return Err("--repeat must be positive".into());
    }
    match args.strategy.as_str() {
        "hash" | "radix" | "hybrid" | "cost" | "both" | "all" => {}
        other => return Err(format!("unknown strategy {other}")),
    }
    Ok(args)
}

/// Parse custom prompt string like "0,1,2|3,4,5,6" into a Workload
fn parse_custom_prompts(prompts_str: &str) -> Result<Workload, String> {
    let mut prompts = Vec::new();

    for seq in prompts_str.split('|') {
        let mut tokens = Vec::new();
        for token_str in seq.split(',') {
            let trimmed = token_str.trim();
            let token: u32 = trimmed.parse().map_err(|_| {
                format!(
                    "invalid token ID: '{}' (must be a non-negative integer)",
                    trimmed
                )
            })?;
            tokens.push(token);
        }
        if !tokens.is_empty() {
            prompts.push(tokens);
        }
    }

    if prompts.is_empty() {
        return Err("No prompts provided".into());
    }

    Ok(Workload {
        name: "custom".into(),
        prompts,
    })
}

/// Run simulation with custom prompts
fn run_custom_workload(args: &Args) -> Result<(), String> {
    let custom_wl = parse_custom_prompts(&args.prompts.as_ref().unwrap())
        .map_err(|e| format!("Failed to parse custom prompts: {e}"))?;

    let kv_cfg = KvConfig::new(2, 2, 16);

    let strategies: &[&str] = match args.strategy.as_str() {
        "hash" => &["hash-chain"],
        "radix" => &["radix"],
        "hybrid" => &["hybrid"],
        "cost" => &["cost-aware"],
        "all" => &["hash-chain", "radix", "hybrid", "cost-aware"],
        _ => &["hash-chain", "radix"],
    };

    if args.csv {
        println!("workload,strategy,blocks,block_size,request,prompt_tokens,hit_rate,evictions");
    } else {
        println!(
            "KV prefix-cache simulation | blocks={} block_size={} seed={} verify={}",
            args.blocks, args.block_size, args.seed, args.verify
        );
        println!("{}", RunReport::header());
        println!("{}", "-".repeat(101));
    }

    // Process all prompts through one cache per strategy
    // (accumulate cache across prompts like the built-in workloads)
    for &strategy in strategies {
        let cfg = CacheConfig::new(args.block_size, args.blocks, kv_cfg.clone());
        let mut cache: Box<dyn PrefixCache> = match strategy {
            "hash-chain" => Box::new(HashChainCache::new(cfg)),
            "radix" => Box::new(RadixCache::new(cfg)),
            "hybrid" => Box::new(HybridCache::new(cfg)),
            "cost-aware" => Box::new(CostAwareCache::new(cfg)),
            _ => unreachable!(),
        };

        if !args.csv {
            println!(
                "Strategy: {} (blocks={}, block_size={})",
                strategy, args.blocks, args.block_size
            );
        }

        // Run all prompts through the same cache (accumulating across prompts)
        for (req_idx, prompt) in custom_wl.prompts.iter().enumerate() {
            let (mut seq, matched) = cache.start_sequence(prompt);
            // After first prompt, matched should be 0 (no prior cache)
            // For subsequent prompts, matched will be > 0 if prefix was cached
            eprintln!(
                "DEBUG: request {}: matched={}, prompt_len={}",
                req_idx,
                matched,
                prompt.len()
            );

            if matched < prompt.len() {
                let suffix = kvcache::kv::synthetic_kv(prompt, matched, kv_cfg.clone());
                cache.append(&mut seq, &prompt[matched..], &suffix).unwrap();
            }

            // Verify KV correctness for this request
            if args.verify {
                let expected = kvcache::kv::synthetic_kv(prompt, 0, kv_cfg.clone());
                let actual = kvcache::sim::gather_kv(&*cache, &seq);
                let max_diff_k = kvcache::kv::max_abs_diff(&actual.k, &expected.k);
                let max_diff_v = kvcache::kv::max_abs_diff(&actual.v, &expected.v);
                if max_diff_k != 0.0 || max_diff_v != 0.0 {
                    return Err(format!(
                        "{strategy}: K/V cache corruption in custom request {req_idx}"
                    ));
                }
            }

            cache.assert_consistent();
            cache.release(seq);

            let stats = cache.stats();
            let hit_pct = (stats.hit_rate() * 100.0) as u64;

            if args.csv {
                println!(
                    "custom,{} blocks={} block_size={} request={} prompt_tokens={} matched={} hit_rate={}% evictions={}",
                    strategy,
                    args.blocks,
                    args.block_size,
                    req_idx + 1,
                    prompt.len(),
                    matched,
                    hit_pct,
                    stats.evictions
                );
            } else {
                println!(
                    "workload=custom strategy={} blocks={} block_size={} request={} prompt_tokens={} matched={} hit%={}% evictions={}",
                    strategy,
                    args.blocks,
                    args.block_size,
                    req_idx + 1,
                    prompt.len(),
                    matched,
                    hit_pct,
                    stats.evictions
                );
            }
        }

        if !args.csv && strategies.len() > 1 {
            println!();
        }
    }

    if !args.csv {
        println!();
        println!("hit% = prompt tokens served from cache; prefill_tok = tokens recomputed;");
        println!(
            "peak = highest simultaneously referenced blocks; copies = forked partial blocks."
        );
    }
    Ok(())
}

/// Run simulation with a paragraph loaded from a file.
///
/// The file's text is tokenized word by word and repeated `--repeat` times.
/// Prints a per-request table plus overall and steady-state (requests 2..N)
/// hit rates, which is the honest 95%+ story for presentations.
fn run_text_workload(args: &Args) -> Result<(), String> {
    let path = args.text_file.as_ref().unwrap();
    let context = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read text file '{path}': {e}"))?;

    let mut tokenizer = WordTokenizer::new();
    let wl = build_text_workload(
        "text_file",
        &context,
        args.repeat,
        args.suffix_words,
        &mut tokenizer,
    );

    let kv_cfg = KvConfig::new(2, 2, 16);
    let context_tokens = wl.prompts[0].len() - args.suffix_words.min(wl.prompts[0].len());

    println!(
        "Text demo | file={} words≈{} tokens/req={} (context={} + suffix={}) repeat={} block_size={} blocks={}",
        path,
        context.split_whitespace().count(),
        wl.prompts[0].len(),
        context_tokens,
        args.suffix_words,
        args.repeat,
        args.block_size,
        args.blocks,
    );
    if args.show_tokens {
        println!(
            "Word -> token ID mapping (first {} shown):",
            tokenizer.vocab_size().min(40)
        );
        for (word, id) in tokenizer.vocab_in_order().iter().take(40) {
            println!("  {word} -> {id}");
        }
        println!("  ... ({} distinct words total)", tokenizer.vocab_size());
    }

    let strategies: &[&str] = match args.strategy.as_str() {
        "hash" => &["hash-chain"],
        "radix" => &["radix"],
        "hybrid" => &["hybrid"],
        "cost" => &["cost-aware"],
        "all" => &["hash-chain", "radix", "hybrid", "cost-aware"],
        _ => &["hash-chain", "radix"],
    };

    for &strategy in strategies {
        let cfg = CacheConfig::new(args.block_size, args.blocks, kv_cfg);
        let mut cache: Box<dyn PrefixCache> = match strategy {
            "hash-chain" => Box::new(HashChainCache::new(cfg)),
            "radix" => Box::new(RadixCache::new(cfg)),
            "hybrid" => Box::new(HybridCache::new(cfg)),
            "cost-aware" => Box::new(CostAwareCache::new(cfg)),
            _ => unreachable!(),
        };
        let verbose = run_workload_verbose(strategy, &mut *cache, &wl, args.verify)
            .map_err(|e| format!("{strategy} on text_file: {e}"))?;
        let rep = &verbose.report;

        println!();
        println!("Strategy: {strategy}");
        println!(
            "{:>5} {:>10} {:>10} {:>8}",
            "req", "tokens", "matched", "req_hit%"
        );
        for (i, (&m, &len)) in verbose
            .matched
            .iter()
            .zip(verbose.prompt_lens.iter())
            .enumerate()
        {
            let pct = if len == 0 {
                0.0
            } else {
                m as f64 / len as f64 * 100.0
            };
            println!("{:>5} {:>10} {:>10} {:>7.1}%", i + 1, len, m, pct);
        }
        println!(
            "overall:    {:.1}% (first request is always a cold miss)",
            rep.stats.hit_rate() * 100.0
        );
        println!(
            "steady-state (req 2..N): {:.1}%",
            verbose.steady_state_hit_rate() * 100.0
        );
        println!(
            "evictions: {}  peak blocks in use: {}  cached blocks: {}",
            rep.stats.evictions, rep.stats.peak_in_use, rep.stats.cached_blocks,
        );
        if args.debug {
            cache.debug_log();
        }
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let args = parse_args()?;

    // If using custom prompts, run custom workload
    if args.prompts.is_some() {
        return run_custom_workload(&args);
    }

    // If using a text file, run the presentation demo workload
    if args.text_file.is_some() {
        return run_text_workload(&args);
    }

    // Original workload logic
    let workloads = if args.workload == "all" {
        all_workloads(args.seed)
    } else {
        vec![kvcache::sim::workload(&args.workload, args.seed).expect("validated workload")]
    };

    let strategies: &[&str] = match args.strategy.as_str() {
        "hash" => &["hash-chain"],
        "radix" => &["radix"],
        "hybrid" => &["hybrid"],
        "cost" => &["cost-aware"],
        "all" => &["hash-chain", "radix", "hybrid", "cost-aware"],
        _ => &["hash-chain", "radix"],
    };

    if args.csv {
        println!("{}", RunReport::csv_header());
    } else {
        println!(
            "KV prefix-cache simulation | blocks={} block_size={} seed={} verify={}",
            args.blocks, args.block_size, args.seed, args.verify
        );
        println!("{}", RunReport::header());
        println!("{}", "-".repeat(101));
    }

    for wl in &workloads {
        for &strategy in strategies {
            let cfg = CacheConfig::new(args.block_size, args.blocks, KvConfig::new(2, 2, 16));
            let mut cache: Box<dyn PrefixCache> = match strategy {
                "hash-chain" => Box::new(HashChainCache::new(cfg)),
                "radix" => Box::new(RadixCache::new(cfg)),
                "hybrid" => Box::new(HybridCache::new(cfg)),
                "cost-aware" => Box::new(CostAwareCache::new(cfg)),
                _ => unreachable!(),
            };
            let report = run_workload(strategy, &mut *cache, wl, args.verify)
                .map_err(|e| format!("{} on {}: {e}", strategy, wl.name))?;
            if args.debug {
                cache.debug_log();
            }
            if args.csv {
                println!("{}", report.csv_row());
            } else {
                println!("{}", report.row());
            }
        }
    }

    if !args.csv {
        println!();
        println!("hit% = prompt tokens served from cache; prefill_tok = tokens recomputed;");
        println!(
            "peak = highest simultaneously referenced blocks; copies = forked partial blocks."
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}\n\n{}", usage());
            ExitCode::from(2)
        }
    }
}
