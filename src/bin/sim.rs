use std::env;
use std::process::ExitCode;

use kvcache::sim::{all_workloads, run_workload, Workload, RunReport};
use kvcache::{CacheConfig, HashChainCache, KvConfig, PrefixCache, RadixCache};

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
}

fn usage() -> &'static str {
    "Usage: sim [OPTIONS]

Replay a deterministic workload through the KV prefix-cache backends and
report hit rate, wasted prefill, and eviction behaviour.

Options:
  --strategy hash|radix|both   Backend(s) to run (default: both)
  --blocks N                   Cache capacity in blocks (default: 256)
  --block-size N               Tokens per block (default: 16)
  --workload NAME|all          Workload to run (default: all)
  --seed N                     Workload seed (default: 1)
  --no-verify                  Skip per-request cached-KV verification
  --csv                        Emit CSV rows instead of a table
  --prompts STR                Comma-separated token lists for custom workload,
                             e.g. --prompts '0,1,2,3|4,5,6,7,8'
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
    and observing cache behavior with --no-verify for faster runs."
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
                args.blocks = val.parse().map_err(|_| "--blocks expects a positive integer")?;
            }
            "--block-size" => {
                let val = it.next().ok_or_else(|| "--block-size requires a value")?;
                args.block_size = val.parse().map_err(|_| "--block-size expects a positive integer")?;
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
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if args.blocks == 0 || args.block_size == 0 {
        return Err("--blocks and --block-size must be positive".into());
    }
    match args.strategy.as_str() {
        "hash" | "radix" | "both" => {}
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
                format!("invalid token ID: '{}' (must be a non-negative integer)", trimmed)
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
            eprintln!("DEBUG: request {}: matched={}, prompt_len={}", req_idx, matched, prompt.len());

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
                    "custom,{} blocks={} block_size={} request={} prompt_tokens={} hit_rate={}% evictions={}",
                    strategy,
                    args.blocks,
                    args.block_size,
                    req_idx + 1,
                    prompt.len(),
                    hit_pct,
                    stats.evictions
                );
            } else {
                println!(
                    "workload=custom strategy={} blocks={} block_size={} request={} prompt_tokens={} hit%={}% evictions={}",
                    strategy,
                    args.blocks,
                    args.block_size,
                    req_idx + 1,
                    prompt.len(),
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

fn run() -> Result<(), String> {
    let args = parse_args()?;

    // If using custom prompts, run custom workload
    if args.prompts.is_some() {
        return run_custom_workload(&args);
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