//! Web dashboard for the kvcache simulator (std-only, no extra crates).
//!
//! ```bash
//! cargo run --bin dashboard            # serve on http://127.0.0.1:8080
//! cargo run --bin dashboard -- --port 9000
//! ```
//!
//! Endpoints:
//! * `GET /` — the dashboard page.
//! * `POST /api/run` (or GET with query) — run one config, JSON results.
//! * `POST /api/sweep` — same params + `blocks_list=32,64,128,256`, runs the
//!   cross product and returns every result (powers the capacity chart).
//! * `GET /api/example-text` — contents of `examples/large_context.txt`.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};

use kvcache::sim::{all_workloads, build_text_workload, run_workload_verbose, WordTokenizer, Workload};
use kvcache::{
    CacheConfig, CostAwareCache, HashChainCache, HybridCache, KvConfig, PrefixCache, RadixCache,
};

const PAGE: &str = include_str!("dashboard.html");

fn main() {
    let mut port = 8080u16;
    let mut bind = "127.0.0.1".to_string();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--port" => port = it.next().and_then(|v| v.parse().ok()).unwrap_or(8080),
            "--bind" => bind = it.next().unwrap_or_else(|| "127.0.0.1".into()),
            "-h" | "--help" => {
                println!("dashboard [--bind ADDR] [--port N]\nserve on http://<bind>:<port>/");
                return;
            }
            other => eprintln!("ignoring unknown arg {other}"),
        }
    }
    let addr = format!("{bind}:{port}");
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| panic!("bind {addr}: {e}"));
    println!("kvcache dashboard on http://{addr}/  (Ctrl-C to stop)");
    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                std::thread::spawn(move || handle(s));
            }
            Err(e) => eprintln!("accept: {e}"),
        }
    }
}

// ---------------------------------------------------------------------------
// HTTP plumbing (minimal, GET + urlencoded POST only)
// ---------------------------------------------------------------------------

fn handle(mut stream: TcpStream) {
    let req = match read_request(&mut stream) {
        Some(r) => r,
        None => return,
    };
    let RawRequest(method, target, body) = req;
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p, q.to_string()),
        None => (target.as_str(), String::new()),
    };
    // Merge URL query + POST body params (body wins).
    let mut params = parse_params(&query);
    if method == "POST" {
        for (k, v) in parse_params(&body) {
            params.insert(k, v);
        }
    }
    let resp = match (method.as_str(), path) {
        (_, "/") | (_, "/index.html") => http(200, "text/html; charset=utf-8", PAGE),
        (_, "/api/example-text") => match std::fs::read_to_string("examples/large_context.txt") {
            Ok(t) => http(200, "text/plain; charset=utf-8", &t),
            Err(e) => http(404, "text/plain", &format!("example text missing: {e}")),
        },
        ("GET", p) if p.starts_with("/api/run") => run_api(&params, false),
        ("POST", "/api/run") => run_api(&params, false),
        ("GET", p) if p.starts_with("/api/sweep") => run_api(&params, true),
        ("POST", "/api/sweep") => run_api(&params, true),
        _ => http(404, "text/plain", "not found"),
    };
    let _ = stream.write_all(resp.as_bytes());
}

struct RawRequest(String, String, String); // method, target, body

fn read_request(stream: &mut TcpStream) -> Option<RawRequest> {
    stream.set_read_timeout(Some(std::time::Duration::from_secs(10))).ok()?;
    let mut buf = Vec::with_capacity(8192);
    let mut chunk = [0u8; 4096];
    // Read until end of headers.
    let header_end = loop {
        match stream.read(&mut chunk) {
            Ok(0) => break None,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if buf.len() > 2_000_000 {
                    return None;
                }
                if let Some(i) = find_headers_end(&buf) {
                    break Some(i);
                }
            }
            Err(_) => return None,
        }
    }?;
    let headers = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = headers.lines();
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("GET").to_string();
    let target = parts.next().unwrap_or("/").to_string();
    let content_len: usize = lines
        .filter_map(|l| {
            let (k, v) = l.split_once(':')?;
            (k.trim().eq_ignore_ascii_case("content-length")).then(|| v.trim().parse().unwrap_or(0))
        })
        .next()
        .unwrap_or(0)
        .min(1_000_000);
    let mut body = buf[header_end..].to_vec();
    while body.len() < content_len {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => body.extend_from_slice(&chunk[..n]),
            Err(_) => break,
        }
    }
    body.truncate(content_len);
    Some(RawRequest(method, target, String::from_utf8_lossy(&body).to_string()))
}

fn find_headers_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|i| i + 4)
}

fn http(status: u16, ctype: &str, body: &str) -> String {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        _ => "OK",
    };
    format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n{body}",
        body.len()
    )
}

// ---------------------------------------------------------------------------
// Params + simulation
// ---------------------------------------------------------------------------

fn parse_params(s: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for pair in s.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = match pair.split_once('=') {
            Some(x) => x,
            None => (pair, ""),
        };
        out.insert(decode(k), decode(v));
    }
    out
}

fn decode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut bytes = s.as_bytes().iter();
    while let Some(&b) = bytes.next() {
        match b {
            b'+' => out.push(' '),
            b'%' => {
                let hi = bytes.next().copied().unwrap_or(b'0');
                let lo = bytes.next().copied().unwrap_or(b'0');
                let hex = |c: u8| (c as char).to_digit(16).unwrap_or(0) as u8;
                out.push((hex(hi) * 16 + hex(lo)) as char);
            }
            _ => out.push(b as char),
        }
    }
    out
}

fn get(params: &HashMap<String, String>, key: &str, default: &str) -> String {
    params.get(key).cloned().unwrap_or_else(|| default.into())
}

fn parse_custom_prompts(s: &str) -> Result<Workload, String> {
    let mut prompts = Vec::new();
    for seq in s.split('|') {
        let seq = seq.trim();
        if seq.is_empty() {
            continue;
        }
        let mut tokens = Vec::new();
        for tok in seq.split(',') {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            tokens.push(t.parse::<u32>().map_err(|_| format!("invalid token ID '{t}'"))?);
        }
        if !tokens.is_empty() {
            prompts.push(tokens);
        }
    }
    if prompts.is_empty() {
        return Err("no prompts parsed (expected e.g. '1,2,3|4,5,6')".into());
    }
    Ok(Workload { name: "custom".into(), prompts })
}

fn strategies(params: &HashMap<String, String>) -> Vec<&'static str> {
    match get(params, "strategy", "both").as_str() {
        "hash" => vec!["hash-chain"],
        "radix" => vec!["radix"],
        "hybrid" => vec!["hybrid"],
        "cost" => vec!["cost-aware"],
        "all" => vec!["hash-chain", "radix", "hybrid", "cost-aware"],
        _ => vec!["hash-chain", "radix"],
    }
}

fn run_one(
    strategy: &str,
    workload: &Workload,
    blocks: usize,
    block_size: usize,
    verify: bool,
) -> Result<String, String> {
    let kv_cfg = KvConfig::new(2, 2, 16);
    let cfg = CacheConfig::new(block_size, blocks, kv_cfg);
    let mut cache: Box<dyn PrefixCache> = match strategy {
        "hash-chain" => Box::new(HashChainCache::new(cfg)),
        "radix" => Box::new(RadixCache::new(cfg)),
        "hybrid" => Box::new(HybridCache::new(cfg)),
        "cost-aware" => Box::new(CostAwareCache::new(cfg)),
        _ => return Err(format!("unknown strategy {strategy}")),
    };
    let verbose =
        run_workload_verbose(strategy, &mut *cache, workload, verify).map_err(|e| e.to_string())?;
    let r = &verbose.report;
    let s = &r.stats;
    let matched = verbose
        .matched
        .iter()
        .map(|m| m.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let lens = verbose
        .prompt_lens
        .iter()
        .map(|m| m.to_string())
        .collect::<Vec<_>>()
        .join(",");
    Ok(format!(
        "{{\"workload\":\"{}\",\"strategy\":\"{strategy}\",\"blocks\":{blocks},\"block_size\":{block_size},\
         \"requests\":{},\"prompt_tokens\":{},\"cached_tokens\":{},\"prefill_tokens\":{},\
         \"hit_rate\":{:.6},\"evictions\":{},\"peak\":{},\"copies\":{},\"ms\":{:.3},\
         \"matched\":[{matched}],\"prompt_lens\":[{lens}],\"steady_state\":{:.6}}}",
        r.workload,
        s.requests,
        s.prompt_tokens,
        s.cached_tokens,
        s.prefilled_tokens,
        s.hit_rate(),
        s.evictions,
        s.peak_in_use,
        s.partial_copies,
        r.elapsed_ms,
        verbose.steady_state_hit_rate(),
    ))
}

fn run_api(params: &HashMap<String, String>, sweep: bool) -> String {
    match run_api_inner(params, sweep) {
        Ok(body) => http(200, "application/json", &body),
        Err(msg) => http(400, "application/json", &format!("{{\"error\":\"{msg}\"}}")),
    }
}

fn run_api_inner(params: &HashMap<String, String>, sweep: bool) -> Result<String, String> {
    let block_size: usize = get(params, "block_size", "16").parse().map_err(|_| "bad block_size")?;
    let seed: u64 = get(params, "seed", "1").parse().map_err(|_| "bad seed")?;
    let verify = !matches!(get(params, "verify", "1").as_str(), "0" | "false" | "no");
    if block_size == 0 {
        return Err("block_size must be positive".into());
    }
    let blocks_list: Vec<usize> = if sweep {
        let raw = get(params, "blocks_list", "32,64,128,256");
        let mut v = Vec::new();
        for part in raw.split(',') {
            let b: usize = part.trim().parse().map_err(|_| "bad blocks_list")?;
            if b == 0 {
                return Err("blocks must be positive".into());
            }
            v.push(b);
        }
        v
    } else {
        let b: usize = get(params, "blocks", "256").parse().map_err(|_| "bad blocks")?;
        if b == 0 {
            return Err("blocks must be positive".into());
        }
        vec![b]
    };

    // Workload selection: custom token IDs > custom text > built-in.
    let built_in = get(params, "workload", "all");
    let has_prompts = params.get("prompts").is_some_and(|s| !s.trim().is_empty());
    let has_text = params.get("text").is_some_and(|s| !s.trim().is_empty());

    // For sweep with "all", sweep every workload; otherwise the selected one.
    let base_workloads: Vec<Workload> = if has_prompts || has_text {
        vec![]
    } else if built_in == "all" {
        all_workloads(seed)
    } else {
        vec![kvcache::sim::workload(&built_in, seed).ok_or_else(|| format!("unknown workload '{built_in}'"))?]
    };

    let mut results = Vec::new();
    for &blocks in &blocks_list {
        if has_prompts {
            let wl = parse_custom_prompts(&params["prompts"])?;
            for &st in &strategies(params) {
                results.push(run_one(st, &wl, blocks, block_size, verify)?);
            }
        } else if has_text {
            let repeat: usize = get(params, "repeat", "10").parse().map_err(|_| "bad repeat")?;
            let suffix: usize = get(params, "suffix_words", "0").parse().map_err(|_| "bad suffix_words")?;
            if repeat == 0 || repeat > 500 {
                return Err("repeat must be 1..=500".into());
            }
            let mut tok = WordTokenizer::new();
            let wl = build_text_workload("text", &params["text"], repeat, suffix, &mut tok);
            for &st in &strategies(params) {
                // Rebuild (tokenizer is stateful but deterministic per fresh build).
                let mut tok2 = WordTokenizer::new();
                let wl2 = build_text_workload("text", &params["text"], repeat, suffix, &mut tok2);
                let _ = wl; // keep first build as validation
                results.push(run_one(st, &wl2, blocks, block_size, verify)?);
            }
        } else {
            for wl in &base_workloads {
                for &st in &strategies(params) {
                    results.push(run_one(st, wl, blocks, block_size, verify)?);
                }
            }
        }
    }
    Ok(format!("{{\"results\":[{}]}}", results.join(",")))
}
