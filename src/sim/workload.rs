use crate::hash::SplitMix64;
use crate::TokenId;

/// A deterministic sequence of prompts sharing prefixes to varying degrees.
#[derive(Clone, Debug)]
pub struct Workload {
    pub name: String,
    pub prompts: Vec<Vec<TokenId>>,
}

impl Workload {
    pub fn prompt_tokens(&self) -> usize {
        self.prompts.iter().map(Vec::len).sum()
    }
}

fn random_tokens(rng: &mut SplitMix64, n: usize) -> Vec<TokenId> {
    (0..n)
        .map(|_| 1 + (rng.next_u64() % 100_000) as TokenId)
        .collect()
}

fn system_prompt_workload(seed: u64, shared_len: usize, unique_len: usize, n: usize) -> Workload {
    let mut rng = SplitMix64::new(seed ^ 0xA11CE);
    let system = random_tokens(&mut rng, shared_len);
    let prompts = (0..n)
        .map(|_| {
            let mut p = system.clone();
            p.extend(random_tokens(&mut rng, unique_len));
            p
        })
        .collect();
    Workload {
        name: "system_prompt".into(),
        prompts,
    }
}

fn chat_workload(seed: u64, conversations: usize, turns: usize) -> Workload {
    let mut rng = SplitMix64::new(seed ^ 0xCAFE);
    let mut prompts = Vec::new();
    for _ in 0..conversations {
        let mut convo = random_tokens(&mut rng, 64);
        for _ in 0..turns {
            convo.extend(random_tokens(&mut rng, 24));
            prompts.push(convo.clone());
            convo.extend(random_tokens(&mut rng, 32));
        }
    }
    Workload {
        name: "chat".into(),
        prompts,
    }
}

fn rag_workload(seed: u64, docs: usize, queries: usize) -> Workload {
    let mut rng = SplitMix64::new(seed ^ 0xD0C5);
    let preamble = random_tokens(&mut rng, 64);
    let documents: Vec<Vec<TokenId>> = (0..docs).map(|_| random_tokens(&mut rng, 160)).collect();
    let mut prompts = Vec::new();
    for i in 0..queries {
        let first = i % docs;
        let second = (i * 5 + 1) % docs;
        let mut p = preamble.clone();
        p.extend_from_slice(&documents[first]);
        if second != first {
            p.extend_from_slice(&documents[second]);
        }
        p.extend(random_tokens(&mut rng, 32));
        prompts.push(p);
    }
    Workload {
        name: "rag".into(),
        prompts,
    }
}

fn random_workload(seed: u64, n: usize) -> Workload {
    let mut rng = SplitMix64::new(seed ^ 0x5EED);
    let prompts = (0..n)
        .map(|i| random_tokens(&mut rng, 160 + (i % 3) * 16))
        .collect();
    Workload {
        name: "random".into(),
        prompts,
    }
}

fn prefix_storm_workload(seed: u64, bases: usize, n: usize) -> Workload {
    let mut rng = SplitMix64::new(seed ^ 0xBEEF);
    let preamble = random_tokens(&mut rng, 64);
    let roots: Vec<Vec<TokenId>> = (0..bases)
        .map(|i| random_tokens(&mut rng, 32 + (i * 37) % 224))
        .collect();
    let prompts = (0..n)
        .map(|i| {
            let mut p = preamble.clone();
            p.extend_from_slice(&roots[(i * 3) % bases]);
            p.extend(random_tokens(&mut rng, 32));
            p
        })
        .collect();
    Workload {
        name: "prefix_storm".into(),
        prompts,
    }
}

pub fn all_workloads(seed: u64) -> Vec<Workload> {
    vec![
        system_prompt_workload(seed, 192, 48, 80),
        chat_workload(seed, 8, 6),
        rag_workload(seed, 6, 60),
        random_workload(seed, 60),
        prefix_storm_workload(seed, 10, 60),
    ]
}

pub fn workload(name: &str, seed: u64) -> Option<Workload> {
    match name {
        "system_prompt" => Some(system_prompt_workload(seed, 192, 48, 80)),
        "chat" => Some(chat_workload(seed, 8, 6)),
        "rag" => Some(rag_workload(seed, 6, 60)),
        "random" => Some(random_workload(seed, 60)),
        "prefix_storm" => Some(prefix_storm_workload(seed, 10, 60)),
        _ => None,
    }
}

pub const WORKLOAD_NAMES: [&str; 5] = ["system_prompt", "chat", "rag", "random", "prefix_storm"];
