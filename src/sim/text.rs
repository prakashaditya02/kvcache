//! Plain-text input support for presentations and demos.
//!
//! Maps English words to deterministic token IDs so a paragraph loaded from a
//! file can be fed through the prefix cache. Identical words always map to the
//! same token ID (first-seen order), which mirrors how a real tokenizer treats
//! repeated text.

use std::collections::HashMap;

use crate::TokenId;

use super::workload::Workload;

/// Split text into word tokens: lowercase, strip surrounding punctuation,
/// drop empties. One word becomes one token ID.
pub fn split_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

/// Deterministic word -> token-ID mapping in first-seen order.
#[derive(Clone, Debug, Default)]
pub struct WordTokenizer {
    map: HashMap<String, TokenId>,
    next: TokenId,
}

impl WordTokenizer {
    pub fn new() -> Self {
        Self {
            map: HashMap::new(),
            // Start at 1; 0 is reserved as a padding sentinel elsewhere.
            next: 1,
        }
    }

    pub fn tokenize(&mut self, text: &str) -> Vec<TokenId> {
        split_words(text)
            .iter()
            .map(|w| {
                if let Some(&id) = self.map.get(w) {
                    id
                } else {
                    let id = self.next;
                    self.next += 1;
                    self.map.insert(w.clone(), id);
                    id
                }
            })
            .collect()
    }

    pub fn vocab_size(&self) -> usize {
        self.map.len()
    }

    /// Word -> ID pairs sorted by ID (first-seen order), for display.
    pub fn vocab_in_order(&self) -> Vec<(String, TokenId)> {
        let mut pairs: Vec<(String, TokenId)> =
            self.map.iter().map(|(w, &id)| (w.clone(), id)).collect();
        pairs.sort_by_key(|(_, id)| *id);
        pairs
    }
}

/// Build a workload from one shared context paragraph.
///
/// * `repeat`: how many requests to generate.
/// * `suffix_words`: number of unique trailing words appended to each request
///   (`0` = every request is byte-identical to the context, which maximizes
///   the hit rate and is the cleanest presentation story).
///
/// Unique suffixes are deterministic (`question <i> followup detail ...`)
/// and go through the same tokenizer, so results are reproducible.
pub fn build_text_workload(
    name: &str,
    context: &str,
    repeat: usize,
    suffix_words: usize,
    tokenizer: &mut WordTokenizer,
) -> Workload {
    assert!(repeat > 0, "repeat must be positive");
    let context_tokens = tokenizer.tokenize(context);
    assert!(
        !context_tokens.is_empty(),
        "context file produced zero tokens"
    );

    let filler = [
        "question", "number", "followup", "detail", "extra", "note", "please", "answer", "briefly",
        "again", "thanks", "query",
    ];

    let mut prompts = Vec::with_capacity(repeat);
    for i in 0..repeat {
        let mut prompt = context_tokens.clone();
        for k in 0..suffix_words {
            let word = if k == 1 {
                // Embed the request index so every suffix is unique.
                format!("{i}")
            } else {
                filler[(i + k) % filler.len()].to_string()
            };
            // Route through the same mapping for determinism.
            let id = if let Some(&id) = tokenizer.map.get(&word) {
                id
            } else {
                let id = tokenizer.next;
                tokenizer.next += 1;
                tokenizer.map.insert(word, id);
                id
            };
            prompt.push(id);
        }
        prompts.push(prompt);
    }

    Workload {
        name: name.to_string(),
        prompts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_words_map_to_same_id() {
        let mut tok = WordTokenizer::new();
        let a = tok.tokenize("the cat sat on the mat");
        let b = tok.tokenize("the dog sat on the rug");
        // "the", "sat", "on" must reuse IDs across calls.
        assert_eq!(a[0], b[0]);
        assert_eq!(a[2], b[2]);
        assert_eq!(a[3], b[3]);
        assert_ne!(a[1], b[1]);
    }

    #[test]
    fn tokenization_is_deterministic() {
        let mut t1 = WordTokenizer::new();
        let mut t2 = WordTokenizer::new();
        let text = "Hello, world! Hello world.";
        assert_eq!(t1.tokenize(text), t2.tokenize(text));
    }

    #[test]
    fn punctuation_and_case_are_normalized() {
        let mut tok = WordTokenizer::new();
        let ids = tok.tokenize("Hello, HELLO hello!");
        assert_eq!(ids.len(), 3);
        assert!(ids.iter().all(|&id| id == ids[0]));
    }

    #[test]
    fn repeat_workload_shares_full_prefix() {
        let mut tok = WordTokenizer::new();
        // 32 words -> exactly 2 blocks at block_size 16.
        let context = (0..32)
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let wl = build_text_workload("demo", &context, 4, 0, &mut tok);
        assert_eq!(wl.prompts.len(), 4);
        assert!(wl.prompts.iter().all(|p| *p == wl.prompts[0]));
        assert_eq!(wl.prompts[0].len(), 32);
    }
}
