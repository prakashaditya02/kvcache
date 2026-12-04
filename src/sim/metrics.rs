use crate::cache::CacheStats;

/// Outcome of one cache/backends run over one workload.
#[derive(Clone, Debug)]
pub struct RunReport {
    pub workload: String,
    pub strategy: String,
    pub blocks: usize,
    pub block_size: usize,
    pub stats: CacheStats,
    pub elapsed_ms: f64,
}

impl RunReport {
    pub fn header() -> String {
        format!(
            "{:<15} {:<11} {:>6} {:>8} {:>11} {:>7} {:>12} {:>10} {:>6} {:>7} {:>9}",
            "workload",
            "strategy",
            "blocks",
            "requests",
            "prompt_tok",
            "hit%",
            "prefill_tok",
            "evictions",
            "peak",
            "copies",
            "ms"
        )
    }

    pub fn row(&self) -> String {
        format!(
            "{:<15} {:<11} {:>6} {:>8} {:>11} {:>6.1}% {:>12} {:>10} {:>6} {:>7} {:>9.2}",
            self.workload,
            self.strategy,
            self.blocks,
            self.stats.requests,
            self.stats.prompt_tokens,
            self.stats.hit_rate() * 100.0,
            self.stats.prefilled_tokens,
            self.stats.evictions,
            self.stats.peak_in_use,
            self.stats.partial_copies,
            self.elapsed_ms
        )
    }

    pub fn csv_header() -> &'static str {
        "workload,strategy,blocks,block_size,requests,prompt_tokens,cached_tokens,prefill_tokens,hit_rate,evictions,partial_copies,peak_in_use,cached_blocks,final_free,elapsed_ms"
    }

    pub fn csv_row(&self) -> String {
        let s = &self.stats;
        format!(
            "{},{},{},{},{},{},{},{},{:.6},{},{},{},{},{},{:.3}",
            self.workload,
            self.strategy,
            self.blocks,
            self.block_size,
            s.requests,
            s.prompt_tokens,
            s.cached_tokens,
            s.prefilled_tokens,
            s.hit_rate(),
            s.evictions,
            s.partial_copies,
            s.peak_in_use,
            s.cached_blocks,
            s.free_blocks,
            self.elapsed_ms
        )
    }
}
