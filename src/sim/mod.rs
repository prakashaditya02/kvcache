//! Deterministic workload simulation and cache comparison harness.

pub mod metrics;
pub mod runner;
pub mod text;
pub mod workload;

pub use metrics::RunReport;
pub use runner::{gather_kv, run_workload, run_workload_verbose, VerboseReport};
pub use text::{build_text_workload, WordTokenizer};
pub use workload::{all_workloads, workload, Workload, WORKLOAD_NAMES};
