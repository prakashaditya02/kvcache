//! Deterministic workload simulation and cache comparison harness.

pub mod metrics;
pub mod runner;
pub mod workload;

pub use metrics::RunReport;
pub use runner::{gather_kv, run_workload};
pub use workload::{all_workloads, workload, Workload, WORKLOAD_NAMES};
