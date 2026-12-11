# KV Cache Lab — visual dashboard

The dashboard is an addition to the original Rust project. It runs the existing `sim` executable locally, without changing the caching algorithms. Python's standard library serves a single HTML page; no pip packages, Node.js, or internet access are needed after Rust and Python are installed.

## Windows quick start
1. Extract the ZIP. Install Python 3 and Rust/Cargo (https://rustup.rs) if missing. On Windows Rust may need the Visual Studio C++ Build Tools; follow rustup's prompts.
2. Double-click `START_DASHBOARD.bat` in the extracted project directory. Alternatively open a terminal in the folder with Cargo.toml and run `python dashboard/server.py` (or `py -3 dashboard/server.py`).
3. Your browser opens http://127.0.0.1:8765. Keep the terminal open. Click Run simulation. The first run builds the release simulator if necessary.
4. Ctrl+C in the terminal stops the server. If you edit Rust code, run `cargo build --release --bin sim` again to rebuild it.

## Presentation sequence
- Text demo: load the provided example, 30 repeats, suffix 0, both architectures, 256 blocks, 16 tokens/block. Show request 1 versus later requests and the tokenizer vocabulary. The README reports 95.7% aggregate reuse under this deliberately repetitive workload.
- Workload benchmark: tick one or several workloads (e.g. RAG + Random) at 256 blocks, run; then set 64 blocks and run again. Show how capacity affects reuse. Select Random to show the zero-reuse baseline.
- Custom token IDs: paste sequences like `1,2,3|4,5,6` (repeat one sequence 10–50× for 90%+ hit rates). Request 1 is a cold miss; steady-state (req 2..N) is shown per strategy.
- Capacity sweep: press "Sweep 32/64/128/256 blocks" to re-run the current config at each capacity, including your current block count. Shows e.g. RAG collapsing 84% → 15% under pressure.
- Select All workloads for a side-by-side comparison. Export CSV for a report.
- Leave verification enabled to check cached synthetic K/V values. `cargo test` separately runs the Rust test suite.

Results are read from the original executable, not estimated from hard-coded benchmark figures. The text-mode request blocks visualize logical prefix hits, misses and partial blocks; they are not physical arena addresses or a live internal tree trace. Elapsed time (benchmark mode) is simulator execution time, not LLM inference latency. Text mode does not emit elapsed time. The simple word tokenizer is not a production LLM tokenizer. The cache is simulated with synthetic KV, not GPU-backed production inference.

The original project README and Rust source are retained. The dashboard adds `dashboard/server.py`, `dashboard/index.html`, this guide and the Windows launcher.

Endpoints: `GET /` (page), `GET /example` (sample paragraph), `POST /run` (one config: text, benchmark, or custom token IDs), `POST /sweep` (same config re-run at 32/64/128/256 blocks plus the current value, with a hit%-vs-capacity table and chart).
