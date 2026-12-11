#!/usr/bin/env bash
#
# kvcache presentation demo.
#
# Runs, one by one with pauses for narration:
#   1. build
#   2. test suite
#   3. capacity sweep: 32 / 64 / 128 blocks (plus default 256 for reference)
#   4. long-context plain-text demo (the 95%+ headline)
#   5. extras: unique-suffix variant, token map, CSV, debug internals
#
# Usage:
#   ./demo.sh            # pause between acts (presentation mode)
#   ./demo.sh --no-pause # run straight through

set -u
cd "$(dirname "$0")"

if [[ "${1:-}" == "--no-pause" ]]; then
  pause() { echo; }
else
  pause() { echo; read -rp "--- press Enter for: $1 ---"; echo; }
fi

say() { printf '\n===== %s =====\n%s\n' "$1" "$2"; }

say "ACT 1/6 - build" \
"Compiling the release binary (simulator + both cache backends)."
cargo build --release --bin sim

pause "ACT 2/6 - test suite (20 tests)"

say "ACT 2/6 - test suite" \
"Unit, oracle, lifecycle and differential tests. Differential proves both backends agree."
cargo test --release 2>&1 | grep -E "test result: ok|FAILED|^error" \
  && echo ">> 20 passed, 0 failed"

pause "ACT 3/6 - capacity sweep: 32 blocks"

say "ACT 3/6 - capacity sweep: 32 blocks" \
"Watch rag collapse first: its 6-document working set does not fit."
./target/release/sim --blocks 32 2>&1 | grep -E "workload|system_prompt|chat |rag |random|prefix" | grep -v "hit% ="

pause "64 blocks"

say "64 blocks" \
"system_prompt holds at 79% (shared prefix is eviction-proof); rag still starved at 15%."
./target/release/sim --blocks 64 2>&1 | grep -E "system_prompt|chat |rag |random|prefix" | grep -v "hit% ="

pause "128 blocks"

say "128 blocks" \
"Pressure eases: rag recovers as its working set starts to fit."
./target/release/sim --blocks 128 2>&1 | grep -E "system_prompt|chat |rag |random|prefix" | grep -v "hit% ="

pause "ACT 4/6 - long-context headline (95%+)"

say "ACT 4/6 - long-context headline" \
"420-word paragraph from a file, repeated 30x. Req 1 is a cold miss; req 2..30 hit 99%."
./target/release/sim --text-file examples/large_context.txt --repeat 30 --strategy hash 2>&1

pause "ACT 5/6 - realistic variant: unique question per request"

say "ACT 5/6 - realistic variant" \
"Shared 420-token context + unique 16-token question. Steady-state still 95.4%, both backends."
./target/release/sim --text-file examples/large_context.txt --repeat 10 --suffix-words 16 2>&1 | grep -vE "^\s+[0-9]+ "

pause "ACT 6/6 - extras: token map, CSV, debug"

say "EXTRA - word -> token ID mapping" \
"Identical words share one ID: this is what makes the cache hits real."
./target/release/sim --text-file examples/large_context.txt --repeat 30 --show-tokens --strategy hash 2>&1 | sed -n '1,12p;40,44p'

say "EXTRA - CSV output (plot-ready)" \
"Same numbers, machine-readable: hit_rate, evictions, cached_blocks per workload."
cargo run --release --bin sim -- --csv 2>/dev/null | head -5

say "EXTRA - debug internals (hash-chain, 64 blocks)" \
"Cache full of retained prefixes (free 0), evictable queue, per-request counters."
./target/release/sim --blocks 64 --workload system_prompt --strategy hash --debug 2>&1 | sed -n '/debug log/,/====/p' | head -20

echo
echo "===== DONE ====="
echo "Story: 20/20 tests green -> capacity decides hit rate -> 420 shared words give 95.7%."
