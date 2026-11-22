# Plan: IO-Aware Flash Attention on the CPU Cache Hierarchy

**Main goal (user, 2026-11-22): show the speedup Flash Attention gives over naive attention.** The proposal (`IO-Aware Flash Attention on the CPU Cache Hierarchy.docx`) is guidance only, not a strict spec. Its scalar `-O2` single core rule hides any speedup, so the fast build (`attn_fast`: SIMD + multi-core) is now the headline setup; the `-O2` results stay as the explanation of when Flash does not help.
Plain C11 on the CPU plus a small Python simulator. No GPU, no CUDA.
**Guiding rule: keep it minimal.** As few files and moving parts as possible. Fairness rule: every variant gets the same compiler flags and code quality; Flash may only change data movement.

## Scope

- Forward pass, single head, float32, d = 64 by default.
- Three C variants: naive, blocked, flash.
- Python memory simulator that checks the paper's IO bounds.
- Experiments E1 to E6, one command to rerun them, plots, report, talk.
- **Main experiment `speedup` (2026-11-22):** fast build, all cores, interleaved paired rounds, N = 1024 to 131072, threads 1 to all cores, tile size picked per machine; `bench/run.py speedup`, `bench/plot.py speedup` (done on both machines).
- **E7 (threads x head dimension):** naive vs blocked vs flash with fast arithmetic (`attn_fast`: SIMD + `-ffast-math` + OpenMP, 1 to 8 threads). Shows when data movement starts to matter and Flash starts to win. Clearly labelled as beyond the proposal.
- Stretch (only if time is left): causal masking. Backward pass dropped.

Machine and tool details: see `environment.md`.

## Layout (about 10 files of our own)

```
Makefile              make (builds attn + attn_fast) / make test / make bench
src/
  common.h            shared helpers: alloc, random init, timer, max error
  main.c              CLI, runs one variant, optional --check against naive, prints one CSV line
  naive.c             S = QK^T/sqrt(d), row softmax, O = PV
  blocked.c           same, with cache blocked matmuls (still stores N x N)
  flash.c             tiled + online softmax (Br, Bc from the command line)
sim/
  memsim.py           two level memory model + the 3 algorithms written against it
tests/
  stream.c            perf sanity check (already there)
  test_all.py         pytest: C naive vs NumPy, all variants vs naive (E1), simulator tests
bench/
  run.py              runs E2 to E7 (perf + taskset + median of 5; E5 = simulator), writes results/*.csv
  plot.py             makes every figure from results/*.csv
results/              generated CSVs and plots
report/               report + figures
```

One program, two builds: `attn` (proposal rules, `-O2`, single core) and `attn_fast` (E7 only). Same source; the multi-core lines (`PARALLEL_FOR` in common.h) do nothing in `attn`.
```
./attn naive   N
./attn blocked N [B]
./attn flash   N [Br Bc]
add --check to compare against naive (used by tests only, never while measuring)
```

## Phases

A phase is done only when its check passes.

| # | Phase | Output | Check |
|---|---|---|---|
| 1 | Harness + naive | Makefile, common.h, main.c, naive.c, first part of test_all.py | naive matches NumPy within 1e-5 for N = 4, 16, 128 |
| 2 | Blocked + flash | blocked.c, flash.c | E1: every variant matches naive within 1e-5 for N = 128, 512, 2048 and for N not divisible by the tile size |
| 3 | Simulator (E5) | memsim.py, simulator tests | Fast memory never exceeds M; outputs match NumPy; traffic slopes match the paper |
| 4 | Benchmarks | run.py, plot.py, results/ | `make bench` reruns E2 to E6 and regenerates all plots |
| 5 | Video presentation (slides) | report/slides.tex | Each hypothesis marked confirmed or refuted |

### Phase details (only what is not obvious)

**Phase 1.** Naive softmax subtracts the row max before `exp` so it cannot overflow. main.c can write O to a file so the test can compare it with NumPy.

**Phase 2.** Flash keeps, per Q row, a running max m, a running sum l and a partial output O, updated per K/V block exactly as in the proposal, then divides by l at the end. Tile sizes are command line arguments so E3 needs no recompiling.

**Phase 3 (done).** One file. Fast memory has capacity M floats; every `load`/`store` is counted; going over M raises an error. Flash picks tiles like the paper but with Br and Bc swapped, because our loop order (Q blocks outside, as in flash.c) is the paper's swapped: Bc = min(d, M / 4d), Br = the rest of fast memory. Sweep N, d, M one at a time and fit log-log slopes (`bench/run.py e5`, `bench/plot.py e5`).
Expected: flash traffic slope 2 in N, 2 in d, -1 in M. Standard: about 2 in N for large N, flat in M. Got: flash 1.93, 2.1, -1.1; standard 1.99, about 0, about 0 (see status.md).

**Phase 4 (done).** `make bench` = `bench/run.py all` + `bench/plot.py all`. Every measurement: pinned with `taskset -c 2`, 5 runs, median.
- perf events (tested): `cycles, instructions, L1-dcache-load-misses, l2_rqsts.miss, l2_rqsts.demand_data_rd_miss, LLC-load-misses, longest_lat_cache.miss`, all with `:u`.
- Peak memory: `/usr/bin/time -v`.
- E2: N = 256 to 8192. E3: Br = Bc in {8, 16, 32, 64, 128, 256} at N = 4096. E4: peak memory vs N. E6: N = 16 to 256, time per call with `attn --repeat R` (one call is microseconds).
- E7: `attn_fast`, grid of threads (1, 2, 4, 8; up to 20 on Arka's machine) x head dimension d (16, 32, 64, 128) at N = 8192, one thread per physical core (OMP_PLACES=cores, OMP_PROC_BIND=spread). Report flash vs blocked (the fusion gain) and flash vs naive. `bench/run.py e7` and `bench/plot.py e7` (done). Optional extras: DRAM traffic per run from MBA/MBM counters on Arka's machine.
- Flash working set per step (floats): `Br*d + 2*Bc*d + Br*d + Br*Bc + 2*Br`. Used to mark L1 and L2 limits on the E3 plot (table in environment.md 1.4).
- Look at the flash inner loop assembly once (`objdump -d`) to confirm nothing odd (done during the JCC investigation).

**Phase 5 (report done).** Report: `report/report.tex` (LaTeX, `make report`, needs tectonic): setup, method, one section per experiment, honest limits (prefetcher, scalar code, small N). Report as Word (`report/report.docx`). Slides: `report/slides.tex` (Beamer, `make slides`), in the style of `report/FlashAttention_simple.pdf`.

## Dropped to stay minimal
- Separate correctness program: replaced by `--check` + one pytest file.
- One script per experiment: replaced by one `run.py`.
- Separate NumPy prototype of flash: the simulator's flash serves as the NumPy reference.
- cachegrind: optional only; perf works.
- Backward pass.

## Fixed rules
- `attn`: `gcc -O2 -std=c11 -Wall -Wextra -Wa,-mbranches-within-32B-boundaries`, no `-ffast-math`, same flags for every variant. Used for E1 to E6.
- `attn_fast` (E7 only): `-O3 -march=native -ffast-math -fopenmp` + the same warnings and assembler flag. Must pass the same correctness tests. (The assembler flag avoids the Skylake JCC erratum slowdown, see environment.md 1.5.)
- Measure only on a quiet machine (no VS Code / cpptools, load average near 0).
- Row major float arrays, 64 byte aligned, same seed for all variants.
- Correctness passes before any number is recorded.
