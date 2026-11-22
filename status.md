# Status

Last updated: 2026-11-23

## Current phase
Phase 5: the deliverable is now a video presentation only (user, 2026-11-23: no report will be submitted). The slides (`report/slides.tex`, 26 slides) must stand alone, including implementation details. The Word report stays in the repo but is not submitted.

## Progress

| # | Phase | State |
|---|---|---|
| 0 | Setup (venv, perf) | done |
| 1 | Harness + naive (Makefile, common.h, main.c, naive.c) | done |
| 2 | Blocked + flash, E1 correctness, E7 fast build | done |
| 3 | Simulator, E5 | done |
| 4 | Benchmarks E2, E3, E4, E6 + plots | done (E7 on Arka's machine still optional) |
| 5 | Report + talk | done: Word report and slides |

## Done
- 2026-11-21: Read the proposal. Checked the machine (i7-9700K, L1d 32 KiB, L2 256 KiB, L3 12 MiB, 46 GiB RAM, native Linux). Wrote plan.md and status.md.
- 2026-11-21: Wrote environment.md: hardware and software requirements vs what we have, full cache geometry, data size vs cache predictions, noise sources, viva answers. Verified `/usr/bin/time -v` reports peak memory accurately. Confirmed gcc 9.4 `-O2` does not auto-vectorise.
- 2026-11-22: Demonstrated scalar vs SIMD code on a small loop (`-O2` gives `mulss/addss`, `-O3 -march=native` gives 8 `vfmadd...ps`).
- 2026-11-22: Created Python venv `.venv` (Python 3.12, numpy 2.5.5, matplotlib 3.11.2, pytest 9.2.0) with uv.
- 2026-11-22: Made two paper style figures with `report/figures/make_cache_diagrams.py`: `fig_cache_hierarchy` (L1/L2/L3/DRAM of the i7-9700K) and `fig_set_associative` (how an 8-way cache uses tag / set index / offset). Saved as PDF, PNG and SVG.
- 2026-11-22: User installed perf 5.15.178 and set `perf_event_paranoid = 1`. Tested all events on a 64 MiB streaming program. `L1-dcache-load-misses` is exactly `l1d.replacement`. Found that the hardware prefetcher hides most demand misses: `LLC-load-misses` = 68 K while `longest_lat_cache.miss` = 6.0 M (about 5.2 M lines really came from DRAM). Chose a final list of 7 events that runs without multiplexing.
- 2026-11-22: Added to environment.md where perf events come from (PMU, Intel event lists, generic vs Intel names) and what the hardware prefetcher is.

- 2026-11-22: Plan rewritten to be minimal at the user's request: one binary `attn`, about 10 files, 5 phases. Dropped the separate correctness program, per experiment scripts, separate NumPy prototype, and the backward pass.
- 2026-11-22: Phase 1 done. Wrote `Makefile`, `src/common.h`, `src/main.c`, `src/naive.c`, `tests/test_all.py`. Builds with no warnings. `make test`: 4 passed (naive vs float64 NumPy for N = 4, 16, 128, plus N = 1 where O must equal V exactly). Max abs error about 1e-7 (N = 4 to 1024), 100x below the 1e-5 tolerance.
- 2026-11-22: Phase 2 done. Wrote `src/blocked.c` (B x B tiles for QK^T and PV, still stores N x N) and `src/flash.c` (Br x Bc tiles + online softmax, no N x N). `main.c` now takes `blocked N [B]` and `flash N [Br Bc]` (defaults 32) and prints `variant,N,d,Br,Bc,seconds,max_err`. Added 21 E1 tests (proposal sizes, tile sweep range, N not divisible by tiles, tile > N, N = 1, d = 32 and 128) plus flash vs NumPy. `make test`: 25 passed. Mutation check: flash with the rescale step removed gives error 2.1e-2, so the tests do catch online softmax bugs.
- 2026-11-22: First perf look at N = 4096 (single runs). Flash moves far less data but is not faster yet (see Results).
- 2026-11-22: Investigated why flash was 20% slower. Ruled out (by measurement): exp latency (moving exp to its own loop changed nothing), tile size / L1 fit (6.4 to 6.8 G cycles for every tile from 8 to 128), 4K aliasing, store forwarding, machine clears. The P x V loop compiles to identical instructions in naive and flash. Cause found: the Skylake "JCC erratum" microcode fix. Flash's hot loop had a jump crossing a 32 byte boundary, so it ran from the slow legacy decoder (8.3 G uops from MITE vs 0.5 G for naive). Fix: added `-Wa,-mbranches-within-32B-boundaries` to CFLAGS (same for all variants, no arithmetic change). After the fix: naive 5.39 G cycles, blocked 5.40 G, flash 5.44 G. Tests still pass (25/25).
- 2026-11-22: Found background noise: VS Code's `cpptools` at 100% CPU shares the L3 and raised flash's L3 misses from 0.21 M to 6.5 M (naive barely changes since its 64 MiB matrix never fits in L3 anyway). Official runs need a quiet machine.
- 2026-11-22: Investigated whether the CPU itself is the reason flash shows no speedup. Measured DRAM read bandwidth: 23 GB/s (1 core), 32 GB/s (8 cores). Built the same code faster in steps (scratchpad only, project code unchanged) and compared naive vs flash: no speedup at `-O2` 1 core, `-O3 -march=native` 1 core, or `-O3 -march=native -ffast-math` 1 core (naive still only 8.6% stalled on memory). With `-ffast-math` + OpenMP on 8 cores: flash 1.32x faster at N = 4096 and 8192; naive 9.6% of cycles stalled on DRAM vs 0.0% for flash; L3 misses 11.1 M vs 0.1 M (N = 8192). Conclusion: the speedup appears only when arithmetic is fast enough that data movement becomes a real share of the time.
- 2026-11-22: E7 added to the plan (user agreed) and built. `src/common.h` has a `PARALLEL_FOR` macro (OpenMP only when built with `-fopenmp`, otherwise empty). Marked the row loops in naive (3) and blocked (3) and the Q block loop in flash; flash now allocates its small scratch buffers per Q block so threads do not share them. New Makefile target `attn_fast` (`-O3 -march=native -ffast-math -fopenmp`, needs `-ldl`). 7 new tests for the fast build (vs NumPy and vs naive, 8 threads). `make test`: 32 passed. Checked the `-O2` build is unchanged: naive 5.39 G, flash 5.42 G cycles.
- 2026-11-22: Added blocked to the E7 runs. Found that in `attn_fast` gcc uses glibc's 8-wide vector exp (`_ZGVdN8v_expf`) for the softmax loops of naive and blocked, but flash called exp one value at a time because exp was mixed into its P V loop. Changed flash.c to compute p = exp(s - m_new) for the tile row in its own loop, then do P V (closer to the paper's P~ = exp(S - m~)). Flash now uses vector exp too. Tests 32/32 pass; `-O2` flash 5.37 G cycles (was 5.42 G).
- 2026-11-22: Re-ran E7 (median of 5). Flash vs naive grows from 1.32x (1 thread) to 1.80x (8 threads). Flash vs blocked grows from 0.99x to 1.29x: this is the part due to removing the N x N DRAM traffic (fusion), and it only appears as more cores share the DRAM. Note: 8 thread timings varied between sessions earlier (naive 0.154 s vs 0.237 s), so Phase 4 must use medians on a quiet machine.
- 2026-11-22: Ran E7 on Arka's machine (`ssh arka@10.0.116.252`, project copied to `~/sinngam_workspace/flash-attention-reimpl/`, only src/, Makefile, tests/test_all.py). Built with gcc 13.3 (no warnings), 32/32 tests pass there, all variants use vector exp. perf not usable there (`perf_event_paranoid` = 4, would need Arka's sudo), so timings only. Arka's own Python job was running during the run (load average 3.7 to 7), so the 8 and 10 thread rows are the least reliable.
- 2026-11-22: Arka set up Intel MBA on his machine (resctrl mounted in MB/s mode, group `flashexp` capped at 32000, owned by arka so we can change the cap without sudo). Findings: (1) the MB/s mode is a slow feedback loop: 10 threads stayed at about 82 GB/s for 7 s, then settled at 33 GB/s, so short benchmark runs would never feel it. (2) The per-group bandwidth counters (MBM) are accurate (80.7 GB/s reported vs about 83 GB/s measured). (3) Measured with MBM, naive moves 1.43 GB of DRAM traffic per run at N = 8192 and flash 0.03 GB (48x less), but naive's DRAM bandwidth peaks at only about 12 GB/s (20 threads), far below 32 GB/s. So a 32 GB/s cap would not change any result; the capped rerun was not done.
- 2026-11-22: Correction to the earlier E7 reading: naive does not stop scaling because DRAM bandwidth is saturated (it uses at most about 12 to 15% of it). The slowdown comes from waiting on the shared memory system: L3 traffic (naive has about 30x more L2 misses than flash) and DRAM latency (naive was stalled on DRAM 9.6% of cycles at 8 threads on our machine). Flash avoids both.
- 2026-11-22: Head dimension sweep (`attn_fast`, 8 threads, N = 8192, median of 3, our machine). Flash vs blocked grows as d shrinks: 1.14x (d = 128), 1.29x (64), 1.54x (32), 1.76x (16). Flash vs naive stays about 1.8 to 1.9x. With `-O2` on 1 core, d = 16 gives only 1.06x (N = 4096). Matches the paper's bound: the IO ratio standard / flash is about M / d^2, so smaller d means a bigger advantage.
- 2026-11-22: Wrote `bench/run.py` (E7 part) and `bench/plot.py` (E7 part). run.py builds `attn_fast`, checks correctness for every variant and d before timing, refuses to run if other programs use more than 0.5 cores (measured from /proc/stat during a 1 s pause; the load average was useless because it counts our own runs), takes the median of 5, and writes `results/e7_<host>.csv`. plot.py makes `results/fig_e7.{pdf,png}` (one row per machine; ordinal blue ramp validated with the dataviz checker).
- 2026-11-22: Official E7 grid on our machine (threads 1, 2, 4, 8 x d 16, 32, 64, 128, N = 8192): `results/e7_cvigdesktop1.csv`. Flash vs blocked rises with more threads AND with smaller d: from 0.95x (1 thread, d = 128) to 1.78x (8 threads, d = 16). Flash vs naive: about 1.3 to 1.4x up to 4 threads, 1.77 to 1.89x at 8 threads.
- 2026-11-22: Tried the same grid on Arka's machine (threads up to 20). The quiet check stopped it after 2 rows: Arka was using his desktop (browser + editors, about 0.8 cores). Needs a quiet slot.
- 2026-11-22: Put the project under git (branch `main`, first commit). `.gitignore` leaves out `.venv/`, Python caches and the built binaries (`attn`, `attn_fast`, `tests/stream`). Not pushed yet: no GitHub remote (SSH key not added to GitHub, `gh` not installed).
- 2026-11-22: Phase 3 done. Wrote `sim/memsim.py`: fast memory of M floats, every load/store counted, `FastMemoryFull` raised if the buffers held at once exceed M. The algorithms never see the slow arrays directly, so nothing can be used without being counted. naive (no reuse across rows), blocked (B x B tiles, B = largest with 2Bd + B^2 <= M) and flash (Q blocks outside, K/V blocks inside, like flash.c) on top of it. 21 new tests (53 total pass): correct vs NumPy and peak <= M for 5 sizes x 3 algorithms, oversized tiles raise, traffic equals the hand derived formula exactly, simulator flash gives the same O as the C flash on the same Q, K, V, and small sweeps give the paper's slopes.
- 2026-11-22: E5 run (`bench/run.py e5`, about 70 s; `bench/plot.py e5` makes `results/fig_e5.{pdf,png}`). Slopes match the paper (table in Results). Two edge effects, both explained by the theory: at small sizes the linear 2Nd term and the rounding in ceil(N/Br) lower the slope, and when d^2 reaches M (d = 256, M = 65536) flash moves as much as blocked, because the paper's bounds assume M much larger than d^2.
- 2026-11-22: Phase 4 done. `main.c` got `--repeat R` (average time per call over R calls, for E6 where one call takes microseconds). `bench/run.py` got e2, e3, e4, e6 and `all`: every run pinned to core 2 with taskset, median of 5, correctness check first, quiet check before each group (now waits up to about 30 s for a short spike to pass, since one spike from my own editing stopped the first attempt at E3). perf output is parsed per event, and the run stops if a counter is missing or multiplexed (perf drops the `:u` from some event names in its output, which first hid two counters). `bench/plot.py` draws fig_e2, fig_e3, fig_e4, fig_e6 with the same color and marker per variant in every figure. New `make bench` target. Ran `make bench` end to end on a quiet machine (about 6 min).
- 2026-11-22: Repeatability (two full runs): runtimes agree within 0.3%, L1 misses identical. Flash's L3 misses are small and noisy (N = 4096: 1.95e5 in one run, 2.2e4 in the other), because at that size other programs' L3 use is a big share; naive and blocked are steady (millions). Flash's inner loop assembly was already checked during the JCC investigation (same P x V instructions as naive).
- 2026-11-22: Phase 5: wrote the report (`report/report.tex`, LaTeX, built with tectonic 0.17 installed via linuxbrew since the machine has no TeX; `make report`). 11 pages: background (online softmax, IO bounds, CPU vs GPU memory), implementation (3 variants, builds, tests, simulator), setup, one section per experiment E1 to E7 with the proposal's hypothesis and verdict, discussion (why no runtime gain at -O2, hardware caches vs explicit memory, JCC erratum), limitations, conclusion. New number for it: simulator with M = L3 size predicts 1.10 GB of traffic for blocked at N = 8192 against 0.99 GB measured by perf (flash: 8.4 MB predicted, 21.5 MB measured). E1 errors: blocked exactly 0 vs naive (same operations in the same order), flash 1.2 to 1.6e-7.
- 2026-11-22: User asked for the report as a doc instead: made a Claude Doc with the same content, tables and all 7 figures (https://claude.ai/artifact/J8RnQreJTfrye1LtePMYQU). `report/report.tex` and `report.pdf` are kept in the repo as the LaTeX version.
- 2026-11-22: User meant a Word file: made `report/report.docx` (11 pages, A4, Times New Roman 11 pt) with the same content as the LaTeX report: all 7 figures, 7 tables, the 3 equations and the Flash algorithm rendered from LaTeX as images. Built with docx-js; passes the docx schema validation; checked by rendering every page.
- 2026-11-22: Made the Word report standalone at the user's request: no E1 to E7 codes and no references to the proposal. Experiments are named by what they test (Correctness, Scaling with sequence length, Tile size, Memory footprint, Checking the theory with the simulator, Small inputs, Fast arithmetic), each opens with a "Prediction", and cross references use section numbers. Removed "E4:" from the memory figure's title. Now 12 pages (appendix on its own page). The LaTeX `report.tex`/`report.pdf` still use the old wording.
- 2026-11-22: **Goal changed (user): the main point is to show Flash's speedup over naive; the proposal is guidance only.** plan.md and memory updated. The fast build becomes the headline setup.
- 2026-11-22: Exploration with `attn_fast` (not official, median of 3). Our machine, 8 threads: best flash tiles at N = 8192 are 128 x 128 (2.12x over naive; 32 x 32 gave 1.99x). With 128 x 128, d = 64: N = 4096 2.05x, 8192 2.02x, 16384 1.99x, 32768 **2.49x** over naive (vs blocked 1.58x, 1.55x, 2.02x, 1.58x). d = 16: 1.86x, 1.92x, 1.88x, 1.86x. Arka's machine (his stuck gnome-shell used about 1.3 cores, so noisy), best tiles 32 x 32, d = 64, 10 threads: 1.38x, 1.78x, 1.95x, 2.17x for N = 4096 to 32768; 20 threads: 1.62x, 1.77x, 1.94x, 2.10x. Speedup grows with N. Paper for comparison: up to 3x for attention on an A100 (N = 128 to 2K), 7.6x for attention alone in its Figure 1.
- 2026-11-22: N = 65536 (naive's N x N = 16 GiB). Checked all N x N indexing uses size_t (65536^2 = 2^32 would overflow int); flash --check at full size: error 1.7e-7 on both machines, peak 16.1 GiB. Interleaved paired timing (each round naive, blocked, flash back to back; speedup per round; 7 rounds). Our machine, 8 threads, tiles 128 x 128: naive 20.7 s, blocked 8.88 s, flash 5.63 s: **flash vs naive 3.72x** (middle half 3.66 to 3.86x), vs blocked 1.58x. Arka's machine, 10 threads, tiles 32 x 32 (his desktop busy 0.4 to 1 core): naive 13.6 s, blocked 6.79 s, flash 5.22 s: 2.59x (middle half 2.55 to 2.60x), vs blocked 1.30x. Why the jump on our machine (2.49x at 32K to 3.72x at 64K; naive took 6.9x longer for 4x the work): at N = 65536, K and V are 16 MiB each, more than our 12 MiB L3, so naive, which scans all of K (then V) for every query row, now refetches them from DRAM for every row. At 32K they were 8 MiB and stayed in L3. Arka's L3 is 19.25 MiB, so K still fits there and his speedup rose only modestly; prediction: his jump comes at N = 131072 (K = 32 MiB). All variants ran about 10% slower after the first two rounds (sustained load, lower turbo clocks); paired rounds cancel this.
- 2026-11-22: N = 131072 on our machine: naive asks for 64 GiB and stops cleanly ("out of memory"; overcommit mode 0 refuses an allocation larger than RAM + swap, so no OOM killer risk); flash runs in about 22 s using 134 MiB.
- 2026-11-22: New main experiment `bench/run.py speedup` (fast build, all physical cores): correctness gate; flash tile sweep at N = 8192 picks this machine's tiles; N = 1024 to 131072 with interleaved paired rounds (7 rounds, 3 for N >= 65536; naive/blocked skipped where 4N^2 bytes > 80% of available memory); threads 1 to all cores at N = 16384. Raw times per round in `results/speedup_<host>.csv`. `bench/plot.py speedup` makes `results/fig_speedup.{pdf,png}`: (a) time per score element vs N, (b) speedup vs N with the middle half of rounds as bars and the L3 limit for K, V marked, (c) speedup vs threads.
- 2026-11-22: Official run, our machine (8 threads, best tiles 256 x 64, within 0.3% of 64 x 64 and 128 x 64): flash vs naive 1.76x (1K), 1.96x (2K), 2.06x (4K), 2.04x (8K), 2.04x (16K), 2.47x (32K), **3.71x (64K)**; 128K: naive does not fit. vs blocked about 1.6x from 4K up. Threads at N = 16384: 1.60x (1), 1.62x (2), 1.65x (4), 2.04x (8). Flash's time per score element stays at 1.1 to 1.3 ns; naive's rises from 2.3 ns to 4.7 ns once K and V outgrow L3.
- 2026-11-22: Arka's machine, N = 131072 exploration: flash --check error 1.5e-7 (peak 64 GiB); 3 rounds: naive 76.8 s, blocked 28.2 s, flash 21.5 s, 3.56x. Prediction confirmed: his jump comes at 131072 (K, V = 32 MiB > 19.25 MiB L3).
- 2026-11-22: Official `speedup` run on Arka's machine (10 threads, best tiles 64 x 64, his desktop in use, busy limit 3 cores): flash vs naive 2.54x (1K, noisy), 2.10x, 2.08x, 2.48x, 2.31x, 2.26x (32K), 2.82x (64K), **3.81x (128K)**; vs blocked about 1.4x. Threads at N = 16384: 2.08x (1) up to 2.36x (10). Larger single thread speedup than ours, likely from lower per core bandwidth (15 vs 23 GB/s). `results/speedup_aalok.csv` copied back; `fig_speedup` has the main machine on top.
- 2026-11-22: **Word report restructured around the speedup** (`report/report.docx`, 13 pages): abstract and introduction lead with the speedup; new Section 5.2 (main figure fig_speedup, table of times and speedups, why it jumps when K and V outgrow L3, second machine confirms, naive cannot run at 128K), 5.3 cores and head dimension, 5.4 to 5.8 memory traffic, tile size, memory footprint, simulator, small inputs; discussion of why the speedup needs fast arithmetic updated with measured single thread speedups; findings table. Build script kept outside the repo (scratchpad); `report.tex`/`report.pdf` are now out of date.
- 2026-11-22: Simplified figures at the user's request. fig_speedup: 6 panels to 2 ((a) main machine cost per score element, naive vs flash, with the L3 limit and the 128K does-not-fit note; (b) speedup over naive vs N, one line per machine, each machine's L3 limit dotted; no error bars, no over-blocked lines, no threads panel: those numbers are in Table 3 and the text). fig_e7: 2 panels to 1 (gain over blocked vs threads, one line per d, main machine). fig_e6: 2 panels to 1 (speedup over naive). Report captions and references updated; still 13 pages.
- 2026-11-22: Slides: `report/slides.tex` (Beamer 16:9, 15 slides, `make slides`) in the style of the user's template `report/FlashAttention_simple.pdf`: colours sampled from it (titles #3B5675; Important #AE2121, Key Points #861935, Note #2C5D8A boxes with a light left bar), page number bottom right. Story: problem, Flash idea, CPU as GPU stand-in, what we built, Flash loop and tile choice, setup, main result, why the jump (K vs L3), memory traffic, speedup needs fast arithmetic, theory, summary. Three slide figures drawn at slide size by `bench/plot.py slides` (Latin Modern Sans from tectonic's cache, so they match Beamer): `results/slide_speedup`, `slide_traffic`, `slide_theory`.
- 2026-11-22: Slides now compare only naive and Flash (user's request): blocked removed from the outline, variants table, setup, traffic and theory figures; head dimension bullet (measured against blocked) replaced. Blocked stays in the code, data and Word report as the answer to "how much is plain tiling?" (Flash about 1.6x faster than blocked).
- 2026-11-23: Slides: title page without name or course line. Flash idea now built up step by step like the template (19 slides): memory hierarchy (moved earlier), standard attention is memory-bound (TikZ diagram of the three passes), the obstacle (softmax needs the whole row), splitting the softmax (two-block merge rule), worked example (x = [1.0, 3.0, 0.5 | 2.0, 4.0, 2.5]: merged sum 1.8063 equals the direct sum), putting it together (TikZ tile diagram: Q block walks along K/V blocks, tile lives only in cache).
- 2026-11-23: Slide 5 redrawn: fast memory (cache) on top and slow memory (DRAM) below, reads (blue, up) and writes (red, down) labelled in floats (2Nd, N^2, N^2, N^2, N^2 + Nd, Nd), plus an example table for N = 1024, d = 64: 0.5 + 4 + 4 + 4 + 4.25 + 0.25 = 17 MiB, of which 16 MiB (94%) is S and P; in general 4Nd + 4N^2 floats.
- 2026-11-23: Slide 6 (the obstacle) rewritten for clarity: goal stated first (compute O block by block, never write S or P), why the two products work in blocks, why the softmax does not (plain formula with the denominator over all N, small row diagram: block 1 seen, the rest not yet), then the fix in one box (divide at the end, running max m to avoid overflow, running sum, rescale).
- 2026-11-23: Slide 6 reworked to motivate online softmax: one row of attention written with m_i and l_i highlighted (row diagram: the sum splits into blocks, but every term needs m_i and l_i from all N scores); "three ways out" (store S: N^2 traffic, as naive does; two passes: K read and QK^T computed twice; one pass with the max and sum so far: 2 numbers per row); why one pass works (l_i is a common factor, so divide at the end; m_i only prevents overflow, so any shared value works and the old totals are rescaled by e^(m_old - m_new) when it grows).
- 2026-11-23: Obstacle slide split into two simpler slides (deck now 20 slides). Slide 6 "The Obstacle": plain softmax of one row (no max), row diagram, the problem in one sentence. Slide 7 "Three Ways Out": table (store S: N^2 traffic; two passes: K and QK^T twice; one pass with running totals: 2 numbers per row), then online softmax in three bullets (running sum and undivided output, divide at the end, running max rescaled when it grows).

## Blockers / needs the user
- (Resolved 2026-11-22) perf installed. Note: `perf_event_paranoid = 1` resets on reboot. Re-run `sudo sysctl kernel.perf_event_paranoid=1` after a reboot, or make it permanent (command in environment.md 2.3).
- CPU governor is `powersave` (intel_pstate still boosts; repeat runs agreed within 0.3%, so not needed). For timing runs, `performance` would reduce noise (optional, needs sudo).
- E7 on Arka's machine needs a quiet slot (he was using his desktop on 2026-11-22). Command there: `cd ~/sinngam_workspace/flash-attention-reimpl && python3 bench/run.py e7 --threads 1,2,4,8,10,20`, then copy `results/e7_aalok.csv` back.
- Arka's machine still has the bandwidth limiting group set up (`/sys/fs/resctrl/flashexp`, cap 32000 MB/s, no processes in it). Harmless, but when we are done Arka should undo it: `sudo rmdir /sys/fs/resctrl/flashexp && sudo umount /sys/fs/resctrl`.
- Git push needs a remote: create an empty repo on GitHub and add `~/.ssh/id_ed25519.pub` to GitHub (Settings, SSH keys), then `git remote add origin <url> && git push -u origin main`.
- RAM type and speed unknown (optional, for the report): `sudo dmidecode -t memory`.

## Decisions made
- flash.c computes the exp of a tile row in its own loop (before P V) so the fast build can vectorise it. Same math, same results.
- E7 added (2026-11-22): fast arithmetic build `attn_fast`, 1 to 8 threads. E1 to E6 stay exactly as in the proposal with `attn`.
- Build flag `-Wa,-mbranches-within-32B-boundaries` added for all variants, to remove the JCC erratum code placement artifact.
- Official measurements need a quiet machine: close VS Code (its `cpptools` process loads the shared L3). run.py should check the load average before measuring.
- perf event list for all experiments: `cycles, instructions, L1-dcache-load-misses, l2_rqsts.miss, l2_rqsts.demand_data_rd_miss, LLC-load-misses, longest_lat_cache.miss` (all with `:u`). Keeps the proposal's events and adds L2 and prefetch inclusive L3 misses.
- perf is the main tool; cachegrind becomes an optional cross check (no prefetcher).
- `attn --dump` writes the exact Q, K, V, O to a file so Python checks C on the same inputs (no need to copy the C random generator into Python).
- Known issue for Phase 4: `perf stat` counts the whole process, including filling Q, K, V. That is tiny for large N but matters for small N (E6). Handle it in run.py (for example by subtracting a run that skips attention).
- Python environment via `uv` in a project venv (neither miniconda Python 3.14 nor /usr/bin/python3 3.8 has numpy).
- Simulator flash tile rule: the paper's rule with Br and Bc swapped, because our loop order is swapped (paper Algorithm 1 has K/V blocks outside; flash.c and FlashAttention-2 have Q blocks outside). Bc = min(d, M / 4d), Br = the rest of fast memory. In our order K and V are reread once per Q block, so a big Br is what saves traffic. Same Theta(N^2 d^2 / M).
- Simulator naive = no reuse across rows (K and V streamed again for every row of Q). A real cache gives naive some reuse for free when K fits, so the simulator's naive is the worst case; blocked is the paper's "standard attention".
- Minimal layout: one binary `attn` (naive / blocked / flash chosen on the command line), one pytest file, one benchmark script, one plot script. The simulator's NumPy flash doubles as the reference for debugging online softmax.

## Results so far
- Naive accuracy: max abs error 8.9e-8 (N=4), 1.1e-7 (N=16), 9.1e-8 (N=128), 9.7e-8 (N=1024) vs float64 NumPy.
- E1 (proposal sizes): blocked error is exactly 0 for N = 128, 512, 2048 (it does the same float operations in the same order as naive). Flash: 1.2e-7, 1.2e-7, 1.6e-7. All below 1e-5.
- First counters, N = 4096, d = 64, tiles 32, single runs on core 2:

  | | naive | blocked | flash |
  |---|---|---|---|
  | cycles | 5.34 G | 5.36 G | 6.42 G |
  | instructions | 17.42 G | 17.46 G | 17.50 G |
  | L1-dcache-load-misses | 137.3 M | 8.0 M | 9.2 M |
  | l2_rqsts.miss | 179.7 M | 9.9 M | 6.0 M |
  | LLC-load-misses (demand) | 36 K | 85 K | 2.9 K |
  | longest_lat_cache.miss (all L3 misses, ~DRAM lines) | 3.37 M | 3.71 M | 0.21 M |

  (Measured before the JCC fix and on a quiet machine. Cycles after the fix: naive 5.39 G, blocked 5.40 G, flash 5.44 G.)

  Reading: blocking cuts L1/L2 misses about 17x but not DRAM traffic (blocked still writes and rereads the 64 MiB N x N matrix: about 3 x 1 M lines, which matches 3.4 M). Flash also cuts DRAM traffic 16x. But runtime does not improve: all three run the same number of instructions, and the scalar `-O2` code is limited by arithmetic, not memory (the prefetcher hides naive's DRAM latency). The lower flash IPC was the JCC erratum, now fixed.
- E7 (`attn_fast`, N = 8192, median of 5, after the vector exp fix, not yet official):

  | threads | naive | blocked | flash | flash vs naive | flash vs blocked |
  |---|---|---|---|---|---|
  | 1 | 0.842 s | 0.631 s | 0.638 s | 1.32x | 0.99x |
  | 2 | 0.429 s | 0.326 s | 0.320 s | 1.34x | 1.02x |
  | 4 | 0.253 s | 0.182 s | 0.167 s | 1.51x | 1.09x |
  | 8 | 0.154 s | 0.111 s | 0.086 s | 1.80x | 1.29x |

  Stall breakdown at 8 threads (before the exp fix): naive stalled 21.8% of cycles beyond L2 and 9.6% on DRAM; blocked 15.3% and 14.0%; flash 0.1% and 0.0%.
  Reading: with 1 thread, flash = blocked, so the gain over naive is plain cache blocking. As cores are added, flash pulls ahead of blocked too, because only flash avoids writing and rereading the N x N matrix through the shared DRAM.
- E7 on Arka's machine (i9-10900X, 10 cores / 20 threads, quad channel DDR4; `attn_fast`, N = 8192, median of 5; threads on separate physical cores up to 10, hyperthreads at 20). DRAM read bandwidth: 15.2 GB/s (1 thread), 80.7 GB/s (10 threads), 52.5 GB/s (20 threads).

  | threads | naive | blocked | flash | flash vs naive | flash vs blocked |
  |---|---|---|---|---|---|
  | 1 | 1.505 s | 0.851 s | 0.781 s | 1.93x | 1.09x |
  | 2 | 0.819 s | 0.456 s | 0.403 s | 2.03x | 1.13x |
  | 4 | 0.390 s | 0.228 s | 0.196 s | 1.99x | 1.16x |
  | 8 | 0.216 s | 0.192 s | 0.170 s | 1.27x | 1.13x |
  | 10 | 0.211 s | 0.154 s | 0.134 s | 1.58x | 1.15x |
  | 20 | 0.195 s | 0.155 s | 0.108 s | 1.81x | 1.44x |

  Reading: (1) flash already wins 1.93x on one core there, probably because memory latency is higher on that chip's mesh design and one core gets less bandwidth (15 vs 23 GB/s). (2) Naive stops scaling after about 8 threads; flash keeps scaling. This is not DRAM bandwidth saturation (naive uses at most about 12 GB/s of 80 GB/s, measured with MBM) but waiting on L3 traffic and DRAM latency. (3) The fusion part (flash vs blocked) grows to 1.44x at 20 threads, the largest seen so far.
- E7 official grid, our machine (`results/e7_cvigdesktop1.csv`, figure `results/fig_e7.pdf`), flash vs blocked / flash vs naive:

  | threads | d = 16 | d = 32 | d = 64 | d = 128 |
  |---|---|---|---|---|
  | 1 | 1.20x / 1.32x | 1.11x / 1.33x | 0.99x / 1.38x | 0.95x / 1.39x |
  | 2 | 1.24x / 1.35x | 1.15x / 1.37x | 1.02x / 1.40x | 0.97x / 1.41x |
  | 4 | 1.37x / 1.47x | 1.26x / 1.44x | 1.10x / 1.44x | 1.02x / 1.43x |
  | 8 | 1.78x / 1.89x | 1.57x / 1.82x | 1.30x / 1.80x | 1.14x / 1.77x |
- E5 simulator (`results/e5.csv`, `results/fig_e5.pdf`). Base point d = 64, M = 65536 floats (= our 256 KiB L2); d and M sweeps at N = 8192. Log-log slope of traffic, all points / last 3 points:

  | vary | naive | blocked (standard) | flash | paper: standard / flash |
  |---|---|---|---|---|
  | N (256 to 8192) | 2.00 / 2.00 | 1.96 / 1.99 | 1.77 / 1.93 | 2 / 2 |
  | d (16 to 256) | 0.96 / 0.98 | 0.26 / 0.47 | 2.12 / 2.18 | 0 / 2 |
  | M (8K to 256K) | 0.00 / 0.00 | -0.13 / -0.06 | -1.12 / -0.93 | 0 / -1 |

  At N = 8192, d = 64, M = L2: naive 8.86e9 floats, blocked 3.14e8, flash 3.04e7 (10x less than blocked, 290x less than naive). Flash's count is exactly 2Nd + 2Nd ceil(N/Br). Blocked's d slope rises at large d because its matrix product traffic (about 2N^2 d / B with B near sqrt(M)) stops being small once d^2 approaches M; the paper's Theta(Nd + N^2) assumes it is small. At d = 256 (d^2 = M) flash and blocked move about the same (6.2e8 vs 6.0e8).
- Hypotheses (proposal) after Phase 4: E1 confirmed. E2 split: misses confirmed, runtime refuted at `-O2`. E3 split: misses line up with L1 and L2, runtime barely moves. E4 confirmed. E5 confirmed. E6 confirmed. (E7, our addition: flash wins once arithmetic is fast.)
- E2 (`results/e2.csv`, `fig_e2`), `attn -O2`, core 2, median of 5. Time per score element is flat at about 66 ns for every variant and N; flash is only 1.7 to 1.9% faster. L1 misses: naive 15.2x more than flash at every N (blocking alone fixes this; blocked about equals flash). Lines from DRAM (`longest_lat_cache.miss`): all small while the N x N matrix fits in the 12 MiB L3 (N <= 1024), then naive and blocked jump about 30x at N = 2048 (16 MiB). At N = 8192: naive 1.33e7, blocked 1.55e7, flash 3.4e5 (40x and 46x fewer). Reading: flash removes nearly all DRAM traffic, but at `-O2` on one core arithmetic is the bottleneck, so runtime does not change.
- E3 (`fig_e3`), flash, N = 4096, Br = Bc = 8 to 256:

  | tile | working set | runtime | L1 misses | L2 misses |
  |---|---|---|---|---|
  | 8 | 8 KiB | 1.148 s | 1.69e7 | 2.24e7 |
  | 16 | 17 KiB | 1.111 s | 8.65e6 | 1.13e7 |
  | 32 | 36 KiB | 1.095 s | 9.02e6 | 5.89e6 |
  | 64 | 80 KiB | 1.085 s | 6.51e6 | 3.04e6 |
  | 128 | 193 KiB | 1.084 s | 5.10e7 | 3.36e6 |
  | 256 | 514 KiB | 1.079 s | 1.37e8 | 9.29e6 (4.6e6 in the first run) |

  Reading: L1 misses are lowest up to tile 64 and jump 8x at 128: that is where the K and V blocks alone (2 x Bc x 64 x 4 bytes = 64 KiB) no longer fit in the 32 KiB L1, and they are what every Q row in the block rereads. L2 misses fall as tiles grow (K and V are reread once per Q block, so fewer Q blocks = less traffic, as in the simulator) and rise again at 256, where the whole working set (514 KiB) outgrows the 256 KiB L2. Best for misses: 64. Runtime only moves 6% (bigger tiles = less loop overhead), again because arithmetic dominates.
- E4 (`fig_e4`): peak resident memory at N = 8192: naive 265.6 MiB, blocked 265.6 MiB, flash 9.7 MiB (27x less). Predicted from the arrays: 264 MiB and 8 MiB; the remaining about 1.7 MiB is the program and libc. Naive and blocked grow as N^2, flash as N.
- E6 (`fig_e6`), N = 16 to 256, time per call with warm caches (`--repeat`): flash is 1 to 4% slower than naive, blocked 1% slower. Everything fits in L1/L2 there, so tiling only adds loop overhead (worst at N = 16, where one 32 x 32 tile is bigger than the problem).
- Time for the math vs time to move naive's data (N = 4096, about 215 MB of DRAM traffic, 4.3 GFLOP):

  | Setup | math (measured) | data at measured bandwidth | flash speedup |
  |---|---|---|---|
  | `-O2`, 1 core | 1123 ms | about 9 ms | none |
  | `-O3 -march=native -ffast-math`, 1 core | 202 ms | about 9 ms | none |
  | same, 8 cores (OpenMP) | 39 ms | about 7 ms | 1.32x |
  | A100 GPU (spec sheet, fp16) | about 14 us | about 80 us | 2 to 4x in the paper |

- Why flash is still not faster (N = 4096): naive is stalled on memory for only 5% of its cycles (`cycle_activity.stalls_mem_any` 0.29 G of 5.39 G) and on DRAM for 0.2% (`stalls_l3_miss` 0.010 G). Naive moves about 3.4 M lines x 64 B = 215 MB in 1.1 s, about 0.2 GB/s, a small fraction of what DDR4 can deliver. Each N x N element costs 2d = 128 multiply-adds but only 12 bytes of traffic, and the scalar arithmetic is slow, so arithmetic is the bottleneck. Flash removes traffic that was not slowing naive down.
- First naive timings (single runs, core 2, not yet the official median of 5): N=512 0.018 s, 1024 0.072 s, 2048 0.279 s, 4096 1.12 s. Roughly 4x per doubling of N, as expected for N^2 work.

## Next steps
1. User reads the Word report and sends corrections.
2. Decide what to do with the out of date LaTeX version (`report/report.tex`, `report.pdf`): update or delete.
3. Optional: rerun the second machine when it is idle (its small N points are noisy).
- 2026-11-23: User: only a video presentation, no report. Added implementation slides (deck now 26): What We Built (code map, data layout, a real `./attn_fast flash 8192 256 64 --check` output line), Naive Attention in C (condensed code, the two kinds of waste), Flash in C: What Stays in Cache (working set for 256x64, d = 64: 226 KiB < 256 KiB L2; K, V read N/Br = 32 times at 8K vs 8192 in naive), Flash in C: The Loop (condensed code, steps a to f), Choosing the Tiles (sweep table, both machines; small N caveat), Making It Fast: Vectors and Threads (two builds, PARALLEL_FOR macro, the JCC erratum pitfall), Testing, The Memory Simulator, Setup with the measurement method. Outline item updated.
- 2026-11-23: Simulator removed from the slides at the user's request (deck now 24): dropped "The Memory Simulator" and "The Theory Holds" slides, the memsim line in the code table, the simulator tests box (replaced by how --check works), and the simulator from the outline and summary. Test count on slides is now 32 (the C tests; the 21 simulator tests are left out). The simulator code stays in the repo.
- 2026-11-23: Cleanup at the user's request. Deleted `sim/memsim.py` (and its 21 tests, E5 in run.py and plot.py, results/e5.csv, slide_theory), blocked attention (`src/blocked.c`, its CLI option, tests, and its timing in run.py speedup and E7; plot.py figures now show naive and flash only), the proposal docx and the slide template PDF. Report files kept (report.tex, report.pdf, report.docx and their figures, including fig_e5; report.tex is stale). Old CSVs keep their blocked rows and columns; the plots ignore them. `make attn attn_fast` builds with no warnings; `make test`: 23 passed. Slides updated: 23 tests, 13 flash vs naive cases.
