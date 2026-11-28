# Flash Attention on a CPU

We rebuilt the forward pass of [Flash Attention](https://arxiv.org/abs/2205.14135) (Dao et al., 2022) in plain C and ran it on a CPU, to see how much faster it is than standard attention.

**Video presentation:** [watch on YouTube](https://www.youtube.com/watch?v=CqRKLG9Zl1w)  
**Slides for the video:** [report/slides.pdf](report/slides.pdf)

**Result:** Flash is about **2x faster** from N = 4K tokens, and up to **3.8x faster** at large N. At N = 128K, standard attention needs 64 GiB and cannot run on our main machine at all; Flash runs in 22 s using 134 MiB.

## The idea in one paragraph

Standard attention builds an N x N score matrix, writes it to slow memory (RAM), and reads it back several times. Flash Attention never stores that matrix. It works on small tiles that fit in the CPU cache and uses an "online softmax" (a running max and running sum per row) so each tile can be used once and thrown away. Same answer, much less data moved.

## Why a CPU?

A CPU has the same kind of memory hierarchy as a GPU: a little fast memory close to the cores (L1 and L2 caches, like GPU SRAM) and a lot of slow memory far away (DRAM, like GPU HBM). So the problem Flash Attention solves shows up on a CPU too.

![Memory hierarchy of the main machine (i7-9700K)](results/fig_cache_hierarchy.png)

*Memory hierarchy of our main machine, the i7-9700K: per-core L1 (32 KiB) and L2 (256 KiB), a shared 12 MiB L3, and 46 GiB of DRAM.*

## What we did

1. **Wrote naive and Flash attention in C** (`src/naive.c`, `src/flash.c`), and checked that they give the same output (largest difference about 1e-7).
2. **Chose the tile size** so the blocks fit in the caches (256 x 64 on the main machine).
3. **Counted cache misses** with hardware counters (`perf`): Flash fetches about 40x fewer cache lines from RAM.
4. **Made the arithmetic fast** (vector instructions, all cores), so the time spent moving data becomes visible. On one plain core, the slow arithmetic hides it and there is no speedup.
5. **Ran on two machines** with different cache sizes: Intel i7-9700K (8 cores, 12 MiB L3) and i9-10900X (10 cores, 19.25 MiB L3).

**Not done:** backward pass, multiple heads, GPU.

## Results

| N | Speedup on i7 | Speedup on i9 |
|---|---|---|
| 4K | 2.1x | 2.1x |
| 32K | 2.5x | 2.3x |
| 64K | **3.7x** | 2.8x |
| 128K | naive does not fit | **3.8x** |

The jump happens when K and V no longer fit in the L3 cache: at 64K on the i7 and at 128K on the i9.

## Quick start

```bash
make           # builds attn (plain, one core) and attn_fast (vectors, all cores)
make test      # 23 correctness tests

export OMP_NUM_THREADS=8 OMP_PROC_BIND=spread OMP_PLACES=cores
./attn_fast naive 8192            # about 0.16 s
./attn_fast flash 8192 256 64     # about 0.08 s
```

Each run prints one line: `variant,N,d,Br,Bc,seconds,max_error`. Add `--check` to compare Flash with naive.

## Files

```
src/naive.c       standard attention (stores the N x N matrix)
src/flash.c       Flash attention: tiles + online softmax
src/common.h      shared helpers, PARALLEL_FOR (threads)
src/main.c        command line, timing, --check
tests/            correctness tests (pytest)
bench/run.py      experiments, writes results/*.csv
bench/plot.py     figures from results/
results/          measured data and figures
report/           slides.pdf, the slides for the video
```

## Requirements

gcc, Python 3 with numpy, pytest and matplotlib (in `.venv`), and `perf` for the cache miss counts.
