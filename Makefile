# Same flags for every variant. No -ffast-math (it would break exact comparisons).
# -Wa,-mbranches-within-32B-boundaries: keeps jumps from crossing 32 byte code
# boundaries. Skylake family CPUs (ours) with the "JCC erratum" microcode fix run such
# loops from the slow legacy decoder, which made flash 20% slower purely by code
# placement (see status.md, 2026-11-22). Changes no arithmetic; same for all variants.
CC     = gcc
CFLAGS = -O2 -std=c11 -Wall -Wextra -Wa,-mbranches-within-32B-boundaries
PY     = .venv/bin/python

# E7 only: fast arithmetic build. SIMD (AVX2/FMA), -ffast-math so dot products
# vectorise, OpenMP for multiple cores (threads set with OMP_NUM_THREADS).
# -ldl is needed because the linuxbrew linker does not pull it in for libgomp.
FAST_CFLAGS = -O3 -march=native -ffast-math -fopenmp -std=c11 -Wall -Wextra \
              -Wa,-mbranches-within-32B-boundaries

all: attn attn_fast

attn: src/*.c src/common.h
	$(CC) $(CFLAGS) -o $@ src/*.c -lm

attn_fast: src/*.c src/common.h
	$(CC) $(FAST_CFLAGS) -o $@ src/*.c -lm -ldl

test: attn attn_fast
	$(PY) -m pytest -q tests

# Reruns E2 to E6 and regenerates every figure (needs a quiet machine and perf).
bench: attn
	$(PY) bench/run.py all
	$(PY) bench/plot.py all

# The report (needs tectonic: brew install tectonic). Figures come from results/.
report: report/report.pdf
report/report.pdf: report/report.tex results/*.pdf report/figures/*.pdf
	cd report && tectonic -X compile report.tex

# The slides (Beamer, style of report/FlashAttention_simple.pdf). Figures: bench/plot.py slides.
slides: report/slides.pdf
report/slides.pdf: report/slides.tex results/slide_*.pdf
	cd report && tectonic -X compile slides.tex

clean:
	rm -f attn attn_fast

.PHONY: all test bench report slides clean
