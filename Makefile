# attn:      plain build, one core (for cache miss counts)
# attn_fast: vectors + all cores (for the speedup numbers)
# -Wa,-mbranches-within-32B-boundaries avoids the Intel JCC erratum slowdown.
CC          = gcc
CFLAGS      = -O2 -std=c11 -Wall -Wextra -Wa,-mbranches-within-32B-boundaries
FAST_CFLAGS = -O3 -march=native -ffast-math -fopenmp -std=c11 -Wall -Wextra \
              -Wa,-mbranches-within-32B-boundaries

all: attn attn_fast

attn: src/*.c src/common.h
	$(CC) $(CFLAGS) -o $@ src/*.c -lm

attn_fast: src/*.c src/common.h
	$(CC) $(FAST_CFLAGS) -o $@ src/*.c -lm -ldl

test: all
	.venv/bin/python -m pytest -q tests

slides:
	cd report && tectonic -X compile slides.tex

clean:
	rm -f attn attn_fast

.PHONY: all test slides clean
