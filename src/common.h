/* Shared helpers and the attention function prototypes.
 *
 * All matrices are row major float arrays:
 *   Q, K, V, O have N rows and d columns, element (i, k) is at X[i*d + k].
 */
#ifndef COMMON_H
#define COMMON_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* ---- the attention variants (one per .c file) ---- */
void attn_naive(const float *Q, const float *K, const float *V, float *O, int N, int d);
void attn_blocked(const float *Q, const float *K, const float *V, float *O, int N, int d, int B);
void attn_flash(const float *Q, const float *K, const float *V, float *O, int N, int d,
                int Br, int Bc);

/* ---- E7 only: multi-core loops ----
 * PARALLEL_FOR splits the next loop across threads when built with -fopenmp
 * (make attn_fast). In the normal build it expands to nothing, so the code is
 * exactly the single core version. Only used on loops whose iterations write
 * separate rows, so threads never touch the same data. */
#ifdef _OPENMP
#define PARALLEL_FOR _Pragma("omp parallel for schedule(static)")
#else
#define PARALLEL_FOR
#endif

/* ---- helpers ---- */

/* Allocate n floats, aligned to a 64 byte cache line. Exits on failure. */
static inline float *alloc_floats(size_t n)
{
    size_t bytes = n * sizeof(float);
    bytes = (bytes + 63) / 64 * 64;          /* aligned_alloc needs a multiple of 64 */
    float *p = aligned_alloc(64, bytes);
    if (!p) {
        fprintf(stderr, "out of memory (%zu bytes)\n", bytes);
        exit(1);
    }
    return p;
}

/* Fill x with uniform random values in [-1, 1).
 * xorshift64 generator: tiny, fast, and identical on every run for the same seed. */
static inline void fill_random(float *x, size_t n, uint64_t *state)
{
    for (size_t i = 0; i < n; i++) {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        /* top 24 bits -> [0, 1) exactly representable in float, then -> [-1, 1) */
        x[i] = (float)((double)(*state >> 40) / 16777216.0 * 2.0 - 1.0);
    }
}

/* Largest absolute difference between two arrays. */
static inline float max_abs_err(const float *a, const float *b, size_t n)
{
    float m = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float e = a[i] > b[i] ? a[i] - b[i] : b[i] - a[i];
        if (e > m) m = e;
    }
    return m;
}

#endif
