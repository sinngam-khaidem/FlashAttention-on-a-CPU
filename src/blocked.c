/* Blocked attention: the same algorithm as naive, but both matrix products work
 * on B x B tiles so the data being reused stays in cache.
 *
 * It still stores the full N x N matrix. That is deliberate: comparing it with
 * naive shows the gain from ordinary cache blocking; comparing it with flash shows
 * the extra gain from never storing the N x N matrix (fusion + online softmax).
 *
 * The d dimension is not tiled: d = 64 floats is only 256 bytes per row, so whole
 * rows of Q, K, V already fit comfortably.
 */
#include <math.h>
#include "common.h"

static int min_int(int a, int b) { return a < b ? a : b; }

void attn_blocked(const float *Q, const float *K, const float *V, float *O, int N, int d, int B)
{
    float *S = alloc_floats((size_t)N * N);
    const float scale = 1.0f / sqrtf((float)d);

    /* 1. Scores, tile by tile. In naive, every row of Q streams through ALL of K
     *    (N/4 KiB at d = 64, too big for L1/L2 once N is large). Here a block of B
     *    rows of K is reused by B rows of Q while it is still in cache. */
    PARALLEL_FOR
    for (int i0 = 0; i0 < N; i0 += B) {
        int i1 = min_int(i0 + B, N);
        for (int j0 = 0; j0 < N; j0 += B) {
            int j1 = min_int(j0 + B, N);
            for (int i = i0; i < i1; i++) {
                const float *q = Q + (size_t)i * d;
                for (int j = j0; j < j1; j++) {
                    const float *k = K + (size_t)j * d;
                    float acc = 0.0f;
                    for (int c = 0; c < d; c++)
                        acc += q[c] * k[c];
                    S[(size_t)i * N + j] = acc * scale;
                }
            }
        }
    }

    /* 2. Softmax of each row: identical to naive (it is already one streaming pass). */
    PARALLEL_FOR
    for (int i = 0; i < N; i++) {
        float *row = S + (size_t)i * N;
        float m = -INFINITY;
        for (int j = 0; j < N; j++)
            if (row[j] > m) m = row[j];
        float sum = 0.0f;
        for (int j = 0; j < N; j++) {
            row[j] = expf(row[j] - m);
            sum += row[j];
        }
        const float inv = 1.0f / sum;
        for (int j = 0; j < N; j++)
            row[j] *= inv;
    }

    /* 3. O = P V, tile by tile. A block of B rows of V is reused by B rows of O. */
    for (size_t x = 0; x < (size_t)N * d; x++)
        O[x] = 0.0f;
    PARALLEL_FOR
    for (int i0 = 0; i0 < N; i0 += B) {
        int i1 = min_int(i0 + B, N);
        for (int j0 = 0; j0 < N; j0 += B) {
            int j1 = min_int(j0 + B, N);
            for (int i = i0; i < i1; i++) {
                float *o = O + (size_t)i * d;
                const float *p = S + (size_t)i * N;
                for (int j = j0; j < j1; j++) {
                    const float pj = p[j];
                    const float *v = V + (size_t)j * d;
                    for (int c = 0; c < d; c++)
                        o[c] += pj * v[c];
                }
            }
        }
    }

    free(S);
}
