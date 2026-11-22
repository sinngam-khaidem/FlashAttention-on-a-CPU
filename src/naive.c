/* Naive (standard) attention: the baseline and the correctness reference.
 *
 *   S = Q K^T / sqrt(d)      full N x N score matrix, stored in memory
 *   P = softmax(S)           row by row, computed in place (S becomes P)
 *   O = P V
 *
 * The N x N matrix is the whole problem: it is written once and read back twice,
 * so memory traffic grows with N^2. At N = 8192 it is 256 MiB.
 */
#include <math.h>
#include "common.h"

void attn_naive(const float *Q, const float *K, const float *V, float *O, int N, int d)
{
    float *S = alloc_floats((size_t)N * N);
    const float scale = 1.0f / sqrtf((float)d);

    /* 1. Scores: S[i][j] = (row i of Q) . (row j of K) * scale.
     *    Both rows are read left to right, which is cache friendly. */
    PARALLEL_FOR
    for (int i = 0; i < N; i++) {
        const float *q = Q + (size_t)i * d;
        for (int j = 0; j < N; j++) {
            const float *k = K + (size_t)j * d;
            float acc = 0.0f;
            for (int c = 0; c < d; c++)
                acc += q[c] * k[c];
            S[(size_t)i * N + j] = acc * scale;
        }
    }

    /* 2. Softmax of each row. Subtracting the row max first keeps expf() from
     *    overflowing; it does not change the result because it cancels out. */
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

    /* 3. Output: O[i] = sum over j of P[i][j] * (row j of V).
     *    Loop order i, j, c reads V row by row (cache friendly). */
    PARALLEL_FOR
    for (int i = 0; i < N; i++) {
        float *o = O + (size_t)i * d;
        const float *p = S + (size_t)i * N;
        for (int c = 0; c < d; c++)
            o[c] = 0.0f;
        for (int j = 0; j < N; j++) {
            const float pj = p[j];
            const float *v = V + (size_t)j * d;
            for (int c = 0; c < d; c++)
                o[c] += pj * v[c];
        }
    }

    free(S);
}
