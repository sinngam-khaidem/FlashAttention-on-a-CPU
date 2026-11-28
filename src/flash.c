/* Flash Attention (Forward Pass)
 *
 * Working set per step (floats): Br*d (Q block) + 2*Bc*d (K, V blocks) + Br*d (O block) + Br*Bc (score tile) + 2*Br (m, l)
 */

#include <math.h>
#include "common.h"

static int min_int(int a, int b) { return a < b ? a : b; }

void attn_flash(const float *Q, const float *K, const float *V, float *O, int N, int d, int Br, int Bc)
{
    const float scale = 1.0f / sqrtf((float)d);

    PARALLEL_FOR
    for (int i0 = 0; i0 < N; i0 += Br) { // Q
        const int br = min_int(Br, N - i0);

        // Scratchpad for each Q block: one score tile + m and l.
        float *S = alloc_floats((size_t)Br * Bc);
        float *m = alloc_floats((size_t)Br);
        float *l = alloc_floats((size_t)Br);

        /* Start fresh for each Q block. m = -inf so the first rescale factor is exp(-inf) = 0.*/
        for (int r = 0; r < br; r++) {
            m[r] = -INFINITY;
            l[r] = 0.0f;

            float *o = O + (size_t)(i0 + r) * d;
            for (int c = 0; c < d; c++)
                o[c] = 0.0f;
        }

        for (int j0 = 0; j0 < N; j0 += Bc) { // K and V
            const int bc = min_int(Bc, N - j0);

            // Score tile: S[r][t] = (row i0+r of Q) . (row j0+t of K) * scale.
            for (int r = 0; r < br; r++) {
                const float *q = Q + (size_t)(i0 + r) * d;
                for (int t = 0; t < bc; t++) {
                    const float *k = K + (size_t)(j0 + t) * d;
                    float acc = 0.0f;
                    for (int c = 0; c < d; c++)
                        acc += q[c] * k[c];

                    S[(size_t)r * Bc + t] = acc * scale;
                }
            }

            // Online Softmax update, one Q row at a time.
            for (int r = 0; r < br; r++) {

                float *s = S + (size_t)r * Bc;
                float *o = O + (size_t)(i0 + r) * d;

                // find local max
                float m_new = m[r];
                for (int t = 0; t < bc; t++)
                    if (s[t] > m_new) m_new = s[t];

                const float alpha = expf(m[r] - m_new);
                for (int c = 0; c < d; c++)
                    o[c] *= alpha;

                float sum = 0.0f;
                for (int t = 0; t < bc; t++) {
                    s[t] = expf(s[t] - m_new);
                    sum += s[t];
                }

                for (int t = 0; t < bc; t++) {
                    const float p = s[t];
                    const float *v = V + (size_t)(j0 + t) * d;
                    
                    for (int c = 0; c < d; c++)
                        o[c] += p * v[c];
                }

                l[r] = alpha * l[r] + sum;
                m[r] = m_new;
            }
        }

        /* finish this Q block: divide by the final sum */
        for (int r = 0; r < br; r++) {
            const float inv = 1.0f / l[r];
            float *o = O + (size_t)(i0 + r) * d;
            for (int c = 0; c < d; c++)
                o[c] *= inv;
        }
        free(S);
        free(m);
        free(l);
    }
}
