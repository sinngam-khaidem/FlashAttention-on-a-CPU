/* attn: run one attention variant once and print one CSV line.
 *
 *   ./attn naive   N           [options]
 *   ./attn blocked N [B]       [options]   tile size B (default 32)
 *   ./attn flash   N [Br Bc]   [options]   tile sizes Br, Bc (default 32 32)
 *
 * options:
 *   --d D       head dimension (default 64)
 *   --seed S    random seed for Q, K, V (default 42)
 *   --check     also run naive and report the max absolute error (tests only,
 *               never while measuring: it doubles the work and the memory)
 *   --dump FILE write N, d, Q, K, V, O to FILE (raw int32 x2 then float32) for tests
 *   --repeat R  run the attention call R times and report the average time per call
 *               (E6: at small N one call takes microseconds, too short to time alone)
 *
 * Output: variant,N,d,Br,Bc,seconds,max_err
 *   Br, Bc are 0 for naive and B, B for blocked. max_err is empty without --check.
 *   "seconds" covers only the attention call(s), not setup or checking.
 */
#define _POSIX_C_SOURCE 199309L   /* for clock_gettime */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "common.h"

static double now_sec(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void usage(void)
{
    fprintf(stderr,
            "usage: attn naive   N          [--d D] [--seed S] [--repeat R] [--check] [--dump FILE]\n"
            "       attn blocked N [B]      [...same options]\n"
            "       attn flash   N [Br Bc]  [...same options]\n");
    exit(2);
}

static void dump(const char *path, const float *Q, const float *K, const float *V,
                 const float *O, int N, int d)
{
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    int32_t hdr[2] = { N, d };
    size_t n = (size_t)N * d;
    fwrite(hdr, sizeof hdr, 1, f);
    fwrite(Q, sizeof(float), n, f);
    fwrite(K, sizeof(float), n, f);
    fwrite(V, sizeof(float), n, f);
    fwrite(O, sizeof(float), n, f);
    fclose(f);
}

int main(int argc, char **argv)
{
    if (argc < 3) usage();
    const char *variant = argv[1];
    int N = atoi(argv[2]);
    int d = 64;
    uint64_t seed = 42;
    int check = 0, repeat = 1;
    const char *dump_path = NULL;
    int tiles[2], ntiles = 0;                 /* positional tile sizes after N */

    for (int a = 3; a < argc; a++) {
        if (!strcmp(argv[a], "--d") && a + 1 < argc)         d = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--seed") && a + 1 < argc) seed = strtoull(argv[++a], NULL, 10);
        else if (!strcmp(argv[a], "--repeat") && a + 1 < argc) repeat = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--check"))                check = 1;
        else if (!strcmp(argv[a], "--dump") && a + 1 < argc) dump_path = argv[++a];
        else if (argv[a][0] != '-' && ntiles < 2)            tiles[ntiles++] = atoi(argv[a]);
        else usage();
    }

    int Br = 0, Bc = 0;
    if (!strcmp(variant, "naive")) {
        if (ntiles != 0) usage();
    } else if (!strcmp(variant, "blocked")) {
        if (ntiles > 1) usage();
        Br = Bc = ntiles ? tiles[0] : 32;
    } else if (!strcmp(variant, "flash")) {
        if (ntiles == 1) usage();
        Br = ntiles ? tiles[0] : 32;
        Bc = ntiles ? tiles[1] : 32;
    } else {
        usage();
    }
    if (N <= 0 || d <= 0 || repeat <= 0 || (strcmp(variant, "naive") && (Br <= 0 || Bc <= 0))) usage();

    /* inputs: same seed -> same Q, K, V for every variant */
    size_t n = (size_t)N * d;
    float *Q = alloc_floats(n), *K = alloc_floats(n), *V = alloc_floats(n), *O = alloc_floats(n);
    uint64_t state = seed * 0x9E3779B97F4A7C15ull + 1;   /* never zero for xorshift */
    fill_random(Q, n, &state);
    fill_random(K, n, &state);
    fill_random(V, n, &state);

    double t0 = now_sec();
    for (int r = 0; r < repeat; r++) {
        if (!strcmp(variant, "naive"))        attn_naive(Q, K, V, O, N, d);
        else if (!strcmp(variant, "blocked")) attn_blocked(Q, K, V, O, N, d, Br);
        else                                  attn_flash(Q, K, V, O, N, d, Br, Bc);
    }
    double secs = (now_sec() - t0) / repeat;

    printf("%s,%d,%d,%d,%d,%.9f,", variant, N, d, Br, Bc, secs);
    if (check) {
        float *R = alloc_floats(n);
        attn_naive(Q, K, V, R, N, d);
        printf("%.3e", (double)max_abs_err(O, R, n));
        free(R);
    }
    printf("\n");

    if (dump_path) dump(dump_path, Q, K, V, O, N, d);
    free(Q); free(K); free(V); free(O);
    return 0;
}
