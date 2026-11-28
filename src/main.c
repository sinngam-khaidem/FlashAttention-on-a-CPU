/* attn: run one attention variant and print one CSV line.
 *
 *   ./attn naive N            [options]
 *   ./attn flash N [Br Bc]    [options]     tile sizes, default 32 32
 *
 * options:
 *   --d D        head dimension (default 64)
 *   --check      also run naive and print the largest difference from it
 *                (for testing only: it doubles the work and the memory)
 *   --repeat R   run R times and report the average time (for very small N)
 *   --dump FILE  save N, d, Q, K, V, O to FILE (used by the tests)
 *
 * Output: variant,N,d,Br,Bc,seconds,max_error
 *   seconds = time of the attention call only. max_error is empty without --check.
 */
#define _POSIX_C_SOURCE 199309L   /* for clock_gettime */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "common.h"

static void usage(void)
{
    fprintf(stderr, "usage: attn naive N         [--d D] [--check] [--repeat R] [--dump FILE]\n"
                    "       attn flash N [Br Bc] [same options]\n");
    exit(2);
}

static double now_sec(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void dump(const char *path, int N, int d, float *Q, float *K, float *V, float *O)
{
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    int32_t header[2] = { N, d };
    size_t n = (size_t)N * d;
    fwrite(header, sizeof header, 1, f);
    fwrite(Q, sizeof(float), n, f);
    fwrite(K, sizeof(float), n, f);
    fwrite(V, sizeof(float), n, f);
    fwrite(O, sizeof(float), n, f);
    fclose(f);
}

int main(int argc, char **argv)
{
    /* 1. Read the command line */
    if (argc < 3) usage();
    const char *variant = argv[1];
    int is_flash = !strcmp(variant, "flash");
    if (!is_flash && strcmp(variant, "naive")) usage();
    int N = atoi(argv[2]);

    int d = 64, check = 0, repeat = 1;
    const char *dump_path = NULL;
    int tiles[2] = { 32, 32 }, ntiles = 0;

    for (int a = 3; a < argc; a++) {
        const char *arg = argv[a];
        int has_value = a + 1 < argc;
        if      (!strcmp(arg, "--d") && has_value)      d = atoi(argv[++a]);
        else if (!strcmp(arg, "--repeat") && has_value) repeat = atoi(argv[++a]);
        else if (!strcmp(arg, "--dump") && has_value)   dump_path = argv[++a];
        else if (!strcmp(arg, "--check"))               check = 1;
        else if (is_flash && arg[0] != '-' && ntiles < 2) tiles[ntiles++] = atoi(arg);
        else usage();
    }
    int Br = is_flash ? tiles[0] : 0;
    int Bc = is_flash ? tiles[1] : 0;
    if (ntiles == 1 || N <= 0 || d <= 0 || repeat <= 0 || (is_flash && (Br <= 0 || Bc <= 0)))
        usage();

    /* 2. Make the inputs: random values in [-1, 1), the same for every run */
    size_t n = (size_t)N * d;
    float *Q = alloc_floats(n), *K = alloc_floats(n), *V = alloc_floats(n), *O = alloc_floats(n);
    uint64_t state = 42 * 0x9E3779B97F4A7C15ull + 1;   /* fixed seed, never 0 */
    fill_random(Q, n, &state);
    fill_random(K, n, &state);
    fill_random(V, n, &state);

    /* 3. Time the attention call */
    double start = now_sec();
    for (int r = 0; r < repeat; r++) {
        if (is_flash) attn_flash(Q, K, V, O, N, d, Br, Bc);
        else          attn_naive(Q, K, V, O, N, d);
    }
    double seconds = (now_sec() - start) / repeat;
    printf("%s,%d,%d,%d,%d,%.9f,", variant, N, d, Br, Bc, seconds);

    /* 4. Optional: compare with naive on the same inputs */
    if (check) {
        float *ref = alloc_floats(n);
        attn_naive(Q, K, V, ref, N, d);
        printf("%.3e", (double)max_abs_err(O, ref, n));
        free(ref);
    }
    printf("\n");

    /* 5. Optional: save everything for the tests */
    if (dump_path) dump(dump_path, N, d, Q, K, V, O);

    free(Q); free(K); free(V); free(O);
    return 0;
}
