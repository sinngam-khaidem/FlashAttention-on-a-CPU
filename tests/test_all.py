"""Correctness tests. Run with:  make test

Phase 1: the C naive attention matches a NumPy reference (computed in float64).
Phase 2 (E1): blocked and flash match naive within 1e-5.
E7: the fast build (SIMD + -ffast-math + OpenMP, 8 threads) passes the same checks.
Phase 3 (E5): the memory simulator never holds more than M floats, gives the right
answer, counts exactly the traffic we derive by hand, and its slopes match the paper.
"""
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
ATTN = ROOT / "attn"
ATTN_FAST = ROOT / "attn_fast"
TOL = 1e-5
sys.path.insert(0, str(ROOT / "sim"))
import memsim  # noqa: E402
FAST_ENV = {**os.environ, "OMP_NUM_THREADS": "8"}


def run_attn(tmp_path, variant, N, *args, binary=ATTN):
    """Run ./attn with --dump and return Q, K, V, O exactly as C used them."""
    out = tmp_path / "dump.bin"
    cmd = [str(binary), variant, str(N), *map(str, args), "--dump", str(out)]
    subprocess.run(cmd, check=True, capture_output=True, env=FAST_ENV)
    n, d = np.fromfile(out, dtype=np.int32, count=2)
    data = np.fromfile(out, dtype=np.float32, offset=8)
    Q, K, V, O = data.reshape(4, n, d)
    return Q, K, V, O


def reference(Q, K, V):
    """Textbook attention in float64: softmax(Q K^T / sqrt(d)) V."""
    Q, K, V = (x.astype(np.float64) for x in (Q, K, V))
    S = Q @ K.T / np.sqrt(Q.shape[1])
    S -= S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(axis=1, keepdims=True)
    return P @ V


@pytest.mark.parametrize("N", [4, 16, 128])
def test_naive_matches_numpy(tmp_path, N):
    Q, K, V, O = run_attn(tmp_path, "naive", N)
    err = np.abs(O - reference(Q, K, V)).max()
    assert err < TOL, f"N={N}: max abs error {err:.2e}"


def test_naive_single_token(tmp_path):
    """Hand check: with one token, softmax of one score is 1, so O must equal V."""
    Q, K, V, O = run_attn(tmp_path, "naive", 1)
    assert np.array_equal(O, V)


# ---- E1: every variant matches naive (via ./attn --check) --------------------------

def check_err(variant, N, *args, binary=ATTN):
    """Run ./attn VARIANT N ARGS --check and return the reported max abs error."""
    cmd = [str(binary), variant, str(N), *map(str, args), "--check"]
    line = subprocess.run(cmd, check=True, capture_output=True, text=True,
                          env=FAST_ENV).stdout.strip()
    return float(line.split(",")[-1])


E1_CASES = [
    # the proposal's sizes, default tiles
    ("blocked", 128, 32), ("blocked", 512, 32), ("blocked", 2048, 32),
    ("flash", 128, 32, 32), ("flash", 512, 32, 32), ("flash", 2048, 32, 32),
    # tile sizes from the E3 sweep range, square and non square
    ("blocked", 512, 8), ("blocked", 512, 256),
    ("flash", 512, 8, 8), ("flash", 512, 16, 64), ("flash", 512, 64, 16),
    ("flash", 512, 256, 256),
    # N not divisible by the tile size: the last block is smaller
    ("blocked", 100, 32), ("blocked", 100, 7),
    ("flash", 100, 32, 32), ("flash", 100, 7, 13),
    # tile larger than N, and a single token
    ("flash", 20, 64, 64), ("flash", 1, 32, 32),
    # a different head dimension
    ("flash", 256, 32, 32, "--d", 32), ("blocked", 256, 32, "--d", 128),
]


@pytest.mark.parametrize("case", E1_CASES, ids=lambda c: "-".join(map(str, c)))
def test_e1_matches_naive(case):
    variant, N, *args = case
    err = check_err(variant, N, *args)
    assert err < TOL, f"{case}: max abs error {err:.2e}"


def test_flash_matches_numpy(tmp_path):
    """Flash checked directly against float64 NumPy too, not only against naive."""
    Q, K, V, O = run_attn(tmp_path, "flash", 300, 32, 48)
    assert np.abs(O - reference(Q, K, V)).max() < TOL


# ---- E7: the fast build must be just as correct ------------------------------------

@pytest.mark.parametrize("variant", ["naive", "blocked", "flash"])
def test_fast_matches_numpy(tmp_path, variant):
    Q, K, V, O = run_attn(tmp_path, variant, 300, binary=ATTN_FAST)
    assert np.abs(O - reference(Q, K, V)).max() < TOL


@pytest.mark.parametrize("case", [("blocked", 2048, 32), ("flash", 2048, 32, 32),
                                  ("flash", 100, 7, 13), ("flash", 1, 32, 32)],
                         ids=lambda c: "-".join(map(str, c)))
def test_fast_e1_matches_naive(case):
    variant, N, *args = case
    assert check_err(variant, N, *args, binary=ATTN_FAST) < TOL


# ---- Phase 3 / E5: memory simulator -------------------------------------------------

def rand_qkv(N, d, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.uniform(-1, 1, (N, d)).astype(np.float32) for _ in range(3)]


# (N, d, M): tiny, N not divisible by tiles, rows that do not fit (3 pass softmax)
SIM_CASES = [(1, 8, 512), (37, 8, 512), (128, 16, 2048), (300, 32, 8192), (200, 16, 150)]


@pytest.mark.parametrize("variant", list(memsim.ALGORITHMS))
@pytest.mark.parametrize("case", SIM_CASES, ids=lambda c: "-".join(map(str, c)))
def test_sim_correct_and_within_M(variant, case):
    N, d, M = case
    Q, K, V = rand_qkv(N, d)
    O, mem = memsim.simulate(variant, Q, K, V, M)
    assert np.abs(O - reference(Q, K, V)).max() < TOL
    assert mem.peak <= M
    assert mem.used == 0, "every buffer must be freed"


def test_sim_raises_when_tiles_too_big():
    Q, K, V = rand_qkv(64, 16)
    with pytest.raises(memsim.FastMemoryFull):
        memsim.simulate("flash", Q, K, V, 1024, Br=32, Bc=32)   # needs 2656 floats


@pytest.mark.parametrize("case", SIM_CASES[1:4], ids=lambda c: "-".join(map(str, c)))
def test_sim_traffic_matches_hand_count(case):
    """Counts derived by hand from the algorithms (rows fit in M, so softmax is 1+1)."""
    N, d, M = case
    Q, K, V = rand_qkv(N, d)
    Br, _ = memsim.flash_tiles(M, d, N)
    B = min(memsim.blocked_tile(M, d), N)
    expected = {
        # Q once, K and V once per Q block, O once
        "flash": (N * d + 2 * N * d * math.ceil(N / Br), N * d),
        # Q once + K per Q block; S read by softmax; P tiles + V per O block
        "blocked": (N * d + N * d * math.ceil(N / B) + N * N + N * N
                    + N * d * math.ceil(N / B), N * N + N * N + N * d),
        # Q once + K for every row; S; P + V for every row
        "naive": (N * d + N * N * d + N * N + N * N + N * N * d, N * N + N * N + N * d),
    }
    for v, (reads, writes) in expected.items():
        _, mem = memsim.simulate(v, Q, K, V, M)
        assert (mem.reads, mem.writes) == (reads, writes), v


def test_sim_matches_c(tmp_path):
    """Second correctness check (proposal): same Q, K, V as the C program, same O."""
    Q, K, V, O_c = run_attn(tmp_path, "flash", 200, 32, 32)
    O_sim, _ = memsim.simulate("flash", Q, K, V, 16384, Br=32, Bc=32)
    assert np.abs(O_sim - O_c).max() < TOL


def test_sim_slopes_match_paper():
    """Small version of E5: flash traffic ~ N^2 d^2 / M, standard flat in M."""
    def traffic(v, N, d, M):
        return memsim.simulate(v, *rand_qkv(N, d), M)[1].traffic
    Ns, ds, Ms = [512, 1024, 2048], [8, 16, 32], [4096, 8192, 16384]
    slope = memsim.loglog_slope
    assert abs(slope(Ns, [traffic("flash", n, 16, 4096) for n in Ns]) - 2) < 0.15
    # M >= 16 d^2 here: the bound describes M much larger than d^2 (see E5, d = 256)
    assert abs(slope(ds, [traffic("flash", 2048, d, 16384) for d in ds]) - 2) < 0.25
    assert abs(slope(Ms, [traffic("flash", 4096, 16, m) for m in Ms]) + 1) < 0.15
    assert abs(slope(Ms, [traffic("blocked", 4096, 16, m) for m in Ms])) < 0.15
