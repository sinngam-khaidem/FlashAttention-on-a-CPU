"""Correctness tests. Run with:  make test

Phase 1: the C naive attention matches a NumPy reference (computed in float64).
Phase 2 (E1): blocked and flash match naive within 1e-5.
E7: the fast build (SIMD + -ffast-math + OpenMP, 8 threads) passes the same checks.
"""
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
ATTN = ROOT / "attn"
ATTN_FAST = ROOT / "attn_fast"
TOL = 1e-5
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
