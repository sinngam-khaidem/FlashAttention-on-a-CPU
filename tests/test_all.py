"""Correctness tests. Run with:  make test

1. Naive attention in C gives the same output as NumPy.
2. Flash gives the same output as naive, for many sizes and tile shapes.
3. The fast build (attn_fast) is just as correct.

"Same output" means the largest difference is below 1e-5.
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
ENV = {**os.environ, "OMP_NUM_THREADS": "8"}


def run_and_dump(tmp_path, variant, N, *args, program=ATTN):
    """Run the C program and read back the Q, K, V it used and the O it computed."""
    out = tmp_path / "dump.bin"
    cmd = [str(program), variant, str(N), *map(str, args), "--dump", str(out)]
    subprocess.run(cmd, check=True, capture_output=True, env=ENV)
    n, d = np.fromfile(out, dtype=np.int32, count=2)
    Q, K, V, O = np.fromfile(out, dtype=np.float32, offset=8).reshape(4, n, d)
    return Q, K, V, O


def numpy_attention(Q, K, V):
    """Textbook attention in float64: softmax(Q K^T / sqrt(d)) V."""
    Q, K, V = (x.astype(np.float64) for x in (Q, K, V))
    S = Q @ K.T / np.sqrt(Q.shape[1])
    P = np.exp(S - S.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    return P @ V


def error_vs_naive(N, Br, Bc, *extra, program=ATTN):
    """Run flash with --check: the program also runs naive and prints the largest difference."""
    cmd = [str(program), "flash", str(N), str(Br), str(Bc), *map(str, extra), "--check"]
    line = subprocess.run(cmd, check=True, capture_output=True, text=True, env=ENV).stdout
    return float(line.strip().split(",")[-1])


# ---- 1. Naive vs NumPy -----------------------------------------------------------

@pytest.mark.parametrize("N", [4, 16, 128])
def test_naive_matches_numpy(tmp_path, N):
    Q, K, V, O = run_and_dump(tmp_path, "naive", N)
    assert np.abs(O - numpy_attention(Q, K, V)).max() < TOL


def test_naive_one_token(tmp_path):
    """With one token the softmax is just 1, so the output must equal V exactly."""
    _, _, V, O = run_and_dump(tmp_path, "naive", 1)
    assert np.array_equal(O, V)


# ---- 2. Flash vs naive -----------------------------------------------------------

FLASH_CASES = {
    # name: (N, Br, Bc, extra options)
    "N=128":                  (128, 32, 32),
    "N=512":                  (512, 32, 32),
    "N=2048":                 (2048, 32, 32),
    "tiny tiles 8x8":         (512, 8, 8),
    "tall tiles 16x64":       (512, 16, 64),
    "wide tiles 64x16":       (512, 64, 16),
    "big tiles 256x256":      (512, 256, 256),
    "N not a multiple of 32": (100, 32, 32),
    "odd tiles 7x13":         (100, 7, 13),
    "tile bigger than N":     (20, 64, 64),
    "one token":              (1, 32, 32),
    "head dim d=32":          (256, 32, 32, "--d", 32),
    "head dim d=128":         (256, 32, 32, "--d", 128),
}


@pytest.mark.parametrize("name", FLASH_CASES)
def test_flash_matches_naive(name):
    assert error_vs_naive(*FLASH_CASES[name]) < TOL


def test_flash_matches_numpy(tmp_path):
    """Flash checked against NumPy directly, not only against naive."""
    Q, K, V, O = run_and_dump(tmp_path, "flash", 300, 32, 48)
    assert np.abs(O - numpy_attention(Q, K, V)).max() < TOL


# ---- 3. The fast build -----------------------------------------------------------

@pytest.mark.parametrize("variant", ["naive", "flash"])
def test_fast_build_matches_numpy(tmp_path, variant):
    Q, K, V, O = run_and_dump(tmp_path, variant, 300, program=ATTN_FAST)
    assert np.abs(O - numpy_attention(Q, K, V)).max() < TOL


@pytest.mark.parametrize("name", ["N=2048", "odd tiles 7x13", "one token"])
def test_fast_build_flash_matches_naive(name):
    assert error_vs_naive(*FLASH_CASES[name], program=ATTN_FAST) < TOL
