"""Benchmark runner. One file for all experiments (E7 so far; Phase 4 adds the rest).

  .venv/bin/python bench/run.py e7 [--n 8192] [--threads 1,2,4,8] [--ds 16,32,64,128]
                                   [--reps 5] [--force]

E7: naive vs blocked vs flash with fast arithmetic (attn_fast), for every
(threads, d) pair. Writes results/e7_<hostname>.csv.

Rules (plan.md): correctness is checked before anything is timed; every number is the
median of --reps runs; refuses to run on a busy machine unless --force.
"""
import argparse
import csv
import os
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ATTN_FAST = ROOT / "attn_fast"
TILE = 32
VARIANTS = {"naive": [], "blocked": [TILE], "flash": [TILE, TILE]}
TOL = 1e-5


def physical_cores():
    """Number of distinct physical cores (hyperthreads not counted)."""
    cores, phys = set(), None
    with open("/proc/cpuinfo") as f:
        for line in f:
            if line.startswith("physical id"):
                phys = line.split(":")[1].strip()
            elif line.startswith("core id"):
                cores.add((phys, line.split(":")[1].strip()))
    return len(cores) or os.cpu_count()


def omp_env(threads, ncores):
    """One thread per physical core while possible, then hyperthreads."""
    return {**os.environ, "OMP_NUM_THREADS": str(threads), "OMP_PROC_BIND": "spread",
            "OMP_PLACES": "cores" if threads <= ncores else "threads"}


def busy_cores(window=1.0):
    """CPU cores' worth of work done by OTHER programs, measured over a short pause
    while we run nothing. (The load average would also count our own runs.)"""
    def snap():
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:]]
        return sum(v), v[3] + v[4]          # total, idle + iowait
    t0, i0 = snap()
    time.sleep(window)
    t1, i1 = snap()
    return (1 - (i1 - i0) / max(t1 - t0, 1)) * os.cpu_count()


def check_quiet(force, limit=0.5):
    busy = busy_cores()
    if busy > limit:
        msg = f"other programs are using {busy:.2f} cores (> {limit}): results would be noisy"
        if not force:
            sys.exit(msg + " (close other programs, or use --force)")
        print("WARNING:", msg)
    return busy


def run(binary, args, env):
    """Run once, return the CSV fields printed by attn."""
    out = subprocess.run([str(binary), *map(str, args)], check=True, capture_output=True,
                         text=True, env=env).stdout
    return out.strip().split(",")


def e7(a):
    subprocess.run(["make", "-s", "attn_fast"], cwd=ROOT, check=True)
    ncores = physical_cores()
    host = socket.gethostname()
    threads = [int(t) for t in a.threads.split(",")]
    ds = [int(d) for d in a.ds.split(",")]

    # correctness gate: every variant, every d, at the largest thread count
    env = omp_env(max(threads), ncores)
    for d in ds:
        for v, tiles in VARIANTS.items():
            err = float(run(ATTN_FAST, [v, 500, *tiles, "--d", d, "--check"], env)[6])
            if err >= TOL:
                sys.exit(f"correctness FAILED: {v} d={d} error {err:.2e}; nothing measured")
    print(f"correctness OK for d = {ds}; host {host}, {ncores} physical cores")

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"e7_{host}.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["host", "threads", "d", "N", "variant", "Br", "Bc", "median_s",
                    "reps", "busy_cores_before"])
        for t in threads:
            env = omp_env(t, ncores)
            for d in ds:
                busy = check_quiet(a.force)
                row = {}
                for v, tiles in VARIANTS.items():
                    times = [float(run(ATTN_FAST, [v, a.n, *tiles, "--d", d], env)[5])
                             for _ in range(a.reps)]
                    row[v] = statistics.median(times)
                    br, bc = (tiles + [0, 0])[:2] if v != "blocked" else (TILE, TILE)
                    w.writerow([host, t, d, a.n, v, br, bc, f"{row[v]:.6f}", a.reps,
                                f"{busy:.2f}"])
                f.flush()
                print(f"threads={t:2d} d={d:3d}  naive={row['naive']:.3f}s "
                      f"blocked={row['blocked']:.3f}s flash={row['flash']:.3f}s  "
                      f"flash vs naive={row['naive'] / row['flash']:.2f}x  "
                      f"flash vs blocked={row['blocked'] / row['flash']:.2f}x")
    print("wrote", path)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="exp", required=True)
    p7 = sub.add_parser("e7", help="fast build: threads x head dimension")
    p7.add_argument("--n", type=int, default=8192)
    p7.add_argument("--threads", default="1,2,4,8")
    p7.add_argument("--ds", default="16,32,64,128")
    p7.add_argument("--reps", type=int, default=5)
    p7.add_argument("--force", action="store_true", help="run even if the machine is busy")
    a = p.parse_args()
    {"e7": e7}[a.exp](a)


if __name__ == "__main__":
    main()
