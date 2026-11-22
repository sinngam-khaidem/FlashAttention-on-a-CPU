"""Benchmark runner. One file for all experiments (E5, E7 so far; Phase 4 adds the rest).

  .venv/bin/python bench/run.py e5
  .venv/bin/python bench/run.py e7 [--n 8192] [--threads 1,2,4,8] [--ds 16,32,64,128]
                                   [--reps 5] [--force]

E5: the memory simulator (sim/memsim.py). Sweeps N, d and M one at a time, counts the
floats each algorithm moves between slow and fast memory, fits log-log slopes.
Writes results/e5.csv. Exact counts, so one run is enough (no timing, no noise).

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
sys.path.insert(0, str(ROOT / "sim"))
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


# E5 sweeps: one thing varies, the others stay at the base point.
# Base: d = 64 (the proposal's default), M = 65536 floats = 256 KiB = our L2.
# The d and M sweeps use N = 8192 so that ceil(N / Br) is not dominated by rounding.
E5_SWEEPS = {
    "N": [dict(N=n, d=64, M=65536) for n in (256, 512, 1024, 2048, 4096, 8192)],
    "d": [dict(N=8192, d=d, M=65536) for d in (16, 32, 64, 128, 256)],
    "M": [dict(N=8192, d=64, M=m) for m in (8192, 16384, 32768, 65536, 131072, 262144)],
}
E5_EXPECTED = {   # paper: flash Theta(N^2 d^2 / M), standard Theta(N d + N^2)
    "flash": {"N": 2, "d": 2, "M": -1},
    "blocked": {"N": 2, "d": 0, "M": 0},
}


def e5_slopes(rows):
    """{(sweep, variant): (slope over all points, slope over the last 3 points)}"""
    out = {}
    import memsim
    for sweep in E5_SWEEPS:
        for v in memsim.ALGORITHMS:
            sel = [r for r in rows if r["sweep"] == sweep and r["variant"] == v]
            xs = [int(r[sweep]) for r in sel]
            ys = [int(r["traffic"]) for r in sel]
            out[sweep, v] = (memsim.loglog_slope(xs, ys), memsim.loglog_slope(xs[-3:], ys[-3:]))
    return out


def e5(a):
    import numpy as np
    import memsim
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "e5.csv"
    rows = []
    for sweep, points in E5_SWEEPS.items():
        for pt in points:
            N, d, M = pt["N"], pt["d"], pt["M"]
            rng = np.random.default_rng(N * 1000 + d)
            Q, K, V = (rng.uniform(-1, 1, (N, d)).astype(np.float32) for _ in range(3))
            R = memsim.reference(Q, K, V)
            for v in memsim.ALGORITHMS:
                t0 = time.time()
                O, mem = memsim.simulate(v, Q, K, V, M)
                err = float(np.abs(O - R).max())
                if err >= TOL or mem.peak > M:     # correctness before any number counts
                    sys.exit(f"E5 check FAILED: {v} {pt} error {err:.2e} peak {mem.peak}")
                if v == "flash":
                    br, bc = memsim.flash_tiles(M, d, N)
                elif v == "blocked":
                    br = bc = min(memsim.blocked_tile(M, d), N)
                else:
                    br = bc = 0
                rows.append(dict(sweep=sweep, N=N, d=d, M=M, variant=v, Br=br, Bc=bc,
                                 reads=mem.reads, writes=mem.writes, traffic=mem.traffic,
                                 peak=mem.peak, max_err=f"{err:.2e}"))
                print(f"{sweep}: N={N:5d} d={d:3d} M={M:6d} {v:8s} "
                      f"traffic={mem.traffic:.3e} peak={mem.peak}  ({time.time() - t0:.1f} s)")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)
    print("log-log slope of traffic vs the swept quantity (all points / last 3 points):")
    for (sweep, v), (s_all, s_end) in e5_slopes(rows).items():
        exp = E5_EXPECTED.get(v, {}).get(sweep)
        print(f"  {sweep}  {v:8s} {s_all:6.2f} / {s_end:5.2f}"
              + (f"   paper: {exp}" if exp is not None else ""))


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
    sub.add_parser("e5", help="memory simulator: traffic vs N, d, M")
    p7 = sub.add_parser("e7", help="fast build: threads x head dimension")
    p7.add_argument("--n", type=int, default=8192)
    p7.add_argument("--threads", default="1,2,4,8")
    p7.add_argument("--ds", default="16,32,64,128")
    p7.add_argument("--reps", type=int, default=5)
    p7.add_argument("--force", action="store_true", help="run even if the machine is busy")
    a = p.parse_args()
    {"e5": e5, "e7": e7}[a.exp](a)


if __name__ == "__main__":
    main()
