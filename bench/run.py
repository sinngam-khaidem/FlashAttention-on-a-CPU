"""Benchmark runner. One file for all experiments.

  .venv/bin/python bench/run.py all      E2, E3, E4, E5, E6 (what `make bench` runs)
  .venv/bin/python bench/run.py e2 | e3 | e4 | e6 [--reps 5] [--force]
  .venv/bin/python bench/run.py e5
  .venv/bin/python bench/run.py speedup [--busy-limit 0.5] [--rounds 7]   (main result)
  .venv/bin/python bench/run.py e7 [--n 8192] [--threads 1,2,4,8] [--ds 16,32,64,128]
                                   [--reps 5] [--force]

E2 to E6 use `attn` (the proposal's -O2 build), pinned to core 2 with taskset.
E2: N = 256 to 8192, all variants: runtime + perf counters. results/e2.csv
E3: flash, Br = Bc = 8 to 256 at N = 4096: runtime + perf counters. results/e3.csv
E4: N = 256 to 8192, all variants: peak resident memory (/usr/bin/time -v). results/e4.csv
E6: N = 16 to 256, all variants: time per call (--repeat, warm caches). results/e6.csv

E5: the memory simulator (sim/memsim.py). Sweeps N, d and M one at a time, counts the
floats each algorithm moves between slow and fast memory, fits log-log slopes.
Writes results/e5.csv. Exact counts, so one run is enough (no timing, no noise).

speedup (the main result): attn_fast on all physical cores. (1) flash tile sweep at
N = 8192 picks this machine's best tiles; (2) N = 1024 to 131072, interleaved rounds
(each round runs naive, blocked, flash back to back, so they see the same conditions;
naive/blocked are skipped where their N x N matrix does not fit in memory);
(3) threads 1 to all cores at N = 16384. Raw time of every round goes to
results/speedup_<hostname>.csv; plot.py computes medians and spreads.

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
ATTN = ROOT / "attn"
ATTN_FAST = ROOT / "attn_fast"
CORE = "2"                     # pin every E2 to E6 run to this core (taskset)
# perf events (tested, see environment.md 2.2): 7 counters, no multiplexing. :u = only
# count user code, not the kernel.
EVENTS = {
    "cycles": "cycles:u",
    "instructions": "instructions:u",
    "l1_misses": "L1-dcache-load-misses:u",          # = l1d.replacement: lines into L1
    "l2_misses": "l2_rqsts.miss:u",                  # all L2 misses, prefetches too
    "l2_demand_misses": "l2_rqsts.demand_data_rd_miss:u",
    "llc_load_misses": "LLC-load-misses:u",          # demand loads that missed L3
    "l3_misses": "longest_lat_cache.miss:u",         # every line from DRAM, prefetches too
}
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


def check_quiet(force, limit=0.5, tries=10):
    """Wait (up to about 30 s) for a short spike from another program to pass."""
    for _ in range(tries):
        busy = busy_cores()
        if busy <= limit:
            return busy
        time.sleep(2)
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


def perf_run(args):
    """One pinned run of ./attn under perf stat: {seconds, cycles, ...}."""
    cmd = ["taskset", "-c", CORE, "perf", "stat", "-x,", "-e", ",".join(EVENTS.values()),
           "--", str(ATTN), *map(str, args)]
    p = subprocess.run(cmd, check=True, capture_output=True, text=True)
    out = {"seconds": float(p.stdout.strip().split(",")[5])}
    # match on the name without ":u": perf drops it for some events in its output
    names = {v.split(":")[0]: k for k, v in EVENTS.items()}
    for line in p.stderr.splitlines():
        f = line.split(",")
        if len(f) > 4 and f[2].split(":")[0] in names:
            if not f[0].replace(".", "").isdigit():
                sys.exit(f"perf could not count {f[2]}: {line}")
            if float(f[4] or 100) < 99.0:     # % of time the counter was running
                sys.exit(f"perf multiplexed {f[2]} ({f[4]}%): counts would be estimates")
            out[names[f[2].split(":")[0]]] = int(float(f[0]))
    if len(out) != len(EVENTS) + 1:
        sys.exit(f"missing perf counters: {sorted(set(EVENTS) - set(out))}")
    return out


def median_runs(args, reps, fn=perf_run):
    """Median of each measured quantity over reps runs."""
    runs = [fn(args) for _ in range(reps)]
    return {k: statistics.median(r[k] for r in runs) for k in runs[0]}


def check_correct(cases):
    """Correctness before any number counts: --check every (variant, N, tiles)."""
    for v, n, tiles in cases:
        err = float(run(ATTN, [v, n, *tiles, "--check"], None)[6])
        if err >= TOL:
            sys.exit(f"correctness FAILED: {v} N={n} {tiles} error {err:.2e}; nothing measured")


def write_csv(name, rows):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / name
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


def flash_working_set_bytes(br, bc, d=64):
    """Q block + K and V blocks + O block + score tile + m, l (floats x 4 bytes)."""
    return 4 * (br * d + 2 * bc * d + br * d + br * bc + 2 * br)


def build():
    subprocess.run(["make", "-s", "attn"], cwd=ROOT, check=True)


E2_NS = [256, 512, 1024, 2048, 4096, 8192]


def e2(a):
    build()
    check_correct([(v, n, t) for n in (256, 1000) for v, t in VARIANTS.items()])
    rows = []
    for n in E2_NS:
        busy = check_quiet(a.force)
        for v, tiles in VARIANTS.items():
            m = median_runs([v, n, *tiles], a.reps)
            rows.append({"N": n, "variant": v, **m, "reps": a.reps, "busy_cores": f"{busy:.2f}"})
            print(f"E2 N={n:5d} {v:8s} {m['seconds']:.4f} s  L1 miss {m['l1_misses']:.3g}  "
                  f"L3 miss {m['l3_misses']:.3g}")
    write_csv("e2.csv", rows)


E3_TILES = [8, 16, 32, 64, 128, 256]


def e3(a, n=4096):
    build()
    check_correct([("flash", 1000, (b, b)) for b in E3_TILES])
    rows = []
    for b in E3_TILES:
        busy = check_quiet(a.force)
        m = median_runs(["flash", n, b, b], a.reps)
        rows.append({"N": n, "Br": b, "Bc": b, "working_set_bytes": flash_working_set_bytes(b, b),
                     **m, "reps": a.reps, "busy_cores": f"{busy:.2f}"})
        print(f"E3 B={b:3d} ws={flash_working_set_bytes(b, b) / 1024:6.1f} KiB "
              f"{m['seconds']:.4f} s  L1 miss {m['l1_misses']:.3g}  L2 miss {m['l2_misses']:.3g}")
    write_csv("e3.csv", rows)


def peak_rss(args):
    """Peak resident memory in KiB, from GNU time (taskset execs into attn, so the
    number is attn's own)."""
    cmd = ["/usr/bin/time", "-v", "taskset", "-c", CORE, str(ATTN), *map(str, args)]
    p = subprocess.run(cmd, check=True, capture_output=True, text=True)
    for line in p.stderr.splitlines():
        if "Maximum resident set size" in line:
            return {"peak_kib": int(line.split(":")[1])}
    sys.exit("no 'Maximum resident set size' in /usr/bin/time output")


def e4(a):
    build()
    rows = []
    for n in E2_NS:
        for v, tiles in VARIANTS.items():
            m = median_runs([v, n, *tiles], a.reps, fn=peak_rss)
            arrays = 4 * 4 * n * 64                       # Q, K, V, O
            extra = 4 * n * n if v != "flash" else 0       # the N x N matrix
            rows.append({"N": n, "variant": v, "peak_kib": m["peak_kib"],
                         "predicted_kib": (arrays + extra) // 1024, "reps": a.reps})
            print(f"E4 N={n:5d} {v:8s} peak {m['peak_kib'] / 1024:8.1f} MiB  "
                  f"(arrays + N x N: {(arrays + extra) / 2**20:.1f} MiB)")
    write_csv("e4.csv", rows)


E6_NS = [16, 32, 64, 128, 256]


def timed_run(args):
    """One pinned run, attn's own timer only (no perf: E6 measures runtime)."""
    return {"seconds": float(run("taskset", ["-c", CORE, ATTN, *args], None)[5])}


def e6(a):
    build()
    check_correct([(v, n, t) for n in E6_NS for v, t in VARIANTS.items()])
    rows = []
    for n in E6_NS:
        repeat = max(1, 2**27 // (n * n * 64))    # about 0.1 s of work per run
        busy = check_quiet(a.force)
        for v, tiles in VARIANTS.items():
            m = median_runs([v, n, *tiles, "--repeat", repeat], a.reps, fn=timed_run)
            rows.append({"N": n, "variant": v, "seconds_per_call": f"{m['seconds']:.9f}",
                         "repeat": repeat, "reps": a.reps, "busy_cores": f"{busy:.2f}"})
            print(f"E6 N={n:4d} {v:8s} {m['seconds'] * 1e6:9.2f} us per call")
    write_csv("e6.csv", rows)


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

SPEEDUP_TILES = [(32, 32), (64, 64), (128, 64), (128, 128), (256, 64)]
SPEEDUP_NS = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]
SPEEDUP_THREADS_N = 16384


def mem_available_bytes():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return 0


def speedup(a):
    """Main result: how much faster flash is than naive (and blocked), fast build."""
    subprocess.run(["make", "-s", "attn_fast"], cwd=ROOT, check=True)
    ncores = physical_cores()
    host = socket.gethostname()
    path = RESULTS / f"speedup_{host}.csv"
    RESULTS.mkdir(exist_ok=True)

    def wait_quiet():
        t0 = time.time()
        while (busy := busy_cores(1.0)) > a.busy_limit:
            if time.time() - t0 > 1800:
                sys.exit(f"machine busy ({busy:.2f} cores) for 30 min; try later or raise --busy-limit")
            time.sleep(5)
        return busy

    def t(variant, n, tiles, threads):
        return float(run(ATTN_FAST, [variant, n, *tiles], omp_env(threads, ncores))[5])

    # correctness first: every variant and every tile we will time, all cores
    env = omp_env(ncores, ncores)
    cases = [("naive", []), ("blocked", [TILE])] + [("flash", list(tl)) for tl in SPEEDUP_TILES]
    for v, tiles in cases:
        err = float(run(ATTN_FAST, [v, 1000, *tiles, "--check"], env)[6])
        if err >= TOL:
            sys.exit(f"correctness FAILED: {v} {tiles} error {err:.2e}; nothing measured")
    print(f"correctness OK; host {host}, {ncores} physical cores", flush=True)

    f = open(path, "w", newline="")
    w = csv.writer(f)
    w.writerow(["host", "part", "N", "d", "threads", "Br", "Bc", "round", "naive_s", "blocked_s",
                "flash_s", "busy_cores", "note"])

    # (1) tiles: flash only, median of a.rounds
    best = None
    for br, bc in SPEEDUP_TILES:
        times = []
        for r in range(a.rounds):
            busy = wait_quiet()
            times.append(t("flash", 8192, [br, bc], ncores))
            w.writerow([host, "tiles", 8192, 64, ncores, br, bc, r + 1, "", "", f"{times[-1]:.6f}",
                        f"{busy:.2f}", ""])
        med = statistics.median(times)
        print(f"tiles {br}x{bc}: flash {med:.4f} s", flush=True)
        if best is None or med < best[0]:
            best = (med, [br, bc])
    tiles = best[1]
    print(f"best tiles here: {tiles[0]}x{tiles[1]}", flush=True)
    f.flush()

    def rounds_for(n):
        return a.rounds if n <= 32768 else max(3, a.rounds // 2) if n <= 65536 else 3

    def paired(part, n, threads):
        fits = 4 * n * n < 0.8 * mem_available_bytes()      # the N x N matrix of naive/blocked
        for r in range(rounds_for(n)):
            busy = wait_quiet()
            tn = t("naive", n, [], threads) if fits else None
            tb = t("blocked", n, [TILE], threads) if fits else None
            tf = t("flash", n, tiles, threads)
            w.writerow([host, part, n, 64, threads, tiles[0], tiles[1], r + 1,
                        f"{tn:.6f}" if fits else "", f"{tb:.6f}" if fits else "", f"{tf:.6f}",
                        f"{busy:.2f}", "" if fits else "N x N matrix does not fit in memory"])
            f.flush()
            print(f"{part} N={n:6d} threads={threads:2d} round {r + 1}: "
                  + (f"naive {tn:.3f}s blocked {tb:.3f}s " if fits else "naive/blocked: do not fit  ")
                  + f"flash {tf:.3f}s" + (f"  naive/flash {tn / tf:.2f}x" if fits else ""), flush=True)

    # (2) sequence length, all cores
    for n in SPEEDUP_NS:
        paired("N", n, ncores)
    # (3) threads, fixed N: 1, 2, 4, ... below the core count, then all cores
    for th in [2 ** k for k in range(8) if 2 ** k < ncores] + [ncores]:
        paired("threads", SPEEDUP_THREADS_N, th)
    f.close()
    print("wrote", path)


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
    for name, text in (("all", "E2, E3, E4, E5, E6"), ("e2", "scaling with N"),
                       ("e3", "flash tile size sweep"), ("e4", "peak memory"),
                       ("e6", "small N")):
        q = sub.add_parser(name, help=text)
        q.add_argument("--reps", type=int, default=5)
        q.add_argument("--force", action="store_true", help="run even if the machine is busy")
    sub.add_parser("e5", help="memory simulator: traffic vs N, d, M")
    ps = sub.add_parser("speedup", help="main result: flash vs naive speedup, fast build")
    ps.add_argument("--rounds", type=int, default=7)
    ps.add_argument("--busy-limit", type=float, default=0.5,
                    help="wait while other programs use more cores than this")
    p7 = sub.add_parser("e7", help="fast build: threads x head dimension")
    p7.add_argument("--n", type=int, default=8192)
    p7.add_argument("--threads", default="1,2,4,8")
    p7.add_argument("--ds", default="16,32,64,128")
    p7.add_argument("--reps", type=int, default=5)
    p7.add_argument("--force", action="store_true", help="run even if the machine is busy")
    a = p.parse_args()
    exps = {"e2": e2, "e3": e3, "e4": e4, "e5": e5, "e6": e6, "e7": e7, "speedup": speedup}
    if a.exp == "all":
        for name in ("e2", "e3", "e4", "e5", "e6"):
            exps[name](a)
    else:
        exps[a.exp](a)


if __name__ == "__main__":
    main()
