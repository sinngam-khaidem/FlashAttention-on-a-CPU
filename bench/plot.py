"""Make report figures from results/*.csv.

  .venv/bin/python bench/plot.py all     every figure whose CSV exists
  .venv/bin/python bench/plot.py e2 | e3 | e4 | e5 | e6 | e7 | speedup

speedup (main figure): one row per machine (results/speedup_<host>.csv). (a) runtime vs N,
(b) flash's speedup vs N (solid: over naive, dashed: over blocked; bars = middle half of
the rounds), (c) speedup vs threads.

E2: runtime per score element, L1 misses, lines from DRAM, vs N.
E3: flash tile sweep: runtime and misses vs tile size, cache limits marked.
E4: peak resident memory vs N, measured and predicted.
E6: small N: time per call and speedup over naive.

E5: simulator traffic vs N, d and M (log-log), one line per algorithm, with the paper's
bounds (scaled by one constant each) dashed. Variant colors: categorical slots 1 to 3,
validated all-pairs (light mode); different markers too, since aqua is low contrast.

E7: one row per machine (results/e7_<host>.csv), two panels:
  (a) flash vs blocked: the gain from never storing the N x N matrix (fusion)
  (b) flash vs naive:   the total gain
x = threads, one line per head dimension d. Colors: one blue ramp, light (small d)
to dark (large d), validated with the dataviz palette checker (ordinal, light mode).
"""
import csv
import glob
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "pdf.fonttype": 42,
    "axes.edgecolor": "#52514e",
    "axes.labelcolor": "#0b0b0b",
    "xtick.color": "#52514e",
    "ytick.color": "#52514e",
})
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]   # blue 250, 400, 550, 700
VARIANT = {   # same color and marker for a variant in every figure
    "flash": ("#2a78d6", "o"), "blocked": ("#eb6834", "s"), "naive": ("#1baf7a", "^")}
L1_FLOATS, L2_FLOATS = 8192, 65536   # i7-9700K: 32 KiB and 256 KiB of float32
L1_BYTES, L2_BYTES, L3_BYTES = 32 * 1024, 256 * 1024, 12 * 2**20


def read(name):
    path = RESULTS / f"{name}.csv"
    if not path.exists():
        sys.exit(f"no results/{name}.csv; run bench/run.py {name} first")
    return list(csv.DictReader(open(path)))


def style(ax, xlabel=None, ylabel=None, title=None):
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=7.5, loc="left", color=INK)


def log2_xticks(ax, xs):
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs], fontsize=6.5)
    ax.minorticks_off()


def vline(ax, x, text, y=0.98, ha="left"):
    ax.axvline(x, color=INK2, lw=0.6, ls=":", zorder=1)
    ax.text(x, y, f" {text} " if ha == "left" else f"{text} ", transform=ax.get_xaxis_transform(),
            va="top", ha=ha, fontsize=6, color=INK2)


def variant_lines(ax, rows, x, y, scale=1.0, label_end=False):
    for v, (color, marker) in VARIANT.items():
        sel = [r for r in rows if r["variant"] == v]
        xs = [float(r[x]) for r in sel]
        ys = [float(r[y]) * scale for r in sel]
        ax.plot(xs, ys, color=color, lw=2, marker=marker, ms=5, mec="white", mew=1.0,
                zorder=3, label=v)
        if label_end:
            ax.annotate(v, (xs[-1], ys[-1]), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=6.5, color=INK)


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RESULTS / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", RESULTS / f"{name}.pdf")


def e2():
    rows = read("e2")
    ns = sorted({int(r["N"]) for r in rows})
    for r in rows:
        r["ns_per_elem"] = float(r["seconds"]) * 1e9 / int(r["N"]) ** 2
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
    panels = [("ns_per_elem", "time per score element (ns)", "(a) runtime / N²", False),
              ("l1_misses", "lines into L1", "(b) L1 misses", True),
              ("l3_misses", "lines from DRAM", "(c) L3 misses (incl. prefetch)", True)]
    for ax, (col, ylabel, title, logy) in zip(axes, panels):
        variant_lines(ax, rows, "N", col)
        log2_xticks(ax, ns)
        if logy:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, None)
        # where naive's N x N matrix (4 N^2 bytes) stops fitting in L2 and L3
        if col != "ns_per_elem":
            vline(ax, (L3_BYTES / 4) ** 0.5, "N×N > L3", y=0.04)
        style(ax, "sequence length N", ylabel, title)
    axes[0].legend(frameon=False, fontsize=6.5, loc="lower right")
    save(fig, "fig_e2")


def e3():
    rows = read("e3")
    e2rows = {(int(r["N"]), r["variant"]): r for r in read("e2")} if (RESULTS / "e2.csv").exists() else {}
    n = int(rows[0]["N"])
    bs = [int(r["Br"]) for r in rows]
    color, marker = VARIANT["flash"]
    # L1: what each Q row rereads is the K and V blocks (2 B d floats = 512 B bytes),
    #     so L1 reuse ends when they alone fill L1: B = 64.
    # L2: the whole working set, 4 (B^2 + 258 B) bytes at d = 64, fills L2 at B = 158.
    fits = {"K, V blocks = L1": L1_BYTES / 512,
            "working set = L2": (-258 + (258 ** 2 + L2_BYTES) ** 0.5) / 2}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
    panels = [("seconds", "runtime (s)", f"(a) runtime, N = {n}"),
              ("l1_misses", "lines into L1", "(b) L1 misses"),
              ("l2_misses", "L2 misses", "(c) L2 misses (incl. prefetch)")]
    for ax, (col, ylabel, title) in zip(axes, panels):
        ys = [float(r[col]) for r in rows]
        ax.plot(bs, ys, color=color, lw=2, marker=marker, ms=5, mec="white", mew=1.0,
                zorder=3, label="flash")
        refs = {v: float(e2rows[n, v][col]) for v in ("naive", "blocked") if (n, v) in e2rows}
        same = len(refs) == 2 and abs(refs["naive"] / refs["blocked"] - 1) < 0.02
        for v, y in refs.items():        # E2 values at the same N, for reference
            ax.axhline(y, color=VARIANT[v][0], lw=1.0, ls=(0, (3, 2)), zorder=2)
            if same and v == "naive":
                continue
            ax.annotate("naive = blocked" if same else v, (bs[-1], y), xytext=(0, 3),
                        textcoords="offset points", fontsize=6, color=INK, ha="right")
        log2_xticks(ax, bs)
        if col == "seconds":
            ax.set_ylim(0, None)
        else:
            ax.set_yscale("log")
        for name, b in fits.items():
            vline(ax, b, name, y=0.04, ha="right" if b < 100 else "left")
        style(ax, "tile size Br = Bc", ylabel, title)
    save(fig, "fig_e3")


def e4():
    rows = read("e4")
    ns = sorted({int(r["N"]) for r in rows})
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for v, (color, marker) in VARIANT.items():
        sel = [r for r in rows if r["variant"] == v]
        xs = [int(r["N"]) for r in sel]
        ax.plot(xs, [int(r["peak_kib"]) / 1024 for r in sel], color=color, lw=2,
                marker=marker, ms=5, mec="white", mew=1.0, zorder=3, label=v)
        ax.plot(xs, [int(r["predicted_kib"]) / 1024 for r in sel], color=color, lw=0.9,
                ls=(0, (3, 2)), zorder=2)
    ax.plot([], [], color=INK2, lw=0.9, ls=(0, (3, 2)), label="arrays only (predicted)")
    log2_xticks(ax, ns)
    ax.set_yscale("log")
    style(ax, "sequence length N", "peak resident memory (MiB)")
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    save(fig, "fig_e4")


def e6():
    """One panel: speedup over naive at small N (scalar build)."""
    rows = read("e6")
    ns = sorted({int(r["N"]) for r in rows})
    t = {(int(r["N"]), r["variant"]): float(r["seconds_per_call"]) for r in rows}
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.axhline(1.0, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
    for v in ("flash", "blocked"):
        color, marker = VARIANT[v]
        ys = [t[n, "naive"] / t[n, v] for n in ns]
        ax.plot(ns, ys, color=color, lw=2, marker=marker, ms=5, mec="white", mew=1.0, zorder=3,
                label=v)
    log2_xticks(ax, ns)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.set_ylim(0.8, 1.2)        # fair range: a few % should look like a few %
    style(ax, "sequence length N", "speedup over naive (×)")
    save(fig, "fig_e6")
L3_BYTES_OF = {"cvigdesktop1": 12 * 2**20, "aalok": 19.25 * 2**20}
MACHINE = {"cvigdesktop1": "i7-9700K, 8 cores", "aalok": "i9-10900X, 10 cores"}


def load_e7():
    """{host: {(threads, d): {variant: seconds}}}"""
    data = defaultdict(lambda: defaultdict(dict))
    for path in sorted(RESULTS.glob("e7_*.csv")):
        with open(path) as f:
            for r in csv.DictReader(f):
                data[r["host"]][(int(r["threads"]), int(r["d"]))][r["variant"]] = \
                    float(r["median_s"])
    return data


def e5():
    import numpy as np
    sys.path.insert(0, str(ROOT / "bench"))
    from run import e5_slopes, E5_SWEEPS
    path = RESULTS / "e5.csv"
    if not path.exists():
        sys.exit("no results/e5.csv; run bench/run.py e5 first")
    rows = list(csv.DictReader(open(path)))
    slopes = e5_slopes(rows)
    bounds = {   # paper, Theorem 2: standard Theta(N d + N^2), flash Theta(N^2 d^2 / M)
        "blocked": lambda N, d, M: N * d + N * N,
        "flash": lambda N, d, M: N * N * d * d / M,
    }
    xlabel = {"N": "sequence length N", "d": "head dimension d",
              "M": "fast memory M (floats)"}
    base = {"N": "d = 64, M = 65536", "d": "N = 8192, M = 65536", "M": "N = 8192, d = 64"}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
    for ax, (sweep, tag) in zip(axes, zip(E5_SWEEPS, "abc")):
        ends = []
        for v, (color, marker) in VARIANT.items():
            sel = [r for r in rows if r["sweep"] == sweep and r["variant"] == v]
            xs = np.array([int(r[sweep]) for r in sel], float)
            ys = np.array([int(r["traffic"]) for r in sel], float)
            ax.plot(xs, ys, color=color, lw=2, marker=marker, ms=5, mec="white", mew=1.0,
                    zorder=3, label=v)
            if v in bounds:   # bound shape, scaled by one constant (geometric mean fit)
                b = np.array([bounds[v](int(r["N"]), int(r["d"]), int(r["M"])) for r in sel])
                c = np.exp(np.mean(np.log(ys / b)))
                ax.plot(xs, c * b, color=color, lw=0.9, ls=(0, (3, 2)), zorder=2)
            ends.append((ys[-1], xs[-1], f"{v}\nslope {round(slopes[sweep, v][0], 2) + 0:.2f}"))
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        # direct labels at the line ends, pushed apart when two ends are close
        lo, hi = np.log10(ax.get_ylim())
        gap = 0.11 * (hi - lo)
        placed = []
        for y, x, text in sorted(ends):
            ly = np.log10(y)
            if placed and ly - placed[-1] < gap:
                ly = placed[-1] + gap
            placed.append(ly)
            ax.annotate(text, (x, y), xytext=(x * 1.12, 10 ** ly), va="center",
                        fontsize=6.5, color=INK, linespacing=0.95)
        if sweep == "d":   # where d^2 = M the matrix product traffic of standard
            dm = int(np.sqrt(65536))   # attention stops being small (bound assumption)
            ax.axvline(dm, color=INK2, lw=0.6, ls=":", zorder=1)
            ax.text(dm, 0.04, "d² = M ", transform=ax.get_xaxis_transform(), ha="right",
                    fontsize=6.5, color=INK2)
        xs = sorted({int(r[sweep]) for r in rows if r["sweep"] == sweep})
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{x // 1024}K" if x >= 8192 else str(x) for x in xs],
                           fontsize=6.5)
        ax.minorticks_off()
        ax.set_xlim(xs[0] / 1.3, xs[-1] * 3.2)
        if sweep == "M":
            for m, name in ((L1_FLOATS, "L1"), (L2_FLOATS, "L2")):
                ax.axvline(m, color=INK2, lw=0.6, ls=":", zorder=1)
                ax.text(m, 1.0, f" {name}", transform=ax.get_xaxis_transform(),
                        va="top", fontsize=6.5, color=INK2)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel(xlabel[sweep])
        ax.set_title(f"({tag}) vary {sweep}; {base[sweep]}", fontsize=7.5, loc="left",
                     color=INK)
    axes[0].set_ylabel(r"floats moved (slow $\leftrightarrow$ fast)")
    axes[0].plot([], [], color=INK2, lw=0.9, ls=(0, (3, 2)), label="paper bound (scaled)")
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper left")
    save(fig, "fig_e5")


def speedup():
    """Main figure, two panels.
    (a) main machine: cost per score element of naive and flash vs N (naive's cliff).
    (b) flash's speedup over naive vs N, one line per machine, each machine's L3 limit marked."""
    import statistics
    order = list(MACHINE)            # main machine first, then the others
    paths = sorted(RESULTS.glob("speedup_*.csv"),
                   key=lambda p_: (order.index(p_.stem[8:]) if p_.stem[8:] in order else 99, p_.stem))
    if not paths:
        sys.exit("no results/speedup_*.csv; run bench/run.py speedup first")

    def by_n(path):
        out = {}
        for r in csv.DictReader(open(path)):
            if r["part"] == "N":
                out.setdefault(int(r["N"]), []).append(r)
        return dict(sorted(out.items()))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))
    # (a) main machine
    host0 = paths[0].stem[8:]
    data = by_n(paths[0])
    ns = list(data)
    for v in ("naive", "flash"):
        color, marker = VARIANT[v]
        pts = [(n, statistics.median(float(r[v + "_s"]) for r in rs) * 1e9 / n ** 2)
               for n, rs in data.items() if rs[0][v + "_s"]]
        ax1.plot([x for x, _ in pts], [y for _, y in pts], color=color, lw=2, marker=marker, ms=5,
                 mec="white", mew=1.0, zorder=3)
        ax1.annotate(v, pts[-1], xytext=(6, 0), textcoords="offset points", va="center",
                     fontsize=7, color=INK)
    missing = [n for n, rs in data.items() if not rs[0]["naive_s"]]
    if missing:
        ax1.annotate(f"naive at {missing[0] // 1024}K:\nneeds {4 * missing[0] ** 2 / 2 ** 30:.0f} GiB,\ndoes not fit",
                     (missing[0], 0.62), xycoords=("data", "axes fraction"), ha="center", va="top",
                     fontsize=6.5, color=INK2)
    l3 = L3_BYTES_OF.get(host0)
    if l3:
        vline(ax1, l3 / 256, f"K, V exceed L3 ({l3 / 2 ** 20:.0f} MiB)", y=0.08, ha="right")
    log2_xticks(ax1, ns)
    ax1.set_xticklabels([f"{n // 1024}K" for n in ns], fontsize=6.5)
    ax1.set_xlim(ns[0] / 1.3, ns[-1] * 1.9)
    ax1.set_ylim(0, None)
    style(ax1, "sequence length N", "time per score element (ns)",
          f"(a) cost per element, {MACHINE.get(host0, host0)}")
    # (b) speedup, one line per machine
    ax2.axhline(1.0, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
    shades = [(RAMP[3], "o"), (RAMP[1], "s")]
    for k, path in enumerate(paths):
        host = path.stem[8:]
        color, marker = shades[k % len(shades)]
        pts = []
        for n, rs in by_n(path).items():
            if rs[0]["naive_s"]:
                pts.append((n, statistics.median(float(r["naive_s"]) / float(r["flash_s"]) for r in rs)))
        ax2.plot([x for x, _ in pts], [y for _, y in pts], color=color, lw=2, marker=marker, ms=5,
                 mec="white", mew=1.0, zorder=3, label=MACHINE.get(host, host))
        left = k == 0 and len(paths) > 1        # first machine's label to the left of its point
        ax2.annotate(f"{pts[-1][1]:.1f}×", pts[-1], xytext=(-7 if left else 7, 0),
                     textcoords="offset points", va="center", ha="right" if left else "left",
                     fontsize=7, color=INK)
        l3 = L3_BYTES_OF.get(host)
        if l3:
            ax2.axvline(l3 / 256, color=color, lw=0.8, ls=":", zorder=1)
    ax2.legend(frameon=False, fontsize=6.5, loc="upper left")
    log2_xticks(ax2, ns)
    ax2.set_xticklabels([f"{n // 1024}K" for n in ns], fontsize=6.5)
    ax2.set_xlim(ns[0] / 1.3, ns[-1] * 1.9)
    ax2.set_ylim(0, None)
    style(ax2, "sequence length N", "speedup of flash over naive (×)", "(b) speedup over naive")
    save(fig, "fig_speedup")


def e7():
    """One panel: gain of flash over blocked (the part due to never storing N x N),
    against threads, one line per head dimension. Main machine only."""
    data = load_e7()
    if not data:
        sys.exit("no results/e7_*.csv found; run bench/run.py e7 first")
    host = "cvigdesktop1" if "cvigdesktop1" in data else list(data)[0]
    cells = data[host]
    threads = sorted({t for t, _ in cells})
    ds = sorted({d for _, d in cells})
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    ax.axhline(1.0, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
    for i, d in enumerate(ds):
        ys = [cells[(t, d)]["blocked"] / cells[(t, d)]["flash"] for t in threads]
        ax.plot(threads, ys, color=RAMP[i % len(RAMP)], lw=2, marker="o", ms=5, mec="white",
                mew=1.2, zorder=3)
        ax.annotate(f"d = {d}", (threads[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK)
    log2_xticks(ax, threads)
    ax.set_xlim(threads[0] / 1.25, threads[-1] * 1.9)
    ax.set_ylim(0.8, None)
    style(ax, "threads", "speedup of flash over blocked (×)")
    save(fig, "fig_e7")


def slides():
    """Three simple figures for the slides (report/slides.tex), drawn at slide size with
    large text in Latin Modern Sans (Beamer's font, taken from tectonic's cache if present):
    slide_speedup (full width), slide_traffic and slide_theory (half width each)."""
    import statistics
    from matplotlib import font_manager
    for f_ in glob.glob(os.path.expanduser("~/.cache/tectonic/**/lmsans10-*.otf"), recursive=True):
        font_manager.fontManager.addfont(f_)
    rc = {"font.family": "sans-serif", "font.sans-serif": ["Latin Modern Sans", "DejaVu Sans"],
          "font.size": 9, "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True}
    with plt.rc_context(rc):
        # main result: cost per element (main machine) + speedup (all machines)
        order = list(MACHINE)
        paths = sorted(RESULTS.glob("speedup_*.csv"),
                       key=lambda p_: (order.index(p_.stem[8:]) if p_.stem[8:] in order else 99))

        def by_n(path):
            out = {}
            for r in csv.DictReader(open(path)):
                if r["part"] == "N":
                    out.setdefault(int(r["N"]), []).append(r)
            return dict(sorted(out.items()))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.6, 2.3))
        data = by_n(paths[0])
        ns = list(data)
        for v in ("naive", "flash"):
            color, marker = VARIANT[v]
            pts = [(n, statistics.median(float(r[v + "_s"]) for r in rs) * 1e9 / n ** 2)
                   for n, rs in data.items() if rs[0][v + "_s"]]
            ax1.plot(*zip(*pts), color=color, lw=2, marker=marker, ms=5, mec="white", zorder=3)
            ax1.annotate(v, pts[-1], xytext=(5, 0), textcoords="offset points", va="center")
        ax1.annotate("naive:\ndoes not\nfit (64 GiB)", (ns[-1], 0.75), xycoords=("data", "axes fraction"),
                     ha="center", va="top", fontsize=7.5, color=INK2)
        ax1.axvline(L3_BYTES_OF[paths[0].stem[8:]] / 256, color=INK2, lw=0.8, ls=":")
        ax2.axhline(1.0, color=INK2, lw=0.8, ls=(0, (3, 2)))
        for k, path in enumerate(paths):
            host = path.stem[8:]
            color, marker = [(RAMP[3], "o"), (RAMP[1], "s")][k % 2]
            pts = [(n, statistics.median(float(r["naive_s"]) / float(r["flash_s"]) for r in rs))
                   for n, rs in by_n(path).items() if rs[0]["naive_s"]]
            ax2.plot(*zip(*pts), color=color, lw=2, marker=marker, ms=5, mec="white", zorder=3,
                     label=MACHINE.get(host, host).replace(", ", " (") + ")")
            ax2.annotate(f"{pts[-1][1]:.1f}×", pts[-1], xytext=(-6 if k == 0 else 6, 0),
                         textcoords="offset points", va="center", ha="right" if k == 0 else "left")
            ax2.axvline(L3_BYTES_OF[host] / 256, color=color, lw=0.8, ls=":")
        for ax in (ax1, ax2):
            log2_xticks(ax, ns)
            ax.set_xticklabels([f"{n // 1024}K" if n in (1024, 4096, 16384, 65536) else "" for n in ns])
            ax.set_xlim(ns[0] / 1.3, ns[-1] * 2.2)
            ax.set_ylim(0, None)
            style(ax, "sequence length N")
        ax1.set_ylabel("ns per score element")
        ax2.set_ylabel("speedup over naive (×)")
        ax2.legend(frameon=False, fontsize=7.5, loc="lower right")
        save(fig, "slide_speedup")

        # memory traffic: lines from DRAM vs N (scalar build, one core)
        rows = read("e2")
        fig, ax = plt.subplots(figsize=(2.75, 2.2))
        for v, (color, marker) in VARIANT.items():
            sel = [r for r in rows if r["variant"] == v]
            xs, ys = [int(r["N"]) for r in sel], [float(r["l3_misses"]) for r in sel]
            ax.plot(xs, ys, color=color, lw=2, marker=marker, ms=5, mec="white", zorder=3)
            ax.annotate(v, (xs[-1], ys[-1]), xytext=(5, -5 if v == "blocked" else 4 if v == "naive" else 0),
                        textcoords="offset points", va="center")
        log2_xticks(ax, xs)
        ax.set_xticklabels([f"{n // 1024}K" if n >= 1024 else str(n) for n in xs])
        ax.set_xlim(xs[0] / 1.3, xs[-1] * 2.6)
        ax.set_yscale("log")
        style(ax, "sequence length N", "lines from DRAM")
        save(fig, "slide_traffic")

        # theory: simulated traffic vs fast memory size M
        rows = [r for r in read("e5") if r["sweep"] == "M"]
        fig, ax = plt.subplots(figsize=(2.75, 2.2))
        for v in ("naive", "blocked", "flash"):
            color, marker = VARIANT[v]
            sel = [r for r in rows if r["variant"] == v]
            xs, ys = [int(r["M"]) for r in sel], [int(r["traffic"]) for r in sel]
            ax.plot(xs, ys, color=color, lw=2, marker=marker, ms=5, mec="white", zorder=3)
            ax.annotate(v, (xs[-1], ys[-1]), xytext=(5, 0), textcoords="offset points", va="center")
        log2_xticks(ax, xs)
        ax.set_xticklabels([f"{x // 1024}K" for x in xs])
        ax.set_xlim(xs[0] / 1.3, xs[-1] * 2.6)
        ax.set_yscale("log")
        style(ax, "fast memory M (floats)", "floats moved")
        save(fig, "slide_theory")


if __name__ == "__main__":
    figs = {"e2": e2, "e3": e3, "e4": e4, "e5": e5, "e6": e6, "e7": e7, "speedup": speedup,
            "slides": slides}
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which == "all":
        for name, fn in figs.items():
            if name in ("e7", "speedup", "slides") and not list(RESULTS.glob("speedup_*.csv" if name == "slides" else f"{name}_*.csv")):
                continue
            fn()
    else:
        figs[which]()
