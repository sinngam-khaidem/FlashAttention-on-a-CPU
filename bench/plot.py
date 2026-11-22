"""Make report figures from results/*.csv.

  .venv/bin/python bench/plot.py e5
  .venv/bin/python bench/plot.py e7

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
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RESULTS / f"fig_e5.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", RESULTS / "fig_e5.pdf")


def e7():
    data = load_e7()
    if not data:
        sys.exit("no results/e7_*.csv found; run bench/run.py e7 first")
    hosts = list(data)
    fig, axes = plt.subplots(len(hosts), 2, figsize=(7.0, 2.6 * len(hosts)),
                             squeeze=False, sharey=True)
    panels = [("blocked", "(a) flash vs blocked: gain from not storing N × N"),
              ("naive", "(b) flash vs naive: total gain")]
    for row, host in enumerate(hosts):
        cells = data[host]
        threads = sorted({t for t, _ in cells})
        ds = sorted({d for _, d in cells})
        for col, (base, title) in enumerate(panels):
            ax = axes[row][col]
            ax.axhline(1.0, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
            for i, d in enumerate(ds):
                ys = [cells[(t, d)][base] / cells[(t, d)]["flash"] for t in threads]
                color = RAMP[i % len(RAMP)]
                ax.plot(threads, ys, color=color, lw=2, marker="o", ms=5,
                        mec="white", mew=1.2, zorder=3, label=f"d = {d}")
                if col == 0:   # direct labels where lines are well separated
                    ax.annotate(f"d = {d}", (threads[-1], ys[-1]), xytext=(6, 0),
                                textcoords="offset points", va="center", fontsize=7,
                                color=INK)
            ax.set_xscale("log", base=2)
            ax.set_xticks(threads)
            ax.set_xticklabels([str(t) for t in threads])
            ax.set_xlim(threads[0] / 1.25, threads[-1] * (1.9 if col == 0 else 1.25))
            ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlabel("threads")
            if col == 0:
                ax.set_ylabel(f"{MACHINE.get(host, host)}\nspeedup of flash (×)")
            if row == 0:
                ax.set_title(title, fontsize=8.5, loc="left", color=INK)
    axes[0][1].legend(frameon=False, fontsize=7, loc="upper left", title="head dim",
                      title_fontsize=7)
    ymax = max(l.get_ydata().max() for ax in axes.flat for l in ax.lines[1:])
    for ax in axes.flat:
        ax.set_ylim(0.8, ymax * 1.08)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RESULTS / f"fig_e7.{ext}", dpi=300, bbox_inches="tight")
    print("wrote", RESULTS / "fig_e7.pdf")


if __name__ == "__main__":
    {"e5": e5, "e7": e7}[sys.argv[1] if len(sys.argv) > 1 else "e7"]()
