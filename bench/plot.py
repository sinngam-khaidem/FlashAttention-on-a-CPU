"""Make report figures from results/*.csv.

  .venv/bin/python bench/plot.py e7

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
    {"e7": e7}[sys.argv[1] if len(sys.argv) > 1 else "e7"]()
