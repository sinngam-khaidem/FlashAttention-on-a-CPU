"""Paper style diagrams of the test machine's memory hierarchy.

Produces (in the same folder as this script):
  fig_cache_hierarchy.{pdf,png,svg}   L1 / L2 / L3 / DRAM layout of the i7-9700K
  fig_set_associative.{pdf,png,svg}   how an 8-way set associative L1d works

All numbers come from environment.md (read from /sys/devices/system/cpu on the machine).
Run:  .venv/bin/python report/figures/make_cache_diagrams.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

INK = "#1a1a1a"
GRID = "#9a9a9a"
FILL = {"core": "#f4f4f4", "reg": "#ffffff", "l1": "#dfe7f1", "l2": "#c3d3e6",
        "l3": "#a7bedb", "dram": "#e9e4d8"}
ACCENT = "#2b5d9b"
HIT = "#3d7d3d"


def box(ax, x, y, w, h, fc, text=None, fs=8, lw=0.8, round_=0.0, weight="normal",
        ec=INK, tc=INK, ls="-", z=2):
    style = f"round,pad=0,rounding_size={round_}" if round_ else "square,pad=0"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw,
                                ls=ls, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                color=tc, weight=weight, zorder=z + 1, linespacing=1.15)


def arrow(ax, x0, y0, x1, y1, both=True, lw=0.8, color=INK):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=1,
                arrowprops=dict(arrowstyle="<|-|>" if both else "-|>", lw=lw, color=color,
                                shrinkA=0, shrinkB=0, mutation_scale=6))


def save(fig, name):
    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Figure 1: memory hierarchy
# --------------------------------------------------------------------------------------
def hierarchy():
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 62)
    ax.axis("off")

    cw, gap = 15.5, 2.5
    xs = [1, 1 + cw + gap, None, 1 + 2 * (cw + gap) + 6]  # Core 0, Core 1, dots, Core 7
    names = ["Core 0", "Core 1", None, "Core 7"]
    right_edge = xs[3] + cw
    y_core, h_core = 33, 28

    for x, name in zip(xs, names):
        if x is None:
            continue
        box(ax, x, y_core, cw, h_core, FILL["core"], lw=0.9, round_=0.8)
        ax.text(x + cw / 2, y_core + h_core - 2.2, name, ha="center", va="center",
                fontsize=8.5, weight="bold")
        box(ax, x + 1.2, 50.5, cw - 2.4, 5.0, FILL["reg"],
            "Execution units\n+ registers", fs=6.5, lw=0.6)
        hw = (cw - 3.4) / 2
        box(ax, x + 1.2, 42.5, hw, 5.5, FILL["l1"], "L1i\n32 KiB", fs=6.8, lw=0.7)
        box(ax, x + 2.2 + hw, 42.5, hw, 5.5, FILL["l1"], "L1d\n32 KiB", fs=6.8, lw=0.7,
            weight="bold")
        box(ax, x + 1.2, 34.5, cw - 2.4, 5.5, FILL["l2"], "L2  256 KiB", fs=7, lw=0.7,
            weight="bold")
        arrow(ax, x + 2.2 + 1.5 * hw, 48.0, x + 2.2 + 1.5 * hw, 50.5)  # regs <-> L1d
        arrow(ax, x + 1.2 + hw / 2, 48.0, x + 1.2 + hw / 2, 50.5, both=False)
        arrow(ax, x + cw / 2, 40.0, x + cw / 2, 42.5)                  # L1 <-> L2
        arrow(ax, x + cw / 2, 26.5, x + cw / 2, 33)                    # core <-> L3

    dots_x = xs[1] + cw + (xs[3] - xs[1] - cw) / 2
    ax.text(dots_x, y_core + h_core / 2, r"$\cdots$", ha="center", va="center", fontsize=14)
    ax.text(dots_x, y_core + h_core / 2 - 4, "cores\n2 to 6", ha="center", va="center",
            fontsize=6.5, style="italic")

    box(ax, 1, 20, right_edge - 1, 6.5, FILL["l3"],
        "Shared L3 (last level cache)   12 MiB, inclusive", fs=8, weight="bold",
        round_=0.6)
    ax.text((right_edge + 1) / 2, 16.2, "memory controller  (DDR4)", ha="center",
            va="center", fontsize=6.5, style="italic", color="#444444")
    arrow(ax, (right_edge + 1) / 2 - 12, 13, (right_edge + 1) / 2 - 12, 20, lw=1.2)
    box(ax, 1, 4, right_edge - 1, 9, FILL["dram"], "Main memory (DRAM)   46 GiB",
        fs=8.5, weight="bold", round_=0.6)

    # on-chip boundary
    ax.add_patch(Rectangle((0.2, 18.8), right_edge - 0.2 + 0.8, 43.0, fill=False,
                           ec=GRID, lw=0.7, ls=(0, (4, 2)), zorder=0))
    ax.text(right_edge + 0.6, 18.3, "CPU chip (i7-9700K)", ha="right", va="top",
            fontsize=6.3, color="#555555", style="italic")

    # right hand specification column
    cx = right_edge + 3.5
    specs = [
        (45.2, "L1d", "32 KiB, 8-way, 64 sets, private",
         "= 8,192 floats", "GPU on-chip SRAM"),
        (37.2, "L2", "256 KiB, 4-way, 1,024 sets, private",
         "= 65,536 floats", None),
        (23.2, "L3", "12 MiB, 12-way, shared by 8 cores",
         r"$\approx$ 3.1 M floats", None),
        (8.5, "DRAM", "46 GiB, shared",
         r"$\approx$ 12 G floats", "GPU HBM"),
    ]
    for y, name, line1, line2, _ in specs:
        ax.text(cx, y + 1.3, rf"$\bf{{{name}}}$: {line1}", fontsize=7, va="center")
        ax.text(cx + 1.0, y - 1.5, line2, fontsize=6.6, va="center", color="#444444")

    # analogy brackets
    bx = 101.2
    for (y0, y1, label) in [(34.5, 48.0, "acts as GPU\non-chip SRAM"),
                            (4, 13, "acts as\nGPU HBM")]:
        ax.plot([bx - 0.8, bx, bx, bx - 0.8], [y0, y0, y1, y1], color=ACCENT, lw=0.8)
        ax.text(bx + 0.8, (y0 + y1) / 2, label, fontsize=6.3, color=ACCENT, va="center",
                ha="left", rotation=90, linespacing=1.1)

    ax.text(cx, 57.5, "Every level moves data in 64 B lines (16 floats).",
            fontsize=6.8, style="italic", color="#333333")
    ax.text(cx, 54.5, "Higher levels: smaller and faster.", fontsize=6.8,
            style="italic", color="#333333")
    ax.text(cx, 51.5, "Lower levels: larger and slower.", fontsize=6.8,
            style="italic", color="#333333")

    save(fig, "fig_cache_hierarchy")


# --------------------------------------------------------------------------------------
# Figure 2: set associative L1d
# --------------------------------------------------------------------------------------
def set_associative():
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 66)
    ax.axis("off")

    # (a) address split ---------------------------------------------------------------
    ax.text(4.0, 64.2, "(a) How the CPU splits a memory address for the L1d cache",
            fontsize=8.5, weight="bold", va="center")
    ax0, ay, ah = 6, 55.5, 5
    fields = [("Tag", "upper bits (identify the line)", 30, "#ffffff", "0001 1010"),
              ("Set index", "bits 11 to 6 (6 bits)", 20, "#dfe7f1", "001111"),
              ("Offset", "bits 5 to 0 (6 bits)", 20, "#f4f4f4", "000100")]
    x = ax0
    centers = {}
    for name, sub, w, fc, bits in fields:
        box(ax, x, ay, w, ah, fc, lw=0.8)
        ax.text(x + w / 2, ay + ah / 2 + 0.9, name, ha="center", va="center",
                fontsize=8, weight="bold")
        ax.text(x + w / 2, ay + ah / 2 - 1.2, sub, ha="center", va="center", fontsize=6.3)
        ax.text(x + w / 2, ay - 2.0, bits, ha="center", va="center", fontsize=7,
                family="monospace", color=ACCENT)
        centers[name] = x + w / 2
        x += w
    ax.text(ax0 - 0.8, ay - 2.0, "0x1A3C4 =", ha="right", va="center", fontsize=7,
            color=ACCENT)
    ax.text(centers["Tag"], ay - 4.6, "tag = 0x1A", ha="center", fontsize=6.6,
            color=ACCENT, va="center")
    ax.text(centers["Set index"], ay - 4.6, "set 15", ha="center", fontsize=6.6,
            color=ACCENT, va="center", weight="bold")
    ax.text(centers["Offset"], ay - 4.6, "byte 4 inside the 64 B line", ha="center",
            fontsize=6.6, color=ACCENT, va="center")
    ax.text(x + 2, ay + ah / 2 + 0.6, r"64 sets $\Rightarrow$ 6 index bits",
            fontsize=6.8, va="center")
    ax.text(x + 2, ay + ah / 2 - 1.8, r"64 B line $\Rightarrow$ 6 offset bits",
            fontsize=6.8, va="center")

    # (b) the cache as a grid ---------------------------------------------------------
    ax.text(4.0, 46.0, "(b) L1d = 64 sets (rows) × 8 ways (slots per row); each slot holds "
            "one 64 B line plus its tag", fontsize=8.5, weight="bold", va="center",
            bbox=dict(fc="white", ec="none", pad=1.0), zorder=5)
    gx, cell_w, cell_h = 12, 6.6, 3.1
    rows = ["0", "1", "2", "dots", "14", "15", "16", "dots", "63"]
    top = 41.5
    for w in range(8):
        ax.text(gx + w * cell_w + cell_w / 2, top + 1.6, f"way {w}", ha="center",
                va="center", fontsize=6.4)
    tags15 = ["0x07", "0x3F", "0x02", "0x1A", "0x51", "0x0C", "0x2E", "0x44"]
    row_y = {}
    for i, r in enumerate(rows):
        y = top - (i + 1) * cell_h
        if r == "dots":
            for w in range(8):
                ax.text(gx + w * cell_w + cell_w / 2, y + cell_h / 2, r"$\vdots$",
                        ha="center", va="center", fontsize=7, color="#666666")
            continue
        row_y[r] = y
        hl = r == "15"
        ax.text(gx - 1.2, y + cell_h / 2, f"set {r}", ha="right", va="center",
                fontsize=6.6, weight="bold" if hl else "normal",
                color=ACCENT if hl else INK)
        for w in range(8):
            fc = FILL["l1"] if hl else "#ffffff"
            ec = ACCENT if hl else GRID
            lw = 0.9 if hl else 0.5
            if hl and tags15[w] == "0x1A":
                fc, ec, lw = "#d6ead6", HIT, 1.3
            box(ax, gx + w * cell_w, y, cell_w, cell_h, fc, ec=ec, lw=lw, z=2)
            if hl:
                ax.text(gx + w * cell_w + cell_w / 2, y + cell_h / 2, tags15[w],
                        ha="center", va="center", fontsize=6, family="monospace",
                        color=HIT if tags15[w] == "0x1A" else INK, zorder=4)

    # arrow from set index field down to set 15
    y15 = row_y["15"] + cell_h / 2
    cs, yb, xv = centers["Set index"], 48.6, 2.2
    ax.plot([cs, cs, xv, xv], [ay - 5.9, yb, yb, y15], color=ACCENT, lw=0.9, zorder=1)
    ax.annotate("", xy=(gx - 6.9, y15), xytext=(xv, y15), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=0.9,
                                mutation_scale=7, shrinkA=0, shrinkB=0))

    # explanation on the right of the grid
    rx = gx + 8 * cell_w + 3
    steps = [
        ("1.", "The set index picks exactly one row (here set 15)."),
        ("2.", "The tag is compared with all 8 slots of that row at once."),
        ("3.", r"Match $\Rightarrow$ $\bf{hit}$: data is read from L1."),
        ("4.", r"No match $\Rightarrow$ $\bf{miss}$: the line is fetched from L2;"),
        ("",   "if the row is full, the least recently used slot"),
        ("",   "is evicted to make room."),
    ]
    for k, (n, t) in enumerate(steps):
        yy = 38.4 - k * 2.9
        ax.text(rx, yy, n, fontsize=6.9, va="center", weight="bold")
        ax.text(rx + 2.4, yy, t, fontsize=6.9, va="center")
    ax.text(rx, 38.4 - 6 * 2.9 - 0.8,
            "A line may live in any of the 8 slots of its own\nrow, never in another row. "
            "That is what \"8-way\" means.", fontsize=6.9, va="top", style="italic",
            color=ACCENT, linespacing=1.25)

    # (c) the three caches compared ---------------------------------------------------
    ax.text(4.0, 8.6, "(c) Same structure at every level:  size = sets × ways × 64 B",
            fontsize=8.5, weight="bold", va="center")
    cols = [("Level", 0), ("Sets", 13), ("Ways", 25), ("Index bits", 36),
            ("Size", 51)]
    data = [("L1d", "64", "8", "6", "64 × 8 × 64 B = 32 KiB"),
            ("L2", "1,024", "4", "10", "1,024 × 4 × 64 B = 256 KiB"),
            ("L3*", "16,384", "12", "14", "16,384 × 12 × 64 B = 12 MiB")]
    tx = 4
    for name, dx in cols:
        ax.text(tx + dx, 5.6, name, fontsize=6.9, weight="bold", va="center")
    ax.plot([tx, tx + 80], [4.5, 4.5], color=INK, lw=0.6)
    for i, row in enumerate(data):
        for (_, dx), val in zip(cols, row):
            ax.text(tx + dx, 3.0 - i * 2.2, val, fontsize=6.9, va="center")
    ax.text(tx + 82, 3.0 - 2.2,
            "1-way = \"direct mapped\"\nall slots in 1 set = \"fully associative\"\n"
            "*L3 is split into slices; a hash\n  of the address picks the slice.",
            fontsize=6.0, va="center", color="#444444", linespacing=1.2)

    save(fig, "fig_set_associative")


if __name__ == "__main__":
    hierarchy()
    set_associative()
    print("wrote figures to", OUT)
