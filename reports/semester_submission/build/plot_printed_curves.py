"""Training curves for the printed CRNN run (crnn_printed, Tesla T4, 30 epochs).

Source: the per-epoch table printed by src/crnn/train.py in the Colab session,
recorded in reports/experiment_log.md (2026-11-30) and saved as
outputs/metrics/crnn_printed_train_log_from_notebook.csv.

Usage: python plot_printed_curves.py <csv> <out.png>
Two small multiples, one y-axis each (loss; validation CER). Colors are slots
1 and 2 of the validated reference palette (blue, orange).
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC, OUT = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(SRC, encoding="utf-8")))
ep = [int(r["epoch"]) for r in rows]
tr = [float(r["train_loss"]) for r in rows]
va = [float(r["val_loss"]) for r in rows]
cer = [float(r["val_cer"]) for r in rows]
best_i = min(range(len(cer)), key=lambda i: cer[i])

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e2", "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "legend.fontsize": 8,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.7), dpi=200, facecolor=SURF)
for ax in (ax1, ax2):
    ax.set_facecolor(SURF)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlim(0.5, 30.5)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_xlabel("epoch")

# Left: CTC loss, two series, legend + direct end labels.
ax1.plot(ep, tr, color=BLUE, linewidth=2, solid_joinstyle="round", solid_capstyle="round", label="training loss")
ax1.plot(ep, va, color=ORANGE, linewidth=2, solid_joinstyle="round", solid_capstyle="round", label="validation loss")
ax1.set_title("CTC loss per epoch")
ax1.set_ylim(0, 4)
ax1.set_yticks([0, 1, 2, 3, 4])
ax1.legend(loc="upper right", handlelength=1.6)

# Right: validation CER, one series, best epoch marked.
ax2.plot(ep, cer, color=BLUE, linewidth=2, solid_joinstyle="round", solid_capstyle="round")
ax2.scatter([ep[best_i]], [cer[best_i]], s=42, color=BLUE, edgecolor=SURF, linewidth=1.5, zorder=3)
ax2.annotate(f"best: epoch {ep[best_i]}, CER {cer[best_i]:.4f}",
             xy=(ep[best_i], cer[best_i]), xytext=(ep[best_i] - 1.2, cer[best_i] + 0.22),
             ha="right", va="bottom", color=INK, fontsize=8,
             arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8))
ax2.set_title("Validation CER per epoch")
ax2.set_ylim(0, 1.05)
ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])

fig.tight_layout(w_pad=2.0)
fig.savefig(OUT, dpi=200, facecolor=SURF)
print("wrote", OUT, "best epoch", ep[best_i], cer[best_i])
