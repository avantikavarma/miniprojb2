"""Generate report diagrams and result charts for REPORT.md (saved to figures/)."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = sys.argv[1]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})

TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"  # categorical slots 1-4
# soft fills for diagram stage types
FILL = {"data": "#dceafb", "proc": "#fde3d4", "model": "#d2f3ec", "eval": "#fcefcc", "ai": "#ececec"}
EDGE = {"data": S1, "proc": S2, "model": S3, "eval": S4, "ai": "#9c9c9c"}


def box(ax, x, y, w, h, title, sub="", kind="proc", fs=11.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=FILL[kind], ec=EDGE[kind], lw=1.6))
    if sub:
        ax.text(x, y + h * 0.17, title, ha="center", va="center", fontsize=fs, weight="bold", color=TEXT)
        ax.text(x, y - h * 0.2, sub, ha="center", va="center", fontsize=fs - 2, color=MUTED, linespacing=1.3)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=fs, weight="bold", color=TEXT, linespacing=1.3)


def arrow(ax, x1, y1, x2, y2, label="", style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=16,
                                 color="#555555", lw=1.5, linestyle=ls, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, label, ha="center", va="bottom", fontsize=9, color=MUTED)


def legend_kinds(ax, kinds, x0, y0, step=1.9):
    names = {"data": "Data", "proc": "Processing", "model": "Model / training", "eval": "Evaluation", "ai": "AI-generated (v1)"}
    for i, k in enumerate(kinds):
        ax.add_patch(FancyBboxPatch((x0 + i * step, y0 - 0.1), 0.25, 0.2, boxstyle="round,pad=0.01,rounding_size=0.03",
                                    fc=FILL[k], ec=EDGE[k], lw=1.2))
        ax.text(x0 + i * step + 0.35, y0, names[k], va="center", fontsize=9.5, color=MUTED)


def canvas(w, h, xmax, ymax):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 1: workflow + contributions (swimlane)
fig, ax = canvas(14, 5.6, 14, 5.6)
lanes = [("Claude Code\n(AI assistant)", "ai"), ("Avantika\n(Phase 1)", "data"), ("Pat\n(Phase 2)", "model")]
lane_y = [4.3, 2.8, 1.3]
for (name, k), y in zip(lanes, lane_y):
    ax.add_patch(plt.Rectangle((0, y - 0.68), 14, 1.36, fc="#fafafa" if k != "ai" else "#f3f3f3", ec=GRID))
    ax.text(0.85, y, name, ha="center", va="center", fontsize=11, weight="bold", color=TEXT)
stages = ["1. Draft v1", "2. Run v1", "3. Record", "4. Analyze", "5. Revise", "6. Run v2", "7. Report"]
xs = [2.6, 4.3, 5.95, 7.6, 9.25, 10.95, 12.75]
for s, x in zip(stages, xs):
    ax.text(x, 5.3, s, ha="center", va="center", fontsize=10, color=MUTED, weight="bold")
bw, bh = 1.45, 0.95
box(ax, xs[0], lane_y[0], bw, bh, "Write v1 code", "both notebooks", "ai", 10.5)
box(ax, xs[2], lane_y[0], bw, bh, "Log v1", "results in report", "ai", 10.5)
for y, ph in [(lane_y[1], "Phase 1"), (lane_y[2], "Phase 2")]:
    box(ax, xs[1], y, bw, bh, "Run v1", f"{ph} on CPU", "eval", 10.5)
    box(ax, xs[3], y, bw, bh, "Find main", "weakness", "proc", 10.5)
    box(ax, xs[4], y, bw, bh, "Revise code", ph, "proc", 10.5)
    box(ax, xs[5], y, bw, bh, "Run v2", "compare v1 → v2", "eval", 10.5)
# report spans both student lanes
ax.add_patch(FancyBboxPatch((xs[6] - 0.72, lane_y[2] - 0.47), 1.44, lane_y[1] - lane_y[2] + 0.94,
                            boxstyle="round,pad=0.02,rounding_size=0.08", fc=FILL["eval"], ec=EDGE["eval"], lw=1.6))
ax.text(xs[6], (lane_y[1] + lane_y[2]) / 2 + 0.15, "Write report", ha="center", fontsize=10.5, weight="bold", color=TEXT)
ax.text(xs[6], (lane_y[1] + lane_y[2]) / 2 - 0.2, "together", ha="center", fontsize=9, color=MUTED)
# arrows
for (x1, y1, x2, y2) in [(xs[0], lane_y[0] - bh / 2, xs[1] - 0.3, lane_y[1] + bh / 2),
                         (xs[0] + 0.25, lane_y[0] - bh / 2, xs[1] - 0.45, lane_y[2] + bh / 2),
                         (xs[1] + 0.3, lane_y[1] + bh / 2, xs[2] - 0.25, lane_y[0] - bh / 2),
                         (xs[1] + 0.45, lane_y[2] + bh / 2, xs[2] - 0.05, lane_y[0] - bh / 2),
                         (xs[2] + 0.05, lane_y[0] - bh / 2, xs[3] - 0.45, lane_y[2] + bh / 2),
                         (xs[2] + 0.25, lane_y[0] - bh / 2, xs[3] - 0.3, lane_y[1] + bh / 2)]:
    arrow(ax, x1, y1, x2, y2, ls="--")
ax.text(13.95, 0.25, "dashed = hand-off between people", ha="right", va="center", fontsize=9.5, color=MUTED)
for y in lane_y[1:]:
    for a, b in [(3, 4), (4, 5)]:
        arrow(ax, xs[a] + bw / 2, y, xs[b] - bw / 2, y)
    arrow(ax, xs[5] + bw / 2, y, xs[6] - 0.72, y)
legend_kinds(ax, ["ai", "proc", "eval"], 3.0, 0.25, step=2.4)
save(fig, "fig_workflow")

# ---------------------------------------------------------------- Fig 2: Phase 1 data pipeline (v2)
fig, ax = canvas(14, 4.9, 14, 4.9)
w, h = 2.0, 1.05
box(ax, 1.2, 2.9, 1.9, h, "Training file", "87,554 beats\n83% Normal", "data")
box(ax, 3.7, 2.9, w, h, "Stratified split", "80% train / 20% val", "proc")
box(ax, 6.4, 3.75, 2.35, h, "Partial resampling", "keep all Normal,\nupsample rare classes", "proc")
box(ax, 9.2, 3.75, 2.0, h, "Augment (once)", "scale → shift → noise", "proc")
box(ax, 11.6, 2.9, 2.2, 1.25, "Train ECG-Net", "5 epochs, Adam\n+ StepLR", "model")
box(ax, 6.4, 1.95, 2.1, h, "Validation set", "17,511 beats\nreal class mix", "data")
box(ax, 1.2, 0.75, 1.9, h, "Test file", "21,892 beats\n(never resampled)", "data")
box(ax, 11.6, 0.75, 2.2, h, "Final evaluation", "confusion matrix,\nper-class F1", "eval")
arrow(ax, 2.15, 2.9, 2.7, 2.9)
arrow(ax, 4.7, 3.1, 5.22, 3.6)
ax.text(4.75, 3.55, "70,044", ha="right", fontsize=9, color=MUTED)
arrow(ax, 4.7, 2.7, 5.35, 2.1)
ax.text(4.75, 2.2, "17,511", ha="right", fontsize=9, color=MUTED)
arrow(ax, 7.58, 3.75, 8.2, 3.75)
ax.text(10.35, 3.85, "88,977 beats", ha="left", va="center", fontsize=9, color=MUTED)
arrow(ax, 10.2, 3.5, 10.5, 3.3)
arrow(ax, 7.45, 1.95, 10.5, 2.5, ls="--")
ax.text(9.0, 1.85, "monitor every epoch", ha="center", fontsize=9, color=MUTED)
arrow(ax, 11.6, 2.27, 11.6, 1.28)
ax.text(11.7, 1.78, "trained model", fontsize=9, color=MUTED)
arrow(ax, 2.15, 0.75, 10.5, 0.75, "used only once, at the end")
legend_kinds(ax, ["data", "proc", "model", "eval"], 0.3, 4.55, step=2.1)
save(fig, "fig_p1_pipeline")

# ---------------------------------------------------------------- Fig 3: ECG-Net architecture
fig, ax = canvas(14, 3.5, 14, 3.5)
ax.set_ylim(-0.4, 3.3)
layers = [("Input", "1 × 187", "data", 0.9),
          ("Conv1d k=6\nBN + ReLU", "64 × 182", "model", 2.0),
          ("MaxPool\nk=3, s=2", "64 × 91", "proc", 1.6),
          ("Conv1d k=3\nBN + ReLU", "64 × 89", "model", 1.95),
          ("MaxPool\nk=2, s=2", "64 × 45", "proc", 1.4),
          ("Flatten", "2,880", "proc", 0.8),
          ("FC + ReLU", "64", "model", 1.1),
          ("FC + ReLU", "32", "model", 0.85),
          ("FC", "5 logits", "eval", 0.6)]
xs = [0.8, 2.35, 3.95, 5.55, 7.15, 8.6, 9.95, 11.3, 12.75]
for (t, shape, k, hgt), x in zip(layers, xs):
    hh = 0.5 + hgt
    box(ax, x, 1.75, 1.32, hh, t, "", k, 9.5)
    ax.text(x, 1.75 - hh / 2 - 0.25, shape, ha="center", va="center", fontsize=10, color=MUTED)
for a, b in zip(xs[:-1], xs[1:]):
    arrow(ax, a + 0.65, 1.75, b - 0.65, 1.75)
ax.text(7, -0.3, "box height ∝ amount of data passed on · numbers under each box = output shape (channels × length)",
        ha="center", fontsize=9.5, color=MUTED)
save(fig, "fig_ecgnet")

# ---------------------------------------------------------------- Fig 4: Phase 2 pipeline (v2)
fig, ax = canvas(14, 4.4, 14, 4.4)
w, h = 1.9, 1.1
box(ax, 1.1, 3.0, 1.8, h, "CT slice", "32-bit integers\nin HU", "data")
box(ax, 3.35, 3.0, w, h, "3 HU windows", "lung, soft tissue,\nparenchyma as RGB", "proc")
box(ax, 5.65, 3.0, w, h, "Augment", "rotate, shift, zoom\n(training only)", "proc")
box(ax, 7.95, 3.0, w, h, "Resize +\nnormalize", "", "proc", 11)
ax.text(7.95, 2.25, "512 × 512, ImageNet stats", ha="center", fontsize=9, color=MUTED)
box(ax, 10.45, 3.0, 2.2, 1.3, "U-Net", "ResNet34 encoder\n(ImageNet weights)", "model")
box(ax, 12.85, 3.0, 1.7, h, "Probability", "per pixel", "data")
box(ax, 12.85, 1.0, 1.7, h, "Lung mask", "> 0.5, drop\nsmall blobs", "proc")
box(ax, 9.9, 1.0, 2.6, h, "Lung statistics", "area · fraction · mean,\n5th & 95th pct HU", "eval")
box(ax, 6.6, 1.0, 2.6, h, "Compare with CSV", "% error, correlation,\nDice", "eval")
box(ax, 3.35, 1.0, w, h, "Ground-truth\nmask", "", "data", 11)
arrow(ax, 2.0, 3.0, 2.4, 3.0)
arrow(ax, 4.3, 3.0, 4.7, 3.0)
arrow(ax, 6.6, 3.0, 7.0, 3.0)
arrow(ax, 8.9, 3.0, 9.35, 3.0)
arrow(ax, 11.55, 3.0, 12.0, 3.0)
arrow(ax, 12.85, 2.45, 12.85, 1.55)
arrow(ax, 12.0, 1.0, 11.2, 1.0)
arrow(ax, 8.6, 1.0, 7.9, 1.0)
arrow(ax, 4.3, 1.0, 5.3, 1.0)
arrow(ax, 1.1, 2.45, 9.9, 1.55, ls="--")
ax.text(0.3, 1.85, "raw HU values (not the windowed image)", fontsize=9, color=MUTED)
legend_kinds(ax, ["data", "proc", "model", "eval"], 0.3, 4.25, step=2.1)
save(fig, "fig_p2_pipeline")


# ---------------------------------------------------------------- charts
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def grouped(ax, cats, a, b, title, fmt="{:.2f}", ylim=None):
    import numpy as np
    x = np.arange(len(cats))
    bw = 0.36
    ax.bar(x - bw / 2 - 0.01, a, bw, color=S1, label="v1 (Claude Code)")
    ax.bar(x + bw / 2 + 0.01, b, bw, color=S2, label="v2 (our revision)")
    for xi, v in zip(x + bw / 2 + 0.01, b):
        ax.text(xi, v + (ylim[1] if ylim else 1) * 0.015, fmt.format(v), ha="center", fontsize=8.5, color=TEXT)
    ax.set_xticks(x, cats)
    ax.set_title(title, fontsize=12, color=TEXT, loc="left")
    if ylim:
        ax.set_ylim(*ylim)
    style(ax)


cls = ["N", "S", "V", "F", "Q"]
prec = ([0.995, 0.514, 0.806, 0.203, 0.954], [0.992, 0.700, 0.818, 0.458, 0.968])
rec = ([0.926, 0.835, 0.963, 0.907, 0.989], [0.968, 0.772, 0.945, 0.803, 0.981])
f1 = ([0.959, 0.637, 0.878, 0.332, 0.971], [0.980, 0.734, 0.877, 0.583, 0.974])
fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
grouped(axs[0], cls, *prec, "Precision", ylim=(0, 1.1))
grouped(axs[1], cls, *rec, "Recall", ylim=(0, 1.1))
grouped(axs[2], cls, *f1, "F1 score", ylim=(0, 1.1))
fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, loc="upper right", ncol=2, fontsize=10)
fig.suptitle("ECG-Net test results per class, v1 vs. v2", x=0.01, ha="left", fontsize=13, weight="bold", color=TEXT)
fig.tight_layout()
save(fig, "fig_p1_results")

import numpy as np
ep = np.arange(1, 11)
d1 = [0.9199, 0.9599, 0.9656, 0.9709, 0.9716, 0.9716, 0.9722, 0.9732, 0.9735, 0.9738]
d2 = [0.9687, 0.9674, 0.9730, 0.9725, 0.9747, 0.9744, 0.9715, 0.9754, 0.9753, 0.9750]
fig, axs = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1, 1.1]})
ax = axs[0]
ax.plot(ep, d1, color=S1, lw=2, marker="o", ms=6, mec="white", mew=1.5)
ax.plot(ep, d2, color=S2, lw=2, marker="o", ms=6, mec="white", mew=1.5)
ax.text(10.15, d1[-1] - 0.0012, "v1", color=TEXT, va="center", fontsize=10)
ax.text(10.15, d2[-1] + 0.0012, "v2", color=TEXT, va="center", fontsize=10)
ax.axhline(0.9738, color="#9c9c9c", lw=1, ls=":")
ax.annotate("v2 passes v1's final\nscore at epoch 5", xy=(5, 0.9747), xytext=(5.6, 0.945), fontsize=9, color=MUTED,
            arrowprops=dict(arrowstyle="-", color="#9c9c9c"))
ax.set_xticks(ep)
ax.set_xlabel("Epoch", color=MUTED)
ax.set_title("Validation Dice per epoch (all 54 slices)", fontsize=12, color=TEXT, loc="left")
ax.set_xlim(0.7, 10.6)
style(ax)
stats = ["Area /\nfraction", "Mean HU", "95th pct\nHU", "5th pct\nHU"]
grouped(axs[1], stats, [1.00, 0.62, 12.14, 0.00], [0.76, 0.43, 8.00, 0.00],
        "Median |error| of lung statistics vs. CSV (%)", fmt="{:.2f}%", ylim=(0, 14))
axs[1].legend(frameon=False, loc="upper left", fontsize=9.5)
fig.suptitle("U-Net results, v1 vs. v2", x=0.01, ha="left", fontsize=13, weight="bold", color=TEXT)
fig.tight_layout()
save(fig, "fig_p2_results")
print("done")
