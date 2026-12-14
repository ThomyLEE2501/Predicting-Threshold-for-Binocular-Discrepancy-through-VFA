"""Figures for the shared image coordinate experiment."""
import numpy as np
from matplotlib.figure import Figure


INK = "#162F42"
MUTED = "#465F70"
COLORS = ("#126592", "#B44A21", "#007863")


def style(ax, axis="y"):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=MUTED)
    ax.grid(axis=axis, color="#DDE5E9", lw=.8)
    ax.set_axisbelow(True)


def plot_squares(output, scan, matches):
    fig = Figure(figsize=(11, 5.5))
    fig.text(.045, .91, "One vertical stack, three horizontal offsets",
             fontsize=19, color=INK, weight="bold")
    fig.text(.045, .846, "Positions are measured from each green frame’s center. Signs use the printed left panel minus the right.",
             fontsize=11, color=MUTED)
    a = fig.add_axes((.116, .29, .278, .39))
    b = fig.add_axes((.522, .29, .425, .39))
    style(a, "x")
    style(b)
    a.set_title("Measured square centers", loc="left", color=INK, weight="bold", pad=27)
    b.set_title("Similarity after shifting the views", loc="left", color=INK, weight="bold", pad=27)
    for field, marker, name, color in [("x_left", "o", "Left", COLORS[0]),
                                       ("x_right", "s", "Right", COLORS[1]),
                                       ("midpoint_x", "D", "Mean", INK)]:
        a.plot([r[field] for r in matches], [2, 1, 0], marker=marker, ms=7,
               label=name, color=color, lw=1.6)
    a.set(xlim=(-4, 4), ylim=(-.3, 2.3), xticks=[-4, -2, 0, 2, 4],
          yticks=[2, 1, 0], yticklabels=[r["left"].title() for r in matches])
    a.set_xlabel("Horizontal position (px)", color=INK, labelpad=8)
    a.legend(loc="upper center", bbox_to_anchor=(.48, -.29), ncol=3, frameon=False,
             fontsize=9, handlelength=1.3, columnspacing=1.4)
    for color, row in zip(COLORS, matches, strict=True):
        pair = [r for r in scan if r["position"] == "xy" and r["left"] == row["left"]
                and r["right"] == row["selected_right"]]
        x = [r["shift_px"] for r in pair]
        y = [r["rff_mean"] for r in pair]
        b.plot(x, y, lw=2.3, color=color)
        b.scatter(row["peak_dx"], max(y), color=color, s=26)
        b.text(row["peak_dx"], 1.062, f"{row['left'].title()} {row['peak_dx']:+g}",
               ha="center", color=color, fontsize=10, weight="bold")
    b.set(xlim=(-10, 10), ylim=(-.12, 1.17), xticks=[-10, -5, 0, 5, 10], yticks=[0, .5, 1])
    b.set_xlabel("Tested horizontal offset (px)", color=INK, labelpad=8)
    b.set_ylabel("Mean similarity", color=INK)
    fig.text(.045, .047, "The search uses identical square outlines at the measured centers. Only the winning pairs are shown. Scores average eight random draws.",
             fontsize=9.2, color=MUTED)
    fig.savefig(output / "squares.png", dpi=155)


def plot_curves(output, rows):
    fig = Figure(figsize=(10.6, 5.35))
    fig.text(.047, .909, "How much should image position count?", fontsize=19, weight="bold", color=INK)
    fig.text(.047, .847, "Smaller widths penalize a given offset more. The two tests differ in how they pair points along the curves.",
             color=MUTED, fontsize=10.7)
    for left, mode, title in [(.088, "weighted", "Allow nearby arc positions"),
                              (.562, "equal", "Match equal arc positions")]:
        ax = fig.add_axes([left, .286, .38, .406])
        style(ax)
        ax.set_title(title, loc="left", color=INK, weight="bold", pad=14)
        for color, name, label in zip(COLORS, ["Shift", "1 cycle", "4 cycles"],
                                     ["Uniform shift, 4 px", "1 cycle, 4 px peak", "4 cycles, 1 px peak"]):
            data = sorted([r for r in rows if r["parameter"] == mode and r["pair"] == name],
                          key=lambda r: r["width_px"] or np.inf, reverse=True)
            ax.plot([r["rff_mean"] for r in data], "o-", lw=2.2, markersize=6, color=color, label=label)
            ax.scatter(np.arange(len(data)), [r["direct"] for r in data], color=INK, marker="_", s=90, zorder=3)
        ax.set(ylim=(.05, 1.07), yticks=np.arange(.2, 1.01, .2), xticks=np.arange(len(data)),
               xticklabels=["Off" if r["width_px"] is None else f"{r['width_px']:g}" for r in data])
        ax.set_xlabel("Position width (px)", color=INK, labelpad=7)
        if mode == "weighted":
            ax.set_ylabel("Mean similarity", color=INK)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .064),
               ncol=3, frameon=False, fontsize=10, columnspacing=3)
    fig.text(.5, .034, "Dots show means over eight random Fourier feature sets. Short black lines mark the direct Gaussian calculation.",
             ha="center", fontsize=9.2, color=MUTED)
    fig.savefig(output / "curves.png", dpi=155)
