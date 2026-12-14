"""Compare two fully visible projections of a single curve, without proposing a join.

From the project root: python -m computationalExperiments.binocular_rivalry.whole_curve
The two views have aligned image rows. Horizontal disparity is x_left - x_right
relative to fixation. The model receives the curves and their traversal order.
All distances are model pixels. There is no fitted map from scores to percepts.
"""
import csv

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.integrate import trapezoid

from computationalExperiments.recovery_from_grayscale_quantization.continuous_arc import (
    ArcComparison, spline_features,
)
from computationalExperiments.recovery_from_grayscale_quantization.make_outline_benchmark import ROOT
from computationalExperiments.recovery_from_grayscale_quantization.matched_chain_scores import SEEDS
from contour_models.local_curve_vsa import CURVATURE_SCALE, HEADING_SCALE

OUTPUT = ROOT / "outputs" / "binocular_rivalry" / "whole_curve"
HEIGHT = 120.
BOW = 12.
# The last three pairs have the same peak change in disparity per pixel.
CASES = [
    ("Identical", "shift", 0, 0),
    ("Shift", "shift", 4, 0),
    ("Tilt", "tilt", 4, 0),
    ("Bend", "bend", 4, 0),
    ("1 cycle", "wave", 4, 1),
    ("2 cycles", "wave", 2, 2),
    ("4 cycles", "wave", 1, 4),
]


def views(t, kind, amplitude, cycles):
    """Return coordinates and exact geometry at shared image rows for both eyes."""
    # Each triple gives x, dx/dt, d²x/dt². Height y = HEIGHT * t.
    one, zero = np.ones_like(t), np.zeros_like(t)
    arc = np.array([4*t*(1-t), 4-8*t, -8*one])
    if kind == "shift":
        profile = np.array([one, zero, zero])
    elif kind == "tilt":
        profile = np.array([2*t-1, 2*one, zero])
    elif kind == "bend":
        profile = arc
    elif kind == "wave":
        w = 2*np.pi*cycles
        profile = np.array([np.sin(w*t), w*np.cos(w*t), -w*w*np.sin(w*t)])
    else:
        raise ValueError(kind)

    def eye(sign):
        x, dx, ddx = BOW*arc + sign*amplitude*profile/2
        speed = np.hypot(dx, HEIGHT)
        heading = np.column_stack((dx, HEIGHT*one)) / speed[:, None]
        curvature = -HEIGHT*ddx/speed**3
        features = np.column_stack((heading/HEADING_SCALE, curvature/CURVATURE_SCALE))
        return np.column_stack((x, HEIGHT*t)), features

    return eye(1), eye(-1)


def compare(model, kind, amplitude, cycles):
    t = model.grid
    (left, a), (right, b) = views(t, kind, amplitude, cycles)
    # Apply the existing spline comparison to both complete contours at equal
    # fractions of arc length. No guide, candidate search or proximity score.
    lhs, rhs = spline_features(left, t), spline_features(right, t)
    scores = trapezoid(model.pointwise_scores(lhs, rhs), t, axis=0)
    # Keep the same random weights, phase, smoothing and sampling. Only remove curvature.
    lhs[:, 2] = rhs[:, 2] = 0
    angles = trapezoid(model.pointwise_scores(lhs, rhs), t, axis=0)
    # Independent control: compare exact geometry at equal y, using the known
    # correspondence. This also removes the spline smoothing step.
    squared = (a-b)**2
    heading = trapezoid(np.exp(-.5*squared[:, :2].sum(axis=1)), t)
    full = trapezoid(np.exp(-.5*squared.sum(axis=1)), t)
    return dict(peak_disparity_px=amplitude, cycles=cycles, row_heading=heading,
                row_full=full, arc_heading_direct=angles[0], arc_heading_rff_mean=angles[1:].mean(),
                arc_direct=scores[0], arc_rff_mean=scores[1:].mean(),
                **{f"heading_rff_{seed}": s for seed, s in zip(SEEDS, angles[1:], strict=True)},
                **{f"arc_rff_{seed}": s for seed, s in zip(SEEDS, scores[1:], strict=True)})


def run():
    model = ArcComparison()
    rows = [dict(pair=name, **compare(model, kind, amplitude, cycles))
            for name, kind, amplitude, cycles in CASES]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    for row in rows:
        print(f"{row['pair']:10}  row heading {row['row_heading']:.6f}  "
              f"row full {row['row_full']:.6f}  arc direct {row['arc_direct']:.6f}  "
              f"arc RFF {row['arc_rff_mean']:.6f}")
    return rows


def plot(rows):
    fig = Figure(figsize=(12, 6.5))
    ink, muted, blue, red = "#112d44", "#445e71", "#0068b4", "#c54914"
    fig.text(.035, .917, "One curve seen by two eyes", color=ink, fontsize=20, weight="bold")
    fig.text(.035, .856, "Both views are complete. Each pair is overlaid at the same scale.",
             color=muted, fontsize=12)
    fig.text(.035, .657, "Left eye", color=blue, fontsize=12, weight="bold")
    fig.text(.035, .606, "Right eye", color=red, fontsize=12, weight="bold")
    fig.text(.035, .531, "Dashes mark the\nright eye when the\ncurves overlap.",
             color=muted, fontsize=10, va="top", linespacing=1.4)
    for y in (.372, .306, .132):
        fig.add_artist(Line2D([.035, .969], [y, y], color="#cad8df", lw=.85))
    fig.add_artist(Line2D([.619, .619], [.138, .795], color="#cad8df", lw=.85))
    fields = [( .339, "Peak offset (px)", "peak_disparity_px"),
              ( .261, "Heading only", "arc_heading_rff_mean"),
              ( .184, "Heading + curvature", "arc_rff_mean")]
    for y, name, _ in fields:
        fig.text(.035, y, name, va="center", fontsize=11, color=ink)
    for x, case, row in zip(np.linspace(.219, .909, len(CASES)), CASES, rows, strict=True):
        name, kind, amplitude, cycles = case
        fig.text(x, .767, name, ha="center", fontsize=11, color=ink, weight="bold")
        ax = fig.add_axes([x-.045, .393, .09, .348])
        (left, _), (right, _) = views(np.linspace(0, 1, 513), kind, amplitude, cycles)
        ax.plot(*left.T, color=blue, lw=1.8)
        ax.plot(*right.T, color=red, lw=1.5, ls=(0, (3, 2)))
        ax.set(xlim=(-21, 33), ylim=(HEIGHT+2, -2), aspect="equal")
        ax.set_axis_off()
        for y, _, key in fields:
            value = row[key]
            fig.text(x, y, str(value) if key == "peak_disparity_px" else f"{value:.3f}",
                     ha="center", va="center", color=ink, fontsize=11)
    fig.text(.035, .078, "The last three offsets vary like sine waves with the same maximum slope. Each curve is 120 model pixels tall.",
             fontsize=10, color=muted)
    fig.text(.035, .032, "Scores average eight sets of 512 random Fourier features. They can exceed 1 and do not measure reported perception.",
             fontsize=10, color=muted)
    fig.savefig(OUTPUT / "comparison.png", dpi=160)


if __name__ == "__main__":
    plot(run())
