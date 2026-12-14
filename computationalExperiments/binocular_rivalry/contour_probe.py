"""Does a better local join predict more joint visibility in binocular rivalry?

Run from the project root with
    python -m computationalExperiments.binocular_rivalry.contour_probe

This tests a ranking assumption on idealized line fragments. The original
gratings, noise, eye of origin and time course are absent. The gaps are in
model pixels, with no assumed conversion to degrees of visual angle.
"""
import csv
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from computationalExperiments.recovery_from_grayscale_quantization.continuous_arc import (
    ArcComparison, compare_guide_end,
)
from computationalExperiments.recovery_from_grayscale_quantization.make_outline_benchmark import ROOT
from computationalExperiments.recovery_from_grayscale_quantization.matched_chain_scores import SEEDS
from computationalExperiments.recovery_from_grayscale_quantization.pre_step5_shapes import (
    candidate_paths, halves,
)

OUTPUT = ROOT / "outputs" / "binocular_rivalry"
GAPS = (10, 20, 40)
# Left-to-right headings relative to a horizontal line between the tips.
# Average over vertical direction ambiguity, left/right swaps and mirror images.
PAIRS = {
    "Collinear": [(0, 0)],
    "Parallel": list(product((90, -90), repeat=2)),
    "Perpendicular": [(0, 90), (0, -90), (90, 0), (-90, 0)],
    "Same tilt": [(45, 45), (-45, -45)],
    "Opposite tilts": [(45, -45), (-45, 45)],
}
# Alais & Blake (1999), Experiment 1, Fig. 1B, means reported on p. 4344.
# Time both gratings were seen / time at least one was seen. No fitting.
# https://doi.org/10.1016/S0042-6989(99)00146-7
PUBLISHED = {"Collinear": .53, "Parallel": .42, "Perpendicular": .31}


def fragments(gap, left, right):
    def heading(degrees):
        angle = np.deg2rad(degrees)
        return np.array([np.cos(angle), np.sin(angle)]).round(14)

    a, b = np.zeros(2), np.array([float(gap), 0.])
    return np.stack([a, a - 12 * heading(left)]), np.stack([b, b + 12 * heading(right)])


def best_join(model, gap, left, right):
    """Return the best shape score independently for direct evaluation and each RFF draw."""
    traces = fragments(gap, left, right)
    scores = []
    paths = []
    for _, path in candidate_paths(*traces, allow_missing_cubic=True):
        # No quadratic guide. Use only the integrated reflection score.
        tips = [compare_guide_end(trace, half, None, model)[0][0]
                for trace, half in zip(traces, halves(path), strict=True)]
        scores.append(np.mean(tips, axis=0))
        paths.append(path)
    scores = np.asarray(scores)
    if not np.isfinite(scores).all():
        raise ValueError(f"Nonfinite score for {gap}, {left}, {right}")
    # Proximity is identical for all configurations at each gap.
    return scores.max(axis=0), paths[scores[:, 0].argmax()]


def run():
    model = ArcComparison()
    cases = [(gap, label, a, b) for gap in GAPS for label, pairs in PAIRS.items() for a, b in pairs]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda case: best_join(model, case[0], *case[2:]), cases))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        table = csv.writer(stream)
        table.writerow(["gap_px", "pair", "left_deg", "right_deg", "direct",
                        *(f"rff_{s}" for s in SEEDS)])
        for case, (scores, _) in zip(cases, results, strict=True):
            table.writerow([*case, *scores])

    means = {}
    examples = {}
    for gap, label in product(GAPS, PAIRS):
        rows = [r for c, r in zip(cases, results, strict=True) if c[:2] == (gap, label)]
        means[gap, label] = np.mean([scores for scores, _ in rows], axis=0)
        examples[gap, label] = rows[0][1]
        direct, *rff = means[gap, label]
        print(f"{gap:2} px  {label:14}  direct {direct:.4f}  RFF mean {np.mean(rff):.4f}")
    return means, examples


def plot(means, examples):
    """Separate the published time fractions from the uncalibrated model scores."""
    fig = Figure(figsize=(10, 6.4), facecolor="white")
    ink, muted, blue, teal = "#132c42", "#496174", "#25599a", "#006d64"
    fig.text(.045, .92, "Which fragments should be visible together?", fontsize=19,
             weight="bold", color=ink)
    fig.text(.045, .865, "Compare the order within each column. Only the blue numbers measure visibility.",
             fontsize=11, color=muted)
    fig.text(.045, .767, "Line pair", fontsize=11, color=ink, weight="bold")
    fig.text(.435, .767, "Both visible¹", fontsize=11, color=blue, weight="bold", ha="center")
    fig.text(.762, .808, "Mean RFF shape score", fontsize=11, color=teal, weight="bold", ha="center")
    columns = np.linspace(.61, .914, len(GAPS))
    for x, gap in zip(columns, GAPS, strict=True):
        fig.text(x, .76, f"{gap} px", fontsize=10, ha="center", color=teal)
    for y in (.735, .423, .195):
        fig.add_artist(Line2D([.045, .959], [y, y], color="#cbd9e0", lw=.85))
    for label, y in zip(PAIRS, (.68, .58, .48, .36, .26), strict=True):
        # One example of each condition, drawn to scale for a 20 pixel gap.
        ax = fig.add_axes([.044, y - .046, .14, .092])
        for chain in fragments(20, *PAIRS[label][0]):
            ax.plot(*chain.T, lw=3.1, color=ink, solid_capstyle="round")
        ax.plot(*examples[20, label].T, lw=1.6, color=teal, linestyle=(0, (2, 2)))
        ax.set(xlim=(-14, 34), ylim=(-14, 14), aspect="equal")
        ax.set_axis_off()
        fig.text(.196, y, label, fontsize=11, va="center", color=ink)
        human = f"{PUBLISHED[label]:.0%}" if label in PUBLISHED else "—"
        fig.text(.435, y, human, va="center", ha="center", fontsize=13, color=blue)
        for x, gap in zip(columns, GAPS, strict=True):
            estimate = means[gap, label][1:].mean()
            fig.text(x, y, f"{estimate:.3f}", va="center", ha="center", fontsize=12, color=teal)
    fig.text(.045, .14, "¹ Alais & Blake (1999), Fig. 1B. Time both gratings were seen divided by time either or both were seen.",
             fontsize=9.4, color=muted)
    fig.text(.045, .095, "Solid lines simplify the stripe orientations. Dashes show one best join from the direct calculation at 20 px.",
             fontsize=9.4, color=muted)
    fig.text(.045, .05, "Random Fourier features (RFF) approximate the direct score. The mean of eight estimates can exceed 1.",
             fontsize=9.4, color=muted)
    fig.savefig(OUTPUT / "comparison.png", dpi=160)


if __name__ == "__main__":
    plot(*run())
