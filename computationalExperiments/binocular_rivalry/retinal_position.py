"""Test image coordinates separately from distance along a contour.

Run from the project root with
    python -m computationalExperiments.binocular_rivalry.retinal_position
Pass --screenshot PATH to remeasure the supplied stereo figure.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from contour_models.local_curve_vsa import LocalCurveVSA
from computationalExperiments.recovery_from_grayscale_quantization.continuous_arc import (
    DIMENSION, INTERVALS, SEEDS, spline_features,
)
from computationalExperiments.recovery_from_grayscale_quantization.local_score_variants import POSITION_WIDTH
from .whole_curve import CASES, OUTPUT as CURVE_OUTPUT, views

OUTPUT = CURVE_OUTPUT.parent / "retinal_position"
WIDTHS = (2., 4., 8., 16.)
GRID = np.linspace(0, 1, INTERVALS + 1)
QUAD = np.ones_like(GRID) / INTERVALS
QUAD[[0, -1]] *= .5
SHIFTS = np.arange(-10., 10.01, .25)
# White centers relative to their own green frames, in screenshot pixels.
# Left and right here always refer to the printed panels, not a viewing method.
CENTERS = np.array([[[1., -30.5], [-1., -2.], [-3.5, 27.]],
                    [[-1.5, -30.5], [.5, -2.], [3., 27.]]])
LABELS = ("top", "middle", "bottom")


def measure(path):
    """Read the six white interiors and frame bounds without saving image content."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read screenshot {path}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(float)

    def boxes(mask):
        stats = cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2][1:]
        return [(np.array([x, y]) + (np.array([w, h])-1)/2, w, h)
                for x, y, w, h, area in stats if area > 250]

    panels = []
    for center, w, h in boxes(abs(rgb - [81, 192, 174]).max(axis=2) < 22):
        if not (120 <= w <= 140 and 120 <= h <= 140):
            continue
        inside = [p-center for p, u, v in boxes(rgb.min(axis=2) > 235)
                  if 17 <= u <= 23 and 17 <= v <= 23 and np.all(abs(p-center) < [w/2, h/2])]
        if len(inside) == 3:
            panels.append((center[0], sorted(inside, key=lambda p: p[1])))
    if len(panels) != 2:
        raise ValueError("Expected the two green frames from the original 1171 by 642 screenshot")
    return np.array([rows for _, rows in sorted(panels, key=lambda panel: panel[0])])


def projections():
    """Preserve the old geometry, arc parameter and phases in both comparisons."""
    codes = [LocalCurveVSA(DIMENSION, s, position_width=POSITION_WIDTH) for s in SEEDS]
    xy = [np.random.default_rng([s, 751]).normal(size=(2, DIMENSION)) for s in SEEDS]
    weights = np.hstack([np.vstack((code.projection, p)) for code, p in zip(codes, xy)])
    return weights, np.hstack([code.phase for code in codes])


WEIGHTS, PHASE = projections()


def features(points, width=None, *, soft=True):
    """Columns are scaled heading, curvature, arc parameter, x and y.

    Zeroing a column omits its contribution without changing other random weights.
    The first of the seven original samples had parameter index zero.
    """
    geometry, xy = spline_features(points, GRID, return_xy=True)
    s = (8*GRID - 1) / POSITION_WIDTH if soft else np.zeros_like(GRID)
    if width is not None and (not np.isfinite(width) or width <= 0):
        raise ValueError("Image position width must be positive and finite")
    return np.column_stack((geometry, s, xy/width if width is not None else np.zeros_like(xy)))


def angles(f):
    return np.einsum("ij,jk->ik", f, WEIGHTS) + PHASE


def normalize(code):
    return code / np.linalg.norm(code, axis=-1, keepdims=True)


def compare(a, b, *, soft):
    """Return the direct Gaussian target and eight matched Fourier estimates."""
    if soft:
        # Compare all pairs with Gaussian weighting in the arc parameter.
        def kernel(x, y):
            return np.einsum("i,ij,j->", QUAD, np.exp(-.5*cdist(x, y, "sqeuclidean")), QUAD)

        def code(x):
            bundle = np.einsum("i,ij->j", QUAD, np.cos(angles(x)))
            return normalize(bundle.reshape(len(SEEDS), DIMENSION))

        direct = kernel(a, b) / np.sqrt(kernel(a, a)*kernel(b, b))
        rff = (code(a)*code(b)).sum(axis=1)
    else:
        # The prior whole-curve calculation pairs equal arc fractions exactly.
        direct = QUAD @ np.exp(-.5*np.square(a-b).sum(axis=1))
        local = np.cos(angles(a))*np.cos(angles(b))
        rff = 2*np.einsum("i,ij->j", QUAD, local).reshape(len(SEEDS), DIMENSION).mean(axis=1)
    return dict(direct=direct, rff_mean=rff.mean(),
                **{f"seed_{s}": value for s, value in zip(SEEDS, rff, strict=True)})


def curves():
    for name, kind, amp, cycles in CASES:
        (left, _), (right, _) = views(GRID, kind, amp, cycles)
        for soft in (True, False):
            for width in (None, *WIDTHS):
                a, b = (features(p, width, soft=soft) for p in (left, right))
                yield dict(pair=name, parameter="weighted" if soft else "equal",
                           width_px=width, **compare(a, b, soft=soft))


def square_search(centers, width=4., axes=(1, 1), shifts=SHIFTS):
    """Score every pairing and signed horizontal offset using normalized 512-D codes.

    Use the same 20 px square at each measured center to isolate position.
    Translate the panels by -d/2 and +d/2, leaving their midpoint fixed.
    """
    template = 10.*np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]])
    base = features(template, width)
    base[:, 4:] *= axes
    theta = angles(base)
    # Translation adds a constant phase to each coordinate. Factor it out of
    # the integral so every shift reuses the same two sums over the template.
    cosine = np.einsum("i,ij->j", QUAD, np.cos(theta))
    sine = np.einsum("i,ij->j", QUAD, np.sin(theta))

    def codes(panel, sign):
        where = panel[:, None, :] + sign*shifts[None, :, None]*[.5, 0.]
        offset = np.einsum("ijk,kl->ijl", where*axes/width, WEIGHTS[4:])
        code = cosine*np.cos(offset) - sine*np.sin(offset)
        return normalize(code.reshape(len(panel), len(shifts), len(SEEDS), DIMENSION))

    return np.einsum("idsk,jdsk->ijds", codes(centers[0], -1), codes(centers[1], 1))


def squares(centers):
    # No row constraint. The ordering of either array does not enter scoring.
    for axes, name in [((0, 0), "neither"), ((1, 0), "x"), ((0, 1), "y"), ((1, 1), "xy")]:
        scores = square_search(centers, axes=axes)
        for i, left in enumerate(LABELS):
            for j, right in enumerate(LABELS):
                for shift, values in zip(SHIFTS, scores[i, j], strict=True):
                    yield dict(position=name, left=left, right=right, shift_px=shift,
                               rff_mean=values.mean(),
                               **{f"seed_{s}": v for s, v in zip(SEEDS, values, strict=True)})


def save(name, rows):
    with (OUTPUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(centers):
    rows = list(curves())
    scan = list(squares(centers))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    save("curves.csv", rows)
    save("search.csv", scan)
    summary = []
    for i, label in enumerate(LABELS):
        best = max((r for r in scan if r["position"] == "xy" and r["left"] == label),
                   key=lambda r: r["rff_mean"])
        a, b = centers[0, i], centers[1, LABELS.index(best["right"])]
        summary.append(dict(left=label, selected_right=best["right"], x_left=a[0], y_left=a[1],
                            x_right=b[0], y_right=b[1], midpoint_x=(a[0]+b[0])/2,
                            measured_dx=a[0]-b[0], peak_dx=best["shift_px"]))
    save("squares.csv", summary)
    return rows, scan, summary


if __name__ == "__main__":
    from .retinal_plots import plot_curves, plot_squares

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshot", type=Path)
    args = parser.parse_args()
    curves_out, scan_out, matches = run(measure(args.screenshot) if args.screenshot else CENTERS)
    plot_squares(OUTPUT, scan_out, matches)
    plot_curves(OUTPUT, curves_out)
    for row in matches:
        print(f"{row['left']} -> {row['selected_right']}, recovered offset {row['peak_dx']:+g} px")
