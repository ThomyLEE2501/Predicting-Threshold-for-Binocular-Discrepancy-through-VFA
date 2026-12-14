"""Can an observer's first loss of a single percept be predicted on a new shape?

Without --trials this generates only stimulus calculations and a conditional
example. See fusion_transfer.md for the measurement and validation protocol.
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from .retinal_position import OUTPUT as POSITION_OUTPUT, SEEDS, compare, features


OUTPUT = POSITION_OUTPUT.parent / "fusion_transfer"
HALF_SIZE = 60.
WIDTH = 4.
LEVELS = np.arange(0., 12.01, .5)
FAMILY = {"square": "squares", "diamond": "squares", "circle": "circles",
          "octagon": "octagons", "cross": "crosses"}
MODELS = ("rff", "direct", "peak", "rms")


def outline(shape):
    """Closed, clockwise in image coordinates, starting at top center."""
    if shape == "circle":
        theta = np.linspace(0, 2*np.pi, 1025)
        points = np.column_stack((np.sin(theta), -np.cos(theta)))
        points[-1] = points[0]
        return points * HALF_SIZE
    k = np.sqrt(2)-1
    a = 1/3
    vertices = {
        "square": [(0,-1), (1,-1), (1,1), (-1,1), (-1,-1)],
        "diamond": [(0,-1), (1,0), (0,1), (-1,0)],
        "octagon": [(0,-1), (k,-1), (1,-k), (1,k), (k,1), (-k,1), (-1,k), (-1,-k), (-k,-1)],
        "cross": [(0,-1), (a,-1), (a,-a), (1,-a), (1,a), (a,a), (a,1),
                  (-a,1), (-a,a), (-1,a), (-1,-a), (-a,-a), (-a,-1)],
    }[shape]
    v = HALF_SIZE * np.array(vertices)
    segments = [np.linspace(p, q, 64, endpoint=False) for p, q in zip(v, np.roll(v, -1, axis=0))]
    return np.vstack([*segments, v[0]])


def stimulus(shape, peak):
    """Opposite vertical distortions, with max difference 'peak' in model pixels."""
    xy = outline(shape)
    warp = xy[:, 0] * xy[:, 1]
    offset = np.zeros_like(xy)
    offset[:, 1] = .5 * peak * warp / np.max(abs(warp))
    return xy + offset, xy - offset


def discrepancies(shape, peak):
    left, right = stimulus(shape, peak)
    result = compare(features(left, WIDTH), features(right, WIDTH), soft=True)
    # Mean squared displacement integrated by length on the undistorted contour.
    ds = np.linalg.norm(np.diff((left+right)/2, axis=0), axis=1)
    dy2 = (left[:, 1]-right[:, 1])**2
    rms = np.sqrt(np.average((dy2[1:]+dy2[:-1])/2, weights=ds))
    return dict(shape=shape, family=FAMILY[shape], peak=peak, rms=rms,
                rff=1-result["rff_mean"], direct=1-result["direct"],
                **{f"seed_{s}": 1-result[f"seed_{s}"] for s in SEEDS})


def write_rows(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build():
    rows = [discrepancies(shape, peak) for shape in FAMILY for peak in LEVELS]
    write_rows(OUTPUT / "discrepancies.csv", rows)
    return rows


def lookup(rows):
    """One monotonic discrepancy curve per model and stimulus."""
    curves = {}
    for shape in FAMILY:
        subset = [r for r in rows if r["shape"] == shape]
        if not np.array_equal([r["peak"] for r in subset], LEVELS):
            raise ValueError(f"Missing or unordered stimulus levels for {shape}")
        for model in MODELS:
            values = np.array([r[model] for r in subset])
            if not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
                raise ValueError(f"{model} is not strictly increasing for {shape}")
            values[0] = 0.  # Identical images. Remove floating point roundoff.
            curves[shape, model] = values
    return curves


def read_trials(path):
    """One row per ascending ramp. Never treat its intermediate frames as trials."""
    runs = defaultdict(lambda: defaultdict(list))
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            who, shape, repeat = (row[k].strip() for k in ("observer", "shape", "repeat"))
            key = who, shape, repeat
            if not who or not repeat or shape not in FAMILY or key in seen:
                raise ValueError(f"Invalid or duplicate run {key}")
            seen.add(key)
            outcome = row["outcome"].strip()
            peak = float(row["peak_px"])
            if outcome == "limit" and peak == LEVELS[-1]:
                peak = np.inf  # Still single at the last level.
            elif outcome not in {"double", "alternating", "mixed"} or peak not in LEVELS[1:]:
                raise ValueError(f"Invalid endpoint for {key}")
            runs[who][shape].append(peak)
    if not runs:
        raise ValueError("No observations supplied")
    return runs


def first_half(runs):
    """First level at which at least half the ramps have ended, or infinity."""
    return sorted(runs)[(len(runs)-1)//2]


def predict(curves, train, target, model):
    """The target's entire family must have been withheld from calibration."""
    if not train or any(FAMILY[s] == FAMILY[target] for s in train):
        raise ValueError("Require independent training shapes outside the held-out family")
    if not np.isfinite(list(train.values())).all():
        return None, "training_limit"
    cutoff = np.median([np.interp(peak, LEVELS, curves[s, model]) for s, peak in train.items()])
    target_curve = curves[target, model]
    if cutoff > target_curve[-1]:
        return cutoff, "above_limit"
    return cutoff, float(np.interp(cutoff, target_curve, LEVELS))


def evaluate(curves, participants, calibrate_on=None):
    """With a fixed training list, every test family uses the very same cutoff."""
    rows = []
    for observer, runs in participants.items():
        thresholds = {s: first_half(v) for s, v in runs.items()}
        if calibrate_on and not set(calibrate_on).issubset(thresholds):
            raise ValueError(f"Missing requested training shapes for {observer}")
        training_families = {FAMILY[s] for s in (calibrate_on or [])}
        if training_families and all(FAMILY[s] in training_families for s in thresholds):
            raise ValueError(f"No independent test shapes for {observer}")
        for target, observed in thresholds.items():
            if FAMILY[target] in training_families:
                continue
            train = {s: p for s, p in thresholds.items() if FAMILY[s] != FAMILY[target]
                     and (not calibrate_on or s in calibrate_on)}
            if not train:
                raise ValueError(f"Need at least two shape families for {observer}")
            for model in MODELS:
                cutoff, prediction = predict(curves, train, target, model)
                error = (abs(prediction-observed) if np.isfinite(observed)
                         and isinstance(prediction, float) else None)
                rows.append(dict(observer=observer, held_out=FAMILY[target], shape=target,
                                 train_shapes=" ".join(sorted(train)), model=model, cutoff=cutoff,
                                 predicted_px=prediction, observed_px=observed if np.isfinite(observed)
                                 else "above_limit", absolute_error_px=error))
    return rows


def example(curves):
    """Conditional forecasts only. No measured or simulated participant responses."""
    return [dict(assumed_square_px=6., target=shape, model=model,
                 predicted_px=predict(curves, {"square": 6.}, shape, model)[1])
            for shape in FAMILY if FAMILY[shape] != FAMILY["square"] for model in MODELS]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, help="Local CSV of repeated first-break reports")
    parser.add_argument("--calibrate-on", nargs="+", choices=list(FAMILY),
                        help="Use only these training shapes and exclude their families from testing")
    args = parser.parse_args()
    if args.calibrate_on and not args.trials:
        parser.error("--calibrate-on requires --trials")
    trials = read_trials(args.trials) if args.trials else None
    mapping = lookup(build())
    write_rows(OUTPUT / "conditional_example.csv", example(mapping))
    if trials is not None:
        split = "fixed" if args.calibrate_on else "by_family"
        report = OUTPUT / "participant_sessions" / f"held_out_{split}.csv"
        write_rows(report, evaluate(mapping, trials, args.calibrate_on))
        print(report)
    else:
        print("Model curves and conditional example only. No behavioral observations supplied.")
