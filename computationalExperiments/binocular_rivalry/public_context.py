"""Reanalyse target disappearance in Hasegawa & Kondo (2024), experiment 1.

Run from the repository root with
    python -m computationalExperiments.binocular_rivalry.public_context ARCHIVE.zip
Only the CSV tables and PNG stimuli are read. See public_context.md for sources.
"""
import argparse
import csv
from functools import lru_cache
import io
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from .retinal_position import DIMENSION, OUTPUT, QUAD, SEEDS, angles, features, normalize

DEST = OUTPUT.parent / "public_context"
LEVELS = (0, 3, 6, 9, 12)
WIDTH = 4.0
COLORS_BGR = {"target": (0, 0, 127), "vertical": (0, 0, 0), "reference": (255, 0, 0)}


def members(archive, folder, suffix):
    return {p.name: n for n in archive.namelist()
            if (p := Path(n)).parent.name == folder and p.suffix == suffix}


def responses(archive):
    """One row per matching filename. First column is the no-extra-bar condition."""
    single = members(archive, "data_single", ".csv")
    extra = members(archive, "data_interference", ".csv")
    if len(single) != 9 or single.keys() != extra.keys():
        raise ValueError("Expected nine paired observers in experiment 1")
    means = []
    for name in sorted(single):
        groups = {c: [] for c in (None, *LEVELS)}
        for path in (single[name], extra[name]):
            rows = csv.DictReader(io.StringIO(archive.read(path).decode("utf-8-sig")))
            for row in rows:
                level = int(row["cnd"]) if path == extra[name] else None
                seconds = float(row["cdt"])
                if level not in groups or not 0 <= seconds <= 30:
                    raise ValueError("Unexpected condition or disappearance time")
                groups[level].append(seconds)
        if any(len(values) != 6 for values in groups.values()):
            raise ValueError("Expected six 30-second trials per condition")
        means.append([np.mean(values) for values in groups.values()])
    return np.array(means)


@lru_cache(maxsize=64)
def contour_code(vertices):
    """Fixed rotation around each boundary, with position in shared panel coordinates."""
    p = np.array(vertices, dtype=np.int32)
    if cv2.contourArea(p, oriented=True) < 0:
        p = p[::-1]
    p = np.roll(p, -np.lexsort((p[:, 0], p[:, 1]))[0], axis=0)
    points = np.vstack((p, p[0]))
    length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    phase = angles(features(points, width=WIDTH))
    code = np.einsum("i,ij->j", QUAD, np.cos(phase))
    return length * normalize(code.reshape(len(SEEDS), DIMENSION))


def panel(image):
    """Keep the sums for each set of visible boundaries available for local comparisons."""
    h, w, _ = image.shape
    origin = np.array([w//2, h//2])
    groups = {}
    for label, color in COLORS_BGR.items():
        mask = cv2.inRange(image, color, color)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            groups[label] = sum(contour_code(tuple(map(tuple, contour[:, 0, :] - origin)))
                                for contour in contours)
    return groups


def discrepancy(a, b):
    return 1. - np.mean(np.sum(normalize(a) * normalize(b), axis=1))


def stimulus_scores(archive):
    paths = members(archive, "stereograms", ".png")

    def load(name):
        data = np.frombuffer(archive.read(paths[name]), dtype=np.uint8)
        return panel(cv2.imdecode(data, cv2.IMREAD_COLOR))

    control = load("ls.png")
    base = load("0ls.png")
    scores = []
    for level in (None, *LEVELS):
        mirrors = []
        for sign in ("", "-"):
            # No standalone PNG for the single condition. Omit the extra component.
            view = base if level is None else load(f"{sign}{level}ls.png")
            if not (np.array_equal(view["target"], base["target"]) and
                    np.array_equal(view["reference"], control["reference"])):
                raise ValueError("Expected invariant target and shared references")
            bars = view["target"] if level is None else view["target"] + view["vertical"]
            mirrors.append([
                discrepancy(view["target"], control["vertical"]),
                discrepancy(bars, control["vertical"]),
                discrepancy(bars + view["reference"], control["vertical"] + control["reference"]),
            ])
        scores.append(np.mean(mirrors, axis=0))
    return dict(zip(("rival_pair", "all_bars", "whole_display"), np.array(scores).T, strict=True))


def predict_held_out(x, y):
    """One independent linear fit per observer. Omit every trial in the test condition."""
    x = np.asarray(x, dtype=float)
    predicted = np.empty_like(y, dtype=float)
    for test in range(len(x)):
        train = np.arange(len(x)) != test
        dt = x[train] - x[train].mean()
        fit = y[:, train]
        slope = (fit @ dt) / (dt @ dt) if np.ptp(x[train]) > 1e-12 else 0.
        predicted[:, test] = fit.mean(axis=1) + slope * (x[test] - x[train].mean())
    return np.clip(predicted, 0., 30.)


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        y = responses(archive)
        scores = stimulus_scores(archive)

    offsets = 3.6 * np.array(LEVELS)
    conditions = []
    for j, c in enumerate((None, *LEVELS)):
        conditions.append(dict(
            extra_bar=c is not None, offset_arcmin="" if c is None else round(3.6*c, 1),
            mean_hidden_s=y[:, j].mean(),
            fewer_hidden_s_than_no_extra=int((y[:, j] < y[:, 0]).sum()) if j else "",
            **{name: values[j] for name, values in scores.items()}))
    models = {name: values[1:] for name, values in scores.items()}
    models["horizontal_offset"] = offsets
    evaluations = []
    for name, predictor in models.items():
        error = abs(predict_held_out(predictor, y[:, 1:]) - y[:, 1:])
        evaluations.append(dict(model=name, mean_absolute_error_s=error.mean(),
                                **{f"mae_{d:.1f}_arcmin_s": e
                                   for d, e in zip(offsets, error.mean(axis=0), strict=True)}))
    # Absence is a separate stimulus, with no defined offset. Fit the five
    # extra-bar conditions and ask whether the same mapping works without it.
    removal = []
    for name, x in scores.items():
        prediction = predict_held_out(x, y)
        actual = y[:, 0]
        removal.append(dict(model=name, predicted_no_extra_s=prediction[:, 0].mean(),
                            observed_no_extra_s=actual.mean(),
                            no_extra_mae_s=abs(prediction[:, 0]-actual).mean(),
                            underpredicted_observers=int((prediction[:, 0] < actual).sum()),
                            all_six_conditions_mae_s=abs(prediction-y).mean()))
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "conditions.csv", conditions)
    save(args.out / "held_out_offsets.csv", evaluations)
    save(args.out / "held_out_conditions.csv", removal)
    print(f"{len(y)} observers. Mean seconds hidden per condition: {y.mean(axis=0).round(3)}")
    for row in evaluations:
        print(f"{row['model']:20}  {row['mean_absolute_error_s']:.3f} s mean absolute error")


if __name__ == "__main__":
    main()
