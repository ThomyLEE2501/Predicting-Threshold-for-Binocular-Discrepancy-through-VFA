import tempfile
from pathlib import Path
import unittest

import numpy as np

from computationalExperiments.binocular_rivalry.fusion_transfer import (
    FAMILY, LEVELS, MODELS, discrepancies, evaluate, first_half, lookup, outline,
    predict, read_trials, stimulus,
)


class FusionTransferTests(unittest.TestCase):
    def setUp(self):
        # Linear test functions with known inverses, independent of the RFF model.
        self.curves = {(shape, m): LEVELS*(2. if shape == "circle" and m == "rff" else 1.)
                       for shape in FAMILY for m in MODELS}

    def test_same_peak_and_same_average_outline(self):
        for shape in FAMILY:
            left, right = stimulus(shape, 6.)
            np.testing.assert_allclose((left+right)/2, outline(shape), atol=1e-12)
            np.testing.assert_array_equal(left[:, 0], right[:, 0])
            self.assertAlmostEqual(np.abs(left-right).max(), 6.)
            np.testing.assert_array_equal(left[0], left[-1])
        discrepancies_at_zero = discrepancies("square", 0.)
        for model in MODELS:
            self.assertAlmostEqual(discrepancies_at_zero[model], 0.)

    def test_entire_family_and_other_people_are_hidden(self):
        data = {"a": {"square": [4, 5, 6], "diamond": [6], "circle": [3], "cross": [8]},
                "b": {"square": [1], "cross": [2]}}

        def target():
            return next(r for r in evaluate(self.curves, data)
                        if r["observer"] == "a" and r["model"] == "rff" and r["shape"] == "square")

        before = target()
        data["a"]["square"] = [11]
        data["a"]["diamond"] = [12]
        data["b"]["cross"] = [12]
        after = target()
        self.assertEqual(after["train_shapes"], "circle cross")
        self.assertEqual(before["predicted_px"], 7.)
        self.assertEqual(after["predicted_px"], before["predicted_px"])
        self.assertNotEqual(before["absolute_error_px"], after["absolute_error_px"])
        with self.assertRaises(ValueError):
            predict(self.curves, {"diamond": 6}, "square", "rff")

    def test_csv_and_limits(self):
        header = "observer,shape,repeat,outcome,peak_px\n"
        cases = ("p,circle,1,double,8\np,circle,2,alternating,9\np,circle,3,limit,12\n"
                 "p,cross,1,limit,12\n")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.csv"
            path.write_text(header + cases)
            data = read_trials(path)
            self.assertEqual(first_half(data["p"]["circle"]), 9)
            self.assertTrue(np.isinf(first_half(data["p"]["cross"])))
            rows = [r for r in evaluate(self.curves, data) if r["model"] == "rff"]
            self.assertEqual([r["predicted_px"] for r in rows], ["training_limit", "above_limit"])
            self.assertTrue(all(r["absolute_error_px"] is None for r in rows))
            path.write_text(header + cases + cases)
            with self.assertRaises(ValueError):
                read_trials(path)

    def test_fixed_calibration_never_uses_any_test_family(self):
        runs = {"a": {"square": [6], "diamond": [1], "circle": [5], "cross": [10]}}
        rows = evaluate(self.curves, runs, ["square"])
        self.assertEqual({r["shape"] for r in rows}, {"circle", "cross"})
        self.assertTrue(all(r["train_shapes"] == "square" and r["cutoff"] == 6 for r in rows))
        with self.assertRaises(ValueError):
            evaluate(self.curves, runs, ["octagon"])

    def test_inverse_and_out_of_order_curves(self):
        cutoff, result = predict(self.curves, {"square": 6}, "circle", "rff")
        self.assertEqual((cutoff, result), (6, 3))
        rows = [dict(shape=s, **{m: self.curves[s, m][i] for m in MODELS})
                for s in FAMILY for i in range(len(LEVELS))]
        lookup(rows)
        rows[4]["rff"] = 0
        with self.assertRaises(ValueError):
            lookup(rows)
