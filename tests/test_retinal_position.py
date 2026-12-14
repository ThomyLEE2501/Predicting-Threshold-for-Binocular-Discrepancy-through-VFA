import unittest

import numpy as np

from computationalExperiments.binocular_rivalry.retinal_position import (
    CENTERS, GRID, QUAD, SHIFTS, angles, compare, features, normalize, square_search,
)
from computationalExperiments.binocular_rivalry.whole_curve import views
from computationalExperiments.recovery_from_grayscale_quantization.continuous_arc import (
    ArcComparison, DIMENSION, SEEDS, spline_features,
)


class RetinalPositionTests(unittest.TestCase):
    def test_original_pointwise_comparison_and_shift_cost(self):
        model = ArcComparison()
        (left, _), (right, _) = views(GRID, "shift", 4, 0)
        expected = QUAD @ model.pointwise_scores(spline_features(left, GRID),
                                                spline_features(right, GRID))
        old = compare(features(left, soft=False), features(right, soft=False), soft=False)
        np.testing.assert_allclose([old["direct"], *[old[f"seed_{s}"] for s in SEEDS]],
                                   expected, atol=1e-12, rtol=0)
        new = compare(features(left, 4, soft=False), features(right, 4, soft=False), soft=False)
        self.assertAlmostEqual(new["direct"], np.exp(-.5))
        a, b = features(left, 4), features(right, 4)
        np.testing.assert_allclose(a[:, :4], b[:, :4], atol=1e-9)
        np.testing.assert_allclose(a[:, 4]-b[:, 4], 1.)
        self.assertAlmostEqual(compare(a, b, soft=True)["direct"],
                               compare(a+[0, 0, 0, 0, 3, 1], b+[0, 0, 0, 0, 3, 1],
                                       soft=True)["direct"])

    def test_shuffled_rows_and_eye_swap(self):
        panels = CENTERS.copy()
        panels[1] = panels[1, [2, 0, 1]]
        scores = square_search(panels)
        np.testing.assert_allclose(square_search(panels[::-1]), scores.transpose(1, 0, 2, 3)[:, :, ::-1],
                                   atol=1e-12)
        for i, j in enumerate([1, 2, 0]):
            peaks = np.isclose(scores[i], 1., rtol=0, atol=1e-10)
            np.testing.assert_array_equal(peaks.sum(axis=(0, 1)), np.ones(len(SEEDS)))
            ref = panels[0, i, 0] - panels[1, j, 0]
            self.assertTrue(peaks[j, SHIFTS == ref].all())

    def test_axes_in_isolation(self):
        shifts = np.array([-6.5, -1.5, 2.5])
        neither = square_search(CENTERS, axes=(0, 0), shifts=shifts)
        np.testing.assert_allclose(neither, 1., atol=1e-12)
        y_only = square_search(CENTERS, axes=(0, 1), shifts=shifts)
        np.testing.assert_allclose(np.ptp(y_only, axis=2), 0., atol=1e-12)
        x_only = square_search(CENTERS, axes=(1, 0))
        np.testing.assert_allclose(x_only.max(axis=2), 1., atol=1e-12)

    def test_phase_shift_matches_reencoding(self):
        outline = 10.*np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]])

        def encode(offset):
            code = QUAD @ np.cos(angles(features(outline + offset, 4)))
            return normalize(code.reshape(len(SEEDS), DIMENSION))

        a = encode(CENTERS[0, 0] - [.5, 0])
        b = encode(CENTERS[1, 1] + [.5, 0])
        actual = square_search(CENTERS, shifts=np.array([1.]))[0, 1, 0]
        np.testing.assert_allclose(actual, (a*b).sum(axis=1), atol=1e-12)
