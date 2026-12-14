import io
import unittest
from zipfile import ZipFile

import numpy as np

from computationalExperiments.binocular_rivalry.public_context import (
    LEVELS, contour_code, discrepancy, predict_held_out, responses,
)


class PublicContextTests(unittest.TestCase):
    def test_no_extra_is_distinct_from_zero_and_rows_are_paired_by_filename(self):
        with ZipFile(io.BytesIO(), "w") as z:
            for i in range(9):
                z.writestr(f"test/data_single/{i}.csv", "cdt\n" + f"{i+1}\n"*6)
            for i in reversed(range(9)):
                data = "".join(f"{c},{i+c}\n"*6 for c in reversed(LEVELS))
                z.writestr(f"test/data_interference/{i}.csv", "cnd,cdt\n" + data)
            np.testing.assert_allclose(responses(z), np.arange(9)[:, None] + (1, *LEVELS))

    def test_holds_out_the_entire_condition_and_fits_each_observer_separately(self):
        x = np.arange(5)
        y = np.vstack((x + 2, 10 - x)).astype(float)
        np.testing.assert_allclose(predict_held_out(x, y), y)
        y[0, 2] = 29
        after = predict_held_out(x, y)
        self.assertAlmostEqual(after[0, 2], 4.)
        np.testing.assert_allclose(after[1], y[1])
        np.testing.assert_allclose(predict_held_out(np.ones(5), y)[:, 2], [4., 8.])

    def test_boundary_start_and_direction_are_fixed_but_image_position_matters(self):
        corners = ((0, 0), (2, 0), (2, 26), (0, 26))
        a = contour_code(corners)
        b = contour_code((corners[1:] + corners[:1])[::-1])
        np.testing.assert_allclose(a, b)
        np.testing.assert_allclose(np.linalg.norm(a, axis=1), 56.)
        self.assertAlmostEqual(discrepancy(a, a), 0.)
        self.assertGreater(discrepancy(a, contour_code(tuple((x+12, y) for x, y in corners))), .5)
