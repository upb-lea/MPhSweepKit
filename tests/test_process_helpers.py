import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mphsweepkit.process_fields import plot_grid_of_fields
from mphsweepkit.process_helpers import get_geom_param_from_idx


class GeometryParameterTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            {
                "geometry_idx": [0, 0, 1, 1, 2, 2],
                "w": [2, 2, 5, 5, 10, 10],
            }
        )

    def test_grid_row_labels_use_geometry_indices(self):
        labels = [
            f"w = {get_geom_param_from_idx(self.data, idx, 'w')} mm"
            for idx in (0, 1, 2)
        ]
        field = pd.DataFrame(
            {"x": [0, 1, 0], "y": [0, 0, 1], "value": [1, 2, 3]}
        )
        fig, axes, _ = plot_grid_of_fields(
            [field] * 3, labels, ["value"], ["field"]
        )
        self.addCleanup(plt.close, fig)
        self.assertEqual(
            [axes[row, 0].texts[0].get_text() for row in range(3)],
            ["w = 2.0 mm", "w = 5.0 mm", "w = 10.0 mm"],
        )

    def test_missing_geometry_does_not_match_dataframe_index(self):
        with self.assertRaises(KeyError):
            get_geom_param_from_idx(self.data, 5, "w")

    def test_geometry_lookup_ignores_dataframe_index(self):
        data = self.data.set_axis([10, 11, 12, 13, 14, 15])
        self.assertEqual(get_geom_param_from_idx(data, 1, "w"), 5.0)


if __name__ == "__main__":
    unittest.main()
