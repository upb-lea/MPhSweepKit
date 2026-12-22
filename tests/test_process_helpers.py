import unittest
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mphsweepkit.process_fields import plot_grid_of_fields
from mphsweepkit.process_data import DataPlot
from mphsweepkit.process_helpers import (
    get_geom_param_from_idx, get_internal_idx_from_filters, read_fields_on_geometry,
)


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


class MaterialPlotTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            {
                "geometry_idx": [0, 0],
                "internal_idx": [0, 1],
                "matsw.comp1.core1": [1, 2],
                "matsw.comp1.core1_name": ["N95", "N49"],
                "freq": [100, 100],
                "b_mean": [25, 25],
                "w": [2, 2],
                "result": [1, 2],
            }
        )

    def test_field_selection_can_require_a_unique_material(self):
        with self.assertRaisesRegex(ValueError, "Multiple matches"):
            get_internal_idx_from_filters(
                self.data, 0, {"b_mean": 25, "freq": 100}, require_unique=True
            )
        self.assertEqual(
            get_internal_idx_from_filters(
                self.data, 0,
                {"matsw.comp1.core1_name": "N49", "freq": 100},
                require_unique=True,
            ),
            [1],
        )

    def test_plot_requires_material_filter_or_grouping(self):
        plot = DataPlot(self.data, pd.DataFrame())
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        with self.assertRaisesRegex(ValueError, "Multiple materials"):
            plot.y_over_x_with_color_and_style(
                ax, y_col="result", x_col="freq", color_col="b_mean", style_col="w"
            )
        plot.y_over_x_with_color_and_style(
            ax, y_col="result", x_col="freq", color_col="b_mean",
            style_col="matsw.comp1.core1_name",
        )
        self.assertEqual(len(ax.lines), 2)


class FieldHeaderTests(unittest.TestCase):
    def test_repeated_expression_labels_keep_their_own_case_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            field = root / "geometry_0_Current Density.txt"
            field.write_text(
                "% Dimension: 2\n% Expressions: 2\n% Length unit: m\n"
                "% r z mf.normJ + mf.normD (A/m^2) @ freq=100, case_id=1 "
                "mf.normJ + mf.normD (A/m^2) @ freq=200, case_id=2\n"
                "0 0 11 22\n",
                encoding="utf-8",
            )
            frame, _ = read_fields_on_geometry(
                "", "Current Density", 0, target_length_unit="mm", path2field_data=root
            )
        self.assertIn("freq=100, case_id=1", frame.columns[2])
        self.assertIn("freq=200, case_id=2", frame.columns[3])
        self.assertEqual(frame.iloc[0, 2:].tolist(), [11, 22])


if __name__ == "__main__":
    unittest.main()
