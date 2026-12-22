import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from mphsweepkit import MaterialOperatingPoint
from mphsweepkit.arbitrary_sweep import _frequency_expression


ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "examples" / "studies" / "toroid_cross_section" / "toroid_sweep.py"
spec = importlib.util.spec_from_file_location("toroid_sweep", path)
assert spec is not None and spec.loader is not None
toroid = importlib.util.module_from_spec(spec)
spec.loader.exec_module(toroid)


class ToroidSweepTests(unittest.TestCase):
    def test_material_setup_enables_linear_extrapolation_for_both_functions(self):
        csm = Mock()
        properties = {}
        csm.get_material_function_overview.return_value = pd.DataFrame(
            [{"function_tag": "int1", "type": "Interpolation"}]
        )

        def set_property(material, tag, name, value, group):
            properties.setdefault((material, group), {})[name] = value

        csm.set_material_function_property.side_effect = set_property
        csm.get_material_function_properties.side_effect = (
            lambda material, tag, group: properties[(material, group)]
        )
        toroid.configure_materials(csm, ROOT / "examples" / "materials")
        for material in toroid.MATERIAL_FILES:
            for group in ("MagneticLosses", "DielectricLoss"):
                self.assertEqual(properties[(material, group)]["extrap"], "linear")

    def test_material_groups_use_common_grid_bounds(self):
        points = toroid.prepare_points(ROOT / "examples" / "materials")
        self.assertEqual(len(points) * len(toroid.GEOMETRIES_MM), 480)
        expected = {
            "N95 (LEA_MTB)": (32, 750_000),
            "N49 (LEA_MTB)": (48, 1_200_000),
            "3F46 (LEA_MTB)": (80, 2_000_000),
        }
        for material, (count, maximum) in expected.items():
            selected = [point for point in points if point.material == material]
            fluxes, frequencies, temperature = toroid.group_values(points, material)
            self.assertEqual(len(selected), count)
            self.assertEqual(fluxes, [25, 50, 75, 100])
            self.assertEqual(max(frequencies), maximum)
            self.assertEqual(temperature, 60)

    def test_arbitrary_plan_keeps_each_material_frequency_range_per_geometry(self):
        points = toroid.prepare_points(ROOT / "examples" / "materials")
        plan = toroid.prepare_arbitrary_plan(points, toroid.GEOMETRIES_MM)
        rows = plan.input_data()
        self.assertEqual(len(rows), 480)
        self.assertIn("range(", _frequency_expression(plan))
        self.assertEqual([len(geometry.cases) for geometry in plan.geometries], [12, 12, 12])
        for geometry in plan.geometries:
            frequencies = {}
            for case in geometry.cases:
                frequencies.setdefault(case.material, set()).update(case.frequencies)
            self.assertEqual(max(frequencies["N95 (LEA_MTB)"]), 750)
            self.assertEqual(max(frequencies["N49 (LEA_MTB)"]), 1200)
            self.assertEqual(max(frequencies["3F46 (LEA_MTB)"]), 2000)

    def test_ragged_or_duplicate_group_is_rejected(self):
        points = [
            MaterialOperatingPoint("N95", 25, 100_000, 60),
            MaterialOperatingPoint("N95", 25, 200_000, 60),
            MaterialOperatingPoint("N95", 50, 100_000, 60),
        ]
        with self.assertRaisesRegex(ValueError, "rectangular"):
            toroid.group_values(points, "N95")
        points.append(MaterialOperatingPoint("N95", 50, 200_000, 60))
        points.append(points[0])
        with self.assertRaisesRegex(ValueError, "rectangular"):
            toroid.group_values(points, "N95")

    def test_solution_parameters_and_temperature_must_match_each_row(self):
        columns = pd.MultiIndex.from_tuples(
            [(name, unit, "Sweep") for name, unit in [
                ("h_c", "mm"), ("d_o", "mm"), ("d_i", "mm"),
                ("b_mean", "mT"), ("freq", "kHz"),
            ]]
        )
        frame = pd.DataFrame([[10, 14, 10, 25, 100], [10, 14, 10, 25, 200]], columns=columns)
        csm = Mock()
        csm.input_data = frame
        values = {column[0]: frame[column].to_numpy() for column in columns}
        values["core_temperature"] = np.array([60, 60])
        csm.model.evaluate.side_effect = lambda name, **kwargs: values[name]
        toroid.verify_solution(csm, 60)
        values["freq"] = np.array([200, 100])
        with self.assertRaisesRegex(ValueError, "freq"):
            toroid.verify_solution(csm, 60)
        values["freq"] = np.array([100, 200])
        values["core_temperature"] = np.array([60, 61])
        with self.assertRaisesRegex(ValueError, "temperatures"):
            toroid.verify_solution(csm, 60)

    def test_solve_group_configures_only_requested_pairs_and_preserves_existing(self):
        points = [
            MaterialOperatingPoint("N95 (LEA_MTB)", 25, frequency, 60)
            for frequency in [100_000, 200_000]
        ] + [MaterialOperatingPoint("N49 (LEA_MTB)", 25, 300_000, 60)]
        columns = pd.MultiIndex.from_tuples(
            [(name, unit, "Sweep") for name, unit in [
                ("h_c", "mm"), ("d_o", "mm"), ("d_i", "mm"),
                ("b_mean", "mT"), ("freq", "kHz"),
            ]]
        )
        csm = Mock()
        csm.input_data = pd.DataFrame(
            [[10, 14, 10, 25, 100], [10, 14, 10, 25, 200]], columns=columns
        )
        model = Mock()
        csm.model = model
        values = {column[0]: csm.input_data[column].to_numpy() for column in columns}
        values["core_temperature"] = np.array([60, 60])
        model.evaluate.side_effect = lambda name, **kwargs: values[name]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(toroid.msk, "CascadedSweepModel", return_value=csm):
                group = toroid.solve_group(model, root, "N95 (LEA_MTB)", points, [(10, 14, 10)], {})
                csm.set_material_sweep.assert_called_once_with("Material Sweep", ["N95 (LEA_MTB)"])
                csm.set_frequency_sweep.assert_called_once_with("Frequency Sweep", [100, 200], "kHz")
                csm.simulate.assert_called_once()
                csm.save_global_data.assert_called_once()
                self.assertEqual(group, root / "N95")
                with self.assertRaises(FileExistsError):
                    toroid.solve_group(model, root, "N95 (LEA_MTB)", points, [(10, 14, 10)], {})
                csm.simulate.assert_called_once()

    def test_failed_group_does_not_save_results(self):
        points = [MaterialOperatingPoint("N95 (LEA_MTB)", 25, 100_000, 60)]
        columns = pd.MultiIndex.from_tuples(
            [(name, unit, "Sweep") for name, unit in [
                ("h_c", "mm"), ("d_o", "mm"), ("d_i", "mm"),
                ("b_mean", "mT"), ("freq", "kHz"),
            ]]
        )
        csm = Mock()
        csm.input_data = pd.DataFrame([[10, 14, 10, 25, 100]], columns=columns)
        csm.simulate.side_effect = RuntimeError("interpolation out of range")
        model = Mock()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(toroid.msk, "CascadedSweepModel", return_value=csm):
                with self.assertRaisesRegex(RuntimeError, "interpolation out of range"):
                    toroid.solve_group(model, Path(directory), "N95 (LEA_MTB)", points, [(10, 14, 10)], {})
        model.save.assert_not_called()
        csm.save_global_data.assert_not_called()

    def test_field_headers_must_match_geometry_and_row_order(self):
        names = ["geometry_idx", "internal_idx", "h_c", "d_o", "d_i", "b_mean", "freq"]
        columns = pd.MultiIndex.from_tuples([(name, "", "Sweep") for name in names])
        frame = pd.DataFrame(
            [[0, 0, 10, 14, 10, 25, 100], [0, 1, 10, 14, 10, 25, 200],
             [1, 0, 10, 20, 10, 25, 100], [1, 1, 10, 20, 10, 25, 200]],
            columns=columns,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, diameter in enumerate([14, 20]):
                path = root / f"geometry_{index}_B.txt"
                path.write_text(
                    f"% r z expr @ freq=100, d_o={diameter} "
                    f"expr @ freq=200, d_o={diameter}\n", encoding="utf-8"
                )
            toroid.verify_field_exports(frame, root, "", ["B"])
            (root / "geometry_1_B.txt").write_text(
                "% r z expr @ freq=200, d_o=20 expr @ freq=100, d_o=20\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "freq field-column values"):
                toroid.verify_field_exports(frame, root, "", ["B"])
            (root / "geometry_1_B.txt").write_text(
                "% r z expr @ freq=100 expr @ freq=200\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "missing d_o"):
                toroid.verify_field_exports(frame, root, "", ["B"])


if __name__ == "__main__":
    unittest.main()
