import tempfile
import unittest
import warnings
from pathlib import Path

from mphsweepkit.pre_processing import (
    bounded_frequency_values,
    material_operating_points,
    read_material_grid_bounds,
    valid_flux_densities,
)


class MaterialGridTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.mu = self.root / "mu.txt"
        self.eps = self.root / "eps.txt"
        self.mu.write_text("%Grid\n0, 0.1, 0.2\n100000, 750000\n20, 70\n%Data\n" + ", ".join(["0"] * 12) + "\n")
        self.eps.write_text("%Grid\n100000, 750000\n30, 80\n%Data\n0, 0, 0, 0\n")

    def test_intersection_and_final_frequency_endpoint(self):
        bounds = read_material_grid_bounds(self.mu, self.eps)
        self.assertEqual(bounds.temperature_c, (30, 70))
        self.assertEqual(
            bounded_frequency_values(bounds, 100000),
            [100000, 200000, 300000, 400000, 500000, 600000, 700000, 750000],
        )

    def test_out_of_range_flux_is_reported_and_omitted(self):
        bounds = read_material_grid_bounds(self.mu, self.eps)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            selected = valid_flux_densities(bounds, [25, 250, 100], "N95")
        self.assertEqual(selected, [25, 100])
        self.assertIn("250 mT", str(caught[0].message))

    def test_invalid_or_disjoint_grid_is_rejected(self):
        self.eps.write_text("%Grid\n800000, 900000\n30, 80\n%Data\n0, 0, 0, 0\n")
        with self.assertRaisesRegex(ValueError, "no common domain"):
            read_material_grid_bounds(self.mu, self.eps)
        self.eps.write_text("%Grid\n100000, nan\n30, 80\n%Data\n0, 0, 0, 0\n")
        with self.assertRaisesRegex(ValueError, "finite"):
            read_material_grid_bounds(self.mu, self.eps)

    def test_missing_and_nonfinite_data_are_rejected(self):
        self.eps.write_text("%Grid\n100000, 750000\n30, 80\n%Data\n0, 0, 0\n")
        with self.assertRaisesRegex(ValueError, "expected 4 values"):
            read_material_grid_bounds(self.mu, self.eps)
        self.eps.write_text("%Grid\n100000, 750000\n30, 80\n%Data\n0, 0, 0, nan\n")
        with self.assertRaisesRegex(ValueError, "data must be finite"):
            read_material_grid_bounds(self.mu, self.eps)

    def test_material_points_use_each_materials_common_frequency_range(self):
        first = read_material_grid_bounds(self.mu, self.eps)
        self.eps.write_text("%Grid\n100000, 300000\n30, 80\n%Data\n0, 0, 0, 0\n")
        second = read_material_grid_bounds(self.mu, self.eps)
        points = material_operating_points({"N95": first, "N49": second}, [25, 100], 60, 100000)
        self.assertEqual(len(points), 22)
        self.assertEqual([p.frequency_hz for p in points if p.material == "N49" and p.flux_density_mt == 25], [100000, 200000, 300000])
        self.assertEqual(points[7].frequency_hz, 750000)
        with self.assertRaisesRegex(ValueError, "temperature"):
            material_operating_points({"N95": first}, [25], 80, 100000)


if __name__ == "__main__":
    unittest.main()
