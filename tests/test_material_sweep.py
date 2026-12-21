import unittest
from unittest.mock import Mock, patch

from mphsweepkit.sweep import CascadedSweepModel


class MaterialSweepTests(unittest.TestCase):
    def setUp(self):
        self.node = Mock()
        self.node.type.return_value = "MaterialSweep"
        self.node.property.return_value = ["matsw.comp1.core1"]
        self.sweep = CascadedSweepModel.__new__(CascadedSweepModel)
        self.sweep.sweep_loop_levels = ["Material Sweep"]
        self.sweep.sweep_loop_nodes = [self.node]
        self.sweep._get_switch_material_names = Mock(return_value=["N95", "N49", "3F46"])
        self.sweep._update_data_from_model = Mock()
        self.sweep.add_numbering_of_geometries_to_input_data = Mock()

    def test_labels_are_resolved_in_requested_order(self):
        with patch("mphsweepkit.sweep.set_material_sweep") as setter:
            self.sweep.set_material_sweep("Material Sweep", ["3F46", "N95"])
        self.assertEqual(setter.call_args.kwargs["material_names"], ["matsw.comp1.core1"])
        self.assertEqual(setter.call_args.kwargs["material_values"][0].tolist(), [3, 1])
        self.sweep._update_data_from_model.assert_called_once()

    def test_unknown_or_ambiguous_label_does_not_change_node(self):
        with patch("mphsweepkit.sweep.set_material_sweep") as setter:
            with self.assertRaisesRegex(ValueError, "not in switch"):
                self.sweep.set_material_sweep("Material Sweep", ["missing"])
            self.sweep._get_switch_material_names.return_value = ["N49", "N49"]
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                self.sweep.set_material_sweep("Material Sweep", ["N49"])
            setter.assert_not_called()

    def test_multiple_switches_and_legacy_numeric_interface_are_rejected(self):
        self.node.property.return_value = ["matsw.comp1.a", "matsw.comp1.b"]
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.sweep.set_material_sweep("Material Sweep", ["N49"])
        with self.assertRaises(TypeError):
            self.sweep.set_material_sweep(
                "Material Sweep", ["matsw.comp1.a"], material_values=[[1]]
            )


if __name__ == "__main__":
    unittest.main()
