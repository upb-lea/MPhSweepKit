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

    def test_multiple_switches_use_qualified_names_and_support_sparse_pairs(self):
        self.node.property.return_value = ["matsw.comp1.a", "matsw.comp1.b"]
        self.sweep._get_switch_material_names.side_effect = lambda name: {
            "matsw.comp1.a": ["N95", "N49"],
            "matsw.comp1.b": ["N49", "3F46"],
        }[name]
        with patch("mphsweepkit.sweep.set_material_sweep") as setter:
            self.sweep.set_material_sweep(
                "Material Sweep",
                {"matsw.comp1.b": ["3F46", "N49"], "matsw.comp1.a": ["N49", "N95"]},
                sweep_type="sparse",
            )
        self.assertEqual(setter.call_args.kwargs["material_names"], ["matsw.comp1.a", "matsw.comp1.b"])
        self.assertEqual([row.tolist() for row in setter.call_args.kwargs["material_values"]], [[2, 1], [2, 1]])
        self.assertEqual(setter.call_args.kwargs["sweep_type"], "sparse")

    def test_incomplete_or_unequal_pairs_do_not_change_model(self):
        self.node.property.return_value = ["matsw.comp1.a", "matsw.comp1.b"]
        with patch("mphsweepkit.sweep.set_material_sweep") as setter:
            with self.assertRaisesRegex(ValueError, "mapping"):
                self.sweep.set_material_sweep("Material Sweep", ["N49"])
            with self.assertRaisesRegex(ValueError, "Expected"):
                self.sweep.set_material_sweep("Material Sweep", {"matsw.comp1.a": ["N49"]})
            with self.assertRaisesRegex(ValueError, "equally many"):
                self.sweep.set_material_sweep(
                    "Material Sweep",
                    {"matsw.comp1.a": ["N49"], "matsw.comp1.b": ["N49", "N95"]},
                    sweep_type="sparse",
                )
            setter.assert_not_called()

    def test_cartesian_switches_allow_different_selection_lengths(self):
        self.node.property.return_value = ["matsw.comp1.a", "matsw.comp1.b"]
        with patch("mphsweepkit.sweep.set_material_sweep") as setter:
            self.sweep.set_material_sweep(
                "Material Sweep",
                {"matsw.comp1.a": ["N95", "N49"], "matsw.comp1.b": ["3F46"]},
            )
        self.assertEqual([row.tolist() for row in setter.call_args.kwargs["material_values"]], [[1, 2], [3]])
        self.assertEqual(setter.call_args.kwargs["sweep_type"], "filled")

    def test_material_resolution_requires_scope_for_duplicate_labels(self):
        first, second = Mock(), Mock()
        first.label.return_value = second.label.return_value = "N49"
        features_a, features_b = Mock(), Mock()
        features_a.tags.return_value = features_b.tags.return_value = ["mat7"]
        features_a.get.return_value, features_b.get.return_value = first, second
        switch_a, switch_b = Mock(), Mock()
        switch_a.label.return_value, switch_b.label.return_value = "A", "B"
        switch_a.feature.return_value, switch_b.feature.return_value = features_a, features_b
        materials = Mock()
        materials.tags.return_value = ["a", "b"]
        materials.get.side_effect = {"a": switch_a, "b": switch_b}.get
        self.sweep._get_component_materials = Mock(return_value=materials)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.sweep._resolve_material("N49")
        self.assertIs(self.sweep._resolve_material("N49", switch_tag="b"), second)

    def test_legacy_numeric_interface_is_rejected(self):
        with self.assertRaises(TypeError):
            self.sweep.set_material_sweep(
                "Material Sweep", ["matsw.comp1.a"], material_values=[[1]]
            )


if __name__ == "__main__":
    unittest.main()
