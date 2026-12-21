import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import pandas as pd

from mphsweepkit.sweep import CascadedSweepModel


class MaterialSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        node = Mock()
        node.name.return_value = "Core materials"
        node.property.return_value = ["matsw.comp1.core1", "matsw.comp1.core2"]
        self.sweep = CascadedSweepModel.__new__(CascadedSweepModel)
        self.sweep.sweep_loop_nodes = [node]
        self.sweep.sweep_loop_types = ["MaterialSweep"]
        columns = pd.MultiIndex.from_tuples(
            [
                ("matsw.comp1.core1", "", "Core materials"),
                ("matsw.comp1.core2", "", "Core materials"),
            ],
            names=["name", "unit", "group"],
        )
        self.sweep.input_data = pd.DataFrame([[2, 1], [1, 2]], columns=columns)
        self.sweep.output_data = pd.DataFrame(
            index=self.sweep.input_data.index,
            columns=pd.MultiIndex.from_tuples([], names=["name", "unit", "group"]),
        )
        self.features = {
            "matsw.comp1.core1": [("a1", "N95"), ("a2", "N49")],
            "matsw.comp1.core2": [("b1", "N49"), ("b2", "3F46")],
        }
        self.sweep._get_switch_material_features = lambda parameter: self.features[parameter]
        self.sweep.model = Mock()
        self.sweep.model.evaluate.side_effect = lambda name, **kwargs: {
            "matsw.comp1.core1": [2, 1],
            "matsw.comp1.core2": [1, 2],
        }[name]
        self.sweep.solution_dataset_name = "Solution"
        self.sweep.dir_global_data = Path(self.tmp.name)
        self.sweep._material_snapshot_verified = False
        self.sweep._solved_input_data = None

    def test_metadata_uses_switch_tags_even_with_nonstandard_node_name(self):
        self.sweep.add_material_metadata_to_input_data()
        self.assertEqual(self.sweep.input_data["matsw.comp1.core1_name"].iloc[:, 0].tolist(), ["N49", "N95"])
        self.assertEqual(self.sweep.input_data["matsw.comp1.core2_tag"].iloc[:, 0].tolist(), ["b1", "b2"])
        self.assertTrue(self.sweep.output_data.empty)

    def test_invalid_index_and_changed_mapping_are_rejected(self):
        self.sweep.input_data.iloc[0, 0] = 3
        with self.assertRaisesRegex(ValueError, "Invalid material index"):
            self.sweep.add_material_metadata_to_input_data()
        self.sweep.input_data.iloc[0, 0] = 2
        self.sweep.add_material_metadata_to_input_data()
        self.features["matsw.comp1.core1"].reverse()
        with self.assertRaisesRegex(ValueError, "mapping changed"):
            self.sweep._verify_material_solution(self.sweep.input_data)

    def test_snapshot_round_trip_and_solution_mismatch(self):
        self.sweep.add_material_metadata_to_input_data()
        self.sweep._material_snapshot_verified = True
        self.sweep._solved_input_data = self.sweep.input_data.copy(deep=True)
        self.sweep.save_global_data()
        self.sweep._material_snapshot_verified = False
        self.sweep.load_solved_input_data()
        self.assertTrue(self.sweep._material_snapshot_verified)
        self.sweep.model.evaluate.side_effect = lambda name, **kwargs: [1, 1]
        with self.assertRaisesRegex(ValueError, "do not match"):
            self.sweep.load_solved_input_data()
        self.assertFalse(self.sweep._material_snapshot_verified)

    def test_changed_input_after_verification_cannot_be_saved(self):
        self.sweep.add_material_metadata_to_input_data()
        self.sweep._material_snapshot_verified = True
        self.sweep._solved_input_data = self.sweep.input_data.copy(deep=True)
        self.sweep.input_data[("frequency", "Hz", "Excitation")] = [100, 200]
        with self.assertRaisesRegex(ValueError, "Input data changed"):
            self.sweep.save_global_data()

    def test_multi_switch_automatic_field_loops_are_rejected(self):
        with self.assertRaisesRegex(NotImplementedError, "multiple material switches"):
            self.sweep.get_looplevels_per_geometry()

    def test_failed_simulation_clears_previous_outputs(self):
        self.sweep.add_material_metadata_to_input_data()
        self.sweep.output_data[("result", "", "post-processing")] = [1, 2]
        self.sweep.study_name = "Study"
        self.sweep.model.datasets.return_value = []
        self.sweep.model.solve.side_effect = RuntimeError("solve failed")
        with self.assertRaisesRegex(RuntimeError, "solve failed"):
            self.sweep.simulate()
        self.assertTrue(self.sweep.output_data.empty)
        self.assertFalse(self.sweep._material_snapshot_verified)

    def test_unverified_legacy_snapshot_is_not_accepted(self):
        self.sweep.add_material_metadata_to_input_data()
        self.sweep.save_global_data()
        with self.assertRaisesRegex(ValueError, "no verified material snapshot"):
            self.sweep.load_solved_input_data()
        with self.assertRaisesRegex(ValueError, "not verified"):
            self.sweep.post_process_globals({})


if __name__ == "__main__":
    unittest.main()
