import unittest
from unittest.mock import Mock
import tempfile
from pathlib import Path

import numpy as np

from mphsweepkit.arbitrary_sweep import (
    ArbitrarySweepCase,
    ArbitrarySweepGeometry,
    ArbitrarySweepPlan,
    _frequency_expression,
    _outer_solutions_by_geometry,
    configure_arbitrary_sweep,
    verify_arbitrary_field_exports,
)
from mphsweepkit.sweep import CascadedSweepModel


class ArbitrarySweepPlanTests(unittest.TestCase):
    def test_ragged_cases_keep_order_and_duplicate_identity(self):
        case = ArbitrarySweepCase("N95", {"b_mean": 25}, [200, 100, 100])
        plan = ArbitrarySweepPlan(
            [
                ArbitrarySweepGeometry({"d_o": 14}, [case, case]),
                ArbitrarySweepGeometry(
                    {"d_o": 20}, [ArbitrarySweepCase("N49", {"b_mean": 50}, [300])]
                ),
            ],
            {"d_o": "mm"},
            {"b_mean": "mT"},
            "kHz",
        )
        frame = plan.input_data()
        self.assertEqual(frame["case_geometry_id"].iloc[:, 0].tolist(), [1] * 6 + [2])
        self.assertEqual(frame["case_id"].iloc[:, 0].tolist(), [1] * 3 + [2] * 3 + [1])
        self.assertEqual(frame["freq"].iloc[:, 0].tolist(), [200, 100, 100, 200, 100, 100, 300])
        self.assertEqual(frame["internal_idx"].iloc[:, 0].tolist(), [0, 1, 2, 3, 4, 5, 0])
        self.assertEqual(frame.columns.names, ["name", "unit", "group"])

    def test_inputs_are_snapshotted(self):
        parameters = {"b_mean": 25}
        geometry = {"d_o": 14}
        frequencies = [100]
        plan = ArbitrarySweepPlan(
            [ArbitrarySweepGeometry(geometry, [ArbitrarySweepCase("N95", parameters, frequencies)])],
            {"d_o": "mm"}, {"b_mean": "mT"}, "kHz",
        )
        parameters["b_mean"] = 50
        geometry["d_o"] = 30
        frequencies.append(200)
        frame = plan.input_data()
        self.assertEqual(frame["b_mean"].iloc[0, 0], 25)
        self.assertEqual(frame["d_o"].iloc[0, 0], 14)
        self.assertEqual(len(frame), 1)

    def test_rejects_mismatched_names_and_invalid_frequencies(self):
        cases = [
            ArbitrarySweepCase("N95", {"b_mean": 25}, []),
            ArbitrarySweepCase("N95", {"b_mean": 25}, [float("nan")]),
            ArbitrarySweepCase("N95", {"b_mean": 25}, [0]),
            ArbitrarySweepCase("N95", {"wrong": 25}, [100]),
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                ArbitrarySweepPlan(
                    [ArbitrarySweepGeometry({"d_o": 14}, [case])],
                    {"d_o": "mm"}, {"b_mean": "mT"}, "kHz",
                )

    def test_rejects_reserved_and_overlapping_parameter_names(self):
        geometry = [ArbitrarySweepGeometry({"freq": 14}, [
            ArbitrarySweepCase("N95", {"b_mean": 25}, [100])
        ])]
        with self.assertRaisesRegex(ValueError, "parameter name"):
            ArbitrarySweepPlan(geometry, {"freq": "mm"}, {"b_mean": "mT"}, "kHz")
        with self.assertRaisesRegex(ValueError, "distinct"):
            ArbitrarySweepPlan(geometry, {"d_o": "mm"}, {"d_o": "mT"}, "kHz")

    def test_frequency_encoding_rejects_unsupported_ragged_lists(self):
        def plan(frequencies):
            return ArbitrarySweepPlan(
                [ArbitrarySweepGeometry({"d_o": 14}, [
                    ArbitrarySweepCase("N95", {"b_mean": 25}, values)
                    for values in frequencies
                ])], {"d_o": "mm"}, {"b_mean": "mT"}, "kHz",
            )
        self.assertIn("range(", _frequency_expression(plan([[100, 200, 300, 350], [100, 200]])))
        self.assertEqual(_frequency_expression(plan([[100], [200]])), "if(case_id==1,100,200)")
        for frequencies in ([[100], [100, 200]], [[200, 100]], [[100, 200, 350, 400]]):
            with self.subTest(frequencies=frequencies), self.assertRaises(ValueError):
                _frequency_expression(plan(frequencies))

    def test_adapter_configures_case_dependent_switch_and_verified_inputs(self):
        def node(name, kind):
            result = Mock()
            result.name.return_value = name
            result.type.return_value = kind
            if kind == "MaterialSweep":
                result.property.return_value = ["matsw.comp1.core1"]
            return result

        geometry = node("Geometry Sweep", "BatchSweep")
        material = node("Material Sweep", "MaterialSweep")
        excitation = node("Excitation Sweep", "Parametric")
        frequency = node("Frequency Sweep", "Frequency")
        csm = Mock()
        csm.sweep_loop_nodes = [geometry, material, excitation, frequency]
        csm.model.parameters.return_value = {"d_o": "14", "b_mean": "25[mT]"}
        csm._get_switch_material_features.return_value = [("mat1", "N95"), ("mat2", "N49")]
        plan = ArbitrarySweepPlan(
            [ArbitrarySweepGeometry({"d_o": 14}, [
                ArbitrarySweepCase("N95", {"b_mean": 25}, [100, 200]),
                ArbitrarySweepCase("N49", {"b_mean": 50}, [100, 200, 275]),
            ])], {"d_o": "mm"}, {"b_mean": "mT"}, "kHz",
        )
        configure_arbitrary_sweep(csm, plan)
        material.toggle.assert_called_once_with("off")
        csm.model.parameter.assert_any_call("matsw.comp1.core1", "if(case_id==1,1,2)")
        self.assertEqual(csm.input_data["matsw.comp1.core1"].iloc[:, 0].tolist(), [1, 1, 2, 2, 2])
        self.assertEqual(csm.input_data["matsw.comp1.core1_tag"].iloc[:, 0].tolist(),
                         ["mat1", "mat1", "mat2", "mat2", "mat2"])
        self.assertIn(("freq", "kHz"), csm._arbitrary_columns)

    def test_unmatched_solution_is_rejected(self):
        plan = ArbitrarySweepPlan(
            [ArbitrarySweepGeometry({"d_o": 14}, [
                ArbitrarySweepCase("N95", {"b_mean": 25}, [100, 200])
            ])], {"d_o": "mm"}, {"b_mean": "mT"}, "kHz",
        )
        csm = CascadedSweepModel.__new__(CascadedSweepModel)
        csm.model = Mock()
        csm.model.evaluate.return_value = [200, 100]
        csm.solution_dataset_name = "solution"
        csm._arbitrary_columns = [("freq", "kHz")]
        with self.assertRaisesRegex(ValueError, "Solved freq"):
            csm._verify_arbitrary_solution(plan.input_data())

    def test_existing_case_parameters_are_rejected_before_model_mutation(self):
        def node(name, kind):
            result = Mock()
            result.name.return_value = name
            result.type.return_value = kind
            result.property.return_value = ["matsw.comp1.core1"]
            return result

        csm = Mock()
        csm.sweep_loop_nodes = [
            node("Geometry Sweep", "BatchSweep"), node("Material Sweep", "MaterialSweep"),
            node("Excitation Sweep", "Parametric"), node("Frequency Sweep", "Frequency"),
        ]
        csm._get_switch_material_features.return_value = [("mat1", "N95")]
        csm.model.parameters.return_value = {"d_o": "14", "b_mean": "25", "case_id": "1"}
        plan = ArbitrarySweepPlan(
            [ArbitrarySweepGeometry({"d_o": 14}, [
                ArbitrarySweepCase("N95", {"b_mean": 25}, [100])
            ])], {"d_o": "mm"}, {"b_mean": "mT"}, "kHz",
        )
        with self.assertRaisesRegex(ValueError, "already defines"):
            configure_arbitrary_sweep(csm, plan)
        csm.model.parameter.assert_not_called()
        for sweep_node in csm.sweep_loop_nodes:
            sweep_node.toggle.assert_not_called()

    def test_cascaded_setters_cannot_modify_an_arbitrary_configuration(self):
        csm = CascadedSweepModel.__new__(CascadedSweepModel)
        csm._arbitrary_columns = [("freq", "kHz")]
        with self.assertRaisesRegex(ValueError, "arbitrary sweep"):
            csm.set_frequency_sweep("Frequency Sweep", [100], "kHz")

    def test_partial_configuration_invalidates_previous_input(self):
        def node(name, kind):
            result = Mock()
            result.name.return_value = name
            result.type.return_value = kind
            result.property.return_value = ["matsw.comp1.core1"]
            return result

        geometry = node("Geometry Sweep", "BatchSweep")
        geometry.property.side_effect = RuntimeError("COMSOL rejected property")
        csm = Mock()
        csm.sweep_loop_nodes = [
            geometry, node("Material Sweep", "MaterialSweep"),
            node("Excitation Sweep", "Parametric"), node("Frequency Sweep", "Frequency"),
        ]
        csm._get_switch_material_features.return_value = [("mat1", "N95")]
        csm.model.parameters.return_value = {"d_o": "14", "b_mean": "25"}
        plan = ArbitrarySweepPlan(
            [ArbitrarySweepGeometry({"d_o": 14}, [
                ArbitrarySweepCase("N95", {"b_mean": 25}, [100])
            ])], {"d_o": "mm"}, {"b_mean": "mT"}, "kHz",
        )
        with self.assertRaisesRegex(RuntimeError, "COMSOL rejected"):
            configure_arbitrary_sweep(csm, plan)
        self.assertIsNone(csm.input_data)
        self.assertFalse(csm._material_snapshot_verified)
        self.assertTrue(csm._arbitrary_columns)


class ArbitraryPostProcessingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        plan = ArbitrarySweepPlan(
            [
                ArbitrarySweepGeometry({"d_o": 14}, [
                    ArbitrarySweepCase("N95", {"b_mean": 25}, [100, 200]),
                    ArbitrarySweepCase("N49", {"b_mean": 50}, [100, 200, 300]),
                ]),
                ArbitrarySweepGeometry({"d_o": 20}, [
                    ArbitrarySweepCase("N49", {"b_mean": 25}, [100, 200]),
                ]),
            ], {"d_o": "mm"}, {"b_mean": "mT"}, "kHz",
        )
        self.frame = plan.input_data()
        self.frame[("matsw.comp1.core1", "", "Material Sweep")] = [1, 1, 2, 2, 2, 2, 2]
        self.frame[("matsw.comp1.core1_name", "", "Material Sweep")] = self.frame[
            ("material_name", "", "Material Sweep")
        ]
        self.frame = self.frame.drop(columns=[("material_name", "", "Material Sweep")])
        self.frame[("matsw.comp1.core1_tag", "", "Material Sweep")] = [
            "mat1", "mat1", "mat2", "mat2", "mat2", "mat2", "mat2"
        ]
        self.frame[("material_snapshot_verified", "", "Provenance")] = True
        self.path = self.root / "input_data.csv"
        self.frame.to_csv(self.path)

        geometry_node = Mock()
        geometry_node.type.return_value = "BatchSweep"
        geometry_node.property.return_value = ["d_o", "case_geometry_id"]
        material_node = Mock()
        material_node.type.return_value = "MaterialSweep"
        material_node.property.return_value = ["matsw.comp1.core1"]
        self.csm = CascadedSweepModel.__new__(CascadedSweepModel)
        self.csm.sweep_loop_nodes = [geometry_node, material_node]
        self.csm.sweep_loop_types = ["BatchSweep", "MaterialSweep"]
        self.csm._get_switch_material_features = lambda _: [("mat1", "N95"), ("mat2", "N49")]
        self.csm.model = Mock()
        self.csm.solution_dataset_name = "Solution"
        self.csm._material_snapshot_verified = False
        self.csm._solved_input_data = None
        self.values = {
            column[0]: self.frame[column].to_numpy()
            for column in self.frame.columns
            if column[0] not in {"matsw.comp1.core1_name", "matsw.comp1.core1_tag"}
        }
        self.csm.model.evaluate.side_effect = lambda name, **_: self.values[name]

    def test_reload_checks_geometry_excitation_frequency_and_material(self):
        self.csm._load_arbitrary_input_data(self.path)
        self.assertTrue(self.csm._material_snapshot_verified)
        self.assertEqual(len(self.csm.input_data), 7)
        self.values["b_mean"] = np.array([25, 25, 50, 50, 50, 25, 99])
        with self.assertRaisesRegex(ValueError, "Solved b_mean"):
            self.csm._require_verified_material_snapshot()

    def test_reload_rejects_modified_internal_indices(self):
        self.frame[("internal_idx", "", "Indexing")] = [0, 1, 2, 3, 4, 1, 0]
        self.frame.to_csv(self.path)
        with self.assertRaisesRegex(ValueError, "invalid geometry or case identities"):
            self.csm._load_arbitrary_input_data(self.path)

    def test_outer_solutions_are_mapped_by_values_not_position(self):
        self.csm._load_arbitrary_input_data(self.path)
        self.csm.model.outer.return_value = (np.array([3, 1, 2]), np.zeros(3))
        solutions = {
            1: ([1, 1], [1, 1], [100, 200]),
            2: ([1, 1, 1], [2, 2, 2], [100, 200, 300]),
            3: ([2, 2], [1, 1], [100, 200]),
        }

        def evaluate(name, **kwargs):
            outer = kwargs.get("outer")
            if outer is None:
                return self.values[name]
            return solutions[outer][{"case_geometry_id": 0, "case_id": 1, "freq": 2}[name]]

        self.csm.model.evaluate.side_effect = evaluate
        self.assertEqual(_outer_solutions_by_geometry(self.csm), {0: [1, 2], 1: [3]})
        solutions[2] = ([1, 1, 1], [2, 2, 2], [100, 300, 200])
        with self.assertRaisesRegex(ValueError, "case frequencies"):
            _outer_solutions_by_geometry(self.csm)

    def test_field_header_must_match_case_and_frequency_order(self):
        for geometry, rows in [
            (0, [(1, 100), (1, 200), (2, 100), (2, 200), (2, 300)]),
            (1, [(1, 100), (1, 200)]),
        ]:
            header = "% r z " + " ".join(
                f"field @ freq={freq}, case_geometry_id={geometry + 1}, case_id={case}"
                for case, freq in rows
            )
            (self.root / f"geometry_{geometry}_B.txt").write_text(header, encoding="utf-8")
        verify_arbitrary_field_exports(self.frame, self.root, "", ["B"])
        path = self.root / "geometry_1_B.txt"
        path.write_text(
            "% r z field @ freq=200, case_geometry_id=2, case_id=1 "
            "field @ freq=100, case_geometry_id=2, case_id=1",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "freq field-column values"):
            verify_arbitrary_field_exports(self.frame, self.root, "", ["B"])


if __name__ == "__main__":
    unittest.main()
