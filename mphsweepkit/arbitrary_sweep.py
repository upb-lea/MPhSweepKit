"""Explicit geometry and operating-point records for non-Cartesian sweeps."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import re
from numbers import Real
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from .meta_names import METADATA_ROW_NAMES


_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_RESERVED = {
    "freq", "case_geometry_id", "case_id", "geometry_idx", "internal_idx", "material_name"
}


@dataclass(frozen=True)
class ArbitrarySweepCase:
    """A material, excitation values, and ordered frequencies for one geometry."""

    material: str
    parameters: Mapping[str, float]
    frequencies: Sequence[float]


@dataclass(frozen=True)
class ArbitrarySweepGeometry:
    """Geometry parameter values and the cases to solve on its mesh."""

    parameters: Mapping[str, float]
    cases: Sequence[ArbitrarySweepCase]


def _number(value: float, description: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{description} must be a finite number.")
    return float(value)


def _units(units: Mapping[str, str], description: str) -> dict[str, str]:
    if not units:
        raise ValueError(f"At least one {description} parameter is required.")
    result = dict(units)
    for name, unit in result.items():
        if not isinstance(name, str) or not _NAME.fullmatch(name) or name in _RESERVED:
            raise ValueError(f"Invalid {description} parameter name: {name!r}.")
        if not isinstance(unit, str) or any(c in unit for c in "[]\r\n"):
            raise ValueError(f"Invalid unit for {name!r}.")
    return result


class ArbitrarySweepPlan:
    """Validated, ordered sweep input, independent of a COMSOL model.

    Geometry and excitation units apply consistently across all cases.
    Frequencies use ``frequency_unit`` and may differ between cases.
    Duplicate geometries, cases and frequencies retain distinct row identities.
    """

    def __init__(
        self,
        geometries: Sequence[ArbitrarySweepGeometry],
        geometry_units: Mapping[str, str],
        parameter_units: Mapping[str, str],
        frequency_unit: str,
    ) -> None:
        self.geometry_units = MappingProxyType(_units(geometry_units, "geometry"))
        self.parameter_units = MappingProxyType(_units(parameter_units, "excitation"))
        if self.geometry_units.keys() & self.parameter_units.keys():
            raise ValueError("Geometry and excitation parameter names must be distinct.")
        if not isinstance(frequency_unit, str) or not frequency_unit or any(
            c in frequency_unit for c in "[]\r\n"
        ):
            raise ValueError("A valid frequency unit is required.")
        self.frequency_unit = frequency_unit
        if len(geometries) == 0:
            raise ValueError("At least one geometry is required.")
        normalized = []
        for geometry_index, geometry in enumerate(geometries):
            if set(geometry.parameters) != set(self.geometry_units):
                raise ValueError(f"Geometry {geometry_index}: geometry parameters do not match units.")
            if len(geometry.cases) == 0:
                raise ValueError(f"Geometry {geometry_index}: at least one case is required.")
            geometry_values = {
                name: _number(geometry.parameters[name], name) for name in self.geometry_units
            }
            cases = []
            for case_index, case in enumerate(geometry.cases):
                if not isinstance(case.material, str) or not case.material.strip():
                    raise ValueError(f"Geometry {geometry_index}, case {case_index}: material is required.")
                if set(case.parameters) != set(self.parameter_units):
                    raise ValueError(
                        f"Geometry {geometry_index}, case {case_index}: excitation parameters do not match units."
                    )
                if len(case.frequencies) == 0:
                    raise ValueError(f"Geometry {geometry_index}, case {case_index}: frequencies are required.")
                frequencies = tuple(_number(value, "Frequency") for value in case.frequencies)
                if any(value <= 0 for value in frequencies):
                    raise ValueError("Frequencies must be positive.")
                values = {
                    name: _number(case.parameters[name], name) for name in self.parameter_units
                }
                cases.append(ArbitrarySweepCase(case.material, MappingProxyType(values), frequencies))
            normalized.append(ArbitrarySweepGeometry(MappingProxyType(geometry_values), tuple(cases)))
        self.geometries = tuple(normalized)

    def input_data(self) -> pd.DataFrame:
        """Return ordered rows without inventing Cartesian combinations."""
        columns = (
            [(name, unit, "Geometry Sweep") for name, unit in self.geometry_units.items()]
            + [("case_geometry_id", "", "Geometry Sweep"), ("case_id", "", "Excitation Sweep")]
            + [("material_name", "", "Material Sweep")]
            + [(name, unit, "Excitation Sweep") for name, unit in self.parameter_units.items()]
            + [("freq", self.frequency_unit, "Frequency Sweep")]
            + [("geometry_idx", "", "Indexing"), ("internal_idx", "", "Indexing")]
        )
        rows = []
        for geometry_index, geometry in enumerate(self.geometries):
            internal_index = 0
            for case_index, case in enumerate(geometry.cases):
                for frequency in case.frequencies:
                    rows.append(
                        [*geometry.parameters.values(), geometry_index + 1, case_index + 1,
                         case.material, *case.parameters.values(), frequency, geometry_index,
                         internal_index]
                    )
                    internal_index += 1
        return pd.DataFrame(
            rows, columns=pd.MultiIndex.from_tuples(columns, names=list(METADATA_ROW_NAMES))
        )


def _lookup(values: Sequence[Sequence[str]]) -> str:
    """Build a geometry/case lookup using one-based COMSOL identifiers."""
    def select(variable: str, options: Sequence[str]) -> str:
        result = options[-1]
        for index in range(len(options) - 2, -1, -1):
            result = f"if({variable}=={index + 1},{options[index]},{result})"
        return result

    return select("case_geometry_id", [select("case_id", row) for row in values])


def _frequency_expression(plan: ArbitrarySweepPlan) -> str:
    """Encode the verified range-plus-final-value frequency representation."""
    cases = [case for geometry in plan.geometries for case in geometry.cases]
    if all(len(case.frequencies) == 1 for case in cases):
        return _lookup([
            [format(case.frequencies[0], ".17g") for case in geometry.cases]
            for geometry in plan.geometries
        ])
    if any(len(case.frequencies) < 2 for case in cases):
        raise ValueError("Mixed single- and multi-frequency cases are not supported yet.")

    starts = []
    steps = []
    prefix_ends = []
    ends = []
    for geometry in plan.geometries:
        geometry_starts, geometry_steps, geometry_prefixes, geometry_ends = [], [], [], []
        for case in geometry.cases:
            frequencies = case.frequencies
            if any(right <= left for left, right in zip(frequencies, frequencies[1:])):
                raise ValueError("Multi-frequency cases must be strictly increasing.")
            step = frequencies[1] - frequencies[0] if len(frequencies) > 2 else 1.0
            if any(
                not math.isclose(right - left, step, rel_tol=1e-12, abs_tol=1e-9)
                for left, right in zip(frequencies[:-2], frequencies[1:-1])
            ):
                raise ValueError("Frequency values before the final value must be evenly spaced.")
            geometry_starts.append(format(frequencies[0], ".17g"))
            geometry_steps.append(format(step, ".17g"))
            geometry_prefixes.append(format(frequencies[-2], ".17g"))
            geometry_ends.append(format(frequencies[-1], ".17g"))
        starts.append(geometry_starts)
        steps.append(geometry_steps)
        prefix_ends.append(geometry_prefixes)
        ends.append(geometry_ends)
    return f"range({_lookup(starts)},{_lookup(steps)},{_lookup(prefix_ends)}) {_lookup(ends)}"


def configure_arbitrary_sweep(
    csm,
    plan: ArbitrarySweepPlan,
    geometry_sweep: str = "Geometry Sweep",
    material_sweep: str = "Material Sweep",
    case_sweep: str = "Excitation Sweep",
    frequency_sweep: str = "Frequency Sweep",
) -> None:
    """Configure a tested single-switch case-index sweep on a fresh model.

    Frequency lists must all contain one value, or all contain at least two
    strictly increasing values with an evenly spaced prefix. The final value
    may be nonuniform. Unsupported lists are rejected rather than expanded.
    """
    frequency_expression = _frequency_expression(plan)
    nodes = {
        node.name(): node for node in csm.sweep_loop_nodes
    }
    requested = [
        (geometry_sweep, "BatchSweep"), (material_sweep, "MaterialSweep"),
        (case_sweep, "Parametric"), (frequency_sweep, "Frequency"),
    ]
    if len({name for name, _ in requested}) != 4:
        raise ValueError("Sweep node names must be distinct.")
    if any(name not in nodes or nodes[name].type() != kind for name, kind in requested):
        raise ValueError("Expected BatchSweep, MaterialSweep, Parametric and Frequency nodes.")
    relevant = [node.name() for node in csm.sweep_loop_nodes if node.type() != "CoilCurrentCalculation"]
    if relevant != [name for name, _ in requested]:
        raise ValueError("Unexpected sweep order or additional sweep nodes.")
    switch_names = nodes[material_sweep].property("pname")
    if isinstance(switch_names, str):
        switch_names = [switch_names]
    if switch_names is None or len(switch_names) != 1:
        raise ValueError("Arbitrary sweeps currently require exactly one material switch.")
    switch = str(switch_names[0])
    entries = csm._get_switch_material_features(switch)
    resolved = {}
    for geometry in plan.geometries:
        for case in geometry.cases:
            matches = [(index + 1, tag) for index, (tag, name) in enumerate(entries)
                       if name == case.material]
            if len(matches) != 1:
                raise ValueError(f"Material {case.material!r} is missing or ambiguous in {switch}.")
            resolved[case.material] = matches[0]
    existing = csm.model.parameters()
    if {"case_geometry_id", "case_id"} & existing.keys():
        raise ValueError("Model already defines case_geometry_id or case_id.")
    if switch in existing:
        raise ValueError(f"Model already defines material-switch parameter {switch!r}.")
    missing = (set(plan.geometry_units) | set(plan.parameter_units)) - existing.keys()
    if missing:
        raise ValueError(f"Model parameters are missing: {sorted(missing)}.")

    material_values = [
        [str(resolved[case.material][0]) for case in geometry.cases]
        for geometry in plan.geometries
    ]
    parameter_expressions = {}
    for name, unit in plan.parameter_units.items():
        parameter_expressions[name] = _lookup([
            [
                f"{format(case.parameters[name], '.17g')}[{unit}]" if unit
                else format(case.parameters[name], ".17g")
                for case in geometry.cases
            ]
            for geometry in plan.geometries
        ])
    counts = _lookup([[str(len(geometry.cases))] for geometry in plan.geometries])

    frame = plan.input_data()
    frame[(switch, "", material_sweep)] = [
        resolved[name][0] for name in frame[("material_name", "", "Material Sweep")]
    ]
    frame[(f"{switch}_name", "", material_sweep)] = frame[("material_name", "", "Material Sweep")]
    frame = frame.drop(columns=[("material_name", "", "Material Sweep")])
    frame[(f"{switch}_tag", "", material_sweep)] = [
        resolved[name][1] for name in frame[(f"{switch}_name", "", material_sweep)]
    ]

    csm._material_snapshot_verified = False
    csm._solved_input_data = None
    csm.input_data = None
    csm._arbitrary_columns = [("case_geometry_id", "1")]
    csm.model.parameter("case_geometry_id", "1")
    csm.model.parameter("case_id", "1")
    csm.model.parameter(switch, _lookup(material_values))
    for name, expression in parameter_expressions.items():
        csm.model.parameter(name, expression)
    geometry_node = nodes[geometry_sweep]
    geometry_node.property("pname", [*plan.geometry_units, "case_geometry_id"])
    geometry_node.property("punit", [*plan.geometry_units.values(), ""])
    geometry_node.property("plistarr", np.asarray([
        [geometry.parameters[name] for geometry in plan.geometries]
        for name in plan.geometry_units
    ] + [list(range(1, len(plan.geometries) + 1))], dtype=float))
    geometry_node.property("sweeptype", "sparse")
    geometry_node.toggle("on")
    nodes[material_sweep].toggle("off")
    case_node = nodes[case_sweep]
    case_node.property("pname", ["case_id"])
    case_node.property("punit", [""])
    case_node.property("plistarr", [[f"range(1,1,{counts})"]])
    case_node.property("sweeptype", "sparse")
    case_node.toggle("on")
    nodes[frequency_sweep].toggle("on")
    nodes[frequency_sweep].property("punit", plan.frequency_unit)
    nodes[frequency_sweep].property("plist", frequency_expression)
    csm.input_data = frame
    csm._arbitrary_columns = [
        ("case_geometry_id", "1"), ("case_id", "1"),
        *plan.geometry_units.items(), *plan.parameter_units.items(), ("freq", plan.frequency_unit),
    ]
    csm._reset_outputs_to_inputs_index()


def _column(frame: pd.DataFrame, name: str) -> pd.Series:
    columns = [column for column in frame.columns if column[0] == name]
    if len(columns) != 1:
        raise ValueError(f"Expected exactly one input column named {name!r}.")
    return pd.to_numeric(frame[columns[0]], errors="raise")


def _outer_solutions_by_geometry(csm) -> dict[int, list[int]]:
    """Match each COMSOL outer solution to its verified geometry and case."""
    csm._require_verified_material_snapshot()
    if csm.input_data is None or not csm._arbitrary_columns:
        raise ValueError("A verified arbitrary sweep is required.")
    frame = csm.input_data
    geometry = _column(frame, "case_geometry_id")
    cases = _column(frame, "case_id")
    frequency = _column(frame, "freq")
    unit = next(unit for name, unit in csm._arbitrary_columns if name == "freq")
    expected: dict[tuple[int, int], list[float]] = {}
    for geometry_id, case_id, value in zip(geometry, cases, frequency):
        expected.setdefault((int(geometry_id), int(case_id)), []).append(float(value))

    indices = np.asarray(csm.model.outer(csm.solution_dataset_name)[0]).reshape(-1)
    if not len(indices) or len(set(indices.tolist())) != len(indices):
        raise ValueError("COMSOL returned empty or duplicate outer-solution indices.")
    found: dict[tuple[int, int], int] = {}
    for index in indices:
        values = [
            np.asarray(csm.model.evaluate(
                name, unit=value_unit, dataset=csm.solution_dataset_name, outer=int(index)
            )).reshape(-1)
            for name, value_unit in (
                ("case_geometry_id", "1"), ("case_id", "1"), ("freq", unit)
            )
        ]
        geometry_values, case_values, frequencies = values
        if (
            not len(frequencies) or len(geometry_values) != len(frequencies)
            or len(case_values) != len(frequencies)
            or not np.all(geometry_values == geometry_values[0])
            or not np.all(case_values == case_values[0])
            or geometry_values[0] % 1 != 0 or case_values[0] % 1 != 0
        ):
            raise ValueError(f"Outer solution {index} does not identify a single geometry and case.")
        key = (int(geometry_values[0]), int(case_values[0]))
        if (
            key not in expected or key in found or len(frequencies) != len(expected[key])
            or not np.allclose(frequencies, expected[key], rtol=1e-10, atol=1e-9)
        ):
            raise ValueError(f"Outer solution {index} does not match the saved case frequencies.")
        found[key] = int(index)
    if set(found) != set(expected):
        raise ValueError("COMSOL outer solutions do not cover every saved case.")
    result: dict[int, list[int]] = {}
    for geometry_id, case_id in expected:
        result.setdefault(geometry_id - 1, []).append(found[(geometry_id, case_id)])
    return result


def verify_arbitrary_field_exports(
    input_data: pd.DataFrame, field_dir: str | Path, sub_folder: str, descriptions: list[str]
) -> None:
    """Verify exported field-column identities against arbitrary input rows."""
    geometry = _column(input_data, "case_geometry_id")
    cases = _column(input_data, "case_id")
    frequency = _column(input_data, "freq")
    number = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    patterns = {
        name: re.compile(rf"(?<![\w.]){name}\s*=\s*({number})")
        for name in ("case_geometry_id", "case_id", "freq")
    }
    for geometry_id in dict.fromkeys(geometry):
        mask = geometry == geometry_id
        expected = {
            "case_geometry_id": geometry[mask].to_numpy(dtype=float),
            "case_id": cases[mask].to_numpy(dtype=float),
            "freq": frequency[mask].to_numpy(dtype=float),
        }
        for description in descriptions:
            path = Path(field_dir) / sub_folder / f"geometry_{int(geometry_id) - 1}_{description}.txt"
            with path.open(encoding="utf-8-sig") as file:
                header = next((line for line in file if line.startswith("%") and "@" in line), None)
            if header is None:
                raise ValueError(f"{path}: no field-column header found.")
            parts = header.split("@")[1:]
            if len(parts) != len(expected["freq"]):
                raise ValueError(f"{path}: field-column count does not match input rows.")
            for name, pattern in patterns.items():
                matches = [pattern.search(part) for part in parts]
                if any(match is None for match in matches):
                    raise ValueError(f"{path}: missing {name} in field-column headers.")
                actual = [float(match.group(1)) for match in matches if match is not None]
                if not np.allclose(actual, expected[name], rtol=1e-10, atol=1e-9):
                    raise ValueError(f"{path}: {name} field-column values do not match input rows.")


def export_arbitrary_fields(
    csm,
    dataset_name: str,
    post_processing_exprs: Mapping[str, Mapping[str, str]],
    sub_folder: str,
) -> None:
    """Export and validate case-indexed fields separately for each geometry."""
    if dataset_name not in csm.model.datasets():
        raise ValueError(f"Dataset {dataset_name!r} does not exist.")
    outer_by_geometry = _outer_solutions_by_geometry(csm)
    if not post_processing_exprs:
        raise ValueError("At least one field expression is required.")
    target = csm.dir_field_data / sub_folder
    target.mkdir(parents=True, exist_ok=True)
    dataset = csm.model / "datasets" / dataset_name
    descriptions = []
    for spec in post_processing_exprs.values():
        description = spec["label"]
        descriptions.append(description)
        name = f"{description} on {dataset_name}"
        if name not in [node.name() for node in csm.node_exports.children()]:
            csm.node_exports.create("Data", name=name)
        export = csm.node_exports / name
        export.property("exporttype", "text")
        export.property("ifexists", "overwrite")
        export.property("data", dataset.tag())
        export.property("expr", [spec["expression"]])
        export.property("descr", [description])
        export.property("unit", [spec["unit"]])
        export.property("outerinput", "manual")
        for geometry, indices in outer_by_geometry.items():
            export.property("outersolnum", np.asarray(indices, dtype=int))
            csm.model.export(export, file=str((target / f"geometry_{geometry}_{description}.txt").absolute()))
    verify_arbitrary_field_exports(csm.input_data, csm.dir_field_data, sub_folder, descriptions)
