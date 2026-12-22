"""Material-dependent sweep helpers for the toroid example."""

from collections import Counter
from itertools import product
from pathlib import Path
import re

import numpy as np
import pandas as pd

import mphsweepkit as msk


MATERIAL_FILES = {
    "N95 (LEA_MTB)": "N95",
    "N49 (LEA_MTB)": "N49",
    "3F46 (LEA_MTB)": "3F46",
}
GEOMETRIES_MM = [(10, 14, 10), (10, 20, 10), (10, 30, 10)]


def prepare_points(material_dir: Path) -> list[msk.MaterialOperatingPoint]:
    bounds = {
        name: msk.read_material_grid_bounds(
            material_dir / f"{prefix}_LEA_MTB_permeability_grid.txt",
            material_dir / f"{prefix}_LEA_MTB_permittivity_grid.txt",
        )
        for name, prefix in MATERIAL_FILES.items()
    }
    return msk.material_operating_points(bounds, [25, 50, 75, 100], 60, 100_000)


def prepare_arbitrary_plan(
    points: list[msk.MaterialOperatingPoint],
    geometries: list[tuple[float, float, float]],
) -> msk.ArbitrarySweepPlan:
    """Prepare the study's material-specific cases for each geometry."""
    if not geometries or any(len(geometry) != 3 for geometry in geometries):
        raise ValueError("At least one three-parameter geometry is required.")
    grouped: dict[tuple[str, float, float], list[float]] = {}
    for point in points:
        key = (point.material, point.flux_density_mt, point.temperature_c)
        grouped.setdefault(key, []).append(point.frequency_hz / 1000)
    cases = [
        msk.ArbitrarySweepCase(
            material, {"b_mean": flux, "core_temperature": temperature}, frequencies
        )
        for (material, flux, temperature), frequencies in grouped.items()
    ]
    return msk.ArbitrarySweepPlan(
        [
            msk.ArbitrarySweepGeometry(dict(zip(("h_c", "d_o", "d_i"), geometry)), cases)
            for geometry in geometries
        ],
        {"h_c": "mm", "d_o": "mm", "d_i": "mm"},
        {"b_mean": "mT", "core_temperature": "degC"},
        "kHz",
    )


def configure_materials(csm: msk.CascadedSweepModel, material_dir: Path) -> None:
    """Configure and read back the two interpolation functions per material."""
    for material, prefix in MATERIAL_FILES.items():
        for group, suffix, units in [
            ("MagneticLosses", "permeability", ["T", "Hz", "degC"]),
            ("DielectricLoss", "permittivity", ["Hz", "degC"]),
        ]:
            path = (material_dir / f"{prefix}_LEA_MTB_{suffix}_grid.txt").resolve(strict=True)
            functions = csm.get_material_function_overview(material, group)
            if len(functions) != 1 or functions.iloc[0]["type"] != "Interpolation":
                raise ValueError(f"{material}: expected one interpolation function in {group}.")
            tag = str(functions.iloc[0]["function_tag"])
            for name, value in [("filename", str(path)), ("argunit", units), ("extrap", "linear")]:
                csm.set_material_function_property(material, tag, name, value, group)
            properties = csm.get_material_function_properties(material, tag, group)
            if (
                Path(str(properties["filename"])) != path
                or list(properties["argunit"]) != units
                or properties["extrap"] != "linear"
            ):
                raise ValueError(f"{material}: COMSOL did not retain the settings for {group}.")


def group_values(
    points: list[msk.MaterialOperatingPoint], material: str
) -> tuple[list[float], list[float], float]:
    """Extract one complete rectangular material group without changing its values."""
    selected = [point for point in points if point.material == material]
    if not selected:
        raise ValueError(f"No operating points for {material}.")
    temperatures = {point.temperature_c for point in selected}
    fluxes = list(dict.fromkeys(point.flux_density_mt for point in selected))
    frequencies = list(dict.fromkeys(point.frequency_hz for point in selected))
    pairs = Counter((point.flux_density_mt, point.frequency_hz) for point in selected)
    if len(temperatures) != 1 or pairs != Counter(
        (flux, frequency) for flux in fluxes for frequency in frequencies
    ):
        raise ValueError(f"{material}: points must form one complete rectangular group.")
    return fluxes, frequencies, temperatures.pop()


def verify_solution(csm: msk.CascadedSweepModel, temperature_c: float) -> None:
    """Verify all varying toroid inputs before associating results with rows."""
    if csm.input_data is None:
        raise ValueError("No input rows are available for solution verification.")
    for name, unit in [
        ("h_c", "mm"), ("d_o", "mm"), ("d_i", "mm"),
        ("b_mean", "mT"), ("freq", "kHz"),
    ]:
        columns = [column for column in csm.input_data.columns if column[0] == name]
        if len(columns) != 1:
            raise ValueError(f"Expected exactly one input column for {name}.")
        expected = csm.input_data[columns[0]].to_numpy(dtype=float)
        actual = np.asarray(
            csm.model.evaluate(name, unit=unit, dataset=csm.solution_dataset_name)
        ).reshape(-1)
        if actual.size != len(expected) or not np.allclose(
            actual, expected, rtol=1e-10, atol=1e-9
        ):
            raise ValueError(f"Solved {name} values do not match the input rows.")
    actual_temperature = np.asarray(
        csm.model.evaluate("core_temperature", unit="degC", dataset=csm.solution_dataset_name)
    ).reshape(-1)
    if actual_temperature.size != len(csm.input_data) or not np.allclose(
        actual_temperature, temperature_c, rtol=0, atol=1e-8
    ):
        raise ValueError("Solved temperatures do not match the requested temperature.")


def verify_field_exports(
    input_data: pd.DataFrame, field_dir: Path, sub_folder: str, descriptions: list[str]
) -> None:
    """Check exported COMSOL field headers against each geometry's input rows."""
    def values(name: str) -> pd.Series:
        columns = [column for column in input_data.columns if column[0] == name]
        if len(columns) != 1:
            raise ValueError(f"Expected exactly one input column for {name}.")
        return pd.to_numeric(input_data[columns[0]], errors="raise")

    table = pd.DataFrame(
        {name: values(name) for name in
         ("geometry_idx", "internal_idx", "h_c", "d_o", "d_i", "b_mean", "freq")}
    )
    if not np.equal(table["geometry_idx"], np.floor(table["geometry_idx"])).all():
        raise ValueError("Geometry indices must be integers.")
    table["geometry_idx"] = table["geometry_idx"].astype(int)
    varying_geometry = {
        name for name in ("h_c", "d_o", "d_i") if table[name].nunique() > 1
    }
    number = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    for geometry, rows in table.groupby("geometry_idx", sort=True):
        if rows["internal_idx"].tolist() != list(range(len(rows))):
            raise ValueError(f"Geometry {geometry}: internal indices are not in field-column order.")
        required = varying_geometry | {
            name for name in ("b_mean", "freq") if rows[name].nunique() > 1
        }
        for description in descriptions:
            path = field_dir / sub_folder / f"geometry_{geometry}_{description}.txt"
            with path.open(encoding="utf-8-sig") as file:
                header = next(
                    (line for line in file if line.startswith("%") and
                     line[1:].split()[:2] in (["r", "z"], ["x", "y"])),
                    None,
                )
            if header is None:
                raise ValueError(f"{path}: no field-column header found.")
            parts = header.split("@")[1:]
            if len(parts) != len(rows):
                raise ValueError(f"{path}: field-column count does not match input rows.")
            for name in ("h_c", "d_o", "d_i", "b_mean", "freq"):
                pattern = re.compile(rf"(?<![\w.]){re.escape(name)}\s*=\s*({number})")
                matches = [pattern.search(part) for part in parts]
                if any(match is None for match in matches):
                    if name in required or any(match is not None for match in matches):
                        raise ValueError(f"{path}: missing {name} in field-column headers.")
                    continue
                actual = [float(match.group(1)) for match in matches if match is not None]
                if not np.allclose(actual, rows[name].to_numpy(), rtol=1e-10, atol=1e-9):
                    raise ValueError(f"{path}: {name} field-column values do not match input rows.")


def solve_group(
    model,
    output_root: Path,
    material: str,
    points: list[msk.MaterialOperatingPoint],
    geometries: list[tuple[float, float, float]],
    global_expressions: dict[str, dict[str, str]],
) -> Path:
    """Solve and persist one material group before mutating the model again."""
    if material not in MATERIAL_FILES:
        raise ValueError(f"Unknown toroid material: {material}")
    fluxes, frequencies, temperature = group_values(points, material)
    if not geometries or any(len(geometry) != 3 for geometry in geometries):
        raise ValueError("At least one three-parameter geometry is required.")
    group_dir = output_root / MATERIAL_FILES[material]
    group_dir.mkdir(parents=True, exist_ok=False)
    csm = msk.CascadedSweepModel(model, "Study on Cross-Sections", data_dir=group_dir)
    csm.set_parametric_sweep(
        "Geometry Sweep", ["h_c", "d_o", "d_i"], ["mm", "mm", "mm"],
        [list(values) for values in zip(*geometries)], sweep_type="sparse",
    )
    csm.set_material_sweep("Material Sweep", [material])
    csm.set_parametric_sweep(
        "Excitation Sweep", ["b_mean"], ["mT"], [fluxes], sweep_type="filled"
    )
    csm.set_frequency_sweep("Frequency Sweep", [value / 1000 for value in frequencies], "kHz")
    model.parameter("core_temperature", f"{temperature}[degC]")
    if csm.input_data is None:
        raise ValueError(f"{material}: configured sweep has no input rows.")
    names = ["h_c", "d_o", "d_i", "b_mean", "freq"]
    columns = []
    for name in names:
        matching = [column for column in csm.input_data.columns if column[0] == name]
        if len(matching) != 1:
            raise ValueError(f"Expected exactly one input column for {name}.")
        columns.append(matching[0])
    expected = Counter(
        (*geometry, flux, frequency / 1000)
        for geometry, flux, frequency in product(geometries, fluxes, frequencies)
    )
    actual = Counter(csm.input_data.loc[:, columns].itertuples(index=False, name=None))
    if actual != expected:
        raise ValueError(f"{material}: configured sweep does not match the requested points.")
    print(f"Solving {material}: {len(csm.input_data)} points; results: {group_dir}")
    csm.simulate()
    verify_solution(csm, temperature)
    csm.post_process_globals(global_expressions)
    model.save(str(group_dir / "solved.mph"))
    csm.save_global_data()
    return group_dir
