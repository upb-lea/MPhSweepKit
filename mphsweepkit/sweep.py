"""Provides the class to perform a cascaded sweep on a COMSOL model accessed via the MPh API."""

from typing import Optional, TypedDict, NotRequired, Any, Literal
from collections.abc import Mapping
import warnings
from pathlib import Path
import pandas as pd
import numpy as np
import mph

# Import of meta data
from .meta_names import METADATA_ROW_NAMES, ALLOWED_SWEEP_TYPES

# Imports from the sweep_... modules
from mphsweepkit.sweep_cascade import get_cascaded_dataset
from mphsweepkit.sweep_get_set import (
    set_frequency_sweep,
    set_material_sweep,
    set_parametric_sweep,
)
from mphsweepkit.process_helpers import load_post_processing_exprs


class PostProcessSpec(TypedDict):
    expression: str
    unit: NotRequired[str]


class CascadedSweepModel:
    """A class to work on a COMSOL model with cascaded sweeps."""

    def __init__(
        self,
        model: Any,
        study_name: str,
        show_param_names: bool = False,
        data_dir: str | Path = ".",
        *,
        arbitrary_input_path: str | Path | None = None,
    ):
        """Initialize a cascaded sweep model.

        :param data_dir: Root directory for global, field, and batch data.
            The default is the current working directory.
        """
        self.model = model
        self.study_name = study_name
        self.show_param_names = show_param_names

        # Resolve study node
        self.node_studies = self.model / "studies" / self.study_name
        self.node_datasets = self.model / "datasets"
        self.node_exports = self.model / "exports"

        # Collect cascaded sweep structure
        self.sweep_loop_nodes = self.node_studies.children()
        self.sweep_loop_levels = [node.name() for node in self.sweep_loop_nodes]
        self.sweep_loop_types = [node.type() for node in self.sweep_loop_nodes]
        self.sweep_loop_lengths = (
            [self._get_loop_length(node) for node in self.sweep_loop_nodes]
            if arbitrary_input_path is None else []
        )
        self.print_initialization_summary(show_param_names=self.show_param_names)

        # Set...
        # ... default dataset name for the solution.
        self.solution_dataset_name = "Cascaded Sweep Solution"
        self.data_dir = Path(data_dir)
        # ... directories for global data (input/output tables)
        self.dir_global_data = self.data_dir / "global_data"
        self.dir_global_data.mkdir(parents=True, exist_ok=True)
        # ... directories for field data
        self.dir_field_data = self.data_dir / "field_data"
        self.dir_field_data.mkdir(parents=True, exist_ok=True)
        # ... directories for batch directory
        self.dir_batch_data = self.data_dir / "batch_data"
        self.dir_batch_data.mkdir(parents=True, exist_ok=True)

        # From the COMSOL-model, update global ...
        # ... input data (sweep parameters)
        # ... output data (post-processing results -> initially empty)
        self.input_data: Optional[pd.DataFrame] = None
        self.output_data: pd.DataFrame = pd.DataFrame()
        self._material_snapshot_verified = False
        self._solved_input_data: pd.DataFrame | None = None
        if arbitrary_input_path is None:
            self._update_data_from_model()
        else:
            self._load_arbitrary_input_data(arbitrary_input_path)

    @property
    def combined_data(self) -> pd.DataFrame:
        """Combined input/output view for convenience."""
        if self.input_data is None:
            return pd.DataFrame()
        return self.input_data.join(self.output_data, how="left")

    @staticmethod
    def _get_loop_length(node):
        if node.type() == "Frequency":
            return len(node.property("plist"))
        elif node.type() == "CoilCurrentCalculation":
            # The CoilCurrentCalculation sweep type does not add any additional loops.
            return 1
        else:
            arr = node.property("plistarr")
            if node.property("sweeptype") == "sparse":
                return arr.shape[1]
            else:
                looplength = 1
                for row in arr:
                    looplength *= len(row)
                return looplength

    @staticmethod
    def _build_multiindex_columns(
        names: list[str],
        unit_map: dict[str, str | None] | None = None,
        group_map: dict[str, str | None] | None = None,
    ) -> pd.MultiIndex:
        """Create metadata-rich 3-level MultiIndex columns."""
        unit_map = unit_map or {}
        group_map = group_map or {}
        tuples = [
            (
                name,
                unit_map.get(name),
                group_map.get(name),
            )
            for name in names
        ]
        return pd.MultiIndex.from_tuples(tuples, names=list(METADATA_ROW_NAMES))

    def print_initialization_summary(self, show_param_names: bool = False):
        """Print a message about the initialized cascaded sweep model.

        :param show_param_names: If True, append sweep parameter names from the
            COMSOL node property ``pname`` (when available).
        """
        print("Initialized CascadedSweepModel")
        print(f"Study name: {self.study_name}")
        print("Sweep Structure:")
        spaces = "  "
        for node, name, sweep_type in zip(
            self.sweep_loop_nodes, self.sweep_loop_levels, self.sweep_loop_types
        ):
            spaces += "  "
            line = f"{spaces}- {name} ({sweep_type})"
            if show_param_names:
                props = node.properties()
                pname = props.get("pname")
                if pname:
                    if isinstance(pname, str):
                        pname_list = [pname]
                    else:
                        pname_list = [str(item) for item in pname]
                    shown = ", ".join(repr(item) for item in pname_list)
                    line += f" -> {shown}"
            print(line)

    def _reset_outputs_to_inputs_index(self):
        """Reset output_data so it has exactly the same index as input_data.

        Reason:
            Post-processing results are assigned row-wise to the sweep parameter rows.
            Whenever input_data changes (e.g., new sweep settings, different number/order
            of cases), old output_data may no longer align and could silently attach
            results to the wrong parameter set. Reinitializing output_data with the
            current input_data index guarantees safe, deterministic alignment.
        """
        if self.input_data is None:
            self.output_data = pd.DataFrame()
            return
        self.output_data = pd.DataFrame(
            index=self.input_data.index,
            columns=pd.MultiIndex.from_tuples([], names=list(METADATA_ROW_NAMES)),
        )

    def _update_data_from_model(self):
        """
        Load sweep data from the COMSOL model and (re-)build the cascaded input dataset as pd.DataFrame.

        This method is called automatically when a CascadedSweepModel is initialized or when sweep data is updated.
        """
        self._material_snapshot_verified = False
        self._solved_input_data = None
        self._arbitrary_columns = None
        list_of_sweep_properties = [node.properties() for node in self.sweep_loop_nodes]

        input_data, unit_map, sweep_map = get_cascaded_dataset(
            allowed_sweep_types=ALLOWED_SWEEP_TYPES,
            list_of_sweep_data=list_of_sweep_properties,
            list_of_sweep_types=self.sweep_loop_types,
            list_of_sweep_names=self.sweep_loop_levels,
        )

        # Create a DataFrame with the cascaded sweep data and metadata in the columns.
        self.input_data = input_data
        self.input_data.columns = self._build_multiindex_columns(
            names=[str(col) for col in self.input_data.columns],
            unit_map=unit_map,
            group_map=sweep_map,
        )

        # Print loop lengths
        self.sweep_loop_lengths = [
            self._get_loop_length(node) for node in self.sweep_loop_nodes
        ]
        print(f"Loop names: {self.sweep_loop_levels}")
        print(f"Loop lengths: {self.sweep_loop_lengths}")


        # Input table changed -> reset outputs to aligned empty frame
        self._reset_outputs_to_inputs_index()

        # Record the current switch mapping as part of the input configuration.
        self.add_material_metadata_to_input_data()

        # Add geometry_idx and internal_idx columns to the input data
        self.add_numbering_of_geometries_to_input_data()

        print("--------------------------------")
        print("Data updated from MPh-model.")
        print(f"Input data shape: {self.input_data.shape}")
        print(f"Reset output data to shape of the input data: {self.output_data.shape}")
        print(f"Combined shape: {self.combined_data.shape}")



    def add_numbering_of_geometries_to_input_data(self):
        """Add geometry_idx and internal_idx columns."""

        if self.input_data is None:
            raise ValueError(
                "No input data available. Please set up the sweeps and run the simulation first."
            )
        df = self.input_data.copy()

        if not isinstance(df.columns, pd.MultiIndex):
            raise ValueError(
                "Expected MultiIndex columns containing name, unit, and group levels."
            )

        if "group" not in df.columns.names:
            raise ValueError(
                f"No column level named 'group'. "
                f"Available levels: {df.columns.names}"
            )

        # Read the values from the "group" column-header level
        group_values = (
            df.columns.get_level_values("group")
            .astype(str)
            .str.strip()
            .str.casefold()
        )

        # Full MultiIndex labels of geometry columns
        geometry_cols = df.columns[
            group_values == "geometry sweep"
        ].tolist()

        if not geometry_cols:
            raise ValueError(
                "No columns belonging to 'Geometry Sweep' were found. "
                f"Available groups: "
                f"{df.columns.get_level_values('group').unique().tolist()}"
            )

        # print("Geometry columns:", geometry_cols)

        # Number unique geometries in order of first appearance
        geometry_keys = pd.MultiIndex.from_frame(df.loc[:, geometry_cols])
        geometry_idx = pd.factorize(geometry_keys, sort=False)[0]

        # Number rows within each geometry
        internal_idx = (
            pd.Series(geometry_idx, index=df.index)
            .groupby(geometry_idx, sort=False)
            .cumcount()
            .to_numpy()
        )

        # New column labels matching the existing three-level columns
        geometry_idx_col = ("geometry_idx", "", "Indexing")
        internal_idx_col = ("internal_idx", "", "Indexing")

        df[geometry_idx_col] = geometry_idx
        df[internal_idx_col] = internal_idx

        # Optionally save the result
        self.input_data = df

        # Print a message about the added columns
        print(
            f"Added 'geometry_idx' and 'internal_idx' columns to input_data. "
            f"New shape: {self.input_data.shape}"
        )

    def add_material_metadata_to_input_data(self) -> None:
        """Record switch labels and feature tags alongside their numeric values."""
        if self.input_data is None or not isinstance(self.input_data.columns, pd.MultiIndex):
            raise ValueError("Material metadata requires input data with MultiIndex columns.")

        seen: set[str] = set()
        for node, sweep_type in zip(self.sweep_loop_nodes, self.sweep_loop_types):
            if sweep_type != "MaterialSweep":
                continue
            parameters = node.property("pname")
            if isinstance(parameters, str):
                parameters = [parameters]
            for parameter in parameters:
                parameter = str(parameter)
                if parameter in seen:
                    raise ValueError(f"Material switch '{parameter}' is swept more than once.")
                seen.add(parameter)
                columns = [column for column in self.input_data.columns if column[0] == parameter]
                if len(columns) != 1:
                    raise ValueError(f"Expected exactly one input column for switch '{parameter}'.")
                entries = self._get_switch_material_features(parameter)
                values = pd.to_numeric(self.input_data[columns[0]], errors="coerce")
                invalid = values.isna() | (values % 1 != 0) | (values < 1) | (values > len(entries))
                if invalid.any():
                    raise ValueError(
                        f"Invalid material index for switch '{parameter}' at rows "
                        f"{values.index[invalid].tolist()}."
                    )
                indices = values.astype(int) - 1
                group = node.name()
                self.input_data[(f"{parameter}_name", "", group)] = [
                    entries[index][1] for index in indices
                ]
                self.input_data[(f"{parameter}_tag", "", group)] = [
                    entries[index][0] for index in indices
                ]

    def _get_component_materials(self, component_tag: str = "comp1"):
        """Return the COMSOL material list for a component."""
        return self.model.java.component(component_tag).material()

    def _get_switch_material_features(self, parameter_name: str) -> list[tuple[str, str]]:
        parts = parameter_name.split(".")
        if len(parts) < 3 or parts[0] != "matsw":
            raise ValueError(f"Invalid material-switch parameter: {parameter_name!r}")
        component_tag, switch_tag = parts[-2:]
        materials = self._get_component_materials(component_tag)
        features = materials.get(switch_tag).feature()
        return [(str(tag), str(features.get(tag).label())) for tag in features.tags()]

    def _get_switch_material_names(self, parameter_name: str) -> list[str]:
        return [name for _, name in self._get_switch_material_features(parameter_name)]

    def _material_switch_parameters(self) -> list[str]:
        parameters = []
        for node, sweep_type in zip(self.sweep_loop_nodes, self.sweep_loop_types):
            if sweep_type == "MaterialSweep":
                names = node.property("pname")
                if isinstance(names, str):
                    names = [names]
                parameters.extend(str(name) for name in names)
        return parameters

    @staticmethod
    def _input_column(frame: pd.DataFrame, name: str) -> tuple:
        columns = [column for column in frame.columns if column[0] == name]
        if len(columns) != 1 or not isinstance(columns[0], tuple):
            raise ValueError(f"Expected exactly one input column named '{name}'.")
        return columns[0]

    def _validate_material_mapping(self, frame: pd.DataFrame) -> list[tuple[str, pd.Series]]:
        parameters = self._material_switch_parameters()
        recorded = {
            column[0]
            for column in frame.columns
            if isinstance(column, tuple) and isinstance(column[0], str)
            and column[0].startswith("matsw.") and not column[0].endswith(("_name", "_tag"))
        }
        if len(set(parameters)) != len(parameters) or set(parameters) != recorded:
            raise ValueError("Material switch parameters differ from the input snapshot.")
        values_by_switch = []
        for parameter in parameters:
            values = pd.to_numeric(frame[self._input_column(frame, parameter)], errors="raise")
            entries = self._get_switch_material_features(parameter)
            invalid = values.isna() | (values % 1 != 0) | (values < 1) | (values > len(entries))
            if invalid.any():
                raise ValueError(f"Invalid material indices for switch '{parameter}'.")
            indices = values.astype(int).to_numpy() - 1
            expected_names = [entries[index][1] for index in indices]
            expected_tags = [entries[index][0] for index in indices]
            names = frame[self._input_column(frame, f"{parameter}_name")].tolist()
            tags = frame[self._input_column(frame, f"{parameter}_tag")].tolist()
            if names != expected_names or tags != expected_tags:
                raise ValueError(f"Material mapping changed for switch '{parameter}'.")
            values_by_switch.append((parameter, values))
        return values_by_switch

    def _verify_material_solution(self, frame: pd.DataFrame) -> None:
        """Check recorded material identities against the model and solution."""
        for parameter, values in self._validate_material_mapping(frame):
            actual = np.asarray(
                self.model.evaluate(parameter, unit="1", dataset=self.solution_dataset_name)
            ).reshape(-1)
            if actual.size != len(values) or not np.allclose(
                actual, values.to_numpy(dtype=float), rtol=0, atol=1e-9
            ):
                raise ValueError(
                    f"Solved material indices for switch '{parameter}' do not match the input snapshot."
                )

    def _require_verified_material_snapshot(self) -> None:
        if self._material_switch_parameters():
            if not self._material_snapshot_verified or self.input_data is None or self._solved_input_data is None:
                raise ValueError(
                    "Material snapshot is not verified. Simulate or load_solved_input_data() first."
                )
            if not self.input_data.equals(self._solved_input_data):
                raise ValueError("Input data changed after the material snapshot was verified.")
            self._verify_material_solution(self.input_data)
            self._verify_arbitrary_solution(self.input_data)

    def _verify_arbitrary_solution(self, frame: pd.DataFrame) -> None:
        for name, unit in getattr(self, "_arbitrary_columns", None) or []:
            expected = pd.to_numeric(frame[self._input_column(frame, name)], errors="raise")
            actual = np.asarray(
                self.model.evaluate(name, unit=unit or "1", dataset=self.solution_dataset_name)
            ).reshape(-1)
            if actual.size != len(expected) or not np.allclose(
                actual, expected.to_numpy(dtype=float), rtol=1e-10, atol=1e-9
            ):
                raise ValueError(f"Solved {name} values do not match arbitrary sweep input rows.")

    def _load_arbitrary_input_data(self, path: str | Path) -> None:
        """Restore an arbitrary input snapshot and verify it against the solution."""
        source = Path(path)
        saved = pd.read_csv(source, header=[0, 1, 2], index_col=0, dtype=str, keep_default_na=False)
        saved.columns = pd.MultiIndex.from_tuples(
            [tuple("" if str(value).startswith("Unnamed:") else str(value) for value in column)
             for column in saved.columns],
            names=list(METADATA_ROW_NAMES),
        )
        verified_column = ("material_snapshot_verified", "", "Provenance")
        if saved.empty or verified_column not in saved or not saved[verified_column].str.lower().eq("true").all():
            raise ValueError(f"{source}: no verified material snapshot.")
        saved = saved.drop(columns=[verified_column])
        names = saved.columns.get_level_values("name")
        if saved.columns.has_duplicates or names.has_duplicates:
            raise ValueError(f"{source}: duplicate input column names.")
        if saved.index.astype(str).tolist() != [str(index) for index in range(len(saved))]:
            raise ValueError(f"{source}: invalid input row indices.")

        switches = self._material_switch_parameters()
        if len(switches) != 1:
            raise ValueError("Arbitrary snapshot reload requires exactly one material switch.")
        switch = switches[0]
        text_columns = {f"{switch}_name", f"{switch}_tag"}
        for column in saved.columns:
            if column[0] not in text_columns:
                saved[column] = pd.to_numeric(saved[column], errors="raise")
                if not np.isfinite(saved[column].to_numpy(dtype=float)).all():
                    raise ValueError(f"{source}: nonfinite input values for {column[0]}.")
        saved.index = pd.RangeIndex(len(saved))
        for name in ("case_geometry_id", "case_id", "freq", "geometry_idx", "internal_idx"):
            self._input_column(saved, name)
        geometry_ids = saved[self._input_column(saved, "case_geometry_id")]
        case_ids = saved[self._input_column(saved, "case_id")]
        geometry_indices = saved[self._input_column(saved, "geometry_idx")]
        internal_indices = saved[self._input_column(saved, "internal_idx")]
        if (
            (geometry_ids < 1).any() or (geometry_ids % 1 != 0).any()
            or (case_ids < 1).any() or (case_ids % 1 != 0).any()
            or not np.array_equal(geometry_indices.to_numpy(), geometry_ids.to_numpy() - 1)
            or not np.array_equal(
                internal_indices.to_numpy(), geometry_ids.groupby(geometry_ids, sort=False).cumcount().to_numpy()
            )
        ):
            raise ValueError(f"{source}: invalid geometry or case identities.")

        geometry_nodes = [node for node in self.sweep_loop_nodes if node.type() == "BatchSweep"]
        if len(geometry_nodes) != 1:
            raise ValueError("Arbitrary snapshot reload requires one geometry Batch Sweep.")
        geometry_names = geometry_nodes[0].property("pname")
        if isinstance(geometry_names, str):
            geometry_names = [geometry_names]
        for name in geometry_names:
            self._input_column(saved, str(name))
        columns = [
            (str(column[0]), str(column[1]))
            for column in saved.columns
            if column[0] not in text_columns | {switch, "geometry_idx", "internal_idx"}
        ]
        self._arbitrary_columns = columns
        self._verify_material_solution(saved)
        self._verify_arbitrary_solution(saved)
        self.input_data = saved
        self._reset_outputs_to_inputs_index()
        self._solved_input_data = saved.copy(deep=True)
        self._material_snapshot_verified = True

    def load_solved_input_data(self, path: str | Path | None = None) -> None:
        """Restore and verify an input dataframe saved after a successful solve."""
        self._material_snapshot_verified = False
        self._solved_input_data = None
        if self.input_data is None:
            raise ValueError("No current input data is available.")
        source = Path(path) if path is not None else self.dir_global_data / "input_data.csv"
        saved = pd.read_csv(source, header=[0, 1, 2], index_col=0, dtype=str, keep_default_na=False)
        saved.columns = pd.MultiIndex.from_tuples(
            [
                tuple("" if str(value).startswith("Unnamed:") else str(value) for value in column)
                for column in saved.columns
            ],
            names=list(METADATA_ROW_NAMES),
        )
        verified_column = ("material_snapshot_verified", "", "Provenance")
        if saved.empty or verified_column not in saved or not saved[verified_column].str.lower().eq("true").all():
            raise ValueError(
                f"{source}: no verified material snapshot; rerun the simulation and save its input data."
            )
        saved = saved.drop(columns=[verified_column])
        current = self.input_data.copy()
        current.columns = pd.MultiIndex.from_tuples(
            [
                tuple("" if pd.isna(value) else str(value) for value in column)
                for column in current.columns
            ],
            names=list(METADATA_ROW_NAMES),
        )
        if not saved.columns.equals(current.columns) or len(saved) != len(current):
            raise ValueError(f"{source}: input columns or row count differ from the current model.")
        if saved.index.astype(str).tolist() != current.index.astype(str).tolist():
            raise ValueError(f"{source}: input row indices differ from the current model.")
        for column in current.columns:
            if pd.api.types.is_numeric_dtype(current[column]):
                numeric = pd.to_numeric(saved[column], errors="raise")
                if not np.allclose(numeric, current[column], rtol=1e-12, atol=1e-12):
                    raise ValueError(f"{source}: input values differ for '{column[0]}'.")
                saved[column] = numeric
            elif saved[column].tolist() != current[column].astype(str).tolist():
                raise ValueError(f"{source}: input values differ for '{column[0]}'.")
        saved.index = self.input_data.index
        self._verify_material_solution(saved)
        self.input_data = saved
        self._reset_outputs_to_inputs_index()
        self._solved_input_data = saved.copy(deep=True)
        self._material_snapshot_verified = True

    def _resolve_material(
        self, material: str, component_tag: str = "comp1", switch_tag: str | None = None
    ):
        """Resolve a material or material-switch feature by tag or label."""
        materials = self._get_component_materials(component_tag)
        material_tags = [switch_tag] if switch_tag is not None else list(materials.tags())
        matches = []
        for material_tag in material_tags:
            material_entity = materials.get(material_tag)
            if switch_tag is None and material in {str(material_tag), str(material_entity.label())}:
                matches.append(material_entity)

            for feature_tag in material_entity.feature().tags():
                feature = material_entity.feature().get(feature_tag)
                if material in {str(feature_tag), str(feature.label())}:
                    matches.append(feature)

        if not matches:
            raise KeyError(
                f"Material '{material}' was not found in component '{component_tag}'"
                + (f", switch '{switch_tag}'." if switch_tag else ".")
            )
        if len(matches) > 1:
            raise ValueError(
                f"Material '{material}' is ambiguous in component '{component_tag}'; "
                "specify switch_tag or use a unique feature tag."
            )
        return matches[0]

    @staticmethod
    def _read_java_properties(entity) -> dict[str, Any]:
        """Read COMSOL properties using their Java-reported value types."""
        getters = {
            "boolean": "getBoolean",
            "booleanarray": "getBooleanArray",
            "booleanmatrix": "getBooleanMatrix",
            "double": "getDouble",
            "doublearray": "getDoubleArray",
            "doublematrix": "getDoubleMatrix",
            "file": "getString",
            "int": "getInt",
            "intarray": "getIntArray",
            "intmatrix": "getIntMatrix",
            "string": "getString",
            "stringarray": "getStringArray",
            "stringmatrix": "getStringMatrix",
        }
        values = {}
        for property_name in entity.properties():
            value_type = str(entity.getValueType(property_name)).lower()
            getter_name = getters.get(value_type)
            if getter_name is None:
                values[property_name] = None
                continue
            values[property_name] = getattr(entity, getter_name)(property_name)
        return values

    def get_material_overview(
        self,
        component_tag: str = "comp1",
        include_switch_features: bool = True,
    ) -> pd.DataFrame:
        """Return material and material-switch names, tags, and types.

        Switch subfeatures are included as additional rows with their parent
        switch tag, which makes entries such as ``N49 (LEA_MTB)`` addressable.
        """
        rows = []
        materials = self._get_component_materials(component_tag)
        for material_tag in materials.tags():
            material = materials.get(material_tag)
            rows.append(
                {
                    "name": str(material.label()),
                    "tag": str(material_tag),
                    "type": str(material.materialType()),
                    "parent_tag": None,
                }
            )

            if include_switch_features:
                for feature_tag in material.feature().tags():
                    feature = material.feature().get(feature_tag)
                    rows.append(
                        {
                            "name": str(feature.label()),
                            "tag": str(feature_tag),
                            "type": str(feature.materialType()),
                            "parent_tag": str(material_tag),
                        }
                    )
        return pd.DataFrame(rows, columns=["name", "tag", "type", "parent_tag"])

    def get_material_property_group_overview(
        self,
        material: str,
        component_tag: str = "comp1",
        switch_tag: str | None = None,
    ) -> pd.DataFrame:
        """List the property groups available on a material.

        The returned ``tag`` is the value required by methods such as
        :meth:`get_material_properties` and
        :meth:`get_material_function_overview`.
        """
        entity = self._resolve_material(material, component_tag, switch_tag)
        property_groups = entity.propertyGroup()
        rows = []
        for group_tag in property_groups.tags():
            group = property_groups.get(group_tag)
            rows.append(
                {
                    "material": str(entity.label()),
                    "property_group": str(group.label()),
                    "tag": str(group_tag),
                    "type": str(group.getType()),
                }
            )

        return pd.DataFrame(
            rows,
            columns=["material", "property_group", "tag", "type"],
        )

    def get_material_function_overview(
        self,
        material: str,
        property_group: str | None = None,
        component_tag: str = "comp1",
        switch_tag: str | None = None,
    ) -> pd.DataFrame:
        """List function tags and metadata for a material property group.

        If ``property_group`` is omitted, functions from every material property
        group are returned. The function ``tag`` in the result is the value
        required by :meth:`get_material_function_properties` and
        :meth:`set_material_function_property`.
        """
        entity = self._resolve_material(material, component_tag, switch_tag)
        property_groups = entity.propertyGroup()
        group_tags = (
            [property_group]
            if property_group is not None
            else [str(tag) for tag in property_groups.tags()]
        )

        rows = []
        for group_tag in group_tags:
            functions = property_groups.get(group_tag).func()
            for function_tag in functions.tags():
                function = functions.get(function_tag)
                rows.append(
                    {
                        "material": str(entity.label()),
                        "property_group": str(group_tag),
                        "function_tag": str(function_tag),
                        "name": str(function.label()),
                        "type": str(function.getType()),
                    }
                )

        return pd.DataFrame(
            rows,
            columns=[
                "material",
                "property_group",
                "function_tag",
                "name",
                "type",
            ],
        )

    def get_material_properties(
        self,
        material: str,
        property_group: str = "def",
        component_tag: str = "comp1",
        switch_tag: str | None = None,
    ) -> dict[str, Any]:
        """Return all values in a material property group."""
        entity = self._resolve_material(material, component_tag, switch_tag)
        return self._read_java_properties(entity.propertyGroup(property_group))

    def set_material_property(
        self,
        material: str,
        property_name: str,
        value: Any,
        property_group: str = "def",
        component_tag: str = "comp1",
        switch_tag: str | None = None,
    ) -> None:
        """Set one property on a material or material-switch feature."""
        entity = self._resolve_material(material, component_tag, switch_tag)
        entity.propertyGroup(property_group).set(property_name, value)
        self._material_snapshot_verified = False
        self._solved_input_data = None

    def get_material_function_properties(
        self,
        material: str,
        function_tag: str,
        property_group: str = "MagneticLosses",
        component_tag: str = "comp1",
        switch_tag: str | None = None,
    ) -> dict[str, Any]:
        """Return all values of a function inside a material property group."""
        entity = self._resolve_material(material, component_tag, switch_tag)
        function = entity.propertyGroup(property_group).func().get(function_tag)
        return self._read_java_properties(function)

    def set_material_function_property(
        self,
        material: str,
        function_tag: str,
        property_name: str,
        value: Any,
        property_group: str = "MagneticLosses",
        component_tag: str = "comp1",
        switch_tag: str | None = None,
    ) -> None:
        """Set one property on a material property-group function.

        For example, the filename of the N49 interpolation function can be
        changed with ``property_name="filename"`` and a string path value.
        """
        entity = self._resolve_material(material, component_tag, switch_tag)
        function = entity.propertyGroup(property_group).func().get(function_tag)
        function.set(property_name, value)
        self._material_snapshot_verified = False
        self._solved_input_data = None

    def set_material_function_path(
        self,
        material: str,
        property_group: str,
        material_path: str | Path,
        material_file_name: str,
        component_tag: str = "comp1",
        switch_tag: str | None = None,
    ) -> None:
        """Set the filename of the first interpolation function in a property group.

        The material function is resolved through the public material API, so this
        also works for material-switch features addressed by their displayed name.
        """
        function_overview = self.get_material_function_overview(
            material=material,
            property_group=property_group,
            component_tag=component_tag,
            switch_tag=switch_tag,
        )
        if function_overview.empty:
            raise ValueError(
                f"No material functions found for '{material}' in "
                f"property group '{property_group}'."
            )
        if len(function_overview) > 1:
            warnings.warn(
                f"Found {len(function_overview)} interpolation functions for "
                f"'{material}' in property group '{property_group}'; using the "
                "first one.",
                UserWarning,
                stacklevel=2,
            )

        function_tag = str(function_overview.iloc[0]["function_tag"])
        filename = Path(material_path) / material_file_name
        self.set_material_function_property(
            material=material,
            function_tag=function_tag,
            property_name="filename",
            value=str(filename),
            property_group=property_group,
            component_tag=component_tag,
            switch_tag=switch_tag,
        )
    

    def set_material_sweep(
        self,
        sweep_name: str,
        material_names: list[str] | Mapping[str, list[str]],
        sweep_type: Literal["sparse", "filled"] = "filled",
    ) -> None:
        """Set material labels for one or more switches in a sweep node."""
        self._require_cascaded_configuration()
        if sweep_name not in self.sweep_loop_levels:
            raise ValueError(f"Sweep name '{sweep_name}' not found in the model.")
        sweep_index = self.sweep_loop_levels.index(sweep_name)
        node = self.sweep_loop_nodes[sweep_index]
        if node.type() != "MaterialSweep":
            raise ValueError(f"Sweep '{sweep_name}' is not a material sweep.")
        parameter_names = node.property("pname")
        if isinstance(parameter_names, str):
            parameter_names = [parameter_names]
        if parameter_names is None or len(parameter_names) == 0:
            raise ValueError("The material sweep must reference at least one material switch.")
        parameter_names = [str(name) for name in parameter_names]
        if len(set(parameter_names)) != len(parameter_names):
            raise ValueError("The material sweep references a switch more than once.")
        if sweep_type not in {"filled", "sparse"}:
            raise ValueError("sweep_type must be 'filled' or 'sparse'.")
        if isinstance(material_names, list):
            if len(parameter_names) != 1:
                raise ValueError("Specify material labels for each switch using a mapping.")
            selections = {parameter_names[0]: material_names}
        elif isinstance(material_names, Mapping):
            selections = material_names
        else:
            raise ValueError("material_names must be a list or a switch-to-labels mapping.")
        if set(selections) != set(parameter_names):
            raise ValueError(f"Expected material labels for switches {parameter_names}.")

        value_rows = []
        for parameter_name in parameter_names:
            names = selections[parameter_name]
            if not isinstance(names, list) or not names or any(
                not isinstance(name, str) or not name for name in names
            ):
                raise ValueError(f"Switch '{parameter_name}' needs a non-empty list of labels.")
            available_names = self._get_switch_material_names(parameter_name)
            indices = []
            for name in names:
                matches = [
                    index + 1 for index, label in enumerate(available_names) if label == name
                ]
                if not matches:
                    raise ValueError(f"Material '{name}' is not in switch '{parameter_name}'.")
                if len(matches) > 1:
                    raise ValueError(f"Material '{name}' is ambiguous in switch '{parameter_name}'.")
                indices.append(matches[0])
            value_rows.append(np.asarray(indices, dtype=np.float64))
        if sweep_type == "sparse" and len({len(row) for row in value_rows}) != 1:
            raise ValueError("Sparse material sweeps require equally many labels for each switch.")

        set_material_sweep(
            sweep_node=node,
            material_names=parameter_names,
            material_values=value_rows,
            sweep_type=sweep_type,
        )

        self._update_data_from_model()
        self.add_numbering_of_geometries_to_input_data()

    def set_parametric_sweep(
        self,
        sweep_name: str,
        param_names: list[str],
        param_units: list[str],
        param_values: list[list[float] | np.ndarray],
        sweep_type: str = "sparse",
    ):
        """Set the data for a specific parametric sweep."""
        self._require_cascaded_configuration()
        if sweep_name not in self.sweep_loop_levels:
            raise ValueError(f"Sweep name '{sweep_name}' not found in the model.")
        sweep_index = self.sweep_loop_levels.index(sweep_name)

        if sweep_type == "sparse" and any(len(row) != len(param_values[0]) for row in param_values):
            raise ValueError(
                "For 'sparse' sweeps, all parameter value rows must have the same length."
            )

        set_parametric_sweep(
            sweep_node=self.sweep_loop_nodes[sweep_index],
            param_names=param_names,
            param_units=param_units,
            param_values=[np.asarray(row, dtype=np.float64) for row in param_values],
            sweep_type=sweep_type,
        )

        self._update_data_from_model()
        self.add_numbering_of_geometries_to_input_data()

    def set_frequency_sweep(
        self,
        sweep_name: str,
        frequency_values: list[float] | np.ndarray,
        frequency_unit: str = "Hz",
    ) -> None:
        """Set a frequency sweep and refresh the input and output tables."""
        self._require_cascaded_configuration()
        if sweep_name not in self.sweep_loop_levels:
            raise ValueError(f"Sweep name '{sweep_name}' not found in the model.")
        values = np.asarray(frequency_values, dtype=np.float64)
        if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
            raise ValueError("Frequency values must be a non-empty, finite 1D sequence.")
        node = self.sweep_loop_nodes[self.sweep_loop_levels.index(sweep_name)]
        set_frequency_sweep(node, values, frequency_unit)
        self._update_data_from_model()

    def _require_cascaded_configuration(self) -> None:
        if getattr(self, "_arbitrary_columns", None):
            raise ValueError(
                "The model is configured for an arbitrary sweep; load a fresh model "
                "before changing cascaded sweep settings."
            )

    # Simulation
    def simulate(self):
        """Run the cascaded sweep simulation."""

        self._material_snapshot_verified = False
        self._solved_input_data = None
        if self.input_data is None:
            raise ValueError("No input data available for solution verification.")
        self._validate_material_mapping(self.input_data)
        self._reset_outputs_to_inputs_index()
        previous_datasets = set(self.model.datasets())
        if self.sweep_loop_types[0] == "BatchSweep":
            absolute_path_to_batch_dir = Path(self.dir_batch_data).absolute()
            self.sweep_loop_nodes[0].property(
                "batchdir", str(absolute_path_to_batch_dir)
            )
            print(
                f"Batch directory for the geometric sweep set to: {absolute_path_to_batch_dir}"
            )

        if not getattr(self, "_arbitrary_columns", None):
            try:
                self.model.build()
            except Exception:
                pass
        self.model.solve(self.study_name)

        self._rename_last_dataset(self.solution_dataset_name, previous_datasets)
        if self.input_data is None:
            raise ValueError("No input data available for solution verification.")
        self._verify_material_solution(self.input_data)
        self._verify_arbitrary_solution(self.input_data)
        self._solved_input_data = self.input_data.copy(deep=True)
        self._material_snapshot_verified = True

    def _rename_last_dataset(self, new_name: str, previous_datasets: set[str]):
        """Rename the last dataset in the model."""
        datasets = self.model.datasets()
        created = [name for name in datasets if name not in previous_datasets]
        if not datasets:
            raise RuntimeError("The simulation did not produce a dataset.")
        target = created[-1] if created else datasets[-1]
        if target == new_name:
            return
        if new_name in datasets:
            index = 1
            while f"{new_name} (previous {index})" in datasets:
                index += 1
            old_dataset = self.model / "datasets" / new_name
            old_dataset.rename(f"{new_name} (previous {index})")
        dataset = self.model / "datasets" / target
        dataset.rename(new_name)

    # Post processing of global data
    def post_process_globals(self, post_processing_exprs: dict[str, dict[str, str]]):
        """Perform post-processing and write results to output_data only."""
        if self.input_data is None:
            raise ValueError(
                "No input data available. Please set up the sweeps and run the simulation first."
            )

        self._require_verified_material_snapshot()

        for column_name, spec in post_processing_exprs.items():
            values = self.model.evaluate(
                expression=spec["expression"],
                unit=spec["unit"],
                dataset=self.solution_dataset_name,
            )
            column_key = (column_name, spec.get("unit"), "post-processing")
            self.output_data.loc[:, column_key] = values

    def save_global_data(self):
        """Save input/output dataframes to disk.

        Folder structure:
            <folder>/
                input_data.csv
                output_data.csv
        """
        target_dir = Path(self.dir_global_data)
        target_dir.mkdir(parents=True, exist_ok=True)

        # Save tabular data
        if self._material_snapshot_verified:
            self._require_verified_material_snapshot()
        input_df = self.input_data.copy() if self.input_data is not None else pd.DataFrame()
        if isinstance(input_df.columns, pd.MultiIndex):
            input_df[("material_snapshot_verified", "", "Provenance")] = self._material_snapshot_verified
        input_df.to_csv(target_dir / "input_data.csv", index=True)
        self.output_data.to_csv(target_dir / "output_data.csv", index=True)

        print(f"Saved result data to: {target_dir.resolve()}")

    # Working with selections and datasets
    def print_available_selections(self):
        """
        Print the available selections in the model.
        """
        print("Available selections:")
        for tag in self.model.java.selection().tags():
            selection = self.model.java.selection(tag)
            print("  ", tag, selection.label())

    def _get_selection_tag(
        self, selection_name, selection_type: Literal["dom", "bnd", "pt"] = "dom"
    ) -> str:
        """
        Get the tag of the selection with the given name.
        """
        return next(
            str(tag)
            for tag in self.model.java.selection().tags()
            if self.model.java.selection(str(tag)).label() == selection_name
            and str(tag).endswith("_" + selection_type)
        )

    def _duplicate_solution_dataset(self, duplicate_name):
        """
        Duplicate a dataset and rename it.
        """
        # Get the node of the solution dataset
        solution_dataset = self.model / "datasets" / self.solution_dataset_name

        # Get the node of the newly created dataset
        new_dataset = self.node_datasets.create(
            solution_dataset.type(), name=duplicate_name
        )

        # Get the solution from the original dataset and set it to the new dataset
        new_dataset.property("solution", value=solution_dataset.property("solution"))

        return new_dataset

    def create_dataset_selection(
        self,
        selection_name: str,
        selection_type: Literal["dom", "bnd", "pt"] = "dom",
        selection_dataset_name: str | None = None,
    ):
        """
        Create a dataset from a selection.
        """
        # Handle default dataset name if not provided
        if selection_dataset_name is None:
            selection_dataset_name = f"{selection_name}_{selection_type}"

        # Check if the selection dataset already exists
        if selection_dataset_name in self.model.datasets():
            print(f"Dataset '{selection_dataset_name}' already exists.")
        else:
            # Get the selection tag from name and type
            selection_tag = self._get_selection_tag(selection_name, selection_type)

            # Duplicate the solution dataset to create a new dataset for the selection
            new_dataset = self._duplicate_solution_dataset(selection_dataset_name)

            # Set the selection for the dataset to the selected tag through the Java API
            new_dataset.java.selection().named(selection_tag)

            print(
                f"Creating dataset '{selection_dataset_name}' from selection '{selection_name}' of type '{selection_type}'."
            )

    # Loop-Level
    def _get_looplevel_array(self):
        """Create loop-level arrays."""
        return [list(range(1, length + 1)) for length in self.sweep_loop_lengths]

    @staticmethod
    def _pack_looplevels_per_geometry(
        geometry_levels: list[int],
        material_levels: list[int],
        excitation_levels: list[int],
        frequency_levels: list[int],
    ) -> list[list[list[int]]]:
        """
        Pack loop levels for each geometry configuration.

            returns:
                [
                    [frequency_levels, excitation_levels, material_levels_for_geometry_0],
                    [frequency_levels, excitation_levels, material_levels_for_geometry_1],
                    [frequency_levels, excitation_levels, material_levels_for_geometry_2],
                    ...
                ]

        :param geometry_levels: List of geometry levels.
        :param material_levels: List of material levels.
        :param excitation_levels: List of excitation levels.
        :param frequency_levels: List of frequency levels.
        :return: A list of loop levels for each geometry configuration.
        """

        material_count = len(material_levels)

        return [
            [
                list(frequency_levels),
                list(excitation_levels),
                [
                    geometry_index * material_count + material_index + 1
                    for material_index in range(material_count)
                ],
            ]
            for geometry_index, _ in enumerate(geometry_levels)
        ]

    def get_looplevels_per_geometry(self) -> list[list[list[int]]]:
        """
        Get the loop levels for each geometry configuration.

            returns:
                [
                    [frequency_levels, excitation_levels, material_levels_for_geometry_0],
                    [frequency_levels, excitation_levels, material_levels_for_geometry_1],
                    ...
                ]

        :return: A list of loop levels for each geometry configuration.
        """
        if getattr(self, "_arbitrary_columns", None):
            raise NotImplementedError(
                "Automatic field loop selection for arbitrary sweeps is not supported yet."
            )
        if len(self._material_switch_parameters()) > 1:
            raise NotImplementedError(
                "Automatic field loop selection is not supported for multiple material "
                "switches; COMSOL loop ordering must be verified for this model."
            )
        looplevel_array = self._get_looplevel_array()
        print(f"Loop levels from COMSOL: {looplevel_array}")

        if self.sweep_loop_types == [
            "BatchSweep",
            "MaterialSweep",
            "Parametric",
            "CoilCurrentCalculation",
            "Frequency",
        ]:
            # The 'CoilCurrentCalculation' sweep type does not add any additional loops,
            # so we can ignore it in the loop level packing.
            return self._pack_looplevels_per_geometry(
                looplevel_array[0],
                looplevel_array[1],
                looplevel_array[2],
                looplevel_array[4],
            )

        elif self.sweep_loop_types == [
            "BatchSweep",
            "MaterialSweep",
            "Parametric",
            "Frequency",
        ]:
            return self._pack_looplevels_per_geometry(
                looplevel_array[0],
                looplevel_array[1],
                looplevel_array[2],
                looplevel_array[3],
            )

        else:
            raise ValueError(
                "Sweep configuration is not valid. Expected ['BatchSweep', 'MaterialSweep', 'Parametric', 'CoilCurrentCalculation' (optional), 'Frequency']."
            )

    # Post processing of field data
    def export_fields_on_geometry(
        self,
        dataset_name: str,
        expressions: list[str],
        descriptions: list[str],
        units: list[str],
        looplevel: list[list[int]],
        looplevelinput: list[str],
        geometry_no: int,
        sub_folder: str | None = None,
    ):
        """
        Export a datasheet with expressions.

        It would also be possible to use a single export node to export all expressions at once. However, to maintain a clear and flexible structure of the resulting csv files, by convention every field quantity is exported via a single export node and into a single file. 

        :param dataset_name: Name of the dataset to export.
        :param expressions: List of expressions to export.
        :param descriptions: List of descriptions for the expressions.
        :param units: List of units for the expressions.
        :param looplevel: List of lists specifying the loop levels of the parameter cascode.
        :param looplevelinput: List of strings specifying the loop level input type for each expression.
        """
        self._require_verified_material_snapshot()
        # Check if the dataset exists
        if dataset_name not in self.model.datasets():
            raise ValueError(f"Dataset '{dataset_name}' does not exist.")

        if sub_folder is None:
            sub_folder = dataset_name

        if not Path(self.dir_field_data).joinpath(sub_folder).exists():
            Path(self.dir_field_data).joinpath(sub_folder).mkdir(
                parents=True, exist_ok=True
            )
            print(f"Created sub-folder for field data: {sub_folder}")

        # Get the dataset node
        selected_dataset_node = self.model / "datasets" / dataset_name
        print(f"\nDataset to be exported:           '{selected_dataset_node.name()}'")

        # Check and create the export nodes for each expression
        print("    Check status of export nodes:")
        for expression, description, unit in zip(expressions, descriptions, units):

            # Create an export node for the dataset
            export_name = f"{description} on {dataset_name}"
            if export_name in [node.name() for node in self.node_exports.children()]:
                print(f"        Overwrite export node:    '{export_name}'")
            else:
                print(f"  Create export node:             '{export_name}'")
                self.node_exports.create("Data", name=export_name)

        # Export the data for each expression
        for expression, description, unit in zip(expressions, descriptions, units):

            # Create an export node for the dataset
            export_name = f"{description} on {dataset_name}"

            # Get the export node
            export_node = self.node_exports / export_name

            # print(export_node.properties())  # uncomment for debugging

            # Set the export node properties
            export_node.property("exporttype", "text")
            export_node.property("ifexists", "overwrite")
            export_node.property("data", selected_dataset_node.tag())
            export_node.property("expr", value=[expression])
            export_node.property("looplevel", value=looplevel)
            export_node.property("looplevelinput", value=looplevelinput)
            export_node.property("descr", value=[description])
            export_node.property("unit", value=[unit])

            # Path to the output file for the export
            file_name = f"geometry_{geometry_no}_{description}.txt"
            path2file = str(
                self.dir_field_data
                .joinpath(sub_folder)
                .joinpath(file_name)
                .absolute()
            )

            self.model.export(export_node, file=path2file)
            print(f"    Exported field data to:       '{sub_folder}/{file_name}'")


    def export_fields_on_all_geometries(
        self,
        dataset_name: str,
        post_processing_exprs: dict[str, dict[str, str]],
        sub_folder: str | None = None,
    ):
        """Export field data with expressions."""
        looplevels_per_geometry = self.get_looplevels_per_geometry()

        # Convert the post-processing expressions into lists for the COMSOL export
        expressions = [entry["expression"] for entry in post_processing_exprs.values()]
        labels = [entry["label"] for entry in post_processing_exprs.values()]
        units = [entry["unit"] for entry in post_processing_exprs.values()]

        # Iterate over the loop levels and export the results for each geometry configuration
        for geometry_no, looplevel_arr in enumerate(looplevels_per_geometry):
            self.export_fields_on_geometry(
                dataset_name=dataset_name,
                expressions=expressions,
                descriptions=labels,
                units=units,
                looplevel=looplevel_arr,
                looplevelinput=["manual"] * len(looplevel_arr),
                geometry_no=geometry_no,
                sub_folder=sub_folder,
            )

