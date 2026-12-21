from dataclasses import dataclass, replace
from collections.abc import Callable
from typing import Any, Literal, Mapping, cast
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Import of meta data
from .meta_names import METADATA_ROW_NAMES


@dataclass(slots=True)
class PlotSettings:
    """Configurable plot settings for grouped line plots."""

    x_scale: str = "log"
    y_scale: str = "log"
    show_grid: bool = True
    grid_which: Literal["major", "minor", "both"] = "both"
    grid_alpha: float = 0.3
    line_width: float = 1.8
    line_alpha: float | None = None
    marker_alpha: float | None = None
    color_map_name: str = "viridis"
    color_map: Mapping[Any, Any] | None = None
    line_styles: tuple[str, ...] = ("-", "--", "-.", ":")
    marker_styles: tuple[str | None, ...] = (None,)
    show_color_legend: bool = True
    show_style_legend: bool = True
    color_legend_anchor: tuple[float, float] = (1.02, 1)
    style_legend_anchor: tuple[float, float] = (1.02, 0.45)
    style_legend_color: Any = "black"
    style_value_labels: Mapping[Any, str] | None = None
    legend_loc: Literal[
        "best",
        "upper right",
        "upper left",
        "lower left",
        "lower right",
        "right",
        "center left",
        "center right",
        "lower center",
        "upper center",
        "center",
    ] = "upper left"
    show_title: bool = True
    use_tight_layout: bool = True


@dataclass(slots=True)
class PlotTextOverrides:
    """Optional label/unit overrides for axes and legends."""

    x_label: str | None = None
    x_unit: str | None = None
    y_label: str | None = None
    y_unit: str | None = None
    color_label: str | None = None
    color_unit: str | None = None
    style_label: str | None = None
    style_unit: str | None = None


def monotonic_ranges(
    frame: pd.DataFrame,
    column: str,
) -> list[tuple[int, int]]:
    """Return inclusive positional ranges for consecutive increasing values."""
    positions = frame.index.to_numpy()
    values = pd.to_numeric(frame[column], errors="raise").to_numpy()
    split_points = np.flatnonzero(np.diff(values) <= 0) + 1
    return [
        (int(chunk[0]), int(chunk[-1]))
        for chunk in np.split(positions, split_points)
        if len(chunk)
    ]


def synchronize_axes(
    axes: Any,
    *,
    x: bool = True,
    y: bool = True,
    share_x: bool | None = None,
    share_y: bool | None = None,
) -> None:
    """Use common limits for a collection of Matplotlib axes.

    ``share_x`` and ``share_y`` are explicit aliases for ``x`` and ``y``.
    When provided, they take precedence and mirror Matplotlib's ``sharex``
    and ``sharey`` terminology.
    """
    if share_x is not None:
        x = share_x
    if share_y is not None:
        y = share_y

    axes = np.asarray(axes, dtype=object).reshape(-1).tolist()
    if not axes:
        return

    if x:
        x_limits = [axis.get_xlim() for axis in axes]
        x_min = min(limit[0] for limit in x_limits)
        x_max = max(limit[1] for limit in x_limits)
        for axis in axes:
            axis.set_xlim(x_min, x_max)

    if y:
        y_limits = [axis.get_ylim() for axis in axes]
        y_min = min(limit[0] for limit in y_limits)
        y_max = max(limit[1] for limit in y_limits)
        for axis in axes:
            axis.set_ylim(y_min, y_max)


class DataPlot:
    """Plot helper for scalar metrics stored in result-data tables.

    The class is designed to load data exported by
    ``CascadedSweepModel.save_result_data``.
    """

    def __init__(
        self,
        input_df: pd.DataFrame,
        output_df: pd.DataFrame,
        folder: str | Path | None = None,
    ):
        self.folder = Path(folder) if folder is not None else None

        self.input_df = input_df
        self.output_df = output_df

        self.combined_df = self._build_combined_df()

    @classmethod
    def from_result_folder(
        cls,
        folder: str | Path,
        index_col: int | str | None = 0,
    ) -> "DataPlot":
        """Load result tables from a result-data folder."""
        root = Path(folder)

        input_path = root / "input_data.csv"
        output_path = root / "output_data.csv"

        if not root.exists():
            raise FileNotFoundError(f"Result folder does not exist: {root}")

        if not input_path.exists() and not output_path.exists():
            raise FileNotFoundError(
                f"Neither input_data.csv nor output_data.csv found in: {root}"
            )

        input_df = cls._load_csv(input_path, index_col=index_col)
        output_df = cls._load_csv(output_path, index_col=index_col)

        return cls(
            input_df=input_df,
            output_df=output_df,
            folder=root,
        )

    @staticmethod
    def _parse_complex(value):
        if not isinstance(value, str) or "j" not in value.lower():
            return value

        try:
            return complex(value.strip())
        except ValueError:
            return value


    @classmethod
    def _load_csv(
        cls,
        path: Path,
        index_col: int | str | None = 0,
    ) -> pd.DataFrame:
        """Load CSV, parsing complex values, or return an empty dataframe."""
        if not path.exists():
            return pd.DataFrame()

        df = pd.read_csv(path, index_col=index_col)
        return df.map(cls._parse_complex)

    def _build_combined_df(self) -> pd.DataFrame:
        """Join input and output tables on index."""
        if self.input_df.empty and self.output_df.empty:
            return pd.DataFrame()
        if self.input_df.empty:
            return self.output_df.copy()
        if self.output_df.empty:
            return self.input_df.copy()
        return self.input_df.join(self.output_df, how="left")

    def input_columns(self) -> list[str]:
        """Return available input-column names."""
        return list(self.input_df.columns)

    def output_columns(self) -> list[str]:
        """Return available output-column names."""
        return list(self.output_df.columns)

    def available_columns(self) -> list[str]:
        """Return all available combined-column names."""
        return list(self.combined_df.columns)

    def _copy_with_index(self, selected_index: pd.Index) -> "DataPlot":
        """Return a filtered copy while preserving derived combined columns."""
        filtered_input = self.input_df.loc[
            self.input_df.index.intersection(selected_index)
        ].copy()
        filtered_output = self.output_df.loc[
            self.output_df.index.intersection(selected_index)
        ].copy()

        result = DataPlot(
            input_df=filtered_input,
            output_df=filtered_output,
            folder=self.folder,
        )
        metadata_index = self.combined_df.index.astype(str).str.lower().isin(
            METADATA_ROW_NAMES
        )
        result.combined_df = self.combined_df.loc[
            metadata_index | self.combined_df.index.isin(selected_index)
        ].copy()
        return result

    def filter_rows(
        self,
        filters: dict[str, list[Any] | tuple[Any, ...] | set[Any]],
        *,
        numeric_match: bool = True,
    ) -> "DataPlot":
        """Return a filtered ``DataPlot`` using AND-combined column filters.

        Parameters
        ----------
        filters:
            Mapping from semantic column name (e.g. ``"freq"``) to accepted
            values. Values are matched with OR within each column.
        numeric_match:
            When ``True``, attempts numeric matching via ``pd.to_numeric`` in
            addition to exact/object matching. This makes filters robust against
            string-vs-numeric storage differences.
        """
        if not filters:
            return self._copy_with_index(self.combined_df.index)

        if self.combined_df.empty:
            return self._copy_with_index(self.combined_df.index)

        plot_df = self.combined_df.copy()
        plot_df = plot_df.loc[~plot_df.index.astype(str).str.lower().isin(METADATA_ROW_NAMES)]

        if plot_df.empty:
            return self._copy_with_index(plot_df.index)

        mask = pd.Series(True, index=plot_df.index)

        for column, accepted_values in filters.items():
            key = self._resolve_column_key(column)
            values = list(accepted_values)

            col_mask = plot_df[key].isin(values)

            if numeric_match:
                col_numeric = pd.to_numeric(plot_df[key], errors="coerce")
                vals_numeric = pd.to_numeric(pd.Series(values), errors="coerce")
                vals_numeric = vals_numeric.dropna().tolist()
                if vals_numeric:
                    col_mask = col_mask | col_numeric.isin(vals_numeric)

            mask = mask & col_mask

        selected_index = plot_df.index[mask]

        return self._copy_with_index(selected_index)

    def where(self, predicate: Callable[[pd.DataFrame], pd.Series]) -> "DataPlot":
        """Return a new ``DataPlot`` containing rows selected by ``predicate``.

        Use ``filter_rows`` for exact categorical selections and this method for
        arbitrary conditions such as numeric ranges. The source object is not
        modified.
        """
        plot_df = self.combined_df.copy()
        plot_df = plot_df.loc[~plot_df.index.astype(str).str.lower().isin(METADATA_ROW_NAMES)]

        if plot_df.empty:
            return self._copy_with_index(plot_df.index)

        mask = predicate(plot_df)
        if not isinstance(mask, pd.Series):
            raise TypeError("predicate must return a pandas Series")

        mask = mask.reindex(plot_df.index, fill_value=False).fillna(False).astype(bool)
        selected_index = plot_df.index[mask]
        return self._copy_with_index(selected_index)

    def assert_columns_exist(self, columns: list[str]) -> None:
        """Raise KeyError when one or more columns are not available."""
        available = set(self.combined_df.columns)
        missing = [col for col in columns if col not in available]
        if missing:
            raise KeyError(f"Missing columns: {missing}. Available: {sorted(available)}")

    def _resolve_column_key(self, column: str) -> Any:
        """Resolve a user-facing column name to an actual dataframe column key.

        Supports both flat columns and MultiIndex columns where the first level
        stores the semantic column name.
        """
        if column in self.combined_df.columns:
            return column

        if isinstance(self.combined_df.columns, pd.MultiIndex):
            hits = [c for c in self.combined_df.columns if len(c) > 0 and c[0] == column]
            if len(hits) == 1:
                return hits[0]
            if len(hits) > 1:
                # Prefer output-like columns with no group (4th level None)
                for c in hits:
                    if len(c) >= 4 and c[3] is None:
                        return c
                return hits[0]

        raise KeyError(f"Missing column: {column}. Available: {list(self.combined_df.columns)}")

    def _resolve_meta_column_key(self, column: str) -> Any | None:
        """Resolve column to key for metadata-row lookup; return None when missing."""
        try:
            return self._resolve_column_key(column)
        except KeyError:
            return None

    def _get_meta_text(self, column: str, row_name: str) -> str | None:
        """Read metadata-row text for a semantic column name."""
        key = self._resolve_meta_column_key(column)
        if key is None:
            return None
        return self._read_meta_value(self.combined_df, key, row_name)

    def _label_and_unit(self, column: str) -> tuple[str, str | None]:
        """Return display label and unit from metadata rows."""
        label = self._get_meta_text(column, "label") or column
        unit = self._get_meta_text(column, "unit")
        return label, unit

    def get_unit(self, column: str) -> str | None:
        """Return unit for a column from metadata rows, if available."""
        _, unit = self._label_and_unit(column)
        return unit

    def get_label(self, column: str) -> str:
        """Return display label from metadata rows, falling back to column name."""
        label, _ = self._label_and_unit(column)
        return label

    def format_axis_label(self, column: str) -> str:
        """Return a Matplotlib-friendly axis label with unit if present."""
        label, unit = self._label_and_unit(column)
        return label + " [" + unit + "]" if unit else label

    @staticmethod
    def _fmt_legend_value(value: Any) -> str:
        """Format value for legend labels, preferring compact numeric formatting."""
        try:
            return f"{float(value):.3g}"
        except (TypeError, ValueError):
            return str(value)

    @staticmethod
    def _sort_key(value: Any) -> tuple[int, float | str]:
        """Sort numerically when possible, otherwise lexicographically."""
        try:
            return (0, float(value))
        except (TypeError, ValueError):
            return (1, str(value))

    @staticmethod
    def _read_meta_value(frame: pd.DataFrame, key: Any, row_name: str) -> str | None:
        """Read metadata value from a specific dataframe row and column key."""
        try:
            value = frame.loc[row_name, key]
        except Exception:
            return None
        if pd.isna(value):
            return None
        text = str(value).strip()
        return text or None

    def _legend_title_and_unit(self, column: str, key: Any) -> tuple[str, str | None]:
        """Return legend title and unit for a semantic column name and resolved key."""
        label, unit = self._label_and_unit(column)
        title = label
        return title, unit

    @staticmethod
    def _format_label_with_unit(label: str, unit: str | None) -> str:
        """Return display label with optional unit suffix."""
        return label + " [" + unit + "]" if unit else label

    @staticmethod
    def _apply_text_override(
        base_label: str,
        base_unit: str | None,
        override_label: str | None,
        override_unit: str | None,
    ) -> tuple[str, str | None]:
        """Apply optional label/unit overrides and return effective values."""
        return (
            override_label or base_label,
            base_unit if override_unit is None else override_unit,
        )

    def _prepare_plot_df(self, x_key: Any, y_key: Any, color_key: Any, style_key: Any) -> pd.DataFrame:
        """Return cleaned dataframe used for plotting grouped lines."""
        df = self.combined_df.copy()
        df = df.loc[~df.index.astype(str).str.lower().isin(METADATA_ROW_NAMES)]
        df[x_key] = pd.to_numeric(df[x_key], errors="coerce")
        df[y_key] = pd.to_numeric(df[y_key], errors="coerce")
        df[x_key] = df[x_key].mask(np.isinf(df[x_key]))
        df[y_key] = df[y_key].mask(np.isinf(df[y_key]))
        df = df.dropna(subset=[x_key, y_key, color_key, style_key])
        return df

    def _build_style_maps(
        self,
        df: pd.DataFrame,
        color_key: Any,
        style_key: Any,
        settings: PlotSettings,
    ) -> tuple[
        list[Any],
        list[Any],
        dict[Any, Any],
        dict[Any, str],
        dict[Any, str | None],
    ]:
        """Create ordered color/style values and corresponding matplotlib maps."""
        color_values = sorted(df[color_key].unique(), key=self._sort_key)
        style_values = sorted(df[style_key].unique(), key=self._sort_key)

        if settings.color_map is not None:
            missing_colors = [value for value in color_values if value not in settings.color_map]
            if missing_colors:
                raise ValueError(
                    f"Custom color map is missing values: {missing_colors}"
                )
            color_map = {
                value: settings.color_map[value] for value in color_values
            }
        else:
            cmap = plt.get_cmap(settings.color_map_name, len(color_values))
            color_map = {value: cmap(i) for i, value in enumerate(color_values)}

        line_styles = list(settings.line_styles) if settings.line_styles else ["-"]
        marker_styles = list(settings.marker_styles) if settings.marker_styles else [None]
        line_map = {value: line_styles[i % len(line_styles)] for i, value in enumerate(style_values)}
        marker_map = {value: marker_styles[i % len(marker_styles)] for i, value in enumerate(style_values)}
        return color_values, style_values, color_map, line_map, marker_map

    def _add_legends(
        self,
        ax: Axes,
        color_values: list[Any],
        style_values: list[Any],
        color_map: dict[Any, Any],
        style_map: dict[Any, str],
        marker_map: dict[Any, str | None],
        color_title: str,
        style_title: str,
        color_unit: str | None,
        style_unit: str | None,
        settings: PlotSettings,
    ) -> None:
        """Add separate color and style legends to the axis."""
        color_suffix = f" {color_unit}" if color_unit else ""
        style_suffix = f" {style_unit}" if style_unit else ""

        if settings.show_color_legend:
            color_handles = [
                Line2D(
                    [0],
                    [0],
                    color=color_map[value],
                    lw=2,
                    label=f"{self._fmt_legend_value(value)}{color_suffix}",
                )
                for value in color_values
            ]
            color_legend = ax.legend(
                handles=color_handles,
                title=color_title,
                bbox_to_anchor=settings.color_legend_anchor,
                loc=settings.legend_loc,
            )
            ax.add_artist(color_legend)

        if settings.show_style_legend:
            style_handles = [
                Line2D(
                    [0],
                    [0],
                    color=settings.style_legend_color,
                    linestyle=cast(Any, style_map[value]),
                    marker=cast(Any, marker_map[value]),
                    lw=2,
                    label=(
                        settings.style_value_labels.get(value, str(value))
                        if settings.style_value_labels is not None
                        else self._fmt_legend_value(value)
                    ) + style_suffix,
                )
                for value in style_values
            ]
            ax.legend(
                handles=style_handles,
                title=style_title,
                bbox_to_anchor=settings.style_legend_anchor,
                loc=settings.legend_loc,
            )

    def y_over_x_with_color_and_style(
        self,
        ax: Axes,
        y_col: str = "p_loss",
        x_col: str = "freq",
        color_col: str = "w",
        style_col: str = "b_mean",
        filters: dict[str, list[Any] | tuple[Any, ...] | set[Any]] | None = None,
        settings: PlotSettings | None = None,
        text_overrides: PlotTextOverrides | None = None,
    ) -> None:
        """Plot y(x) grouped by color/style columns with simple legends."""
        settings = settings or PlotSettings()
        text_overrides = text_overrides or PlotTextOverrides()

        # Assign keys for the requested columns
        x_key = self._resolve_column_key(x_col)
        y_key = self._resolve_column_key(y_col)
        color_key = self._resolve_column_key(color_col)
        style_key = self._resolve_column_key(style_col)

        # Assign titles and units for legends and overrides, if provided
        color_title, color_unit = self._legend_title_and_unit(color_col, color_key)
        style_title, style_unit = self._legend_title_and_unit(style_col, style_key)
        color_title, color_unit = self._apply_text_override(color_title, color_unit, text_overrides.color_label, text_overrides.color_unit)
        style_title, style_unit = self._apply_text_override(style_title, style_unit, text_overrides.style_label, text_overrides.style_unit)

        # Assign axis labels and units for x/y axes and overrides, if provided
        x_label, x_unit = self._label_and_unit(x_col)
        y_label, y_unit = self._label_and_unit(y_col)
        x_label, x_unit = self._apply_text_override( x_label, x_unit, text_overrides.x_label, text_overrides.x_unit)
        y_label, y_unit = self._apply_text_override( y_label, y_unit, text_overrides.y_label, text_overrides.y_unit)

        # If filters are provided, plot from a temporary filtered view of this DataPlot.
        source = self.filter_rows(filters) if filters else self
        df = source._prepare_plot_df(x_key, y_key, color_key, style_key)
        if df.empty:
            return

        for column in df.columns:
            name = column[0] if isinstance(column, tuple) else column
            if not isinstance(name, str) or not name.startswith("matsw.") or name.endswith(("_name", "_tag")):
                continue
            material_values = pd.to_numeric(df[column], errors="coerce")
            if (material_values.isna() & df[column].notna()).any():
                raise ValueError(f"Invalid material indices in '{name}'.")
            grouped_names = {
                key[0] if isinstance(key, tuple) else key for key in (color_key, style_key)
            }
            if material_values.nunique(dropna=True) > 1 and not grouped_names.intersection(
                {name, f"{name}_name", f"{name}_tag"}
            ):
                raise ValueError(
                    f"Multiple materials in '{name}'; filter by that switch or group "
                    "the plot by its value, name, or tag."
                )

        # Build color and style maps for the unique values in the filtered dataframe.
        color_values, style_values, color_map, style_map, marker_map = self._build_style_maps(
            df, color_key, style_key, settings
        )

        # Plot each group of (color, style) values as a separate line on the axis.
        for (cval, sval), g in df.groupby([color_key, style_key], sort=True):
            g = g.sort_values(x_key)
            ax.plot(
                g[x_key].to_numpy(float),
                g[y_key].to_numpy(float),
                lw=settings.line_width,
                color=(
                    to_rgba(color_map[cval], settings.line_alpha)
                    if settings.line_alpha is not None
                    else color_map[cval]
                ),
                linestyle=style_map[sval],
                marker=marker_map[sval],
                markerfacecolor=(
                    to_rgba(color_map[cval], settings.marker_alpha)
                    if settings.marker_alpha is not None
                    else color_map[cval]
                ),
            )

        # Configure axis scales, labels, title, and grid based on settings and overrides.
        ax.set_xscale(settings.x_scale)
        ax.set_yscale(settings.y_scale)
        ax.set_xlabel(self._format_label_with_unit(x_label, x_unit))
        ax.set_ylabel(self._format_label_with_unit(y_label, y_unit))
        if settings.show_title:
            ax.set_title(f"{y_label} over {x_label}")
        if settings.show_grid:
            ax.grid(True, which=settings.grid_which, alpha=settings.grid_alpha)

        # Add legends for color and style, if enabled in settings.
        self._add_legends(
            ax=ax,
            color_values=color_values,
            style_values=style_values,
            color_map=color_map,
            style_map=style_map,
            marker_map=marker_map,
            color_title=color_title,
            style_title=style_title,
            color_unit=color_unit,
            style_unit=style_unit,
            settings=settings,
        )

        # Apply tight layout to the figure if enabled in settings.
        if settings.use_tight_layout:
            plt.tight_layout()

    def stacked_y_over_x(
        self,
        ax: Axes,
        y_cols: tuple[str, ...],
        *,
        x_col: str = "freq",
        filters: dict[str, list[Any] | tuple[Any, ...] | set[Any]] | None = None,
        colors: tuple[Any, ...] = (),
        labels: tuple[str, ...] = (),
        alpha: float = 0.35,
    ) -> list[Patch]:
        """Plot multiple quantities as a stacked area over ``x_col``."""
        if not y_cols:
            return []
        if colors and len(colors) != len(y_cols):
            raise ValueError("colors must match the number of y_cols")
        if labels and len(labels) != len(y_cols):
            raise ValueError("labels must match the number of y_cols")

        source = self.filter_rows(filters) if filters else self
        x_key = source._resolve_column_key(x_col)
        y_keys = [source._resolve_column_key(column) for column in y_cols]
        df = source.combined_df.copy()
        df = df.loc[~df.index.astype(str).str.lower().isin(METADATA_ROW_NAMES)]
        df[x_key] = pd.to_numeric(df[x_key], errors="coerce")
        for y_key in y_keys:
            df[y_key] = pd.to_numeric(df[y_key], errors="coerce")
        df = df.dropna(subset=[x_key, *y_keys]).sort_values(x_key)
        if df.empty:
            return []

        effective_colors = colors or tuple(f"C{index}" for index in range(len(y_cols)))
        effective_labels = labels or y_cols
        ax.stackplot(
            df[x_key].to_numpy(float),
            *(df[y_key].to_numpy(float) for y_key in y_keys),
            colors=effective_colors,
            alpha=alpha,
        )
        return [
            Patch(facecolor=color, alpha=alpha, label=label)
            for color, label in zip(effective_colors, effective_labels)
        ]

    def measurement_vs_simulation(
        self,
        ax: Axes,
        measurement_df: pd.DataFrame,
        measurement_groups: Mapping[str, Mapping[str, Any]],
        *,
        y_col: str = "p_loss",
        x_col: str = "freq",
        color_col: str = "w",
        style_col: str = "b_mean",
        measurement_x_col: str = "f",
        measurement_y_col: str = "p_total",
        measurement_range_offset: int = 0,
        filters: dict[str, list[Any] | tuple[Any, ...] | set[Any]] | None = None,
        settings: PlotSettings | None = None,
        text_overrides: PlotTextOverrides | None = None,
        measurement_legend_title: str = "Measurements",
        measurement_legend_anchor: tuple[float, float] = (1.02, 0),
        measurement_legend_loc: str = "lower left",
        measurement_line_alpha: float | None = None,
        measurement_marker_alpha: float | None = None,
        show_simulation_color_legend: bool = False,
        show_simulation_style_legend: bool = True,
        show_measurement_legend: bool = True,
        show_x_label: bool = True,
        show_y_label: bool = True,
    ) -> None:
        """Plot simulation data together with grouped measurement series.

        ``measurement_groups`` maps display labels to dictionaries containing
        ``ranges`` of inclusive positional row pairs and Matplotlib style
        values such as ``color``, ``markerstyle`` and ``linestyle``.
        ``measurement_range_offset`` converts those row numbers to positions
        in ``measurement_df``; for one-based ranges with two header rows use
        ``-2``.

        Comparison-specific legends and labels are controlled here instead of
        by the generic simulation settings. By default, the simulation color
        legend is hidden because it commonly represents the subplot variable,
        while the style and measurement legends remain visible.
        """
        simulation_settings = replace(
            settings or PlotSettings(),
            show_color_legend=show_simulation_color_legend,
            show_style_legend=show_simulation_style_legend,
        )
        self.y_over_x_with_color_and_style(
            ax=ax,
            y_col=y_col,
            x_col=x_col,
            color_col=color_col,
            style_col=style_col,
            filters=filters,
            settings=simulation_settings,
            text_overrides=text_overrides,
        )

        if not show_x_label:
            ax.set_xlabel("")
        if not show_y_label:
            ax.set_ylabel("")

        measurement = measurement_df.copy()
        measurement[measurement_x_col] = pd.to_numeric(
            measurement[measurement_x_col], errors="coerce"
        )
        measurement[measurement_y_col] = pd.to_numeric(
            measurement[measurement_y_col], errors="coerce"
        )

        legend_handles = []
        for label, group in measurement_groups.items():
            line_alpha = group.get("line_alpha", measurement_line_alpha)
            marker_alpha = group.get("marker_alpha", measurement_marker_alpha)
            marker_color = group.get("color", "black")
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=(
                        to_rgba(marker_color, line_alpha)
                        if line_alpha is not None
                        else marker_color
                    ),
                    linestyle=group.get("linestyle", "-"),
                    marker=group.get("markerstyle"),
                    markerfacecolor=(
                        to_rgba(marker_color, marker_alpha)
                        if marker_alpha is not None
                        else marker_color
                    ),
                    markeredgecolor=group.get("markeredgecolor", "black"),
                    markeredgewidth=group.get("markeredgewidth", 0.8),
                    label=label,
                )
            )
            for first, last in group["ranges"]:
                start = first + measurement_range_offset
                stop = last + measurement_range_offset + 1
                series = measurement.iloc[start:stop].dropna(
                    subset=[measurement_x_col, measurement_y_col]
                )
                ax.plot(
                    series[measurement_x_col],
                    series[measurement_y_col],
                    group.get("linestyle", "-"),
                    color=(
                        to_rgba(marker_color, line_alpha)
                        if line_alpha is not None
                        else marker_color
                    ),
                    marker=group.get("markerstyle"),
                    markerfacecolor=(
                        to_rgba(marker_color, marker_alpha)
                        if marker_alpha is not None
                        else marker_color
                    ),
                    markeredgecolor=group.get("markeredgecolor", "black"),
                    markeredgewidth=group.get("markeredgewidth", 0.8),
                )

        if show_measurement_legend:
            current_legend = ax.get_legend()
            if current_legend is not None:
                ax.add_artist(current_legend)
            ax.legend(
                handles=legend_handles,
                title=measurement_legend_title,
                bbox_to_anchor=measurement_legend_anchor,
                loc=measurement_legend_loc,
            )

    @staticmethod
    def measurement_legend_handles(
        measurement_groups: Mapping[str, Mapping[str, Any]],
    ) -> list[Line2D]:
        """Create legend handles for measurement groups."""
        return [
            Line2D(
                [0],
                [0],
                color=group["color"],
                linestyle=group["linestyle"],
                marker=group["markerstyle"],
                markerfacecolor=group["color"],
                markeredgecolor="black",
                markeredgewidth=0.8,
                label=label,
            )
            for label, group in measurement_groups.items()
        ]

    def ratio_plot(
        self,
        ax: Axes,
        y_col: str = "p_loss",
        x_col: str = "freq",
        split_col: str = "cut_switch",
        numerator_value: Any = "cylinder",
        denominator_value: Any = "cuboid",
        color_col: str = "w",
        style_col: str = "b_mean",
        filters: dict[str, list[Any] | tuple[Any, ...] | set[Any]] | None = None,
        settings: PlotSettings | None = None,
        text_overrides: PlotTextOverrides | None = None,
    ) -> None:
        """Plot ratio y_num(x) / y_den(x) with style grouping.

        The ratio is formed by splitting rows via ``split_col`` into
        ``numerator_value`` and ``denominator_value`` groups, aligning both on
        ``x_col`` (inner join), and plotting one line per ``style_col`` value.
        """
        settings = settings or PlotSettings()
        text_overrides = text_overrides or PlotTextOverrides()

        x_key = self._resolve_column_key(x_col)
        y_key = self._resolve_column_key(y_col)
        split_key = self._resolve_column_key(split_col)
        color_key = self._resolve_column_key(color_col)
        style_key = self._resolve_column_key(style_col)

        color_title, color_unit = self._legend_title_and_unit(color_col, color_key)
        color_title, color_unit = self._apply_text_override(
            color_title,
            color_unit,
            text_overrides.color_label,
            text_overrides.color_unit,
        )

        style_title, style_unit = self._legend_title_and_unit(style_col, style_key)
        style_title, style_unit = self._apply_text_override(
            style_title,
            style_unit,
            text_overrides.style_label,
            text_overrides.style_unit,
        )

        x_label, x_unit = self._label_and_unit(x_col)
        x_label, x_unit = self._apply_text_override(
            x_label,
            x_unit,
            text_overrides.x_label,
            text_overrides.x_unit,
        )

        y_label = f"{self._fmt_legend_value(numerator_value)} / {self._fmt_legend_value(denominator_value)}"
        y_unit = None
        y_label, y_unit = self._apply_text_override(
            y_label,
            y_unit,
            text_overrides.y_label,
            text_overrides.y_unit,
        )

        source = self.filter_rows(filters) if filters else self
        df = source.combined_df.copy()
        df = df.loc[~df.index.astype(str).str.lower().isin(METADATA_ROW_NAMES)]
        df[x_key] = pd.to_numeric(df[x_key], errors="coerce")
        df[y_key] = pd.to_numeric(df[y_key], errors="coerce")
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna(subset=[x_key, y_key, split_key, color_key, style_key])

        if df.empty:
            return

        color_values, style_values, color_map, style_map, marker_map = self._build_style_maps(
            df,
            color_key,
            style_key,
            settings,
        )

        has_any_line = False
        for (cval, sval), group in df.groupby([color_key, style_key], sort=True):
            num_df = group[group[split_key] == numerator_value][[x_key, y_key]].rename(columns={y_key: "__num"})
            den_df = group[group[split_key] == denominator_value][[x_key, y_key]].rename(columns={y_key: "__den"})

            merged = num_df.merge(den_df, on=x_key, how="inner").sort_values(x_key)
            if merged.empty:
                continue

            merged = merged.dropna(subset=["__num", "__den"])
            merged = merged[merged["__den"] != 0]
            if merged.empty:
                continue

            ratio = merged["__num"].to_numpy(float) / merged["__den"].to_numpy(float)
            ax.plot(
                merged[x_key].to_numpy(float),
                ratio,
                lw=settings.line_width,
                color=color_map[cval],
                linestyle=style_map[sval],
                marker=marker_map[sval],
                markerfacecolor=(
                    to_rgba(color_map[cval], settings.marker_alpha)
                    if settings.marker_alpha is not None
                    else None
                ),
            )
            has_any_line = True

        if not has_any_line:
            return

        ax.set_xscale(settings.x_scale)
        ax.set_yscale(settings.y_scale)
        ax.set_xlabel(self._format_label_with_unit(x_label, x_unit))
        ax.set_ylabel(self._format_label_with_unit(y_label, y_unit))
        if settings.show_title:
            ax.set_title(f"{y_label} over {x_label}")
        if settings.show_grid:
            ax.grid(True, which=settings.grid_which, alpha=settings.grid_alpha)

        self._add_legends(
            ax=ax,
            color_values=color_values,
            style_values=style_values,
            color_map=color_map,
            style_map=style_map,
            marker_map=marker_map,
            color_title=color_title,
            style_title=style_title,
            color_unit=color_unit,
            style_unit=style_unit,
            settings=settings,
        )

        if settings.use_tight_layout:
            plt.tight_layout()