"""Read material interpolation-grid limits and prepare bounded sweep values."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import math
import warnings


@dataclass(frozen=True)
class MaterialGridBounds:
    """Common frequency/temperature and permeability flux-density bounds."""

    frequency_hz: tuple[float, float]
    temperature_c: tuple[float, float]
    flux_density_t: tuple[float, float]


@dataclass(frozen=True)
class MaterialOperatingPoint:
    """A candidate material, excitation, frequency, and temperature."""

    material: str
    flux_density_mt: float
    frequency_hz: float
    temperature_c: float


def _read_grid_axes(path: str | Path, dimensions: int) -> list[tuple[float, float]]:
    path = Path(path)
    with path.open(encoding="utf-8-sig") as file:
        if file.readline().strip() != "%Grid":
            raise ValueError(f"{path}: expected a %Grid header")
        axes = []
        lengths = []
        for line in file:
            line = line.strip()
            if line == "%Data":
                break
            if not line or line.startswith("%"):
                raise ValueError(f"{path}: invalid grid axis")
            try:
                values = [float(value.strip()) for value in line.split(",")]
            except ValueError as exc:
                raise ValueError(f"{path}: invalid grid axis") from exc
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"{path}: grid axes must be finite")
            if any(right <= left for left, right in zip(values, values[1:])):
                raise ValueError(f"{path}: grid axes must be strictly increasing")
            axes.append((values[0], values[-1]))
            lengths.append(len(values))
        else:
            raise ValueError(f"{path}: missing %Data header")

        if len(axes) != dimensions:
            raise ValueError(f"{path}: expected {dimensions} grid axes, found {len(axes)}")
        expected = math.prod(lengths)
        count = 0
        for line in file:
            line = line.strip()
            if line == "%Data":
                if count != expected:
                    raise ValueError(
                        f"{path}: expected {expected} values per data block, found {count}"
                    )
                count = 0
                continue
            try:
                values = [float(value.strip()) for value in line.split(",")]
            except ValueError as exc:
                raise ValueError(f"{path}: invalid grid data") from exc
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"{path}: grid data must be finite")
            count += len(values)
        if count != expected:
            raise ValueError(
                f"{path}: expected {expected} values per data block, found {count}"
            )
    return axes


def read_material_grid_bounds(
    permeability_file: str | Path, permittivity_file: str | Path
) -> MaterialGridBounds:
    """Read bounds for grids ordered as (B [T], f [Hz], T [degC]) and (f, T)."""
    flux, mu_frequency, mu_temperature = _read_grid_axes(permeability_file, 3)
    eps_frequency, eps_temperature = _read_grid_axes(permittivity_file, 2)
    frequency = (
        max(mu_frequency[0], eps_frequency[0]),
        min(mu_frequency[1], eps_frequency[1]),
    )
    temperature = (
        max(mu_temperature[0], eps_temperature[0]),
        min(mu_temperature[1], eps_temperature[1]),
    )
    if frequency[0] > frequency[1] or temperature[0] > temperature[1]:
        raise ValueError("Permeability and permittivity grids have no common domain")
    return MaterialGridBounds(frequency, temperature, flux)


def bounded_frequency_values(bounds: MaterialGridBounds, step_hz: float) -> list[float]:
    """Generate frequencies over the common domain, including both endpoints."""
    if not math.isfinite(step_hz) or step_hz <= 0:
        raise ValueError("Frequency step must be finite and positive")
    lower, upper = bounds.frequency_hz
    if not math.isfinite(lower) or not math.isfinite(upper) or lower <= 0 or lower > upper:
        raise ValueError("Frequency bounds must be finite, positive, and ordered")
    count = math.floor((upper - lower) / step_hz)
    values = [lower + index * step_hz for index in range(count + 1)]
    if not math.isclose(values[-1], upper, rel_tol=1e-12, abs_tol=1e-9):
        values.append(upper)
    else:
        values[-1] = upper
    return values


def valid_flux_densities(
    bounds: MaterialGridBounds, values_mt: Sequence[float], material_name: str
) -> list[float]:
    """Return in-domain flux densities in mT and warn about omitted values."""
    lower, upper = bounds.flux_density_t
    selected = []
    for value in values_mt:
        if not math.isfinite(value):
            raise ValueError("Flux densities must be finite")
        if lower <= value / 1000 <= upper:
            selected.append(value)
        else:
            warnings.warn(
                f"Omitting {value} mT for {material_name}: outside [{lower * 1000}, {upper * 1000}] mT",
                UserWarning,
                stacklevel=2,
            )
    return selected


def material_operating_points(
    material_bounds: Mapping[str, MaterialGridBounds],
    flux_densities_mt: Sequence[float],
    temperature_c: float,
    frequency_step_hz: float,
) -> list[MaterialOperatingPoint]:
    """Build candidate points within scalar grid bounds.

    The local magnetic field must also remain within the permeability grid.
    """
    if not material_bounds:
        raise ValueError("At least one material is required")
    if len(flux_densities_mt) == 0:
        raise ValueError("At least one flux density is required")
    if not math.isfinite(temperature_c):
        raise ValueError("Temperature must be finite")
    points = []
    for material, bounds in material_bounds.items():
        if not isinstance(material, str) or not material:
            raise ValueError("Material names must be non-empty strings")
        if not bounds.temperature_c[0] <= temperature_c <= bounds.temperature_c[1]:
            raise ValueError(
                f"{material}: temperature {temperature_c} degC is outside the common grid"
            )
        frequencies = bounded_frequency_values(bounds, frequency_step_hz)
        flux_values = valid_flux_densities(bounds, flux_densities_mt, material)
        points.extend(
            MaterialOperatingPoint(material, flux, frequency, temperature_c)
            for flux in flux_values
            for frequency in frequencies
        )
    return points
