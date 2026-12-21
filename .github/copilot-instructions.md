# MPhSweepKit repository instructions

## Purpose

MPhSweepKit is a Python package for large magnetic-component sweep studies using COMSOL through MPh. It builds cascaded sweep datasets, runs simulations, exports global and field data, and provides pandas/Matplotlib post-processing helpers.

## Environment

- Use Python 3.13 or newer.
- Install/edit the package from the repository root with `python -m pip install -e .`.
- The repository has a local `.venv/` environment, but do not assume that every shell or notebook uses it.
- COMSOL-backed operations require a working COMSOL/MPh installation and a running COMSOL client. Those operations may require external licenses or services and should not be used as generic unit tests.
- For COMSOL development and debugging, follow [comsol-development-instructions.md](comsol-development-instructions.md). For the planned material and arbitrary sweep changes, also consult [material-arbitrary-sweep-instructions.md](material-arbitrary-sweep-instructions.md).

## Repository layout

- `mphsweepkit/`: installable package.
  - `sweep.py`: `CascadedSweepModel` and simulation/export workflows.
  - `sweep_get_set.py`: COMSOL sweep configuration helpers.
  - `sweep_cascade.py`: Cartesian/sparse cascaded sweep table generation.
  - `process_helpers.py`: expression loading and field/table helper functions.
  - `process_fields.py`: Matplotlib field plots.
  - `process_data.py`: `DataPlot` and scalar result plotting.
  - `process_derive.py`: derived pandas columns and unit conversions.
- `examples/studies/`: runnable notebook studies; each study normally has run, post-processing, and plotting notebooks.
- `tests/`: `unittest` tests that can run without a COMSOL solve.
- `README.rst`: the actual project README. `pyproject.toml` currently declares `README.md`, which does not exist; point new documentation at `README.rst`.

## Typical workflow

1. Start COMSOL with MPh, for example `client = mph.start()`.
2. Load or create the COMSOL model.
3. Create `CascadedSweepModel(model, study_name, data_dir=...)`.
4. Configure material, parametric, and frequency sweep nodes.
5. Call `simulate()`, then `post_process_globals(...)`.
6. Call `save_global_data()` to write `global_data/input_data.csv` and `global_data/output_data.csv`.
7. Use `create_dataset_selection(...)` and field exports when field data are needed.
8. Use `DataPlot.from_result_folder(...)`, pandas helpers, and plotting helpers for post-processing.

## Making changes

- Prefer package modules over duplicating code in notebooks.
- Preserve pandas MultiIndex column metadata and the existing `DataFrame` conventions.
- Preserve COMSOL sweep-loop assumptions and the distinction between geometry, material, parametric/excitation, and frequency levels.
- Keep field output paths and names compatible with `field_data/<subfolder>/geometry_<index>_<description>.txt`.
- Update `README.rst` and notebook examples when public API behavior or workflow steps change.
- Avoid changing dependencies unless the task requires it; `numpy`, `pandas`, `matplotlib`, and `mph` are the declared runtime dependencies.

## Validation

- Run the local unit tests with `python -m unittest discover -s tests -p "test*.py"` from the repository root.
- For plotting-only changes, use the Agg backend or run a focused test to avoid opening GUI windows.
- For Python syntax or type-signature changes, validate the smallest affected module with Pylance or a focused command.
- Do not claim COMSOL simulation behavior has been verified unless it was actually run against a COMSOL/MPh environment.
