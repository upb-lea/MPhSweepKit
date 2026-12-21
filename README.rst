MPhSweepKit
===============================================

MPhSweepTools is a Python-based wrapper around the COMSOL API provided by the `MPh project <https://github.com/MPh-py/MPh>`_, tailored for large-scale parameter sweeps of magnetic components in power electronics.

Installation
-------------------


Clone the repository and install the package locally using pip:

::

    pip install -e .



Core API
-------------------

- ``CascadedSweepModel(model, study_name)``
- ``set_material_sweep(...)``
- ``set_parametric_sweep(...)``
- ``set_frequency_sweep(...)``
- ``simulate()``
- ``post_process_data(post_processing_exprs)``
- ``save_global_data()``  -> writes ``.../input_data.csv`` and ``.../output_data.csv``
- ``create_dataset_selection(...)``
- ``export_dataset_with_expressions(...)`` -> exports field data directly calculated on a (sub-)dataset selection, e.g. a geometry or a surface
- ``get_comsol_looplevels()`` -> walks through the COMSOL model tree of a cascaded sweep
- ``DataPlot.measurement_vs_simulation(...)`` -> overlays grouped measurement series on simulation plots
- ``synchronize_axes(...)`` -> applies common x/y limits to a collection of plot axes

Material sweeps and grid bounds
-------------------------------

Select materials by their labels in the study's material switch, rather than
supplying switch indices:

::

    csm.set_material_sweep("Material Sweep", ["N95 (LEA_MTB)", "N49 (LEA_MTB)"])

The previous ``material_values`` argument is no longer supported. The selected
study node must reference exactly one material switch. Unknown or ambiguous
material labels raise an error.

Set frequency values with an explicit unit using, for example,
``csm.set_frequency_sweep("Frequency Sweep", [100, 200, 750], "kHz")``.
This changes that sweep level only; separate sweep levels still form a
Cartesian product.

For permeability grids ordered as ``B [T], frequency [Hz], temperature [degC]``
and permittivity grids ordered as ``frequency [Hz], temperature [degC]``, read
their shared bounds and generate a frequency list including both endpoints:

::

    import mphsweepkit as msk

    bounds = msk.read_material_grid_bounds(permeability_file, permittivity_file)
    frequencies_hz = msk.bounded_frequency_values(bounds, 100_000)
    flux_values_mt = msk.valid_flux_densities(bounds, [25, 50, 75, 100], "N49")

``material_operating_points`` can construct material-dependent frequency and
flux candidates from a mapping of material labels to their bounds. It does not
run simulations or verify local field values.

Checking requested average flux densities against these bounds does not ensure
that every local COMSOL field value is within the permeability grid.

Typical workflow 
-------------------

See ``examples/studies/infinite_ferrite_cross_sections`` scripts 1-5.

