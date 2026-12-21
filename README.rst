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

The previous ``material_values`` argument is no longer supported. For a node
with multiple switches, provide each qualified switch parameter and choose
paired (``sparse``) or Cartesian (``filled``) selections:

::

    csm.set_material_sweep(
        "Material Sweep",
        {
            "matsw.comp1.core1": ["N95 (LEA_MTB)", "N49 (LEA_MTB)"],
            "matsw.comp1.core2": ["N49 (LEA_MTB)", "N95 (LEA_MTB)"],
        },
        sweep_type="sparse",
    )

Sparse selections require equally sized lists. Unknown or ambiguous labels
raise an error. When setting material properties or function paths, pass
``switch_tag="core1"`` (and ``component_tag`` when needed) to disambiguate
the same label in different switches.

The input dataframe records each switch's numeric COMSOL value, label
(``<switch>_name``), and feature tag (``<switch>_tag``). After a successful
solve, save the model and the verified input dataframe together:

::

    csm.simulate()
    model.save("solved.mph")
    csm.save_global_data()

``save_global_data()`` replaces both CSVs. Immediately after a solve the output
table is empty until global post-processing is run; saving then clears any
previous output rather than pairing it with the new input.

When loading the solved model in a later session, construct a new
``CascadedSweepModel`` with the same ``data_dir`` and call
``csm.load_solved_input_data()`` before post-processing or field export.
It checks the saved input against the current model and verifies material
indices against the solution. Older inputs without a verified snapshot must be
re-solved before new post-processing; existing exported results remain usable.
Keep the model and its input/output CSVs together: the dataframe is not bound
to a particular model file and does not prove that material definitions have
not changed while retaining the same tags and labels.

Plots must filter or group by every varying material switch. For field
selection, pass ``require_unique=True`` to ``get_internal_idx_from_filters``
to reject ambiguous matches. Automatic field-loop selection currently supports
only one material switch. Multiple switches require manually verified COMSOL
loop selection; automatic export raises an error instead of guessing.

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

Toroid material-dependent example
---------------------------------

The ``examples/studies/toroid_cross_section`` run notebook solves one
rectangular group per material, using common permeability/permittivity bounds
for candidates and linear interpolation-function extrapolation. Local fields
outside the material grids therefore use extrapolated material values. Each
group has its own solved model and global CSVs under
``material_results/run_001/<material>/``; choose a fresh run directory to avoid
overwriting an earlier run. A failed group stops execution and leaves completed
groups intact. Local fields or solver iterations can still exceed the grids.

Select the same run and a completed material in the post-processing notebook;
repeat it for other groups. Its field exports and the plotting notebook use that
group's own indices and folders. N49's common grid ends at 1.2 MHz.

Typical workflow 
-------------------

See ``examples/studies/infinite_ferrite_cross_sections`` scripts 1-5.

