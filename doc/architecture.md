# MPhSweepKit architecture analysis

## Scope

This is a static architecture review of the Python package, its tests, examples,
and package metadata. It describes source-level dependencies and repository
usage; it does not claim that a COMSOL solve or field export was run.

## Summary

MPhSweepKit is a small, single-package toolkit organized around two main
workflows:

1. Configure and run COMSOL sweeps through MPh, then turn the sweep structure
   and results into pandas tables and exported files.
2. Load those results and provide material-grid preprocessing, field handling,
   derived columns, and scalar or field plotting.

The implementation has useful seams already: low-level COMSOL sweep property
access is separate from cascade expansion, and arbitrary sweep inputs can be
represented independently of the model. The largest architectural
concentration is `CascadedSweepModel` in `sweep.py`. It combines model-tree
access, sweep configuration, material identity checks, tabular metadata,
simulation lifecycle, persistence, dataset selections, and field export.

The package is therefore best described as a **facade over a COMSOL adapter
and data-processing helpers**, rather than as a set of fully independent
subsystems. The principal improvement opportunity is to make the existing
boundaries explicit and testable, not to split every module further.

## Dependency graph

See [dependency-graph.md](dependency-graph.md) for the module graph and the
end-to-end data flow.

## Package structure and responsibilities

| Module | Responsibility | Main relationships |
| --- | --- | --- |
| `__init__.py` | Convenience package-level API | Re-exports most modules; importing it eagerly imports plotting and COMSOL-facing code. |
| `sweep.py` | High-level `CascadedSweepModel` lifecycle and model integration | Uses MPh, `sweep_cascade`, `sweep_get_set`, `process_helpers`, and shared metadata constants. |
| `sweep_get_set.py` | Read and write COMSOL sweep-node properties | Low-level MPh adapter used by the orchestrator and cascade builder. |
| `sweep_cascade.py` | Expand individual sweep nodes and combine levels into a Cartesian dataset | Uses the sweep-property readers and NumPy/pandas; it is the seam between COMSOL properties and tabular sweep input. |
| `arbitrary_sweep.py` | Validate explicit geometry/case/frequency plans, configure a constrained COMSOL sweep, and verify/export its fields | Plan construction is mostly model-independent; configuration and export operate on `CascadedSweepModel` state. |
| `pre_processing.py` | Read material-grid bounds and generate candidate operating points | Independent of COMSOL and the other package modules; consumed by the toroid study. |
| `process_helpers.py` | Load expression definitions, parse field files, select rows/indices, and adjust field data | Shared by `sweep.py` for expression loading and by post-processing examples. |
| `process_data.py` | `DataPlot`, result-table loading/filtering, and scalar plots | Depends on pandas/NumPy/Matplotlib and shared metadata names. |
| `process_fields.py` | Plot field DataFrames | Depends on pandas/NumPy/Matplotlib; does not import COMSOL integration. |
| `process_derive.py` | Add derived columns while maintaining the result-table metadata convention | Depends on pandas/NumPy and shared metadata names; used directly by plotting notebooks. |
| `meta_names.py` | Metadata row names and accepted sweep-node types | Shared by sweep and result-processing code. |
| `meta_tex.py` | Configure Matplotlib's global text/font defaults | Imported by the package facade; importing it changes process-wide Matplotlib settings. |

### Runtime flow

For a cascaded sweep, the application creates a `CascadedSweepModel` around an
MPh model. The wrapper reads sweep-node properties and delegates expansion to
`sweep_cascade.py`; the resulting rows are stored in a metadata-rich pandas
DataFrame. Setters update COMSOL nodes through `sweep_get_set.py` and rebuild
the input table. Simulation and solution verification remain on the wrapper.
Global results are evaluated through MPh and saved alongside the input table.
Optional field export uses COMSOL datasets and export nodes; downstream helpers
parse the resulting text files for plotting.

The arbitrary-sweep workflow starts with an ordered `ArbitrarySweepPlan`.
Configuration translates that plan into a limited COMSOL sweep representation
and associates it with wrapper state. It then uses the same solve and
post-processing lifecycle, with additional checks for case identity and field
exports. The plan is a useful pure-data boundary, although configuration is
currently coupled to private wrapper details.

## Architecture observations

### What is already modular

- Sweep-node property access is separated from sweep expansion. This makes the
  cascade algorithm testable without running COMSOL.
- Material-grid parsing and candidate point generation are standalone from the
  simulation layer.
- Scalar result plotting and field plotting are separated, and both can work
  from pandas data rather than requiring an active COMSOL client.
- The arbitrary-sweep input plan is represented as ordered records instead of
  forcing all cases into an invented Cartesian product.
- Shared column metadata names centralize an important DataFrame invariant.

### Coupling and complexity hotspots

- `CascadedSweepModel` spans multiple reasons to change: COMSOL tree
  configuration, material introspection, provenance verification, DataFrame
  construction, filesystem layout, simulation, global post-processing, and
  field exports. This increases the cost of isolated testing and makes changes
  to one concern more likely to affect another.
- `arbitrary_sweep.py` calls wrapper-private methods and relies on internal
  fields in addition to the public solve/export behavior. The conceptual
  dependency is stronger than its Python imports indicate, and is not
  represented by static type information.
- `process_helpers.py` is a collection of several distinct concerns:
  expression-file validation, field text parsing/unit conversion, filtering,
  and DataFrame index/column utilities. It is convenient as a utility module,
  but has no single cohesive responsibility.
- The package facade uses wildcard imports without defining `__all__`.
  Consequently, the intended public API is harder to enumerate and imported
  names may unintentionally become package attributes.
- Importing `mphsweepkit` eagerly imports the Matplotlib settings module and
  `CascadedSweepModel`, which brings the plotting and MPh-facing dependency
  graph into workflows that may only need a standalone preprocessing helper.
  The Matplotlib defaults also take effect as an import side effect.
- `DataPlot` and `sweep.py` are relatively large modules. Their current
  responsibility boundaries are understandable, but future feature growth
  should avoid adding unrelated workflows to either one.

## Unused or weakly surfaced code

"Unused" here means no in-repository call site was found in the inspected
package, tests, or study examples; it does not prove that downstream users do
not rely on the public functions.

- `process_derive.py` exposes reusable generic and common derived-column
  operations and is used by the ferrite-plate and toroid plotting notebooks.
  No focused unit tests were found for these operations, so their supported
  DataFrame and metadata behavior is demonstrated mainly through notebooks.
- `meta_tex.py` has no direct use beyond being imported by `__init__.py`.
  Its effect is global Matplotlib configuration rather than a callable core
  API. Consider making style application explicit or documenting that package
  import intentionally changes plotting defaults.
- `sweep.py` imports `load_post_processing_exprs` but does not call it. The
  helper itself is used by study notebooks through the package facade, so the
  unused relationship is the import in the orchestration module, not the
  helper's functionality.
- Several lower-level functions, such as the readers and setters in
  `sweep_get_set.py`, are primarily implementation seams used by the high-level
  wrapper. Their package-level re-export makes them appear equally public.
  Explicitly separating stable public APIs from internal adapter helpers would
  clarify the supported surface.

These observations should not trigger automatic deletion. In particular,
notebook and downstream-user APIs can be intentional even when they have few
in-repository call sites.

## Modularity and simplification opportunities

Recommended order, keeping behavior stable:

1. **Declare the public API.** Replace wildcard re-exports with explicit
   exports and define `__all__`. Keep current public names available during a
   compatibility period. This makes API ownership and accidental exports
   reviewable.
2. **Separate pure table/provenance logic from COMSOL orchestration.** As
   `sweep.py` evolves, move independently testable input-table construction,
   metadata handling, and snapshot validation behind small functions or
   focused modules. Keep `CascadedSweepModel` as the compatible coordinating
   facade; avoid moving code solely to reduce line count.
3. **Formalize the arbitrary-sweep adapter boundary.** Give
   `configure_arbitrary_sweep` a narrow typed protocol or public wrapper
   methods for the model operations it needs. This would avoid depending on
   private attributes and make the conversion from plan to model settings
   testable without duplicating wrapper internals.
4. **Group field data operations by lifecycle.** If `process_helpers.py`
   grows, split parsing/unit conversion from row-selection/index helpers. The
   current examples show both groups are useful, so this is a cohesion
   improvement rather than dead-code cleanup.
5. **Make optional workflows lightweight.** Consider lazy or submodule imports
   for plotting and COMSOL-facing functionality, and make Matplotlib style
   application opt-in. This is useful if users need preprocessing or result
   loading without importing all integrations; it is not necessary if eager
   imports are an intentional package contract.
6. **Align distribution metadata.** `pyproject.toml` points to `README.md`
   although the repository README is `README.rst`; it also does not declare
   runtime dependencies in project metadata, while `requirements.txt` lists
   them. Aligning these sources would make installation metadata agree with
   the documented package requirements.

Preserve the existing MultiIndex metadata convention, sweep-level semantics,
and saved-data layout while making any of these changes. The pure helpers and
existing non-COMSOL tests provide a practical place to add regression coverage
before changing orchestration boundaries.

## Assessment limits

This analysis is based on static source, packaging files, tests, and examples.
COMSOL-backed model behavior, licensing, node semantics, and actual field
exports were not exercised as part of this documentation change.
