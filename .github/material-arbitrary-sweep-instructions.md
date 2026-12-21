# Material and arbitrary sweep implementation instructions

This plan tracks both completed and remaining work. Update it as decisions are made and experiments verify or invalidate assumptions. Follow [COMSOL development and debugging instructions](comsol-development-instructions.md) for all live work.

## Desired behavior

- Let callers select materials using display names such as `N49 (LEA_MTB)` in `CascadedSweepModel.set_material_sweep()`, without supplying numeric switch values or the `matsw.comp1.core1` expression in the normal case.
- Support arbitrary operating points and, in the toroid study, frequency choices that depend on the material:

  | Material | Requested frequency range |
  | --- | --- |
  | `N95 (LEA_MTB)` | 100-750 kHz |
  | `N49 (LEA_MTB)` | 100-1300 kHz |
  | `3F46 (LEA_MTB)` | 100-2000 kHz |

- The user specified 100 kHz spacing with both endpoints included. For a range ending at 750 kHz, the last interval must therefore be 50 kHz after 700 kHz. Never extend the grid above the validated material-data domain to maintain uniform spacing.
- The user confirmed that frequency and temperature limits must use the common domain of permeability and permittivity.
- Use the geometry combinations from the existing toroid notebook and candidate `b_mean` values of 25, 50, 75, and 100 mT. Do not extrapolate material data: determine valid frequencies, temperatures, and flux densities from the material grids and the actual COMSOL interpolation settings. Omit and report any material/flux combination outside the valid domain.
- Material data files are under `examples/materials`: each of N95, N49, and 3F46 has `*_LEA_MTB_permeability_grid.txt` and `*_LEA_MTB_permittivity_grid.txt`. Configure the relevant magnetic and dielectric interpolation functions for all selected materials, verifying actual property groups and file paths.
- Replace the old public numeric material-sweep interface and update the notebooks; the user explicitly chose a breaking replacement rather than a legacy compatibility path.

## Material-grid observations

On 2026-12-21, reading the grid headers showed `%Grid` followed by three numerical axes in each permeability file and two in each permittivity file, followed by `%Data`. The files do not label axes or units in these headers. The live model declares permeability function arguments `(mf.normB, mf.freq, core_temperature)` with units `(T, Hz, K)`, and permittivity arguments `(mf.freq, core_temperature)` with units `(Hz, K)`. The user confirmed the grid temperatures are actually degrees Celsius, so the model's temperature configuration must be corrected and validated. The measured grid bounds are:

| Material | Permeability: b, f, T | Permittivity: f, T |
| --- | --- | --- |
| 3F46 | 0-0.2 T; 100-2000 kHz; 30-70 °C | 100-2000 kHz; 30-70 °C |
| N49 | 0-0.15 T; 100-1300 kHz; 20-90 °C | 100-1200 kHz; 30-90 °C |
| N95 | 0-0.2 T; 100-750 kHz; 30-70 °C | 100-750 kHz; 30-70 °C |

If both N49 grids are used at the same frequency, their intersection ends at 1200 kHz, not the initially expected 1300 kHz. The model's dimensionless `core_temperature` parameter is `60`; the user confirmed it means 60 °C. Candidate `b_mean` values within the grid do not establish that local `mf.normB` stays in range. The existing interpolation functions allow linear extrapolation; enforce and verify no extrapolation in live solves.

## Existing implementation and reuse

- `mphsweepkit/sweep.py`: `set_material_sweep()` resolves material labels to one-based switch indices; input metadata records each switch's label and feature tag. `_resolve_material()` and `set_material_function_path()` find material entities and set interpolation paths. `set_frequency_sweep()` sets one frequency level and refreshes the tables; it does not correlate separate levels.
- `mphsweepkit/sweep_get_set.py`: the lower-level material setter writes COMSOL's `pname`, `plistarr`, and `sweeptype`; reuse it after resolving labels to actual model-specific switch parameters and indices.
- `mphsweepkit/sweep_cascade.py`: sparse mode pairs parameters within one sweep node, but `_combine_expanded_levels()` takes a Cartesian product across nodes. The current material and frequency nodes are separate: changing only the input table or filtering outputs does not prevent unwanted solves.
- Existing geometry indexing expects columns grouped under `Geometry Sweep`. Global evaluation assigns values row-wise; field loop-level packing assumes a fixed rectangular cascade. Reuse these paths only where validated, and adapt them for ragged/non-Cartesian cases as needed.
- The three study run notebooks use the current setter interface; preserving or migrating these call sites is part of the change. The lower-level setter is also exported through the package and may have external callers.
- Multiple switches are selected using qualified switch parameters; duplicate material labels require switch-scoped lookup. Each input dataframe stores the numeric index, name, and tag, and material indices are checked against the solved dataset. Automatic field-loop packing rejects multiple switches: COMSOL exposed separate material and geometry axes in the tested case.
- Save the verified input CSV with its solved model and restore it using `load_solved_input_data()` before later post-processing. This checks the current configuration and solution indices but cannot prove material definitions or model identity are unchanged. Legacy unverified inputs require a new solve.

## Implementation plan

1. **Inspect the live model.** Using an isolated copy and reusable owned client, inspect the material sweep node's `pname`, the referenced component and material switch, ordered feature tags and labels, and its numeric values. Verify that feature ordering corresponds to COMSOL's material switch indices; do not hard-code N95/N49/3F46 indices. Record results in the general COMSOL instructions. Check for duplicate labels and multiple switches.
2. **Add a name-based material interface.** Design the public `set_material_sweep()` to accept a list of material labels, e.g. `set_material_sweep("Material Sweep", material_names=["N49 (LEA_MTB)", "N95 (LEA_MTB)"])`. Infer the switch from the selected study node/model, resolve names within that switch, preserve requested order, then use the existing lower-level setter. Raise clear errors for unknown labels, ambiguous labels, no switch, or multiple plausible switches; only add explicit disambiguation if required. Validate the entire request before mutating COMSOL.
3. **Replace the numeric interface.** The current public keyword `material_names` means switch expressions, not labels, and `material_values` supplies indices. Replace the public interface as requested and migrate all three study notebooks and relevant documentation. Ensure old numeric calls fail clearly rather than being silently reinterpreted. Consider existing multi-switch/sparse semantics during API design and report any intentional limitations. Share label/index lookup with existing output-label generation where practical and verified.
4. **Analyze material data and build operating points.** Add a reusable preprocessing function, potentially in `mphsweepkit/pre_processing.py`, to read material grid axes from a supplied directory and report per-material bounds in explicit units. Support both observed permeability and permittivity formats, validate malformed, empty, nonfinite, and unsupported grids, and derive the intersection of all interpolation domains actually used. Do not assume axis names from magnitude alone: confirm the model's function argument mappings and expose/configure the mapping if needed. Create the requested per-material frequency grids and omit and report out-of-range material/flux combinations; never silently extrapolate. Represent complete operating points with units and stable row identity; preserve repeated points and caller order unless explicitly specified otherwise.
5. **Choose execution based on real COMSOL evidence.** First investigate whether the existing study can represent the exact correlated rows natively. If not, prefer grouped solves by material with the corresponding frequency list where this preserves requested geometry/excitation semantics; fall back to smaller groups or individual cases for general arbitrary rows. Reuse the loaded client/model, existing setters, and solving/post-processing components where valid. No implementation may simulate the full Cartesian product and merely discard extra results.
6. **Align and persist results.** Map each evaluated solution to its explicit operating-point identity, validating actual parameter values and ordering rather than assuming COMSOL's returned order. Preserve existing metadata and provide clear failure/partial-run behavior. Establish how grouped solutions, saved models/datasets, global CSVs, and field exports are retained without overwriting earlier groups. Adapt field loop-level selection and plotting/CSV loading as necessary; do not claim compatibility until tested. Keep standard cascaded behavior unchanged.
7. **Update the toroid example.** Configure all three material interpolation-file pairs, select materials by name, and demonstrate the agreed frequency grids and actual simulation/post-processing. Keep run, post-processing, and plot notebooks consistent. Avoid incidental changes to tracked model files, existing result CSVs, or notebook outputs during debugging.
8. **Validate in layers.** Add COMSOL-free tests for name-to-index resolution (order, unknown/duplicate labels and ambiguous/missing switches), explicit rejection of old numeric calls, grid parsing and domain intersections, 100 kHz spacing with the final 750 kHz endpoint, out-of-range points, units, duplicate operating points, and output alignment. Test actual model properties and interpolation arguments in a live client. Run a small solve covering all three materials and valid range boundaries, assert exact material/frequency pairs with no extras, verify global outputs and CSV round-trip, and compare selected results with independent single-case solves. Validate field exports and plots if included. Also run a cascade regression and the repository unit suite.

## Implementation progress

- Implemented label-based single-switch material selection and migrated the three existing study notebook calls. COMSOL read-back verified label-to-index ordering in the toroid model.
- Implemented grid parsing, finite-data validation, common-domain bounds, endpoint-inclusive frequency generation, flux filtering with warnings, and material-dependent operating-point generation. For the supplied grids at 60 °C this creates 160 points per geometry: 32 for N95, 48 for N49, and 80 for 3F46.
- Added a frequency-sweep setter on `CascadedSweepModel`, reusing the existing lower-level setter and refreshing the input/output tables.
- Fixed and live-tested the duplicate dataset-label failure on repeated solves; old solutions still need to be persisted before the next solve.
- A two-frequency N95 solve requested in descending order returned matching evaluated frequency, geometry, material-switch index, excitation, and temperature arrays. The new frequency setter was separately checked by live property and input-table read-back, without a subsequent solve.
- Live-tested isolated one-point solves for all three materials. A 3F46 solve outside the common frequency grid with `extrap=none` failed explicitly with `Interpolation function is out of range`. N49 at 100 mT, 100 kHz, and geometry 10/30/10 mm also failed on the permeability interpolation during solver iteration, despite the average excitation being inside the grid. Candidate generation cannot determine that local-field failure in advance.
- Multiple-switch sparse and filled configurations were read back from COMSOL. An isolated sparse two-switch solve was verified, including model/CSV reload; the duplicated switch had no physical selection, so two active regions remain untested. A further two-geometry, two-excitation, two-material-pair solve verified both switch arrays. Multi-switch automatic field export is intentionally rejected pending a general, verified loop mapping.
- **Not yet implemented:** executing arbitrary operating points or material-dependent groups, saving/combining their results and field exports, or configuring the toroid notebook to use the new Celsius/no-extrapolation settings. The current toroid notebook still runs its original single-material cascade; the operating-point generator alone does not change what COMSOL solves.

## Decisions and open questions

- What should the public arbitrary-sweep input shape be?
- How should field exports map and validate the COMSOL loop axes for arbitrary multiple-switch configurations, including frequency variation?
- Confirm grid axis mappings, interpolation arguments, temperature settings, and whether both material functions constrain the solve. Determine how to report and handle candidate points outside the common grid domain without extrapolation.
- Can the model encode the requested correlations in one native study, and can its solved datasets/field exports represent the resulting non-rectangular points? Determine experimentally.
- What persistence and failure/restart behavior is needed if grouped solves are required?
