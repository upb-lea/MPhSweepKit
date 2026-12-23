# MPhSweepKit dependency graph

This graph shows Python module dependencies and the main runtime data flow.
Arrows between package modules are direct source-level imports. Arrows to
external resources and files show runtime dependencies or data flow. The
dashed edge marks the arbitrary-sweep adapter's conceptual dependency on
`CascadedSweepModel` internals; it is not a direct import.

```mermaid
flowchart TD
    User[User code and study notebooks]
    Facade[mphsweepkit.__init__]

    subgraph Integration[COMSOL integration]
        CSM[sweep.py<br/>CascadedSweepModel]
        SweepIO[sweep_get_set.py<br/>MPh node access]
        Cascade[sweep_cascade.py<br/>sweep expansion]
        Arbitrary[arbitrary_sweep.py<br/>explicit case plan and adapter]
    end

    subgraph Data[Data and post-processing]
        Helpers[process_helpers.py<br/>expression and field helpers]
        PlotData[process_data.py<br/>DataPlot and scalar plots]
        PlotFields[process_fields.py<br/>field plots]
        Derive[process_derive.py<br/>derived columns]
        Pre[pre_processing.py<br/>material grid candidates]
    end

    Meta[meta_names.py<br/>metadata and sweep constants]
    Style[meta_tex.py<br/>global Matplotlib defaults]

    MPh[(MPh / COMSOL)]
    Numeric[(NumPy / pandas)]
    Matplotlib[(Matplotlib)]
    Files[(CSV, JSON, field text)]

    User --> Facade
    Facade --> CSM
    Facade --> Arbitrary
    Facade --> Helpers
    Facade --> PlotData
    Facade --> PlotFields
    Facade --> Derive
    Facade --> Pre
    Facade --> SweepIO
    Facade --> Cascade
    Facade --> Style

    CSM --> SweepIO
    CSM --> Cascade
    CSM --> Helpers
    CSM --> Meta
    Cascade --> SweepIO
    Cascade --> Numeric
    SweepIO --> MPh
    CSM --> MPh

    Arbitrary --> Meta
    Arbitrary -. "uses wrapper state/private methods" .-> CSM
    Arbitrary --> Numeric
    Pre --> Files
    CSM --> Files
    Helpers --> Files
    Helpers --> Numeric
    PlotData --> Meta
    PlotData --> Numeric
    PlotData --> Matplotlib
    PlotFields --> Numeric
    PlotFields --> Matplotlib
    Derive --> Meta
    Derive --> Numeric
    Style --> Matplotlib
```

## Workflow view

```mermaid
flowchart LR
    Model[COMSOL model] --> Nodes[Read sweep nodes]
    Nodes --> Expand[Expand sweep levels]
    Expand --> Inputs[Input DataFrame with metadata]
    Inputs --> Solve[Configure and solve]
    Solve --> Verify[Verify material/case snapshot]
    Verify --> Evaluate[Evaluate global expressions]
    Evaluate --> Tables[Save input_data.csv and output_data.csv]
    Verify --> Export[Optional COMSOL field export]
    Export --> FieldFiles[Field text files]
    Tables --> Load[DataPlot / pandas helpers]
    FieldFiles --> Parse[Field-file helpers]
    Load --> Scalar[Scalar plotting and derived values]
    Parse --> FieldPlot[Field plotting]
```

## Reading the graph

- `sweep.py` is the integration hub: it reads and writes COMSOL sweep nodes,
  calls the sweep expansion helpers, manages input/output tables, and performs
  solve, validation, persistence, and export operations.
- `sweep_get_set.py` and `sweep_cascade.py` form a lower-level adapter and
  transformation pair. Cascade expansion consumes plain property mappings, so
  its core combination logic can be tested independently of a COMSOL solve.
- `pre_processing.py`, `process_data.py`, `process_fields.py`, and
  `process_derive.py` are data-oriented modules. They do not import the COMSOL
  wrapper, even though the package-level facade currently imports them
  eagerly.
- `arbitrary_sweep.py` defines its plan without importing `sweep.py`, but the
  configuration/export path accesses wrapper state and private behavior. The
  dashed edge makes that hidden coupling visible.
- `meta_names.py` is shared metadata infrastructure. `meta_tex.py` configures
  Matplotlib globally when imported; the package facade currently imports it.
- The declared package use cases require NumPy, pandas, Matplotlib, and MPh.
  The installed-package metadata should also be kept aligned with
  `requirements.txt`.
