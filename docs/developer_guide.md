# Developer Guide

This document collects implementation decisions, maintenance checks, and benchmark
notes for REFINE. Keep API usage, input requirements, and interpretation of results
in the [user guide](user_guide.qmd). Add future developer notes here under the
relevant subsystem rather than mixing them into the user manual.

## Tests

From the repository root, run the configured Hatch test environment:

```bash
MPLBACKEND=Agg OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 hatch run test:run tests -q
```

For a focused check, replace `tests` with a test module such as
`tests/ml_test.py`. The thread limits keep native numerical libraries and Numba
from using excessive threads during tests; `MPLBACKEND=Agg` enables headless
plotting. The development environment does not itself include pytest.

## Numerical Kernels and Lazy Execution

- Give every scalar argument to `xarray.apply_ufunc` an empty entry in
  `input_core_dims`, as well as specifying the array arguments' core dimensions.
- Verify both eager and Dask-backed execution when changing accessor kernels.
  Check dimension order, coordinates, masks, and chunk compatibility, not only
  the output shape.
- Do not enable Numba `fastmath=True` in kernels that rely on NaN/Inf detection.
  In ML prediction, compiled `np.isfinite` guards were bypassed with fast math
  even though the Python function body rejected the same invalid inputs.

## Machine Learning

For classifier usage, see the [machine-learning user guide](user_guide.qmd#machine-learning).

### Grouped Search and Feature Materialization

[Model selection](../src/refine/ml/selection.py) uses sklearn's `ParameterSampler`
and native HGB fits in an explicit grouped loop so sampling can happen within
each training fold. Search is sequential to avoid multiplying native HGB threads
and dense-matrix memory use. Keep outer test boxes out of inner searches and
retain source pixel indices so fold memberships and sampling can be audited.

[Training feature extraction](../src/refine/ml/training.py) selects scalar feature
rows before dense materialization. Spatial features still require computing their
source box neighborhoods. Preserve selection before materialization when changing
this path; a training-row cap should not require a dense scalar tensor for every
pixel. Grouped evaluation still materializes all eligible labeled feature rows.

For spectral-only inputs, derive the zero-width scalar-feature tensor from the
reflectance array to preserve compatible Dask chunks. Training and prediction
must use the same ordered features and wavelength schema.

### Export Compatibility

The exported predictor supports numerical features and depends on private sklearn
tree arrays. Layout guards and sklearn-parity tests protect this boundary, but
rerun [the ML tests](../tests/ml_test.py) after sklearn upgrades.

Exported thresholds and scores retain float64 precision; feature matrices use
float32. Sklearn's stored HGB leaf values already include learning-rate shrinkage;
do not apply the learning rate again during export.

Parity tests must exercise real tree splits, imbalanced binary and multiclass
data, unseen feature rows, scalar-only inputs, and probabilities. Very small
fixtures can produce only constant trees under HGB's default leaf-size constraint
and fail to detect traversal or score-scaling errors.

### Inference Benchmark

A local warm-run benchmark on 2026-09-14 used sklearn 1.9.0, two threads,
50,000 spectra, 32 features, three classes, and 50 boosting iterations.
Median label-prediction times were:

| Predictor | Time |
| --- | --- |
| Exported inference | 0.119 s |
| sklearn | 0.128 s |

Labels and probabilities matched. This is a workload-specific result, excludes
JIT startup, and is not a general speed guarantee. For future benchmark records,
include hardware, dependency versions, thread counts, input dimensions, model
settings, warm-up procedure, and timing repetitions.