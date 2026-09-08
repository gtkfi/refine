# REFINE <img src="docs/refine_logo.svg" align="right" height="138" alt="refine logo" />


## Overview

Python library for hyperspectral drill core data analysis.

## Installation

REFFINE is currently actively developed and easiest way to install it is via [hatch](https://hatch.pypa.io/).

```bash
# From the root of the repository, create the development environment with the required packages:
hatch env create dev

# Then activate the virtual environment:
hatch shell dev
```

## Spectral Feature Results

`ds.spectral.fit_quadratic(min_strength=0.01)` returns `feature_position` and
`feature_strength`. Use `peak=True` for lower-hull-subtracted reflection peaks.
The default trough workflow uses upper-hull division.

`ds.feat.compute_features()` returns `spectral_features` with a `feature`
dimension and a `metric` dimension containing `strength` and `position`:

```python
features = ds.feat.compute_features(select_by_id=11215)
height = features.spectral_features.sel(feature=11215, metric="strength")
```

The `feature_type` and `strength_definition` coordinates are indexed by `feature`:

| Feature Type | Strength Definition | Strength |
| --- | --- | --- |
| `trough` | `relative_depth` | `1 - reflectance / upper_hull` |
| `peak` | `reflectance_height` | `reflectance - lower_hull` |

Peak heights use the input reflectance scale; trough depths are relative.
They are not directly comparable. Positions use the input wavelength units.
The measurement array has the same number of dimensions as before.

### Migrating Earlier Results

The feature API now uses these names (no legacy aliases are provided):

| Earlier Name | Current Name |
| --- | --- |
| `absorption_position` | `feature_position` |
| `absorption_depth` | `feature_strength` |
| `absorption` | `spectral_features` |
| `absorption_metric` | `metric` |
| Metric label `depth` | `strength` |
| Parameter `min_depth` | `min_strength` |

For an earlier combined feature dataset:

```python
features = features.rename({"absorption": "spectral_features", "absorption_metric": "metric"})
features = features.assign_coords(
	metric=features.metric.where(features.metric != "depth", "strength")
)
```

Renaming does not convert previously calculated lower-hull ratio depths into
subtracted peak heights. Recompute those peak features from reflectance and
review their thresholds. Older files do not contain the new feature metadata;
recompute it or supply it from the feature definitions used to create the file.
Existing exploratory notebooks and saved outputs may still use the earlier names.
CSV and TIFF feature columns/bands now use names such as `11215_strength`.
Drillhole `depth` coordinates retain their original name and meaning.
