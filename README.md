# REFINE <img src="docs/refine_logo.svg" align="right" height="138" alt="refine logo" />


## Overview

Python library for hyperspectral drill core data analysis.

## Installation

Requires Python 3.12.3 or newer.

REFFINE is currently actively developed and easiest way to install it is via [hatch](https://hatch.pypa.io/).

```bash
# From the root of the repository, create the development environment with the required packages:
hatch env create dev

# Then activate the virtual environment:
hatch shell dev
```

## Machine learning

The dataset's `ml` accessor supports ROI-based HGB classification, box-grouped
cross-validation, nested randomized tuning, and lazy class/probability prediction.
See [the machine-learning workflow](docs/user_guide.qmd#machine-learning) for
examples, input requirements, and evaluation caveats.

## Development

See the [developer guide](docs/developer_guide.md) for test commands,
implementation notes, compatibility checks, and benchmarks.
