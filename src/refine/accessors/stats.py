from collections.abc import Sequence
from decimal import Decimal
from math import isfinite
from numbers import Real
from typing import Literal

import pandas as pd
import xarray as xr

from refine.accessors.write import _prepare_feature_tiff

ERROR_MSG = (
    "Selection and aggregation can only be conducted with datasets containing the dimensions: 'box', 'line', and 'sample'. "
    "Please reduce extra dimensions using `.isel` or `.sel` before proceeding."
)

def _validate_dims(da: xr.DataArray) -> None:
    if set(da.dims) != {'box', 'line', 'sample'}:
        raise ValueError(ERROR_MSG)

@xr.register_dataarray_accessor("stats")
class Stats:

    def __init__(self, da: xr.DataArray) -> None:
        self._da = da

    def box_stats(self, quantiles: Sequence[float] = ()) -> pd.DataFrame:
        """Compute summary statistics per box.

        Aggregates values over (line, sample) dimensions to produce per-box
        statistics. NaN values are ignored; zeros are included.

        Args:
            quantiles: Additional quantiles in [0, 1], e.g. [0.1, 0.9].
                The standard q25, q50 (median), and q75 are always included.
                Duplicate quantiles are returned only once.

        Returns:
            pd.DataFrame: Columns box, mean, min, max, std, quantile columns
            in ascending order, iqr, and count. Quantile names use percentages
            (e.g. q10 or q12.5). IQR is always q75 minus q25. Count is the
            number of non-missing pixels per box.

        Raises:
            ValueError: If a quantile is not a finite number in [0, 1], or
                the DataArray does not have exactly box, line, sample dimensions.
        """
        da = self._da
        _validate_dims(da)

        for q in quantiles:
            if not isinstance(q, Real) or not isfinite(q) or not 0 <= q <= 1:
                raise ValueError("quantiles must contain finite numbers in [0, 1]")
        levels = sorted({0.25, 0.5, 0.75, *(float(q) for q in quantiles)})
        quantile_values = da.quantile(
            q=levels, dim=['line', 'sample'], skipna=True
        )
        stats = {
            'mean': da.mean(dim=['line', 'sample'], skipna=True),
            'min': da.min(dim=['line', 'sample'], skipna=True),
            'max': da.max(dim=['line', 'sample'], skipna=True),
            'std': da.std(dim=['line', 'sample'], skipna=True),
        }
        for q in levels:
            label = format((Decimal(str(q)) * 100).normalize(), 'f')
            stats[f'q{label}'] = quantile_values.sel(quantile=q, drop=True)
        stats['iqr'] = stats['q75'] - stats['q25']
        stats['count'] = da.count(dim=['line', 'sample'])
        computed_stats = xr.Dataset(stats).compute()
        df = pd.DataFrame({k: v.values for k, v in computed_stats.items()})
        df['box'] = computed_stats['mean']['box'].values
        return df[['box', *computed_stats.data_vars]]


    def topk_cells(
        self,
        k: int = 100,
        mode: Literal["max", "min"] = "max",
        original_orientation: bool = True,
    ) -> pd.DataFrame:
        """Return top-k or bottom-k cells from the DataArray as a table.

        Flattens the (box, line, sample) structure, selects the k largest or smallest
        values, and returns their coordinates with corresponding data values. NaNs are
        ignored in the final output. Top-k can be used e.g., with absorption depth while
        bottom-k could be used with absorption position. Orientation conversion
        changes only the returned coordinates, not ranking or values.

        Args:
            k (int, optional): Number of cells to return. Must be >= 1. Defaults to 100.
            mode (str, optional): Selection mode, either "max" (largest values) or
                "min" (smallest values). Defaults to "max".
            original_orientation (bool): Return coordinates in the original input
                image orientation by undoing recorded core flips and axis swaps.
                Defaults to True. False retains coordinates from this array.
                Arrays without recorded orientation are unchanged.

        Returns:
            pd.DataFrame: Table with columns (box, line, sample, value), sorted by value.

        Raises:
            ValueError: If k < 1, mode is invalid, or required orientation
                metadata is missing or invalid.
        """
        da = self._da
        _validate_dims(da)

        if k < 1:
            raise ValueError("k must be >= 1")
        if mode not in {"max", "min"}:
            raise ValueError("mode must be 'max' or 'min'")

        coordinate_maps = []
        if original_orientation and da.attrs.get("correct_origin", False):
            for box_position in range(da.sizes["box"]):
                box = da.isel(box=box_position)
                restored = _prepare_feature_tiff(box, True, False)
                swapped = bool(box.original_lines <= box.original_samples)
                coordinate_maps.append((box, restored, swapped))

        stacked = da.stack(cell=("box", "line", "sample"))
        n_cells = stacked.sizes["cell"]
        k_eff = min(k, n_cells)

        if mode == "max":
            ranked = stacked.fillna(float("-inf"))
            indices = ranked.data.argtopk(k_eff)
            ascending = False
        else:
            ranked = stacked.fillna(float("inf"))
            indices = (-ranked.data).argtopk(k_eff)
            ascending = True

        selected = stacked.isel(cell=indices)

        value_col = str(da.name) if da.name is not None else "value"
        if value_col in {"box", "line", "sample"}:
            value_col = f"{value_col}_value"

        df = selected.rename(value_col).to_dataframe().reset_index()
        df = (
            df.dropna(subset=[value_col])
            .sort_values(value_col, ascending=ascending)
            .head(k_eff)
            .reset_index(drop=True)
        )

        for box, restored, swapped in coordinate_maps:
            rows = df["box"] == box.box.item()
            current_lines = df.loc[rows, "sample" if swapped else "line"]
            current_samples = df.loc[rows, "line" if swapped else "sample"]
            line_positions = restored.get_index("line").get_indexer(current_lines)
            sample_positions = restored.get_index("sample").get_indexer(current_samples)
            source_lines = box["sample" if swapped else "line"].values
            source_samples = box["line" if swapped else "sample"].values
            df.loc[rows, "line"] = source_lines[line_positions]
            df.loc[rows, "sample"] = source_samples[sample_positions]

        return df[["box", "line", "sample", value_col]]