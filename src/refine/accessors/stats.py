from typing import Literal

import pandas as pd
import xarray as xr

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

    def box_stats(self) -> pd.DataFrame:
        """Compute summary statistics per box.

        Aggregates values over (line, sample) dimensions to produce per-box
        statistics, including mean, min, max, standard deviation, median, and
        interquartile range (IQR). NaN values are ignored in all computations.

        Returns:
            pd.DataFrame: Table with columns (box, mean, min, max, std, median, iqr).
        """
        da = self._da
        _validate_dims(da)

        quantiles = da.quantile(q=[0.25, 0.75], dim=['line', 'sample'], skipna=True)
        stats = {
            'mean': da.mean(dim=['line', 'sample'], skipna=True),
            'min': da.min(dim=['line', 'sample'], skipna=True),
            'max': da.max(dim=['line', 'sample'], skipna=True),
            'std': da.std(dim=['line', 'sample'], skipna=True),
            'median': da.median(dim=['line', 'sample'], skipna=True),
            'iqr': quantiles.sel(quantile=0.75) - quantiles.sel(quantile=0.25),
        }
        stats = {k: v.compute() for k, v in stats.items()}
        df = pd.DataFrame({k: v.values for k, v in stats.items()})
        df['box'] = stats['mean']['box'].values
        return df[['box', 'mean', 'min', 'max', 'std', 'median', 'iqr']]


    def topk_cells(self, k: int = 100, mode: Literal["max", "min"] = "max") -> pd.DataFrame:   
        """Return top-k or bottom-k cells from the DataArray as a table.

        Flattens the (box, line, sample) structure, selects the k largest or smallest
        values, and returns their coordinates with corresponding data values. NaNs are
        ignored in the final output. Top-k can be used e.g., with absorption depth while
        bottom-k could be used with absorption position.

        Args:
            k (int, optional): Number of cells to return. Must be >= 1. Defaults to 100.
            mode (str, optional): Selection mode, either "max" (largest values) or
                "min" (smallest values). Defaults to "max".

        Returns:
            pd.DataFrame: Table with columns (box, line, sample, value), sorted by value.

        Raises:
            ValueError: If k < 1 or mode is not "max" or "min".
        """
        da = self._da
        _validate_dims(da)

        if k < 1:
            raise ValueError("k must be >= 1")
        if mode not in {"max", "min"}:
            raise ValueError("mode must be 'max' or 'min'")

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

        return df[["box", "line", "sample", value_col]]