import warnings

import dask.array as da
import dask.dataframe as dd
import rasterio
import xarray as xr
from rasterio.errors import NotGeoreferencedWarning

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)


@xr.register_dataset_accessor("write")
class WriteDataset:
    def __init__(self, ds: xr.Dataset) -> None:
        self._obj = ds

    def downhole_features(self, filepath: str) -> None:
        """Saves downhole features as csv file.

        Args:
            filepath (str): Filepath were downhole features are saved

        Raises:
            ValueError: Downhole features cannot be saved if coordinates are missing.
        """
        ds = self._obj

        required = {"absorption_metric", "feature", "depth"}
        coords = set(ds.coords)
        if coords.intersection(required) != required:
            raise ValueError(
                f"Saving downhole features as csv requires: {required}, got {tuple(ds.dims)}."
            )

        row_chunks = ds.depth.data.chunks[0]

        hole_arr = da.from_array(ds.hole.values, chunks=row_chunks)
        box_arr = da.from_array(ds.box.values, chunks=row_chunks)
        depth_arr = da.asarray(ds.depth.data, chunks=row_chunks)
        colnames = ["hole", "box", "depth"]
        metric_names = ds.absorption_metric.values
        feature_names = ds.feature.values

        if ds.absorption_metric.size == 2:
            arr0 = ds.isel(absorption_metric=0).absorption.data
            arr1 = ds.isel(absorption_metric=1).absorption.data
            arr = da.hstack([arr0.T, arr1.T])
            colnames += [str(f) + "_" + str(metric_names[0]) for f in feature_names]
            colnames += [str(f) + "_" + str(metric_names[1]) for f in feature_names]

        else:
            arr = ds.absorption.data.T
            colnames += [str(f) + "_" + str(metric_names) for f in feature_names]

        matrix = da.hstack(
            [hole_arr[:, None], box_arr[:, None], depth_arr[:, None], arr]
        )

        df = dd.from_dask_array(matrix, columns=colnames)
        df["hole"] = df["hole"].astype("int64")
        df["box"] = df["box"].astype("int64")

        df.to_csv(filepath, single_file=True, index=False)


@xr.register_dataarray_accessor("write")
class WriteDataArray:
    def __init__(self, da: xr.DataArray) -> None:
        self._obj = da

    def tiff_features(self, filepath: str) -> None:
        """Writes absorption features as tiff file.

        There will be one named band for each metric for both absorption metrics and
        for each absorption feature. Thus, total number of bands in the resulting raster
        is features * 2.

        Args:
            filepath (str): Filepath where the resulting raster will be saved.

        Raises:
            ValueError: Raster cannot be written if there is no computed absorption features.
        """
        da = self._obj

        if "feature" not in da.dims and "absorption_metric" not in da.dims:
            raise ValueError("No absorption features found")

        stacked = da.stack(band=("feature", "absorption_metric"))
        stacked = stacked.transpose("band", "line", "sample")

        band_tuples = stacked.band.values
        band_names = [f"{f}_{m}" for (f, m) in band_tuples]

        profile = {
            "driver": "GTiff",
            "height": stacked.shape[1],
            "width": stacked.shape[2],
            "count": stacked.shape[0],
            "dtype": stacked.dtype,
            "crs": None,
            "transform": None,
        }

        with rasterio.open(filepath, "w", **profile) as dst:
            dst.write(stacked.values)

            for i, name in enumerate(band_names, start=1):
                dst.set_band_description(i, name)
