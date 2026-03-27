import dask.array as da
import dask.dataframe as dd
import xarray as xr


@xr.register_dataset_accessor("write")
class WriteDataset:
    def __init__(self, ds: xr.Dataset) -> None:
        self._obj = ds

    def downhole_features(self, filepath: str) -> None:
        ds = self._obj

        required = {"absorption_metric", "feature", "depth"}
        coords = set(ds.coords)
        if coords.intersection(required) != required:
            f"Saving downhole features as csv requires: {required}, got {tuple(ds.dims)}."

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
