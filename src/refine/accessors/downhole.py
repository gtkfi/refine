import numpy as np
import pandas as pd
import xarray as xr
from skimage.measure import label, regionprops_table


def group_close_values(x, threshold=5):
    x_sorted = np.sort(x)
    group_ids = np.zeros_like(x_sorted, dtype=int)
    group_id = 1
    group_ids[0] = group_id

    for i in range(1, len(x_sorted)):
        if x_sorted[i] - x_sorted[i - 1] < threshold:
            group_ids[i] = group_id
        else:
            group_id += 1
            group_ids[i] = group_id

    # Map back to original x order
    x_to_group = dict(zip(x_sorted, group_ids))
    return np.array([x_to_group[val] for val in x])


@xr.register_dataset_accessor("downhole")
class Downhole:
    def __init__(self, ds):
        self._obj = ds

    def _detect_core_np(self, mask2d, size_threshold, distance_threshold):
        """
        mask2d:    2D boolean array (line, sample)
        size_threshold:   min area to keep
        distance_threshold:  merge distance
        returns:   2D int64 array of same shape, core IDs 0..N
        """
        labels = label(mask2d)

        props = regionprops_table(labels, properties=("label", "area", "centroid"))

        # arrays of region labels and areas
        region_ids = np.array(props["label"])
        region_areas = np.array(props["area"])

        # filter by size
        keep_mask = region_areas > size_threshold
        kept_ids = region_ids[keep_mask]

        x_centroids = np.array(props["centroid-1"])[keep_mask]

        # merge close centroid‐x’s into core IDs
        cores = group_close_values(x_centroids, distance_threshold)
        lookup = dict(zip(kept_ids, cores))

        # map each label to its new core or 0 if not kept
        return np.vectorize(lambda L: lookup.get(L, 0), otypes=[np.int64])(labels)

    def detect_core(self, size_threshold=500, distance_threshold=5.0):
        ds = self._obj
        mask = ds["mask"]  # dims (box, line, sample)

        cores = xr.apply_ufunc(
            self._detect_core_np,
            mask,
            size_threshold,
            distance_threshold,
            input_core_dims=[["line", "sample"], [], []],
            output_core_dims=[["line", "sample"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[np.int64],
        )

        cores.name = "core"
        cores["box"] = ds["box"]
        return cores

    def compute_downhole(self, feature, depths=None, window=None):
        ds = self._obj
        df = ds.to_dataframe().reset_index()
        df = df.query("core != 0")
        df = df.groupby(["box", "core", "line"])[feature].mean()

        if depths is not None:
            depths = np.linspace(depths[0], depths[1], num=len(df))
            depth_index = pd.Index(depths, name="depth_m")
            df.index = depth_index

        if window:
            if depths is not None:
                spacing = np.diff(depths).mean()
                window = int(np.round(window / spacing))
            df = df.rolling(window=window, center=True, min_periods=1).mean()
        return df
