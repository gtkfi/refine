from typing import Optional

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr
from skimage.measure import label, regionprops_table


def detect_core_slot(core_xcoord: np.ndarray, threshold: int = 5) -> np.ndarray:
    """Detects core slots from the core centroid x-coordinates

    Args:
        core_xcoord (np.ndarray): x-coordinates of detected cores centroids.
        threshold (int, optional): x-coordinates below threshold are considered to be from the
        same core slot. Defaults to 5.

    Returns:
        np.ndarray: Array of integer id's that identify which slot core belongs to.
    """
    order = np.argsort(core_xcoord)
    xs = core_xcoord[order]

    boundaries = np.diff(xs) >= threshold
    slot_ids = np.cumsum(np.r_[True, boundaries])

    # Assing slot id's to cores
    result = np.empty_like(slot_ids)
    result[order] = slot_ids
    return result


@xr.register_dataset_accessor("downhole")
class Downhole:
    def __init__(self, ds: xr.Dataset) -> None:
        self._obj = ds

    def _detect_core_np(
        self, mask: np.ndarray, size_threshold: int, distance_threshold: int
    ) -> np.ndarray:
        """Detect cores in corebox and identifies them by the core slot the core is in.

        Args:
            mask (np.ndarray): Boolean mask where True equals core pixels
            size_threshold (int): Minimum size in pixels for the individual segment to be considered as core.
            distance_threshold (int): Distance in pixels used to separate different core slots.

        Returns:
            np.ndarray: Array that contains cores identified by the coreslot.
        """
        cores = label(mask)
        props = regionprops_table(cores, properties=("label", "area", "centroid"))

        region_ids = np.array(props["label"])
        region_areas = np.array(props["area"])

        selected_core_mask = region_areas > size_threshold

        core_centroids = np.array(props["centroid-1"])[selected_core_mask]
        kept_core_ids = region_ids[selected_core_mask]

        core_slots = detect_core_slot(core_centroids, distance_threshold)

        # Map slot ids to selected cores
        lookup_dict = dict(zip(kept_core_ids, core_slots, strict=True))
        lookup_table = np.zeros(cores.max() + 1, dtype=np.int64)
        for k, v in lookup_dict.items():
            lookup_table[k] = v
        result = lookup_table[cores]

        return result

    def detect_core(
        self, size_threshold: int = 500, distance_threshold: int = 5
    ) -> xr.Dataset:
        """Detect cores in corebox and identifies them by the core slot the core is in.

        Args:
            size_threshold (int): Minimum size in pixels for the individual segment to be considered as core. Defaults to 500.
            distance_threshold (int, optional): Distance in pixels used to separate different core slots. Defaults to 5.

        Returns:
            xr.Dataset: Dataset containing original data and identified cores for all coreboxes.
        """
        ds = self._obj

        cores = xr.apply_ufunc(
            self._detect_core_np,
            ds["mask"],
            size_threshold,
            distance_threshold,
            input_core_dims=[["line", "sample"], [], []],
            output_core_dims=[["line", "sample"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[np.int64],
        )

        cores.name = "core"
        ds["core"] = cores
        return ds

    def compute_downhole_feature(
        self,
        feature: str,
        depths: Optional[tuple] = None,
        window: Optional[int] = None,
    ) -> pd.Series:
        """_summary_

        Args:
            feature (str): feature to be computed
            depths (Optional[tuple]): Tuple where first element is start depth and second element is the end depth of the hole. Defaults to None.
            window (Optional[int]): Size of window in pixels for the rolling mean. If depths are given, window is in the units of depths. Defaults to None.

        Returns:
            pd.Series: Pandas series that contains the computed downhole feature.
        """
        ds = self._obj
        ds = ds.reset_coords(drop=True)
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

    def flip_dim(self, dim: str) -> xr.Dataset:
        """Flips the chosen dimension for all of the data variables.

        Args:
            dim (str): Name of the dimension to be flipped.

        Returns:
            xr.Dataset: Dataset with flipped dimension.
        """
        ds = self._obj
        flipped_ds = ds.map(
            lambda var: var.copy(data=da.flip(var.data, axis=var.get_axis_num(dim)))
        )

        return flipped_ds

    def orient_box(self, start_depth_loc: str) -> xr.Dataset:
        """Orients corebox based on start depth location of the box.

        Orients core box so that start depth location (corner of the corebox) sits
        in the origin of cartesian coordinate system. start_depth_loc (e.g. top-right)
        is determined when corebox is displayed with the standard computer graphics convention
        where image origin is on the upper-left corner.

        Args:
            start_depth_loc (str): Corner of the corebox that contains shallowest depth (e.g. top-right, top-left).

        Returns:
            xr.Dataset: Dataset where all data variables have their start_depth_loc in the bottom-left corner.
        """

        ds = self._obj

        box_orientation = (
            "vertical" if ds.line.max() > ds.sample.max() else "horizontal"
        )
        start_depth_loc = box_orientation + "-" + start_depth_loc

        match start_depth_loc:
            case "vertical-top-right":
                print("flipping")
                ds = ds.downhole.flip_dim("sample")

            # Needs more logic for different box orientations

        return ds
