from collections.abc import Hashable

import dask.array as da
import numpy as np
import xarray as xr
from numpy.typing import NDArray

from refine.downhole.depth import compute_depth as compute_depth
from refine.downhole.depth import ensure_real_depth_coord
from refine.downhole.intervals import (
    _attach_interval_metadata,
    _composite_one_variable,
    _flatten_interval_mask,
    _interval_hole_ids,
    _interval_mask_for_hole,
    _real_depth_for_interval_mask,
    _requested_composite_variables,
    _validate_interval_definitions,
)
from refine.downhole.intervals import (
    _compute_interval_means as _compute_interval_means,
)


def _coarsen_first_values(
    values: NDArray[np.generic], length: int, output_size: int
) -> NDArray:
    """Carry discrete pixel labels through a fixed-length coarsening.

    Select the first label of each window instead of averaging identifiers;
    trim the selection to the number of output windows.

    Args:
        values (NDArray[np.generic]): Input values aligned with ``pix``.
        length (int): Window size used by coarsening.
        output_size (int): Expected number of output windows.

    Returns:
        NDArray: First value from each window, trimmed to ``output_size``.

    Notes:
        Used to preserve representative discrete coordinates (for example
        ``box`` ids) after numeric coarsening operations.
    """
    first_values = np.asarray(values)[::length]
    return first_values[:output_size]


def _preprocess_for_centerline_ds(ds: xr.Dataset) -> xr.Dataset:
    """Prepare core-box data for centerline extraction.

    Compute missing centerline and pixel-depth masks, and real depths when
    start/end coordinates exist. Move per-box filenames to a dataset attribute
    keyed by box, then drop extraction-only fields before stacking pixels.

    Args:
        ds (xr.Dataset): Input dataset.

    Returns:
        xr.Dataset: Preprocessed dataset.
    """
    if "centerline_mask" not in ds.data_vars:
        ds = ds.core.compute_centerline_mask()

    if "depth_mask_px" not in ds.data_vars:
        ds = ds.core.compute_px_depth_mask()

    has_start = "start_depth" in ds.coords
    has_end = "end_depth" in ds.coords

    if has_start and has_end:
        ds = ds.core.compute_real_depth_mask()

    boxes = ds.coords["box"].values
    fnames = ds.coords["fname"].values
    mapping = {int(h): str(f) for h, f in zip(boxes, fnames, strict=True)}
    ds.attrs["fname"] = mapping

    ds = ds.drop_vars(
        [
            "mask",
            "core_width_px",
            "core_slot_mask",
            "fname",
            "start_depth",
            "end_depth",
            "horizontal_distance",
        ],
        errors="ignore",
    )

    return ds


def _postprocess_centerline_ds(ds: xr.Dataset) -> xr.Dataset:
    """Turn selected centerline pixels into an accessor-friendly dataset.

    Remove the selection mask, expose real and pixel depths as coordinates,
    propagate dataset attributes to the remaining data variables, and replace
    the stacked ``pix`` index with plain coordinates without line/sample IDs.

    Args:
        ds (xr.Dataset): Flattened centerline dataset.

    Returns:
        xr.Dataset: Postprocessed centerline dataset.
    """
    ds = ds.drop_vars("centerline_mask")

    if "depth_mask_real" in ds.data_vars:
        ds = ds.set_coords("depth_mask_real").rename({"depth_mask_real": "depth"})
    if "depth_mask_px" in ds.data_vars:
        ds = ds.set_coords("depth_mask_px").rename({"depth_mask_px": "depth_px"})

    for name in ds.data_vars:
        ds[name].attrs.update(ds.attrs)

    ds = ds.reset_index("pix").drop_vars(["sample", "line"])

    return ds


@xr.register_dataset_accessor("downhole")
class Downhole:
    def __init__(self, ds: xr.Dataset) -> None:
        """Store the dataset in the orientation required by downhole methods.

        Datasets without ``correct_origin`` are oriented through the core
        accessor before subsequent extraction or compositing.

        Args:
            ds: Source dataset; reoriented unless ``correct_origin`` is set.
        """
        if not ds.attrs.get("correct_origin", False):
            ds = ds.core.orient_ds()
            self._obj = ds
        else:
            self._obj = ds

    def extract_centerline(self) -> xr.Dataset:
        """Select one-dimensional centerline data from core-box images.

        Missing centerline and pixel-depth masks are computed first; real depth
        is computed when start and end depth coordinates are available. The
        method stacks ``(box, sample, line)`` into ``pix``, selects pixels where
        ``centerline_mask`` is true, sorts them by box and pixel depth, and
        exposes the depth masks as coordinates when present.

        Returns:
            xr.Dataset: Dataset with data from the centerline pixels.
        """
        ds = self._obj

        ds = _preprocess_for_centerline_ds(ds)

        flat_mask = ds["centerline_mask"].stack(pix=("box", "sample", "line"))
        valid_pix = flat_mask.values.nonzero()[0]
        flat_ds = ds.stack(pix=("box", "sample", "line"))
        center_line_ds = flat_ds.isel(pix=valid_pix)
        center_line_ds = center_line_ds.sortby(["box", "depth_mask_px"])

        center_line_ds = _postprocess_centerline_ds(center_line_ds)

        return center_line_ds

    def composite(self, length: int) -> xr.Dataset:
        """Average consecutive downhole pixels into fixed-length composites.

        Coarsening is performed hole-by-hole when a per-pixel ``hole`` coordinate
        exists so composite windows do not cross hole boundaries. Discrete
        ``box`` coordinates are preserved by taking the first value from each
        coarsened window. If no per-pixel hole coordinate exists, the entire
        dataset is coarsened together. Short final windows are padded and
        averaged with ``nanmean``.

        Args:
            length (int): Composite length in pixels.

        Returns:
            xr.Dataset: Composite dataset.

        Notes:
            If real ``depth`` is missing, this method attempts to derive it from
            ``hole_depths``. If derivation fails, compositing still proceeds.
        """
        ds = self._obj

        if "depth" not in ds.coords:
            try:
                ds = ensure_real_depth_coord(ds)
            except ValueError:
                # Composite can be computed without real depth; strict consumers
                # (for example CSV writer) will handle missing depth later.
                pass

        if "hole" not in ds.coords or ds.coords["hole"].dims != ("pix",):
            return ds.coarsen(pix=length, boundary="pad").reduce(np.nanmean)

        hole_values = np.asarray(ds.hole.values)
        sorted_idx = np.argsort(hole_values, kind="mergesort")
        sorted_holes = hole_values[sorted_idx]
        split_at = np.flatnonzero(sorted_holes[1:] != sorted_holes[:-1]) + 1
        grouped_idx = np.split(sorted_idx, split_at)
        grouped_idx.sort(key=lambda idx: int(idx.min()))

        grouped: list[xr.Dataset] = []

        for idx in grouped_idx:
            hole_value = hole_values[idx[0]]
            hole_ds = ds.isel(pix=idx)
            hole_composite = hole_ds.coarsen(pix=length, boundary="pad").reduce(
                np.nanmean
            )

            if "pix" in hole_composite.dims:
                out_size = hole_composite.sizes["pix"]
                hole_coord = np.repeat(hole_value, out_size)
                hole_composite = hole_composite.assign_coords(hole=("pix", hole_coord))

                if "box" in hole_ds.coords and hole_ds.coords["box"].dims == ("pix",):
                    box_values = _coarsen_first_values(
                        hole_ds.box.values, length, out_size
                    )
                    hole_composite = hole_composite.assign_coords(
                        box=("pix", box_values)
                    )

            grouped.append(hole_composite)

        return xr.concat(grouped, dim="pix")

    def compute_interval_id_mask(
        self,
        intervals: xr.Dataset,
    ) -> xr.Dataset:
        """Label core-box pixels with the assay interval at each real depth.

        Validate interval definitions, compute real depths if needed, and
        process each drill hole against only its own intervals. Dask maps each
        depth chunk lazily; the combined mask is restored to the input box
        order and added as ``interval_id`` without dropping existing fields.

        Args:
            intervals (xr.Dataset): Interval definitions containing ``hole``,
                ``interval_id``, ``from``, and ``to`` on the ``interval``
                dimension.

        Raises:
            ValueError: If required interval variables are missing.
            ValueError: If interval variables are not defined on ``interval``.
            ValueError: If ``depth_mask_real`` cannot be computed.
            ValueError: If the dataset does not contain a box-level ``hole``
                coordinate.
            ValueError: If hole identifiers are missing.
            ValueError: If interval identifiers are invalid or not unique.
            ValueError: If no intervals are available for a hole.
            ValueError: If interval bounds are invalid or overlapping.

        Returns:
            xr.Dataset: Dataset containing the Dask-backed ``interval_id``
                data variable.

        Notes:
            Interval identifiers must be globally unique across all holes. Zero is
            reserved for depths outside the requested intervals or without a
            finite real depth.

            Intervals use half-open bounds, meaning
            ``from <= depth < to``.
        """
        ds = self._obj
        _validate_interval_definitions(intervals)
        ds, depth = _real_depth_for_interval_mask(ds)
        hole_values, interval_holes = _interval_hole_ids(ds, intervals)

        hole_masks: list[xr.DataArray] = []

        for hole_value in dict.fromkeys(hole_values.tolist()):
            box_idx = np.flatnonzero(hole_values == hole_value)

            interval_idx = np.flatnonzero(interval_holes == hole_value)

            if interval_idx.size == 0:
                raise ValueError(f"No intervals found for hole={hole_value!r}.")

            hole_mask = _interval_mask_for_hole(
                depth.isel(box=box_idx),
                intervals.isel(interval=interval_idx),
                hole_value,
            )
            hole_masks.append(hole_mask)

        interval_mask = xr.concat(
            hole_masks,
            dim="box",
        )

        interval_mask = interval_mask.sel(box=ds.coords["box"])

        output = ds.copy()
        output["interval_id"] = interval_mask

        return output

    def interval_composite(
        self,
        intervals: xr.Dataset,
        data_vars: str | list[str],
    ) -> xr.Dataset:
        """Average selected core-box variables within assay depth intervals.

        A fresh interval mask is computed from the provided interval definitions
        on every call. The temporary mask is used for compositing but is not
        included in the returned composite dataset.

        Numerical reduction is performed directly with Dask. The spatial
        dimensions ``box``, ``line``, and ``sample`` are reduced, while every
        other dimension is preserved in its original relative order. Variables
        containing only spatial dimensions produce interval-only outputs.

        Args:
            intervals (xr.Dataset): Interval definitions containing ``hole``,
                ``interval_id``, ``from``, and ``to`` on the ``interval``
                dimension.
            data_vars (str | list[str]): Name or names of variables to
                composite. Each variable must contain ``box``, ``line``, and
                ``sample``; any other dimensions are preserved.

        Raises:
            ValueError: If no data variables are requested.
            ValueError: If requested data variable names are duplicated.
            ValueError: If a requested name conflicts with a generated count.
            ValueError: If a requested data variable is missing.
            ValueError: If a requested variable lacks a spatial dimension.
            ValueError: If the interval mask has unsupported dimensions.
            ValueError: If requested variables have incompatible coordinates
                for a shared preserved dimension.

        Returns:
            xr.Dataset: One mean and ``<variable>_valid_count`` per requested
                variable, plus a shared ``pixel_count`` and interval metadata.
                Means and valid counts have an ``interval`` dimension followed
                by the source variable's non-spatial dimensions.

        Notes:
            Interval identifiers must be globally unique across all holes.
            Zero is reserved for pixels outside the requested intervals.

            Intervals use half-open bounds, meaning
            ``from <= depth < to``.

            NaN and infinite values are excluded from interval means.

            For each requested variable, ``<variable>_valid_count`` contains
            the number of finite values contributing to every output element.

            ``pixel_count`` contains the total number of pixels geometrically
            assigned to each interval, regardless of feature-value validity.

            Interval-level metadata remains a coordinate or data variable as
            supplied by ``intervals``. Requested names cannot overlap generated
            count names.

            The returned variables remain Dask-backed until ``compute()`` or
            another operation requiring evaluation is called.
        """
        ds = self._obj
        variable_names = _requested_composite_variables(ds, data_vars)

        # Compute a fresh interval mask using the supplied intervals.
        # The returned dataset is temporary and exists only inside this method.
        masked_ds = self.compute_interval_id_mask(intervals)

        mask_data, spatial_shape = _flatten_interval_mask(masked_ds["interval_id"])

        interval_ids = np.asarray(
            intervals["interval_id"].values,
            dtype=np.uint32,
        )

        if "interval" in intervals.coords:
            interval_coordinate = intervals.coords["interval"].values
        else:
            interval_coordinate = np.arange(
                interval_ids.size,
                dtype=np.int64,
            )

        output_variables: dict[str, xr.DataArray] = {}

        pixel_count_array: da.Array | None = None
        preserved_coordinates: dict[Hashable, np.ndarray] = {}

        for name in variable_names:
            composite, valid_count, current_pixel_counts = _composite_one_variable(
                ds[name],
                name,
                mask_data,
                interval_ids,
                interval_coordinate,
                spatial_shape,
                preserved_coordinates,
            )

            output_variables[name] = composite
            output_variables[f"{name}_valid_count"] = valid_count

            if pixel_count_array is None:
                pixel_count_array = current_pixel_counts

        if pixel_count_array is None:
            raise ValueError("No interval composites were created.")

        output_variables["pixel_count"] = xr.DataArray(
            pixel_count_array,
            dims=("interval",),
            coords={
                "interval": interval_coordinate,
            },
            name="pixel_count",
            attrs={
                "long_name": ("Number of pixels assigned to the assay interval"),
                "unassigned_interval_id": 0,
            },
        )

        return _attach_interval_metadata(
            xr.Dataset(data_vars=output_variables), intervals
        )
