"""Assay interval mask and composite helpers for downhole datasets."""

from collections.abc import Hashable

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr
from numpy.typing import NDArray

from refine.holes import resolve_hole_id


def _flatten_interval_mask(
    interval_mask: xr.DataArray,
) -> tuple[da.Array, tuple[int, ...]]:
    """Flatten a spatial mask in box-line-sample order to align with values.

    Only dimension order and shape change; the mask stays Dask-backed for
    compositing.

    Args:
        interval_mask: Mask with box, line, and sample dimensions.

    Returns:
        Flat lazy interval IDs and the original spatial shape.

    Raises:
        ValueError: If the mask dimensions do not match the spatial dimensions.
    """
    spatial_dims = ("box", "line", "sample")
    if set(interval_mask.dims) != set(spatial_dims):
        raise ValueError(
            "The interval mask must contain exactly the dimensions "
            "'box', 'line', and 'sample'."
        )

    interval_mask = interval_mask.transpose(*spatial_dims)
    spatial_shape = tuple(interval_mask.sizes[dimension] for dimension in spatial_dims)
    mask_data = da.asarray(interval_mask.data).reshape((int(np.prod(spatial_shape)),))
    return mask_data, spatial_shape


def _flatten_composite_variable(
    variable: xr.DataArray,
    name: str,
    spatial_shape: tuple[int, ...],
    interval_coordinate: np.ndarray,
    preserved_coordinates: dict[Hashable, np.ndarray],
) -> tuple[da.Array, tuple[Hashable, ...], tuple[int, ...], dict[Hashable, np.ndarray]]:
    """Prepare a source variable for per-interval pixel reduction.

    Move box, line, and sample to the front and flatten them into one pixel
    axis. Flatten any remaining dimensions into a feature axis while retaining
    their original relative order and checking shared dimension coordinates.

    Args:
        variable: Source data to prepare for interval reduction.
        name: Variable name used in validation errors.
        spatial_shape: Box, line, and sample sizes from the interval mask.
        interval_coordinate: Output interval labels.
        preserved_coordinates: Shared dimension coordinates, updated in place;
            missing coordinates use positional indices.

    Raises:
        ValueError: If spatial dimensions or shared coordinates are incompatible.

    Returns:
        Flattened Dask values, preserved dimensions and shape, and output
        coordinates.
    """
    spatial_dims = ("box", "line", "sample")
    missing_spatial_dims = [dim for dim in spatial_dims if dim not in variable.dims]
    if missing_spatial_dims:
        raise ValueError(
            f"Data variable {name!r} must contain spatial dimensions "
            f"{spatial_dims}. Missing dimensions: {missing_spatial_dims}."
        )

    preserved_dims = tuple(dim for dim in variable.dims if dim not in spatial_dims)
    variable = variable.transpose(*spatial_dims, *preserved_dims)
    variable_spatial_shape = tuple(variable.sizes[dim] for dim in spatial_dims)
    if variable_spatial_shape != spatial_shape:
        raise ValueError(
            f"Data variable {name!r} has spatial shape "
            f"{variable_spatial_shape}, but the interval mask "
            f"has spatial shape {spatial_shape}."
        )

    preserved_shape = tuple(variable.sizes[dim] for dim in preserved_dims)
    output_coordinates: dict[Hashable, np.ndarray] = {"interval": interval_coordinate}
    for dimension in preserved_dims:
        if dimension in variable.coords:
            coordinate = np.asarray(variable.coords[dimension].values)
        else:
            coordinate = np.arange(variable.sizes[dimension], dtype=np.int64)

        existing_coordinate = preserved_coordinates.get(dimension)
        if existing_coordinate is not None and not np.array_equal(
            existing_coordinate, coordinate
        ):
            raise ValueError(
                "Requested data variables use incompatible "
                f"coordinates for dimension {dimension!r}."
            )

        preserved_coordinates[dimension] = coordinate
        output_coordinates[dimension] = coordinate

    pixel_size = int(np.prod(spatial_shape))
    preserved_size = int(np.prod(preserved_shape)) if preserved_shape else 1
    values = da.asarray(variable.data).reshape((pixel_size, preserved_size))
    return values, preserved_dims, preserved_shape, output_coordinates


def _requested_composite_variables(
    ds: xr.Dataset, data_vars: str | list[str]
) -> list[str]:
    """Resolve source variables without colliding with generated counts.

    Reject empty or repeated names and source names that would be overwritten
    by ``pixel_count`` or ``<variable>_valid_count`` in the output.

    Args:
        ds: Source dataset containing the requested variables.
        data_vars: One variable name or a list of names.

    Returns:
        Names of variables to composite in requested order.

    Raises:
        ValueError: If names are missing, duplicated, or conflict with counts.
    """
    if isinstance(data_vars, str):
        variable_names = [data_vars]
    else:
        variable_names = list(data_vars)

    if not variable_names:
        raise ValueError("At least one data variable must be requested.")

    if len(variable_names) != len(set(variable_names)):
        raise ValueError("Requested data variable names must be unique.")

    generated_names = {"pixel_count"} | {
        f"{name}_valid_count" for name in variable_names
    }
    conflicts = sorted(set(variable_names) & generated_names)
    if conflicts:
        raise ValueError(
            f"Requested data variable names conflict with generated counts: {conflicts}."
        )

    missing_variables = sorted(
        name for name in variable_names if name not in ds.data_vars
    )
    if missing_variables:
        raise ValueError(
            f"Dataset is missing requested data variables: {missing_variables}."
        )

    return variable_names


def _composite_one_variable(
    variable: xr.DataArray,
    name: str,
    mask_data: da.Array,
    interval_ids: NDArray[np.uint32],
    interval_coordinate: np.ndarray,
    spatial_shape: tuple[int, ...],
    preserved_coordinates: dict[Hashable, np.ndarray],
) -> tuple[xr.DataArray, xr.DataArray, da.Array]:
    """Build lazy interval means and valid-value counts for one variable.

    Spatial dimensions are reduced; other dimensions and their coordinates
    keep their original order. The source attributes are copied onto the
    mean, and the geometric pixel count is returned for the shared output.

    Args:
        variable: Source data with spatial and optional preserved dimensions.
        name: Source variable name.
        mask_data: Flattened interval identifiers for spatial pixels.
        interval_ids: Interval IDs in output order.
        interval_coordinate: Labels of the output interval dimension.
        spatial_shape: Box, line, and sample sizes of the interval mask.
        preserved_coordinates: Coordinates shared between source variables.

    Returns:
        Lazy means, finite-value counts, and geometric pixel counts.
    """
    values, preserved_dims, preserved_shape, output_coordinates = (
        _flatten_composite_variable(
            variable, name, spatial_shape, interval_coordinate, preserved_coordinates
        )
    )

    interval_means, valid_counts, pixel_counts = _compute_interval_means(
        values=values,
        interval_mask=mask_data,
        interval_ids=interval_ids,
    )

    composite = xr.DataArray(
        da.reshape(interval_means, (interval_ids.size, *preserved_shape)),
        dims=("interval", *preserved_dims),
        coords=output_coordinates,
        name=name,
        attrs=variable.attrs.copy(),
    )

    valid_count = xr.DataArray(
        da.reshape(valid_counts, (interval_ids.size, *preserved_shape)),
        dims=("interval", *preserved_dims),
        coords=output_coordinates,
        name=f"{name}_valid_count",
        attrs={
            "long_name": (
                "Number of finite pixel values used to compute "
                f"the interval mean of {name}"
            ),
        },
    )

    return composite, valid_count, pixel_counts


def _attach_interval_metadata(
    composites: xr.Dataset, intervals: xr.Dataset
) -> xr.Dataset:
    """Attach interval metadata to calculated composites.

    Copy only fields defined on ``interval`` that are not already present,
    preserving their coordinate or data-variable status. Interval attributes
    are retained, then the composite's method and dimension metadata is set.

    Args:
        composites: Dataset with calculated means and counts.
        intervals: Source interval definitions and metadata.

    Returns:
        Dataset retaining interval coordinates, data variables, and attributes.
    """
    for name in intervals.variables:
        if name == "interval" or name in composites.variables:
            continue

        interval_variable = intervals[name]

        if interval_variable.dims != ("interval",):
            continue

        if name in intervals.coords:
            composites = composites.assign_coords({name: interval_variable})
        else:
            composites[name] = interval_variable

    composites.attrs.update(intervals.attrs)
    composites.attrs.update(
        {
            "composite_method": "arithmetic mean",
            "composite_group": "interval_id",
            "spatial_dimensions_reduced": ("box, line, sample"),
            "dimensions_preserved": ("all non-spatial dimensions"),
            "unassigned_interval_id": 0,
        }
    )
    return composites


def _map_depths_to_interval_ids(
    depth: NDArray[np.float64],
    interval_from: NDArray[np.float64],
    interval_to: NDArray[np.float64],
    interval_id: NDArray[np.uint32],
) -> NDArray[np.uint32]:
    """Assign each depth in a block to its containing assay interval.

    The starts must be sorted and the intervals non-overlapping. The returned
    array retains the block's shape, ready for Dask's ``map_blocks``.

    Args:
        depth (NDArray[np.float64]): Real-depth values from one Dask block.
        interval_from (NDArray[np.float64]): Ordered interval start depths.
        interval_to (NDArray[np.float64]): Corresponding interval end depths.
        interval_id (NDArray[np.uint32]): Identifiers assigned to intervals.

    Returns:
        NDArray[np.uint32]: Interval identifiers with the same shape as
            ``depth``.

    Notes:
        Intervals use half-open bounds, meaning
        ``from <= depth < to``. Zero identifies pixels outside all intervals
        or pixels without finite depth.
    """
    output = np.zeros(depth.shape, dtype=np.uint32)
    finite = np.isfinite(depth)

    if not np.any(finite):
        return output

    depth_values = depth[finite]

    candidate = (
        np.searchsorted(
            interval_from,
            depth_values,
            side="right",
        )
        - 1
    )

    has_candidate = candidate >= 0

    if not np.any(has_candidate):
        return output

    candidate = candidate[has_candidate]
    candidate_depth = depth_values[has_candidate]

    inside = candidate_depth < interval_to[candidate]

    finite_positions = np.flatnonzero(finite)
    candidate_positions = finite_positions[has_candidate]
    matched_positions = candidate_positions[inside]

    output.flat[matched_positions] = interval_id[candidate[inside]]

    return output


def _validate_interval_definitions(intervals: xr.Dataset) -> None:
    """Validate the schema and globally unique IDs of an interval dataset.

    Each required field must have only the ``interval`` dimension. IDs must
    be positive integers representable as uint32; depth bounds are checked
    separately for each hole by ``_ordered_hole_intervals``.

    Args:
        intervals: Definitions with hole, interval_id, from, and to fields.

    Raises:
        ValueError: If the interval fields or identifiers are invalid.
    """
    required = {"hole", "interval_id", "from", "to"}
    missing = required.difference(intervals.variables)
    if missing:
        raise ValueError(
            f"Interval definitions are missing required variables: {sorted(missing)}."
        )

    if "interval" not in intervals.dims:
        raise ValueError("Interval definitions require an 'interval' dimension.")

    for name in required:
        if intervals[name].dims != ("interval",):
            raise ValueError(
                f"Interval variable {name!r} must be defined "
                "only on the 'interval' dimension."
            )

    raw_interval_ids = np.asarray(intervals["interval_id"].values)
    if not np.issubdtype(raw_interval_ids.dtype, np.integer):
        raise ValueError("Interval identifiers must be integers.")
    if np.any(raw_interval_ids <= 0):
        raise ValueError(
            "Interval identifiers must be positive. "
            "Zero is reserved for unassigned pixels."
        )
    if np.unique(raw_interval_ids).size != raw_interval_ids.size:
        raise ValueError("Interval identifiers must be globally unique.")
    if np.any(raw_interval_ids > np.iinfo(np.uint32).max):
        raise ValueError("Interval identifiers exceed the uint32 range.")


def _ordered_hole_intervals(
    intervals: xr.Dataset, hole_value: object
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.uint32]]:
    """Sort a hole's intervals and reject invalid or overlapping depths.

    Bounds must be finite and satisfy ``from < to``. Adjacent intervals may
    share an endpoint because matching uses half-open bounds.

    Args:
        intervals: Intervals belonging to one hole.
        hole_value: Hole identifier used in validation errors.

    Raises:
        ValueError: If bounds are nonfinite, reversed, or overlapping.

    Returns:
        Ordered start depths, end depths, and interval identifiers.
    """
    interval_from = np.asarray(intervals["from"].values, dtype=np.float64)
    interval_to = np.asarray(intervals["to"].values, dtype=np.float64)
    interval_id = np.asarray(intervals["interval_id"].values, dtype=np.uint32)

    if not np.all(np.isfinite(interval_from) & np.isfinite(interval_to)):
        raise ValueError(
            f"Intervals for hole={hole_value!r} must contain finite depth values."
        )
    if np.any(interval_to <= interval_from):
        raise ValueError(f"Intervals for hole={hole_value!r} must satisfy from < to.")

    order = np.argsort(interval_from, kind="stable")
    interval_from = interval_from[order]
    interval_to = interval_to[order]
    interval_id = interval_id[order]

    if np.any(interval_from[1:] < interval_to[:-1]):
        raise ValueError(f"Intervals for hole={hole_value!r} must not overlap.")

    return interval_from, interval_to, interval_id


def _interval_mask_for_hole(
    hole_depth: xr.DataArray, intervals: xr.Dataset, hole_value: object
) -> xr.DataArray:
    """Build a lazy uint32 interval-ID mask for one hole's boxes.

    Sort the hole's intervals, then map each depth block independently with
    Dask. Unmatched pixels have ID zero; the depth coordinates and chunked
    spatial dimensions are retained.

    Args:
        hole_depth: Real-depth data for the selected boxes.
        intervals: Interval definitions for this hole.
        hole_value: Hole identifier used in interval validation errors.

    Returns:
        Dask-backed interval identifiers with the same dimensions and
        coordinates as ``hole_depth``.
    """
    interval_from, interval_to, interval_id = _ordered_hole_intervals(
        intervals, hole_value
    )
    hole_interval_data = da.map_blocks(
        _map_depths_to_interval_ids,
        da.asarray(hole_depth.data),
        interval_from=interval_from,
        interval_to=interval_to,
        interval_id=interval_id,
        dtype=np.uint32,
        meta=np.array((), dtype=np.uint32),
    )
    return xr.DataArray(
        hole_interval_data,
        dims=hole_depth.dims,
        coords=hole_depth.coords,
        name="interval_id",
        attrs={
            "long_name": "Assay interval identifier",
            "unassigned_value": 0,
            "interval_boundary": "[from, to)",
        },
    )


def _interval_hole_ids(
    ds: xr.Dataset, intervals: xr.Dataset
) -> tuple[NDArray[np.object_], NDArray[np.object_]]:
    """Resolve box and interval hole identifiers using dataset aliases.

    Both sources use the dataset's ``hole_num_to_name`` mapping so numeric
    hole IDs and their display names can match before masks are assigned.

    Args:
        ds: Dataset with a box-level hole coordinate.
        intervals: Definitions with an interval-level hole field.

    Returns:
        Resolved box and interval hole identifiers, respectively.

    Raises:
        ValueError: If the hole coordinate is missing or malformed, or if
            either source contains missing identifiers.
    """
    if "hole" not in ds.coords:
        raise ValueError("Interval mask generation requires a 'hole' coordinate.")

    if ds.coords["hole"].dims != ("box",):
        raise ValueError("The 'hole' coordinate must be defined on 'box'.")

    hole_values = np.asarray(
        [resolve_hole_id(value, ds.attrs) for value in ds.coords["hole"].values],
        dtype=object,
    )
    interval_holes = np.asarray(
        [resolve_hole_id(value, ds.attrs) for value in intervals["hole"].values],
        dtype=object,
    )

    if pd.isna(hole_values).any():
        raise ValueError(
            "The dataset 'hole' coordinate must not contain missing values."
        )

    if pd.isna(interval_holes).any():
        raise ValueError("Interval hole identifiers must not contain missing values.")

    return hole_values, interval_holes


def _real_depth_for_interval_mask(ds: xr.Dataset) -> tuple[xr.Dataset, xr.DataArray]:
    """Use an existing real-depth mask or compute one before interval mapping.

    The returned dataset includes ``depth_mask_real``; its spatial dimensions
    must be box, line, and sample, in any order.

    Args:
        ds: Source dataset, with or without a computed real-depth mask.

    Returns:
        Dataset containing the depth mask and its real-depth data array.

    Raises:
        ValueError: If the resulting depth mask has unsupported dimensions.
    """
    if "depth_mask_real" not in ds.data_vars:
        ds = ds.core.compute_real_depth_mask()

    depth = ds["depth_mask_real"]
    if set(depth.dims) != {"box", "line", "sample"}:
        raise ValueError(
            "'depth_mask_real' must have dimensions 'box', 'line', and 'sample'."
        )

    return ds, depth


def _reduce_interval_column(
    column_values: da.Array,
    labels: da.Array,
    interval_indices: NDArray[np.int64],
    minimum_length: int,
) -> tuple[da.Array, da.Array]:
    """Average finite pixel values within each interval for one feature.

    NaN and infinite values contribute neither to the sum nor to the count.
    Intervals without finite values receive a NaN mean and a zero count.

    Args:
        column_values: Pixel values for one feature, including missing values.
        labels: Dense interval bins aligned with the pixel chunks.
        interval_indices: Bin positions in the requested output order.
        minimum_length: Number of bins, including background bin zero.

    Returns:
        Dask arrays of means and valid-value counts in interval order.
    """
    column_values = column_values.astype(np.float64)
    finite = da.isfinite(column_values)

    interval_sums = da.bincount(
        labels,
        weights=da.where(finite, column_values, 0.0),
        minlength=minimum_length,
    )
    interval_counts = da.bincount(
        labels,
        weights=finite.astype(np.float64),
        minlength=minimum_length,
    )

    denominator = da.where(interval_counts > 0, interval_counts, 1.0)
    means = da.where(interval_counts > 0, interval_sums / denominator, np.nan)
    return means[interval_indices], interval_counts[interval_indices].astype(np.uint64)


def _dense_interval_labels(
    block: NDArray[np.uint32], sorted_ids: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Map sparse mask IDs to compact histogram bins for one Dask block.

    Args:
        block: Pixel interval IDs, including zero for unassigned pixels.
        sorted_ids: Ascending IDs of the intervals requested for compositing.

    Returns:
        Integer labels from one through ``len(sorted_ids)`` for known IDs;
        zero for background pixels and IDs absent from ``sorted_ids``.
        The output has the same shape as ``block``.
    """
    indices = np.searchsorted(sorted_ids, block)
    matches = (indices < sorted_ids.size) & (
        sorted_ids[np.minimum(indices, sorted_ids.size - 1)] == block
    )
    return np.where(matches, indices + 1, 0).astype(np.int64)


def _compute_interval_means(
    values: da.Array,
    interval_mask: da.Array,
    interval_ids: NDArray[np.uint32],
) -> tuple[da.Array, da.Array, da.Array]:
    """Compute lazy per-interval means and pixel counts with Dask.

    Spatial dimensions must be flattened before calling this function. All
    non-spatial dimensions must be flattened into the preserved dimension.

    Args:
        values (da.Array): Values with dimensions ``(pixel, preserved)``.
        interval_mask (da.Array): Interval identifiers with dimension
            ``(pixel,)``. Zero identifies unassigned pixels.
        interval_ids (NDArray[np.uint32]): Positive interval identifiers
            to include in the output.

    Raises:
        ValueError: If values are not two-dimensional.
        ValueError: If the interval mask is not one-dimensional.
        ValueError: If the pixel dimensions do not match.
        ValueError: If no interval identifiers are provided.

    Returns:
        tuple[da.Array, da.Array, da.Array]: Interval means and finite-value
            counts with dimensions ``(interval, preserved)``, followed by
            geometric pixel counts with dimension ``(interval,)``.

    Notes:
        Sparse identifiers are mapped to dense bins before reducing. Already
        consecutive IDs use the original labels directly. The mask is rechunked
        only when its pixel chunks differ from those of the values. Valid counts
        exclude non-finite values; geometric pixel counts do not.
    """
    if values.ndim != 2:
        raise ValueError("Values must have dimensions 'pixel' and 'preserved'.")

    if interval_mask.ndim != 1:
        raise ValueError("Flattened interval mask must be one-dimensional.")

    if values.shape[0] != interval_mask.shape[0]:
        raise ValueError(
            "Values and interval mask must contain the same number of pixels."
        )

    if interval_ids.size == 0:
        raise ValueError("At least one interval identifier is required.")

    sorted_ids = np.sort(interval_ids.astype(np.int64))
    minimum_length = interval_ids.size + 1
    if np.array_equal(sorted_ids, np.arange(1, minimum_length)):
        labels = interval_mask.astype(np.int64)
        interval_indices = interval_ids.astype(np.int64)
    else:
        labels = da.map_blocks(
            _dense_interval_labels,
            interval_mask,
            sorted_ids=sorted_ids,
            dtype=np.int64,
        )
        interval_indices = np.searchsorted(sorted_ids, interval_ids) + 1

    if labels.chunks[0] != values.chunks[0]:
        labels = da.rechunk(labels, values.chunks)

    means_by_column: list[da.Array] = []
    counts_by_column: list[da.Array] = []

    for column_index in range(int(values.shape[1])):
        column_mean, column_count = _reduce_interval_column(
            values[:, column_index], labels, interval_indices, minimum_length
        )
        means_by_column.append(column_mean)
        counts_by_column.append(column_count)

    means = da.stack(means_by_column, axis=1)
    valid_counts = da.stack(counts_by_column, axis=1)

    # This count is independent of feature validity. Background pixels
    # belong to bin zero, which is not selected.
    all_pixel_counts = da.bincount(
        labels,
        minlength=minimum_length,
    )

    pixel_counts = all_pixel_counts[interval_indices].astype(np.uint64)

    return (
        means,
        valid_counts,
        pixel_counts,
    )
