"""Real-depth coordinate helpers for flattened downhole data."""

from collections.abc import Mapping

import numpy as np
import xarray as xr
from numpy.typing import NDArray


def _resolve_hole_depth_bounds(
    hole_depths: Mapping[object, object], hole_value: object
) -> tuple[float, float]:
    """Look up and convert a hole's start and end depths to floats.

    Lookup is tolerant to common key representations so callers can provide hole
    values as integers, float-like integers, or strings. For example, hole value
    ``1`` can match keys ``1`` or ``"1"``.

    Args:
        hole_depths (Mapping[object, object]): Mapping from hole id to
            ``(start_depth, end_depth)`` tuple.
        hole_value (object): Hole identifier to resolve.

    Raises:
        ValueError: If no matching hole exists in ``hole_depths``.
        ValueError: If mapping value is not a 2-item tuple/list.
        ValueError: If mapped depth bounds are not numeric.

    Returns:
        tuple[float, float]: ``(start_depth, end_depth)`` as floats.
    """
    value = hole_value.item() if isinstance(hole_value, np.generic) else hole_value

    keys = [value]
    if isinstance(value, (int, np.integer)):
        keys.append(str(int(value)))
    elif isinstance(value, float) and value.is_integer():
        keys.extend([int(value), str(int(value))])
    elif isinstance(value, str):
        stripped = value.strip()
        keys.append(stripped)
        if stripped.isdigit():
            keys.append(int(stripped))

    bounds = None
    for key in keys:
        if key in hole_depths:
            bounds = hole_depths[key]
            break

    if bounds is None:
        raise ValueError(f"No depth bounds found for hole={value!r} in 'hole_depths'.")

    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError(
            "Invalid depth bounds in 'hole_depths': expected (start_depth, end_depth)."
        )

    start_depth, end_depth = bounds
    if not isinstance(start_depth, (int, float)) or not isinstance(
        end_depth, (int, float)
    ):
        raise ValueError(
            "Invalid depth bounds in 'hole_depths': depth values must be numeric."
        )

    return float(start_depth), float(end_depth)


def compute_depth(da: xr.DataArray) -> NDArray[np.float64]:
    """Get real depth for pixels from a coordinate or one hole's bounds.

    Returns an existing ``depth`` coordinate unchanged. Otherwise uses the
    ``hole_depths`` attribute for the single hole in ``hole`` and spaces depth
    evenly from its start to end across all elements of the data array.

    Args:
        da (xr.DataArray): Flattened downhole data with `pix` and `hole` information.

    Raises:
        ValueError: If depth information cannot be resolved.

    Returns:
        NDArray[np.float64]: Real depth values aligned with `pix`.
    """
    if "depth" in da.coords:
        return da.depth.values

    if "hole" not in da.coords:
        raise ValueError("Depth information not available: missing 'hole' coordinate.")

    hole_depths = da.attrs.get("hole_depths")
    if not isinstance(hole_depths, Mapping):
        raise ValueError(
            "Depth information not available: missing 'hole_depths' attribute."
        )

    hole_values = np.asarray(da.hole.values)
    if hole_values.size == 0:
        raise ValueError("Depth information not available: empty 'hole' coordinate.")

    unique_holes = np.unique(hole_values)
    if unique_holes.size != 1:
        raise ValueError(
            "Depth derivation from 'hole_depths' requires data from exactly one hole."
        )

    start_depth, end_depth = _resolve_hole_depth_bounds(hole_depths, unique_holes[0])
    return np.linspace(start_depth, end_depth, da.size)


def ensure_real_depth_coord(ds: xr.Dataset) -> xr.Dataset:
    """Add a real-depth coordinate to a flattened dataset when absent.

    Pixels for each hole receive evenly spaced depths between the hole's
    bounds in ``hole_depths``, in their existing ``pix`` order. An existing
    ``depth`` coordinate is returned unchanged.

    Args:
        ds (xr.Dataset): Flattened dataset containing `pix` and `hole`.

    Raises:
        ValueError: If depth coordinate cannot be resolved.

    Returns:
        xr.Dataset: Dataset with `depth` coordinate on `pix`.

    Notes:
        When ``depth`` is missing, values are generated per hole using linear
        interpolation between per-hole bounds in ``hole_depths``.
    """
    if "depth" in ds.coords:
        return ds

    if "pix" not in ds.dims:
        raise ValueError("Depth information not available: missing 'pix' dimension.")

    if "hole" not in ds.coords:
        raise ValueError("Depth information not available: missing 'hole' coordinate.")

    if ds.coords["hole"].dims != ("pix",):
        raise ValueError(
            "Depth information not available: 'hole' coordinate must be defined on 'pix'."
        )

    hole_depths = ds.attrs.get("hole_depths")
    if not isinstance(hole_depths, Mapping):
        raise ValueError(
            "Depth information not available: missing 'hole_depths' attribute."
        )

    hole_values = np.asarray(ds.hole.values)
    depth_values = np.full(ds.sizes["pix"], np.nan, dtype=np.float64)

    for hole_value in dict.fromkeys(hole_values.tolist()):
        mask = hole_values == hole_value
        pix_count = int(mask.sum())
        if pix_count == 0:
            continue
        start_depth, end_depth = _resolve_hole_depth_bounds(hole_depths, hole_value)
        depth_values[mask] = np.linspace(start_depth, end_depth, pix_count)

    return ds.assign_coords(depth=("pix", depth_values))
