from collections.abc import Mapping

import numpy as np
import xarray as xr
from numpy.typing import NDArray


def _resolve_hole_depth_bounds(
    hole_depths: Mapping[object, object], hole_value: object
) -> tuple[float, float]:
    """Resolve numeric depth bounds for a hole from ``hole_depths`` mapping.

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
    """Computes real depth values for flattened downhole data.

    Uses `depth` coordinate when available. Otherwise derives depth from
    `hole_depths` attributes using a single hole id from `hole` coordinate.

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
    """Ensures flattened downhole dataset has a real-depth coordinate.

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


def _coarsen_first_values(values: NDArray[np.generic], length: int, output_size: int) -> NDArray:
    """Select the leading value from each fixed-length coarsening window.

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
    """Prepare dataset for centerline extraction and flattening.

    This helper ensures required masks exist, computes real depth mask when
    start/end depths are available, stores filename metadata in attributes, and
    drops intermediate variables not needed in the exported centerline dataset.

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
    """Finalize flattened centerline dataset for downstream accessors.

    Converts depth data variables to coordinates, drops extraction-only fields,
    propagates dataset-level attributes to data variables, and resets stacked
    indices to plain coordinates.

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
        if not ds.attrs.get("correct_origin", False):
            ds = ds.core.orient_ds()
            self._obj = ds
        else:
            self._obj = ds

    def extract_centerline(self) -> xr.Dataset:
        """Extract centerline pixels into a flattened downhole dataset.

        The method stacks ``(box, sample, line)`` into ``pix``, selects pixels
        where ``centerline_mask`` is true, sorts rows by box and pixel depth,
        then postprocesses the result into accessor-friendly flattened form.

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
        """Coarsen flattened downhole data by averaging over fixed pixel windows.

        Coarsening is performed hole-by-hole when a per-pixel ``hole`` coordinate
        exists so composite windows do not cross hole boundaries. Discrete
        ``box`` coordinates are preserved by taking the first value from each
        coarsened window.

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
            hole_composite = hole_ds.coarsen(pix=length, boundary="pad").reduce(np.nanmean)

            if "pix" in hole_composite.dims:
                out_size = hole_composite.sizes["pix"]
                hole_coord = np.repeat(hole_value, out_size)
                hole_composite = hole_composite.assign_coords(hole=("pix", hole_coord))

                if "box" in hole_ds.coords and hole_ds.coords["box"].dims == ("pix",):
                    box_values = _coarsen_first_values(hole_ds.box.values, length, out_size)
                    hole_composite = hole_composite.assign_coords(box=("pix", box_values))

            grouped.append(hole_composite)

        return xr.concat(grouped, dim="pix")
