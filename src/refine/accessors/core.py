from collections.abc import Sequence
from typing import Literal

import dask.array as da
import numpy as np
import xarray as xr
from numpy.typing import NDArray
from skimage.measure import label, regionprops_table
from skimage.morphology import dilation, disk, erosion, opening, remove_small_holes


def _flip_dim(ds: xr.Dataset, dim: str) -> xr.Dataset:
    """Flip pixel data along a dimension, leaving coordinate labels unchanged.

    Variables without the chosen dimension are left unchanged.

    Args:
        ds (xr.Dataset): Dataset to flip dimension for.
        dim (str): Name of the dimension to be flipped.

    Returns:
        xr.Dataset: Dataset with flipped dimension.
    """
    flipped_ds = ds.map(
        lambda var: (
            var.copy(data=da.flip(var.data, axis=var.get_axis_num(dim)))
            if dim in var.dims
            else var
        )
    )

    return flipped_ds


def _orient_ds(ds: xr.Dataset, shallow_end: str | None = None) -> xr.Dataset:
    """Orient core boxes so their first run proceeds down the line dimension.

    The shallow source corner faces the upper left. Loader padding is retained
    and may move to leading edges after flips, so that corner need not be at
    pixel (0, 0). The input dataset is not modified.

    Args:
        ds (xr.Dataset): Dataset to orient.
        shallow_end (str | None): Override the stored shallow-end location.
            By default "top" means upper left for a horizontal image and upper
            right for a vertical image.

    Returns:
        xr.Dataset: Oriented dataset retaining original_lines and
            original_samples coordinates. Missing source dimensions are recorded
            from the input sizes. Dataset and spatial-variable attributes record
            correct_origin=True and the effective orientation_shallow_end.

    Raises:
        ValueError: Invalid shallow_end or mixed source orientations.

    Notes:
        A dataset already marked correct_origin is returned unchanged, even if
        a different shallow_end is supplied.
    """
    if ds.attrs.get("correct_origin", False):
        return ds

    if shallow_end is None:
        shallow_end = ds.attrs.get("shallow_end", "top")
    if shallow_end not in ("top", "bottom"):
        raise ValueError("shallow_end must be 'top' or 'bottom'")

    for dim in ("line", "sample"):
        name = f"original_{dim}s"
        if name not in ds.coords:
            value = ds.sizes[dim]
            coord = (
                ("box", np.full(ds.sizes["box"], value)) if "box" in ds.dims else value
            )
            ds = ds.assign_coords({name: coord})
    vertical = np.asarray(ds.original_lines > ds.original_samples)
    if np.any(vertical != vertical.flat[0]):
        raise ValueError("All images must have the same orientation")
    box_orientation = "vertical" if vertical.flat[0] else "horizontal"

    if box_orientation == "horizontal":
        if shallow_end == "bottom":
            ds = _flip_dim(_flip_dim(ds, "line"), "sample")
        ds = (
            ds.rename({"line": "_line"})
            .rename({"sample": "line"})
            .rename({"_line": "sample"})
        )
        ds = ds.transpose("box", "line", "sample", ..., missing_dims="ignore")
    else:
        ds = _flip_dim(ds, "sample" if shallow_end == "top" else "line")

    metadata = {"correct_origin": True, "orientation_shallow_end": shallow_end}
    ds = ds.assign_attrs(metadata)
    ds = ds.assign(
        {
            name: var.assign_attrs(metadata)
            for name, var in ds.data_vars.items()
            if {"line", "sample"}.issubset(var.dims)
        }
    )

    return ds


def _compute_horizontal_distance(mask: NDArray[np.bool_]) -> NDArray[np.uint16]:
    """Computes horizontal distances from the boolean mask.

    Computes how far each True pixel is from the closest False pixel horizontally.
    True pixels correspond to masked drill core segments while False pixels correspond
    to core box. Distances increase towards the center of core segment. This information
    can be used e.g. to separate two side-by-side core segments
    that are errorneusly connected by the mask.

    Args:
        mask (NDArray[np.bool_]): Boolean mask where True corresponds to drill core and
                                  False corresponds to corebox.

    Returns:
        NDArray[np.int32]: Array that contains horizontal distances to closest False.
    """
    H, W = mask.shape
    dist = np.where(mask, W + 1, 0).astype(np.int32)

    for x in range(1, W):
        np.minimum(dist[:, x], dist[:, x - 1] + 1, out=dist[:, x])

    for x in range(W - 2, -1, -1):
        np.minimum(dist[:, x], dist[:, x + 1] + 1, out=dist[:, x])

    return dist.astype(np.uint16)


def _compute_core_length(slot_mask: NDArray[np.uint8]) -> int:
    """Computes the total px length of core within a box.

    Computes the length of segments based on the slot_mask, which
    is a mask that identifies core segments based on the slot they belong.

    Args:
        slot_mask (NDArray[np.uint8]): Drill core segments identified by slot id.

    Returns:
        int: Total length of the core within corebox as px.
    """
    px_length = 0
    for slot_id in range(1, slot_mask.max() + 1):
        slot_len = ((slot_mask == slot_id).sum(axis=1) > 0).sum()
        px_length += int(slot_len)

    return px_length


def _compute_core_width(mask: NDArray[np.bool_]) -> int:
    """Computes the drill core width in px based on the mask.

    Horizontally scans the lengths of consecutive Trues within the mask.
    Core width is the mode of the scanned lengths. Core width can be
    slightly larger than true width if corebox is tilted.

    Args:
        mask (NDArray[np.bool_]): Mask where True corresponds to drill core.

    Returns:
        int: Drill core width in pixels.
    """
    idx = np.flatnonzero(mask)
    diff = np.diff(idx)
    breaks = np.where(diff != 1)[0] + 1
    lengths = np.diff(np.concatenate(([0], breaks, [idx.size])))

    core_width = np.bincount(lengths).argmax()

    return int(core_width)


def _separate_mask(
    mask: NDArray[np.bool_], core_width: int
) -> NDArray[np.bool_]:
    """Split merged runs using the modal gap between normal-width core runs.

    Trusted run widths allow a tolerance of 10% of core width, rounded down,
    with a minimum of one pixel. Runs no longer than two core widths are left
    intact. Longer runs are split greedily from both ends without requiring
    an exact length fit. The middle remainder is preserved for odd estimated
    counts, or split only if it can retain two full-width cores for even counts.
    """
    result = mask.copy()
    if not mask.any():
        return result
    if (
        not np.isfinite(core_width)
        or core_width <= 0
        or int(core_width) != core_width
    ):
        raise ValueError("core_width must be a positive integer for a nonempty mask")

    width = int(core_width)
    tolerance = max(1, width // 10)
    gap_lengths: list[int] = []
    connected_runs: list[tuple[int, int, int]] = []

    for row_index, row in enumerate(mask):
        boundaries = np.flatnonzero(np.diff(np.concatenate(([False], row, [False]))))
        starts, ends = boundaries[::2], boundaries[1::2]
        lengths = ends - starts
        trusted = np.abs(lengths - width) <= tolerance
        gap_lengths.extend(
            (starts[1:] - ends[:-1])[trusted[:-1] & trusted[1:]].tolist()
        )
        oversized = lengths > 2 * width
        connected_runs.extend(
            (row_index, int(start), int(end))
            for start, end in zip(starts[oversized], ends[oversized], strict=True)
        )

    if not connected_runs:
        return result
    if not gap_lengths:
        raise ValueError(
            "Cannot separate mask: no gaps between trusted core runs; "
            "check core_width_px and the input mask"
        )
    gap_values, counts = np.unique(gap_lengths, return_counts=True)
    modes = gap_values[counts == counts.max()]
    if modes.size != 1:
        raise ValueError("Cannot separate mask: divider width has no unique mode")
    gap = int(modes[0])

    for row_index, start, end in connected_runs:
        length = end - start
        n_cores = round((length + gap) / (width + gap))
        while n_cores > 2 and end - start > 2 * (width + gap):
            result[row_index, start + width:start + width + gap] = False
            result[row_index, end - width - gap:end - width] = False
            start += width + gap
            end -= width + gap
            n_cores -= 2
        if n_cores == 2 and end - start > 2 * width:
            result[row_index, start + width:end - width] = False

    return result


def _erode_mask(mask: NDArray[np.bool_], disk_size: int) -> NDArray[np.bool_]:
    """Performs morphological erosion for the mask.

    Erosion removes small and thin fragments by eroding the mask. It can be useful
    to trim edges of drill core and retain only the central parts. This can achieved
    by erosion.

    Args:
        mask (NDArray[np.bool_]): Mask where True corresponds to drill core.
        disk_size (int): Radius of the eroding element.

    Returns:
        NDArray[np.bool_]: Eroded mask.
    """

    selem = disk(disk_size)
    opened_mask = erosion(mask, selem)

    return opened_mask


def _dilate_mask(mask: NDArray[np.bool_], disk_size: float) -> NDArray[np.bool_]:
    """Expand a Boolean mask with a disk of the given pixel radius."""
    return dilation(mask, disk(disk_size))


def _remove_border_regions(
    mask: NDArray[np.bool_],
    edges: Sequence[Literal["top", "bottom", "left", "right"]],
    connectivity: int,
) -> NDArray[np.bool_]:
    """Remove connected foreground components touching the selected edges."""
    regions = np.asarray(label(mask, connectivity=connectivity))
    borders = {
        "top": regions[0, :],
        "bottom": regions[-1, :],
        "left": regions[:, 0],
        "right": regions[:, -1],
    }
    border_labels = np.unique(np.concatenate([borders[edge] for edge in edges]))
    border_labels = border_labels[border_labels != 0]
    return mask & ~np.isin(regions, border_labels)


def _open_mask(mask: NDArray[np.bool_], disk_size: int) -> NDArray[np.bool_]:
    """Performs morphological opening for the mask.

    Morphological opening is defined as erosion followed by dilation. Erosion
    removes small fragments by eroding the mask while dilation expands the eroded
    mask. In general morphological opening leads to mask where thin and small
    fragments are removed. Disk_size controls the intensity of morphological operations.

    Args:
        mask (NDArray[np.bool_]): Mask where True corresponds to drill core.
        disk_size (int): Radius of the eroding and dilating element.

    Returns:
        NDArray[np.bool_]: Opened mask.
    """

    selem = disk(disk_size)
    opened_mask = opening(mask, selem)

    return opened_mask


def _fill_small_holes(
    mask: NDArray[np.bool_], area_threshold: float
) -> NDArray[np.bool_]:
    """Fill background regions whose pixel area is at most the threshold."""
    return remove_small_holes(mask, max_size=int(area_threshold))


def _label_core_slot(core_xcoord: NDArray[np.float64], threshold: int) -> NDArray[np.uint8]:
    """Detects core slots from the core centroid x-coordinates.

    Args:
        core_xcoord (NDArray[np.float64]): x-coordinates of detected cores centroids.
        threshold (int): x-coordinates below threshold are considered to be from the
                         same core slot.

    Returns:
        NDArray[np.uint8]: Array of integer IDs that identify which slot core belongs to.
    """
    if core_xcoord.size == 0:
        return np.array([], dtype=np.uint8)

    order = np.argsort(core_xcoord)
    xsorted = core_xcoord[order]

    boundaries = np.diff(xsorted) >= threshold
    slot_ids = np.cumsum(np.concatenate(([True], boundaries)))

    result = np.empty_like(slot_ids, dtype=np.uint8)
    result[order] = slot_ids
    return result


def _detect_core_slot(mask: NDArray[np.bool_], threshold: int) -> NDArray[np.uint8]:
    """Detects cores in corebox and identifies them by the core slot the core is in.

    Args:
        mask (NDArray[np.bool_]): Boolean mask where True equals core pixels
        threshold (int): Core segment center x-coordinates below the threshold are
                           assigned into same core slot.

    Returns:
        NDArray[np.uint8]: Array that contains cores identified by the coreslot.
    """

    segment_labels = np.array(label(mask))
    if segment_labels.max() == 0:
        return np.zeros_like(segment_labels, dtype=np.uint8)

    segment_props = regionprops_table(
        label_image=segment_labels, properties=("label", "centroid", "bbox")
    )

    slot_labels = _label_core_slot(segment_props["centroid-1"], threshold=threshold)

    lookup_dict = dict(zip(segment_props["label"], slot_labels, strict=True))
    lookup_table = np.zeros(segment_labels.max() + 1, dtype=np.uint8)
    for k, v in lookup_dict.items():
        lookup_table[k] = v
    result = lookup_table[segment_labels]

    return result


def _compute_depth_mask_px(slot_mask: NDArray[np.uint8]) -> NDArray[np.uint32]:
    """Computes pixel depth mask based on slot_mask.

    Within pixel depth mask, every masked pixel has integer that indicates pixel distance
    from the beginning of the corebox. Pixel depth begins with one and background
    values are identified with zero.

    Args:
        slot_mask (NDArray[np.uint8]): slot_mask identifies different core slots.

    Returns:
        NDArray[np.uint32]: Pixel depth mask.
    """

    H, W = slot_mask.shape
    valid = slot_mask != 0

    rows, cols = np.where(valid)
    s = slot_mask[rows, cols]

    slots, inv_slots = np.unique(s, return_inverse=True)
    K = slots.size

    slot_arr = np.zeros((H, K), dtype=bool)
    slot_arr[rows, inv_slots] = True

    lengths = slot_arr.sum(axis=0)
    offsets = np.cumsum(np.concatenate(([0], lengths[:-1])))

    px_depth = np.cumsum(slot_arr, axis=0)

    pixel_depth = np.zeros((H, W), dtype=np.uint32)
    pixel_depth[rows, cols] = offsets[inv_slots] + px_depth[rows, inv_slots]

    return pixel_depth


def _compute_depth_mask_real(
    px_depth_mask: NDArray[np.uint32], start_depth: float, end_depth: float
) -> NDArray[np.float64]:
    """Computes depth mask based on real depths.

    Real depth mask is like pixel depth mask but every masked pixel has
    real depth value. Background values are indentified with zero.

    Args:
        px_depth_mask (NDArray[np.uint32]): Depth in pixels.
        start_depth (float): Start depth of the corebox.
        end_depth (float): End depth of the corebox.

    Raises:
        ValueError: If corebox doesn't have enough pixels.

    Returns:
        NDArray[np.float64]: Depth in real units (e.g., in meters).
    """

    H, W = px_depth_mask.shape
    valid = px_depth_mask != 0

    total_px = px_depth_mask.max()

    if total_px <= 1:
        raise ValueError("Cannot compute real-depth mapping: only one pixel present.")

    real_depth = np.full((H, W), np.nan, dtype=float)
    scale = (end_depth - start_depth) / (total_px - 1)
    real_depth[valid] = start_depth + (px_depth_mask[valid].astype(float) - 1.0) * scale

    return real_depth


def _compute_centerline(pixel_depth_mask: NDArray[np.uint32]) -> NDArray[np.bool_]:
    """Computes centerline location based on pixel_depth_mask.

    Identifies centerline by placing True at the center of segment having same unique
    pixel depth value. If there are multiple segments with same pixel depth, largest
    segment center will get the centerline location. In tie cases, leftmost pixel gets
    the center location.

    Args:
        pixel_depth_mask (NDArray[np.uint32]): Mask with pixel depth values.

    Returns:
        NDArray[np.bool_]: Centerline mask that identifies centerline locations.
    """
    flat = pixel_depth_mask.ravel()

    change = np.where(flat[1:] != flat[:-1])[0] + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [flat.size]))

    valid = flat[starts] != 0
    starts = starts[valid]
    ends = ends[valid]
    ids = flat[starts]
    lengths = ends - starts

    uniq, inv = np.unique(ids, return_inverse=True)

    longest = np.full(len(uniq), -1)
    np.maximum.at(longest, inv, lengths)

    mask = lengths == longest[inv]
    longest_start = np.full(len(uniq), flat.size)
    np.minimum.at(longest_start, inv[mask], starts[mask])

    centers = longest_start + (longest - 1) // 2

    centerline_mask = np.zeros_like(flat, bool)
    centerline_mask[centers] = True
    return centerline_mask.reshape(pixel_depth_mask.shape)


def _compute_mean_by_depth(depth_mask_px: NDArray[np.uint32], feature: NDArray) -> NDArray[np.float64]:
    """Computes mean of the feature by pixel depth.

    Args:
        depth_mask_px (NDArray[np.uint32]): Depth mask in pixels.
        feature (NDArray): Feature array to compute mean for.

    Returns:
        NDArray[np.float64]: Array with mean values by pixel depth.
    """
    valid = depth_mask_px > 0
    d = depth_mask_px[valid].ravel().astype(np.int64)
    x = feature[valid].ravel().astype(float)
    finite = np.isfinite(x)

    L = int(depth_mask_px.max())
    sums = np.bincount(d[finite], weights=x[finite], minlength=L + 1)
    counts = np.bincount(d[finite], minlength=L + 1)

    means_full = np.full(L + 1, np.nan, dtype=float)
    nz = counts > 0
    means_full[nz] = sums[nz] / counts[nz]
    means_full[0] = np.nan

    output = np.full(feature.shape, np.nan, dtype=float)
    output[valid] = means_full[depth_mask_px[valid]]

    return output


@xr.register_dataset_accessor("core")
class Core:
    def __init__(self, ds: xr.Dataset) -> None:
        self._source = ds
        if not ds.attrs.get("correct_origin", False):
            self._obj = _orient_ds(ds)
        else:
            self._obj = ds

    def compute_mean_by_depth(self, data_var: str) -> xr.Dataset:
        """Computes the mean of selected data_var based on depth_mask_px.

        Args:
            data_var (str): Data variable that is used for mean computation.

        Returns:
            xr.Dataset: Dataset containing mean values for datavariable.
        """
        ds = self._obj

        if "depth_mask_px" not in ds.data_vars:
            ds = ds.core.compute_px_depth_mask()

        means = xr.apply_ufunc(
            _compute_mean_by_depth,
            ds.depth_mask_px,
            ds[data_var],
            input_core_dims=[["line", "sample"], ["line", "sample"]],
            output_core_dims=[["line", "sample"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
        )

        ds[data_var + "_avg"] = means

        return ds

    def compute_centerline_mask(self) -> xr.Dataset:
        """Computes centerline mask based on depth_mask_px.

        centerline_mask has True value for at the center of every
        segment that has same pixel depth. In depth_mask_px identical
        pixel depths are within pixels that have same row and same slot_mask id.

        Returns:
            xr.Dataset: Dataset with centerline_mask
        """
        ds = self._obj

        if "depth_mask_px" not in ds.data_vars:
            ds = ds.core.compute_px_depth_mask()

        centerline = xr.apply_ufunc(
            _compute_centerline,
            ds.depth_mask_px,
            input_core_dims=[["line", "sample"]],
            output_core_dims=[["line", "sample"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
        )

        ds["centerline_mask"] = centerline

        return ds

    def compute_horizontal_distance(self) -> xr.Dataset:
        """Computes horizontal distances based on the mask.

        Horizontal mask identifies how far away each True pixel is from
        the closest False pixel horizontally (pixel distance).

        Returns:
            xr.Dataset: Dataset with horizontal mask.
        """
        ds = self._obj

        mask = ds.mask
        mask = mask.chunk({"box": 1})

        core_widths = xr.apply_ufunc(
            _compute_horizontal_distance,
            mask,
            input_core_dims=[["line", "sample"]],
            output_core_dims=[["line", "sample"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[np.uint16],
        )

        ds["horizontal_distance"] = core_widths

        return ds

    def compute_core_width(self) -> xr.Dataset:
        """Computes core width in pixels based on the mask.

        Computes core width by scanning mask line by line
        and selects the most commonly occuring (mode) length of sequent
        Trues as core width.

        Returns:
            xr.Dataset: Dataset containing the computed core widths
                        for each corebox in variable core_width_px.
        """
        ds = self._obj

        mask = ds.mask
        mask = mask.chunk({"box": 1})

        core_widths = xr.apply_ufunc(
            _compute_core_width,
            mask,
            input_core_dims=[["line", "sample"]],
            output_core_dims=[[]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[np.uint32],
        )

        ds["core_width_px"] = core_widths

        return ds

    def separate_mask(self) -> xr.Dataset:
        """Separate any number of connected, side-by-side core segments.

        Estimate divider width per box as the most common background-run
        length between adjacent, approximately core-width foreground runs.
        Split oversized runs inward from both edges using the core and divider
        widths, preserving middle cores. Runs no longer than two core widths
        are unchanged. Existing core_width_px values are reused when available.

        This assumes roughly equal core widths and consistent divider spacing.
        Trusted widths tolerate 10% of core width, rounded down, with a minimum
        of one pixel. Core count is estimated from run length and the core
        and divider widths. Merged runs need not fit the estimates exactly:
        cuts proceed inward, with length differences retained in the middle
        core or absorbed by the middle divider. The middle divider cut can
        exceed the estimated divider width. Cutting stops when there is
        insufficient room, so some connections may remain. Incorrect width
        or count estimates can place cuts inside cores. Input must
        retain some separate neighbouring cores to estimate divider width.

        Returns:
            xr.Dataset: Dataset containing updated Boolean masks.

        Raises:
            ValueError: A nonempty mask has an invalid core width, divider
                width cannot be estimated unambiguously when splitting is
                needed. With Dask, these errors are raised when the mask is
                computed.
        """
        ds = self._obj

        if "core_width_px" not in ds.data_vars:
            ds = ds.core.compute_core_width()

        ds["mask"] = xr.apply_ufunc(
            _separate_mask,
            ds.mask.chunk({"box": 1}),
            ds.core_width_px,
            input_core_dims=[["line", "sample"], []],
            output_core_dims=[["line", "sample"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[np.bool_],
        )

        return ds

    def open_mask(self, width_factor: float = 0.25) -> xr.Dataset:
        """Performs morphological opening for all masks in the dataset.

        Args:
            width_factor (float, optional): Defines the effect of morphological opening
                                           in relation to core width. Defaults to 0.25.

        Returns:
            xr.Dataset: Dataset with opened masks.
        """
        ds = self._obj

        if "core_width_px" not in ds.data_vars:
            ds = ds.core.compute_core_width()

        mask = ds.mask
        mask = mask.chunk({"box": 1})

        disk_size = ds.core_width_px * width_factor

        opened_masks = xr.apply_ufunc(
            _open_mask,
            mask,
            disk_size,
            input_core_dims=[["line", "sample"], []],
            output_core_dims=[["line", "sample"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[np.bool_],
        )

        ds["mask"] = opened_masks

        return ds

    def erode_mask(self, width_factor: float = 0.1) -> xr.Dataset:
        """Performs morphological erosion for all masks in the dataset.

        Args:
            width_factor (float, optional): Defines the effect of morphological erosion
                                           in relation to core width. Defaults to 0.1.

        Returns:
            xr.Dataset: Dataset with eroded masks.
        """
        ds = self._obj

        if "core_width_px" not in ds.data_vars:
            ds = ds.core.compute_core_width()

        mask = ds.mask
        mask = mask.chunk({"box": 1})

        disk_size = ds.core_width_px * width_factor

        eroded_masks = xr.apply_ufunc(
            _erode_mask,
            mask,
            disk_size,
            input_core_dims=[["line", "sample"], []],
            output_core_dims=[["line", "sample"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[np.bool_],
        )

        ds["mask"] = eroded_masks

        return ds

    def dilate_mask(self, width_factor: float = 0.1) -> xr.Dataset:
        """Expand each core mask using a width-scaled disk footprint.

        Set a pixel to True when its disk-shaped neighbourhood contains any
        foreground pixel, expanding regions into the surrounding background.
        Only the mask is expanded; reflectance values are not changed.

        The disk radius is ``core_width_px * width_factor`` pixels. Existing
        core widths are reused; otherwise they are computed from the masks.

        Args:
            width_factor: Finite, non-negative scale relative to core width.
                Defaults to 0.1. Zero leaves the oriented masks unchanged.

        Returns:
            Dataset with updated Boolean masks, computed lazily per box.
            Use a copy of the input to preserve its original masks.

        Raises:
            ValueError: If width_factor is negative or non-finite.

        Warning:
            Dilation can include background pixels and merge neighbouring slots.
        """
        if not np.isfinite(width_factor) or width_factor < 0:
            raise ValueError("width_factor must be finite and non-negative")

        ds = self._obj

        if "core_width_px" not in ds.data_vars:
            ds = ds.core.compute_core_width()

        mask = ds.mask.chunk({"box": 1})
        disk_size = ds.core_width_px * width_factor

        ds["mask"] = xr.apply_ufunc(
            _dilate_mask,
            mask,
            disk_size,
            input_core_dims=[["line", "sample"], []],
            output_core_dims=[["line", "sample"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[np.bool_],
        )

        return ds

    def remove_border_regions(
        self,
        edges: Sequence[Literal["top", "bottom", "left", "right"]] = (
            "top", "bottom", "left", "right",
        ),
        connectivity: int = 1,
    ) -> xr.Dataset:
        """Remove entire mask regions touching selected image edges.

        Label connected foreground regions in each box's mask and remove every
        region containing a pixel on a selected edge. All pixels in those
        regions are set to False, not just the pixels on the edge. Regions
        that do not touch the selected edges are retained.

        Args:
            edges: Nonempty sequence of edges to check. Defaults to all four.
                In the oriented mask, top/bottom are the first/last line and
                left/right are the first/last sample.
            connectivity: 1 for 4-connected pixels (default), or 2 for
                8-connected pixels including diagonal contact.

        Returns:
            Dataset with updated Boolean masks, computed lazily per box.
            Reflectance and unrelated variables are preserved apart from normal
            orientation. Use a copy of the input to preserve original masks.

        Raises:
            ValueError: If edges are empty or unknown, or connectivity is not
                an integer equal to 1 or 2.

        Warning:
            Legitimate core touching a selected edge is also removed, including
            any core connected to a border artefact.
        """
        if (
            isinstance(edges, str)
            or not edges
            or any(edge not in ("top", "bottom", "left", "right") for edge in edges)
        ):
            raise ValueError(
                "edges must be a nonempty sequence of top, bottom, left, or right"
            )
        if (
            isinstance(connectivity, (bool, np.bool_))
            or not isinstance(connectivity, (int, np.integer))
            or connectivity not in (1, 2)
        ):
            raise ValueError("connectivity must be 1 (4-connected) or 2 (8-connected)")

        ds = self._obj
        ds["mask"] = xr.apply_ufunc(
            _remove_border_regions,
            ds.mask.chunk({"box": 1}),
            input_core_dims=[["line", "sample"]],
            output_core_dims=[["line", "sample"]],
            kwargs={"edges": tuple(edges), "connectivity": connectivity},
            vectorize=True,
            dask="parallelized",
            output_dtypes=[np.bool_],
        )

        return ds

    def fill_small_holes(self, width_factor: float = 0.1) -> xr.Dataset:
        """Fill small background regions in each box's core mask.

        Uses skimage.morphology.remove_small_holes with an area threshold of
        ``(core_width_px * width_factor) ** 2`` pixels per box. Regions smaller
        than or equal to this threshold are filled. Existing core widths
        are reused; otherwise they are computed from the current masks.

        Background regions use 4-connectivity, so diagonal contact alone does
        not connect them. Small regions touching the image boundary can also be
        filled; complete enclosure by core pixels is not required.

        Args:
            width_factor (float, optional): Finite, non-negative hole-size scale
                relative to core width. Defaults to 0.1. Zero leaves masks
                unchanged. This is an area criterion, not a maximum hole length.

        Returns:
            xr.Dataset: Dataset with updated Boolean masks.

        Raises:
            ValueError: If width_factor is negative or non-finite.
        """
        if not np.isfinite(width_factor) or width_factor < 0:
            raise ValueError("width_factor must be finite and non-negative")

        ds = self._obj

        if "core_width_px" not in ds.data_vars:
            ds = ds.core.compute_core_width()

        mask = ds.mask.chunk({"box": 1})
        area_threshold = (ds.core_width_px * width_factor) ** 2

        ds["mask"] = xr.apply_ufunc(
            _fill_small_holes,
            mask,
            area_threshold,
            input_core_dims=[["line", "sample"], []],
            output_core_dims=[["line", "sample"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[np.bool_],
        )

        return ds

    def compute_px_depth_mask(self) -> xr.Dataset:
        """Computes pixel depth mask based on core_slot mask.

        In depth_mask_px every pixel that is in same row and has
        same core slot id in core_slot_mask will get same pixel depth.
        Pixel depth indicates depth in pixels from the start of the
        corebox.

        Returns:
            xr.Dataset: Dataset with additional data variable depth_mask_px
                        that contains pixel depth mask.
        """
        ds = self._obj

        if "core_slot_mask" not in ds.data_vars:
            ds = ds.core.detect_core_slot()

        depth_masks = xr.apply_ufunc(
            _compute_depth_mask_px,
            ds.core_slot_mask,
            input_core_dims=[["line", "sample"]],
            output_core_dims=[["line", "sample"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[np.uint32],
        )

        depth_masks.name = "depth_mask_px"
        ds["depth_mask_px"] = depth_masks

        return ds

    def compute_real_depth_mask(self) -> xr.Dataset:
        """Computes real depth mask based on pixel depth mask and start/end
        depth coordinates.

        Raises:
            ValueError: If corebox doesn't have start and end depth coordinates.

        Returns:
            xr.Dataset: Dataset with additional data variable depth_mask_real
                        that contains real depth mask.
        """
        ds = self._obj

        if "depth_mask_px" not in ds.data_vars:
            ds = ds.core.compute_px_depth_mask()

        has_start = "start_depth" in ds.coords
        has_end = "end_depth" in ds.coords

        if not has_start and not has_end:
            raise ValueError(
                "No depth information available: "
                "start_depth and end_depth coords are missing"
            )

        depth_masks = xr.apply_ufunc(
            _compute_depth_mask_real,
            ds.depth_mask_px,
            ds.start_depth,
            ds.end_depth,
            input_core_dims=[["line", "sample"], [], []],
            output_core_dims=[["line", "sample"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[np.float64],
        )

        depth_masks.name = "depth_mask_real"
        ds["depth_mask_real"] = depth_masks

        return ds

    def detect_core_slot(self, width_factor: float = 0.5) -> xr.Dataset:
        """Detect cores in corebox and identifies them by the core slot the core is in.

        Identifies drill core segments by integer id that indicates which core slot segment
        belongs to. All segments in same slot get the same id, which ranges from 1 to num slots.
        Zero is assigned to background where base mask == False.

        Args:
            width_factor (float): Proportion of drill core width that is used as threshold when
                                  clustering core segments. Defaults to half of the core width.

        Returns:
            xr.Dataset: Dataset with additional data variable core_slot_mask.
        """
        ds = self._obj

        if "core_width_px" not in ds.data_vars:
            ds = ds.core.compute_core_width()

        mask = ds.mask
        mask = mask.chunk({"box": 1})

        threshold = ds.core_width_px * width_factor

        cores = xr.apply_ufunc(
            _detect_core_slot,
            mask,
            threshold,
            input_core_dims=[["line", "sample"], []],
            output_core_dims=[["line", "sample"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[np.uint8],
        )

        cores.name = "core_slot_mask"
        ds["core_slot_mask"] = cores

        return ds

    def orient_ds(self, shallow_end: str | None = None) -> xr.Dataset:
        """Return core boxes oriented with the first run down the line axis.

        The shallow source corner faces the upper left, but retained padding
        can offset it from pixel (0, 0). The source dataset is not modified.

        Args:
            shallow_end (str | None): Override the stored shallow-end location.
                By default "top" means upper left for a horizontal image and
                upper right for a vertical image.

        Returns:
            xr.Dataset: Oriented dataset with original_lines and original_samples
                coordinates. Dataset and spatial variables record correct_origin
                and the effective orientation_shallow_end for reversible export.

        Raises:
            ValueError: Invalid shallow_end or mixed source orientations.

        Notes:
            Already-oriented datasets are returned unchanged; a new shallow_end
            does not reorient them.
        """
        ds = self._source
        oriented_ds = _orient_ds(ds, shallow_end=shallow_end)
        return oriented_ds
