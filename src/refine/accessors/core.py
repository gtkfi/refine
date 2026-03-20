import dask.array as da
import numpy as np
import xarray as xr
from numpy.typing import NDArray
from skimage.measure import label, regionprops_table
from skimage.morphology import disk, erosion, opening


def flip_dim(ds: xr.Dataset, dim: str) -> xr.Dataset:
    """Flips the chosen dimension for all of the data variables.

    Args:
        dim (str): Name of the dimension to be flipped.

    Returns:
        xr.Dataset: Dataset with flipped dimension.
    """
    flipped_ds = ds.map(
        lambda var: var.copy(data=da.flip(var.data, axis=var.get_axis_num(dim)))
    )

    return flipped_ds


def orient_ds(ds: xr.Dataset) -> xr.Dataset:
    """Orients corebox based on start depth location of the box.

    Orients core box so that start depth location (corner of the corebox) sits
    in the origin when corebox is displayed with the standard computer graphics convention
    where image origin is on the upper-left corner.


    Returns:
        xr.Dataset: Dataset where origin corresponds to start depth location.
    """
    box_orientation = "vertical" if ds.line.max() > ds.sample.max() else "horizontal"

    if box_orientation == "horizontal":
        ds = ds.transpose("box", "line", "sample", ..., missing_dims="ignore")
    else:
        ds = flip_dim(ds, "sample")

    ds = ds.assign_attrs(correct_origin=True)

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
        NDArray[np.int32]: Array that contains horizontal distances to closest False
    """
    H, W = mask.shape
    dist = np.where(mask, W + 1, 0).astype(np.int32)

    for x in range(1, W):
        np.minimum(dist[:, x], dist[:, x - 1] + 1, out=dist[:, x])

    for x in range(W - 2, -1, -1):
        np.minimum(dist[:, x], dist[:, x + 1] + 1, out=dist[:, x])

    return dist.astype(np.uint16)


def _compute_core_length(slot_mask: NDArray[np.uint8]) -> int:
    """Computest the total px lenght of core within a box.

    Computest the length of segments based on the slot_mask, which
    is a mask that identifies core segments based on the slot they belong.

    Args:
        slot_mask (NDArray[np.uint8]): drill core segments identified by slot id.

    Returns:
        int: Total lenght of the core within corebox as px.
    """
    px_length = 0
    for slot_id in range(1, slot_mask.max() + 1):
        slot_len = ((slot_mask == slot_id).sum(axis=1) > 0).sum()
        px_length += int(slot_len)

    return px_length


def _compute_core_width(mask: NDArray[np.bool_]) -> int:
    """Computes the drill core width in px based on the mask.

    Scans horizontally the lengths of sequent Trues within the mask.
    Core width is the mode of the scanned lengths. Core width can be
    slightly larger than true width if corebox is tilted.

    Args:
        mask (NDArray[np.bool_]): Mask where True corresponds to drill core.

    Returns:
        int: drill core width in pixels.
    """
    idx = np.flatnonzero(mask)
    diff = np.diff(idx)
    breaks = np.where(diff != 1)[0] + 1
    lengths = np.diff(np.concatenate(([0], breaks, [idx.size])))

    core_width = np.bincount(lengths).argmax()

    return int(core_width)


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


def _label_core_slot(
    core_xcoord: NDArray[np.float64], threshold: int
) -> NDArray[np.uint8]:
    """Detects core slots from the core centroid x-coordinates

    Args:
        core_xcoord (np.ndarray): x-coordinates of detected cores centroids.
        threshold (int): x-coordinates below threshold are considered to be from the
                         same core slot.

    Returns:
        np.ndarray: Array of integer id's that identify which slot core belongs to.
    """
    order = np.argsort(core_xcoord)
    xsorted = core_xcoord[order]

    boundaries = np.diff(xsorted) >= threshold
    slot_ids = np.cumsum(np.concatenate(([True], boundaries)))

    result = np.empty_like(slot_ids, dtype=np.uint8)
    result[order] = slot_ids
    return result


def _detect_core_slot(mask: NDArray[np.bool_], threshold: int) -> NDArray[np.uint8]:
    """Detect cores in corebox and identifies them by the core slot the core is in.

    Args:
        mask (np.ndarray): Boolean mask where True equals core pixels
        threshold (float): Core segment center x-coordinates below the threshold are
                           assigned into same core slot.

    Returns:
        np.ndarray: Array that contains cores identified by the coreslot.
    """

    segment_labels = np.array(label(mask))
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
    real depth value. Background values are indentified with zero

    Args:
        px_depth_mask (NDArray[np.uint32]): Depth in pixels
        start_depth (float): start depth of the corebox
        end_depth (float): end depth of the corebox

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


def _compute_mean_by_depth(
    depth_mask_px: NDArray[np.uint32], feature: NDArray
) -> NDArray[np.float64]:
    """_summary_

    Args:
        depth_mask_px (NDArray[np.uint32]): _description_
        feature (NDArray): _description_

    Returns:
        NDArray[np.float64]: _description_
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


def _preprocess_for_centerline_ds(ds: xr.Dataset) -> xr.Dataset:
    """Preprocessing steps that preprocess the dataset before centerline extraction.

    Steps include computation of depths, removing unneccessary data variables and coordinates,
    and converting filenames into dataset attributes.

    Args:
        ds (xr.Dataset): Input dataset

    Returns:
        xr.Dataset: Preprocessed dataset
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
    """Postprocessing steps for centerline dataset.

    Steps include dropping centerline mask, converting depth data variables into coordinates
    and assingning ds.attrs into individual DataArray attrs.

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

    return ds


@xr.register_dataset_accessor("core")
class Core:
    def __init__(self, ds: xr.Dataset) -> None:
        if not ds.attrs.get("correct_origin", False):
            self._obj = orient_ds(ds)
        else:
            self._obj = ds

    def extract_centerline(self) -> xr.Dataset:
        """Extracts the pixel values by using centerline_mask.

        Extracts the centerline values and the sorts by box and depth_mask_px.
        Results to flattened dataset with new pix dimension wich equals to
        centerline pixels.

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
        """Separates side by side core segments.

        Cuts mask and separates two side by side core segments if they
        are errorneusly connected by the mask.

        Returns:
            xr.Dataset: Dataset that contains updated masks.
        """
        ds = self._obj

        if "horizontal_distances" not in ds.data_vars:
            ds = ds.core.compute_horizontal_distance()

        if "core_width_px" not in ds.data_vars:
            ds = ds.core.compute_core_width()

        ds["mask"] = ds["mask"].where(ds.horizontal_distance <= ds.core_width_px, False)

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
            xr.Dataset: Dataset with opened masks.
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

    def compute_px_depth_mask(self) -> xr.Dataset:
        """Computes pixel depth mask based on core_slot mask.

        In depth_mask_px every pixel that is in same row and has
        same core slot id in core_slot_mask will get same pixel depth.
        Pixel depth indicates depth in pixels from the start of the
        corebox.

        Returns:
            xr.Dataset: _description_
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
            width_factor (int): Proportion of drill core width that is used as threshold when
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
