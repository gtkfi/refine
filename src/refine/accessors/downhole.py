import xarray as xr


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

    def composite(self, length: int) -> xr.Dataset:
        """Makes downhole composite by avaraging values from the chosen length in pixels.

        Args:
            length (int): Composite length in pixels.

        Returns:
            xr.Dataset: Composite dataset.
        """
        ds = self._obj

        composite = ds.coarsen(pix=length, boundary="pad").mean(skipna=True)

        return composite
