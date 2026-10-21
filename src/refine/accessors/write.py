import re
import warnings
from pathlib import Path

import dask.array as da
import dask.dataframe as dd
import numpy as np
import rasterio
import xarray as xr
from numpy.typing import ArrayLike, NDArray
from rasterio.errors import NotGeoreferencedWarning

from refine.downhole.depth import ensure_real_depth_coord
from refine.holes import hole_display_name, hole_display_names

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)


def _compute_corebox_ids(
    hole_values: ArrayLike, box_values: ArrayLike
) -> NDArray[np.int64]:
    """Derive per-hole sequential corebox ids from hole/box coordinates.

    The function maps each unique ``(hole, box)`` pair to a corebox index that
    starts at 1 for each hole and increases with ascending box values. Returned
    ids are aligned to the original row order.

    Args:
        hole_values: Hole coordinate values aligned to rows.
        box_values: Box coordinate values aligned to rows.

    Raises:
        ValueError: If hole and box arrays do not have matching shape.

    Returns:
        np.ndarray: Integer corebox ids aligned to input rows.
    """
    hole_arr = np.asarray(hole_values)
    box_arr = np.asarray(box_values)

    if hole_arr.shape != box_arr.shape:
        raise ValueError("hole and box coordinates must have matching shapes")

    if hole_arr.size == 0:
        return np.empty(0, dtype=np.int64)

    pairs = np.rec.fromarrays(
        [hole_arr, box_arr], dtype=[("hole", hole_arr.dtype), ("box", box_arr.dtype)]
    )
    unique_pairs, inverse = np.unique(pairs, return_inverse=True)

    corebox_unique = np.empty(unique_pairs.shape[0], dtype=np.int64)
    holes_unique = unique_pairs["hole"]

    start = 0
    while start < holes_unique.size:
        end = start + 1
        while end < holes_unique.size and holes_unique[end] == holes_unique[start]:
            end += 1
        corebox_unique[start:end] = np.arange(1, end - start + 1, dtype=np.int64)
        start = end

    return corebox_unique[inverse]


def _validate_downhole_feature_inputs(ds: xr.Dataset) -> None:
    """Validate that a dataset contains required downhole export fields.

    Args:
        ds (xr.Dataset): Dataset to validate.

    Raises:
        ValueError: If required coordinates, dimensions, or data variables are missing.

    Notes:
        This validation is intentionally strict so export failures occur before
        expensive Dask graph construction.
    """
    required_coords = {"feature", "metric", "hole", "box"}
    required_dims = {"pix"}

    missing_coords = sorted(required_coords - set(ds.coords))
    missing_dims = sorted(required_dims - set(ds.dims))

    if missing_coords or missing_dims:
        missing_parts = []
        if missing_coords:
            missing_parts.append(f"coords={missing_coords}")
        if missing_dims:
            missing_parts.append(f"dims={missing_dims}")
        missing = ", ".join(missing_parts)
        raise ValueError(
            "Saving downhole features as csv requires flattened downhole data with "
            f"{missing}."
        )

    if "spectral_features" not in ds.data_vars:
        raise ValueError(
            "Saving downhole features as csv requires 'spectral_features' data variable"
        )


def _get_row_chunks(ds: xr.Dataset, depth_name: str) -> tuple:
    """Get row-wise chunking to align exported columns by ``pix``.

    Args:
        ds (xr.Dataset): Dataset with depth values on ``pix``.
        depth_name: Name of the point or interval depth coordinate.

    Returns:
        tuple: Chunk sizes for the row axis.

    Notes:
        Chunking is taken from the depth coordinate so all exported columns
        share identical partitioning by row.
    """
    depth_data = ds.coords[depth_name].data
    if hasattr(depth_data, "chunks"):
        return depth_data.chunks[0]
    return (ds.sizes["pix"],)


def _resolve_corebox_values(ds: xr.Dataset) -> np.ndarray:
    """Resolve corebox ids used in CSV output.

    Uses user-provided box ids directly when ``box_ids_provided`` is set;
    otherwise derives per-hole sequential corebox ids from hole and box
    coordinates.

    Args:
        ds (xr.Dataset): Downhole dataset containing ``hole`` and ``box``.

    Returns:
        np.ndarray: Corebox ids aligned to ``pix`` rows.
    """
    box_values = ds.box.values
    if ds.attrs.get("box_ids_provided", False):
        return np.asarray(box_values, dtype=np.int64)

    return _compute_corebox_ids(ds.hole.values, box_values)


def _build_feature_matrix(ds: xr.Dataset) -> tuple[da.Array, list[str]]:
    """Build feature value matrix and matching output column names.

    Args:
        ds (xr.Dataset): Dataset containing absorption features.

    Returns:
        tuple[da.Array, list[str]]: Matrix of feature values (rows aligned to
            ``pix``) and corresponding CSV column names.

    Notes:
        For two absorption metrics, feature columns are concatenated in metric
        order to keep column naming deterministic.
    """
    metric_names = ds.metric.values
    feature_names = ds.feature.values
    colnames: list[str] = []

    if ds.metric.size == 2:
        arr0 = ds.isel(metric=0).spectral_features.data
        arr1 = ds.isel(metric=1).spectral_features.data
        arr = da.hstack([arr0.T, arr1.T])
        colnames += [str(f) + "_" + str(metric_names[0]) for f in feature_names]
        colnames += [str(f) + "_" + str(metric_names[1]) for f in feature_names]
        return arr, colnames

    metric_name = metric_names[0] if ds.metric.size == 1 else metric_names
    if "metric" in ds.spectral_features.dims:
        arr = ds.isel(metric=0).spectral_features.data.T
    else:
        arr = ds.spectral_features.data.T
    colnames += [str(f) + "_" + str(metric_name) for f in feature_names]
    return arr, colnames


@xr.register_dataset_accessor("write")
class WriteDataset:
    def __init__(self, ds: xr.Dataset) -> None:
        self._obj = ds

    def downhole_features(self, filepath: str, *, derive_depth: bool = False) -> None:
        """Write flattened downhole absorption features to a single CSV file.

        The output contains ``hole``, ``corebox``, point ``depth`` or interval
        ``from`` and ``to``, and feature columns.
        Hole labels are rendered using alias mapping when ``hole_num_to_name``
        exists in dataset attributes.

        Args:
            filepath (str): Output filepath for the CSV file.
            derive_depth: Estimate missing point depths from ``hole_depths``
                only when explicitly requested.

        Raises:
            ValueError: If required flattened downhole fields are missing.
            ValueError: If neither point nor interval depths are present, or
                if the depth representation is incomplete or ambiguous.
        """
        ds = self._obj

        _validate_downhole_feature_inputs(ds)

        has_depth = "depth" in ds.coords
        has_from = "from" in ds.coords
        has_to = "to" in ds.coords
        if has_from != has_to or (has_depth and has_from):
            raise ValueError(
                "Saving downhole features as csv requires either 'depth' or "
                "both 'from' and 'to' coordinates, not both representations."
            )
        if not has_depth and not has_from:
            if not derive_depth:
                raise ValueError(
                    "Saving downhole features as csv requires real depth information "
                    "('depth' or 'from' and 'to'); pass derive_depth=True to "
                    "estimate depth from 'hole_depths'."
                )
            try:
                ds = ensure_real_depth_coord(ds)
            except ValueError as err:
                raise ValueError(
                    "Saving downhole features as csv requires real depth information. "
                    f"{err}"
                ) from err

        depth_names = ["depth"] if "depth" in ds.coords else ["from", "to"]
        if any(ds.coords[name].dims != ("pix",) for name in depth_names):
            raise ValueError("Depth coordinates must be defined on 'pix'.")

        row_chunks = _get_row_chunks(ds, depth_names[0])
        hole_values_raw = ds.hole.values
        corebox_values = _resolve_corebox_values(ds)

        corebox_arr = da.asarray(corebox_values, chunks=row_chunks)
        depth_arrays = [
            da.asarray(ds.coords[name].data, chunks=row_chunks)[:, None]
            for name in depth_names
        ]
        arr, feature_colnames = _build_feature_matrix(ds)
        colnames = ["corebox", *depth_names, *feature_colnames]

        matrix = da.hstack([corebox_arr[:, None], *depth_arrays, arr])

        df = dd.from_dask_array(matrix, columns=colnames)
        df["corebox"] = df["corebox"].astype("int64")

        hole_values = hole_values_raw
        if ds.attrs.get("hole_num_to_name"):
            hole_values = hole_display_names(hole_values, ds.attrs)
        hole_arr = da.asarray(hole_values, chunks=row_chunks)
        hole_df = dd.from_dask_array(hole_arr[:, None], columns=["hole"])
        df = dd.concat([hole_df, df], axis=1)
        if not ds.attrs.get("hole_num_to_name"):
            df["hole"] = df["hole"].astype("int64")

        df.to_csv(filepath, single_file=True, index=False)


@xr.register_dataarray_accessor("write")
class WriteDataArray:
    def __init__(self, da: xr.DataArray) -> None:
        self._obj = da

    def box_feature_tiff(
        self,
        filepath: str | Path,
        *,
        original_orientation: bool = True,
        original_size: bool = True,
    ) -> None:
        """Write one box to a TIFF with one named band per feature and metric.

        Accepts a selected box or a singleton ``box`` dimension. Multiple boxes
        must be exported with ``dataset_feature_tiff``. The caller's filename
        is preserved, and an existing file at that path is replaced.
        No CRS or spatial transform is assigned.

        By default, restore source orientation and source dimensions.
        Set ``original_orientation=False`` to retain the current orientation,
        and ``original_size=False`` to retain the current image extent.
        Restoring source dimensions trims excess rows and columns or fills
        cropped regions with NaN; discarded measurements are not reconstructed.
        Integer arrays are promoted to float64 when NaN padding is needed.
        Floating-point TIFFs use NaN as NoData. Arrays without spatial metadata
        are written in their current layout.

        Args:
            filepath: Output TIFF filename. Its parent directory must exist.
            original_orientation: Undo recorded core orientation. Defaults to True.
            original_size: Restore this box's input-file dimensions using the
                recorded spatial metadata. Defaults to True. False retains the
                current extent; orientation restoration may still swap the axes.

        Raises:
            ValueError: Invalid dimensions, multiple boxes, unsupported dtype,
                or invalid restoration metadata.
        """
        da = self._obj
        _validate_feature_tiff(da)
        if "box" in da.dims:
            if da.sizes["box"] != 1:
                raise ValueError(
                    "box_feature_tiff requires one box; use dataset_feature_tiff "
                    "to export multiple boxes."
                )
            da = da.isel(box=0)

        da = _prepare_feature_tiff(da, original_orientation, original_size)
        stacked = da.stack(band=("feature", "metric"))
        stacked = stacked.transpose("band", "line", "sample")

        band_tuples = stacked.band.values
        band_names = [f"{f}_{m}" for (f, m) in band_tuples]

        profile = {
            "driver": "GTiff",
            "height": stacked.shape[1],
            "width": stacked.shape[2],
            "count": stacked.shape[0],
            "dtype": stacked.dtype,
            "crs": None,
            "transform": None,
        }
        if stacked.dtype.kind == "f":
            profile["nodata"] = np.nan

        with rasterio.open(filepath, "w", **profile) as dst:
            dst.write(stacked.values)

            for i, name in enumerate(band_names, start=1):
                dst.set_band_description(i, name)

    def dataset_feature_tiff(
        self,
        directory: str | Path,
        *,
        overwrite: bool = False,
        original_orientation: bool = True,
        original_size: bool = True,
    ) -> list[Path]:
        """Write each box in a feature DataArray to a separate TIFF.

        Files are named ``hole_<alias-or-id>_box_<id>.tif`` when a hole
        coordinate is available, otherwise ``box_<id>.tif``. Identifiers are
        sanitized for filenames. A scalar box coordinate supports selected-box
        input; positional IDs are never invented.

        The output directory is created automatically. Dimensions, names, and
        existing outputs are checked before writing. Each box is computed
        separately, and paths are returned in input order. Outputs have no CRS
        or spatial transform. Runtime write failures may leave partial output.

        Source orientation and size are restored by default, as in
        ``box_feature_tiff``. Either option can be disabled independently.
        Cropped regions are filled with NaN, with integer arrays promoted to
        float64 when padding is needed. Floating-point TIFFs use NaN as NoData.
        Restoration metadata is checked for all boxes before writing.

        Args:
            directory: Output directory, created with parents if needed.
            overwrite: Replace existing output files. Defaults to False.
            original_orientation: Undo recorded core orientation. Defaults to True.
            original_size: Restore each box's own input-file dimensions using
                the recorded spatial metadata. Defaults to True. False retains
                the current extent; orientation restoration may still swap the axes.

        Returns:
            list[Path]: Written TIFF paths in input box order.

        Raises:
            ValueError: Invalid dimensions, dtype, identifiers, output filepath,
                duplicate filenames, or invalid restoration metadata.
            FileExistsError: An output exists and overwrite is false, or an output
                path is a directory even when overwrite is True.
            NotADirectoryError: The output directory path is an existing file.
        """
        da = self._obj
        _validate_feature_tiff(da)
        expected_box_dims = ("box",) if "box" in da.dims else ()
        if "box" not in da.coords or da.coords["box"].dims != expected_box_dims:
            raise ValueError("Automatic TIFF naming requires a box coordinate.")

        directory = Path(directory)
        if directory.suffix.lower() in {".tif", ".tiff"} and not directory.is_dir():
            raise ValueError(
                "dataset_feature_tiff requires an output directory, not a TIFF filepath."
            )
        if directory.exists() and not directory.is_dir():
            raise NotADirectoryError(directory)

        box_count = da.sizes["box"] if "box" in da.dims else 1
        paths = []
        for box_index in range(box_count):
            box = da.isel(box=box_index) if "box" in da.dims else da
            _prepare_feature_tiff(box, original_orientation, original_size)
            paths.append(directory / _feature_tiff_filename(box))
        if len(set(paths)) != len(paths):
            raise ValueError("Box identifiers produce duplicate TIFF filenames.")
        for path in paths:
            if path.is_dir() or (path.exists() and not overwrite):
                raise FileExistsError(path)

        directory.mkdir(parents=True, exist_ok=True)
        for box_index, path in enumerate(paths):
            box = da.isel(box=box_index) if "box" in da.dims else da
            box.write.box_feature_tiff(
                path,
                original_orientation=original_orientation,
                original_size=original_size,
            )
        return paths

    def tiff_features(
        self,
        filepath: str | Path,
        *,
        original_orientation: bool = True,
        original_size: bool = True,
    ) -> None:
        """Deprecated alias for ``box_feature_tiff``."""
        warnings.warn(
            "tiff_features is deprecated; use box_feature_tiff instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.box_feature_tiff(
            filepath,
            original_orientation=original_orientation,
            original_size=original_size,
        )


def _validate_feature_tiff(features: xr.DataArray) -> None:
    required = {"feature", "metric", "line", "sample"}
    if not required.issubset(features.dims) or set(features.dims) - required - {"box"}:
        raise ValueError(
            "Feature TIFF export requires feature, metric, line, and sample "
            "dimensions, with only an optional box dimension."
        )
    if any(size == 0 for size in features.sizes.values()):
        raise ValueError("Feature TIFF export requires nonempty dimensions.")
    if not rasterio.dtypes.check_dtype(features.dtype):
        raise ValueError(f"Unsupported TIFF dtype: {features.dtype}")


def _prepare_feature_tiff(
    box: xr.DataArray, original_orientation: bool, original_size: bool
) -> xr.DataArray:
    """Prepare one selected box lazily without modifying its input.

    Validate source-size and orientation metadata only when restoration needs it.
    Undo core flips/transposition if requested, then trim or pad in the resulting
    orientation. Keeping core orientation restores dimensions directly without an
    undo/reapply cycle. Unmarked arrays without size metadata pass through.

    Raises:
        ValueError: Required metadata is invalid or incomplete.
    """
    oriented = bool(box.attrs.get("correct_origin", False))
    if not original_size and not (original_orientation and oriented):
        return box

    names = ("original_lines", "original_samples")
    present = [name in box.coords for name in names]
    if not any(present) and not oriented:
        return box
    if not all(present):
        raise ValueError(
            "Spatial restoration requires original_lines and original_samples."
        )
    sizes = []
    for name in names:
        coord = box.coords[name]
        if coord.ndim != 0 or coord.dtype.kind not in "iu":
            raise ValueError(f"{name} must be a positive scalar integer for each box.")
        value = int(coord.values.item())
        if value <= 0:
            raise ValueError(f"{name} must be a positive scalar integer for each box.")
        sizes.append(value)
    lines, samples = sizes
    horizontal = lines <= samples
    shallow_end = box.attrs.get("orientation_shallow_end")
    if oriented and shallow_end not in ("top", "bottom"):
        raise ValueError("Oriented arrays require orientation_shallow_end metadata.")

    if original_orientation and oriented:
        if horizontal:
            box = (
                box.rename({"line": "_line"})
                .rename({"sample": "line"})
                .rename({"_line": "sample"})
            )
            if shallow_end == "bottom":
                box = box.isel(line=slice(None, None, -1), sample=slice(None, None, -1))
        else:
            dim = "sample" if shallow_end == "top" else "line"
            box = box.isel({dim: slice(None, None, -1)})
        oriented = False

    if original_size:
        target_lines, target_samples = (
            (samples, lines) if oriented and horizontal else (lines, samples)
        )
        padding_at_line_start = padding_at_sample_start = False
        if oriented:
            if horizontal:
                padding_at_line_start = padding_at_sample_start = (
                    shallow_end == "bottom"
                )
            else:
                padding_at_line_start = shallow_end == "bottom"
                padding_at_sample_start = shallow_end == "top"
        line_padding = max(0, target_lines - box.sizes["line"])
        sample_padding = max(0, target_samples - box.sizes["sample"])
        if line_padding or sample_padding:
            if box.dtype.kind in "iu":
                box = box.astype(np.float64)
            box = box.pad(
                line=(line_padding, 0) if padding_at_line_start else (0, line_padding),
                sample=(sample_padding, 0) if padding_at_sample_start else (0, sample_padding),
                constant_values=np.nan,
            )
        box = box.isel(
            line=slice(-target_lines, None)
            if padding_at_line_start
            else slice(0, target_lines),
            sample=slice(-target_samples, None)
            if padding_at_sample_start
            else slice(0, target_samples),
        )
    return box


def _feature_tiff_filename(box: xr.DataArray) -> str:
    def identifier(value: object) -> str:
        scalar = np.asarray(value)
        if scalar.ndim != 0 or scalar.item() is None:
            raise ValueError("TIFF identifiers must be nonmissing scalar values.")
        value = scalar.item()
        if isinstance(value, float) and not np.isfinite(value):
            raise ValueError("TIFF identifiers must be nonmissing scalar values.")
        label = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_")
        if not label:
            raise ValueError("TIFF identifiers must contain filename-safe characters.")
        return label

    box_id = identifier(box.coords["box"].values)
    for name in ("hole", "hole_id"):
        if name in box.coords:
            hole = box.coords[name]
            if hole.ndim != 0:
                raise ValueError("Hole identifiers must be scalar for each box.")
            identifier(hole.values)
            hole_id = identifier(hole_display_name(hole.item(), box.attrs))
            return f"hole_{hole_id}_box_{box_id}.tif"
    if "hole_id" in box.attrs:
        hole_id = identifier(box.attrs["hole_id"])
        return f"hole_{hole_id}_box_{box_id}.tif"
    return f"box_{box_id}.tif"
