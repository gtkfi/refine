from pathlib import Path
from typing import NamedTuple, Sequence, Tuple, cast

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr
from dask.delayed import delayed
from numpy.typing import NDArray
from PIL import Image

# Mapping from ENVI header data type codes to NumPy dtype codes.
ENVI_DTYPE_MAP = {
    "1": "u1",
    "2": "i2",
    "3": "i4",
    "4": "f4",
    "5": "f8",
    "9": "c8",
    "12": "u2",
    "13": "u4",
    "14": "i8",
    "15": "u8",
}

_BOX_NUM_SENTINEL = object()


class ImageShape(NamedTuple):
    """Image dimensions in ENVI order

    Attributes:
        lines (int): number of lines
        bands (int): number of bands
        samples (int) number of samples
    """

    lines: int
    bands: int
    samples: int


class HoleAliases(NamedTuple):
    """Container for normalized hole identifiers and alias conversion maps.

    This structure is produced by hole-id normalization logic and is used to
    keep dataset coordinates numeric while preserving optional string aliases.

    Attributes:
        hole_nums (list[int | None]): Hole identifiers aligned with input order,
            converted to numeric IDs. Entries are ``None`` when hole ids were
            intentionally omitted for all rows.
        num_to_name (dict[int, str]): Reverse mapping for display/export paths,
            allowing numeric IDs to be rendered back to their alias names.
    """

    hole_nums: list[int | None]
    num_to_name: dict[int, str]


def _is_missing(value: object) -> bool:
    """Classify whether a candidate hole-id value is missing.

    This helper centralizes missing-value semantics used by hole-id validation.
    A value is considered missing when it carries no usable identifier content.

    Missing values include:
        - ``None``
        - ``pd.NA``
        - ``NaN`` floats
        - empty or whitespace-only strings

    Args:
        value (object): Candidate hole-id value from user input or parsed tables.

    Returns:
        bool: ``True`` when value is missing according to the rules above,
              otherwise ``False``.
    """
    if value is None or value is pd.NA:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def _normalize_optional_path(path: object) -> str | None:
    """Normalize optional path values from function args or CSV cells.

    Accepts None-like and blank values and converts them to None, otherwise
    returns a trimmed path string.
    """
    if path is None or path is pd.NA:
        return None
    if isinstance(path, float) and np.isnan(path):
        return None

    path_str = str(path).strip()
    if path_str == "":
        return None

    return path_str


def _normalize_hole_aliases(
    hole_nums: Sequence[object],
) -> HoleAliases:
    """Normalize hole identifiers and build alias lookup metadata.

    This helper validates hole-id inputs and converts accepted values into a
    numeric representation that can be stored in dataset coordinates. String
    aliases are mapped to generated integer IDs while preserving a reverse
    lookup dictionary for display/export use.

    Validation rules:
        - all hole ids may be omitted (all values missing)
        - if any value is provided, all values must be provided
        - provided values must be homogeneous: all numeric-like or all strings

    Args:
        hole_nums (Sequence[object]): Hole-id values from user input.

    Raises:
        TypeError: If values are partially missing, mixed by type family, or
            contain unsupported non-missing types.

    Returns:
        HoleAliases: Normalized hole IDs and reverse alias mapping.
    """
    non_missing_types: set[str] = set()

    for hole_num in hole_nums:
        if _is_missing(hole_num):
            continue
        if isinstance(hole_num, str):
            non_missing_types.add("string")
            continue
        if isinstance(hole_num, (int, np.integer)):
            non_missing_types.add("numeric")
            continue
        if isinstance(hole_num, float) and hole_num.is_integer():
            non_missing_types.add("numeric")
            continue
        raise TypeError("hole_num values must be integers or strings")

    has_missing = any(_is_missing(hole_num) for hole_num in hole_nums)
    has_non_missing = bool(non_missing_types)

    if has_non_missing and has_missing:
        raise TypeError(
            "hole_num values must be fully specified when provided; "
            "partial missing values are not allowed"
        )

    if len(non_missing_types) > 1:
        raise TypeError(
            "hole_num values must be homogeneous; use either all numeric IDs "
            "or all string aliases"
        )

    num_to_name: dict[int, str] = {}
    alias_to_num: dict[str, int] = {}
    normalized: list[int | None] = []
    next_num = 1

    if not has_non_missing:
        return HoleAliases(
            hole_nums=[None] * len(hole_nums),
            num_to_name=num_to_name,
        )

    for hole_num in hole_nums:
        if isinstance(hole_num, str):
            hole_name = hole_num.strip()
            if hole_name not in alias_to_num:
                while next_num in num_to_name:
                    next_num += 1
                num_to_name[next_num] = hole_name
                alias_to_num[hole_name] = next_num
                next_num += 1
            normalized.append(alias_to_num[hole_name])
            continue

        if isinstance(hole_num, (int, np.integer)):
            normalized.append(int(hole_num))
            continue

        if isinstance(hole_num, float) and hole_num.is_integer():
            normalized.append(int(hole_num))
            continue

        raise TypeError("hole_num values must be integers or strings")

    return HoleAliases(
        hole_nums=normalized,
        num_to_name=num_to_name,
    )


def _assign_hole_alias_attrs(ds: xr.Dataset, aliases: HoleAliases) -> xr.Dataset:
    """Attach hole alias lookup attributes to a dataset.

    Args:
        ds (xr.Dataset): Dataset to annotate.
        aliases (HoleAliases): Normalized hole alias information.

    Returns:
        xr.Dataset: Dataset with alias lookup attrs when aliases are present.
    """
    if aliases.num_to_name:
        ds.attrs["hole_num_to_name"] = aliases.num_to_name

    return ds


def _parse_bracets(row: str) -> list[str]:
    """Parses rows that contain curly braces or are between braces in ENVI .hdr files.

    Parses rows that describe the same attribute, i.e., rows containing or
    between curly bracets.

    Args:
        row (str): Row of the hdr file.

    Returns:
        list[str]: Row is parsed into list of elements.
    """
    if row == "{":
        value = []
    elif "{" in row and "}" in row:
        row = row.lstrip("{").rstrip("}")
        value = row.split(",")
    elif "}" in row:
        if row == "}":
            value = []
        else:
            value = row.rstrip("}").split(",")
    else:
        value = row.rstrip(",").split(",")

    if isinstance(value, list):
        value = [elem.strip() for elem in value]

    return value


def _read_hdr(filepath: str | Path) -> dict:
    """Reads and parses ENVI hearder (.hdr) file.

    Reads ENVI (.hdr) file line by line. Skips the first
    line that contains just the "ENVI" string. Then splits the line
    based on "=" to key and value. Multiline values between "{" and "}"
    are identified and saved as lists. Returns a header dictionary that contains
    key and value pairs.

    Args:
        filepath (str | Path): Path to the .hdr file.

    Returns:
        dict: A dictionary of header key/value pairs. Scalar values are stored
            as strings; brace blocks are stored as lists of strings.

    Note:
        - This is a minimal parser. Values in returned dictionary will be either
        strings or list of strings.

    """
    with open(filepath, "r") as file:
        content = file.read().split("\n")
    header: dict[str, str | list[str]] = {}
    for row in content[1:]:
        row = row.strip()
        if row != "":
            if "=" in row:
                parts = row.split("=")
                key = parts[0].strip()
                value = parts[1].strip()
                if "{" in value:
                    header[key] = _parse_bracets(value)
                else:
                    header[key] = value
            else:
                continuation = _parse_bracets(row)
                previous = header[key]
                header[key] = cast(list[str], previous) + continuation

    return header


@delayed
def _load_mmap_chunk(
    filepath: str | Path,
    shape: Tuple,
    dtype: np.dtype,
) -> NDArray:
    """Return a NumPy slice from a memory-mapped file (delayed).

    Opens a given binary file in a read-only mode and returns
    slice of the given file. This function is decorated
    with dask.delayed so it builds a lazy task to be executed at compute
    time on a worker.

    Args:
        filepath (str | Path): Path to the binary file containing the array.
        shape (Tuple): Full array shape to interpret the file bytes.
        dtype (np.dtype): Numpy data type.

    Returns:
        NDArray: The sliced array materialized from the memmap.
    """

    data = np.memmap(filename=filepath, dtype=dtype, mode="r", shape=shape)

    return data


def _parse_dtype(header: dict) -> np.dtype:
    """Parses the data type from the header dictionary.

    Args:
        header (dict): ENVI header info as dictionary.

    Returns:
        np.dtype: Numpy data type.
    """
    data_type = header["data type"]
    byte_order = header.get("byte order", "0")
    prefix = "<" if byte_order == "0" else ">"
    npy_dtype = prefix + ENVI_DTYPE_MAP[data_type]

    return np.dtype(npy_dtype)


def _parse_shape(header: dict) -> ImageShape:
    """Parses the hyperspectral image shape from the header dictionary.

    Args:
        header (dict): ENVI header infor as dictionary.

    Returns:
        ImageShape: NamedTuple that contains hyperspectral image shape in form
                    of (lines, bands, samples).
    """
    lines = int(header["lines"])
    samples = int(header["samples"])
    bands = int(header["bands"])

    return ImageShape(lines=lines, bands=bands, samples=samples)


def _read_img(
    img_path: str | Path,
    img_shape: ImageShape,
    npy_dtype: np.dtype,
    interleave: str = "bil",
) -> da.Array:
    """Reads the hyperspectral image file into a Dask array.

    Args:
        img_path (str | Path): Path to the hyperspectral image.
        img_shape (NamedTuple): Shape of the hyperspectral image.
        npy_dtype (np.dtype): Data type of the hyperspectral image.
        interleave (str): ENVI band layout, "bsq", "bil", or "bip".

    Returns:
        Array: Hyperspectral image as dask array.

    Note:
        Only the band axis is moved; spatial orientation is unchanged here.
    """
    img_path = Path(img_path)

    layouts = {
        "bsq": ((img_shape.bands, img_shape.lines, img_shape.samples), (1, 2, 0)),
        "bil": ((img_shape.lines, img_shape.bands, img_shape.samples), (0, 2, 1)),
        "bip": ((img_shape.lines, img_shape.samples, img_shape.bands), (0, 1, 2)),
    }
    try:
        raw_shape, axes = layouts[interleave.lower().strip()]
    except KeyError as err:
        raise ValueError(f"Unsupported ENVI interleave: {interleave}") from err

    mmap_chunk = _load_mmap_chunk(
        filepath=img_path,
        shape=raw_shape,
        dtype=npy_dtype,
    )
    img_dask = da.from_delayed(mmap_chunk, shape=raw_shape, dtype=npy_dtype)

    img_dask = img_dask.transpose(axes)

    return img_dask


def _assemble_dataset(
    img_dask: da.Array,
    img_shape: ImageShape,
    wavelengths: list,
    box_num: int,
    fname: str,
    hole_num: int | None = None,
    img_mask: NDArray | None = None,
    img_roi: NDArray | None = None,
    roi_classes: dict[str, str] | None = None,
    start_depth: float | None = None,
    end_depth: float | None = None,
) -> xr.Dataset:
    """Assembles xarray dataset from the given inputs.

    Args:
        img_dask (da.Array): Hyperspectral image as Dask array.
        img_shape (ImageShape): Shape of the hyperspectral image.
        wavelengths (list): List of wavelength values that correspond to bands.
        box_num (int): Integer id for corebox.
        fname (str): Filename without the suffix.
        hole_num (int | None, optional): Integer id for drillhole. Defaults to None.
        img_mask (NDArray | None, optional): Mask image as numpy array. Defaults to None.
        img_roi (NDArray | None, optional): ROI image as numpy array. Defaults to None.
        roi_classes (dict[str, str] | None, optional): ROI class names keyed by class ID. Defaults to None.
        start_depth (float | None, optional): Start depth of the corebox. Defaults to None.
        end_depth (float | None, optional): End depth of the corebox. Defaults to None.

    Returns:
        xr.Dataset: Xarray dataset that contains data from the single corebox.
    """
    # Add box dimension
    img4d = img_dask[np.newaxis, ...]  # shape: (1, line, sample, bands)

    coords = {
        "box": (("box",), np.array([box_num])),
        "line": np.arange(img_shape.lines),
        "sample": np.arange(img_shape.samples),
        "wl": np.array(wavelengths),
    }

    coords["fname"] = (("box",), np.array([fname]))

    if hole_num is not None:
        coords["hole"] = (("box",), np.array([hole_num]))

    if start_depth is not None:
        coords["start_depth"] = (("box",), np.array([start_depth]))

    if end_depth is not None:
        coords["end_depth"] = (("box",), np.array([end_depth]))

    ds = xr.Dataset(
        data_vars={"reflectance": (("box", "line", "sample", "wl"), img4d)},
        coords=coords,
    )
    if img_mask is not None:
        ds["mask"] = (("box", "line", "sample"), img_mask[np.newaxis, ...])

    if img_roi is not None:
        ds["roi"] = (("box", "line", "sample"), img_roi[np.newaxis, ...])
        if roi_classes is not None:
            ds.attrs["roi_classes"] = roi_classes

    return ds


def _read_roi(roi_path: str | Path, img_shape: ImageShape) -> NDArray:
    """Read an ROI raster and validate that it matches the hyperspectral image shape.

    Args:
        roi_path (str | Path): Path to the ROI image. Supported formats are PNG and
            ENVI .hdr plus paired binary image. Pixel value 0 means no ROI; every
            nonzero integer value is preserved as a class ID.
        img_shape (ImageShape): Shape of the hyperspectral image.

    Returns:
        NDArray: Integer ROI array with shape (lines, samples).

    Raises:
        ValueError: If the ROI image does not match the hyperspectral image shape.
    """
    roi_path = Path(roi_path)
    if roi_path.suffix.lower() == ".hdr":
        return _read_envi_roi(roi_path, img_shape)

    roi = np.array(Image.open(str(roi_path)))

    if roi.ndim == 3:
        roi = roi[..., 0]

    expected_shape = (img_shape.lines, img_shape.samples)
    if roi.shape != expected_shape:
        raise ValueError(
            f"ROI image shape {roi.shape} does not match image shape {expected_shape}."
        )

    if not np.issubdtype(roi.dtype, np.integer):
        roi = roi.astype(np.uint8)

    return roi


def _read_envi_roi(roi_hdr_path: str | Path, img_shape: ImageShape) -> NDArray:
    """Read a single-band ENVI ROI image and preserve integer class IDs."""
    roi_hdr_path = Path(roi_hdr_path)
    header = _read_hdr(roi_hdr_path)
    roi_shape = _parse_shape(header)

    if roi_shape.bands != 1:
        raise ValueError("ENVI ROI image must contain exactly one band.")

    expected_shape = (img_shape.lines, img_shape.samples)
    if (roi_shape.lines, roi_shape.samples) != expected_shape:
        raise ValueError(
            f"ROI image shape {(roi_shape.lines, roi_shape.samples)} does not match image shape {expected_shape}."
        )

    roi_img_path = _find_envi_image_path(roi_hdr_path)
    roi = np.memmap(
        filename=roi_img_path,
        dtype=_parse_dtype(header),
        mode="r",
        shape=roi_shape,
    )

    return np.asarray(roi[:, 0, :])


def _find_envi_image_path(hdr_path: Path) -> Path:
    """Find an ENVI binary image next to a header file."""
    for extension in (".img", ".dat", ""):
        candidate = hdr_path.with_suffix(extension)
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"ENVI image file not found for header: {hdr_path}.")


def _read_roi_metadata(roi_path: str | Path) -> dict[str, str] | None:
    """Read ROI class names from an ENVI Classification header."""
    roi_path = Path(roi_path)
    if roi_path.suffix.lower() != ".hdr":
        return None

    header = _read_hdr(roi_path)
    class_names = header.get("class names")
    if isinstance(class_names, list):
        return {str(class_id): name for class_id, name in enumerate(class_names)}

    return None


def _infer_mask_id(mask_img: NDArray) -> int:
    """Infers the integer that will be used as mask value.

    It is assumed that majority of the mask pixels represent the drill core.
    Therefore the majority value will be returned.

    Args:
        mask_img (NDArray): Mask image as numpy array.

    Returns:
        int: Mask value as integer.
    """
    values, counts = np.unique(mask_img, return_counts=True)
    return int(values[np.argmax(counts)])


def _check_depth(depth: list | tuple) -> None:
    if len(depth) != 2:
        raise ValueError("both start_depth and end_depth should be given.")
    if not all(isinstance(d, (int, float)) for d in depth):
        raise ValueError("Numeric values should be used for depths.")
    if depth[0] > depth[1]:
        raise ValueError("start_depth must be smaller than end_depth.")
    return None


def select_files(
    root: str | Path,
    incl_terms: str | list | None = None,
    excl_terms: str | list | None = None,
    file_extension: str = "hdr",
) -> list:
    """Helper function to filter list of filepaths.

    With this helper function it is possible to filter filepaths by giving the path to the
    root folder, and terms that the path should contain (incl_terms) or not contain (excl_terms).
    hdr is used as default file extension.
    Args:
        root (str | Path): Path to the root folder that contains all of the data.
        incl_terms (str | list | None, optional): Term(s) that should be within filepath. Defaults to None.
        excl_terms (str | list | None, optional): Term(s) that should not be within filepath. Defaults to None.
        file_extension (str, optional): Filetype. Defaults to "hdr".

    Returns:
        list: List that contains filtered filepaths in sorted order.
    """
    root = Path(root)

    incl_terms = [incl_terms] if isinstance(incl_terms, str) else incl_terms
    excl_terms = [excl_terms] if isinstance(excl_terms, str) else excl_terms

    paths = []
    for fp in root.rglob("*." + file_extension):
        fp_lower = fp.as_posix().lower()
        inc = tuple(t.lower() for t in (incl_terms or ()))
        exc = tuple(t.lower() for t in (excl_terms or ()))

        keep = True

        if inc and not all(term in fp_lower for term in inc):
            keep = False

        if exc and any(term in fp_lower for term in exc):
            keep = False
        if keep:
            paths.append(Path(fp))

    return sorted(paths)


def generate_input_csv(
    root: str | Path,
    output_path: str | Path | None = None,
    incl_terms: str | list | None = None,
    excl_terms: str | list | None = None,
) -> None:
    """Generates csv file that acts as template to input files that user can fill.

    Args:
        Args:
        root (str | Path): Path to the root folder that contains all of the data.
        output_path (str | Path | None, optional): Path to the output csv. Defaults to None, in which case csv will
                                                   be saved as input_files.csv to the root.
        incl_terms (str | list | None, optional): Term(s) that should be within filepath. Defaults to None.
        excl_terms (str | list | None, optional): Term(s) that should not be within filepath. Defaults to None.
    """

    hdr_paths = select_files(root, incl_terms=incl_terms, excl_terms=excl_terms)
    hdr_paths = [str(hdr_path) for hdr_path in hdr_paths]
    input_df = pd.DataFrame({"hdr_path": hdr_paths})

    input_df["hole_num"] = ""
    input_df["box_num"] = ""

    if output_path is None:
        output_path = Path(root) / "input_files.csv"

    input_df.to_csv(output_path, index=False)


def read_input_csv(csv_path: str | Path, sep: str = ",") -> Tuple:
    """Reads input csv as pandas dataframe and returns input data needed for file reading.

    If hole_nums are given, function conducts also checks to see that box_nums are correct.

    Args:
        csv_path (str | Path): Path to the input csv file.
        sep (str, optional): Separator used in .csv. Default is ','.

    Raises:
        ValueError: If required columns are missing.
        ValueError: If hole has duplicate corebox IDs.
        ValueError: If box_nums do not increase within single hole.

    Returns:
        Tuple: Tuple that contains hdr_paths, hole_nums, box_nums, mask_paths,
               roi_paths (None if paths are not defined).
    """
    input_df = pd.read_csv(csv_path, sep=sep)

    required_columns = ["hdr_path", "hole_num", "box_num"]
    columns = input_df.columns.to_list()
    missing_columns = [c for c in required_columns if c not in columns]
    if missing_columns:
        raise ValueError(f"Missing required column(s): {missing_columns}.")

    if len(input_df["box_num"]) != len(input_df["hdr_path"]):
        raise ValueError("Length of box_num doesn't match length of hdr_path")

    if len(input_df["hole_num"]) != len(input_df["hdr_path"]):
        raise ValueError("Length of hole_num doesn't match length of hdr_path")

    # Assume the user does not want to number the boxes
    no_numbering = (input_df["box_num"].isna().all()) or (
        input_df["hole_num"].isna().all()
    )

    if not no_numbering:
        core_box_dupes = input_df[
            input_df.duplicated(subset=["hole_num", "box_num"], keep=False)
        ]
        if len(core_box_dupes) > 0:
            raise ValueError("duplicate corebox id's in: ", core_box_dupes)

        violations = input_df.groupby("hole_num")["box_num"].diff().le(0)
        if violations.any():
            bad_rows = input_df[violations]
            raise ValueError(
                f"box_num is NOT strictly increasing within hole:\n{bad_rows}"
            )

    hdr_paths = input_df["hdr_path"].to_list()

    if "mask_path" in input_df.columns:
        if len(input_df["mask_path"]) != len(input_df["hdr_path"]):
            raise ValueError("Length of mask_path doesn't match length of hdr_path")

        mask_paths = input_df["mask_path"].to_list()
    else:
        mask_paths = None

    if "roi_path" in input_df.columns:
        roi_paths = input_df["roi_path"].to_list()
    else:
        roi_paths = None

    if no_numbering:
        hole_nums = None
        box_nums = None
    else:
        hole_nums = input_df["hole_num"].tolist()
        box_nums = input_df["box_num"].tolist()

    return hdr_paths, hole_nums, box_nums, mask_paths, roi_paths


def open_dataset(
    hdr_path: str | Path,
    box_num: int | object = _BOX_NUM_SENTINEL,
    hole_num: int | str | None = None,
    mask_path: str | Path | None = None,
    mask_id: int | None = None,
    roi_path: str | Path | None = None,
    start_depth: float | None = None,
    end_depth: float | None = None,
    box_ids_provided: bool | None = None,
    shallow_end: str = "top",
) -> xr.Dataset:
    """Open a corebox with the spatial axes as stored in the ENVI image.

    Args:
        hdr_path (str | Path): Path to the hdr file
        box_num (int, optional): Integer id for the corebox. Defaults to 1.
        hole_num (int | str | None, optional): Integer id or string alias for the drill hole. Defaults to None.
        mask_path (str | Path | None, optional): Path to the mask file. Defaults to None.
        mask_id (int | None, optional): Integer value used for masking. Defaults to None.
                                        If mask_path is None and mask_id is provided, will search for
                                        a .png file with matching name in the same directory as the hdr_path.
        roi_path (str | Path | None, optional): Path to the ROI image. Pixel value 0 means no ROI;
                       every nonzero integer value is preserved as a class ID.
        start_depth (float | None, optional): Start depth of the corebox. Defaults to None.
        end_depth (float | None, optional): End depth of the corebox. Defaults to None.
        box_ids_provided (bool | None, optional): Whether box IDs were supplied
            explicitly. Defaults to whether box_num was given.
        shallow_end (str, optional): Location of the shallow end, "top" or "bottom".
            Default "top" means the upper-left corner for a horizontal image
            and the upper-right corner for a vertical image. Orientation is
            applied only when using the core accessor.

    Raises:
        FileNotFoundError: If .img or .dat sidecar files are not found.

    Returns:
        xr.Dataset: Unpadded corebox in source orientation, with source dimensions
            in the per-box original_lines and original_samples coordinates.
            A boolean mask is included only when a mask is requested.
    """
    if shallow_end not in ("top", "bottom"):
        raise ValueError("shallow_end must be 'top' or 'bottom'")

    if start_depth is not None and end_depth is not None:
        _check_depth((start_depth, end_depth))

    if box_ids_provided is None:
        box_ids_provided = box_num is not _BOX_NUM_SENTINEL

    box_num = 1 if box_num is _BOX_NUM_SENTINEL else int(cast(int, box_num))

    hdr_path = Path(hdr_path)
    fname = hdr_path.stem
    header = _read_hdr(hdr_path)
    img_shape = _parse_shape(header)
    npy_dtype = _parse_dtype(header=header)

    img_path = None
    for extension in (".img", ".dat"):
        candidate = hdr_path.with_suffix(extension)
        if candidate.exists():
            img_path = candidate
            break

    if img_path is None:
        raise FileNotFoundError(f".img or .dat sidecar file not found for {hdr_path}")
    img_dask = _read_img(img_path, img_shape, npy_dtype, header.get("interleave", "bil"))

    wavelengths = [float(w) for w in header["wavelength"]]

    mask_path = mask_path or None
    mask_id = mask_id or (255 if mask_path is not None else None)

    if (mask_id is not None) and (mask_path is None):
        mask_path = hdr_path.with_suffix(".png")

    if mask_id is not None:
        try:
            mask = np.array(Image.open(str(mask_path)))

        except FileNotFoundError as err:
            raise FileNotFoundError(
                f"Mask file not found: {mask_path}. "
                f"You provided mask_id={mask_id}, so the mask file is required."
            ) from err

        expected_shape = (img_shape.lines, img_shape.samples)
        actual_shape = mask.shape[:2]
        if actual_shape != expected_shape:
            raise ValueError(
                "Mask dimensions do not match image dimensions for "
                f"hdr_path={hdr_path} and mask_path={mask_path}: "
                f"expected (lines, samples)={expected_shape}, got {actual_shape}."
            )

        mask = mask == mask_id

    else:
        mask = None

    aliases = _normalize_hole_aliases([hole_num])

    roi_path = _normalize_optional_path(roi_path)
    if roi_path is not None:
        try:
            roi = _read_roi(roi_path, img_shape)
            roi_classes = _read_roi_metadata(roi_path)

        except FileNotFoundError as err:
            raise FileNotFoundError(f"ROI file not found: {roi_path}.") from err

    else:
        roi = None
        roi_classes = None

    ds = _assemble_dataset(
        img_dask=img_dask,
        img_shape=img_shape,
        wavelengths=wavelengths,
        box_num=box_num,
        hole_num=aliases.hole_nums[0],
        fname=fname,
        img_mask=mask,
        img_roi=roi,
        roi_classes=roi_classes,
        start_depth=start_depth,
        end_depth=end_depth,
    )
    ds = _assign_hole_alias_attrs(ds, aliases)
    ds.attrs["box_ids_provided"] = bool(box_ids_provided)
    ds.attrs["shallow_end"] = shallow_end

    return ds.assign_coords(
        original_lines=("box", [img_shape.lines]),
        original_samples=("box", [img_shape.samples]),
    )


def open_mfdataset(
    file_paths: list[str | Path] | None = None,
    box_nums: list[int] | list[None] | None = None,
    hole_nums: list[int | str] | list[None] | None = None,
    mask_id: int | None = None,
    mask_paths: list[str | Path] | list[None] | None = None,
    roi_paths: list[str | Path] | list[None] | None = None,
    box_start_depths: list[float] | list[None] | None = None,
    box_end_depths: list[float] | list[None] | None = None,
    hole_depths: list[tuple[float, float]] | None = None,
    shallow_end: str = "top",
    size_mode: str = "pad",
) -> xr.Dataset:
    """Open multiple coreboxes as xarray dataset.

    Opens xarray dataset that is composed from multiple hyperspectral corebox images.
    Integer IDs or string aliases can be given to identify each corebox uniquely
    (e.g., hole=10 or hole="DDH1", box=3).

    Args:
        file_paths (list[str | Path] | None, optional): List of filepaths to ENVI .hdr files. Defaults to None.
        box_nums (list[int] | list[None] | None, optional): List of corresponding corebox ids. Defaults to None.
        hole_nums (list[int | str] | list[None] | None, optional): List of corresponding hole ids or aliases. Defaults to None.
        mask_id (int | None, optional): Integer value that is selected for masking. Defaults to None.
        mask_paths (list[str | Path] | list[None] | None, optional): List of corresponding mask paths. Defaults to None.
        roi_paths (list[str | Path] | list[None] | None, optional): List of corresponding ROI paths. Defaults to None.
        box_start_depths (list[float] | list[None] | None, optional): List of corresponding start depths for each corebox. Defaults to None.
        box_end_depths (list[float] | list[None] | None, optional): List of corresponding end depths for each corebox. Defaults to None.
        hole_depths (list[tuple[float, float]] | None, optional): List of corresponding hole depths. Defaults to None.
        shallow_end (str, optional): Shared "top" or "bottom" shallow-end location.
            Default "top" means upper left for horizontal images and upper right
            for vertical images. All images must have the same orientation.
        size_mode (str, optional): "pad" (default) fills trailing spatial indices
            to the largest image size with zeros; "crop" discards trailing
            indices to match the smallest image permanently. Padding placement
            is independent of shallow_end.
            Spatial axes stay as stored until the core accessor is used.

    Returns:
        xr.Dataset: Combined boxes in source orientation with per-box
            original_lines and original_samples coordinates. In pad mode,
            existing masks are padded with False. Boxes without supplied masks
            receive True for source pixels and False for padding. Crop mode
            retains supplied masks but does not generate missing ones.

    Raises:
        ValueError: Missing file_paths, invalid shallow_end or size_mode,
            mismatched input list lengths, or mixed source orientations.
    """
    if file_paths is None:
        raise ValueError("Filepaths not given")

    if hole_depths is not None:
        for depth in hole_depths:
            _check_depth(depth)

    if shallow_end not in ("top", "bottom"):
        raise ValueError("shallow_end must be 'top' or 'bottom'")
    if size_mode not in ("crop", "pad"):
        raise ValueError("size_mode must be 'crop' or 'pad'")

    none_list = [None] * len(file_paths)
    raw_hole_nums = none_list if hole_nums is None else list(hole_nums)
    aliases = _normalize_hole_aliases(raw_hole_nums)
    normalized_hole_nums = aliases.hole_nums
    box_ids_provided = box_nums is not None
    box_nums = list(range(1, len(file_paths) + 1)) if box_nums is None else box_nums
    mask_paths = none_list if mask_paths is None else mask_paths
    roi_paths = none_list if roi_paths is None else roi_paths
    start_depths = none_list if box_start_depths is None else box_start_depths
    end_depths = none_list if box_end_depths is None else box_end_depths

    datasets = []
    for file, box_num, hole_num, mask_path, roi_path, start_depth, end_depth in zip(
        file_paths,
        box_nums,
        normalized_hole_nums,
        mask_paths,
        roi_paths,
        start_depths,
        end_depths,
        strict=True,
    ):
        corebox_ds = open_dataset(
            file,
            box_num=box_num,
            hole_num=hole_num,
            mask_id=mask_id,
            mask_path=mask_path,
            roi_path=roi_path,
            start_depth=start_depth,
            end_depth=end_depth,
            box_ids_provided=box_ids_provided,
            shallow_end=shallow_end,
        )
        datasets.append(corebox_ds)

    orientations = {box.sizes["line"] > box.sizes["sample"] for box in datasets}
    if len(orientations) > 1:
        raise ValueError("All images must have the same orientation")
    if size_mode == "crop":
        min_lines = min(box.sizes["line"] for box in datasets)
        min_samples = min(box.sizes["sample"] for box in datasets)
        datasets = [
            box.isel(line=slice(0, min_lines), sample=slice(0, min_samples))
            for box in datasets
        ]
    else:
        max_lines = max(box.sizes["line"] for box in datasets)
        max_samples = max(box.sizes["sample"] for box in datasets)
        padded = []
        for box in datasets:
            line_padding = max_lines - box.sizes["line"]
            sample_padding = max_samples - box.sizes["sample"]
            if "mask" not in box:
                box = box.assign(
                    mask=xr.ones_like(box.reflectance.isel(wl=0, drop=True), dtype=bool)
                )
            box = box.pad(
                line=(0, line_padding),
                sample=(0, sample_padding),
                constant_values=0,
            )
            padded.append(
                box.assign_coords(
                    line=np.arange(max_lines), sample=np.arange(max_samples)
                )
            )
        datasets = padded

    ds = cast(xr.Dataset, xr.concat(datasets, dim="box", join="outer"))
    if "roi" in ds:
        ds["roi"] = ds["roi"].fillna(0).astype(np.uint8)
    ds = _assign_hole_alias_attrs(ds, aliases)
    ds.attrs["box_ids_provided"] = bool(box_ids_provided)
    ds.attrs["shallow_end"] = shallow_end

    if hole_depths is not None:
        if normalized_hole_nums == none_list:
            raise AttributeError("hole_num needs to be given with hole_depths")
        else:
            hnums = list(dict.fromkeys(normalized_hole_nums))
            hole_depth_dict = dict(zip(hnums, hole_depths, strict=True))
            ds.attrs["hole_depths"] = hole_depth_dict

    return ds


def open_dataset_from_csv(
    input_csv: str | Path,
    sep: str = ",",
    mask_id: int | None = None,
    shallow_end: str = "top",
    size_mode: str = "pad",
) -> xr.Dataset:
    """
    Opens xarray dataset that is composed from multiple hyperspectral corebox images.

    Args:
        input_csv (str | Path): Path to .csv file with required columns 'hdr_path', 'hole_num',
            'box_num' and optional columns 'mask_path' and 'roi_path'. If no mask paths are defined and a mask_id
            is set, will match each .hdr file to a .png file of the same name if able.
        sep (str, optional): Separator to use when reading .csv. Default is ','.
        mask_id (int | None, optional): Integer value that is selected for masking. Defaults to 255 for
            .hdr files that have corresponding mask paths set, otherwise None.
        shallow_end (str, optional): Shared shallow-end location. Default "top"
            means upper left for horizontal images and upper right for vertical images.
            Specify it here for the whole dataset, not as a CSV column.
        size_mode (str, optional): "pad" trailing indices with zeros (default)
            independently of shallow_end, or "crop" permanently to the smallest
            image. All images must have the same orientation.

    Returns:
        xr.Dataset: Combined boxes as returned by open_mfdataset, retaining
            original_lines and original_samples coordinates. In pad mode, masks
            exclude padding; missing masks include all source pixels. Spatial
            orientation remains unchanged until the core accessor is used.

    Raises:
        ValueError: A shallow_end CSV column, invalid loader options,
            or mixed source orientations.
    """
    if "shallow_end" in pd.read_csv(input_csv, sep=sep, nrows=0).columns:
        raise ValueError("shallow_end must be provided once for the whole dataset, not in the CSV")

    file_paths, hole_nums, box_nums, mask_paths, roi_paths = read_input_csv(
        input_csv, sep
    )

    if mask_paths is not None:
        mask_paths = [mask if mask != "" else None for mask in mask_paths]

    if roi_paths is not None:
        roi_paths = [roi if roi != "" else None for roi in roi_paths]

    return open_mfdataset(
        file_paths=file_paths,
        box_nums=box_nums,
        hole_nums=hole_nums,
        mask_id=mask_id,
        mask_paths=mask_paths,
        roi_paths=roi_paths,
        shallow_end=shallow_end,
        size_mode=size_mode,
    )
