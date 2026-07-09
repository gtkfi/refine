import os

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from dask.array.core import Array
from PIL import Image

from refine.io import (
    ImageShape,
    _check_depth,
    _get_trimmed_shape,
    _normalize_hole_aliases,
    _parse_bracets,
    _parse_dtype,
    _parse_shape,
    _read_hdr,
    _read_img,
    _read_roi,
    _read_roi_metadata,
    open_mfdataset,
    read_input_csv,
)


@pytest.fixture
def example_hdr_path():
    return os.path.join(os.path.dirname(__file__), 'data', 'example.hdr')


@pytest.fixture
def parsed_example_hdr(example_hdr_path):
    return _read_hdr(example_hdr_path)


@pytest.fixture
def real_hdr_path():
    return os.path.join(os.path.dirname(__file__), 'data', 'SOKLI-267_1_extracted_image.hdr')


def test_parse_row_with_no_braces():
    example_row_no_braces = "lines = 781"
    result = _parse_bracets(example_row_no_braces)
    assert len(result) == 1


def test_parse_row_with_left_brace():
    example_row_left_brace = "band names = {"
    result = _parse_bracets(example_row_left_brace)
    assert len(result) == 1


def test_parse_values_between_braces():
    example_row_both_braces = "{band 1,band 2,band 3,band 4,band 5,band 6,band 7,band 8,band 9}"
    result = _parse_bracets(example_row_both_braces)
    assert len(result) > 0


def test_parse_row_with_right_brace():
    example_row_right_brace = "}"
    result = _parse_bracets(example_row_right_brace)
    assert len(result) == 0


def test_read_hdr_parses_fields_correctly(parsed_example_hdr):
    result = parsed_example_hdr
    hdr_fields = set([
        "lines",
        "samples",
        "bands",
        "header offset",
        "file type",
        "data type",
        "interleave",
        "x start",
        "y start",
        "reflectance scale factor",
        "band names",
        "wavelength"
    ])

    assert set(result.keys()) == hdr_fields

    assert int(result["bands"]) == len(result["band names"]) == len(result["wavelength"])


def test_parse_dtype(parsed_example_hdr):
    assert _parse_dtype(parsed_example_hdr) == np.dtype(np.uint16)


def test_parse_shape(parsed_example_hdr):
    assert _parse_shape(parsed_example_hdr) == (500, 10, 100)


def test_read_img_results_in_array_of_correct_shape():
    hdr_path = os.path.join(os.path.dirname(__file__), 'data', 'SOKLI-267_1_extracted_image.hdr')
    img_path = os.path.join(os.path.dirname(__file__), 'data', 'SOKLI-267_1_extracted_image.img')
    hdr_dict = _read_hdr(hdr_path)
    img_shape = _parse_shape(hdr_dict)
    npy_dtype = _parse_dtype(hdr_dict)

    result = _read_img(img_path, img_shape, npy_dtype)

    assert type(result) == Array
    assert result.ndim == 3

    n_lines = int(hdr_dict["lines"])
    n_samples = int(hdr_dict["samples"])
    n_bands = int(hdr_dict["bands"])
    assert result.shape == (n_lines, n_samples, n_bands)


def test_get_trimmed_shape_returns_correct_shape(example_hdr_path, real_hdr_path):
    dummy_hdr_path = os.path.join(os.path.dirname(__file__), 'data', 'dummy.hdr')
    file_paths = [example_hdr_path, real_hdr_path, dummy_hdr_path]
    result = _get_trimmed_shape(file_paths)

    assert result == (500, 10, 75)

    result = _get_trimmed_shape([dummy_hdr_path])
    assert result == (600, 15, 75)


def test_check_depth_with_wrong_input_length_raises_error():
    with pytest.raises(ValueError):
        _check_depth([1, 2, 3])
    with pytest.raises(ValueError):
        _check_depth((1, 2, 3))


def test_check_depth_with_wrong_depth_order_raises_error():
    with pytest.raises(ValueError):
        _check_depth([10, 5])
    with pytest.raises(ValueError):
        _check_depth((10, 5))


def test_check_depth_with_wrong_input_type_raises_error():
    with pytest.raises(ValueError):
        _check_depth(["str1", "str2"])


def test_check_depth():
    result = _check_depth((0, 15))
    assert result is None


def test_normalize_hole_aliases_keeps_numeric_values():
    result = _normalize_hole_aliases([10, 10, 11])

    assert result.hole_nums == [10, 10, 11]
    assert result.num_to_name == {}


def test_normalize_hole_aliases_maps_names_to_numeric_ids():
    result = _normalize_hole_aliases(["DDH1", "DDH1", "DDH2"])

    assert result.hole_nums == [1, 1, 2]
    assert result.num_to_name == {1: "DDH1", 2: "DDH2"}


def test_normalize_hole_aliases_all_missing_is_allowed():
    result = _normalize_hole_aliases([None, np.nan, "   "])

    assert result.hole_nums == [None, None, None]
    assert result.num_to_name == {}


def test_normalize_hole_aliases_rejects_partial_missing_values():
    with pytest.raises(TypeError, match="fully specified"):
        _normalize_hole_aliases([1, None])

    with pytest.raises(TypeError, match="fully specified"):
        _normalize_hole_aliases(["DDH1", " "])


def test_normalize_hole_aliases_rejects_mixed_non_missing_types():
    with pytest.raises(TypeError, match="homogeneous"):
        _normalize_hole_aliases([1, "DDH1"])


def test_read_input_csv_keeps_hole_aliases(tmp_path):
    csv_path = tmp_path / "input.csv"
    pd.DataFrame(
        {
            "hdr_path": ["first.hdr", "second.hdr", "third.hdr"],
            "hole_num": ["DDH1", "DDH1", "DDH2"],
            "box_num": [1, 2, 1],
        }
    ).to_csv(csv_path, index=False)

    hdr_paths, hole_nums, box_nums, mask_paths, roi_paths = read_input_csv(csv_path)

    assert hdr_paths == ["first.hdr", "second.hdr", "third.hdr"]
    assert hole_nums == ["DDH1", "DDH1", "DDH2"]
    assert box_nums == [1, 2, 1]
    assert mask_paths is None
    assert roi_paths is None


def test_open_mfdataset_sets_box_ids_provided_when_box_nums_given(monkeypatch):
    def fake_trimmed_shape(file_paths):
        return ImageShape(lines=1, bands=1, samples=1)

    def fake_open_dataset(
        hdr_path,
        box_num,
        hole_num,
        mask_path,
        roi_path,
        mask_id,
        start_depth,
        end_depth,
        box_ids_provided,
    ):
        _ = (hdr_path, mask_path, roi_path, mask_id, start_depth, end_depth)
        return xr.Dataset(
            data_vars={
                "reflectance": (
                    ("box", "line", "sample", "wl"),
                    np.zeros((1, 1, 1, 1), dtype=np.float32),
                )
            },
            coords={
                "box": [box_num],
                "line": [0],
                "sample": [0],
                "wl": [1.0],
                "hole": ("box", [hole_num]),
            },
            attrs={"box_ids_provided": box_ids_provided},
        )

    monkeypatch.setattr("refine.io._get_trimmed_shape", fake_trimmed_shape)
    monkeypatch.setattr("refine.io.open_dataset", fake_open_dataset)

    ds = open_mfdataset(
        file_paths=["a.hdr", "b.hdr"],
        hole_nums=[1, 1],
        box_nums=[10, 11],
    )

    assert ds.attrs["box_ids_provided"] is True


def test_open_mfdataset_sets_box_ids_provided_false_when_box_nums_default(monkeypatch):
    def fake_trimmed_shape(file_paths):
        return ImageShape(lines=1, bands=1, samples=1)

    def fake_open_dataset(
        hdr_path,
        box_num,
        hole_num,
        mask_path,
        roi_path,
        mask_id,
        start_depth,
        end_depth,
        box_ids_provided,
    ):
        _ = (hdr_path, mask_path, roi_path, mask_id, start_depth, end_depth)
        return xr.Dataset(
            data_vars={
                "reflectance": (
                    ("box", "line", "sample", "wl"),
                    np.zeros((1, 1, 1, 1), dtype=np.float32),
                )
            },
            coords={
                "box": [box_num],
                "line": [0],
                "sample": [0],
                "wl": [1.0],
                "hole": ("box", [hole_num]),
            },
            attrs={"box_ids_provided": box_ids_provided},
        )

    monkeypatch.setattr("refine.io._get_trimmed_shape", fake_trimmed_shape)
    monkeypatch.setattr("refine.io.open_dataset", fake_open_dataset)

    ds = open_mfdataset(
        file_paths=["a.hdr", "b.hdr"],
        hole_nums=[1, 1],
    )

    assert ds.attrs["box_ids_provided"] is False


def test_open_mfdataset_fills_missing_roi_with_zero_and_keeps_uint8(monkeypatch):
    def fake_trimmed_shape(file_paths):
        return ImageShape(lines=2, bands=1, samples=2)

    def fake_open_dataset(
        hdr_path,
        box_num,
        hole_num,
        mask_path,
        roi_path,
        mask_id,
        start_depth,
        end_depth,
        box_ids_provided,
    ):
        _ = (
            hdr_path,
            hole_num,
            mask_path,
            mask_id,
            start_depth,
            end_depth,
            box_ids_provided,
        )

        reflectance = np.zeros((1, 2, 2, 1), dtype=np.float32)
        ds = xr.Dataset(
            data_vars={
                "reflectance": (("box", "line", "sample", "wl"), reflectance),
            },
            coords={
                "box": [box_num],
                "line": [0, 1],
                "sample": [0, 1],
                "wl": [1.0],
            },
        )

        if roi_path is not None:
            roi = np.array([[0, 1], [2, 0]], dtype=np.uint8)
            ds["roi"] = (("box", "line", "sample"), roi[np.newaxis, ...])

        return ds

    monkeypatch.setattr("refine.io._get_trimmed_shape", fake_trimmed_shape)
    monkeypatch.setattr("refine.io.open_dataset", fake_open_dataset)

    ds = open_mfdataset(
        file_paths=["a.hdr", "b.hdr"],
        box_nums=[1, 2],
        hole_nums=[1, 1],
        roi_paths=["a_roi.hdr", None],
    )

    assert "roi" in ds
    assert ds["roi"].dtype == np.uint8
    np.testing.assert_array_equal(ds["roi"].isel(box=0).values, np.array([[0, 1], [2, 0]], dtype=np.uint8))
    np.testing.assert_array_equal(ds["roi"].isel(box=1).values, np.zeros((2, 2), dtype=np.uint8))


def test_read_roi_preserves_png_class_values(tmp_path):
    roi = np.array([[0, 1, 2], [3, 0, 255]], dtype=np.uint8)
    roi_path = tmp_path / "roi.png"
    Image.fromarray(roi).save(roi_path)

    result = _read_roi(roi_path, ImageShape(lines=2, bands=1, samples=3))

    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, roi)


def test_read_roi_with_wrong_shape_raises_error(tmp_path):
    roi = np.zeros((2, 3), dtype=np.uint8)
    roi_path = tmp_path / "roi.png"
    Image.fromarray(roi).save(roi_path)

    with pytest.raises(ValueError):
        _read_roi(roi_path, ImageShape(lines=3, bands=1, samples=2))


def test_read_roi_reads_envi_classification_values(tmp_path):
    roi = np.array([[[0, 1, 2]], [[3, 0, 255]]], dtype=np.uint8)
    roi_hdr_path = tmp_path / "roi.hdr"
    roi_img_path = tmp_path / "roi.img"
    roi.tofile(roi_img_path)
    roi_hdr_path.write_text(
        "\n".join(
            [
                "ENVI",
                "samples = 3",
                "lines = 2",
                "bands = 1",
                "data type = 1",
                "interleave = bsq",
                "file type = ENVI Classification",
                "header offset = 0",
                "byte order = 0",
                "classes = 3",
                "class names = {",
                " Unclassified, ROI #2, ROI #1}",
            ]
        )
    )

    result = _read_roi(roi_hdr_path, ImageShape(lines=2, bands=10, samples=3))

    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, roi[:, 0, :])


def test_read_roi_metadata_reads_envi_class_names(tmp_path):
    roi_hdr_path = tmp_path / "roi.hdr"
    roi_hdr_path.write_text(
        "\n".join(
            [
                "ENVI",
                "samples = 3",
                "lines = 2",
                "bands = 1",
                "data type = 1",
                "interleave = bsq",
                "file type = ENVI Classification",
                "header offset = 0",
                "byte order = 0",
                "classes = 3",
                "class names = {",
                " Unclassified, ROI #2, ROI #1}",
            ]
        )
    )

    roi_classes = _read_roi_metadata(roi_hdr_path)

    assert roi_classes == {"0": "Unclassified", "1": "ROI #2", "2": "ROI #1"}
