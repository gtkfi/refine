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
    _normalize_hole_aliases,
    _parse_bracets,
    _parse_dtype,
    _parse_shape,
    _read_hdr,
    _read_img,
    _read_roi,
    _read_roi_metadata,
    open_dataset,
    open_dataset_from_csv,
    open_mfdataset,
    read_input_csv,
)


@pytest.fixture
def example_hdr_path():
    return os.path.join(os.path.dirname(__file__), 'data', 'example.hdr')


@pytest.fixture
def parsed_example_hdr(example_hdr_path):
    return _read_hdr(example_hdr_path)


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

    assert isinstance(result, Array)
    assert result.ndim == 3

    n_lines = int(hdr_dict["lines"])
    n_samples = int(hdr_dict["samples"])
    n_bands = int(hdr_dict["bands"])
    assert result.shape == (n_lines, n_samples, n_bands)


@pytest.mark.parametrize(
    ("interleave", "axes"),
    [("bsq", (2, 0, 1)), ("bil", (0, 2, 1)), ("bip", (0, 1, 2))],
)
def test_open_dataset_respects_interleave(tmp_path, interleave, axes):
    image = np.arange(1, 19, dtype=np.uint16).reshape(3, 2, 3)
    hdr_path = tmp_path / "cube.hdr"
    hdr_path.write_text(
        "\n".join(
            [
                "ENVI",
                "samples = 2",
                "lines = 3",
                "bands = 3",
                "data type = 12",
                f"interleave = {interleave}",
                "byte order = 0",
                "wavelength = {500, 600, 700}",
            ]
        )
    )
    image.transpose(axes).tofile(hdr_path.with_suffix(".dat"))

    result = open_dataset(hdr_path)

    np.testing.assert_array_equal(result.reflectance.values[0], image)


def test_open_dataset_can_keep_original_horizontal_axes(tmp_path):
    image = np.arange(1, 13, dtype=np.uint16).reshape(2, 3, 2)
    hdr_path = tmp_path / "wide.hdr"
    hdr_path.write_text(
        "\n".join(
            [
                "ENVI",
                "samples = 3",
                "lines = 2",
                "bands = 2",
                "data type = 12",
                "interleave = bsq",
                "wavelength = {500, 600}",
            ]
        )
    )
    image.transpose(2, 0, 1).tofile(hdr_path.with_suffix(".dat"))

    raw = open_dataset(hdr_path)
    np.testing.assert_array_equal(raw.reflectance.values[0], image)
    assert raw.sizes["line"] == 2
    assert raw.sizes["sample"] == 3
    assert "correct_origin" not in raw.attrs

    oriented = raw.core.orient_ds()
    np.testing.assert_array_equal(oriented.reflectance.values[0], image.transpose(1, 0, 2))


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
        shallow_end,
    ):
        _ = (hdr_path, mask_path, roi_path, mask_id, start_depth, end_depth, shallow_end)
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

    monkeypatch.setattr("refine.io.open_dataset", fake_open_dataset)

    ds = open_mfdataset(
        file_paths=["a.hdr", "b.hdr"],
        hole_nums=[1, 1],
        box_nums=[10, 11],
    )

    assert ds.attrs["box_ids_provided"] is True


def test_open_mfdataset_sets_box_ids_provided_false_when_box_nums_default(monkeypatch):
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
        shallow_end,
    ):
        _ = (hdr_path, mask_path, roi_path, mask_id, start_depth, end_depth, shallow_end)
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

    monkeypatch.setattr("refine.io.open_dataset", fake_open_dataset)

    ds = open_mfdataset(
        file_paths=["a.hdr", "b.hdr"],
        hole_nums=[1, 1],
    )

    assert ds.attrs["box_ids_provided"] is False


def test_open_mfdataset_fills_missing_roi_with_zero_and_keeps_uint8(monkeypatch):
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
        shallow_end,
    ):
        _ = (
            hdr_path,
            hole_num,
            mask_path,
            mask_id,
            start_depth,
            end_depth,
            box_ids_provided,
            shallow_end,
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


def _write_test_box(tmp_path, name, image, wavelength=550):
    hdr_path = tmp_path / f"{name}.hdr"
    hdr_path.write_text(
        "\n".join(
            [
                "ENVI",
                f"samples = {image.shape[1]}",
                f"lines = {image.shape[0]}",
                "bands = 1",
                "data type = 1",
                f"wavelength = {{{wavelength}}}",
            ]
        )
    )
    image[:, None, :].astype(np.uint8).tofile(hdr_path.with_suffix(".img"))
    return hdr_path


def test_readers_preserve_raw_boxes_and_orient_on_demand(tmp_path):
    expected = np.arange(1, 9, dtype=np.uint8).reshape(4, 2)
    images = [
        np.fliplr(expected),
        np.fliplr(expected),
        np.fliplr(np.vstack([expected, [9, 10]])),
        np.pad(np.fliplr(expected), ((0, 1), (0, 1))),
    ]
    paths = [
        _write_test_box(tmp_path, str(index), image)
        for index, image in enumerate(images)
    ]

    mask_path = tmp_path / "mask.png"
    roi_path = tmp_path / "roi.png"
    Image.fromarray(np.where(images[0] > 4, 255, 0).astype(np.uint8)).save(mask_path)
    Image.fromarray(images[0]).save(roi_path)
    single = open_dataset(paths[0], mask_path=mask_path, roi_path=roi_path)
    np.testing.assert_array_equal(single.reflectance.values[0, :, :, 0], images[0])
    oriented_single = single.core.orient_ds()
    np.testing.assert_array_equal(
        oriented_single.reflectance.values[0, :, :, 0], expected
    )
    np.testing.assert_array_equal(oriented_single.mask.values[0], expected > 4)
    np.testing.assert_array_equal(oriented_single.roi.values[0], expected)

    combined = open_mfdataset(file_paths=paths, size_mode="crop")
    assert "correct_origin" not in combined.attrs
    assert "shallow_end" not in combined.coords
    assert combined.attrs["shallow_end"] == "top"
    assert combined.sizes["line"] == 4
    assert combined.sizes["sample"] == 2
    assert "raw_lines" not in combined.coords
    assert "raw_samples" not in combined.coords
    combined_oriented = combined.core.orient_ds()
    for index in range(4):
        np.testing.assert_array_equal(
            combined_oriented.reflectance.values[index, :, :, 0], expected
        )
    assert combined_oriented.attrs["correct_origin"] is True

    padded = open_mfdataset(file_paths=paths, size_mode="pad")
    assert padded.sizes["line"] == 5
    assert padded.sizes["sample"] == 3
    np.testing.assert_array_equal(padded.reflectance.values[0, :4, :2, 0], images[0])
    assert not padded.reflectance.values[0, 4, :, 0].any()
    assert not padded.reflectance.values[0, :, 2, 0].any()
    np.testing.assert_array_equal(
        padded.core.orient_ds().reflectance.values[0, :4, 1:, 0], expected
    )
    np.testing.assert_array_equal(padded.original_lines, [4, 4, 5, 5])
    np.testing.assert_array_equal(padded.original_samples, [2, 2, 2, 3])
    assert padded.mask.dtype == bool
    assert not padded.mask.values[0, 4, :].any()
    assert not padded.mask.values[0, :, 2].any()
    np.testing.assert_array_equal(open_mfdataset(paths).reflectance, padded.reflectance)

    broadcast = open_mfdataset(file_paths=[paths[1]], shallow_end="bottom")
    assert broadcast.attrs["shallow_end"] == "bottom"
    np.testing.assert_array_equal(
        broadcast.core.orient_ds().reflectance.values[0, :, :, 0],
        np.flipud(np.fliplr(expected)),
    )

    csv_path = tmp_path / "boxes.csv"
    pd.DataFrame(
        {"hdr_path": paths, "hole_num": [1] * 4, "box_num": range(1, 5)}
    ).to_csv(csv_path, index=False)
    from_csv = open_dataset_from_csv(csv_path, size_mode="crop")
    assert from_csv.attrs["shallow_end"] == "top"
    np.testing.assert_array_equal(
        from_csv.reflectance.values, combined.reflectance.values
    )
    np.testing.assert_array_equal(
        from_csv.core.orient_ds().reflectance.values,
        combined_oriented.reflectance.values,
    )
    from_csv_padded = open_dataset_from_csv(csv_path)
    np.testing.assert_array_equal(
        from_csv_padded.reflectance.values, padded.reflectance.values
    )


def test_open_mfdataset_sizes_horizontal_images(tmp_path):
    first = np.arange(1, 9, dtype=np.uint8).reshape(2, 4)
    second = np.pad(first, ((0, 1), (0, 1)))
    paths = [
        _write_test_box(tmp_path, str(index), image)
        for index, image in enumerate((first, second))
    ]

    cropped = open_mfdataset(paths, size_mode="crop")
    np.testing.assert_array_equal(cropped.reflectance.values[0, :, :, 0], first)
    np.testing.assert_array_equal(cropped.reflectance.values[1, :, :, 0], first)
    assert cropped.core.orient_ds().sizes["line"] == 4

    padded = open_mfdataset(paths, size_mode="pad")
    np.testing.assert_array_equal(padded.reflectance.values[1, :, :, 0], second)
    assert padded.sizes["line"] == 3
    assert padded.sizes["sample"] == 5


@pytest.mark.parametrize(
    ("shape", "shallow_end"),
    [((4, 2), "top"), ((4, 2), "bottom"), ((2, 4), "top"), ((2, 4), "bottom")],
)
def test_pad_uses_trailing_edges(tmp_path, shape, shallow_end):
    image = np.arange(1, 1 + np.prod(shape), dtype=np.uint8).reshape(shape)
    larger = np.ones((shape[0] + 1, shape[1] + 1), dtype=np.uint8)
    paths = [
        _write_test_box(tmp_path, "small", image),
        _write_test_box(tmp_path, "large", larger),
    ]

    padded = open_mfdataset(paths, shallow_end=shallow_end)
    expected = np.pad(image, ((0, 1), (0, 1)))

    np.testing.assert_array_equal(padded.reflectance.values[0, :, :, 0], expected)
    np.testing.assert_array_equal(
        padded.mask.values[0], np.pad(np.ones(shape, bool), ((0, 1), (0, 1)))
    )


@pytest.mark.parametrize("size_mode", ["crop", "pad"])
def test_open_mfdataset_preserves_missing_wavelengths(tmp_path, size_mode):
    first = _write_test_box(tmp_path, "first", np.ones((3, 2), dtype=np.uint8), 550)
    second = _write_test_box(tmp_path, "second", np.ones((4, 3), dtype=np.uint8), 650)

    result = open_mfdataset([first, second], size_mode=size_mode)

    assert np.isnan(result.reflectance.sel(wl=650).isel(box=0).values).all()
    assert np.isnan(result.reflectance.sel(wl=550).isel(box=1).values).all()


def test_shallow_end_validation(tmp_path):
    path = _write_test_box(tmp_path, "box", np.ones((3, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="shallow_end"):
        open_dataset(path, shallow_end="left")
    with pytest.raises(ValueError, match="shallow_end"):
        open_dataset(path, shallow_end=["top"])
    with pytest.raises(ValueError, match="shallow_end"):
        open_mfdataset(file_paths=[path], shallow_end=["top"])
    with pytest.raises(ValueError, match="shallow_end"):
        open_mfdataset(file_paths=[path], shallow_end="left")
    with pytest.raises(ValueError, match="size_mode"):
        open_mfdataset(file_paths=[path], size_mode="resize")
    csv_path = tmp_path / "boxes.csv"
    pd.DataFrame({"hdr_path": [path], "shallow_end": ["bottom"]}).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="shallow_end"):
        open_dataset_from_csv(csv_path)


def test_open_mfdataset_rejects_mixed_orientations(tmp_path):
    vertical = _write_test_box(tmp_path, "vertical", np.ones((4, 2), dtype=np.uint8))
    horizontal = _write_test_box(tmp_path, "horizontal", np.ones((2, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="orientation"):
        open_mfdataset([vertical, horizontal])
