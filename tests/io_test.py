import numpy as np
import os
import pytest

from dask.array.core import Array

from refine.io import (
    _parse_bracets,
    _read_hdr,
    _parse_dtype,
    _parse_shape,
    _read_img,
    _get_trimmed_shape,
    _check_depth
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
