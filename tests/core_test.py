import math

import numpy as np
import pytest
import xarray as xr

from refine.accessors.core import (
    _compute_depth_mask_px,
    _compute_depth_mask_real,
    _compute_horizontal_distance,
    _detect_core_slot,
    _label_core_slot,
    _separate_mask,
)


@pytest.mark.parametrize(
    "image, shallow_end",
    [
        (lambda data: np.fliplr(data), "top"),
        (lambda data: np.flipud(data), "bottom"),
        (lambda data: data.T, "top"),
        (lambda data: np.flipud(np.fliplr(data.T)), "bottom"),
    ],
)
def test_orient_ds_preserves_pixel_and_depth_order(image, shallow_end):
    expected = np.arange(8).reshape(4, 2)
    slots = np.tile([1, 2], (4, 1)).astype(np.uint8)
    source = image(expected)
    ds = xr.Dataset(
        {
            "reflectance": (("box", "line", "sample"), source[None]),
            "core_slot_mask": (("box", "line", "sample"), image(slots)[None]),
        },
        coords={
            "box": [1],
            "line": range(source.shape[0]),
            "sample": range(source.shape[1]),
        },
    )

    oriented = ds.core.orient_ds(shallow_end=shallow_end)

    np.testing.assert_array_equal(oriented.reflectance.values[0], expected)
    np.testing.assert_array_equal(oriented.core_slot_mask.values[0], slots)
    np.testing.assert_array_equal(
        oriented.core.compute_px_depth_mask().depth_mask_px.values[0],
        np.array([[1, 5], [2, 6], [3, 7], [4, 8]]),
    )
    np.testing.assert_array_equal(
        oriented.core.orient_ds().reflectance.values[0], expected
    )
    assert oriented.attrs["correct_origin"] is True
    assert "correct_origin" not in ds.attrs


@pytest.mark.parametrize("precomputed_width", [False, True])
@pytest.mark.parametrize("chunked", [False, True])
def test_dilate_mask_scales_per_box_and_preserves_data(precomputed_width, chunked):
    widths = [2, 4]
    masks = np.zeros((2, 7, 9), dtype=bool)
    expected = np.zeros_like(masks)
    rows, cols = np.indices(masks.shape[1:])
    for box, width in enumerate(widths):
        masks[box, 2:5, 3:3 + width] = True
        row_distance = np.maximum(np.maximum(2 - rows, rows - 4), 0)
        col_distance = np.maximum(np.maximum(3 - cols, cols - (2 + width)), 0)
        expected[box] = row_distance**2 + col_distance**2 <= (width * 0.5)**2
    ds = xr.Dataset(
        {
            "mask": (("box", "line", "sample"), masks),
            "reflectance": (
                ("box", "line", "sample", "wl"),
                np.arange(masks.size * 2).reshape(*masks.shape, 2),
            ),
        },
        coords={
            "box": [8, 3],
            "hole": ("box", ["a", "b"]),
            "line": range(7),
            "sample": range(9),
            "wl": [800, 900],
        },
        attrs={"correct_origin": True},
    )
    if precomputed_width:
        ds["core_width_px"] = ("box", widths)
    if chunked:
        ds = ds.chunk({"box": 1})
    original = ds.copy(deep=True)

    result = ds.copy().core.dilate_mask(width_factor=0.5)

    assert result.mask.chunks is not None
    assert result.mask.dtype == np.bool_
    np.testing.assert_array_equal(result.mask.compute().values, expected)
    np.testing.assert_array_equal(result.core_width_px.compute().values, widths)
    xr.testing.assert_identical(result.reflectance, original.reflectance)
    xr.testing.assert_identical(result.coords.to_dataset(), original.coords.to_dataset())
    xr.testing.assert_identical(ds, original)
    assert result.attrs == original.attrs


@pytest.mark.parametrize("pixel", [(0, 0), (3, 1)])
def test_dilate_mask_orients_input_and_clips_at_image_boundary(pixel):
    mask = np.zeros((7, 5), dtype=bool)
    mask[pixel] = True
    rows, cols = np.indices(mask.shape)
    expected = (rows - pixel[0])**2 + (cols - pixel[1])**2 <= 1
    reflectance = np.arange(mask.size).reshape(mask.shape)
    ds = xr.Dataset(
        {
            "mask": (("box", "line", "sample"), np.fliplr(mask)[None]),
            "reflectance": (
                ("box", "line", "sample"), np.fliplr(reflectance)[None],
            ),
            "core_width_px": ("box", [10]),
        },
        coords={"box": [8], "line": range(7), "sample": range(5)},
    )

    result = ds.core.dilate_mask()

    np.testing.assert_array_equal(result.mask.compute().values[0], expected)
    np.testing.assert_array_equal(result.reflectance.compute().values[0], reflectance)
    np.testing.assert_array_equal(ds.mask.values[0], np.fliplr(mask))
    assert result.attrs["correct_origin"] is True


@pytest.mark.parametrize(
    "mask, width_factor",
    [
        (np.zeros((7, 5), dtype=bool), 0.1),
        (np.ones((7, 5), dtype=bool), 0.1),
        (np.eye(7, 5, dtype=bool), 0),
    ],
)
def test_dilate_mask_preserves_empty_full_and_zero_radius_masks(mask, width_factor):
    ds = xr.Dataset(
        {
            "mask": (("box", "line", "sample"), mask[None]),
            "core_width_px": ("box", [10]),
        },
        coords={"box": [8], "line": range(7), "sample": range(5)},
        attrs={"correct_origin": True},
    )

    result = ds.core.dilate_mask(width_factor=width_factor)

    np.testing.assert_array_equal(result.mask.compute().values[0], mask)


@pytest.mark.parametrize("width_factor", [-0.1, np.nan, np.inf, -np.inf])
def test_dilate_mask_rejects_invalid_width_factor(width_factor):
    ds = xr.Dataset(attrs={"correct_origin": True})

    with pytest.raises(ValueError, match="finite and non-negative"):
        ds.core.dilate_mask(width_factor=width_factor)


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize(
    "edges", [None, ("top",), ("left", "right"), ("bottom", "right")]
)
def test_remove_border_regions_removes_whole_components(edges, chunked):
    masks = np.zeros((2, 9, 9), dtype=bool)
    regions = {
        "top": (slice(0, 3), 1),
        "bottom": (slice(6, 9), 7),
        "left": (4, slice(0, 3)),
        "right": (4, slice(6, 9)),
    }
    for region in regions.values():
        masks[0][region] = True
    masks[0, 3:6, 4] = True
    masks[1, 0:3, 7] = True
    masks[1, 4, 4] = True
    expected = masks.copy()
    selected_edges = tuple(regions) if edges is None else edges
    for edge in selected_edges:
        expected[0][regions[edge]] = False
    if "top" in selected_edges:
        expected[1, 0:3, 7] = False
    ds = xr.Dataset(
        {
            "mask": (("box", "line", "sample"), masks),
            "reflectance": (
                ("box", "line", "sample", "wl"),
                np.arange(masks.size * 2).reshape(*masks.shape, 2),
            ),
        },
        coords={
            "box": [8, 3],
            "hole": ("box", ["a", "b"]),
            "line": range(9),
            "sample": range(9),
            "wl": [800, 900],
        },
        attrs={"correct_origin": True},
    )
    if chunked:
        ds = ds.chunk({"box": 1})
    original = ds.copy(deep=True)
    working = ds.copy()

    result = (
        working.core.remove_border_regions()
        if edges is None
        else working.core.remove_border_regions(edges=edges)
    )

    assert result is working
    assert result.mask.chunks is not None
    assert result.mask.dtype == np.bool_
    assert "core_width_px" not in result
    np.testing.assert_array_equal(result.mask.compute().values, expected)
    xr.testing.assert_identical(result.reflectance, original.reflectance)
    xr.testing.assert_identical(result.coords.to_dataset(), original.coords.to_dataset())
    xr.testing.assert_identical(ds, original)
    assert result.attrs == original.attrs


@pytest.mark.parametrize("connectivity", [None, 1, 2])
def test_remove_border_regions_respects_diagonal_connectivity(connectivity):
    mask = np.eye(5, dtype=bool)
    expected = mask.copy()
    if connectivity == 2:
        expected[:] = False
    else:
        expected[0, 0] = False
    ds = xr.Dataset(
        {"mask": (("box", "line", "sample"), mask[None])},
        attrs={"correct_origin": True},
    )
    result = (
        ds.core.remove_border_regions(edges=("top",))
        if connectivity is None
        else ds.core.remove_border_regions(edges=("top",), connectivity=connectivity)
    )

    np.testing.assert_array_equal(result.mask.compute().values[0], expected)


@pytest.mark.parametrize("foreground", [False, True])
def test_remove_border_regions_handles_empty_and_full_masks(foreground):
    ds = xr.Dataset(
        {"mask": (("box", "line", "sample"), np.full((1, 5, 5), foreground))},
        attrs={"correct_origin": True},
    )

    result = ds.core.remove_border_regions()

    assert not result.mask.compute().values.any()


def test_remove_border_regions_uses_edges_after_orientation():
    mask = np.zeros((9, 5), dtype=bool)
    mask[2:5, -1] = True
    mask[5:7, 0] = True
    mask[3:5, 2] = True
    expected = mask.copy()
    expected[:, -1] = False
    ds = xr.Dataset(
        {"mask": (("box", "line", "sample"), np.fliplr(mask)[None])},
        coords={"box": [8], "line": range(9), "sample": range(5)},
    )

    result = ds.core.remove_border_regions(edges=("right",))

    np.testing.assert_array_equal(result.mask.compute().values[0], expected)
    np.testing.assert_array_equal(ds.mask.values[0], np.fliplr(mask))
    assert result.attrs["correct_origin"] is True


@pytest.mark.parametrize("edges", [(), ("unknown",), ("top", "unknown"), "top"])
def test_remove_border_regions_rejects_invalid_edges(edges):
    ds = xr.Dataset(attrs={"correct_origin": True})

    with pytest.raises(ValueError, match="edges"):
        ds.core.remove_border_regions(edges=edges)


@pytest.mark.parametrize("connectivity", [0, 3, 1.5, True, np.nan])
def test_remove_border_regions_rejects_invalid_connectivity(connectivity):
    ds = xr.Dataset(attrs={"correct_origin": True})

    with pytest.raises(ValueError, match="connectivity"):
        ds.core.remove_border_regions(connectivity=connectivity)


def generate_mask(
        core_width=5,
        core_height=15,
        gap=3,
        n_cores=3,
        n_fractures=10
    ):
    """
    Generate a mask for testing.
    """
    if core_width <= 1:
        core_width = 2

    if gap >= core_width:
        gap = core_width - 1

    height = 3 * core_height + 2 * gap
    width = n_cores * core_width + (n_cores + 1) * gap

    mask = np.zeros((height, width), dtype=bool)

    for i in range(n_cores):
        x_start = gap + i * (core_width + gap)
        y_start = gap
        mask[y_start:height - gap, x_start:x_start + core_width] = True

    # Include some fractures
    rng = np.random.default_rng(seed=42)
    fracture_width = gap + 1

    for _ in range(n_fractures):
        # Pick a random row within the core region (not in the gap)
        row = rng.integers(gap, height - gap)

        # Pick a random core
        core_idx = rng.integers(0, n_cores)
        x_start = gap + core_idx * (core_width + gap)

        # Pick a random start close to the selected core
        col_start = x_start - gap + rng.integers(0, core_width + gap + 1)
        col_start = np.clip(col_start, 0, width - fracture_width)


        col_start = x_start + rng.integers(0, core_width - (fracture_width - 1))
        mask[row, col_start:col_start + fracture_width] = False

    return mask


# Dummy masks with expected core width
dummy_masks_1 = [
    (generate_mask(n_cores=10, core_width=5), 5),
    (generate_mask(n_cores=10, core_width=2), 1),
    (generate_mask(n_cores=10, core_width=10, n_fractures=100), 10),
]


# Dummy masks with threshold and expected number of cores
dummy_masks_2 = [
    (generate_mask(n_cores=3, core_width=5), 2.5, 3),
    (generate_mask(n_cores=5, core_width=5), 2.5, 5),
    (generate_mask(n_cores=5, core_width=5, n_fractures=100), 2.5, 5)
]


@pytest.fixture
def dummy_mask():
    return generate_mask()


def test_compute_horizontal_distance_values_not_too_large(dummy_mask):
    result = _compute_horizontal_distance(dummy_mask)
    assert np.any(result > 0)

    core_width = 5
    assert np.all(result <= math.ceil(core_width / 2.0))


@pytest.mark.parametrize("mask, expected_core_width", dummy_masks_1)
def test_compute_core_width_result_not_too_large(mask, expected_core_width):
    result = _compute_horizontal_distance(mask)
    assert np.any(result > 0)

    assert np.all(result <= math.ceil(expected_core_width / 2.0))


def test_label_core_slot_produces_correct_number_of_labels():
    a = np.array([0.02086806, 0.02301879, 0.0970922, 0.03738944, 0.02969653, 0.06434228, 0.00087473, 0.04366226, 0.03861327, 0.07436196, 0.0605465 , 0.01839311, 0.11984504, 0.10053202, 0.0328456, 0.01521074, 0.05631577, 0.00243559, 0.01423602])
    threshold = 0.005
    result = _label_core_slot(a, threshold)

    assert len(np.unique_values(result)) == 8


@pytest.mark.parametrize("mask, threshold, expected_n_cores", dummy_masks_2)
def test_detect_core_slot_identifies_core_slots(mask, threshold, expected_n_cores):
    result = _detect_core_slot(mask, threshold)

    assert result[0, :].sum() == 0
    assert len(np.unique_values(result)) == expected_n_cores + 1


def test_detect_core_slot_with_empty_mask_returns_zero_mask():
    empty_mask = np.zeros((10, 10), dtype=bool)

    result = _detect_core_slot(empty_mask, threshold=3)

    assert result.shape == empty_mask.shape
    assert np.all(result == 0)


def test_compute_depth_mask_px_values_grow_with_depth(dummy_mask):
    result = _compute_depth_mask_px(dummy_mask)

    assert result.shape == dummy_mask.shape
    assert np.all(result[~dummy_mask] == 0)

    is_non_decreasing = np.all(np.diff(result, axis=0) >= 0, axis=0)
    assert np.all(is_non_decreasing)


def test_compute_depth_mask_real_raises_error_when_mask_has_too_few_core_pixels():
    mask = np.array([[True, False], [False, False]])
    with pytest.raises(ValueError):
        _compute_depth_mask_real(mask, 5, 10)


@pytest.mark.parametrize("n_cores", [2, 3, 4, 5])
@pytest.mark.parametrize("precomputed_width", [False, True])
@pytest.mark.parametrize("chunked", [False, True])
def test_separate_mask_removes_all_bridges(n_cores, precomputed_width, chunked):
    widths = [10, 20]
    gaps = [3, 5]
    masks = np.zeros((2, 10, n_cores * 20 + (n_cores + 1) * 5), dtype=bool)
    for box, (width, gap) in enumerate(zip(widths, gaps, strict=True)):
        for i in range(n_cores):
            start = gap + i * (width + gap)
            masks[box, 1:9, start:start + width] = True
    expected = masks.copy()
    for box, (width, gap) in enumerate(zip(widths, gaps, strict=True)):
        end = n_cores * (width + gap)
        masks[box, 4, gap:end] = True
        if n_cores > 2:
            masks[box, 5, gap + width + gap:end] = True
    ds = xr.Dataset(
        {
            "mask": (("box", "line", "sample"), masks),
            "other": ("box", [10, 20]),
        },
        coords={"box": ["a", "b"], "line": range(10), "sample": range(masks.shape[2])},
        attrs={"correct_origin": True},
    )
    if precomputed_width:
        ds["core_width_px"] = ("box", widths)
    if chunked:
        ds = ds.chunk({"box": 1})
    original_coords = ds.coords.to_dataset().copy(deep=True)
    original_other = ds.other.copy(deep=True)

    result = ds.core.separate_mask()

    assert result is ds
    assert result.mask.chunks is not None
    assert result.mask.dtype == np.bool_
    np.testing.assert_array_equal(result.mask.compute().values, expected)
    np.testing.assert_array_equal(result.core_width_px.values, widths)
    xr.testing.assert_identical(result.coords.to_dataset(), original_coords)
    xr.testing.assert_identical(result.other, original_other)
    assert result.attrs == {"correct_origin": True}


def test_separate_mask_estimates_gaps_only_between_adjacent_trusted_runs():
    mask = np.zeros((5, 50), dtype=bool)
    mask[0, 1:11] = mask[0, 14:24] = True
    mask[1, 0:9] = mask[1, 12:23] = True
    mask[2, 0:10] = mask[2, 15:25] = True
    mask[3, 1:11] = mask[3, 12:14] = mask[3, 15:25] = True
    mask[4, :23] = True
    original = mask.copy()
    expected = mask.copy()
    expected[4, 10:13] = False

    result = _separate_mask(mask, 10)

    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(mask, original)


@pytest.mark.parametrize("n_cores", [3, 4])
@pytest.mark.parametrize("residual", [-1, 1])
def test_separate_mask_keeps_small_length_residual_at_centre(n_cores, residual):
    width, gap = 10, 3
    length = n_cores * width + (n_cores - 1) * gap + residual
    mask = np.zeros((2, length), dtype=bool)
    mask[0, :10] = mask[0, 13:23] = True
    mask[1, :] = True
    expected = mask.copy()
    expected[1, 10:13] = False
    expected[1, length - 13:length - 10] = False
    if n_cores == 4:
        expected[1, 23:length - 23] = False

    result = _separate_mask(mask, width)

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("empty", [False, True])
def test_separate_mask_leaves_unconnected_masks_unchanged(empty):
    mask = np.zeros((5, 30), dtype=bool)
    if not empty:
        mask[:4, 1:11] = True
        mask[4, 1:4] = mask[4, 5:11] = True
    ds = xr.Dataset(
        {"mask": (("box", "line", "sample"), mask[None])},
        attrs={"correct_origin": True},
    )

    result = ds.core.separate_mask()

    np.testing.assert_array_equal(result.mask.compute().values[0], mask)


@pytest.mark.parametrize(
    "case, message",
    [
        ("missing_gaps", "no gaps between trusted core runs"),
        ("tied_gaps", "divider width has no unique mode"),
    ],
)
def test_separate_mask_reports_ambiguous_geometry_on_compute(case, message):
    mask = np.zeros((1, 3, 50), dtype=bool)
    mask[0, 0, :10] = mask[0, 0, 13:23] = True
    mask[0, 1, :36] = True
    if case == "missing_gaps":
        mask[0, 0, :] = False
    else:
        mask[0, 2, :10] = mask[0, 2, 15:25] = True
    ds = xr.Dataset(
        {
            "mask": (("box", "line", "sample"), mask),
            "core_width_px": ("box", [10]),
        },
        attrs={"correct_origin": True},
    )

    result = ds.core.separate_mask()

    with pytest.raises(ValueError, match=message):
        result.mask.compute()


@pytest.mark.parametrize("width", [0, -1, 1.5, np.nan, np.inf])
def test_separate_mask_rejects_invalid_width(width):
    with pytest.raises(ValueError, match="core_width must be a positive integer"):
        _separate_mask(np.ones((2, 20), dtype=bool), width)


@pytest.mark.parametrize("run_length", [65, 118])
def test_separate_mask_preserves_runs_too_short_for_two_cores_and_a_cut(run_length):
    mask = np.zeros((1, 2, 150), dtype=bool)
    mask[0, 0, 77:142] = True
    mask[0, 1, :run_length] = True
    ds = xr.Dataset(
        {
            "mask": (("box", "line", "sample"), mask),
            "core_width_px": ("box", [59]),
        },
        attrs={"correct_origin": True},
    )

    result = ds.core.separate_mask()

    np.testing.assert_array_equal(result.mask.compute().values, mask)


@pytest.mark.parametrize("n_cores", [2, 3, 4, 5])
@pytest.mark.parametrize("residual", [-8, 8])
def test_separate_mask_greedily_splits_variable_width_runs(n_cores, residual):
    width, gap = 59, 7
    length = n_cores * width + (n_cores - 1) * gap + residual
    mask = np.zeros((2, max(length, 125)), dtype=bool)
    mask[0, :59] = mask[0, 66:125] = True
    mask[1, :length] = True
    expected = mask.copy()
    if n_cores >= 3:
        expected[1, 59:66] = False
        expected[1, length - 66:length - 59] = False
    if n_cores == 5:
        expected[1, 125:132] = False
        expected[1, length - 132:length - 125] = False
    elif n_cores == 4 and residual > -gap:
        expected[1, 125:length - 125] = False
    elif n_cores == 2 and residual > -gap:
        expected[1, 59:length - 59] = False

    result = _separate_mask(mask, width)

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("length", [131, 132, 133])
def test_separate_mask_cuts_bridges_when_edge_predictions_meet(length):
    mask = np.zeros((2, length), dtype=bool)
    mask[0, :59] = mask[0, 66:125] = True
    mask[1, :length] = True
    expected = mask.copy()
    expected[1, 59:length - 59] = False

    result = _separate_mask(mask, 59)

    np.testing.assert_array_equal(result, expected)


def test_separate_mask_stops_before_removing_a_narrow_middle_core():
    mask = np.zeros((2, 8), dtype=bool)
    mask[0, 0] = mask[0, 4] = True
    mask[1, :] = True

    result = _separate_mask(mask, 1)

    np.testing.assert_array_equal(result, mask)


@pytest.fixture
def hole_mask_dataset():
    masks = np.zeros((2, 20, 50), dtype=bool)
    masks[0, 1:19, 1:21] = True
    masks[1, 1:19, 1:41] = True
    masks[:, 3, 3] = False
    masks[:, 5:7, 3:5] = False
    masks[:, 10:13, 3:6] = False
    masks[:, 14:18, 10:14] = False
    return xr.Dataset(
        {
            "mask": (("box", "line", "sample"), masks),
            "other": ("box", [10, 20]),
        },
        coords={"box": ["a", "b"], "line": range(20), "sample": range(50)},
        attrs={"description": "test masks", "correct_origin": True},
    )


@pytest.mark.parametrize("precomputed_width", [False, True])
@pytest.mark.parametrize("chunked", [False, True])
def test_fill_small_holes_uses_boxwise_widths(
    hole_mask_dataset, precomputed_width, chunked
):
    ds = hole_mask_dataset
    if precomputed_width:
        ds["core_width_px"] = ("box", [20, 40])
    if chunked:
        ds = ds.chunk({"box": 1})
    expected = ds.mask.values.copy()
    expected[:, 3, 3] = True
    expected[:, 5:7, 3:5] = True
    expected[1, 10:13, 3:6] = True
    expected[1, 14:18, 10:14] = True
    original_coords = ds.coords.to_dataset().copy(deep=True)
    original_other = ds.other.copy(deep=True)

    result = ds.core.fill_small_holes()

    assert result is ds
    assert result.mask.chunks is not None
    assert result.mask.dtype == np.bool_
    np.testing.assert_array_equal(result.mask.compute().values, expected)
    np.testing.assert_array_equal(result.core_width_px.values, [20, 40])
    xr.testing.assert_identical(result.coords.to_dataset(), original_coords)
    xr.testing.assert_identical(result.other, original_other)
    assert result.attrs == {"description": "test masks", "correct_origin": True}


def test_fill_small_holes_reuses_existing_width(hole_mask_dataset):
    ds = hole_mask_dataset
    ds["core_width_px"] = ("box", [10, 10])
    expected = ds.mask.copy(deep=True)
    expected.values[:, 3, 3] = True

    result = ds.core.fill_small_holes()

    xr.testing.assert_equal(result.mask.compute(), expected)
    np.testing.assert_array_equal(result.core_width_px.values, [10, 10])


def test_fill_small_holes_with_fractional_area_threshold():
    mask = np.ones((1, 8, 8), dtype=bool)
    mask[0, 2, 2:4] = False
    mask[0, 5, 2:5] = False
    ds = xr.Dataset(
        {
            "mask": (("box", "line", "sample"), mask),
            "core_width_px": ("box", [20]),
        },
        attrs={"correct_origin": True},
    )
    expected = mask.copy()
    expected[0, 2, 2:4] = True

    result = ds.core.fill_small_holes(width_factor=0.075)

    np.testing.assert_array_equal(result.mask.compute().values, expected)


def test_fill_small_holes_fills_boundary_pockets():
    mask = np.ones((1, 7, 7), dtype=bool)
    mask[0, 0, 0] = False
    ds = xr.Dataset(
        {
            "mask": (("box", "line", "sample"), mask),
            "core_width_px": ("box", [20]),
        },
        attrs={"correct_origin": True},
    )

    result = ds.core.fill_small_holes()

    assert result.mask.compute().values.all()


def test_fill_small_holes_zero_factor_leaves_mask_unchanged(hole_mask_dataset):
    expected = hole_mask_dataset.mask.copy(deep=True)

    result = hole_mask_dataset.core.fill_small_holes(width_factor=0)

    xr.testing.assert_equal(result.mask.compute(), expected)


@pytest.mark.parametrize("width_factor", [-0.1, np.nan, np.inf, -np.inf])
def test_fill_small_holes_rejects_invalid_factor(hole_mask_dataset, width_factor):
    expected = hole_mask_dataset.copy(deep=True)

    with pytest.raises(ValueError, match="width_factor must be finite and non-negative"):
        hole_mask_dataset.core.fill_small_holes(width_factor=width_factor)

    xr.testing.assert_identical(hole_mask_dataset, expected)
