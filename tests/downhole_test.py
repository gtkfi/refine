import dask.array as da
import numpy as np
import pytest
import xarray as xr

from refine.accessors.downhole import Downhole, _compute_interval_means

SPATIAL_DIMS = ("box", "line", "sample")
INTERVAL_IDS = np.array([20, 5, 100], dtype=np.uint32)


def test_composite_depth_windows_and_interval_bounds() -> None:
    ds = xr.Dataset(
        {"value": ("pix", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])},
        coords={
            "pix": np.arange(6),
            "hole": ("pix", [1, 1, 1, 1, 2, 2]),
            "box": ("pix", [1, 1, 2, 2, 3, 3]),
            "depth": ("pix", [0.0, 0.4, 1.8, 4.0, 10.0, 12.0]),
        },
        attrs={"correct_origin": True},
    ).chunk({"pix": 2})

    intervals = ds.downhole.composite(2.0, unit="depth", depth_output="interval")
    np.testing.assert_allclose(intervals.value, [2.0, 4.0, 5.0, 6.0])
    np.testing.assert_allclose(intervals["from"], [0.0, 4.0, 10.0, 12.0])
    np.testing.assert_allclose(intervals["to"], [2.0, 6.0, 12.0, 14.0])
    np.testing.assert_array_equal(intervals.hole, [1, 1, 2, 2])
    np.testing.assert_array_equal(intervals.box, [1, 2, 3, 3])
    assert "depth" not in intervals.coords

    points = ds.downhole.composite(2.0, unit="depth")
    np.testing.assert_allclose(points.depth, [1.0, 5.0, 11.0, 13.0])
    pixel_intervals = ds.downhole.composite(2, depth_output="interval")
    np.testing.assert_allclose(pixel_intervals["from"], [0.0, 1.8, 10.0])
    np.testing.assert_allclose(pixel_intervals["to"], [0.4, 4.0, 12.0])


def test_composite_after_centerline_extraction_with_loader_metadata() -> None:
    ds = xr.Dataset(
        {
            "value": (("box", "line", "sample"), [[[1.0], [2.0]]]),
            "centerline_mask": (("box", "line", "sample"), [[[True], [True]]]),
            "depth_mask_px": (("box", "line", "sample"), [[[1], [2]]]),
            "depth_mask_real": (("box", "line", "sample"), [[[0.0], [0.1]]]),
        },
        coords={
            "box": [1],
            "line": [0, 1],
            "sample": [0],
            "hole": ("box", [1]),
            "fname": ("box", ["box"]),
        },
        attrs={"correct_origin": True, "shallow_end": "top"},
    )

    centerline = ds.downhole.extract_centerline()
    composite = centerline.downhole.composite(0.2, unit="depth").compute()

    np.testing.assert_allclose(composite.value, [1.5])
    assert "shallow_end" not in centerline.coords
    assert centerline.attrs["shallow_end"] == "top"


def test_composite_depth_derivation_is_explicit() -> None:
    ds = xr.Dataset(
        {"value": ("pix", [1.0, 2.0])},
        coords={"pix": [0, 1], "hole": ("pix", [1, 1])},
        attrs={"correct_origin": True, "hole_depths": {1: (0.0, 10.0)}},
    )

    assert "depth" not in ds.downhole.composite(2).coords
    with pytest.raises(ValueError, match="per-pixel depth"):
        ds.downhole.composite(2.0, unit="depth")
    with pytest.raises(ValueError, match="per-pixel depth"):
        ds.downhole.composite(2, depth_output="interval")
    np.testing.assert_allclose(ds.downhole.composite(2, derive_depth=True).depth, [5.0])
    with pytest.raises(ValueError, match="positive integer"):
        ds.downhole.composite(1.5)


def _intervals() -> xr.Dataset:
    return xr.Dataset(
        {"interval_id": ("interval", INTERVAL_IDS)},
        coords={"interval": np.array([30, 10, 20], dtype=np.int64)},
    )


def _mask_dataset(self: Downhole, intervals: xr.Dataset) -> xr.Dataset:
    del intervals
    return self._obj.assign(
        interval_id=(
            SPATIAL_DIMS,
            da.from_array(
                np.array([[[20, 20, 5, 5, 100, 0]]], dtype=np.uint32),
                chunks=(1, 1, 3),
            ),
        )
    )


def test_interval_composite_preserves_arbitrary_non_spatial_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scalar = np.array([[[1.0, np.nan, np.inf, -np.inf, 5.0, 99.0]]])
    spectrum = np.stack([scalar, scalar + 10.0], axis=-1)
    spectral_feature = np.stack([spectrum, spectrum + 100.0], axis=-2)

    ds = xr.Dataset(
        {
            "scalar_score": (
                SPATIAL_DIMS,
                da.from_array(scalar, chunks=(1, 1, 3)),
            ),
            "spectrum": (
                (*SPATIAL_DIMS, "wavelength"),
                da.from_array(spectrum, chunks=(1, 1, 3, 2)),
            ),
            "spectral_feature": (
                (*SPATIAL_DIMS, "metric", "feature"),
                da.from_array(spectral_feature, chunks=(1, 1, 3, 2, 2)),
            ),
        },
        coords={
            "box": [0],
            "line": [0],
            "sample": np.arange(6),
            "wavelength": [450, 550],
            "metric": ["mean", "std"],
            "feature": ["a", "b"],
        },
        attrs={"correct_origin": True},
    )

    monkeypatch.setattr(Downhole, "compute_interval_id_mask", _mask_dataset)

    result = ds.downhole.interval_composite(
        _intervals(),
        ["scalar_score", "spectrum", "spectral_feature"],
    )

    assert result["scalar_score"].dims == ("interval",)
    assert result["scalar_score_valid_count"].dims == ("interval",)
    assert result["spectrum"].dims == ("interval", "wavelength")
    assert result["spectral_feature"].dims == (
        "interval",
        "metric",
        "feature",
    )
    np.testing.assert_array_equal(result["wavelength"], [450, 550])
    np.testing.assert_array_equal(result["interval_id"], INTERVAL_IDS)
    np.testing.assert_array_equal(result["pixel_count"].compute(), [2, 2, 1])
    np.testing.assert_array_equal(
        result["scalar_score_valid_count"].compute(), [1, 0, 1]
    )
    np.testing.assert_allclose(
        result["scalar_score"].compute(),
        [1.0, np.nan, 5.0],
        equal_nan=True,
    )
    assert isinstance(result["spectrum"].data, da.Array)


def test_interval_composite_normalizes_spatial_dimension_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = np.arange(24, dtype=np.float64).reshape(2, 6, 1, 2, 1)
    ds = xr.Dataset(
        {
            "nonstandard": (
                ("feature", "sample", "box", "metric", "line"),
                da.from_array(values, chunks=(2, 3, 1, 2, 1)),
            ),
        },
        coords={
            "box": [0],
            "line": [0],
            "sample": np.arange(6),
            "metric": ["mean", "std"],
            "feature": ["a", "b"],
        },
        attrs={"correct_origin": True},
    )

    monkeypatch.setattr(Downhole, "compute_interval_id_mask", _mask_dataset)

    result = ds.downhole.interval_composite(_intervals(), "nonstandard")

    assert result["nonstandard"].dims == ("interval", "feature", "metric")
    expected = np.array(
        [
            [[1.0, 2.0], [13.0, 14.0]],
            [[5.0, 6.0], [17.0, 18.0]],
            [[8.0, 9.0], [20.0, 21.0]],
        ]
    )
    np.testing.assert_allclose(result["nonstandard"].compute(), expected)


@pytest.mark.parametrize("mask_chunks", [(3, 3), (2, 2, 2)])
def test_interval_means_with_aligned_and_misaligned_chunks(
    mask_chunks: tuple[int, ...],
) -> None:
    values = da.from_array(
        np.array([[1.0], [np.nan], [3.0], [np.inf], [5.0], [99.0]]),
        chunks=(3, 1),
    )
    mask = da.from_array(
        np.array([20, 20, 5, 5, 100, 0], dtype=np.uint32),
        chunks=mask_chunks,
    )

    means, valid_counts, pixel_counts = _compute_interval_means(
        values, mask, INTERVAL_IDS
    )

    np.testing.assert_allclose(means.compute().ravel(), [1.0, 3.0, 5.0])
    np.testing.assert_array_equal(valid_counts.compute().ravel(), [1, 1, 1])
    np.testing.assert_array_equal(pixel_counts.compute(), [2, 2, 1])
    if mask_chunks == (3, 3):
        assert not any(str(key).startswith("rechunk-") for key in means.dask)


def test_interval_means_with_sparse_ids_and_unknown_mask_label() -> None:
    maximum_id = np.iinfo(np.uint32).max
    values = da.from_array(np.array([[10.0], [99.0], [20.0], [100.0]]), chunks=(2, 1))
    mask = da.from_array(np.array([1, 5, maximum_id, 0], dtype=np.uint32), chunks=(2,))

    means, valid_counts, pixel_counts = _compute_interval_means(
        values, mask, np.array([maximum_id, 1], dtype=np.uint32)
    )

    np.testing.assert_allclose(means.compute().ravel(), [20.0, 10.0])
    np.testing.assert_array_equal(valid_counts.compute().ravel(), [1, 1])
    np.testing.assert_array_equal(pixel_counts.compute(), [1, 1])


@pytest.mark.parametrize("names", [["pixel_count"], ["score", "score_valid_count"]])
def test_interval_composite_rejects_generated_count_names(names: list[str]) -> None:
    ds = xr.Dataset(
        {name: (SPATIAL_DIMS, np.ones((1, 1, 1))) for name in names},
        attrs={"correct_origin": True},
    )

    with pytest.raises(ValueError, match="conflict with generated counts"):
        ds.downhole.interval_composite(_intervals(), names)


@pytest.mark.parametrize("metadata_as_coordinates", [False, True])
def test_interval_composite_maps_multiple_holes_with_different_chunks(
    metadata_as_coordinates: bool,
) -> None:
    ds = xr.Dataset(
        {
            "score": (
                SPATIAL_DIMS,
                da.from_array(np.arange(1.0, 9.0).reshape(2, 1, 4), chunks=(1, 1, 4)),
            ),
            "depth_mask_real": (
                SPATIAL_DIMS,
                da.from_array(np.tile(np.arange(4.0), (2, 1, 1)), chunks=(1, 1, 2)),
            ),
        },
        coords={"hole": ("box", ["H1", "H2"])},
        attrs={"correct_origin": True},
    )
    intervals = xr.Dataset(
        {
            "interval_id": ("interval", [10, 2, 7]),
            "hole": ("interval", ["H1", "H2", "H1"]),
            "from": ("interval", [0.0, 0.0, 2.0]),
            "to": ("interval", [2.0, 4.0, 4.0]),
            "sample_id": ("interval", ["a", "b", "c"]),
        }
    )
    if metadata_as_coordinates:
        intervals = intervals.set_coords(
            ["interval_id", "hole", "from", "to", "sample_id"]
        )

    result = ds.downhole.interval_composite(intervals, "score")

    assert isinstance(result["score"].data, da.Array)
    np.testing.assert_allclose(result["score"].compute(), [1.5, 6.5, 3.5])
    np.testing.assert_array_equal(result["pixel_count"].compute(), [2, 4, 2])
    np.testing.assert_array_equal(result["hole"], ["H1", "H2", "H1"])
    np.testing.assert_array_equal(result["interval_id"], [10, 2, 7])
    np.testing.assert_array_equal(result["sample_id"], ["a", "b", "c"])
    for name in ("hole", "from", "to", "interval_id", "sample_id"):
        assert (name in result.coords) == metadata_as_coordinates
