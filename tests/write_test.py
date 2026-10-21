import numpy as np
import pandas as pd
import pytest
import xarray as xr

import refine  # noqa: F401


def test_downhole_features_writes_both_metrics(tmp_path):
    ds = xr.Dataset(
        {
            "spectral_features": (
                ("feature", "metric", "pix"),
                np.array([[[0.04, 0.05], [11220.0, 11225.0]]]),
            )
        },
        coords={
            "feature": [11215],
            "metric": ["strength", "position"],
            "feature_type": ("feature", ["peak"]),
            "strength_definition": ("feature", ["reflectance_height"]),
            "pix": [0, 1],
            "hole": ("pix", [1, 1]),
            "box": ("pix", [1, 1]),
            "depth": ("pix", [10.0, 11.0]),
        },
    ).chunk({"pix": 1})
    output_path = tmp_path / "features.csv"
    ds.write.downhole_features(str(output_path))
    result = pd.read_csv(output_path)
    assert result.columns.tolist() == [
        "hole",
        "corebox",
        "depth",
        "11215_strength",
        "11215_position",
    ]
    np.testing.assert_allclose(result["11215_strength"], [0.04, 0.05])
    np.testing.assert_allclose(result["11215_position"], [11220.0, 11225.0])


def test_tiff_features_writes_renamed_metric_bands(tmp_path):
    import rasterio

    values = np.arange(8, dtype=np.float64).reshape(1, 2, 2, 2)
    features = xr.DataArray(
        values,
        dims=("feature", "metric", "line", "sample"),
        coords={
            "feature": [11215],
            "metric": ["strength", "position"],
            "feature_type": ("feature", ["peak"]),
            "strength_definition": ("feature", ["reflectance_height"]),
        },
        name="spectral_features",
    )
    output_path = tmp_path / "features.tif"
    features.write.box_feature_tiff(output_path)
    with rasterio.open(output_path) as raster:
        assert raster.descriptions == ("11215_strength", "11215_position")
        np.testing.assert_array_equal(raster.read(), values[0])


@pytest.fixture
def box_features():
    return xr.DataArray(
        np.arange(32, dtype=np.float32).reshape(2, 2, 2, 2, 2),
        dims=("box", "feature", "metric", "line", "sample"),
        coords={
            "box": [8, 9],
            "feature": [799, 2200],
            "metric": ["strength", "position"],
        },
        name="spectral_features",
    ).chunk({"box": 1})


def test_dataset_feature_tiff_values_and_aliases(tmp_path, box_features):
    import rasterio

    features = box_features.assign_coords(hole=("box", [1, 2]))
    features.attrs["hole_num_to_name"] = {"1": "SOKLI-267", 2: "DDH/2"}
    directory = tmp_path / "nested" / "features"
    paths = features.write.dataset_feature_tiff(directory)
    assert paths == [
        directory / "hole_SOKLI-267_box_8.tif",
        directory / "hole_DDH_2_box_9.tif",
    ]
    for box_index, path in enumerate(paths):
        with rasterio.open(path) as raster:
            assert raster.descriptions == (
                "799_strength",
                "799_position",
                "2200_strength",
                "2200_position",
            )
            assert raster.dtypes == ("float32",) * 4
            assert raster.crs is None
            np.testing.assert_array_equal(
                raster.read(), features.isel(box=box_index).values.reshape(4, 2, 2)
            )


@pytest.mark.parametrize("shape", [(4, 2), (2, 4), (2, 2)])
@pytest.mark.parametrize("shallow_end", ["top", "bottom"])
@pytest.mark.parametrize("oriented", [False, True])
@pytest.mark.parametrize("original_orientation", [False, True])
@pytest.mark.parametrize("original_size", [False, True])
def test_feature_tiff_spatial_round_trip(
    tmp_path, shape, shallow_end, oriented, original_orientation, original_size
):
    import rasterio

    image = np.arange(1, 1 + np.prod(shape), dtype=np.float32).reshape(shape)
    padded = np.pad(image, ((0, 1), (0, 1)))
    values = np.stack([padded, padded + 100])[:, None, None]
    raw = xr.DataArray(
        values,
        dims=("box", "feature", "metric", "line", "sample"),
        coords={
            "box": [8, 9],
            "feature": [2200],
            "metric": ["strength"],
            "original_lines": ("box", [shape[0], shape[0] + 1]),
            "original_samples": ("box", [shape[1], shape[1] + 1]),
        },
        name="spectral_features",
    ).chunk({"box": 1})
    source = raw.to_dataset().assign(calibration=xr.DataArray(1))
    source.attrs["shallow_end"] = "top"
    if oriented:
        source = source.core.orient_ds(shallow_end=shallow_end)
    before = source.copy(deep=True)
    features = source.spectral_features
    paths = features.write.dataset_feature_tiff(
        tmp_path / "all",
        original_orientation=original_orientation,
        original_size=original_size,
    )
    for index, path in enumerate(paths):
        expected = values[index, 0, 0]
        if original_size and index == 0:
            expected = expected[: shape[0], : shape[1]]
        if oriented and not original_orientation:
            if shape[0] <= shape[1]:
                if shallow_end == "bottom":
                    expected = np.flip(expected, (0, 1))
                expected = expected.T
            else:
                expected = np.flip(expected, 1 if shallow_end == "top" else 0)
        with rasterio.open(path) as raster:
            np.testing.assert_array_equal(raster.read(1), expected)
            assert raster.dtypes == ("float32",)
            assert raster.descriptions == ("2200_strength",)
    single = tmp_path / "single.tif"
    features.isel(box=0).write.box_feature_tiff(
        single,
        original_orientation=original_orientation,
        original_size=original_size,
    )
    with rasterio.open(single) as raster, rasterio.open(paths[0]) as batch:
        np.testing.assert_array_equal(raster.read(), batch.read())
    xr.testing.assert_identical(source, before)
    assert "correct_origin" not in raw.attrs


@pytest.mark.parametrize("shape", [(4, 2), (2, 4), (2, 2)])
@pytest.mark.parametrize("shallow_end", ["top", "bottom"])
@pytest.mark.parametrize("oriented", [False, True])
@pytest.mark.parametrize("original_orientation", [False, True])
@pytest.mark.parametrize("original_size", [False, True])
def test_feature_tiff_restores_cropped_size(
    tmp_path, shape, shallow_end, oriented, original_orientation, original_size
):
    import rasterio

    values = np.arange(2 * np.prod(shape), dtype=np.float32).reshape(2, 1, 1, *shape)
    features = xr.DataArray(
        values,
        dims=("box", "feature", "metric", "line", "sample"),
        coords={
            "box": [1, 2],
            "feature": [2320],
            "metric": ["strength"],
            "original_lines": ("box", [shape[0], shape[0] + 1]),
            "original_samples": ("box", [shape[1], shape[1] + 1]),
        },
        name="spectral_features",
    ).chunk({"box": 1})
    if oriented:
        features = features.to_dataset().core.orient_ds(shallow_end).spectral_features
    before = features.copy(deep=True)
    paths = features.write.dataset_feature_tiff(
        tmp_path / "cropped",
        original_orientation=original_orientation,
        original_size=original_size,
    )
    for index, path in enumerate(paths):
        expected = values[index, 0, 0]
        if original_size and index == 1:
            expected = np.pad(expected, ((0, 1), (0, 1)), constant_values=np.nan)
        if oriented and not original_orientation:
            if shape[0] <= shape[1]:
                if shallow_end == "bottom":
                    expected = np.flip(expected, (0, 1))
                expected = expected.T
            else:
                expected = np.flip(expected, 1 if shallow_end == "top" else 0)
        with rasterio.open(path) as raster:
            np.testing.assert_array_equal(raster.read(1), expected)
            assert np.isnan(raster.nodata)
    xr.testing.assert_identical(features, before)


def test_feature_tiff_integer_padding_and_lazy_preparation(tmp_path, box_features):
    import rasterio
    from dask.callbacks import Callback

    from refine.accessors.write import _prepare_feature_tiff

    features = box_features.isel(box=0).astype(np.uint16).assign_coords(
        original_lines=3, original_samples=4
    )
    executed = []
    with Callback(pretask=lambda *args: executed.append(args)):
        prepared = _prepare_feature_tiff(features, True, True)
    assert not executed
    assert prepared.chunks is not None
    assert prepared.dtype == np.float64
    with pytest.warns(DeprecationWarning):
        features.write.tiff_features(tmp_path / "restored.tif")
    with rasterio.open(tmp_path / "restored.tif") as raster:
        assert raster.shape == (3, 4)
        np.testing.assert_array_equal(raster.read()[:, :2, :2], features.values.reshape(4, 2, 2))
        assert np.isnan(raster.read()[:, 2:, :]).all()
        assert np.isnan(raster.read()[:, :, 2:]).all()
    with pytest.warns(DeprecationWarning):
        features.write.tiff_features(
            tmp_path / "current.tif", original_orientation=False, original_size=False
        )
    with rasterio.open(tmp_path / "current.tif") as raster:
        assert raster.shape == (2, 2)
        assert raster.dtypes == ("uint16",) * 4


@pytest.mark.parametrize(
    "invalid", ["missing", "negative", "float", "nonscalar", "orientation"]
)
def test_feature_tiff_rejects_invalid_spatial_metadata(tmp_path, box_features, invalid):
    features = box_features.assign_coords(
        original_lines=("box", [2, 2]),
        original_samples=("box", [2, 2]),
    )
    if invalid == "missing":
        features = features.drop_vars("original_samples")
    elif invalid == "negative":
        features = features.assign_coords(original_lines=("box", [2, -1]))
    elif invalid == "float":
        features = features.assign_coords(original_lines=("box", [2.0, 2.0]))
    elif invalid == "nonscalar":
        features = features.assign_coords(original_lines=("line", [2, 2]))
    else:
        features.attrs["correct_origin"] = True
    directory = tmp_path / "invalid"
    with pytest.raises(ValueError):
        features.write.dataset_feature_tiff(directory)
    assert not directory.exists()
    features.write.dataset_feature_tiff(
        directory,
        original_orientation=False,
        original_size=False,
    )


def test_dataset_feature_tiff_box_names_and_selected_box(tmp_path, box_features):
    assert [
        path.name for path in box_features.write.dataset_feature_tiff(tmp_path / "all")
    ] == ["box_8.tif", "box_9.tif"]
    selected = box_features.sel(box=8).assign_coords(hole=3)
    assert [
        path.name for path in selected.write.dataset_feature_tiff(tmp_path / "single")
    ] == ["hole_3_box_8.tif"]


@pytest.mark.parametrize("source", ["coordinate", "attribute"])
def test_dataset_feature_tiff_hole_id_metadata(tmp_path, box_features, source):
    if source == "coordinate":
        features = box_features.assign_coords(hole_id="SOKLI-267")
    else:
        features = box_features.copy()
        features.attrs["hole_id"] = "SOKLI-267"
    paths = features.write.dataset_feature_tiff(tmp_path)
    assert [path.name for path in paths] == [
        "hole_SOKLI-267_box_8.tif",
        "hole_SOKLI-267_box_9.tif",
    ]


def test_dataset_feature_tiff_rejects_filepath(tmp_path, box_features):
    with pytest.raises(ValueError, match="directory"):
        box_features.write.dataset_feature_tiff(tmp_path / "features.tif")
    existing = tmp_path / "not_a_directory"
    existing.write_bytes(b"original")
    with pytest.raises(NotADirectoryError):
        box_features.write.dataset_feature_tiff(existing)


def test_box_feature_tiff_singleton_and_legacy_alias(tmp_path, box_features):
    box_features.isel(box=slice(0, 1)).write.box_feature_tiff(tmp_path / "single.tif")
    with pytest.warns(DeprecationWarning, match="box_feature_tiff"):
        box_features.sel(box=8).write.tiff_features(tmp_path / "legacy.tif")
    with pytest.raises(ValueError, match="dataset_feature_tiff"):
        box_features.write.box_feature_tiff(tmp_path / "multiple.tif")
    assert not (tmp_path / "multiple.tif").exists()


def test_dataset_feature_tiff_preflights_overwrite(tmp_path, box_features):
    import rasterio

    directory = tmp_path / "features"
    directory.mkdir()
    existing = directory / "box_9.tif"
    existing.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        box_features.write.dataset_feature_tiff(directory)
    assert not (directory / "box_8.tif").exists()
    assert existing.read_bytes() == b"original"
    box_features.write.dataset_feature_tiff(directory, overwrite=True)
    with rasterio.open(existing) as raster:
        assert raster.count == 4


@pytest.mark.parametrize(
    "invalid",
    [
        "missing_box",
        "duplicate",
        "sanitized_collision",
        "missing_metric",
        "extra_dim",
        "empty",
        "ambiguous_hole",
        "missing_id",
        "unsafe_id",
        "unsupported_dtype",
    ],
)
def test_dataset_feature_tiff_rejects_invalid_input(tmp_path, box_features, invalid):
    features = box_features
    if invalid == "missing_box":
        features = features.drop_vars("box")
    elif invalid == "duplicate":
        features = features.assign_coords(box=[8, 8])
    elif invalid == "sanitized_collision":
        features = features.assign_coords(box=["a/b", "a b"])
    elif invalid == "missing_metric":
        features = features.isel(metric=0)
    elif invalid == "extra_dim":
        features = features.expand_dims(extra=[1])
    elif invalid == "empty":
        features = features.isel(box=slice(0, 0))
    elif invalid == "ambiguous_hole":
        features = features.assign_coords(hole=("line", [1, 2]))
    elif invalid == "missing_id":
        features = features.assign_coords(box=[8, np.nan])
    elif invalid == "unsafe_id":
        features = features.assign_coords(box=["8", "../"])
    elif invalid == "unsupported_dtype":
        features = features.astype(object)
    directory = tmp_path / "invalid"
    with pytest.raises(ValueError):
        features.write.dataset_feature_tiff(directory)
    assert not directory.exists()


def test_downhole_features_writes_hole_alias(tmp_path):
    output_path = tmp_path / "downhole_features.csv"
    ds = xr.Dataset(
        data_vars={
            "spectral_features": (
                ("feature", "metric", "pix"),
                np.array([[[0.1, 0.2]], [[0.3, 0.4]]]),
            )
        },
        coords={
            "feature": [2200, 2300],
            "metric": ["strength"],
            "pix": [0, 1],
            "hole": ("pix", [1, 1]),
            "box": ("pix", [1, 2]),
            "depth": ("pix", [10.0, 11.0]),
        },
        attrs={"hole_num_to_name": {1: "DDH1"}},
    ).chunk({"pix": 1})

    ds.write.downhole_features(str(output_path))

    result = pd.read_csv(output_path)

    assert result["hole"].to_list() == ["DDH1", "DDH1"]
    assert result["corebox"].to_list() == [1, 2]
    assert "box" not in result.columns


def test_downhole_features_corebox_resets_per_hole(tmp_path):
    output_path = tmp_path / "downhole_features_corebox.csv"
    ds = xr.Dataset(
        data_vars={
            "spectral_features": (
                ("feature", "metric", "pix"),
                np.array([[[0.1, 0.2, 0.3, 0.4]]]),
            )
        },
        coords={
            "feature": [2200],
            "metric": ["strength"],
            "pix": [0, 1, 2, 3],
            "hole": ("pix", [1, 1, 2, 2]),
            "box": ("pix", [10, 11, 20, 21]),
            "depth": ("pix", [10.0, 11.0, 12.0, 13.0]),
        },
    ).chunk({"pix": 2})

    ds.write.downhole_features(str(output_path))

    result = pd.read_csv(output_path)

    assert result["corebox"].to_list() == [1, 2, 1, 2]
    assert "box" not in result.columns


def test_downhole_features_uses_provided_box_ids_as_corebox(tmp_path):
    output_path = tmp_path / "downhole_features_provided_corebox.csv"
    ds = xr.Dataset(
        data_vars={
            "spectral_features": (
                ("feature", "metric", "pix"),
                np.array([[[0.1, 0.2, 0.3, 0.4]]]),
            )
        },
        coords={
            "feature": [2200],
            "metric": ["strength"],
            "pix": [0, 1, 2, 3],
            "hole": ("pix", [1, 1, 2, 2]),
            "box": ("pix", [10, 11, 20, 21]),
            "depth": ("pix", [10.0, 11.0, 12.0, 13.0]),
        },
        attrs={"box_ids_provided": True},
    ).chunk({"pix": 2})

    ds.write.downhole_features(str(output_path))

    result = pd.read_csv(output_path)

    assert result["corebox"].to_list() == [10, 11, 20, 21]
    assert "box" not in result.columns


def test_downhole_features_derives_depth_from_hole_depths(tmp_path):
    output_path = tmp_path / "downhole_features_depth_from_attrs.csv"
    ds = xr.Dataset(
        data_vars={
            "spectral_features": (
                ("feature", "metric", "pix"),
                np.array([[[0.1, 0.2]], [[0.3, 0.4]]]),
            )
        },
        coords={
            "feature": [2200, 2300],
            "metric": ["strength"],
            "pix": [0, 1],
            "hole": ("pix", [1, 1]),
            "box": ("pix", [1, 2]),
        },
        attrs={"hole_depths": {"1": (10.0, 20.0)}},
    ).chunk({"pix": 1})

    with pytest.raises(ValueError, match="derive_depth=True"):
        ds.write.downhole_features(str(output_path))

    ds.write.downhole_features(str(output_path), derive_depth=True)

    result = pd.read_csv(output_path)

    assert result["depth"].to_list() == [10.0, 20.0]


def test_downhole_features_writes_interval_bounds(tmp_path):
    output_path = tmp_path / "downhole_interval_features.csv"
    ds = xr.Dataset(
        {"spectral_features": (("feature", "metric", "pix"), [[[1.0, 2.0]]])},
        coords={
            "feature": [2200],
            "metric": ["strength"],
            "pix": [0, 1],
            "hole": ("pix", [1, 1]),
            "box": ("pix", [1, 2]),
            "from": ("pix", [10.0, 12.0]),
            "to": ("pix", [12.0, 14.0]),
        },
    ).chunk({"pix": 1})

    ds.write.downhole_features(str(output_path))
    result = pd.read_csv(output_path)
    assert result.columns.to_list() == [
        "hole",
        "corebox",
        "from",
        "to",
        "2200_strength",
    ]
    assert result["from"].to_list() == [10.0, 12.0]
    assert result["to"].to_list() == [12.0, 14.0]

    with pytest.raises(ValueError, match="not both representations"):
        ds.assign_coords(depth=("pix", [11.0, 13.0])).write.downhole_features(
            str(output_path)
        )


def test_downhole_features_raises_when_real_depth_unavailable(tmp_path):
    output_path = tmp_path / "downhole_features_missing_depth.csv"
    ds = xr.Dataset(
        data_vars={
            "spectral_features": (
                ("feature", "metric", "pix"),
                np.array([[[0.1, 0.2]], [[0.3, 0.4]]]),
            )
        },
        coords={
            "feature": [2200, 2300],
            "metric": ["strength"],
            "pix": [0, 1],
            "hole": ("pix", [1, 1]),
            "box": ("pix", [1, 2]),
        },
    ).chunk({"pix": 1})

    with pytest.raises(ValueError, match="requires real depth information"):
        ds.write.downhole_features(str(output_path))


def test_downhole_features_raises_when_required_coords_missing(tmp_path):
    output_path = tmp_path / "downhole_features_missing_coords.csv"
    ds = xr.Dataset(
        data_vars={
            "spectral_features": (
                ("feature", "metric", "pix"),
                np.array([[[0.1, 0.2]]]),
            )
        },
        coords={
            "feature": [2200],
            "metric": ["strength"],
            "pix": [0, 1],
            "box": ("pix", [1, 2]),
            "depth": ("pix", [10.0, 11.0]),
        },
    )

    with pytest.raises(ValueError, match="requires flattened downhole data"):
        ds.write.downhole_features(str(output_path))


def test_downhole_composite_does_not_mix_holes_for_oriented_pix_data(tmp_path):
    output_path = tmp_path / "downhole_composite_grouped_by_hole.csv"
    ds = xr.Dataset(
        data_vars={
            "spectral_features": (
                ("feature", "metric", "pix"),
                np.array([[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]]),
            )
        },
        coords={
            "feature": [2200],
            "metric": ["strength"],
            "pix": np.arange(6),
            "hole": ("pix", [1, 1, 1, 2, 2, 2]),
            "box": ("pix", [1, 1, 2, 3, 3, 4]),
        },
        attrs={
            "correct_origin": True,
            "hole_depths": {1: (0.0, 10.0), 2: (10.0, 20.0)},
        },
    ).chunk({"pix": 2})

    composite = ds.downhole.composite(length=4, derive_depth=True)
    composite.write.downhole_features(str(output_path))

    result = pd.read_csv(output_path)

    assert result["hole"].to_list() == [1, 2]
