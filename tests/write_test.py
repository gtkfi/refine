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
    features.write.tiff_features(str(output_path))
    with rasterio.open(output_path) as raster:
        assert raster.descriptions == ("11215_strength", "11215_position")
        np.testing.assert_array_equal(raster.read(), values[0])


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
