import numpy as np
import pytest
import xarray as xr

import refine  # noqa: F401
from refine.accessors.downhole import compute_depth
from refine.holes import hole_display_name


@pytest.mark.parametrize(
    "metric, label",
    [("strength", "Feature strength"), ("position", "Feature position (nm)")],
)
def test_box_feature_uses_neutral_metric_label(metric, label):
    data = xr.DataArray(
        np.arange(6, dtype=float).reshape(3, 2),
        dims=("line", "sample"),
        coords={
            "line": [0, 1, 2],
            "sample": [0, 1],
            "fname": "example",
            "box": 1,
            "feature": 11215,
            "metric": metric,
            "feature_type": "peak",
            "strength_definition": "reflectance_height",
        },
        name="spectral_features",
    )
    figure = data.viz.box_feature(height=2, aspect_ratio=1)
    assert figure.axes[-1].get_ylabel() == label


def test_downhole_plot_title_uses_hole_alias():
    data = xr.DataArray(
        np.array([1.0, 2.0, 3.0]),
        dims=("pix",),
        coords={
            "pix": [0, 1, 2],
            "hole": ("pix", [1, 1, 1]),
            "box": ("pix", [1, 1, 2]),
            "depth": ("pix", [0.0, 1.0, 2.0]),
        },
        attrs={"hole_num_to_name": {1: "DDH1"}},
        name="spectral_features",
    )

    fig = data.viz.downhole()

    assert fig.axes[0].get_title().startswith("Hole: DDH1")


@pytest.mark.parametrize(
    "kwargs, expected_label",
    [({}, "Depth (m)"), ({"depth_unit": "ft"}, "Depth (ft)")],
)
def test_downhole_depth_unit_labels_without_converting_depth(kwargs, expected_label):
    data = xr.DataArray(
        np.array([1.0, 2.0, 3.0]),
        dims=("pix",),
        coords={
            "pix": [0, 1, 2],
            "hole": ("pix", [1, 1, 1]),
            "box": ("pix", [1, 1, 2]),
            "depth": ("pix", [10.0, 11.0, 12.0]),
        },
        name="spectral_features",
    )

    figure = data.viz.downhole(**kwargs)

    assert figure.axes[0].get_xlabel() == expected_label
    np.testing.assert_array_equal(figure.axes[0].lines[0].get_xdata(), data.depth.values)


@pytest.mark.parametrize("metric", ["strength", "position", None])
@pytest.mark.parametrize(
    "feature_type, strength_definition",
    [("trough", "relative_depth"), ("peak", "reflectance_height")],
)
def test_downhole_title_shows_strength_definition_only_for_strength(
    metric, feature_type, strength_definition
):
    data = xr.DataArray(
        np.array([1.0, 2.0, 3.0]),
        dims=("pix",),
        coords={
            "pix": [0, 1, 2],
            "hole": ("pix", [1, 1, 1]),
            "box": ("pix", [1, 1, 2]),
            "depth": ("pix", [0.0, 1.0, 2.0]),
            "feature_type": feature_type,
            "strength_definition": strength_definition,
        },
        name="spectral_features_avg",
    )
    if metric is not None:
        data = data.assign_coords(metric=metric)
    original = data.copy(deep=True)

    figure = data.viz.downhole(window=2)

    title = figure.axes[0].get_title()
    assert f"feature_type: {feature_type}" in title
    if metric == "strength":
        assert f"strength_definition: {strength_definition}" in title
    else:
        assert "strength_definition" not in title
        assert strength_definition not in title
    xr.testing.assert_identical(data, original)


@pytest.fixture
def box_feature_data() -> xr.DataArray:
    return xr.DataArray(
        np.array([[0.2, 0.3], [0.4, 0.5], [0.6, 0.8]]),
        dims=("line", "sample"),
        coords={
            "line": [0, 1, 2],
            "sample": [0, 1],
            "fname": "example",
            "box": 1,
            "feature": 11215,
            "metric": "strength",
        },
        name="spectral_features",
    )


@pytest.mark.parametrize("robust_scale", [True, False])
@pytest.mark.parametrize(
    "limits",
    [
        {},
        {"ymin": None, "ymax": None},
        {"ymin": 0},
        {"ymax": 1},
        {"ymin": 0, "ymax": 1},
        {"ymin": 0.3, "ymax": 0.7},
    ],
)
def test_box_feature_color_limits(
    box_feature_data: xr.DataArray,
    robust_scale: bool,
    limits: dict[str, float | None],
) -> None:
    original = box_feature_data.copy(deep=True)
    expected = np.percentile(original.values, [2, 98] if robust_scale else [0, 100])
    for index, bound in enumerate(("ymin", "ymax")):
        if limits.get(bound) is not None:
            expected[index] = limits[bound]

    figure = box_feature_data.viz.box_feature(
        height=2, aspect_ratio=1, robust_scale=robust_scale, **limits
    )

    image = figure.axes[0].collections[0]
    assert image.get_clim() == pytest.approx(expected)
    assert (image.colorbar.vmin, image.colorbar.vmax) == pytest.approx(expected)
    np.testing.assert_array_equal(image.get_array().reshape(original.shape), original.values)
    xr.testing.assert_identical(box_feature_data, original)


@pytest.mark.parametrize("robust_scale", [True, False])
@pytest.mark.parametrize("ymin, ymax", [(1, 0), (0.5, 0.5)])
def test_box_feature_rejects_invalid_color_limits(
    box_feature_data: xr.DataArray, robust_scale: bool, ymin: float, ymax: float
) -> None:
    with pytest.raises(ValueError, match="ymax must be greater than ymin"):
        box_feature_data.viz.box_feature(robust_scale=robust_scale, ymin=ymin, ymax=ymax)


def test_compute_depth_accepts_string_hole_depth_keys():
    data = xr.DataArray(
        np.array([1.0, 2.0, 3.0]),
        dims=("pix",),
        coords={"pix": [0, 1, 2], "hole": ("pix", [1, 1, 1])},
        attrs={"hole_depths": {"1": (10.0, 20.0)}},
    )

    result = compute_depth(data)

    np.testing.assert_allclose(result, [10.0, 15.0, 20.0])


def test_downhole_plot_real_depths_true_propagates_depth_error():
    data = xr.DataArray(
        np.array([1.0, 2.0, 3.0]),
        dims=("pix",),
        coords={
            "pix": [0, 1, 2],
            "hole": ("pix", [1, 1, 1]),
            "box": ("pix", [1, 1, 2]),
        },
        name="spectral_features",
    )

    with pytest.raises(ValueError, match="Depth information not available"):
        data.viz.downhole(real_depths=True)


def test_hole_display_name_handles_array_input():
    label = hole_display_name(np.array([1, 1]), {"hole_num_to_name": {1: "DDH1"}})

    assert label == "DDH1"
