import numpy as np
import pytest
import xarray as xr
from matplotlib.backends.backend_agg import FigureCanvasAgg

import refine  # noqa: F401
from refine.accessors.downhole import compute_depth
from refine.holes import hole_display_name


@pytest.fixture
def histogram_feature():
    return xr.DataArray(
        [[1, 2, 3, 4, 5, np.nan, np.inf], [2, 4, 6, np.nan, 10, 100, 100]],
        dims=("metric", "sample"),
        coords={"metric": ["position", "strength"], "feature": 11215},
    )


def test_feature_hist_counts_colors_and_markers(histogram_feature):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    before = histogram_feature.copy(deep=True)
    figure = histogram_feature.viz.feature_hist(
        bins=[1, 3, 5, 7],
        band_positions=[0, 2, 4, 6, 8, np.nan],
        xlim=(1, 7),
        vmin=0,
        vmax=10,
        figsize=(6, 3),
    )
    axes = figure.axes[0]
    np.testing.assert_allclose([bar.get_height() for bar in axes.patches], [2, 2, 1])
    np.testing.assert_allclose(
        [bar.get_facecolor() for bar in axes.patches],
        plt.get_cmap("viridis")(Normalize(0, 10)([3, 6, 10])),
    )
    assert [line.get_xdata()[0] for line in axes.lines] == [2, 4, 6]
    assert axes.get_xlim() == (1, 7)
    assert figure.axes[1].get_ylabel() == "Mean strength"
    assert not plt.fignum_exists(figure.number)
    figure.canvas.draw()
    xr.testing.assert_identical(histogram_feature, before)


def test_feature_hist_missing_strengths_and_empty_bins(histogram_feature):
    from matplotlib.colors import to_rgba

    figure = histogram_feature.viz.feature_hist(bins=[1, 2, 3, 4, 5, 6, 7])
    bars = figure.axes[0].patches
    np.testing.assert_allclose([bar.get_height() for bar in bars], [1, 1, 1, 1, 1, 0])
    for index in (3, 5):
        np.testing.assert_allclose(bars[index].get_facecolor(), to_rgba("lightgray"))


@pytest.mark.parametrize("strength", [np.nan, np.inf, 5.0])
def test_feature_hist_no_strength_or_constant_strength(histogram_feature, strength):
    data = histogram_feature.copy(deep=True)
    data.loc[{"metric": "strength"}] = strength
    figure = data.viz.feature_hist(bins=3)
    figure.canvas.draw()
    assert len(figure.axes[0].patches) == 3


def test_feature_hist_lazy_data_and_singleton_feature(histogram_feature):
    eager = histogram_feature.viz.feature_hist(bins=3)
    lazy = histogram_feature.expand_dims(feature=[11215]).chunk({"sample": 2})
    actual = lazy.viz.feature_hist(bins=3)
    for expected_bar, actual_bar in zip(
        eager.axes[0].patches, actual.axes[0].patches, strict=True
    ):
        assert actual_bar.get_height() == expected_bar.get_height()
        np.testing.assert_allclose(
            actual_bar.get_facecolor(), expected_bar.get_facecolor()
        )
    assert lazy.chunks is not None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bins": 0},
        {"bins": [1, 1, 3]},
        {"bins": [1, np.inf]},
        {"vmin": np.nan},
        {"vmax": np.inf},
        {"vmin": 10, "vmax": 0},
        {"xlim": (3, 1)},
        {"xlim": (1, np.inf)},
    ],
)
def test_feature_hist_invalid_options(histogram_feature, kwargs):
    with pytest.raises(ValueError):
        histogram_feature.viz.feature_hist(**kwargs)


def test_feature_hist_requires_metrics_and_one_feature(histogram_feature):
    with pytest.raises(ValueError, match="metrics"):
        histogram_feature.sel(metric="position").viz.feature_hist()
    with pytest.raises(ValueError, match="single feature"):
        histogram_feature.expand_dims(feature=[1, 2]).viz.feature_hist()
    with pytest.raises(ValueError, match="No valid"):
        histogram_feature.where(False).viz.feature_hist()


@pytest.fixture
def overlay_box():
    return xr.Dataset(
        {
            "reflectance": (
                ("line", "sample", "wl"),
                np.linspace(0.1, 0.9, 36).reshape(3, 4, 3),
            ),
            "mask": (("line", "sample"), np.ones((3, 4), dtype=bool)),
            "roi": (
                ("line", "sample"),
                np.array([[0, 1, 1, 0], [0, 1, 2, 2], [0, 0, 2, 2]]),
            ),
        },
        coords={"wl": [450, 550, 650], "fname": "example", "box": 1},
    )


def test_box_overlay_full_mask_has_closed_image_edge_boundary(overlay_box):
    original = overlay_box.copy(deep=True)
    figure = overlay_box.viz.box_overlay("mask", height=2)
    axes = figure.axes[0]
    path = axes.collections[0].get_paths()[0]
    np.testing.assert_array_equal(path.vertices[0], path.vertices[-1])
    np.testing.assert_allclose(path.vertices.min(axis=0), [0, 0])
    np.testing.assert_allclose(path.vertices.max(axis=0), [4, 3])
    assert axes.get_ylim() == (3, 0)
    assert axes.get_legend() is None
    np.testing.assert_allclose(
        axes.images[0].get_array(), original.reflectance.values[:, :, ::-1]
    )
    xr.testing.assert_identical(overlay_box, original)


@pytest.mark.parametrize("samples", [2, 3, 4])
@pytest.mark.parametrize("shallow_end", ["top", "bottom"])
@pytest.mark.parametrize("plot", ["rgb", "feature", "overlay"])
@pytest.mark.parametrize("orient", [False, True])
@pytest.mark.parametrize("clean", [False, True])
def test_box_plots_restore_original_orientation(
    overlay_box, samples, shallow_end, plot, orient, clean
):
    source = overlay_box.isel(sample=slice(0, samples)).assign_coords(
        line=np.arange(3), sample=np.arange(samples)
    )
    source["spectral_features"] = source.reflectance.mean("wl").assign_coords(
        feature=2200, metric="strength"
    )
    oriented = source.core.orient_ds(shallow_end=shallow_end) if orient else source
    before = oriented.copy(deep=True)

    def draw(box, **kwargs):
        if plot == "rgb":
            return box.reflectance.viz.box_rgb(rows_per_inch=2, clean=clean, **kwargs)
        if plot == "feature":
            return box.spectral_features.viz.box_feature(
                rows_per_inch=2, clean=clean, **kwargs
            )
        return box.viz.box_overlay(
            "roi", fill=True, rows_per_inch=2, clean=clean, **kwargs
        )

    expected = draw(source)
    restored = draw(oriented, original_orientation=True)
    default = draw(oriented)
    current = draw(oriented, original_orientation=False)
    np.testing.assert_allclose(restored.get_size_inches(), [samples / 2, 1.5])
    for reference, actual in ((expected, restored), (default, current)):
        reference_axes, actual_axes = reference.axes[0], actual.axes[0]
        assert actual_axes.get_xlim() == pytest.approx(reference_axes.get_xlim())
        assert actual_axes.get_ylim() == pytest.approx(reference_axes.get_ylim())
        for reference_image, actual_image in zip(
            reference_axes.images, actual_axes.images, strict=True
        ):
            np.testing.assert_allclose(
                actual_image.get_array(), reference_image.get_array()
            )
        for reference_mesh, actual_mesh in zip(
            reference_axes.collections, actual_axes.collections, strict=True
        ):
            np.testing.assert_allclose(
                actual_mesh.get_array(), reference_mesh.get_array()
            )
            for reference_path, actual_path in zip(
                reference_mesh.get_paths(), actual_mesh.get_paths(), strict=True
            ):
                np.testing.assert_allclose(
                    actual_path.vertices, reference_path.vertices
                )
    restored.canvas.draw()
    xr.testing.assert_identical(oriented, before)


@pytest.mark.parametrize("plot", ["rgb", "feature", "overlay-mask", "overlay-roi"])
@pytest.mark.parametrize("clean", [False, True])
@pytest.mark.parametrize("yincrease", [False, True])
def test_box_plots_clean_mode(overlay_box, plot, clean, yincrease):
    source = overlay_box.isel(sample=slice(0, 2))
    source["spectral_features"] = source.reflectance.mean("wl").assign_coords(
        feature=2200, metric="strength"
    )
    before = source.copy(deep=True)

    def draw(**kwargs):
        if plot == "rgb":
            return source.reflectance.viz.box_rgb(
                height=2, yincrease=yincrease, **kwargs
            )
        if plot == "feature":
            return source.spectral_features.viz.box_feature(
                height=2, yincrease=yincrease, **kwargs
            )
        variable = "mask" if plot == "overlay-mask" else "roi"
        return source.viz.box_overlay(
            variable,
            height=2,
            yincrease=yincrease,
            fill=True,
            horizontal=True,
            **kwargs,
        )

    default = draw()
    figure = draw(clean=clean)
    axes = figure.axes[0]
    reference = default.axes[0]

    assert axes.axison is not clean
    assert axes.get_title() == ("" if clean else reference.get_title())
    assert axes.get_xlabel() == ("" if clean else reference.get_xlabel())
    assert axes.get_ylabel() == ("" if clean else reference.get_ylabel())
    assert not axes.texts
    assert len(figure.axes) == (2 if plot == "feature" and not clean else 1)
    if plot == "overlay-roi":
        assert (axes.get_legend() is None) is clean
    else:
        assert axes.get_legend() is None
    assert axes.get_xlim() == pytest.approx(reference.get_xlim())
    assert axes.get_ylim() == pytest.approx(reference.get_ylim())
    np.testing.assert_allclose(figure.get_size_inches(), default.get_size_inches())
    for image, expected in zip(axes.images, reference.images, strict=True):
        np.testing.assert_array_equal(image.get_array(), expected.get_array())
        assert image.get_clim() == expected.get_clim()
    for collection, expected in zip(
        axes.collections, reference.collections, strict=True
    ):
        np.testing.assert_array_equal(collection.get_array(), expected.get_array())
        assert collection.get_clim() == expected.get_clim()
        np.testing.assert_array_equal(
            collection.get_facecolor(), expected.get_facecolor()
        )
        for path, expected_path in zip(
            collection.get_paths(), expected.get_paths(), strict=True
        ):
            np.testing.assert_array_equal(path.vertices, expected_path.vertices)
    if plot == "feature" and clean:
        assert axes.collections[0].colorbar is None
        assert axes.get_position().width > reference.get_position().width
    figure.canvas.draw()
    xr.testing.assert_identical(source, before)


def test_box_overlay_restores_before_horizontal_rotation_without_padding(overlay_box):
    source = overlay_box.isel(sample=slice(0, 2)).assign_coords(
        original_lines=30, original_samples=20
    )
    oriented = source.core.orient_ds(shallow_end="bottom")
    expected = source.viz.box_overlay("roi", fill=True, horizontal=True)
    restored = oriented.viz.box_overlay(
        "roi", fill=True, horizontal=True, original_orientation=True
    )
    np.testing.assert_allclose(restored.get_size_inches(), expected.get_size_inches())
    for reference, actual in zip(
        expected.axes[0].images, restored.axes[0].images, strict=True
    ):
        np.testing.assert_array_equal(actual.get_array(), reference.get_array())


def test_box_overlay_mean_fallback_and_categorical_legend(overlay_box):
    box = overlay_box.assign_coords(wl=[1000, 1500, 2000])
    figure = box.viz.box_overlay(
        "roi", height=2, colors={2: "red"}, class_names={2: "Core"}
    )
    axes = figure.axes[0]
    image = axes.images[0]
    np.testing.assert_allclose(image.get_array(), box.reflectance.mean("wl"))
    assert image.get_clim() == pytest.approx(
        np.percentile(box.reflectance.mean("wl"), [2, 98])
    )
    assert [text.get_text() for text in axes.get_legend().get_texts()] == ["1", "Core"]
    assert len(axes.collections) == 2
    assert axes.collections[1].get_edgecolor()[0] == pytest.approx([1, 0, 0, 1])
    with pytest.raises(ValueError, match="not in range"):
        box.viz.box_overlay("roi", background="rgb")


@pytest.mark.parametrize("yincrease", [False, True])
@pytest.mark.parametrize("background", ["rgb", "mean"])
def test_box_overlay_horizontal_rotates_background_and_labels(
    overlay_box, yincrease, background
):
    box = overlay_box.isel(sample=slice(0, 2))
    original = box.copy(deep=True)
    unrotated = box.viz.box_overlay(
        "roi", fill=True, height=2, background=background, yincrease=yincrease
    )
    rotated = box.viz.box_overlay(
        "roi",
        fill=True,
        height=2,
        background=background,
        yincrease=yincrease,
        horizontal=True,
    )
    turns = -1 if yincrease else 1
    for before, after in zip(
        unrotated.axes[0].images, rotated.axes[0].images, strict=True
    ):
        np.testing.assert_array_equal(
            after.get_array(), np.rot90(before.get_array(), k=turns)
        )
        original_top = -1 if yincrease else 0
        np.testing.assert_array_equal(
            after.get_array()[original_top, 0], before.get_array()[original_top, -1]
        )
        assert after.get_extent() == [0, 3, 0, 2]
    np.testing.assert_allclose(rotated.get_size_inches(), [3, 2])
    assert rotated.axes[0].get_xlabel() == "line"
    assert rotated.axes[0].get_ylabel() == "sample"
    for before, after in zip(
        unrotated.axes[0].collections, rotated.axes[0].collections, strict=True
    ):
        vertices = before.get_paths()[0].vertices
        expected = (
            np.column_stack((vertices[:, 1], 2 - vertices[:, 0]))
            if not yincrease
            else np.column_stack((3 - vertices[:, 1], vertices[:, 0]))
        )
        actual = after.get_paths()[0].vertices
        for vertex in actual:
            assert np.any(np.all(np.isclose(expected, vertex), axis=1))
    rotated.canvas.draw()
    xr.testing.assert_identical(box, original)


def test_box_overlay_horizontal_preserves_landscape_and_uses_rotated_sizing(
    overlay_box,
):
    normal = overlay_box.viz.box_overlay("mask", height=2)
    horizontal = overlay_box.viz.box_overlay("mask", horizontal=True, height=2)
    np.testing.assert_array_equal(
        normal.axes[0].images[0].get_array(), horizontal.axes[0].images[0].get_array()
    )
    np.testing.assert_allclose(normal.get_size_inches(), horizontal.get_size_inches())
    portrait = overlay_box.isel(sample=slice(0, 2))
    scaled = portrait.viz.box_overlay("mask", horizontal=True, rows_per_inch=2)
    np.testing.assert_allclose(scaled.get_size_inches(), [1.5, 1])
    custom = portrait.viz.box_overlay("mask", horizontal=True, height=2, aspect_ratio=4)
    np.testing.assert_allclose(custom.get_size_inches(), [8, 2])


@pytest.mark.parametrize("variable", ["mask", "roi"])
@pytest.mark.parametrize("alpha", [0, 0.25, 1])
def test_box_overlay_fill_colors_and_opacity(overlay_box, variable, alpha):
    overlay_box["mask"].values[1, 1] = False
    original = overlay_box.copy(deep=True)
    figure = overlay_box.viz.box_overlay(
        variable,
        fill=True,
        alpha=alpha,
        color="red",
        colors={1: "red", 2: "blue"},
        height=2,
    )
    axes = figure.axes[0]
    fill_image = axes.images[1]
    rgba = fill_image.get_array()
    labels = overlay_box[variable].values
    selected = labels != 0
    np.testing.assert_array_equal(rgba[:, :, 3], np.where(selected, alpha, 0))
    np.testing.assert_allclose(
        rgba[labels == 1],
        np.tile([1, 0, 0, alpha], (np.sum(labels == 1), 1)),
    )
    if variable == "roi":
        np.testing.assert_allclose(
            rgba[labels == 2],
            np.tile([0, 0, 1, alpha], (np.sum(labels == 2), 1)),
        )
        handles = axes.get_legend().legend_handles
        assert handles[0].get_facecolor() == pytest.approx((1, 0, 0, alpha))
        assert handles[0].get_edgecolor() == pytest.approx((1, 0, 0, 1))
    else:
        assert axes.get_legend() is None
    for boundary in axes.collections:
        assert np.all(boundary.get_edgecolor()[:, 3] == 1)
        assert boundary.get_zorder() > fill_image.get_zorder()
    assert fill_image.get_extent() == axes.images[0].get_extent()
    figure.canvas.draw()
    xr.testing.assert_identical(overlay_box, original)


def test_box_overlay_fill_default_alpha_and_explicit_disable(overlay_box):
    filled = overlay_box.viz.box_overlay("roi", fill=True, height=2)
    assert filled.axes[0].images[1].get_array()[0, 1, 3] == 1
    outlines = overlay_box.viz.box_overlay("roi", fill=False, height=2)
    assert len(outlines.axes[0].images) == 1


@pytest.mark.parametrize("variable", ["mask", "roi"])
def test_box_overlay_empty_fill_is_transparent(overlay_box, variable):
    overlay_box[variable] = xr.zeros_like(overlay_box[variable])
    figure = overlay_box.viz.box_overlay(variable, fill=True, height=2)
    assert not np.any(figure.axes[0].images[1].get_array())
    assert not figure.axes[0].collections


@pytest.mark.parametrize("variable", ["roi", "class_prediction_hgb"])
@pytest.mark.parametrize(
    "class_names, expected",
    [
        (True, ["core", "box"]),
        (False, ["1", "2"]),
        (None, ["1", "2"]),
        ({1: "Custom core"}, ["Custom core", "2"]),
    ],
)
def test_box_overlay_class_names_metadata(overlay_box, variable, class_names, expected):
    overlay_box.attrs["roi_classes"] = {"0": "Unclassified", "1": "core", "2": "box"}
    overlay_box[variable] = overlay_box.roi
    original = overlay_box.copy(deep=True)
    figure = overlay_box.viz.box_overlay(variable, class_names=class_names, height=2)
    assert [
        text.get_text() for text in figure.axes[0].get_legend().get_texts()
    ] == expected
    xr.testing.assert_identical(overlay_box, original)


@pytest.mark.parametrize("metadata", [{}, {"1": "core"}, {1: "core"}])
def test_box_overlay_class_names_missing_metadata_falls_back_to_ids(
    overlay_box, metadata
):
    if metadata:
        overlay_box.attrs["roi_classes"] = metadata
    figure = overlay_box.viz.box_overlay("roi", class_names=True, height=2)
    assert [text.get_text() for text in figure.axes[0].get_legend().get_texts()] == (
        ["core", "2"] if metadata else ["1", "2"]
    )


@pytest.mark.parametrize("variable", ["mask", "roi"])
def test_box_overlay_empty_regions_have_no_boundaries(overlay_box, variable):
    overlay_box[variable] = xr.zeros_like(overlay_box[variable])
    figure = overlay_box.viz.box_overlay(variable, height=2)
    assert not figure.axes[0].collections
    assert figure.axes[0].get_legend() is None
    figure.canvas.draw()


def test_box_overlay_mean_ignores_nonfinite_bands(overlay_box):
    overlay_box.reflectance.values[0, 0] = [np.nan, 0.4, np.inf]
    overlay_box.reflectance.values[0, 1] = np.nan
    original = overlay_box.copy(deep=True)
    figure = overlay_box.viz.box_overlay("mask", background="mean", height=2)
    image = figure.axes[0].images[0]
    assert image.get_array()[0, 0] == pytest.approx(0.4)
    assert np.ma.getmaskarray(image.get_array())[0, 1]
    finite_mean = np.asarray(image.get_array().compressed())
    assert image.get_clim() == pytest.approx(np.percentile(finite_mean, [2, 98]))
    figure.canvas.draw()
    xr.testing.assert_identical(overlay_box, original)


@pytest.mark.parametrize("value", [np.nan, 0.5])
def test_box_overlay_mean_handles_all_missing_or_constant_background(
    overlay_box, value
):
    overlay_box.reflectance.values[:] = value
    figure = overlay_box.viz.box_overlay("mask", background="mean", height=2)
    assert np.all(np.isfinite(figure.axes[0].images[0].get_clim()))
    figure.canvas.draw()


def test_box_overlay_integer_rgb_scaling(overlay_box):
    overlay_box["reflectance"] = (overlay_box.reflectance * 10000).astype("uint16")
    figure = overlay_box.viz.box_overlay("mask", height=2)
    np.testing.assert_allclose(
        figure.axes[0].images[0].get_array(),
        overlay_box.reflectance.values[:, :, ::-1] / 10000,
    )


def test_box_overlay_transposed_dimensions_and_orientation(overlay_box):
    figure = overlay_box.transpose("wl", "sample", "line").viz.box_overlay(
        "mask", height=2, aspect_ratio=2, yincrease=True
    )
    assert figure.axes[0].get_ylim() == (0, 3)
    np.testing.assert_allclose(figure.get_size_inches(), [4, 2])
    np.testing.assert_allclose(
        figure.axes[0].images[0].get_array(),
        overlay_box.reflectance.values[:, :, ::-1],
    )


def test_box_overlay_class_colors_are_stable_across_class_subsets(overlay_box):
    all_classes = overlay_box.viz.box_overlay("roi", height=2)
    subset = overlay_box.assign(roi=overlay_box.roi.where(overlay_box.roi == 2, 0))
    only_second = subset.viz.box_overlay("roi", height=2)
    np.testing.assert_allclose(
        all_classes.axes[0].collections[1].get_edgecolor(),
        only_second.axes[0].collections[0].get_edgecolor(),
    )
    include_zero = overlay_box.viz.box_overlay("roi", ignore_labels=(), height=2)
    assert [
        text.get_text() for text in include_zero.axes[0].get_legend().get_texts()
    ] == ["0", "1", "2"]


def test_box_overlay_mask_hole_has_inner_and_outer_boundaries(overlay_box):
    overlay_box["mask"].values[1, 1] = False
    figure = overlay_box.viz.box_overlay("mask", height=2)
    path = figure.axes[0].collections[0].get_paths()[0]
    assert np.count_nonzero(path.codes == path.MOVETO) == 2


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"background": "pca"}, "background"),
        ({"linewidth": 0}, "linewidth"),
        ({"linewidth": np.nan}, "linewidth"),
        ({"height": -1}, "height"),
        ({"aspect_ratio": 0}, "aspect_ratio"),
        ({"rows_per_inch": np.inf}, "rows_per_inch"),
        ({"alpha": -0.1}, "alpha"),
        ({"alpha": 1.1}, "alpha"),
        ({"alpha": np.nan}, "alpha"),
        ({"alpha": np.inf}, "alpha"),
        ({"background_alpha": -0.1}, "background_alpha"),
        ({"background_alpha": 1.1}, "background_alpha"),
        ({"background_alpha": np.nan}, "background_alpha"),
        ({"background_alpha": np.inf}, "background_alpha"),
        ({"mode": "unknown"}, "mode"),
        ({"vmin": np.nan}, "vmin"),
        ({"vmax": np.inf}, "vmax"),
        ({"vmin": 2, "vmax": 2}, "vmax"),
        ({"vmin": 3, "vmax": 2}, "vmax"),
    ],
)
def test_box_overlay_rejects_invalid_plot_options(overlay_box, kwargs, message):
    with pytest.raises(ValueError, match=message):
        overlay_box.viz.box_overlay("mask", **kwargs)


def test_box_overlay_rejects_invalid_data(overlay_box):
    with pytest.raises(ValueError, match="select a single box"):
        overlay_box.expand_dims(box=[1]).viz.box_overlay("mask")
    with pytest.raises(ValueError, match="Overlay must have dimensions"):
        overlay_box.assign(bad=overlay_box.roi.isel(line=0)).viz.box_overlay("bad")
    with pytest.raises(TypeError, match="boolean or integer"):
        overlay_box.assign(roi=overlay_box.roi.astype(float)).viz.box_overlay(
            "roi", mode="categorical"
        )
    with pytest.raises(KeyError):
        overlay_box.viz.box_overlay("missing")
    with pytest.raises(KeyError):
        overlay_box.drop_vars("reflectance").viz.box_overlay("mask")


@pytest.fixture
def continuous_box(overlay_box):
    values = np.arange(12, dtype=float).reshape(3, 4)
    values[0, 0] = np.nan
    values[0, 1] = np.inf
    overlay_box["ratio"] = xr.DataArray(
        values,
        dims=("line", "sample"),
        attrs={"long_name": "Band ratio", "units": "dimensionless"},
    )
    overlay_box["mask"].values[0, 0] = False
    return overlay_box


@pytest.mark.parametrize("background", [None, "rgb", "mean", "mask"])
@pytest.mark.parametrize("yincrease", [False, True])
@pytest.mark.parametrize("shallow_end", ["top", "bottom"])
def test_continuous_overlay_restores_and_rotates_both_layers(
    continuous_box, background, yincrease, shallow_end
):
    source = continuous_box.isel(sample=slice(0, 2))
    oriented = source.core.orient_ds(shallow_end=shallow_end)
    before = oriented.copy(deep=True)
    expected = source.viz.box_overlay(
        "ratio", background=background, yincrease=yincrease, height=2, alpha=1
    )
    figure = oriented.viz.box_overlay(
        "ratio",
        background=background,
        original_orientation=True,
        horizontal=True,
        yincrease=yincrease,
        height=2,
        alpha=1,
    )
    axes = figure.axes[0]
    for reference, actual in zip(expected.axes[0].images, axes.images, strict=True):
        np.testing.assert_array_equal(
            actual.get_array(),
            np.rot90(reference.get_array(), k=-1 if yincrease else 1),
        )
        np.testing.assert_array_equal(
            np.ma.getmaskarray(actual.get_array()),
            np.rot90(
                np.ma.getmaskarray(reference.get_array()), k=-1 if yincrease else 1
            ),
        )
    assert axes.get_ylim() == ((0, 2) if yincrease else (2, 0))
    FigureCanvasAgg(figure).draw()
    bounds = axes.get_window_extent()
    assert bounds.width / bounds.height == pytest.approx(3 / 2)
    xr.testing.assert_identical(oriented, before)


@pytest.mark.parametrize("background", ["auto", "rgb", "mean", "mask"])
@pytest.mark.parametrize("background_alpha", [0, 0.3, 1])
@pytest.mark.parametrize("variable", ["ratio", "roi"])
def test_box_overlay_background_alpha_is_independent(
    continuous_box, background, background_alpha, variable
):
    before = continuous_box.copy(deep=True)
    figure = continuous_box.viz.box_overlay(
        variable,
        background=background,
        background_alpha=background_alpha,
        alpha=0.6,
        fill=True,
        height=2,
    )
    background_image, foreground_image = figure.axes[0].images
    assert background_image.get_alpha() == background_alpha
    if variable == "ratio":
        assert foreground_image.get_alpha() == 0.6
    else:
        assert foreground_image.get_array()[0, 1, 3] == 0.6
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    rendered, *_ = background_image.make_image(canvas.get_renderer())
    assert rendered[:, :, 3].max() / 255 == pytest.approx(background_alpha, abs=1 / 255)
    if background == "mask":
        assert np.any(rendered[:, :, 3] == 0)
        assert not np.any(
            background_image.get_array()[continuous_box["mask"].values, 3]
        )
    xr.testing.assert_identical(continuous_box, before)


def test_continuous_overlay_color_controls_and_labels(continuous_box):
    figure = continuous_box.viz.box_overlay(
        "ratio",
        background=None,
        background_alpha=0.3,
        cmap="magma",
        vmin=2,
        vmax=10,
        alpha=0.7,
        title="Box ratio",
        height=2,
    )
    axes = figure.axes[0]
    image = axes.images[0]
    assert image.get_cmap().name == "magma"
    assert image.get_clim() == (2, 10)
    assert image.get_alpha() == 0.7
    assert axes.get_title() == "Box ratio"
    assert figure.axes[1].get_ylabel() == "Band ratio (dimensionless)"
    assert axes.get_legend() is None
    assert not axes.collections
    assert np.ma.getmaskarray(image.get_array())[0, :2].all()
    np.testing.assert_array_equal(
        image.get_array()[1:], continuous_box.ratio.values[1:]
    )


@pytest.mark.parametrize("robust", [False, True])
def test_continuous_overlay_finite_scaling_and_explicit_limit(continuous_box, robust):
    figure = continuous_box.viz.box_overlay(
        "ratio", background=None, robust_scale=robust, height=2
    )
    expected = np.percentile(np.arange(2, 12), [2, 98] if robust else [0, 100])
    assert figure.axes[0].images[0].get_alpha() == 1
    assert figure.axes[0].images[0].get_clim() == pytest.approx(expected)
    explicit = continuous_box.viz.box_overlay(
        "ratio", background=None, robust_scale=robust, vmin=0, height=2
    )
    assert explicit.axes[0].images[0].get_clim() == pytest.approx((0, expected[1]))


@pytest.mark.parametrize(
    "clean, colorbar, expected",
    [
        (False, None, True),
        (True, None, False),
        (False, False, False),
        (True, True, True),
    ],
)
def test_continuous_overlay_colorbar_independent_of_axes(
    continuous_box, clean, colorbar, expected
):
    figure = continuous_box.viz.box_overlay(
        "ratio", clean=clean, colorbar=colorbar, colorbar_label="Ratio", height=2
    )
    assert figure.axes[0].axison is not clean
    assert len(figure.axes) == (2 if expected else 1)
    if expected:
        assert figure.axes[1].get_ylabel() == "Ratio"


@pytest.mark.parametrize("variable", ["mask", "roi", "ratio"])
def test_box_overlay_without_background_needs_no_reflectance(continuous_box, variable):
    figure = continuous_box.drop_vars("reflectance").viz.box_overlay(
        variable, background=None, height=2
    )
    assert len(figure.axes[0].images) == (1 if variable == "ratio" else 0)
    figure.canvas.draw()


def test_box_overlay_mask_background_shades_only_noncore(continuous_box):
    from matplotlib.colors import to_rgba

    figure = continuous_box.drop_vars("reflectance").viz.box_overlay(
        "ratio", background="mask", height=2
    )
    background = figure.axes[0].images[0].get_array()
    np.testing.assert_allclose(background[0, 0], to_rgba("gray"))
    assert not np.any(background[continuous_box["mask"].values])
    assert len(figure.axes[0].images) == 2
    with pytest.raises(TypeError, match="boolean"):
        continuous_box.assign(
            mask=continuous_box["mask"].astype(float)
        ).viz.box_overlay("ratio", background="mask")
    with pytest.raises(KeyError):
        continuous_box.drop_vars("mask").viz.box_overlay("ratio", background="mask")


def test_box_overlay_integer_measurements_and_invalid_continuous_data(overlay_box):
    figure = overlay_box.viz.box_overlay(
        "roi", mode="continuous", background=None, robust_scale=False, height=2
    )
    np.testing.assert_array_equal(figure.axes[0].images[0].get_array(), overlay_box.roi)
    assert figure.axes[0].images[0].get_clim() == (0, 2)
    assert figure.axes[0].get_legend() is None
    with pytest.raises(TypeError, match="integer or float"):
        overlay_box.viz.box_overlay("mask", mode="continuous")
    with pytest.raises(TypeError, match="boolean or integer"):
        overlay_box.assign(roi=overlay_box.roi.astype(str)).viz.box_overlay("roi")
    with pytest.raises(ValueError, match="No finite"):
        overlay_box.assign(
            ratio=xr.full_like(overlay_box.roi, np.nan, dtype=float)
        ).viz.box_overlay("ratio")


def test_continuous_overlay_constant_values_and_inferred_limit_errors(overlay_box):
    box = overlay_box.assign(ratio=xr.full_like(overlay_box.roi, 5.0, dtype=float))
    figure = box.viz.box_overlay("ratio", height=2)
    assert figure.axes[0].images[-1].get_clim() == (4.5, 5.5)
    figure.canvas.draw()
    with pytest.raises(ValueError, match="vmax"):
        box.viz.box_overlay("ratio", vmin=6)


@pytest.mark.parametrize("shape", [(4, 2), (2, 4), (3, 3)])
@pytest.mark.parametrize("yincrease", [False, True])
def test_box_rgb_horizontal_rotation_and_sizing(shape, yincrease):
    values = np.linspace(0.1, 0.9, np.prod(shape) * 3).reshape(*shape, 3)
    source = xr.DataArray(
        values,
        dims=("line", "sample", "wl"),
        coords={"wl": [450, 550, 650]},
    )
    before = source.copy(deep=True)
    figure = source.viz.box_rgb(
        horizontal=True, rows_per_inch=2, clean=True, yincrease=yincrease
    )
    expected = values[:, :, ::-1]
    if shape[0] > shape[1]:
        expected = np.rot90(expected, k=-1 if yincrease else 1)
    axes = figure.axes[0]
    np.testing.assert_allclose(axes.collections[0].get_array(), expected)
    np.testing.assert_allclose(
        figure.get_size_inches(), [expected.shape[1] / 2, expected.shape[0] / 2]
    )
    assert (axes.get_ylim()[0] < axes.get_ylim()[1]) == yincrease
    figure.canvas.draw()
    xr.testing.assert_identical(source, before)


@pytest.mark.parametrize("shallow_end", ["top", "bottom"])
def test_box_rgb_restores_before_horizontal_rotation(overlay_box, shallow_end):
    source = overlay_box.isel(sample=slice(0, 2))
    oriented = source.core.orient_ds(shallow_end=shallow_end)
    figure = oriented.reflectance.viz.box_rgb(
        original_orientation=True, horizontal=True, height=2, aspect_ratio=4
    )
    np.testing.assert_allclose(
        figure.axes[0].collections[0].get_array(),
        np.rot90(source.reflectance.values[:, :, ::-1]),
    )
    np.testing.assert_allclose(figure.get_size_inches(), [8, 2])


@pytest.mark.parametrize("clean", [False, True])
@pytest.mark.parametrize("yincrease", [False, True])
def test_dataset_box_rgb_restores_dataset_orientation_and_forwards_options(
    overlay_box, clean, yincrease
):
    source = overlay_box.isel(sample=slice(0, 2)).assign_coords(hole=1)
    source.attrs["hole_num_to_name"] = {1: "Example hole"}
    oriented = source.core.orient_ds(shallow_end="bottom")
    oriented["reflectance"].attrs = {}
    before = oriented.copy(deep=True)
    figure = oriented.viz.box_rgb(
        original_orientation=True,
        horizontal=True,
        height=2,
        aspect_ratio=4,
        yincrease=yincrease,
        clean=clean,
    )
    expected = np.rot90(source.reflectance.values[:, :, ::-1], k=-1 if yincrease else 1)
    axes = figure.axes[0]
    np.testing.assert_allclose(axes.collections[0].get_array(), expected)
    np.testing.assert_allclose(figure.get_size_inches(), [8, 2])
    assert (axes.get_ylim()[0] < axes.get_ylim()[1]) == yincrease
    assert axes.axison is not clean
    assert ("Example hole" in axes.get_title()) is not clean
    figure.canvas.draw()
    xr.testing.assert_identical(oriented, before)


@pytest.mark.parametrize("variable_alias", [None, "Reflectance hole"])
def test_dataset_box_rgb_metadata_precedence_and_default_rendering(
    overlay_box, variable_alias
):
    box = overlay_box.assign_coords(hole=1)
    box.attrs["hole_num_to_name"] = {1: "Dataset hole"}
    if variable_alias is not None:
        box.reflectance.attrs["hole_num_to_name"] = {1: variable_alias}
    before = box.copy(deep=True)
    figure = box.viz.box_rgb(rows_per_inch=2)
    reference = box.reflectance.viz.box_rgb(rows_per_inch=2)
    assert (variable_alias or "Dataset hole") in figure.axes[0].get_title()
    np.testing.assert_allclose(figure.get_size_inches(), reference.get_size_inches())
    np.testing.assert_array_equal(
        figure.axes[0].collections[0].get_array(),
        reference.axes[0].collections[0].get_array(),
    )
    xr.testing.assert_identical(box, before)


def test_dataset_box_rgb_requires_reflectance_single_box_and_visible_bands(overlay_box):
    with pytest.raises(KeyError, match="reflectance"):
        overlay_box.drop_vars("reflectance").viz.box_rgb()
    with pytest.raises(ValueError, match="select a single box"):
        overlay_box.expand_dims(box=[1, 2]).viz.box_rgb()
    with pytest.raises(ValueError, match="dimensions"):
        overlay_box.isel(line=0).viz.box_rgb()
    with pytest.raises(ValueError, match="not in range"):
        overlay_box.assign_coords(wl=[1000, 1500, 2000]).viz.box_rgb()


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
@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_downhole_depth_unit_labels_without_converting_depth(
    kwargs, expected_label, orientation
):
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

    figure = data.viz.downhole(orientation=orientation, **kwargs)

    axes = figure.axes[0]
    vertical = orientation == "vertical"
    assert (axes.get_ylabel() if vertical else axes.get_xlabel()) == expected_label
    np.testing.assert_array_equal(
        axes.lines[0].get_ydata() if vertical else axes.lines[0].get_xdata(),
        data.depth.values,
    )


@pytest.fixture
def downhole_trace():
    return xr.DataArray(
        [-2.0, -1.0, np.nan, 2.0, 3.0],
        dims=("pix",),
        coords={
            "pix": np.arange(5),
            "hole": ("pix", [1] * 5),
            "box": ("pix", [1, 1, 2, 2, 3]),
            "depth": ("pix", [10.0, 11.0, 12.0, 13.0, 14.0]),
        },
        attrs={"fname": {1: "one.hdr", 2: "two.hdr", 3: "three.hdr"}},
        name="spectral_features",
    )


def test_downhole_defaults_to_vertical_without_fill(downhole_trace):
    axes = downhole_trace.viz.downhole().axes[0]
    np.testing.assert_array_equal(axes.lines[0].get_xdata(), downhole_trace.values)
    np.testing.assert_array_equal(axes.lines[0].get_ydata(), downhole_trace.depth)
    assert axes.get_xlabel() == downhole_trace.name
    assert axes.get_ylabel() == "Depth (m)"
    assert axes.yaxis_inverted()
    assert not axes.collections


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
@pytest.mark.parametrize("value_label", [None, "Feature position (nm)", ""])
def test_downhole_value_axis_label(downhole_trace, orientation, value_label):
    original = downhole_trace.copy(deep=True)
    axes = downhole_trace.viz.downhole(
        orientation=orientation, value_label=value_label, window=2
    ).axes[0]
    vertical = orientation == "vertical"
    expected = downhole_trace.name if value_label is None else value_label
    assert (axes.get_xlabel() if vertical else axes.get_ylabel()) == expected
    assert (axes.get_ylabel() if vertical else axes.get_xlabel()) == "Depth (m)"
    xr.testing.assert_identical(downhole_trace, original)


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
@pytest.mark.parametrize("real_depths", [True, False])
def test_downhole_layout_and_annotations(downhole_trace, orientation, real_depths):
    original = downhole_trace.copy(deep=True)
    figure = downhole_trace.viz.downhole(
        orientation=orientation,
        real_depths=real_depths,
        print_fnames=True,
        figsize=(7, 12),
    )
    axes = figure.axes[0]
    vertical = orientation == "vertical"
    np.testing.assert_array_equal(
        axes.lines[0].get_xdata() if vertical else axes.lines[0].get_ydata(),
        downhole_trace.values,
    )
    np.testing.assert_array_equal(
        axes.lines[0].get_ydata() if vertical else axes.lines[0].get_xdata(),
        downhole_trace.depth if real_depths else np.arange(5),
    )
    assert axes.yaxis_inverted() == vertical
    assert not axes.xaxis_inverted()
    assert (axes.get_xlabel() if vertical else axes.get_ylabel()) == original.name
    if not real_depths:
        assert (axes.get_ylabel() if vertical else axes.get_xlabel()) == "Corebox"
        np.testing.assert_array_equal(
            axes.get_yticks() if vertical else axes.get_xticks(), [0, 2, 4]
        )
        labels = axes.get_yticklabels() if vertical else axes.get_xticklabels()
        assert [label.get_text() for label in labels] == ["1", "2", "3"]
    assert axes.texts[0].get_text() == "files:\none.hdr\ntwo.hdr\nthree.hdr"
    np.testing.assert_allclose(figure.get_size_inches(), [7, 12])
    figure.canvas.draw()
    xr.testing.assert_identical(downhole_trace, original)


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
@pytest.mark.parametrize("fill_alpha", [0.0, 0.4, 1.0])
def test_downhole_fill_geometry_color_and_gaps(downhole_trace, orientation, fill_alpha):
    from matplotlib.colors import to_rgba

    original = downhole_trace.copy(deep=True)
    axes = downhole_trace.viz.downhole(
        orientation=orientation, fill=True, fill_alpha=fill_alpha
    ).axes[0]
    line = axes.lines[0]
    area = axes.collections[0]
    baseline = axes.get_xlim()[0] if orientation == "vertical" else axes.get_ylim()[0]
    np.testing.assert_allclose(
        area.get_facecolor()[0], to_rgba(line.get_color(), alpha=fill_alpha)
    )
    assert line.get_alpha() in (None, 1.0)
    paths = area.get_paths()
    assert len(paths) == 2
    for path, depths, values in zip(
        paths, ([10, 11], [13, 14]), ([-2, -1], [2, 3]), strict=True
    ):
        vertices = path.vertices
        if orientation == "vertical":
            vertices = vertices[:, ::-1]
        assert set(vertices[:, 0]) == set(depths)
        for depth, value in zip(depths, values, strict=True):
            assert np.any(np.all(vertices == [depth, baseline], axis=1))
            assert np.any(np.all(vertices == [depth, value], axis=1))
    xr.testing.assert_identical(downhole_trace, original)


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
@pytest.mark.parametrize("real_depths, expected_gap", [(True, -0.25), (False, 0.5)])
def test_downhole_interpolates_trace_and_fill(
    downhole_trace, orientation, real_depths, expected_gap
):
    data = downhole_trace.assign_coords(depth=("pix", [10, 11, 12, 15, 20]))
    original = data.copy(deep=True)
    axes = data.viz.downhole(
        orientation=orientation,
        real_depths=real_depths,
        interpolate_gaps=True,
        fill=True,
    ).axes[0]
    vertical = orientation == "vertical"
    expected = [-2, -1, expected_gap, 2, 3]
    np.testing.assert_allclose(
        axes.lines[0].get_xdata() if vertical else axes.lines[0].get_ydata(),
        expected,
    )
    depths = original.depth.values if real_depths else np.arange(5)
    np.testing.assert_array_equal(
        axes.lines[0].get_ydata() if vertical else axes.lines[0].get_xdata(), depths
    )
    paths = axes.collections[0].get_paths()
    assert len(paths) == 1
    vertices = paths[0].vertices[:, ::-1] if vertical else paths[0].vertices
    for depth, value in zip(depths, expected, strict=True):
        assert np.any(np.all(vertices == [depth, value], axis=1))
    xr.testing.assert_identical(data, original)


def test_downhole_interpolates_after_smoothing(downhole_trace):
    data = downhole_trace.copy(data=np.array([0, np.nan, np.nan, np.nan, 10]))
    original = data.copy(deep=True)
    axes = data.viz.downhole(window=3, interpolate_gaps=True).axes[0]
    np.testing.assert_allclose(axes.lines[0].get_xdata(), [0, 0, 5, 10, 10])
    xr.testing.assert_identical(data, original)


@pytest.mark.parametrize(
    "values, expected",
    [
        ([np.nan, 0, np.nan, 10, np.nan], [np.nan, 0, 5, 10, np.nan]),
        ([np.nan] * 5, [np.nan] * 5),
        ([np.nan, np.nan, 5, np.nan, np.nan], [np.nan, np.nan, 5, np.nan, np.nan]),
    ],
)
def test_downhole_interpolation_does_not_extrapolate(downhole_trace, values, expected):
    data = downhole_trace.copy(data=np.array(values))
    axes = data.viz.downhole(interpolate_gaps=True).axes[0]
    np.testing.assert_allclose(axes.lines[0].get_xdata(), expected)


@pytest.mark.parametrize(
    "depths, values, expected",
    [
        ([10, 11, 11, 13, 14], [-2, -1, np.nan, 2, 3], [-2, -1, -1, 2, 3]),
        ([10, 11, 11, 13, 15], [0, 2, 4, np.nan, 8], [0, 2, 4, 6, 8]),
        ([10, 11, 11, 13, 15], [0, np.nan, np.nan, 6, 8], [0, 2, 2, 6, 8]),
        ([10, 11, 11, 11, 14], [0, 2, np.nan, 6, 8], [0, 2, 4, 6, 8]),
        ([11] * 5, [np.nan, 2, np.nan, 6, np.nan], [np.nan, 2, 4, 6, np.nan]),
    ],
)
@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_downhole_interpolation_allows_repeated_depths(
    downhole_trace, depths, values, expected, orientation
):
    data = downhole_trace.copy(data=np.array(values, dtype=float)).assign_coords(
        depth=("pix", depths)
    )
    original = data.copy(deep=True)
    axes = data.viz.downhole(
        interpolate_gaps=True, orientation=orientation, fill=True
    ).axes[0]
    vertical = orientation == "vertical"
    np.testing.assert_allclose(
        axes.lines[0].get_xdata() if vertical else axes.lines[0].get_ydata(),
        expected,
    )
    np.testing.assert_array_equal(
        axes.lines[0].get_ydata() if vertical else axes.lines[0].get_xdata(), depths
    )
    assert len(axes.collections[0].get_paths()) == 1
    xr.testing.assert_identical(data, original)


@pytest.mark.parametrize(
    "depths",
    [
        [14, 13, 12, 11, 10],
        np.array([14, 13, 12, 11, 10], dtype=np.uint64),
        [10, 11, np.nan, 13, 14],
        [10, 11, 12, 13, np.inf],
    ],
)
def test_downhole_interpolation_rejects_invalid_depths(downhole_trace, depths):
    data = downhole_trace.assign_coords(depth=("pix", depths))
    with pytest.raises(ValueError, match="finite, non-decreasing depths"):
        data.viz.downhole(interpolate_gaps=True)


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
@pytest.mark.parametrize("window", [None, 2])
def test_downhole_fill_preserves_trace_axis_limits(downhole_trace, orientation, window):
    data = downhole_trace + 11215
    unfilled = data.viz.downhole(orientation=orientation, window=window).axes[0]
    filled = data.viz.downhole(orientation=orientation, window=window, fill=True).axes[
        0
    ]
    np.testing.assert_allclose(filled.get_xlim(), unfilled.get_xlim())
    np.testing.assert_allclose(filled.get_ylim(), unfilled.get_ylim())
    value_limits = filled.get_xlim() if orientation == "vertical" else filled.get_ylim()
    assert 11000 < value_limits[0] < value_limits[1] < 11300
    vertices = filled.collections[0].get_paths()[0].vertices
    value_index = 0 if orientation == "vertical" else 1
    assert vertices[:, value_index].min() == pytest.approx(value_limits[0])
    filled.figure.canvas.draw()


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_downhole_fill_follows_smoothed_trace(downhole_trace, orientation):
    data = downhole_trace.copy(data=np.array([1.0, 3.0, 5.0, 7.0, 9.0]))
    axes = data.viz.downhole(orientation=orientation, fill=True, window=2).axes[0]
    expected = [1, 2, 4, 6, 8]
    line = axes.lines[0]
    np.testing.assert_allclose(
        line.get_xdata() if orientation == "vertical" else line.get_ydata(), expected
    )
    vertices = axes.collections[0].get_paths()[0].vertices
    if orientation == "vertical":
        vertices = vertices[:, ::-1]
    for depth, value in zip(data.depth.values, expected, strict=True):
        assert np.any(np.all(vertices == [depth, value], axis=1))


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"orientation": "diagonal"}, "orientation"),
        ({"fill_alpha": -0.1}, "fill_alpha"),
        ({"fill_alpha": 1.1}, "fill_alpha"),
        ({"fill_alpha": np.nan}, "fill_alpha"),
        ({"fill_alpha": np.inf}, "fill_alpha"),
    ],
)
def test_downhole_rejects_invalid_plot_options(downhole_trace, kwargs, message):
    with pytest.raises(ValueError, match=message):
        downhole_trace.viz.downhole(**kwargs)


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
@pytest.mark.parametrize("clean", [False, True])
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
    clean: bool,
    limits: dict[str, float | None],
) -> None:
    original = box_feature_data.copy(deep=True)
    expected = np.percentile(original.values, [2, 98] if robust_scale else [0, 100])
    for index, bound in enumerate(("ymin", "ymax")):
        if limits.get(bound) is not None:
            expected[index] = limits[bound]

    figure = box_feature_data.viz.box_feature(
        height=2, aspect_ratio=1, robust_scale=robust_scale, clean=clean, **limits
    )

    image = figure.axes[0].collections[0]
    assert image.get_clim() == pytest.approx(expected)
    if clean:
        assert image.colorbar is None
    else:
        assert (image.colorbar.vmin, image.colorbar.vmax) == pytest.approx(expected)
    np.testing.assert_array_equal(
        image.get_array().reshape(original.shape), original.values
    )
    xr.testing.assert_identical(box_feature_data, original)


@pytest.mark.parametrize("robust_scale", [True, False])
@pytest.mark.parametrize("ymin, ymax", [(1, 0), (0.5, 0.5)])
def test_box_feature_rejects_invalid_color_limits(
    box_feature_data: xr.DataArray, robust_scale: bool, ymin: float, ymax: float
) -> None:
    with pytest.raises(ValueError, match="ymax must be greater than ymin"):
        box_feature_data.viz.box_feature(
            robust_scale=robust_scale, ymin=ymin, ymax=ymax
        )


@pytest.mark.parametrize("shape", [(4, 2), (2, 4), (3, 3)])
@pytest.mark.parametrize("clean", [False, True])
@pytest.mark.parametrize("yincrease", [False, True])
def test_box_feature_horizontal(shape, clean, yincrease):
    source = xr.DataArray(
        np.arange(np.prod(shape)).reshape(shape),
        dims=("line", "sample"),
        coords={"fname": "example", "box": 1, "feature": 799, "metric": "strength"},
    )
    before = source.copy(deep=True)
    figure = source.viz.box_feature(
        horizontal=True, rows_per_inch=2, clean=clean, yincrease=yincrease
    )
    expected = np.rot90(source.values) if shape[0] > shape[1] else source.values
    axes = figure.axes[0]
    np.testing.assert_array_equal(axes.collections[0].get_array(), expected)
    np.testing.assert_allclose(
        figure.get_size_inches(), [expected.shape[1] / 2, expected.shape[0] / 2]
    )
    assert (axes.get_ylim()[0] < axes.get_ylim()[1]) == yincrease
    xr.testing.assert_identical(source, before)


@pytest.mark.parametrize("shallow_end", ["top", "bottom"])
def test_box_feature_restores_before_horizontal_rotation(overlay_box, shallow_end):
    source = overlay_box.isel(sample=slice(0, 2))
    source["spectral_features"] = source.reflectance.mean("wl").assign_coords(
        feature=799, metric="strength"
    )
    oriented = source.core.orient_ds(shallow_end=shallow_end)
    before = oriented.copy(deep=True)
    figure = oriented.spectral_features.viz.box_feature(
        original_orientation=True, horizontal=True, height=2, aspect_ratio=4
    )
    np.testing.assert_array_equal(
        figure.axes[0].collections[0].get_array(),
        np.rot90(source.spectral_features.values),
    )
    np.testing.assert_allclose(figure.get_size_inches(), [8, 2])
    xr.testing.assert_identical(oriented, before)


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
