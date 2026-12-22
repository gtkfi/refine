import numpy as np
import pandas as pd
import pytest
import xarray as xr

from refine.accessors.spectral import (
    quadratic_fit_chunk,
    quadratic_vertex,
    remove_continuum_chunk,
)


@pytest.mark.parametrize(
    "wavelengths",
    [(2190.0, 2200.0, 2210.0), (2191.0, 2200.0, 2212.0)],
    ids=["equal-spacing", "unequal-spacing"],
)
@pytest.mark.parametrize(
    "expected_position",
    [2198.0, 2200.0, 2202.0],
    ids=["left-of-center", "at-center", "right-of-center"],
)
def test_quadratic_vertex_recovers_known_parabola(
    wavelengths: tuple[float, float, float], expected_position: float
) -> None:
    wl = np.array(wavelengths, dtype=np.float64)
    expected_reflectance = 0.8
    spectrum = 0.001 * (wl - expected_position) ** 2 + expected_reflectance

    assert np.argmin(spectrum) == 1
    position, reflectance, valid = quadratic_vertex(wl, spectrum, 1)

    assert valid
    assert position == pytest.approx(expected_position, rel=0, abs=1e-8)
    assert reflectance == pytest.approx(expected_reflectance, rel=0, abs=1e-10)


def test_quadratic_fit_chunk_recovers_known_parabola_positions_and_depths() -> None:
    wl = np.array([2180.0, 2191.0, 2200.0, 2212.0, 2225.0])
    expected_positions = np.array([[[2193.0, 2214.0]]])
    vertex_reflectances = np.array([[[0.7, 0.85]]])
    spectra = (
        0.0001 * (wl - expected_positions[..., np.newaxis]) ** 2
        + vertex_reflectances[..., np.newaxis]
    )
    mask = np.ones(expected_positions.shape, dtype=np.bool_)

    positions, depths = quadratic_fit_chunk(
        spectra, mask, wl, has_mask=False, min_strength=-1.0
    )

    assert positions.shape == expected_positions.shape
    assert depths.shape == expected_positions.shape
    np.testing.assert_allclose(positions, expected_positions, rtol=0, atol=1e-8)
    np.testing.assert_allclose(depths, 1.0 - vertex_reflectances, rtol=0, atol=1e-10)


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("peak", [False, True])
@pytest.mark.parametrize("policy", ["nan", "zero"])
def test_fit_quadratic_non_detection_policy(lazy, peak, policy):
    spectra = np.array([
        [1.0, 0.8, 1.0],
        [1.0, 1.0, 1.0],
        [0.7, 0.8, 1.0],
        [1.0, 0.8, 0.7],
        [1.0, 0.95, 1.0],
        [1.0, 0.8, 1.0],
    ])
    if peak:
        spectra = 1.0 - spectra
    dataset = xr.Dataset(
        {
            "continuum_removed": (("box", "line", "sample", "wl"), spectra[None, None]),
            "mask": (("box", "line", "sample"), [[[True] * 5 + [False]]]),
        },
        coords={"wl": [-1.0, 0.0, 1.0]},
    )
    before = dataset.copy(deep=True)
    if lazy:
        dataset = dataset.chunk({"sample": 2, "wl": -1})
    result = dataset.spectral.fit_quadratic(
        min_strength=0.1, peak=peak, non_detection=policy
    )
    assert (result.feature_strength.chunks is not None) == lazy
    assert result.feature_strength.attrs["non_detection"] == policy
    result = result.compute()
    missing = 0.0 if policy == "zero" else np.nan
    np.testing.assert_allclose(
        result.feature_strength.values.ravel(),
        [0.2, missing, missing, missing, missing, np.nan],
    )
    np.testing.assert_allclose(
        result.feature_position.values.ravel(), [0.0] + [np.nan] * 5
    )
    xr.testing.assert_equal(result["mask"], before["mask"])
    xr.testing.assert_identical(dataset.compute(), before)


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("feature_type", ["trough", "peak"])
@pytest.mark.parametrize("policy", ["nan", "zero"])
@pytest.mark.parametrize("method", ["single", "batch"])
def test_feature_non_detection_policy(tmp_path, lazy, feature_type, policy, method):
    spectra = np.array([
        [0.5, 0.5, 0.4, 0.5, 0.5],
        [0.5, 0.5, 0.5, 0.5, 0.5],
        [0.5, 0.5, 0.4, 0.5, 0.5],
    ])
    if feature_type == "peak":
        spectra = 1.0 - spectra
    dataset = xr.Dataset(
        {
            "reflectance": (("box", "line", "sample", "wl"), spectra[None, None]),
            "mask": (("box", "line", "sample"), [[[True] * 2 + [False]]]),
        },
        coords={"wl": [2180., 2190., 2200., 2210., 2220.]},
    )
    before = dataset.copy(deep=True)
    if lazy:
        dataset = dataset.chunk({"sample": 2, "wl": -1})
    if method == "single":
        result = dataset.feat.compute_feature(
            (2180, 2220), (2190, 2210), feature_type=feature_type,
            non_detection=policy,
        )
    else:
        feature_csv = tmp_path / "features.csv"
        pd.DataFrame([dict(
            feature=2200, absorption_type=feature_type,
            cr_start_nm=2180, cr_end_nm=2220,
            feature_start_nm=2190, feature_end_nm=2210, association="test",
        )]).to_csv(feature_csv, sep=";", index=False)
        result = dataset.feat.compute_features(feature_csv, non_detection=policy)
    assert (result.spectral_features.chunks is not None) == lazy
    assert result.spectral_features.attrs["non_detection"] == policy
    computed = result.compute()
    strength = 0.1 if feature_type == "peak" else 0.2
    missing = 0.0 if policy == "zero" else np.nan
    np.testing.assert_allclose(
        computed.spectral_features.sel(metric="strength").values.ravel(),
        [strength, missing, np.nan],
    )
    np.testing.assert_allclose(
        computed.spectral_features.sel(metric="position").values.ravel(),
        [2200., np.nan, np.nan],
    )
    xr.testing.assert_identical(dataset.compute(), before)
    xr.testing.assert_equal(computed["mask"], before["mask"])


@pytest.mark.parametrize("method", ["spectral", "single", "batch"])
def test_non_detection_rejects_invalid_policy(method):
    dataset = xr.Dataset(
        {"reflectance": (("box", "line", "sample", "wl"), [[[[0.5, 0.4, 0.5]]]])},
        coords={"wl": [2190., 2200., 2210.]},
    )
    with pytest.raises(ValueError, match="non_detection must be"):
        if method == "spectral":
            dataset.spectral.fit_quadratic(non_detection="invalid")
        elif method == "single":
            dataset.feat.compute_feature((2190, 2210), (2190, 2210), non_detection="invalid")
        else:
            dataset.feat.compute_features(non_detection="invalid")


@pytest.mark.parametrize("background", [-0.02, 0.0, 0.1])
def test_lower_hull_subtraction_recovers_peak(background: float) -> None:
    wl = np.array([10900.0, 11190.0, 11300.0, 11420.0, 11800.0])
    baseline = background + 0.00001 * (wl - wl[0])
    peak = np.maximum(0.0, 0.04 - 0.000001 * (wl - 11320.0) ** 2)
    spectra = (baseline + peak).reshape(1, 1, 1, -1)
    mask = np.ones((1, 1, 1), dtype=np.bool_)

    removed = remove_continuum_chunk(spectra, mask, wl, False, False)
    np.testing.assert_allclose(removed[0, 0, 0], peak, rtol=0, atol=1e-12)

    positions, heights = quadratic_fit_chunk(
        removed, mask, wl, False, -1.0, is_peak=True
    )
    np.testing.assert_allclose(positions, 11320.0, rtol=0, atol=1e-8)
    np.testing.assert_allclose(heights, 0.04, rtol=0, atol=1e-10)


@pytest.mark.parametrize("lazy", [False, True], ids=["numpy", "dask"])
@pytest.mark.parametrize("peak", [False, True], ids=["trough", "peak"])
def test_feature_accessors_recover_position_and_strength(
    peak: bool, lazy: bool
) -> None:
    if peak:
        wl = np.array([10900.0, 11100.0, 11200.0, 11300.0, 11800.0])
        expected_position, expected_strength, feature_id = 11220.0, 0.04, 11215
        strength = np.maximum(
            0.0, expected_strength - 0.000001 * (wl - expected_position) ** 2
        )
        baseline = 0.1 + 0.00001 * (wl - wl[0])
        reflectance = baseline + strength
        expected_removed = strength
    else:
        wl = np.array([2120.0, 2190.0, 2200.0, 2210.0, 2245.0])
        expected_position, expected_strength, feature_id = 2202.0, 0.2, 2200
        strength = np.maximum(
            0.0, expected_strength - 0.001 * (wl - expected_position) ** 2
        )
        expected_removed = 1.0 - strength
        reflectance = 0.5 * expected_removed

    ds = xr.Dataset(
        {
            "reflectance": (
                ("box", "line", "sample", "wl"),
                reflectance.reshape(1, 1, 1, -1),
            )
        },
        coords={"wl": wl},
    )
    if lazy:
        ds = ds.chunk({"box": 1, "line": 1, "sample": 1, "wl": -1})

    removed = ds.spectral.remove_continuum(upper=not peak)
    np.testing.assert_allclose(
        removed.continuum_removed.compute().values[0, 0, 0],
        expected_removed,
        rtol=0,
        atol=1e-12,
    )
    fitted = removed.sel(wl=slice(wl[1], wl[-2])).spectral.fit_quadratic()
    direct = ds.spectral.fit_quadratic(peak=peak)
    features = ds.feat.compute_features(select_by_id=feature_id)

    if lazy:
        assert fitted.feature_strength.chunks is not None
        assert features.spectral_features.chunks is not None

    for result in [fitted.compute(), direct.compute()]:
        np.testing.assert_allclose(
            result.feature_position, expected_position, rtol=0, atol=1e-8
        )
        np.testing.assert_allclose(
            result.feature_strength, expected_strength, rtol=0, atol=1e-10
        )
    features = features.compute()
    assert features.metric.values.tolist() == ["strength", "position"]
    assert features.feature_type.dims == ("feature",)
    assert features.strength_definition.dims == ("feature",)
    assert features.feature_type.item() == ("peak" if peak else "trough")
    assert features.strength_definition.item() == (
        "reflectance_height" if peak else "relative_depth"
    )
    assert set(features.spectral_features.dims) == {
        "box",
        "line",
        "sample",
        "feature",
        "metric",
    }
    np.testing.assert_allclose(
        features.spectral_features.sel(metric="position"),
        expected_position,
        rtol=0,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        features.spectral_features.sel(metric="strength"),
        expected_strength,
        rtol=0,
        atol=1e-10,
    )


@pytest.mark.parametrize("lazy", [False, True], ids=["numpy", "dask"])
@pytest.mark.parametrize("min_height", [-1.0, 0.125])
def test_peak_masks_and_height_thresholds(lazy: bool, min_height: float) -> None:
    heights = np.array([0.0625, 0.125, 0.25, 0.25, 0.0])
    peaks = heights[:, np.newaxis] * np.array([0.0, 1.0, 0.0])
    mask = np.array([[[True, True, True, False, True]]])
    ds = xr.Dataset(
        {
            "reflectance": (
                ("box", "line", "sample", "wl"),
                (0.5 + peaks).reshape(1, 1, 5, 3),
            ),
            "mask": (("box", "line", "sample"), mask),
        },
        coords={"wl": [11000.0, 11004.0, 11008.0]},
    )
    if lazy:
        ds = ds.chunk({"sample": 2, "wl": -1})

    removed = ds.spectral.remove_continuum(upper=False)
    assert np.isnan(removed.continuum_removed.compute().values[0, 0, 3]).all()
    result = removed.spectral.fit_quadratic(min_strength=min_height).compute()

    expected_heights = np.array([[[0.0625, 0.125, 0.25, np.nan, np.nan]]])
    expected_positions = np.array([[[11004.0, 11004.0, 11004.0, np.nan, np.nan]]])
    if min_height >= 0:
        expected_heights[0, 0, 0] = np.nan
        expected_positions[0, 0, 0] = np.nan
    np.testing.assert_allclose(
        result.feature_strength, expected_heights, rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        result.feature_position, expected_positions, rtol=0, atol=1e-8
    )
    xr.testing.assert_equal(result["mask"], ds["mask"].compute())


@pytest.mark.parametrize("lazy", [False, True], ids=["numpy", "dask"])
@pytest.mark.parametrize("peak", [False, True], ids=["trough", "peak"])
@pytest.mark.parametrize("min_strength", [-1.0, 0.0, 0.125])
def test_fit_quadratic_rejection_and_valid_zero(peak, lazy, min_strength):
    wl = np.array([-1.0, 0.0, 1.0])
    strengths = np.array([0.0625, 0.125, 0.25, 0.0, 0.25])
    spectra = strengths[:, None] - 0.125 * wl**2
    if not peak:
        spectra = 1.0 - spectra
    spectra = np.vstack([spectra, np.ones(3)])
    mask = np.array([[[True, True, True, True, False, True]]])
    ds = xr.Dataset(
        {
            "continuum_removed": (
                ("box", "line", "sample", "wl"), spectra.reshape(1, 1, 6, 3)
            ),
            "mask": (("box", "line", "sample"), mask),
        },
        coords={"wl": wl},
    )
    if lazy:
        ds = ds.chunk({"sample": 2, "wl": -1})

    result = ds.spectral.fit_quadratic(
        min_strength=min_strength, peak=peak
    ).compute()
    expected_strengths = np.array([0.0625, 0.125, 0.25, 0.0, np.nan, np.nan])
    expected_positions = np.array([0.0, 0.0, 0.0, 0.0, np.nan, np.nan])
    if min_strength >= 0:
        rejected = expected_strengths < min_strength
        expected_strengths[rejected] = np.nan
        expected_positions[rejected] = np.nan
    np.testing.assert_allclose(
        result.feature_strength.values.ravel(), expected_strengths
    )
    np.testing.assert_allclose(
        result.feature_position.values.ravel(), expected_positions
    )
    xr.testing.assert_equal(result["mask"], ds["mask"].compute())


@pytest.mark.parametrize("lazy", [False, True], ids=["numpy", "dask"])
@pytest.mark.parametrize("feature_type", ["trough", "peak"])
def test_filtered_feature_box_stats_excludes_rejected_pixels(feature_type, lazy):
    strengths = np.array([[0.0625, 0.125, 0.25], [0.0625, 0.0625, 0.0625]])
    features = strengths[..., None] * np.array([0.0, 1.0, 0.0])
    reflectance = (
        0.5 + features if feature_type == "peak" else 0.5 * (1.0 - features)
    )
    ds = xr.Dataset(
        {
            "reflectance": (
                ("box", "line", "sample", "wl"), reflectance[:, None]
            )
        },
        coords={"box": [1, 2], "wl": [2190.0, 2200.0, 2210.0]},
    )
    if lazy:
        ds = ds.chunk({"box": 1, "sample": 1, "wl": -1})

    result = ds.feat.compute_feature(
        (2190, 2210),
        (2190, 2210),
        feature_type=feature_type,
        min_strength=0.125,
    )
    strength = result.spectral_features.sel(feature=2200, metric="strength")
    position = result.spectral_features.sel(feature=2200, metric="position")
    np.testing.assert_array_equal(
        strength.isnull().compute().values, position.isnull().compute().values
    )
    stats = strength.stats.box_stats()
    assert stats["count"].tolist() == [2, 0]
    assert stats.loc[0, "min"] == pytest.approx(0.125)
    assert stats.loc[0, "mean"] == pytest.approx(0.1875)
    assert stats.loc[0, "q50"] == pytest.approx(0.1875)
    assert stats.drop(columns=["box", "count"]).iloc[1].isna().all()


def test_mixed_feature_metadata_stays_aligned() -> None:
    wl = np.array(
        [
            2120.0,
            2190.0,
            2200.0,
            2210.0,
            2245.0,
            10900.0,
            11100.0,
            11200.0,
            11300.0,
            11800.0,
        ]
    )
    trough = 0.5 * (1.0 - np.maximum(0.0, 0.2 - 0.001 * (wl[:5] - 2202.0) ** 2))
    peak = 0.1 + np.maximum(0.0, 0.04 - 0.000001 * (wl[5:] - 11220.0) ** 2)
    ds = xr.Dataset(
        {
            "reflectance": (
                ("box", "line", "sample", "wl"),
                np.concatenate([trough, peak]).reshape(1, 1, 1, -1),
            )
        },
        coords={"wl": wl},
    )
    result = ds.feat.compute_features(select_by_id=[2200, 11215])
    assert result.feature_type.sel(feature=2200).item() == "trough"
    assert result.feature_type.sel(feature=11215).item() == "peak"
    assert result.strength_definition.sel(feature=2200).item() == "relative_depth"
    assert result.strength_definition.sel(feature=11215).item() == "reflectance_height"
    assert "long_name" not in result.spectral_features.attrs
    np.testing.assert_allclose(
        result.spectral_features.sel(metric="strength").values.ravel(),
        [0.2, 0.04],
        rtol=0,
        atol=1e-10,
    )

    repeated = pd.DataFrame(
        [
            dict(
                feature=1,
                absorption_type="peak",
                feature_start_nm=11000,
                feature_end_nm=11400,
                cr_start_nm=10900,
                cr_end_nm=11800,
                association="Carbonate",
            ),
            dict(
                feature=2,
                absorption_type="peak",
                feature_start_nm=11000,
                feature_end_nm=11400,
                cr_start_nm=10900,
                cr_end_nm=11800,
                association="Carbonate",
            ),
        ]
    )
    arrays, feature_ids, _ = ds.feat._compute_features_from_df(repeated)
    combined = xr.concat(
        arrays,
        dim=xr.IndexVariable("feature", feature_ids),
        coords=["feature_type", "strength_definition"],
    )
    assert combined.feature_type.dims == ("feature",)
    assert combined.feature_type.values.tolist() == ["peak", "peak"]


@pytest.mark.parametrize("lazy", [False, True], ids=["numpy", "dask"])
@pytest.mark.parametrize("feature_type", ["trough", "peak"])
@pytest.mark.parametrize("whole_range", [False, True])
def test_compute_feature_matches_batch(
    tmp_path, feature_type, lazy, whole_range
) -> None:
    wl = np.array([2100.0, 2190.0, 2200.0, 2210.0, 2250.0])
    strength = np.maximum(0.0, 0.2 - 0.001 * (wl - 2202.0) ** 2)
    reflectance = 0.5 + strength if feature_type == "peak" else 0.5 * (1 - strength)
    ds = xr.Dataset(
        {
            "reflectance": (
                ("box", "line", "sample", "wl"),
                np.tile(reflectance, (2, 1)).reshape(1, 1, 2, -1),
            ),
            "mask": (("box", "line", "sample"), [[[True, False]]]),
        },
        coords={
            "wl": wl,
            "sample": [0, 1],
            "depth": ("sample", [1.0, 2.0]),
            "original_lines": ("box", [1]),
            "original_samples": ("box", [2]),
        },
        attrs={"hole": "test-hole", "hole_num_to_name": {1: "SOKLI-267"}},
    )
    if lazy:
        ds = ds.chunk({"sample": 1, "wl": -1})
    feature_csv = tmp_path / "features.csv"
    feature_start, feature_end = (0, 0) if whole_range else (2190, 2210)
    pd.DataFrame(
        [
            dict(
                feature=2200,
                absorption_type=feature_type,
                cr_start_nm=2100,
                cr_end_nm=2250,
                feature_start_nm=feature_start,
                feature_end_nm=feature_end,
                association="Biotite, Chlorite",
            ),
            dict(
                feature=2300,
                absorption_type=feature_type,
                cr_start_nm=2250,
                cr_end_nm=2350,
                feature_start_nm=2290,
                feature_end_nm=2310,
                association="Outside coverage",
            ),
        ]
    ).to_csv(feature_csv, sep=";", index=False)

    single = ds.feat.compute_feature(
        (2100, 2250),
        (2100, 2250) if whole_range else (2190, 2210),
        feature_id=2200,
        feature_type=feature_type,
        association=["Biotite", " Chlorite "],
    )
    batch = ds.feat.compute_features(feature_csv=feature_csv)
    if lazy:
        assert single.spectral_features.chunks is not None
    xr.testing.assert_identical(single.compute(), batch.compute())
    assert single.sizes["feature"] == 1
    assert single.association.item() == ["Biotite", "Chlorite"]
    assert single.attrs == ds.attrs
    assert single.spectral_features.attrs["hole_num_to_name"] == {1: "SOKLI-267"}
    xr.testing.assert_equal(single.spectral_features.original_lines, ds.original_lines)
    xr.testing.assert_equal(
        single.spectral_features.original_samples, ds.original_samples
    )
    xr.testing.assert_equal(single["mask"], ds["mask"])
    assert single.spectral_features.sel(metric="position").isel(
        sample=0
    ).compute().item() == pytest.approx(2202)


@pytest.mark.parametrize("shape", [(3, 2), (2, 3)])
@pytest.mark.parametrize("shallow_end", ["top", "bottom"])
def test_oriented_feature_metadata_and_padding_export(tmp_path, shape, shallow_end):
    import rasterio

    wl = np.array([2100.0, 2190.0, 2200.0, 2210.0, 2250.0])
    spectrum = 0.5 * (1 - np.maximum(0.0, 0.2 - 0.001 * (wl - 2202.0) ** 2))
    reflectance = np.broadcast_to(spectrum, (*shape, wl.size))
    ds = xr.Dataset(
        {
            "reflectance": (
                ("box", "line", "sample", "wl"),
                np.pad(reflectance, ((0, 1), (0, 1), (0, 0)))[None],
            ),
            "mask": (
                ("box", "line", "sample"),
                np.pad(np.ones(shape, bool), ((0, 1), (0, 1)))[None],
            ),
        },
        coords={
            "wl": wl,
            "box": [8],
            "original_lines": ("box", [shape[0]]),
            "original_samples": ("box", [shape[1]]),
        },
        attrs={"shallow_end": "top"},
    ).chunk({"box": 1})
    before = ds.copy(deep=True)
    oriented = ds.core.orient_ds(shallow_end=shallow_end)
    features = oriented.feat.compute_feature(
        (2100, 2250), (2190, 2210), feature_id=2200
    )
    array = features.spectral_features
    assert array.attrs["correct_origin"] is True
    assert array.attrs["orientation_shallow_end"] == shallow_end
    xr.testing.assert_equal(array.original_lines, ds.original_lines)
    xr.testing.assert_equal(array.original_samples, ds.original_samples)
    strengths = array.sel(metric="strength").compute().values[0, 0]
    mask = oriented.mask.compute().values[0]
    assert np.isnan(strengths[~mask]).all()
    np.testing.assert_allclose(strengths[mask], 0.2)
    paths = array.write.dataset_feature_tiff(tmp_path / "features")
    with rasterio.open(paths[0]) as raster:
        assert raster.shape == shape
        np.testing.assert_allclose(raster.read(1), 0.2)
        np.testing.assert_allclose(raster.read(2), 2202)
    xr.testing.assert_identical(ds, before)
    xr.testing.assert_identical(oriented.core.orient_ds(), oriented)


@pytest.mark.parametrize(
    "association, expected",
    [
        (None, [""]),
        ("Biotite", ["Biotite"]),
        ("Biotite, Chlorite", ["Biotite", "Chlorite"]),
        ([], []),
        (["Biotite", "Chlorite"], ["Biotite", "Chlorite"]),
    ],
)
@pytest.mark.parametrize("bounds", [(2190, 2210), (2189, 2210)])
def test_compute_feature_defaults_and_associations(
    association, expected, bounds
) -> None:
    ds = xr.Dataset(
        {
            "reflectance": (
                ("box", "line", "sample", "wl"),
                [[[[0.5, 0.5, 0.4, 0.5, 0.5]]]],
            )
        },
        coords={"wl": [2180.0, 2190.0, 2200.0, 2210.0, 2220.0]},
    )
    result = ds.feat.compute_feature(
        (2180, 2220),
        bounds,
        association=association,
    )
    assert result.feature.item() == sum(bounds) / 2
    assert result.feature_type.item() == "trough"
    assert result.strength_definition.item() == "relative_depth"
    assert result.association.item() == expected
    assert "mask" not in result
    assert result.spectral_features.sel(metric="strength").item() == pytest.approx(0.2)


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("feature_type", ["trough", "peak"])
@pytest.mark.parametrize("min_strength", [-1.0, 0.3])
@pytest.mark.parametrize("policy", ["nan", "zero"])
def test_compute_feature_strength_threshold(feature_type, min_strength, lazy, policy) -> None:
    reflectance = [0.5, 0.7, 0.5] if feature_type == "peak" else [0.5, 0.4, 0.5]
    ds = xr.Dataset(
        {
            "reflectance": (("box", "line", "sample", "wl"), [[[reflectance]]]),
            "mask": (("box", "line", "sample"), [[[True]]]),
        },
        coords={"wl": [2190.0, 2200.0, 2210.0]},
    )
    if lazy:
        ds = ds.chunk({"sample": 1, "wl": -1})
    result = ds.feat.compute_feature(
        (2190, 2210),
        (2190, 2210),
        feature_type=feature_type,
        min_strength=min_strength,
        non_detection=policy,
    ).compute()
    if min_strength >= 0:
        strength = result.spectral_features.sel(metric="strength").item()
        if policy == "zero":
            assert strength == 0.0
        else:
            assert np.isnan(strength)
        assert np.isnan(result.spectral_features.sel(metric="position").item())
    else:
        assert result.spectral_features.sel(metric="strength").item() == pytest.approx(
            0.2
        )
        assert result.spectral_features.sel(metric="position").item() == pytest.approx(
            2200
        )
    xr.testing.assert_equal(result["mask"], ds["mask"].compute())


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"cr_wl_range": (2210, 2190)}, "strictly increasing"),
        ({"feature_wl_range": (2200, 2200)}, "strictly increasing"),
        ({"cr_wl_range": (2190,)}, "two finite"),
        ({"feature_wl_range": (2190, np.nan)}, "two finite"),
        ({"feature_wl_range": (2180, 2210)}, "within cr_wl_range"),
        ({"cr_wl_range": (2180, 2210)}, "wavelength coverage"),
        ({"feature_wl_range": (2190, 2200)}, "three wavelength samples"),
        (
            {"cr_wl_range": (2195, 2205), "feature_wl_range": (2195, 2205)},
            "three wavelength samples",
        ),
        ({"feature_type": "unknown"}, "feature_type"),
        ({"feature_id": np.inf}, "must be finite"),
        ({"feature_id": 2189}, "feature_id must lie within feature_wl_range"),
        ({"feature_id": 2211}, "feature_id must lie within feature_wl_range"),
        ({"min_strength": np.nan}, "must be finite"),
    ],
)
def test_compute_feature_rejects_invalid_parameters(kwargs, message) -> None:
    ds = xr.Dataset(
        {"reflectance": ("wl", [0.5, 0.4, 0.5])},
        coords={"wl": [2190.0, 2200.0, 2210.0]},
    )
    arguments = dict(cr_wl_range=(2190, 2210), feature_wl_range=(2190, 2210))
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=message):
        ds.feat.compute_feature(**arguments)


@pytest.mark.parametrize("feature_id", [2190, 2200.5, 2210])
def test_compute_feature_accepts_ids_inside_inclusive_bounds(feature_id) -> None:
    ds = xr.Dataset(
        {
            "reflectance": (
                ("box", "line", "sample", "wl"),
                [[[[0.5, 0.5, 0.4, 0.5, 0.5]]]],
            )
        },
        coords={"wl": [2180.0, 2190.0, 2200.0, 2210.0, 2220.0]},
    )
    result = ds.feat.compute_feature((2180, 2220), (2190, 2210), feature_id=feature_id)
    assert result.feature.item() == feature_id


@pytest.fixture
def sampled_reference_features(tmp_path):
    ds = xr.Dataset(
        {
            "reflectance": (
                ("box", "line", "sample", "wl"),
                [[[[0.5, 0.4, 0.5, 0.5, 0.4, 0.5]]]],
            )
        },
        coords={"wl": [2190.0, 2200.0, 2210.0, 10900.0, 11200.0, 11800.0]},
    )
    rows = [
        (2200, 2190, 2210, 2190, 2210),
        (11215, 11215, 11215, 10900, 11800),
        (4000, 3930, 4150, 3800, 4200),
        (2195, 2190, 2200, 2190, 2210),
        (2199, 2199, 2199, 2190, 2200),
        (2210, 2190, 2210, 2180, 2220),
    ]
    frame = pd.DataFrame(
        rows,
        columns=[
            "feature",
            "feature_start_nm",
            "feature_end_nm",
            "cr_start_nm",
            "cr_end_nm",
        ],
    )
    frame["absorption_type"] = "trough"
    frame["association"] = "test"
    path = tmp_path / "features.csv"
    frame.to_csv(path, sep=";", index=False)
    return ds, path


def test_reference_discovery_and_automatic_computation_use_sampled_windows(
    sampled_reference_features,
):
    ds, path = sampled_reference_features
    before = ds.copy(deep=True)
    figure = ds.feat.show_available_features(path)
    assert [label.get_text() for label in figure.axes[0].get_xticklabels()] == [
        "2200",
        "11215",
    ]
    result = ds.feat.compute_features(path)
    assert result.feature.values.tolist() == [2200, 11215]
    np.testing.assert_allclose(
        result.spectral_features.sel(metric="position").values.ravel(),
        [2200.0, 11350.0],
    )
    xr.testing.assert_identical(ds, before)


def test_zero_width_reference_accepts_fractional_continuum_bounds(
    sampled_reference_features,
):
    ds, path = sampled_reference_features
    ds = ds.sel(wl=slice(2190, 2210)).reindex(
        wl=[2189.0, 2190.0, 2200.0, 2210.0, 2211.0]
    )
    frame = pd.read_csv(path, sep=";").iloc[:1].copy()
    frame["feature_start_nm"] = 2200
    frame["feature_end_nm"] = 2200
    frame["cr_start_nm"] = 2189.5
    frame["cr_end_nm"] = 2210.5
    frame.to_csv(path, sep=";", index=False)
    figure = ds.feat.show_available_features(path)
    assert [label.get_text() for label in figure.axes[0].get_xticklabels()] == ["2200"]
    result = ds.feat.compute_features(path, select_by_id=2200)
    expected = ds.feat.compute_feature(
        (2189.5, 2210.5), (2189.5, 2210.5), association="test"
    )
    xr.testing.assert_identical(result, expected)
    assert result.spectral_features.sel(metric="position").item() == pytest.approx(2200)


@pytest.mark.parametrize("column", ["absorption_type", "association"])
@pytest.mark.parametrize("method", ["show_available_features", "compute_features"])
def test_reference_csv_reports_missing_columns(
    sampled_reference_features,
    column,
    method,
):
    ds, path = sampled_reference_features
    pd.read_csv(path, sep=";").drop(columns=column).to_csv(path, sep=";", index=False)
    with pytest.raises(KeyError, match=column):
        getattr(ds.feat, method)(path)


@pytest.mark.parametrize(
    "selection",
    [
        {"select_by_id": [2200, 4000, 2195, 2199, 2210]},
        {"select_by_association": "test"},
    ],
)
def test_explicit_feature_selection_validates_all_before_computation(
    sampled_reference_features,
    selection,
    monkeypatch,
):
    ds, path = sampled_reference_features

    def unexpected_computation(*args, **kwargs):
        pytest.fail("Feature computation started before validation finished")

    monkeypatch.setattr(ds.feat, "_compute_feature_array", unexpected_computation)
    with pytest.raises(ValueError) as error:
        ds.feat.compute_features(path, **selection)
    message = str(error.value)
    for feature_id in (4000, 2195, 2199, 2210):
        assert f"Feature {feature_id}:" in message
    assert "found 0" in message
    assert "found 2" in message
    assert "wavelength coverage" in message
    assert "Feature 2200:" not in message


@pytest.mark.parametrize(
    "updates, message",
    [
        ({"feature_start_nm": 2210, "feature_end_nm": 2190}, "strictly increasing"),
        ({"cr_start_nm": 2210, "cr_end_nm": 2190}, "strictly increasing"),
        ({"feature_start_nm": np.inf}, "two finite"),
        ({"feature_start_nm": np.inf, "feature_end_nm": np.inf}, "two finite"),
        ({"feature_start_nm": -np.inf, "feature_end_nm": -np.inf}, "two finite"),
        ({"cr_end_nm": np.inf}, "two finite"),
        ({"cr_start_nm": 2195}, "within cr_wl_range"),
        ({"absorption_type": "unknown"}, "feature_type"),
    ],
)
def test_reference_eligibility_rejects_invalid_definitions(
    sampled_reference_features,
    updates,
    message,
):
    ds, path = sampled_reference_features
    frame = pd.read_csv(path, sep=";").iloc[:1].copy()
    for column, value in updates.items():
        frame[column] = value
    frame.to_csv(path, sep=";", index=False)
    figure = ds.feat.show_available_features(path)
    assert "No eligible reference features" in figure.axes[0].texts[0].get_text()
    with pytest.raises(ValueError, match=message):
        ds.feat.compute_features(path, select_by_id=2200)


def test_no_eligible_reference_features_has_clear_result(sampled_reference_features):
    ds, path = sampled_reference_features
    frame = pd.read_csv(path, sep=";").iloc[2:3]
    frame.to_csv(path, sep=";", index=False)
    figure = ds.feat.show_available_features(path)
    assert "No eligible reference features" in figure.axes[0].texts[0].get_text()
    with pytest.raises(ValueError, match="No eligible reference features"):
        ds.feat.compute_features(path)
    with pytest.raises(ValueError, match="No eligible reference features"):
        ds.feat.compute_features(path, select_by_id=999)


@pytest.mark.parametrize(
    "wavelengths",
    [
        [],
        [2190.0, np.nan, 2210.0],
        [2190.0, 2200.0, 2200.0],
        [2210.0, 2200.0, 2190.0],
    ],
)
@pytest.mark.parametrize(
    "method", ["show_available_features", "compute_features", "compute_feature"]
)
def test_feature_eligibility_requires_valid_wavelengths(
    sampled_reference_features,
    wavelengths,
    method,
):
    ds, path = sampled_reference_features
    ds = ds.isel(wl=slice(0, len(wavelengths))).assign_coords(wl=wavelengths)
    with pytest.raises(ValueError, match="finite and strictly increasing"):
        if method == "compute_feature":
            ds.feat.compute_feature((2190, 2210), (2190, 2210))
        else:
            getattr(ds.feat, method)(path)
