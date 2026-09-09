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

    expected_heights = np.array([[[0.0625, 0.125, 0.25, np.nan, 0.0]]])
    expected_positions = np.array([[[11004.0, 11004.0, 11004.0, np.nan, np.nan]]])
    if min_height >= 0:
        expected_heights[0, 0, 0] = 0.0
        expected_positions[0, 0, 0] = np.nan
    np.testing.assert_allclose(
        result.feature_strength, expected_heights, rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        result.feature_position, expected_positions, rtol=0, atol=1e-8
    )
    xr.testing.assert_equal(result["mask"], ds["mask"].compute())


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
