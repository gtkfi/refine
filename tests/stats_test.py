import numpy as np
import pandas as pd
import pytest
import xarray as xr

import refine  # noqa: F401


@pytest.fixture
def box_values():
    return xr.DataArray(
        [
            [[0.0, 1.0, 2.0], [3.0, 4.0, np.nan]],
            [[10.0, np.nan, 20.0], [np.nan, 30.0, np.nan]],
        ],
        dims=("box", "line", "sample"),
        coords={"box": [8, 3]},
    )


@pytest.mark.parametrize("chunked", [False, True])
def test_box_stats_default_columns_and_values(box_values, chunked):
    values = box_values
    if chunked:
        values = values.chunk({"box": 1, "line": 1, "sample": 2})

    result = values.stats.box_stats()
    expected = pd.DataFrame(
        {
            "box": [8, 3],
            "mean": [2.0, 20.0],
            "min": [0.0, 10.0],
            "max": [4.0, 30.0],
            "std": [np.std([0, 1, 2, 3, 4]), np.std([10, 20, 30])],
            "q25": [1.0, 15.0],
            "q50": [2.0, 20.0],
            "q75": [3.0, 25.0],
            "iqr": [2.0, 10.0],
            "count": [5, 3],
        }
    )
    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("chunked", [False, True])
def test_box_stats_additional_quantiles(box_values, chunked):
    values = box_values
    if chunked:
        values = values.chunk({"box": 1, "line": 1, "sample": 2})

    result = values.stats.box_stats(
        quantiles=[0.9, 0.1, 0.5, 0.25, 0.75, 0.125, 0.29, 0.1, 0, 1]
    )
    assert result.columns.tolist() == [
        "box", "mean", "min", "max", "std",
        "q0", "q10", "q12.5", "q25", "q29", "q50", "q75", "q90", "q100",
        "iqr", "count",
    ]
    for q, column in [
        (0, "q0"), (0.1, "q10"), (0.125, "q12.5"), (0.29, "q29"),
        (0.9, "q90"), (1, "q100"),
    ]:
        expected = np.nanquantile(box_values.values, q, axis=(1, 2))
        np.testing.assert_allclose(result[column], expected)
    np.testing.assert_allclose(result["iqr"], [2.0, 10.0])


@pytest.mark.parametrize("chunked", [False, True])
def test_box_stats_missing_and_single_pixel_boxes(chunked):
    values = xr.DataArray(
        [[[np.nan, np.nan]], [[np.nan, 7.0]]],
        dims=("box", "line", "sample"),
        coords={"box": [4, 9]},
    )
    if chunked:
        values = values.chunk({"box": 1, "sample": 1})

    result = values.stats.box_stats(quantiles=[0.1, 0.9])
    assert result["count"].tolist() == [0, 1]
    assert result.drop(columns=["box", "count"]).iloc[0].isna().all()
    assert result.loc[1, "q10"] == result.loc[1, "q50"] == result.loc[1, "q90"] == 7
    assert result.loc[1, "std"] == result.loc[1, "iqr"] == 0


@pytest.mark.parametrize(
    "quantiles",
    [[-0.1], [1.1], [np.nan], [np.inf], [-np.inf], ["0.1"], [None]],
)
def test_box_stats_rejects_invalid_quantiles(box_values, quantiles):
    with pytest.raises(ValueError, match=r"finite numbers in \[0, 1\]"):
        box_values.stats.box_stats(quantiles=quantiles)


def test_box_stats_rejects_extra_dimensions(box_values):
    with pytest.raises(ValueError, match="Please reduce extra dimensions"):
        box_values.expand_dims(wl=[800]).stats.box_stats()


@pytest.mark.parametrize("shape", [(4, 3), (3, 4), (3, 3)])
@pytest.mark.parametrize("shallow_end", ["top", "bottom"])
@pytest.mark.parametrize("mode", ["max", "min"])
@pytest.mark.parametrize("cropped", [False, True])
def test_topk_cells_original_coordinates(shape, shallow_end, mode, cropped):
    values = np.arange(2 * np.prod(shape), dtype=float).reshape(2, *shape)
    values[0, 0, 0] = np.nan
    source = xr.Dataset(
        {"strength": (("box", "line", "sample"), values)},
        coords={
            "box": [5, 8],
            "line": np.arange(shape[0]) + 20,
            "sample": np.arange(shape[1]) + 100,
        },
    ).chunk({"box": 1, "line": 2, "sample": 2})
    if cropped:
        source = source.assign_coords(
            original_lines=("box", [shape[0] + 10, shape[0] + 20]),
            original_samples=("box", [shape[1] + 10, shape[1] + 20]),
        )
    oriented = source.core.orient_ds(shallow_end=shallow_end)
    before = oriented.copy(deep=True)
    result = oriented.strength.stats.topk_cells(k=10, mode=mode)
    expected = source.strength.stats.topk_cells(k=10, mode=mode)
    pd.testing.assert_frame_equal(result, expected)
    current = oriented.strength.stats.topk_cells(
        k=10, mode=mode, original_orientation=False
    )
    np.testing.assert_array_equal(result.strength, current.strength)
    for row in current.to_dict("records"):
        value = oriented.strength.sel(
            box=row["box"], line=row["line"], sample=row["sample"]
        ).compute()
        assert float(value) == row["strength"]
    xr.testing.assert_identical(oriented, before)


def test_topk_cells_unoriented_coordinates_unchanged(box_values):
    data = box_values.chunk({"box": 1})
    pd.testing.assert_frame_equal(
        data.stats.topk_cells(k=3),
        data.stats.topk_cells(k=3, original_orientation=False),
    )


@pytest.mark.parametrize(
    "missing", ["original_lines", "original_samples", "orientation_shallow_end"]
)
def test_topk_cells_requires_orientation_metadata(box_values, missing):
    oriented = (
        box_values.chunk({"box": 1}).to_dataset(name="strength").core.orient_ds().strength
    )
    if missing in oriented.coords:
        oriented = oriented.drop_vars(missing)
    else:
        oriented.attrs.pop(missing)
    with pytest.raises(ValueError, match="Spatial restoration|orientation_shallow_end"):
        oriented.stats.topk_cells()
    oriented.stats.topk_cells(k=3, original_orientation=False)
