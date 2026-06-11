import numpy as np
import pytest
import xarray as xr

import refine  # noqa: F401
from refine.accessors.downhole import compute_depth
from refine.holes import hole_display_name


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
        name="absorption",
    )

    fig = data.viz.downhole()

    assert fig.axes[0].get_title().startswith("Hole: DDH1")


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
        coords={"pix": [0, 1, 2], "hole": ("pix", [1, 1, 1]), "box": ("pix", [1, 1, 2])},
        name="absorption",
    )

    with pytest.raises(ValueError, match="Depth information not available"):
        data.viz.downhole(real_depths=True)


def test_hole_display_name_handles_array_input():
    label = hole_display_name(np.array([1, 1]), {"hole_num_to_name": {1: "DDH1"}})

    assert label == "DDH1"