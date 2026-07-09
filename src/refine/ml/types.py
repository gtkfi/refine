from dataclasses import dataclass
from typing import Literal

import xarray as xr

PIXEL_DIMS = ("box", "line", "sample")
REFLECTANCE_VAR = "reflectance"
ROI_VAR = "roi"

FeatureName = Literal[
    "spectral",
    "edge_distance",
    "sobel_h",
    "sobel_v",
    "sobel_magnitude",
    "local_mean_3x3",
    "local_var_3x3",
    "mean_reflectance",
    "spectral_std",
    "global_slope",
    "deriv1_energy",
    "deriv2_energy",
]

DEFAULT_FEATURES: tuple[FeatureName, ...] = ("spectral",)


@dataclass(frozen=True)
class FeatureTensors:
    """Container for tensor-based feature representation.

    Attributes:
        reflectance (xr.DataArray): Spectral tensor with dimensions
            ``(box, line, sample, wl)``.
        scalar_features (xr.DataArray): Scalar feature tensor with dimensions
            ``(box, line, sample, scalar_feature)``.
        include_spectral (bool): Whether spectral bands are enabled for model input.
    """

    reflectance: xr.DataArray
    scalar_features: xr.DataArray
    include_spectral: bool
