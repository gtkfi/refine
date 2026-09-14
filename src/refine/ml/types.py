from dataclasses import dataclass
from typing import Literal

import numpy as np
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
class FeatureSchema:
    """Ordered features and wavelength coordinates required by a fitted model.

    Attributes:
        features (tuple[FeatureName, ...]): Validated feature names in selected order.
        wavelengths (tuple[float, ...]): Spectral coordinates in input band order.
        wavelength_units (str | None): Wavelength units attribute, if present.

    Notes:
        Prediction requires exact equality, including coordinate order and units.
    """

    features: tuple[FeatureName, ...]
    wavelengths: tuple[float, ...]
    wavelength_units: str | None

    @classmethod
    def from_reflectance(
        cls, reflectance: xr.DataArray, features: tuple[FeatureName, ...]
    ) -> "FeatureSchema":
        """Capture the feature schema for a reflectance array.

        Args:
            reflectance (xr.DataArray): Data with box, line, sample and wl dimensions.
            features (tuple[FeatureName, ...]): Previously validated feature names.

        Returns:
            FeatureSchema: Feature names, wavelengths and units for later comparison.

        Raises:
            ValueError: If dimensions are incompatible or wavelengths are empty
                or non-finite. This method does not enforce wavelength sorting.
        """
        if set(reflectance.dims) != {*PIXEL_DIMS, "wl"}:
            raise ValueError(
                "Reflectance must have box, line, sample and wl dimensions."
            )
        wavelengths = np.asarray(reflectance.wl.values, dtype=np.float64)
        if wavelengths.size == 0 or not np.isfinite(wavelengths).all():
            raise ValueError("Wavelength coordinates must be nonempty and finite.")
        return cls(
            features, tuple(wavelengths.tolist()), reflectance.wl.attrs.get("units")
        )


@dataclass(frozen=True)
class TrainingData:
    """Finite labeled feature rows with aligned box groups and source indices.

    Attributes:
        X (np.ndarray): Dense float32 matrix on (pixel, feature), with spectral
            columns first when enabled, followed by selected scalar features.
        y (np.ndarray): Integer class labels on pixel.
        groups (np.ndarray): Source box coordinate for every row.
        pixel_indices (np.ndarray): Original flattened (box, line, sample) positions.
            These remain source indices when the rows are subset for a CV fold.
    """

    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    pixel_indices: np.ndarray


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
