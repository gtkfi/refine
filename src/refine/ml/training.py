from typing import Callable

import numpy as np
import xarray as xr

from refine.ml.features import FeatureBuilder
from refine.ml.types import (
    PIXEL_DIMS,
    REFLECTANCE_VAR,
    ROI_VAR,
    FeatureName,
    FeatureTensors,
)


class TrainingBuilder:
    """Build training matrices and labels for the HGB classifier workflow."""

    def __init__(
        self,
        ds: xr.Dataset,
        feature_builder: FeatureBuilder,
        validate_roi: Callable[[], None],
    ) -> None:
        """Initialize training builder.

        Args:
            ds (xr.Dataset): Source dataset containing reflectance and labels.
            feature_builder (FeatureBuilder): Feature construction helper.
            validate_roi (Callable[[], None]): Callback validating ROI semantics.
        """
        self._ds = ds
        self._feature_builder = feature_builder
        self._validate_roi = validate_roi

    def training_data(
        self,
        unlabeled: int,
        use_mask: bool,
        max_pixels: int | None,
        random_state: int | None,
        features: tuple[FeatureName, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Create training feature matrix and label vector.

        Args:
            unlabeled (int): Label value representing unlabeled pixels.
            use_mask (bool): Whether to intersect ROI selection with dataset mask.
            max_pixels (int | None): Optional cap on selected training pixels.
            random_state (int | None): Seed for random subsampling when capped.
            features (tuple[FeatureName, ...]): Feature set to include.

        Raises:
            ValueError: If no labeled pixels remain after selection/filtering.

        Returns:
            tuple[np.ndarray, np.ndarray]: ``(X, y)`` training arrays.
        """
        ds = self._ds
        self._validate_roi()

        reflectance = ds[REFLECTANCE_VAR]
        tensors = self._feature_builder.build_feature_tensors(reflectance, features)

        roi = ds[ROI_VAR].stack(pixel=PIXEL_DIMS).transpose("pixel")
        roi_values = np.asarray(roi.to_numpy())
        selected_mask = roi_values != unlabeled
        if use_mask and "mask" in ds:
            mask = ds["mask"].stack(pixel=PIXEL_DIMS).transpose("pixel")
            selected_mask = selected_mask & np.asarray(mask.to_numpy(), dtype=bool)

        selected_indices = np.flatnonzero(selected_mask)

        if max_pixels is not None and selected_indices.shape[0] > max_pixels:
            rng = np.random.default_rng(random_state)
            selected_indices = rng.choice(selected_indices, max_pixels, replace=False)

        y = roi_values[selected_indices]

        if len(y) == 0:
            raise ValueError("No ROI-labeled training pixels found.")

        X = self.flatten_feature_tensors(
            tensors,
            selected_indices=selected_indices,
        )

        valid = np.isfinite(X).all(axis=1)
        X = X[valid]
        y = y[valid]

        if len(y) == 0:
            raise ValueError("No ROI-labeled training pixels found.")

        return X.astype(np.float32, copy=False), y

    def feature_matrix_for_fit(
        self,
        reflectance: xr.DataArray,
        features: tuple[FeatureName, ...],
        selected_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Assemble dense feature matrix for estimator fitting.

        Args:
            reflectance (xr.DataArray): Reflectance in pixel-first layout.
            features (tuple[FeatureName, ...]): Feature set to include.
            selected_indices (np.ndarray | None, optional): Optional flattened pixel
                indices to select. Defaults to ``None``.

        Raises:
            ValueError: If no enabled feature columns are requested.

        Returns:
            np.ndarray: Dense feature matrix with ``float32`` values.
        """
        tensors = self._feature_builder.build_feature_tensors(reflectance, features)
        return self.flatten_feature_tensors(tensors, selected_indices=selected_indices)

    def flatten_feature_tensors(
        self,
        tensors: FeatureTensors,
        selected_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Flatten feature tensors into the 2D matrix required by HGB fit.

        Args:
            tensors (FeatureTensors): Tensor representation of enabled features.
            selected_indices (np.ndarray | None, optional): Optional flattened pixel
                indices to select. Defaults to ``None``.

        Raises:
            ValueError: If no enabled feature columns are available.

        Returns:
            np.ndarray: Dense feature matrix with ``float32`` values.
        """
        reflectance = tensors.reflectance
        scalar_tensor = tensors.scalar_features
        row_count = int(np.prod([reflectance.sizes[d] for d in PIXEL_DIMS]))
        if selected_indices is not None:
            row_count = int(selected_indices.shape[0])

        feature_dims = [dim for dim in reflectance.dims if dim not in PIXEL_DIMS]
        spectral_width = (
            int(np.prod([reflectance.sizes[d] for d in feature_dims]))
            if tensors.include_spectral
            else 0
        )
        scalar_feature_count = int(tensors.scalar_features.sizes["scalar_feature"])
        total_columns = spectral_width + scalar_feature_count

        if total_columns == 0:
            raise ValueError("features must contain at least one enabled feature.")

        X = np.empty((row_count, total_columns), dtype=np.float32)
        column = 0

        if spectral_width > 0:
            spectral = self.spectral_feature_matrix(
                reflectance,
                selected_indices=selected_indices,
            )
            X[:, column : column + spectral_width] = spectral
            column += spectral_width

        if scalar_feature_count > 0:
            scalar_values = np.asarray(scalar_tensor.to_numpy(), dtype=np.float32)
            scalar_values = scalar_values.reshape(-1, scalar_feature_count)
            if selected_indices is not None:
                scalar_values = scalar_values[selected_indices]
            X[:, column : column + scalar_feature_count] = scalar_values

        return X

    def spectral_feature_matrix(
        self,
        reflectance: xr.DataArray,
        selected_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Extract spectral bands into a 2D feature matrix.

        Args:
            reflectance (xr.DataArray): Reflectance in pixel-first layout.
            selected_indices (np.ndarray | None, optional): Optional flattened pixel
                indices to select. Defaults to ``None``.

        Returns:
            np.ndarray: Spectral matrix shaped ``(n_pixels, n_spectral_features)``.
        """
        feature_dims = [dim for dim in reflectance.dims if dim not in PIXEL_DIMS]
        refl = reflectance.transpose(*PIXEL_DIMS, *feature_dims)
        feature_width = int(np.prod([refl.sizes[d] for d in feature_dims])) if feature_dims else 1

        stacked = refl.stack(pixel=PIXEL_DIMS).transpose("pixel", *feature_dims)
        if selected_indices is not None:
            stacked = stacked.isel(pixel=xr.DataArray(selected_indices, dims=("pixel",)))

        spectral = np.asarray(stacked.to_numpy(), dtype=np.float32)
        return spectral.reshape(-1, feature_width)
