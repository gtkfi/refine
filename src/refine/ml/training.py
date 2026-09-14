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
    TrainingData,
)


def sample_training_indices(
    labels: np.ndarray,
    max_pixels: int | None,
    random_state: int | None,
    stratified: bool = False,
) -> np.ndarray:
    """Select training row indices, optionally preserving every class.

    Args:
        labels (np.ndarray): One-dimensional class labels for eligible rows.
        max_pixels (int | None): Positive row cap, or None to select all rows.
        random_state (int | None): Seed for sampling. None uses fresh randomness.
        stratified (bool): Allocate at least one row per class, then distribute
            remaining slots proportionally. Defaults to False.

    Returns:
        np.ndarray: Unique positions into ``labels``. Returns all positions in
        input order when the cap is absent or not exceeded.

    Raises:
        ValueError: If the cap is invalid or cannot retain every class when
            stratified sampling is requested.
    """
    if max_pixels is not None and (
        isinstance(max_pixels, bool)
        or not isinstance(max_pixels, (int, np.integer))
        or max_pixels < 1
    ):
        raise ValueError("max_pixels must be a positive integer or None.")
    if max_pixels is None or labels.size <= max_pixels:
        return np.arange(labels.size)
    rng = np.random.default_rng(random_state)
    if not stratified:
        return rng.choice(labels.size, max_pixels, replace=False)
    classes, counts = np.unique(labels, return_counts=True)
    if max_pixels < classes.size:
        raise ValueError("max_pixels must be at least the number of classes.")
    allocation = np.ones(classes.size, dtype=np.int64)
    remaining = max_pixels - classes.size
    capacity = counts - allocation
    if remaining:
        targets = remaining * capacity / capacity.sum()
        extra = np.floor(targets).astype(np.int64)
        allocation += extra
        leftover = remaining - extra.sum()
        order = np.argsort(-(targets - extra), kind="stable")
        allocation[order[:leftover]] += 1
    selected = np.concatenate(
        [
            rng.choice(np.flatnonzero(labels == label), count, replace=False)
            for label, count in zip(classes, allocation, strict=True)
        ]
    )
    rng.shuffle(selected)
    return selected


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

    def build_training_data(
        self,
        unlabeled: int,
        use_mask: bool,
        max_pixels: int | None,
        random_state: int | None,
        features: tuple[FeatureName, ...],
        stratified: bool = False,
    ) -> TrainingData:
        """Build finite training rows with aligned labels, boxes and pixel indices.

        Args:
            unlabeled (int): ROI value excluded from training.
            use_mask (bool): Intersect ROI selection with the mask when present.
            max_pixels (int | None): Cap applied before feature materialization
                and finite-value filtering. None selects all labeled rows.
            random_state (int | None): Seed for row sampling.
            features (tuple[FeatureName, ...]): Validated, ordered feature names.
            stratified (bool): Preserve classes during sampling, before finite-value
                filtering. Defaults to False.

        Returns:
            TrainingData: Dense float32 features, integer labels, box coordinates
            and source indices in flattened ``(box, line, sample)`` order.

        Raises:
            ValueError: If ROI, labels, sampling settings or feature inputs are
                invalid, or no eligible finite rows remain.

        Notes:
            Filtering after sampling can leave fewer rows than ``max_pixels``
            and can remove classes whose sampled features are all invalid.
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
        selected_labels = roi_values[selected_indices]
        if np.any((selected_labels < 0) | (selected_labels > 255)):
            raise ValueError("Class labels must be integers in range [0, 255].")

        selected_indices = selected_indices[
            sample_training_indices(
                roi_values[selected_indices], max_pixels, random_state, stratified
            )
        ]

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

        selected_indices = selected_indices[valid]
        box_indices = selected_indices // (ds.sizes["line"] * ds.sizes["sample"])
        groups = np.asarray(ds.box.values)[box_indices]
        return TrainingData(
            X.astype(np.float32, copy=False), y, groups, selected_indices
        )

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
            scalar_stacked = scalar_tensor.stack(pixel=PIXEL_DIMS).transpose(
                "pixel", "scalar_feature"
            )
            if selected_indices is not None:
                scalar_stacked = scalar_stacked.isel(
                    pixel=xr.DataArray(selected_indices, dims=("pixel",))
                )
            scalar_values = np.asarray(scalar_stacked.to_numpy(), dtype=np.float32)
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
        feature_width = (
            int(np.prod([refl.sizes[d] for d in feature_dims])) if feature_dims else 1
        )

        stacked = refl.stack(pixel=PIXEL_DIMS).transpose("pixel", *feature_dims)
        if selected_indices is not None:
            stacked = stacked.isel(
                pixel=xr.DataArray(selected_indices, dims=("pixel",))
            )

        spectral = np.asarray(stacked.to_numpy(), dtype=np.float32)
        return spectral.reshape(-1, feature_width)
