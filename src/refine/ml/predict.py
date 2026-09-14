from typing import Callable

import numpy as np
import xarray as xr

from refine.ml.features import FeatureBuilder
from refine.ml.hgb_model import HGBClassifier
from refine.ml.kernels import (
    predict_hgb_chunk_components,
    predict_hgb_proba_chunk_components,
)
from refine.ml.types import PIXEL_DIMS, REFLECTANCE_VAR, FeatureName, FeatureTensors


class Predictor:
    """Run chunk-wise class or probability prediction with exported HGB trees."""

    def __init__(
        self,
        ds: xr.Dataset,
        feature_builder: FeatureBuilder,
        validate_label_range: Callable[[int, str], None],
        validate_prediction_range: Callable[[np.ndarray], None],
    ) -> None:
        """Initialize predictor orchestrator.

        Args:
            ds (xr.Dataset): Source dataset for prediction and masking.
            feature_builder (FeatureBuilder): Feature computation helper.
            validate_label_range (Callable[[int, str], None]): Label range validator.
            validate_prediction_range (Callable[[np.ndarray], None]): Prediction range validator.
        """
        self._ds = ds
        self._feature_builder = feature_builder
        self._validate_label_range = validate_label_range
        self._validate_prediction_range = validate_prediction_range

    def predict_chunkwise(
        self,
        estimator: HGBClassifier,
        unlabeled: int,
        use_mask: bool,
        features: tuple[FeatureName, ...],
        probabilities: bool = False,
    ) -> xr.DataArray:
        """Build features and predict classes or probabilities from reflectance.

        Args:
            estimator (HGBClassifier): Trained HGB estimator.
            unlabeled (int): Label assigned to invalid or masked pixels.
            use_mask (bool): Whether to apply dataset mask.
            features (tuple[FeatureName, ...]): Feature set to use.
            probabilities (bool): Return probabilities instead of labels.
                Defaults to False. Invalid probability rows contain NaNs.

        Returns:
            xr.DataArray: Uint8 labels on ``(box, line, sample)`` or float64
            probabilities on ``(box, line, sample, class)`` with fitted labels
            as class coordinates. Dask-backed input remains lazy.

        Raises:
            ValueError: If the model, feature layout or unlabeled sentinel is invalid.
        """
        ds = self._ds
        self._validate_label_range(unlabeled, "unlabeled")

        tensors = self._feature_builder.build_feature_tensors(
            ds[REFLECTANCE_VAR], features
        )

        return self.predict_hgb(
            tensors=tensors,
            estimator=estimator,
            unlabeled=unlabeled,
            use_mask=use_mask,
            probabilities=probabilities,
        )

    def predict_hgb(
        self,
        tensors: FeatureTensors,
        estimator: HGBClassifier,
        unlabeled: int,
        use_mask: bool,
        probabilities: bool = False,
    ) -> xr.DataArray:
        """Predict with exported HistGradientBoosting tree arrays.

        Args:
            tensors (FeatureTensors): Shared feature tensor representation.
            estimator (HGBClassifier): Trained HGB wrapper.
            unlabeled (int): Label assigned to invalid or masked pixels.
            use_mask (bool): Whether to apply dataset mask.
            probabilities (bool): Return per-class probabilities when True.
                Defaults to False. ``unlabeled`` is unused for probabilities.

        Raises:
            ValueError: If the model is unfitted, reflectance dimensions or
                feature count are incompatible, or exported labels/indices are invalid.

        Returns:
            xr.DataArray: Uint8 labels on ``(box, line, sample)`` or float64
            probabilities on ``(box, line, sample, class)``. Invalid or masked
            pixels receive ``unlabeled`` for labels and NaN for probabilities.
        """
        reflectance = tensors.reflectance
        feature_dims = [str(dim) for dim in reflectance.dims if dim not in PIXEL_DIMS]
        if len(feature_dims) != 1 or feature_dims[0] != "wl":
            raise ValueError(
                "HGB prediction expects reflectance with a single 'wl' feature dimension."
            )

        (
            classes_da,
            feature_idx_da,
            threshold_da,
            left_child_da,
            right_child_da,
            leaf_value_da,
            tree_offsets_da,
            class_tree_start_da,
            class_tree_end_da,
            baseline_da,
        ) = estimator.exported_parameter_dataarrays()

        classes = np.asarray(classes_da.values)
        feature_idx = np.asarray(feature_idx_da.values)

        scalar_tensor = tensors.scalar_features
        spectral_width = reflectance.sizes["wl"] if tensors.include_spectral else 0
        n_scalar_active = int(scalar_tensor.sizes["scalar_feature"])
        n_features = spectral_width + n_scalar_active
        if n_features != estimator.n_features_in_:
            raise ValueError("Prediction feature count must match the fitted model.")
        split_features = feature_idx[feature_idx >= 0]
        max_allowed_feature = n_features - 1
        if np.any(split_features > max_allowed_feature):
            raise ValueError(
                "HGB feature indices are out of bounds for selected feature set."
            )

        has_mask = use_mask and "mask" in self._ds.data_vars
        if has_mask:
            mask = self._ds["mask"].transpose(*PIXEL_DIMS)
        else:
            mask = xr.zeros_like(reflectance.isel(wl=0, drop=True), dtype=bool)

        self._validate_prediction_range(classes)

        predicted = xr.apply_ufunc(
            predict_hgb_proba_chunk_components
            if probabilities
            else predict_hgb_chunk_components,
            reflectance.astype(np.float32),
            scalar_tensor,
            mask,
            classes_da,
            feature_idx_da,
            threshold_da,
            left_child_da,
            right_child_da,
            leaf_value_da,
            tree_offsets_da,
            class_tree_start_da,
            class_tree_end_da,
            baseline_da,
            input_core_dims=[
                ["wl"],
                ["scalar_feature"],
                [],
                ["class"],
                ["node"],
                ["node"],
                ["node"],
                ["node"],
                ["node"],
                ["tree"],
                ["class"],
                ["class"],
                ["class"],
            ],
            output_core_dims=[["class"]] if probabilities else [[]],
            kwargs={
                "n_scalar_active": int(n_scalar_active),
                "has_mask": bool(has_mask),
                "unlabeled": int(unlabeled),
                "spectral_width": int(spectral_width),
            },
            vectorize=False,
            dask="parallelized",
            dask_gufunc_kwargs={"allow_rechunk": False},
            output_dtypes=[np.float64 if probabilities else np.uint8],
        )

        if probabilities:
            return predicted.assign_coords({"class": classes}).transpose(
                *PIXEL_DIMS, "class"
            )
        return predicted.transpose(*PIXEL_DIMS)
