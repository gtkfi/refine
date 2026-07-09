from typing import Callable

import numpy as np
import xarray as xr

from refine.ml.features import FeatureBuilder
from refine.ml.hgb_model import HGBDAClassifier
from refine.ml.kernels import predict_hgb_chunk_components
from refine.ml.types import PIXEL_DIMS, REFLECTANCE_VAR, FeatureName, FeatureTensors


class Predictor:
    """Run pixel-wise class prediction using the HGB fast path."""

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
        estimator: HGBDAClassifier,
        unlabeled: int,
        use_mask: bool,
        features: tuple[FeatureName, ...],
    ) -> xr.DataArray:
        """Predict classes from reflectance using the HGB fast path.

        Args:
            estimator (HGBDAClassifier): Trained HGB estimator.
            unlabeled (int): Label assigned to invalid or masked pixels.
            use_mask (bool): Whether to apply dataset mask.
            features (tuple[FeatureName, ...]): Feature set to use.

        Returns:
            xr.DataArray: Prediction grid over pixel dimensions.
        """
        ds = self._ds
        self._validate_label_range(unlabeled, "unlabeled")

        tensors = self._feature_builder.build_feature_tensors(ds[REFLECTANCE_VAR], features)

        predicted = self.predict_hgb(
            tensors=tensors,
            estimator=estimator,
            unlabeled=unlabeled,
            use_mask=use_mask,
        )
        return predicted.transpose(*PIXEL_DIMS)

    def predict_hgb(
        self,
        tensors: FeatureTensors,
        estimator: HGBDAClassifier,
        unlabeled: int,
        use_mask: bool,
    ) -> xr.DataArray:
        """Predict with exported HistGradientBoosting tree arrays.

        Args:
            tensors (FeatureTensors): Shared feature tensor representation.
            estimator (HGBDAClassifier): Trained HGB wrapper.
            unlabeled (int): Label assigned to invalid or masked pixels.
            use_mask (bool): Whether to apply dataset mask.

        Raises:
            ValueError: If reflectance dimensions or exported feature indices are invalid.

        Returns:
            xr.DataArray: Predicted class grid over pixel dimensions.
        """
        reflectance = tensors.reflectance
        feature_dims = [str(dim) for dim in reflectance.dims if dim not in PIXEL_DIMS]
        if len(feature_dims) != 1 or feature_dims[0] != "wl":
            raise ValueError("HGB prediction expects reflectance with a single 'wl' feature dimension.")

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
        split_features = feature_idx[feature_idx >= 0]
        max_allowed_feature = n_features - 1
        if np.any(split_features > max_allowed_feature):
            raise ValueError("HGB feature indices are out of bounds for selected feature set.")

        has_mask = use_mask and "mask" in self._ds.data_vars
        if has_mask:
            mask = self._ds["mask"].transpose(*PIXEL_DIMS)
        else:
            mask = xr.zeros_like(reflectance.isel(wl=0, drop=True), dtype=bool)

        self._validate_prediction_range(classes)

        predicted = xr.apply_ufunc(
            predict_hgb_chunk_components,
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
            output_core_dims=[[]],
            kwargs={
                "n_scalar_active": int(n_scalar_active),
                "has_mask": bool(has_mask),
                "unlabeled": int(unlabeled),
            },
            vectorize=False,
            dask="parallelized",
            dask_gufunc_kwargs={"allow_rechunk": False},
            output_dtypes=[np.uint8],
        )

        return predicted.transpose(*PIXEL_DIMS)

