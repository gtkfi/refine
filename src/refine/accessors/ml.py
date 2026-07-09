import numpy as np
import xarray as xr

from refine.ml.features import FeatureBuilder
from refine.ml.hgb_model import HGBDAClassifier, make_hgb_classifier
from refine.ml.predict import Predictor
from refine.ml.training import TrainingBuilder
from refine.ml.types import (
    DEFAULT_FEATURES,
    PIXEL_DIMS,
    ROI_VAR,
    FeatureName,
)


@xr.register_dataset_accessor("ml")
class MachineLearning:
    """Dataset accessor for machine-learning workflows on pixel grids."""

    def __init__(self, ds: xr.Dataset) -> None:
        """Initialize the ML accessor.

        Args:
            ds (xr.Dataset): Dataset that contains reflectance and optional ROI/mask vars.
        """
        self._obj = ds
        self._classifier: HGBDAClassifier | None = None
        self._features: tuple[FeatureName, ...] = DEFAULT_FEATURES
        self._feature_builder = FeatureBuilder(ds)
        self._training = TrainingBuilder(ds, self._feature_builder, self.validate_roi)
        self._predictor = Predictor(
            ds,
            self._feature_builder,
            self._validate_label_range,
            self._validate_prediction_range,
        )

    def validate_roi(self) -> None:
        """Validate that dataset ROI exists, has pixel dims, and integer dtype."""
        ds = self._obj
        if ROI_VAR not in ds:
            raise ValueError(f"Dataset does not contain ROI variable '{ROI_VAR}'.")

        roi = ds[ROI_VAR]
        if roi.dims != PIXEL_DIMS:
            raise ValueError(f"ROI variable must have dimensions {PIXEL_DIMS}.")

        if roi.dtype.kind not in ("u", "i"):
            raise ValueError("ROI variable must use an integer dtype.")

    def fit_classifier(
        self,
        estimator: HGBDAClassifier | None = None,
        unlabeled: int = 0,
        use_mask: bool = False,
        max_pixels: int | None = None,
        random_state: int | None = None,
        features: list[FeatureName] | tuple[FeatureName, ...] = DEFAULT_FEATURES,
    ) -> HGBDAClassifier:
        """Fit a pixel classifier from ROI-labeled pixels.

        Args:
            estimator (HGBDAClassifier | None, optional): HGB estimator instance.
                Defaults to ``None``.
            unlabeled (int, optional): Integer label value treated as unlabeled.
                Defaults to ``0``.
            use_mask (bool, optional): Whether to include dataset mask in training pixel
                selection. Defaults to ``False``.
            max_pixels (int | None, optional): Optional cap for sampled training pixels.
                Defaults to ``None``.
            random_state (int | None, optional): Random seed for sampling.
                Defaults to ``None``.
            features (list[FeatureName] | tuple[FeatureName, ...], optional): Feature
                set used to build the training matrix. Defaults to ``DEFAULT_FEATURES``.

        Raises:
            ValueError: If estimator is missing or is not ``HGBDAClassifier``.

        Returns:
            HGBDAClassifier: The fitted HGB estimator.
        """
        if estimator is None:
            raise ValueError("An estimator is required.")

        if not isinstance(estimator, HGBDAClassifier):
            raise ValueError("Only HGBDAClassifier is supported.")

        feature_tuple = self._feature_builder.normalize_features(features)
        X, y = self._training.training_data(
            unlabeled=unlabeled,
            use_mask=use_mask,
            max_pixels=max_pixels,
            random_state=random_state,
            features=feature_tuple,
        )

        self._classifier = estimator.fit(X, y)
        self._features = feature_tuple
        return self._classifier

    def make_hgb_classifier(
        self,
        random_state: int | None = None,
        max_depth: int | None = None,
        max_iter: int = 100,
        learning_rate: float = 0.1,
    ) -> HGBDAClassifier:
        """Create a HistGradientBoosting classifier for ``fit_classifier``.

        Args:
            random_state (int | None, optional): Random seed for model training.
                Defaults to ``None``.
            max_depth (int | None, optional): Maximum tree depth. Defaults to ``None``.
            max_iter (int, optional): Number of boosting iterations. Defaults to ``100``.
            learning_rate (float, optional): Boosting learning rate. Defaults to ``0.1``.

        Returns:
            HGBDAClassifier: Configured project-specific HGB wrapper.
        """
        return make_hgb_classifier(
            random_state=random_state,
            max_depth=max_depth,
            max_iter=max_iter,
            learning_rate=learning_rate,
        )

    def predict_class(
        self,
        estimator: HGBDAClassifier | None = None,
        output_name: str = "class_prediction",
        unlabeled: int = 0,
        use_mask: bool = False,
        features: list[FeatureName] | tuple[FeatureName, ...] | None = None,
    ) -> xr.Dataset:
        """Predict pixel classes and return a dataset with prediction output.

        Args:
            estimator (HGBDAClassifier | None, optional): Trained estimator to use. When
                ``None``, uses the estimator stored by ``fit_classifier``.
            output_name (str, optional): Name of the output prediction variable.
                Defaults to ``"class_prediction"``.
            unlabeled (int, optional): Label assigned to invalid/masked pixels.
                Defaults to ``0``.
            use_mask (bool, optional): Whether to apply dataset mask to output.
                Defaults to ``False``.
            features (list[FeatureName] | tuple[FeatureName, ...] | None, optional):
                Feature set for prediction. ``None`` reuses fitted feature settings.

        Raises:
            ValueError: If no estimator is available or estimator is not
                ``HGBDAClassifier``.

        Returns:
            xr.Dataset: Copy of input dataset with the prediction variable added.
        """
        if estimator is None:
            estimator = self._classifier

        if estimator is None:
            raise ValueError(
                "No classifier provided. Call fit_classifier() first or pass an estimator."
            )

        if not isinstance(estimator, HGBDAClassifier):
            raise ValueError("Only HGBDAClassifier is supported.")

        feature_tuple = (
            self._features
            if features is None
            else self._feature_builder.normalize_features(features)
        )

        prediction = self._predictor.predict_chunkwise(
            estimator=estimator,
            unlabeled=unlabeled,
            use_mask=use_mask,
            features=feature_tuple,
        )

        ds = self._obj
        result = ds.copy()
        result[output_name] = prediction
        return result

    def _validate_label_range(self, value: int, name: str) -> None:
        """Validate class label value against uint8 range.

        Args:
            value (int): Label value to validate.
            name (str): Parameter name for error messages.

        Raises:
            ValueError: If ``value`` is outside ``[0, 255]``.
        """
        if value < 0 or value > 255:
            raise ValueError(f"{name} must be in range [0, 255] for uint8 output.")

    def _validate_prediction_range(self, prediction: np.ndarray) -> None:
        """Validate predicted labels against uint8 range.

        Args:
            prediction (np.ndarray): Predicted class labels or class-id candidates.

        Raises:
            ValueError: If prediction includes values outside ``[0, 255]``.
        """
        if prediction.size == 0:
            return

        min_value = np.nanmin(prediction)
        max_value = np.nanmax(prediction)
        if min_value < 0 or max_value > 255:
            raise ValueError(
                "Predicted class values must be in range [0, 255] for uint8 output."
            )
