import numpy as np
import xarray as xr

from refine.ml.features import FeatureBuilder
from refine.ml.hgb_model import HGBClassifier, make_hgb_classifier
from refine.ml.predict import Predictor
from refine.ml.selection import (
    TuningResult,
    ValidationResult,
    evaluate_grouped,
    tune_grouped,
)
from refine.ml.training import TrainingBuilder
from refine.ml.types import (
    DEFAULT_FEATURES,
    PIXEL_DIMS,
    ROI_VAR,
    FeatureName,
    FeatureSchema,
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
        self._classifier: HGBClassifier | None = None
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
        estimator: HGBClassifier | None = None,
        unlabeled: int = 0,
        use_mask: bool = False,
        max_pixels: int | None = None,
        random_state: int | None = None,
        features: list[FeatureName] | tuple[FeatureName, ...] = DEFAULT_FEATURES,
        stratified: bool = False,
    ) -> HGBClassifier:
        """Fit a pixel classifier from ROI-labeled pixels.

        Args:
            estimator (HGBClassifier | None, optional): HGB estimator instance.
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
            stratified (bool): Preserve class coverage with proportional sampling
                when ``max_pixels`` is used. Defaults to ``False``.

        Raises:
            ValueError: If the estimator, ROI labels, feature schema or sampling
                settings are invalid, or no finite labeled pixels remain.

        Returns:
            HGBClassifier: The fitted HGB estimator.

        Notes:
            Stores the model and its feature schema for subsequent prediction.
            Sampling precedes finite-value filtering, so the final row count may
            be below ``max_pixels``. Only eligible ROI-labeled pixels are used.
        """
        if estimator is None:
            raise ValueError("An estimator is required.")

        if not isinstance(estimator, HGBClassifier):
            raise ValueError("Only HGBClassifier is supported.")

        feature_tuple = self._feature_builder.normalize_features(features)
        schema = FeatureSchema.from_reflectance(self._obj.reflectance, feature_tuple)
        data = self._training.build_training_data(
            unlabeled=unlabeled,
            use_mask=use_mask,
            max_pixels=max_pixels,
            random_state=random_state,
            features=feature_tuple,
            stratified=stratified,
        )

        self._classifier = estimator.fit(data.X, data.y)
        self._classifier.feature_schema_ = schema
        return self._classifier

    def make_hgb_classifier(
        self,
        random_state: int | None = None,
        max_depth: int | None = None,
        max_iter: int = 100,
        learning_rate: float = 0.1,
        max_leaf_nodes: int | None = 31,
        min_samples_leaf: int = 20,
        l2_regularization: float = 0.0,
        class_weight: dict | str | None = None,
        early_stopping: bool = False,
    ) -> HGBClassifier:
        """Create a HistGradientBoosting classifier for ``fit_classifier``.

        Args:
            random_state (int | None, optional): Random seed for model training.
                Defaults to ``None``.
            max_depth (int | None, optional): Maximum tree depth. Defaults to ``None``.
            max_iter (int, optional): Number of boosting iterations. Defaults to ``100``.
            learning_rate (float, optional): Boosting learning rate. Defaults to ``0.1``.
            max_leaf_nodes (int | None): Maximum leaves per tree, default 31.
            min_samples_leaf (int): Minimum training samples per leaf, default 20.
            l2_regularization (float): Leaf-value regularization, default 0.
            class_weight (dict | str | None): Class weights or ``"balanced"``.
            early_stopping (bool): Defaults to False; grouped CV requires False.

        Returns:
            HGBClassifier: Configured project-specific HGB wrapper.
        """
        return make_hgb_classifier(
            random_state=random_state,
            max_depth=max_depth,
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            class_weight=class_weight,
            early_stopping=early_stopping,
        )

    def cross_validate_classifier(
        self,
        estimator: HGBClassifier | None = None,
        n_splits: int = 5,
        unlabeled: int = 0,
        use_mask: bool = False,
        max_pixels: int | None = None,
        random_state: int | None = None,
        features: list[FeatureName] | tuple[FeatureName, ...] = DEFAULT_FEATURES,
        stratified: bool = True,
    ) -> ValidationResult:
        """Evaluate fixed HGB settings on held-out boxes without replacing the fitted model.

        Args:
            estimator (HGBClassifier | None): Estimator settings to evaluate.
                None creates a default HGBClassifier; the supplied model is not fit.
            n_splits (int): Number of box-grouped folds. Defaults to 5.
            unlabeled (int): ROI label excluded from evaluation. Defaults to 0.
            use_mask (bool): Apply the dataset mask when present. Defaults to False.
            max_pixels (int | None): Training-row cap within each fold. None uses
                all eligible training rows; held-out rows are never sampled.
            random_state (int | None): Seed for folds, sampling and fitting.
                None retains the estimator's seed for model fitting.
            features (list[FeatureName] | tuple[FeatureName, ...]): Enabled feature
                names. Defaults to DEFAULT_FEATURES, not the estimator's schema.
            stratified (bool): Preserve classes when sampling training rows.
                Defaults to True; box splitting always attempts stratification.

        Returns:
            ValidationResult: Per-fold metrics, out-of-fold pixel predictions
            and train/test memberships. No fitted model is stored or returned.

        Raises:
            ValueError: If inputs or sampling settings are invalid, there are
                insufficient labeled boxes/classes, a fold loses a training class,
                or the estimator enables random early stopping.

        Notes:
            All finite labeled feature rows are materialized before splitting;
            ``max_pixels`` does not cap evaluation memory. Box coordinates must
            uniquely identify boxes. Scores weight pixels within each fold, not
            boxes equally. Classes in fewer boxes than folds trigger a warning.
        """
        model, feature_tuple = self._evaluation_settings(estimator, features)
        data = self._training.build_training_data(
            unlabeled=unlabeled,
            use_mask=use_mask,
            max_pixels=None,
            random_state=random_state,
            features=feature_tuple,
        )
        return evaluate_grouped(
            data=data,
            estimator=model,
            n_splits=n_splits,
            max_pixels=max_pixels,
            random_state=random_state,
            stratified=stratified,
        )

    def tune_classifier(
        self,
        estimator: HGBClassifier | None = None,
        param_distributions: dict | None = None,
        n_iter: int = 20,
        outer_splits: int = 5,
        inner_splits: int = 3,
        scoring: str = "f1_macro",
        unlabeled: int = 0,
        use_mask: bool = False,
        max_pixels: int | None = None,
        random_state: int | None = None,
        features: list[FeatureName] | tuple[FeatureName, ...] = DEFAULT_FEATURES,
        stratified: bool = True,
    ) -> TuningResult:
        """Run nested randomized box-grouped tuning and store a final fitted model.

        Args:
            estimator (HGBClassifier | None): Base settings for native HGB fits.
                None creates a default HGBClassifier. The input model is not fit.
            param_distributions (dict | None): Parameter names mapped to candidate
                lists or sklearn ParameterSampler-compatible distributions. None
                uses the default learning-rate, iteration, leaf-count, leaf-size
                and L2-regularization search space.
            n_iter (int): Candidate budget per search. Defaults to 20.
            outer_splits (int): Box-grouped evaluation folds. Defaults to 5.
            inner_splits (int): Folds for each inner search and the final search
                across all development boxes. Defaults to 3.
            scoring (str): Selection metric, "f1_macro" (default) or
                "balanced_accuracy". Both metrics are reported for outer folds.
            unlabeled (int): ROI value excluded from training/evaluation. Default 0.
            use_mask (bool): Apply the mask when present. Defaults to False.
            max_pixels (int | None): Training-row cap for every fit, including the
                final refit. None uses all eligible training rows in each fit.
            random_state (int | None): Seed for candidates, folds, sampling and
                fitting. None retains the estimator's seed for model fitting.
            features (list[FeatureName] | tuple[FeatureName, ...]): Enabled feature
                names. Defaults to DEFAULT_FEATURES, not the estimator's schema.
            stratified (bool): Preserve classes in training-row sampling. Defaults
                to True; box splitting always attempts stratification.

        Returns:
            TuningResult: Outer validation results, the final all-box search, and
            a refitted classifier. The classifier and its schema are also stored
            on this accessor for prediction.

        Raises:
            ValueError: If inputs, search or sampling settings are invalid, boxes
                are insufficient for either CV loop, a training class is lost,
                or random early stopping is enabled.

        Notes:
            Outer metrics evaluate tuning independently. Final parameters come
            from a new grouped search over all development boxes, not from an
            outer-fold winner. Its best score is not an independent test score.
            All finite labeled feature rows are materialized in memory; only
            training rows are capped. Candidates are evaluated sequentially.
        """
        model, feature_tuple = self._evaluation_settings(estimator, features)
        data = self._training.build_training_data(
            unlabeled=unlabeled,
            use_mask=use_mask,
            max_pixels=None,
            random_state=random_state,
            features=feature_tuple,
        )
        result = tune_grouped(
            data=data,
            estimator=model,
            param_distributions=param_distributions,
            n_iter=n_iter,
            outer_splits=outer_splits,
            inner_splits=inner_splits,
            scoring=scoring,
            max_pixels=max_pixels,
            random_state=random_state,
            stratified=stratified,
        )
        result.classifier.feature_schema_ = FeatureSchema.from_reflectance(
            self._obj.reflectance, feature_tuple
        )
        self._classifier = result.classifier
        return result

    def _evaluation_settings(
        self,
        estimator: HGBClassifier | None,
        features: list[FeatureName] | tuple[FeatureName, ...],
    ) -> tuple[HGBClassifier, tuple[FeatureName, ...]]:
        """Validate grouped-evaluation inputs and resolve base model settings."""
        model = HGBClassifier() if estimator is None else estimator
        if not isinstance(model, HGBClassifier):
            raise ValueError("Only HGBClassifier is supported.")
        if model.early_stopping is not False:
            raise ValueError("Grouped evaluation requires early_stopping=False.")
        if np.unique(self._obj.box.values).size != self._obj.sizes["box"]:
            raise ValueError("Box coordinates must be unique for grouped evaluation.")
        feature_tuple = self._feature_builder.normalize_features(features)
        FeatureSchema.from_reflectance(self._obj.reflectance, feature_tuple)
        return model, feature_tuple

    def predict_class(
        self,
        estimator: HGBClassifier | None = None,
        output_name: str = "class_prediction",
        unlabeled: int = 0,
        use_mask: bool = False,
        features: list[FeatureName] | tuple[FeatureName, ...] | None = None,
    ) -> xr.Dataset:
        """Predict pixel classes and return a dataset with prediction output.

        Args:
            estimator (HGBClassifier | None, optional): Trained estimator to use. When
                ``None``, uses the estimator stored by fitting or tuning.
            output_name (str, optional): Name of the output prediction variable.
                Defaults to ``"class_prediction"``.
            unlabeled (int, optional): Label assigned to invalid/masked pixels.
                Defaults to ``0``.
            use_mask (bool, optional): Whether to apply dataset mask to output.
                Defaults to ``False``.
            features (list[FeatureName] | tuple[FeatureName, ...] | None, optional):
                Feature set for prediction. None reuses the model's feature schema.
                Required explicitly for models fitted directly on a NumPy matrix.

        Raises:
            ValueError: If the estimator is unavailable/invalid, the label sentinel
                is outside [0, 255], or features/wavelengths differ from training.

        Returns:
            xr.Dataset: Copy of input dataset with the prediction variable added.
        """
        if estimator is None:
            estimator = self._classifier

        if estimator is None:
            raise ValueError(
                "No classifier provided. Call fit_classifier() first or pass an estimator."
            )

        if not isinstance(estimator, HGBClassifier):
            raise ValueError("Only HGBClassifier is supported.")

        feature_tuple = self._prediction_features(estimator, features)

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

    def _prediction_features(
        self,
        estimator: HGBClassifier,
        features: list[FeatureName] | tuple[FeatureName, ...] | None,
    ) -> tuple[FeatureName, ...]:
        """Resolve the model's features and verify the dataset wavelength schema."""
        schema = estimator.feature_schema_
        if features is None:
            if schema is None:
                raise ValueError(
                    "Pass features explicitly for a model fitted outside the accessor."
                )
            feature_tuple = schema.features
        else:
            feature_tuple = self._feature_builder.normalize_features(features)
        current = FeatureSchema.from_reflectance(self._obj.reflectance, feature_tuple)
        if schema is not None and current != schema:
            raise ValueError(
                "Prediction feature schema or wavelength coordinates differ from training."
            )
        return feature_tuple

    def predict_proba(
        self,
        estimator: HGBClassifier | None = None,
        output_name: str = "class_probability",
        use_mask: bool = False,
        features: list[FeatureName] | tuple[FeatureName, ...] | None = None,
    ) -> xr.Dataset:
        """Return lazy probabilities on ``(box, line, sample, class)``.

        Args:
            estimator (HGBClassifier | None): Trained model. None uses the model
                stored by fitting or tuning on this accessor.
            output_name (str): Output variable name. Defaults to "class_probability".
            use_mask (bool): Apply the dataset mask when present. Defaults to False.
            features (list[FeatureName] | tuple[FeatureName, ...] | None): Features
                to use. None reuses the model's schema; explicit features are
                required for a model fitted directly on a NumPy matrix.

        Returns:
            xr.Dataset: Copy of the input with a float64 probability variable on
            ``(box, line, sample, class)``. Class coordinates are the fitted labels.
            Dask-backed input stays lazy. Invalid or masked pixels have NaN for
            every class; finite rows sum to one.

        Raises:
            ValueError: If no valid fitted model is available, its feature schema
                is incompatible, or existing class coordinates conflict.

        Notes:
            Probabilities are model outputs, not independently calibrated
            confidence. No extra class is allocated to the unlabeled sentinel.
        """
        model = self._classifier if estimator is None else estimator
        if not isinstance(model, HGBClassifier):
            raise ValueError("A fitted HGBClassifier is required.")
        feature_tuple = self._prediction_features(model, features)
        probability = self._predictor.predict_chunkwise(
            model,
            unlabeled=0,
            use_mask=use_mask,
            features=feature_tuple,
            probabilities=True,
        )
        if "class" in self._obj.dims and not self._obj.get_index("class").equals(
            probability.get_index("class")
        ):
            raise ValueError(
                "Existing class coordinates differ from the fitted labels."
            )
        probability.attrs["long_name"] = "Predicted class probability"
        result = self._obj.copy()
        result[output_name] = probability
        return result

    def _validate_label_range(self, value: int, name: str) -> None:
        """Validate class label value against uint8 range.

        Args:
            value (int): Label value to validate.
            name (str): Parameter name for error messages.

        Raises:
            ValueError: If ``value`` is outside ``[0, 255]``.
        """
        if not isinstance(value, (int, np.integer)) or value < 0 or value > 255:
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
