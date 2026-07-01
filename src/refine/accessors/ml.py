from typing import Literal, Protocol

import numpy as np
import xarray as xr
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

PIXEL_DIMS = ("box", "line", "sample")
REFLECTANCE_VAR = "reflectance"
ROI_VAR = "roi"
PreprocessMethod = Literal["none", "snv", "unit_vector"]


class Classifier(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> "Classifier": ...

    def predict(self, X: np.ndarray) -> np.ndarray: ...


class PLSDAClassifier:
    """PLS-DA style classifier using PLSRegression and class score argmax."""

    def __init__(self, n_components: int = 10) -> None:
        self.n_components = n_components
        self._classes: np.ndarray | None = None
        self._model: PLSRegression | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PLSDAClassifier":
        classes = np.unique(y)
        if classes.size < 2:
            raise ValueError("PLS classifier requires at least 2 classes.")

        y_onehot = np.zeros((y.size, classes.size), dtype=np.float32)
        for idx, class_id in enumerate(classes):
            y_onehot[:, idx] = y == class_id

        max_components = min(X.shape[1], X.shape[0] - 1)
        if max_components < 1:
            raise ValueError("Not enough samples/features for PLS classifier.")

        n_components = min(self.n_components, max_components)
        self._model = PLSRegression(n_components=n_components)
        self._model.fit(X, y_onehot)
        self._classes = classes

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._model is None or self._classes is None:
            raise ValueError("PLS classifier is not fitted.")

        scores = np.asarray(self._model.predict(X))
        class_indices = np.argmax(scores, axis=1)

        return self._classes[class_indices]


def make_rf_classifier(
    n_estimators: int = 100,
    random_state: int | None = None,
) -> RandomForestClassifier:
    """Create a RandomForest classifier with project defaults."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
    )


def make_pls_classifier(n_components: int = 10) -> PLSDAClassifier:
    """Create a PLS-DA classifier wrapper with project defaults."""
    return PLSDAClassifier(n_components=n_components)


def make_hgb_classifier(
    random_state: int | None = None,
    max_depth: int | None = None,
    max_iter: int = 100,
    learning_rate: float = 0.1,
) -> HistGradientBoostingClassifier:
    """Create a HistGradientBoosting classifier with project defaults."""
    return HistGradientBoostingClassifier(
        random_state=random_state,
        max_depth=max_depth,
        max_iter=max_iter,
        learning_rate=learning_rate,
    )


@xr.register_dataset_accessor("ml")
class MachineLearning:
    def __init__(self, ds: xr.Dataset) -> None:
        self._obj = ds
        self._classifier: Classifier | None = None
        self._preprocess: PreprocessMethod = "none"
        self._use_image_edge_distance: bool = False

    def validate_roi(self) -> None:
        """Validate that the dataset has an integer ROI variable.

        Raises:
            ValueError: If the ROI variable is missing, has wrong dimensions, or is
                not integer typed.
        """
        ds = self._obj
        if ROI_VAR not in ds:
            raise ValueError(f"Dataset does not contain ROI variable '{ROI_VAR}'.")

        roi = ds[ROI_VAR]
        if roi.dims != PIXEL_DIMS:
            raise ValueError(f"ROI variable must have dimensions {PIXEL_DIMS}.")

        if not np.issubdtype(roi.dtype, np.integer):
            raise ValueError("ROI variable must use an integer dtype.")

    def fit_classifier(
        self,
        estimator: Classifier | None = None,
        unlabeled: int = 0,
        use_mask: bool = False,
        max_pixels: int | None = None,
        random_state: int | None = None,
        preprocess: PreprocessMethod = "none",
        use_image_edge_distance: bool = False,
    ) -> Classifier:
        """Fit a pixel classifier from ROI-labeled pixels.

        Args:
            estimator: Scikit-learn compatible classifier. If None,
                a default RandomForest classifier is created.
            unlabeled (int, optional): ROI value for unlabeled pixels. Defaults to 0.
            use_mask (bool, optional): If True, train only where mask is True when a
                mask variable exists. Defaults to False.
            max_pixels (int | None, optional): Maximum number of labeled pixels to use.
                Defaults to None.
            random_state (int | None, optional): Random seed for sampling and
                the default RandomForestClassifier when estimator is None.
                Defaults to None.
            preprocess (Literal["none", "snv", "unit_vector"], optional):
                Optional on-the-fly spectral preprocessing applied to model input.
                Defaults to "none".
            use_image_edge_distance (bool, optional): If True, appends one
                engineered feature per pixel representing distance to nearest
                full-image border. Defaults to False.

        Returns:
            Fitted scikit-learn classifier.
        """
        X, y = self._training_data(
            unlabeled=unlabeled,
            use_mask=use_mask,
            max_pixels=max_pixels,
            random_state=random_state,
            preprocess=preprocess,
            use_image_edge_distance=use_image_edge_distance,
        )

        if estimator is None:
            estimator = make_rf_classifier(random_state=random_state)

        self._classifier = estimator.fit(X, y)
        self._preprocess = preprocess
        self._use_image_edge_distance = use_image_edge_distance
        return self._classifier

    def make_rf_classifier(
        self,
        n_estimators: int = 100,
        random_state: int | None = None,
    ) -> RandomForestClassifier:
        """Create a RandomForest classifier to pass into fit_classifier()."""
        return make_rf_classifier(
            n_estimators=n_estimators,
            random_state=random_state,
        )

    def make_pls_classifier(self, n_components: int = 10) -> PLSDAClassifier:
        """Create a PLS-DA classifier to pass into fit_classifier()."""
        return make_pls_classifier(n_components=n_components)

    def make_hgb_classifier(
        self,
        random_state: int | None = None,
        max_depth: int | None = None,
        max_iter: int = 100,
        learning_rate: float = 0.1,
    ) -> HistGradientBoostingClassifier:
        """Create a HistGradientBoosting classifier to pass into fit_classifier()."""
        return make_hgb_classifier(
            random_state=random_state,
            max_depth=max_depth,
            max_iter=max_iter,
            learning_rate=learning_rate,
        )

    def predict_class(
        self,
        estimator: Classifier | None = None,
        output_name: str = "class_prediction",
        unlabeled: int = 0,
        use_mask: bool = False,
        preprocess: PreprocessMethod | None = None,
        use_image_edge_distance: bool | None = None,
    ) -> xr.Dataset:
        """Predict pixel classes and return a dataset with the prediction variable.

        Args:
            estimator: Fitted scikit-learn compatible classifier. If None, uses
                the classifier most recently fitted with fit_classifier().
            output_name (str, optional): Output variable name. Defaults to
                "class_prediction".
            unlabeled (int, optional): Value written outside predicted pixels.
                Defaults to 0.
            use_mask (bool, optional): If True, predict only where mask is True when a
                mask variable exists. Defaults to False.
            preprocess (Literal["none", "snv", "unit_vector"] | None, optional):
                Optional on-the-fly spectral preprocessing applied to prediction
                input. If None, uses the preprocessing used in the most recent
                fit_classifier() call. Defaults to None.
            use_image_edge_distance (bool | None, optional): If True, appends
                one engineered feature per pixel representing distance to nearest
                full-image border. If None, uses the value from the most recent
                fit_classifier() call. Defaults to None.

        Returns:
            xr.Dataset: Dataset with class predictions on (box, line, sample).
        """
        if estimator is None:
            estimator = self._classifier

        if estimator is None:
            raise ValueError(
                "No classifier provided. Call fit_classifier() first or pass an estimator."
            )

        ds = self._obj
        features = self._stack_reflectance()
        use_image_edge_distance = (
            self._use_image_edge_distance
            if use_image_edge_distance is None
            else use_image_edge_distance
        )
        if use_image_edge_distance:
            features = self._append_image_edge_distance_feature(features)
        X = np.asarray(features.to_numpy())
        preprocess = self._preprocess if preprocess is None else preprocess
        X = self._apply_preprocessing(X, preprocess)

        valid = np.isfinite(X).all(axis=1)
        if use_mask and "mask" in ds:
            mask = ds["mask"].stack(pixel=PIXEL_DIMS).transpose("pixel")
            valid &= np.asarray(mask.to_numpy(), dtype=bool)

        predictions = np.full(features.sizes["pixel"], unlabeled, dtype=np.int32)
        if valid.any():
            predictions[valid] = estimator.predict(X[valid])

        prediction = xr.DataArray(
            predictions,
            coords={"pixel": features.pixel},
            dims=("pixel",),
        ).unstack("pixel")
        prediction = prediction.transpose(*PIXEL_DIMS)

        result = ds.copy()
        result[output_name] = prediction
        return result

    def _training_data(
        self,
        unlabeled: int,
        use_mask: bool,
        max_pixels: int | None,
        random_state: int | None,
        preprocess: PreprocessMethod,
        use_image_edge_distance: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        ds = self._obj
        self.validate_roi()
        features = self._stack_reflectance()
        if use_image_edge_distance:
            features = self._append_image_edge_distance_feature(features)
        roi = ds[ROI_VAR].stack(pixel=PIXEL_DIMS).transpose("pixel")

        selected = roi != unlabeled
        if use_mask and "mask" in ds:
            mask = ds["mask"].stack(pixel=PIXEL_DIMS).transpose("pixel")
            selected = selected & mask

        features = features.where(selected, drop=True)
        roi = roi.where(selected, drop=True)

        if max_pixels is not None and features.sizes["pixel"] > max_pixels:
            rng = np.random.default_rng(random_state)
            indices = rng.choice(features.sizes["pixel"], max_pixels, replace=False)
            features = features.isel(pixel=indices)
            roi = roi.isel(pixel=indices)

        X = np.asarray(features.to_numpy())
        X = self._apply_preprocessing(X, preprocess)
        y = np.asarray(roi.to_numpy())
        valid = np.isfinite(X).all(axis=1)
        X = X[valid]
        y = y[valid]

        if len(y) == 0:
            raise ValueError("No ROI-labeled training pixels found.")

        return X, y

    def _append_image_edge_distance_feature(
        self, features: xr.DataArray
    ) -> xr.DataArray:
        edge_distance = self._image_edge_distance_feature_array()
        edge_da = xr.DataArray(
            edge_distance,
            coords={"pixel": features.pixel, "model_feature": ["image_edge_distance"]},
            dims=("pixel", "model_feature"),
        )
        return xr.concat([features, edge_da], dim="model_feature")

    def _image_edge_distance_feature_array(self) -> np.ndarray:
        ds = self._obj
        lines = ds.sizes["line"]
        samples = ds.sizes["sample"]

        line_idx = np.arange(lines, dtype=np.int32)
        sample_idx = np.arange(samples, dtype=np.int32)

        line_dist = np.minimum(line_idx, (lines - 1) - line_idx)[:, np.newaxis]
        sample_dist = np.minimum(sample_idx, (samples - 1) - sample_idx)[np.newaxis, :]
        per_pixel = np.minimum(line_dist, sample_dist).astype(np.float32)

        box_count = ds.sizes["box"]
        edge_distance = np.broadcast_to(per_pixel, (box_count, lines, samples))

        return edge_distance.reshape(-1, 1)

    def _apply_preprocessing(
        self,
        X: np.ndarray,
        method: PreprocessMethod,
    ) -> np.ndarray:
        if method not in ("none", "snv", "unit_vector"):
            raise ValueError(
                "preprocess must be one of: 'none', 'snv', 'unit_vector'."
            )

        if method == "none":
            return X

        X_out = X.astype(np.float32, copy=True)

        if method == "snv":
            row_mean = X_out.mean(axis=1, keepdims=True)
            row_std = X_out.std(axis=1, keepdims=True)
            row_std[row_std == 0] = 1.0
            return (X_out - row_mean) / row_std

        row_norm = np.linalg.norm(X_out, axis=1, keepdims=True)
        row_norm[row_norm == 0] = 1.0
        return X_out / row_norm

    def _stack_reflectance(self) -> xr.DataArray:
        ds = self._obj
        if REFLECTANCE_VAR not in ds:
            raise ValueError(
                f"Dataset does not contain feature variable '{REFLECTANCE_VAR}'."
            )

        features = ds[REFLECTANCE_VAR]
        missing_dims = [dim for dim in PIXEL_DIMS if dim not in features.dims]
        if missing_dims:
            raise ValueError(
                f"Feature variable '{REFLECTANCE_VAR}' is missing dimensions {missing_dims}."
            )

        feature_dims = [dim for dim in features.dims if dim not in PIXEL_DIMS]
        features = features.transpose(*PIXEL_DIMS, *feature_dims)
        features = features.stack(pixel=PIXEL_DIMS)

        if len(feature_dims) == 0:
            features = features.expand_dims(model_feature=[REFLECTANCE_VAR])
        elif len(feature_dims) == 1:
            features = features.rename({feature_dims[0]: "model_feature"})
        else:
            features = features.stack(model_feature=feature_dims)

        return features.transpose("pixel", "model_feature")