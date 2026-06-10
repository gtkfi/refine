from typing import Protocol

import numpy as np
import xarray as xr
from sklearn.ensemble import RandomForestClassifier

PIXEL_DIMS = ("box", "line", "sample")
REFLECTANCE_VAR = "reflectance"
ROI_VAR = "roi"


class Classifier(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> "Classifier": ...

    def predict(self, X: np.ndarray) -> np.ndarray: ...


@xr.register_dataset_accessor("ml")
class MachineLearning:
    def __init__(self, ds: xr.Dataset) -> None:
        self._obj = ds
        self._classifier: Classifier | None = None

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
        n_estimators: int = 100,
        random_state: int | None = None,
    ) -> Classifier:
        """Fit a pixel classifier from ROI-labeled pixels.

        Args:
            estimator: Scikit-learn compatible classifier. If None,
                RandomForestClassifier is used.
            unlabeled (int, optional): ROI value for unlabeled pixels. Defaults to 0.
            use_mask (bool, optional): If True, train only where mask is True when a
                mask variable exists. Defaults to False.
            max_pixels (int | None, optional): Maximum number of labeled pixels to use.
                Defaults to None.
            n_estimators (int, optional): Number of trees for the default
                RandomForestClassifier. Defaults to 100.
            random_state (int | None, optional): Random seed for sampling and the
                default RandomForestClassifier. Defaults to None.

        Returns:
            Fitted scikit-learn classifier.
        """
        X, y = self._training_data(
            unlabeled=unlabeled,
            use_mask=use_mask,
            max_pixels=max_pixels,
            random_state=random_state,
        )

        if estimator is None:
            estimator = RandomForestClassifier(
                n_estimators=n_estimators,
                random_state=random_state,
            )

        self._classifier = estimator.fit(X, y)
        return self._classifier

    def predict_class(
        self,
        estimator: Classifier | None = None,
        output_name: str = "class_prediction",
        unlabeled: int = 0,
        use_mask: bool = False,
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
        X = np.asarray(features.to_numpy())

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
    ) -> tuple[np.ndarray, np.ndarray]:
        ds = self._obj
        self.validate_roi()
        features = self._stack_reflectance()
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
        y = np.asarray(roi.to_numpy())
        valid = np.isfinite(X).all(axis=1)
        X = X[valid]
        y = y[valid]

        if len(y) == 0:
            raise ValueError("No ROI-labeled training pixels found.")

        return X, y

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