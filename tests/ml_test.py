import numpy as np
import pytest
import xarray as xr

import refine


class ThresholdClassifier:
    def fit(self, X: np.ndarray, y: np.ndarray) -> "ThresholdClassifier":
        self.threshold = float(X[:, 0].mean())
        self.low_class = int(y[X[:, 0].argmin()])
        self.high_class = int(y[X[:, 0].argmax()])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(X[:, 0] < self.threshold, self.low_class, self.high_class)


class ShapeRecordingClassifier:
    def __init__(self) -> None:
        self.fit_shape: tuple[int, int] | None = None
        self.predict_shape: tuple[int, int] | None = None
        self.majority_class: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ShapeRecordingClassifier":
        self.fit_shape = X.shape
        values, counts = np.unique(y, return_counts=True)
        self.majority_class = int(values[np.argmax(counts)])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.predict_shape = X.shape
        return np.full(X.shape[0], self.majority_class, dtype=np.int32)


def make_dataset() -> xr.Dataset:
    reflectance = np.array(
        [[[[0.1, 0.2], [0.2, 0.3], [0.9, 1.0]], [[0.8, 0.9], [0.0, 0.1], [0.7, 0.8]]]],
        dtype=np.float32,
    )
    roi = np.array([[[1, 1, 2], [2, 0, 2]]], dtype=np.uint8)
    mask = np.zeros((1, 2, 3), dtype=bool)

    return xr.Dataset(
        data_vars={
            "reflectance": (("box", "line", "sample", "wl"), reflectance),
            "roi": (("box", "line", "sample"), roi),
            "mask": (("box", "line", "sample"), mask),
        },
        coords={
            "box": [1],
            "line": [0, 1],
            "sample": [0, 1, 2],
            "wl": [500.0, 600.0],
        },
    )


def test_ml_accessor_is_registered() -> None:
    ds = make_dataset()

    assert isinstance(ds.ml, refine.MachineLearning)


def test_fit_classifier_stores_model_and_predict_class_uses_it() -> None:
    ds = make_dataset()

    classifier = ds.ml.fit_classifier(estimator=ThresholdClassifier())
    result = ds.ml.predict_class()

    assert isinstance(classifier, ThresholdClassifier)
    assert "class_prediction" in result
    assert result["class_prediction"].dims == ("box", "line", "sample")
    assert set(np.unique(result["class_prediction"].values)) <= {1, 2}


def test_fit_classifier_does_not_use_mask_by_default() -> None:
    ds = make_dataset()

    classifier = ds.ml.fit_classifier(estimator=ThresholdClassifier())

    assert isinstance(classifier, ThresholdClassifier)


def test_fit_classifier_can_use_mask_when_requested() -> None:
    ds = make_dataset()

    try:
        ds.ml.fit_classifier(estimator=ThresholdClassifier(), use_mask=True)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError when mask removes all ROI pixels.")


def test_fit_and_predict_support_snv_preprocessing() -> None:
    ds = make_dataset()

    classifier = ds.ml.fit_classifier(
        estimator=ThresholdClassifier(),
        preprocess="snv",
    )
    result = ds.ml.predict_class()

    assert isinstance(classifier, ThresholdClassifier)
    assert "class_prediction" in result
    assert result["class_prediction"].dtype == np.int32


def test_fit_and_predict_support_unit_vector_preprocessing() -> None:
    ds = make_dataset()

    classifier = ds.ml.fit_classifier(
        estimator=ThresholdClassifier(),
        preprocess="unit_vector",
    )
    result = ds.ml.predict_class(preprocess="unit_vector")

    assert isinstance(classifier, ThresholdClassifier)
    assert "class_prediction" in result
    assert result["class_prediction"].dtype == np.int32


def test_invalid_preprocess_raises_value_error() -> None:
    ds = make_dataset()

    with pytest.raises(ValueError, match="preprocess must be one of"):
        ds.ml.fit_classifier(estimator=ThresholdClassifier(), preprocess="bad")


def test_fit_and_predict_support_builtin_pls_binary() -> None:
    ds = make_dataset()

    classifier = ds.ml.fit_classifier(estimator=ds.ml.make_pls_classifier(n_components=2))
    result = ds.ml.predict_class()

    assert "PLSDAClassifier" in type(classifier).__name__
    assert "class_prediction" in result
    predicted_classes = set(np.unique(result["class_prediction"].values))
    assert predicted_classes <= {0, 1, 2}


def test_fit_and_predict_support_builtin_pls_multiclass() -> None:
    reflectance = np.array(
        [
            [
                [[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]],
                [[0.4, 0.4], [0.5, 0.5], [0.6, 0.6]],
            ]
        ],
        dtype=np.float32,
    )
    roi = np.array([[[1, 2, 3], [1, 2, 3]]], dtype=np.uint8)
    ds = xr.Dataset(
        data_vars={
            "reflectance": (("box", "line", "sample", "wl"), reflectance),
            "roi": (("box", "line", "sample"), roi),
        },
        coords={
            "box": [1],
            "line": [0, 1],
            "sample": [0, 1, 2],
            "wl": [500.0, 600.0],
        },
    )

    classifier = ds.ml.fit_classifier(estimator=ds.ml.make_pls_classifier(n_components=2))
    result = ds.ml.predict_class()

    assert "PLSDAClassifier" in type(classifier).__name__
    predicted_classes = set(np.unique(result["class_prediction"].values))
    assert predicted_classes <= {1, 2, 3}
    assert len(predicted_classes) >= 2


def test_make_rf_classifier_returns_sklearn_forest() -> None:
    ds = make_dataset()

    classifier = ds.ml.make_rf_classifier(n_estimators=25, random_state=42)

    assert type(classifier).__name__ == "RandomForestClassifier"
    assert classifier.n_estimators == 25


def test_fit_classifier_uses_default_rf_when_estimator_missing() -> None:
    ds = make_dataset()

    classifier = ds.ml.fit_classifier(random_state=42)

    assert type(classifier).__name__ == "RandomForestClassifier"


def test_make_hgb_classifier_returns_sklearn_hist_gradient_boosting() -> None:
    ds = make_dataset()

    classifier = ds.ml.make_hgb_classifier(
        random_state=42,
        max_depth=3,
        max_iter=50,
        learning_rate=0.05,
    )

    assert type(classifier).__name__ == "HistGradientBoostingClassifier"
    assert classifier.max_depth == 3
    assert classifier.max_iter == 50
    assert classifier.learning_rate == 0.05


def test_fit_and_predict_support_hgb_classifier() -> None:
    ds = make_dataset()

    hgb = ds.ml.make_hgb_classifier(random_state=42, max_iter=20)
    classifier = ds.ml.fit_classifier(estimator=hgb, preprocess="none")
    result = ds.ml.predict_class(output_name="class_prediction_hgb")

    assert type(classifier).__name__ == "HistGradientBoostingClassifier"
    assert "class_prediction_hgb" in result
    predicted_classes = set(np.unique(result["class_prediction_hgb"].values))
    assert predicted_classes <= {0, 1, 2}


def test_image_edge_distance_adds_one_feature_in_fit() -> None:
    ds = make_dataset()
    recorder = ShapeRecordingClassifier()

    ds.ml.fit_classifier(
        estimator=recorder,
        use_image_edge_distance=True,
        preprocess="none",
    )

    assert recorder.fit_shape is not None
    # Original dataset has 2 spectral features, image-edge distance adds one.
    assert recorder.fit_shape[1] == 3


def test_image_edge_distance_setting_is_inherited_in_predict() -> None:
    ds = make_dataset()
    recorder = ShapeRecordingClassifier()

    ds.ml.fit_classifier(
        estimator=recorder,
        use_image_edge_distance=True,
        preprocess="none",
    )
    ds.ml.predict_class(estimator=recorder)

    assert recorder.predict_shape is not None
    assert recorder.predict_shape[1] == 3


def test_image_edge_distance_values_match_expected_on_tiny_grid() -> None:
    ds = make_dataset()
    distances = ds.ml._image_edge_distance_feature_array().reshape(1, 2, 3)

    expected = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=np.float32)
    np.testing.assert_array_equal(distances, expected)