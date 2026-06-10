import numpy as np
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