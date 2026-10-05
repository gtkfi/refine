import inspect
import re

import numpy as np
import pytest
import xarray as xr
from dask.array import Array

import refine
from refine.ml import FeatureName, HGBClassifier, make_hgb_classifier
from refine.ml.predict import Predictor
from refine.ml.selection import _metrics, evaluate_grouped, tune_grouped
from refine.ml.training import TrainingBuilder, sample_training_indices


def test_public_ml_docstrings_cover_parameters_and_returns() -> None:
    functions = (
        refine.MachineLearning.fit_classifier,
        refine.MachineLearning.make_hgb_classifier,
        refine.MachineLearning.cross_validate_classifier,
        refine.MachineLearning.tune_classifier,
        refine.MachineLearning.predict_class,
        refine.MachineLearning.predict_proba,
        HGBClassifier.__init__,
        HGBClassifier.fit,
        HGBClassifier.from_sklearn,
        HGBClassifier.predict,
        HGBClassifier.predict_proba,
        make_hgb_classifier,
        Predictor.predict_chunkwise,
        Predictor.predict_hgb,
        TrainingBuilder.build_training_data,
        sample_training_indices,
        evaluate_grouped,
        tune_grouped,
    )
    for function in functions:
        doc = inspect.getdoc(function)
        assert doc is not None, function.__qualname__
        assert "Args:" in doc, function.__qualname__
        if function.__name__ != "__init__":
            assert "Returns:" in doc, function.__qualname__
        for parameter in inspect.signature(function).parameters:
            if parameter not in ("self", "cls"):
                assert re.search(
                    rf"^\s+{re.escape(parameter)} \(", doc, re.MULTILINE
                ), (function.__qualname__, parameter)


@pytest.mark.parametrize(
    "predicted, precision, recall, f1, macro",
    [
        (
            [1, 2, 2, 3],
            [1.0, 0.5, 0.0],
            [0.5, 0.5, np.nan],
            [2 / 3, 0.5, 0.0],
            7 / 18,
        ),
        (
            [1, 1, 1, 1],
            [0.5, np.nan, np.nan],
            [1.0, 0.0, np.nan],
            [2 / 3, 0.0, np.nan],
            2 / 9,
        ),
    ],
)
def test_per_class_metrics_distinguish_undefined_from_zero(
    predicted: list[int],
    precision: list[float],
    recall: list[float],
    f1: list[float],
    macro: float,
) -> None:
    result = _metrics(
        np.array([1, 1, 2, 2]), np.array(predicted), np.array([1, 2, 3])
    )
    np.testing.assert_allclose(result.precision, precision, equal_nan=True)
    np.testing.assert_allclose(result.recall, recall, equal_nan=True)
    np.testing.assert_allclose(result.f1, f1, equal_nan=True)
    np.testing.assert_array_equal(result.support, [2, 2, 0])
    np.testing.assert_array_equal(result.support, result.confusion_matrix.sum(axis=1))
    assert result.f1_macro == pytest.approx(macro)
    assert result.balanced_accuracy == pytest.approx(0.5)


def test_grouped_cv_separates_boxes_and_samples_only_training() -> None:
    ds = make_learning_dataset()
    result = ds.ml.cross_validate_classifier(
        HGBClassifier(max_iter=5), n_splits=4, max_pixels=80, random_state=42
    )
    assert ds.ml._classifier is None
    assert result.metrics.confusion_matrix.sum().item() == ds.roi.size
    assert result.predictions.sizes["pixel"] == ds.roi.size
    for name in ("precision", "recall", "f1", "support"):
        assert result.metrics[name].dims == ("fold", "class")
    np.testing.assert_array_equal(
        result.metrics.support,
        result.metrics.confusion_matrix.sum("predicted_class"),
    )
    for fold in result.metrics.fold.values:
        rows = result.predictions.where(result.predictions.fold == fold, drop=True)
        expected = _metrics(
            rows.truth.values,
            rows.prediction.values,
            result.metrics.coords["class"].values,
        )
        for name in ("precision", "recall", "f1", "support"):
            np.testing.assert_allclose(
                result.metrics[name].sel(fold=fold),
                getattr(expected, name),
                equal_nan=True,
            )
    for split in result.splits:
        assert not set(split.train_boxes) & set(split.test_boxes)
        assert len(split.train_pixel_indices) == 80
        assert len(split.test_pixel_indices) == 100
        assert set(split.train_pixel_indices // 50) <= set(split.train_boxes)
    repeated = ds.ml.cross_validate_classifier(
        HGBClassifier(max_iter=5), n_splits=4, max_pixels=80, random_state=42
    )
    xr.testing.assert_equal(result.predictions, repeated.predictions)


def test_nested_tuning_keeps_outer_boxes_out_of_inner_search() -> None:
    ds = make_learning_dataset()
    kwargs = dict(
        estimator=HGBClassifier(max_iter=5),
        param_distributions={"min_samples_leaf": [5, 10]},
        n_iter=2,
        outer_splits=4,
        inner_splits=2,
        max_pixels=100,
        random_state=42,
    )
    result = ds.ml.tune_classifier(**kwargs)
    assert result.classifier is ds.ml._classifier
    assert result.classifier.early_stopping is False
    assert {"precision", "recall", "f1", "support"} <= set(result.validation.metrics)
    assert len(result.validation.searches) == 4
    for outer, inner_search in zip(
        result.validation.splits, result.validation.searches, strict=True
    ):
        for inner in inner_search.splits:
            assert not set(inner.train_boxes) & set(inner.test_boxes)
            assert set(inner.train_boxes) | set(inner.test_boxes) <= set(
                outer.train_boxes
            )
            assert not set(inner.train_boxes) & set(outer.test_boxes)
            assert len(inner.train_pixel_indices) <= 100
    repeated = ds.ml.tune_classifier(**kwargs)
    xr.testing.assert_equal(
        result.validation.predictions, repeated.validation.predictions
    )
    assert result.search.best_params == repeated.search.best_params
    prediction = ds.ml.predict_class().class_prediction.values.ravel()
    matrix = ds.reflectance.values.reshape(-1, 3)
    np.testing.assert_array_equal(prediction, result.classifier._model.predict(matrix))


def test_grouped_validation_rejects_insufficient_groups_and_random_early_stopping() -> (
    None
):
    ds = make_learning_dataset()
    with pytest.raises(ValueError, match="Not enough labeled boxes"):
        ds.ml.cross_validate_classifier(n_splits=9)
    with pytest.raises(ValueError, match="early_stopping=False"):
        ds.ml.cross_validate_classifier(HGBClassifier(early_stopping=True))
    ds.roi.values[:] = 1
    ds.roi.values[0, 0, 0] = 2
    with pytest.raises(ValueError, match="fewer than two boxes"):
        ds.ml.cross_validate_classifier(n_splits=4)


def test_model_transfer_uses_fitted_features_and_validates_wavelengths() -> None:
    ds = make_learning_dataset()
    model = ds.ml.fit_classifier(
        HGBClassifier(max_iter=5), features=["mean_reflectance"]
    )
    expected = ds.ml.predict_class().class_prediction
    transferred = ds.copy().ml.predict_class(estimator=model).class_prediction
    xr.testing.assert_equal(transferred, expected)
    with pytest.raises(ValueError, match="schema"):
        ds.ml.predict_class(estimator=model, features=["spectral_std"])
    with pytest.raises(ValueError, match="wavelength"):
        ds.assign_coords(wl=[501.0, 600.0, 700.0]).ml.predict_class(estimator=model)


def test_selected_training_rows_and_groups_stay_aligned() -> None:
    ds = make_learning_dataset().chunk({"box": 1, "wl": -1})
    data = ds.ml._training.build_training_data(
        0, False, 50, 42, ("spectral", "mean_reflectance"), True
    )
    expected = ds.reflectance.values.reshape(-1, 3)[data.pixel_indices]
    np.testing.assert_allclose(data.X[:, :3], expected)
    np.testing.assert_allclose(data.X[:, 3], expected.mean(axis=1))
    np.testing.assert_array_equal(data.y, ds.roi.values.ravel()[data.pixel_indices])
    np.testing.assert_array_equal(data.groups, data.pixel_indices // 50)
    assert len(data.y) == 50


def test_stratified_sampling_preserves_rare_classes_and_seed() -> None:
    labels = np.array([1] * 100 + [2] * 2 + [3])
    first = sample_training_indices(labels, 10, 42, True)
    np.testing.assert_array_equal(first, sample_training_indices(labels, 10, 42, True))
    assert set(labels[first]) == {1, 2, 3}
    assert len(np.unique(first)) == 10
    with pytest.raises(ValueError, match="number of classes"):
        sample_training_indices(labels, 2, 42, True)
    with pytest.raises(ValueError, match="positive integer"):
        sample_training_indices(labels, 0, 42)


def make_learning_dataset() -> xr.Dataset:
    rng = np.random.default_rng(42)
    reflectance = rng.normal(size=(8, 5, 10, 3)).astype(np.float32)
    labels = np.where(reflectance[..., 0] > 1.0, 2, 1).astype(np.uint8)
    return xr.Dataset(
        {
            "reflectance": (("box", "line", "sample", "wl"), reflectance),
            "roi": (("box", "line", "sample"), labels),
        },
        coords={
            "box": np.arange(8),
            "line": np.arange(5),
            "sample": np.arange(10),
            "wl": [500.0, 600.0, 700.0],
        },
    )


@pytest.mark.parametrize("multiclass", [False, True])
@pytest.mark.parametrize("learning_rate", [0.05, 0.3])
def test_exported_predictions_match_sklearn(
    multiclass: bool, learning_rate: float
) -> None:
    rng = np.random.default_rng(42)
    features = rng.normal(size=(600, 3)).astype(np.float32)
    labels = np.where(features[:, 0] > 1.0, 2, 1)
    if multiclass:
        labels[features[:, 1] > 0.5] = 3
    model = HGBClassifier(random_state=0, max_iter=30, learning_rate=learning_rate).fit(
        features, labels
    )
    assert model._model is not None
    assert np.any(model.exported_parameters()[1] >= 0)
    np.testing.assert_array_equal(
        model.predict(features), model._model.predict(features)
    )
    np.testing.assert_allclose(
        model.predict_proba(features),
        model._model.predict_proba(features),
        rtol=1e-10,
        atol=1e-12,
    )


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("features", [("spectral",), ("mean_reflectance",)])
def test_accessor_probabilities_match_sklearn_and_mask_invalid(
    lazy: bool, features: tuple[FeatureName, ...]
) -> None:
    ds = make_learning_dataset()
    model = ds.ml.fit_classifier(HGBClassifier(max_iter=10), features=features)
    matrix = ds.ml._training.feature_matrix_for_fit(ds.reflectance, features)
    expected = model._model.predict_proba(matrix)
    if lazy:
        ds = ds.chunk({"box": 1, "wl": -1})
    result = ds.ml.predict_proba(estimator=model).class_probability
    assert result.dims == ("box", "line", "sample", "class")
    assert isinstance(result.data, Array) == lazy
    np.testing.assert_array_equal(result.coords["class"], model.classes_)
    np.testing.assert_allclose(result.compute().values.reshape(-1, 2), expected)
    ds = ds.compute().copy(deep=True)
    ds.reflectance.values[0, 0, 0, :] = np.nan
    ds["mask"] = xr.ones_like(ds.roi, dtype=bool)
    ds["mask"].values[0, 0, 1] = False
    result = ds.ml.predict_proba(
        estimator=model, use_mask=True
    ).class_probability.values
    assert np.isnan(result[0, 0, :2]).all()
    np.testing.assert_allclose(result[1:].sum(axis=-1), 1.0)


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize(
    "features", [("mean_reflectance",), ("spectral",), ("spectral", "mean_reflectance")]
)
def test_prediction_matches_feature_matrix(
    features: tuple[FeatureName, ...], lazy: bool
) -> None:
    ds = make_learning_dataset()
    if features == ("mean_reflectance",):
        ds["roi"] = xr.where(ds.reflectance.mean("wl") > 0, 2, 1)
    if lazy:
        ds = ds.chunk({"box": 2, "line": -1, "sample": -1, "wl": -1})
    model = ds.ml.fit_classifier(
        HGBClassifier(random_state=0, max_iter=30), features=features
    )
    matrix = ds.ml._training.feature_matrix_for_fit(ds.reflectance, features)
    predicted = ds.ml.predict_class().class_prediction.compute().values.ravel()
    np.testing.assert_array_equal(predicted, model._model.predict(matrix))


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_unmasked_invalid_pixels_are_unlabeled(invalid: float) -> None:
    ds = make_learning_dataset()
    model = ds.ml.fit_classifier(HGBClassifier(random_state=0, max_iter=5))
    ds.reflectance.values[0, 0, 0, 0] = invalid
    assert ds.ml.predict_class(estimator=model).class_prediction.values[0, 0, 0] == 0


@pytest.mark.parametrize("labels", [[1, 257], [-1, 2], [1.5, 2.5]])
def test_labels_validated_before_uint8_conversion(labels: list[float]) -> None:
    with pytest.raises(ValueError, match="integers in range"):
        HGBClassifier().fit(np.ones((2, 1)), np.asarray(labels))


def test_evaluation_validates_labels_and_unique_boxes_before_fitting() -> None:
    ds = make_learning_dataset()
    ds["roi"] = ds.roi.astype(np.int64)
    ds.roi.values[0, 0, 0] = 257
    with pytest.raises(ValueError, match="integers in range"):
        ds.ml.cross_validate_classifier()
    duplicate_boxes = make_learning_dataset().assign_coords(box=[0] * 8)
    with pytest.raises(ValueError, match="must be unique"):
        duplicate_boxes.ml.cross_validate_classifier()


def test_cv_filters_invalid_and_masked_rows_without_group_misalignment() -> None:
    ds = make_learning_dataset()
    ds.reflectance.values[0, 0, 0, :] = np.nan
    ds["mask"] = xr.ones_like(ds.roi, dtype=bool)
    ds["mask"].values[1, 0, 0] = False
    result = ds.ml.cross_validate_classifier(
        HGBClassifier(max_iter=2), n_splits=4, use_mask=True, random_state=0
    )
    assert result.predictions.sizes["pixel"] == ds.roi.size - 2
    assert 0 not in result.predictions.pixel
    assert 50 not in result.predictions.pixel
    np.testing.assert_array_equal(
        result.predictions.box, result.predictions.pixel // 50
    )


def test_native_export_compatibility_guard() -> None:
    ds = make_learning_dataset()
    model = ds.ml.fit_classifier(HGBClassifier(max_iter=2))
    del model._model._baseline_prediction
    with pytest.raises(RuntimeError, match="Unsupported sklearn"):
        model._export_tree_parameters()


def test_nested_tuning_rejects_invalid_options_and_insufficient_inner_boxes() -> None:
    ds = make_learning_dataset().isel(box=slice(0, 4))
    with pytest.raises(ValueError, match="Not enough labeled boxes"):
        ds.ml.tune_classifier(outer_splits=2, inner_splits=3, n_iter=1)
    with pytest.raises(ValueError, match="scoring must"):
        ds.ml.tune_classifier(outer_splits=2, inner_splits=2, scoring="accuracy")
    with pytest.raises(ValueError, match="early_stopping=False"):
        ds.ml.tune_classifier(
            outer_splits=2,
            inner_splits=2,
            param_distributions={"early_stopping": [True]},
            n_iter=1,
        )


def test_exported_predictions_match_unseen_multiclass_spectra() -> None:
    rng = np.random.default_rng(123)
    training = rng.normal(size=(1000, 5)).astype(np.float32)
    labels = np.where(training[:, 0] > 1.0, 2, 1)
    labels[training[:, 1] > 0.7] = 7
    model = HGBClassifier(max_iter=20, class_weight="balanced", random_state=0)
    model.fit(training, labels)
    assert model._model is not None
    unseen = rng.normal(size=(1000, 5)).astype(np.float32)
    np.testing.assert_array_equal(model.predict(unseen), model._model.predict(unseen))
    np.testing.assert_allclose(
        model.predict_proba(unseen),
        model._model.predict_proba(unseen),
        atol=1e-12,
        rtol=1e-10,
    )


def make_dataset() -> xr.Dataset:
    reflectance = np.array(
        [
            [
                [[0.10, 0.20], [0.20, 0.30], [0.90, 1.00], [0.80, 0.90]],
                [[0.12, 0.22], [0.18, 0.28], [0.88, 0.98], [0.82, 0.92]],
            ]
        ],
        dtype=np.float32,
    )
    roi = np.array([[[1, 1, 2, 2], [1, 1, 2, 2]]], dtype=np.uint8)
    mask = np.ones((1, 2, 4), dtype=bool)

    return xr.Dataset(
        data_vars={
            "reflectance": (("box", "line", "sample", "wl"), reflectance),
            "roi": (("box", "line", "sample"), roi),
            "mask": (("box", "line", "sample"), mask),
        },
        coords={
            "box": [1],
            "line": [0, 1],
            "sample": [0, 1, 2, 3],
            "wl": [500.0, 600.0],
        },
    )


def test_ml_accessor_is_registered() -> None:
    ds = make_dataset()
    assert isinstance(ds.ml, refine.MachineLearning)


def test_make_hgb_classifier_returns_wrapper() -> None:
    ds = make_dataset()

    classifier = ds.ml.make_hgb_classifier(
        random_state=42,
        max_depth=3,
        max_iter=50,
        learning_rate=0.05,
    )

    assert type(classifier).__name__ == "HGBClassifier"
    assert classifier.random_state == 42
    assert classifier.max_depth == 3
    assert classifier.max_iter == 50
    assert classifier.learning_rate == 0.05


def test_fit_classifier_requires_estimator() -> None:
    ds = make_dataset()

    with pytest.raises(ValueError, match="An estimator is required"):
        ds.ml.fit_classifier(estimator=None)


def test_fit_classifier_rejects_non_hgb_estimator() -> None:
    ds = make_dataset()

    class DummyEstimator:
        def fit(self, X: np.ndarray, y: np.ndarray) -> "DummyEstimator":
            return self

        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.zeros(X.shape[0], dtype=np.uint8)

    with pytest.raises(ValueError, match="Only HGBClassifier is supported"):
        ds.ml.fit_classifier(estimator=DummyEstimator())  # type: ignore[arg-type]


def test_fit_and_predict_support_hgb_classifier() -> None:
    ds = make_dataset()

    hgb = ds.ml.make_hgb_classifier(random_state=0, max_depth=3, max_iter=80)
    classifier = ds.ml.fit_classifier(estimator=hgb)
    result = ds.ml.predict_class(output_name="class_prediction_hgb")

    assert type(classifier).__name__ == "HGBClassifier"
    assert "class_prediction_hgb" in result
    predicted_classes = set(np.unique(result["class_prediction_hgb"].values))
    assert predicted_classes <= {0, 1, 2}


def test_hgb_binary_labels_1_and_2_are_preserved() -> None:
    ds = make_dataset()

    hgb = ds.ml.make_hgb_classifier(random_state=0, max_depth=3, max_iter=80)
    ds.ml.fit_classifier(estimator=hgb, unlabeled=0)
    result = ds.ml.predict_class(
        estimator=hgb, output_name="class_prediction_hgb_12", unlabeled=0
    )

    predicted_classes = set(np.unique(result["class_prediction_hgb_12"].values))
    assert predicted_classes <= {1, 2}


def test_hgb_predict_class_handles_mask_and_nans() -> None:
    ds = make_dataset().copy()
    ds["reflectance"][0, 0, 1, 0] = np.nan
    ds["mask"] = xr.DataArray(
        np.array([[[True, False, True, True], [True, True, True, True]]], dtype=bool),
        coords=ds["mask"].coords,
        dims=ds["mask"].dims,
    )

    hgb = ds.ml.make_hgb_classifier(random_state=0, max_depth=3, max_iter=80)
    ds.ml.fit_classifier(estimator=hgb)
    result = ds.ml.predict_class(
        estimator=hgb,
        output_name="class_prediction_hgb",
        use_mask=True,
        unlabeled=0,
    )

    predicted = result["class_prediction_hgb"].values
    assert predicted[0, 0, 1] == 0


def test_predict_class_on_dask_backed_dataset_stays_lazy() -> None:
    ds = make_dataset().chunk({"box": 1, "line": 1, "sample": 2, "wl": -1})

    hgb = ds.ml.make_hgb_classifier(random_state=0, max_depth=3, max_iter=80)
    ds.ml.fit_classifier(estimator=hgb)
    result = ds.ml.predict_class(output_name="class_prediction_dask")

    assert "class_prediction_dask" in result
    assert isinstance(result["class_prediction_dask"].data, Array)
    assert result["class_prediction_dask"].dims == ("box", "line", "sample")


def test_predict_class_on_dask_backed_dataset_respects_mask() -> None:
    ds = make_dataset().chunk({"box": 1, "line": 1, "sample": 2, "wl": -1})
    mask = np.array(
        [[[True, False, True, True], [False, False, True, True]]], dtype=bool
    )
    ds["mask"] = xr.DataArray(
        mask, coords=ds["mask"].coords, dims=ds["mask"].dims
    ).chunk({"box": 1, "line": 1, "sample": 2})

    hgb = ds.ml.make_hgb_classifier(random_state=0, max_depth=3, max_iter=80)
    ds.ml.fit_classifier(estimator=hgb)
    result = ds.ml.predict_class(output_name="class_prediction_dask", use_mask=True)

    predicted = result["class_prediction_dask"].compute().values
    assert predicted[0, 0, 1] == 0
    assert predicted[0, 1, 0] == 0
    assert predicted[0, 1, 1] == 0


def test_fit_and_predict_hgb_with_image_edge_distance() -> None:
    ds = make_dataset()

    hgb = ds.ml.make_hgb_classifier(random_state=0, max_depth=3, max_iter=80)
    ds.ml.fit_classifier(estimator=hgb, features=["spectral", "edge_distance"])
    result = ds.ml.predict_class(
        estimator=hgb,
        output_name="class_prediction_hgb_edge",
        features=["spectral", "edge_distance"],
    )

    assert "class_prediction_hgb_edge" in result
    predicted = result["class_prediction_hgb_edge"].values
    assert predicted.shape == ds["roi"].shape


def test_hgb_exported_parameters_available_after_fit() -> None:
    ds = make_dataset()

    hgb = ds.ml.make_hgb_classifier(random_state=0, max_depth=3, max_iter=80)
    ds.ml.fit_classifier(estimator=hgb)

    (
        classes,
        feature_idx,
        threshold,
        left_child,
        right_child,
        leaf_value,
        tree_offsets,
        class_tree_start,
        class_tree_end,
        baseline,
    ) = hgb.exported_parameters()

    assert classes.ndim == 1
    assert feature_idx.ndim == 1
    assert threshold.shape == feature_idx.shape
    assert left_child.shape == feature_idx.shape
    assert right_child.shape == feature_idx.shape
    assert leaf_value.shape == feature_idx.shape
    assert tree_offsets.ndim == 1
    assert class_tree_start.shape == classes.shape
    assert class_tree_end.shape == classes.shape
    assert baseline.shape == classes.shape


def test_hgb_exported_parameter_dataarrays_are_cached() -> None:
    ds = make_dataset()

    hgb = ds.ml.make_hgb_classifier(random_state=0, max_depth=3, max_iter=80)
    ds.ml.fit_classifier(estimator=hgb)

    first = hgb.exported_parameter_dataarrays()
    second = hgb.exported_parameter_dataarrays()

    assert first is second


def test_fit_and_predict_with_scalar_and_sobel_features() -> None:
    ds = make_dataset()

    hgb = ds.ml.make_hgb_classifier(random_state=0, max_depth=3, max_iter=80)
    ds.ml.fit_classifier(
        estimator=hgb,
        features=["spectral", "mean_reflectance", "sobel_h", "sobel_v"],
    )
    result = ds.ml.predict_class(
        estimator=hgb,
        output_name="class_prediction_hgb_extra",
        features=["spectral", "mean_reflectance", "sobel_h", "sobel_v"],
    )

    assert "class_prediction_hgb_extra" in result
    predicted = result["class_prediction_hgb_extra"].values
    assert predicted.shape == ds["roi"].shape


def test_feature_tensors_scalar_coord_matches_selected_features() -> None:
    ds = make_dataset()
    features = ("spectral", "mean_reflectance", "sobel_h")
    tensors = ds.ml._feature_builder.build_feature_tensors(ds["reflectance"], features)

    assert tuple(tensors.scalar_features.coords["scalar_feature"].values.tolist()) == (
        "mean_reflectance",
        "sobel_h",
    )


def test_spectral_only_tensors_have_zero_scalar_features_and_predict() -> None:
    ds = make_dataset()
    hgb = ds.ml.make_hgb_classifier(random_state=0, max_depth=3, max_iter=80)
    ds.ml.fit_classifier(estimator=hgb, features=("spectral",))

    tensors = ds.ml._feature_builder.build_feature_tensors(
        ds["reflectance"], ("spectral",)
    )
    assert int(tensors.scalar_features.sizes["scalar_feature"]) == 0

    result = ds.ml.predict_class(
        estimator=hgb,
        output_name="class_prediction_hgb_spectral_only",
        features=("spectral",),
    )
    predicted = result["class_prediction_hgb_spectral_only"].values
    assert predicted.shape == ds["roi"].shape


def test_feature_matrix_for_fit_matches_flattened_tensors() -> None:
    ds = make_dataset()
    features = ("spectral", "mean_reflectance", "sobel_h")
    tensors = ds.ml._feature_builder.build_feature_tensors(ds["reflectance"], features)

    matrix_from_fit = ds.ml._training.feature_matrix_for_fit(
        ds["reflectance"], features
    )
    matrix_from_tensors = ds.ml._training.flatten_feature_tensors(tensors)

    np.testing.assert_allclose(matrix_from_fit, matrix_from_tensors)


def test_fit_and_predict_with_new_spatial_features() -> None:
    ds = make_dataset()

    hgb = ds.ml.make_hgb_classifier(random_state=0, max_depth=3, max_iter=80)
    features = [
        "spectral",
        "sobel_magnitude",
        "local_mean_3x3",
        "local_var_3x3",
    ]

    ds.ml.fit_classifier(estimator=hgb, features=features)
    result = ds.ml.predict_class(
        estimator=hgb,
        output_name="class_prediction_hgb_new_spatial",
        features=features,
    )

    assert "class_prediction_hgb_new_spatial" in result
    predicted = result["class_prediction_hgb_new_spatial"].values
    assert predicted.shape == ds["roi"].shape


def test_invalid_feature_name_raises() -> None:
    ds = make_dataset()
    hgb = ds.ml.make_hgb_classifier(random_state=0, max_depth=3, max_iter=20)

    with pytest.raises(ValueError, match="features entries must be one of"):
        ds.ml.fit_classifier(estimator=hgb, features=["spectral", "bad_feature"])  # type: ignore[list-item]


def test_fit_and_predict_with_new_scalar_spectral_features() -> None:
    ds = make_dataset()

    hgb = ds.ml.make_hgb_classifier(random_state=0, max_depth=3, max_iter=80)
    features = [
        "spectral",
        "mean_reflectance",
        "spectral_std",
        "global_slope",
        "deriv1_energy",
        "deriv2_energy",
    ]

    ds.ml.fit_classifier(estimator=hgb, features=features)
    result = ds.ml.predict_class(
        estimator=hgb,
        output_name="class_prediction_hgb_new_scalar",
        features=features,
    )

    assert "class_prediction_hgb_new_scalar" in result
    predicted = result["class_prediction_hgb_new_scalar"].values
    assert predicted.shape == ds["roi"].shape


def test_predict_hgb_with_mixed_features_and_aux_coord() -> None:
    ds = make_dataset().assign_coords(fname=("box", ["sokli-267_1"]))

    hgb = ds.ml.make_hgb_classifier(random_state=0, max_depth=3, max_iter=80)
    features = [
        "spectral",
        "edge_distance",
        "mean_reflectance",
        "spectral_std",
        "global_slope",
        "deriv1_energy",
        "deriv2_energy",
    ]

    ds.ml.fit_classifier(estimator=hgb, features=features)
    result = ds.ml.predict_class(
        estimator=hgb,
        output_name="class_prediction_hgb_mixed_aux_coord",
        features=features,
    )

    assert "class_prediction_hgb_mixed_aux_coord" in result
    predicted = result["class_prediction_hgb_mixed_aux_coord"].values
    assert predicted.shape == ds["roi"].shape


def test_spatial_features_require_box_only_chunking() -> None:
    ds = make_dataset().chunk({"box": 1, "line": 1, "sample": 2, "wl": -1})
    hgb = ds.ml.make_hgb_classifier(random_state=0, max_depth=3, max_iter=80)

    with pytest.raises(ValueError, match="Spatial features require box-only chunking"):
        ds.ml.fit_classifier(estimator=hgb, features=["spectral", "sobel_h"])
