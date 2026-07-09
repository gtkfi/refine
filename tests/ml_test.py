import numpy as np
import pytest
import xarray as xr
from dask.array import Array

import refine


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

    assert type(classifier).__name__ == "HGBDAClassifier"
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

    with pytest.raises(ValueError, match="Only HGBDAClassifier is supported"):
        ds.ml.fit_classifier(estimator=DummyEstimator())  # type: ignore[arg-type]


def test_fit_and_predict_support_hgb_classifier() -> None:
    ds = make_dataset()

    hgb = ds.ml.make_hgb_classifier(random_state=0, max_depth=3, max_iter=80)
    classifier = ds.ml.fit_classifier(estimator=hgb)
    result = ds.ml.predict_class(output_name="class_prediction_hgb")

    assert type(classifier).__name__ == "HGBDAClassifier"
    assert "class_prediction_hgb" in result
    predicted_classes = set(np.unique(result["class_prediction_hgb"].values))
    assert predicted_classes <= {0, 1, 2}


def test_hgb_binary_labels_1_and_2_are_preserved() -> None:
    ds = make_dataset()

    hgb = ds.ml.make_hgb_classifier(random_state=0, max_depth=3, max_iter=80)
    ds.ml.fit_classifier(estimator=hgb, unlabeled=0)
    result = ds.ml.predict_class(estimator=hgb, output_name="class_prediction_hgb_12", unlabeled=0)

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
    mask = np.array([[[True, False, True, True], [False, False, True, True]]], dtype=bool)
    ds["mask"] = xr.DataArray(mask, coords=ds["mask"].coords, dims=ds["mask"].dims).chunk(
        {"box": 1, "line": 1, "sample": 2}
    )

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

    tensors = ds.ml._feature_builder.build_feature_tensors(ds["reflectance"], ("spectral",))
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

    matrix_from_fit = ds.ml._training.feature_matrix_for_fit(ds["reflectance"], features)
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
