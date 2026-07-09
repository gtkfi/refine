from typing import Literal, Protocol

import numpy as np
import xarray as xr
from numba import njit, prange
from sklearn.ensemble import HistGradientBoostingClassifier

PIXEL_DIMS = ("box", "line", "sample")
REFLECTANCE_VAR = "reflectance"
ROI_VAR = "roi"
FeatureName = Literal[
    "spectral",
    "edge_distance",
    "sobel_h",
    "sobel_v",
    "sobel_magnitude",
    "local_mean_3x3",
    "local_var_3x3",
    "mean_reflectance",
    "spectral_std",
    "global_slope",
    "deriv1_energy",
    "deriv2_energy",
]
DEFAULT_FEATURES: tuple[FeatureName, ...] = ("spectral",)


class Classifier(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> "Classifier": ...

    def predict(self, X: np.ndarray) -> np.ndarray: ...


class HGBDAClassifier:
    """HistGradientBoosting wrapper with exported tree arrays for inference."""

    def __init__(
        self,
        random_state: int | None = None,
        max_depth: int | None = None,
        max_iter: int = 100,
        learning_rate: float = 0.1,
    ) -> None:
        self.random_state = random_state
        self.max_depth = max_depth
        self.max_iter = max_iter
        self.learning_rate = learning_rate

        self._model: HistGradientBoostingClassifier | None = None
        self._classes: np.ndarray | None = None
        self._feature_idx: np.ndarray | None = None
        self._threshold: np.ndarray | None = None
        self._left_child: np.ndarray | None = None
        self._right_child: np.ndarray | None = None
        self._leaf_value: np.ndarray | None = None
        self._tree_offsets: np.ndarray | None = None
        self._class_tree_start: np.ndarray | None = None
        self._class_tree_end: np.ndarray | None = None
        self._baseline: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HGBDAClassifier":
        model = HistGradientBoostingClassifier(
            random_state=self.random_state,
            max_depth=self.max_depth,
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
        )
        model.fit(X, y)

        self._model = model
        self._classes = np.asarray(model.classes_, dtype=np.uint8)
        self._export_tree_parameters()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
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
        ) = self.exported_parameters()

        X_arr = np.asarray(X, dtype=np.float32)
        out = np.empty(X_arr.shape[0], dtype=np.uint8)
        empty_scalars = np.empty((0,), dtype=np.float32)
        spectral_width = X_arr.shape[1]

        for i in range(X_arr.shape[0]):
            out[i] = evaluate_hgb_pixel_components(
                X_arr[i],
                empty_scalars,
                spectral_width,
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
            )

        return out

    def exported_parameters(
        self,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        if (
            self._classes is None
            or self._feature_idx is None
            or self._threshold is None
            or self._left_child is None
            or self._right_child is None
            or self._leaf_value is None
            or self._tree_offsets is None
            or self._class_tree_start is None
            or self._class_tree_end is None
            or self._baseline is None
        ):
            raise ValueError("HGB exported parameters are not available.")

        return (
            self._classes,
            self._feature_idx,
            self._threshold,
            self._left_child,
            self._right_child,
            self._leaf_value,
            self._tree_offsets,
            self._class_tree_start,
            self._class_tree_end,
            self._baseline,
        )

    def _export_tree_parameters(self) -> None:
        if self._model is None or self._classes is None:
            raise ValueError("HGB classifier is not fitted.")

        model = self._model
        n_classes = self._classes.shape[0]

        baseline_raw = np.asarray(model._baseline_prediction, dtype=np.float32)
        if n_classes == 2 and baseline_raw.shape[1] == 1:
            baseline = np.array([0.0, baseline_raw[0, 0]], dtype=np.float32)
        else:
            baseline = baseline_raw.reshape(-1).astype(np.float32)

        feature_idx: list[int] = []
        threshold: list[float] = []
        left_child: list[int] = []
        right_child: list[int] = []
        leaf_value: list[float] = []
        class_roots: list[list[int]] = [[] for _ in range(n_classes)]

        n_trees_per_iter = len(model._predictors[0]) if model._predictors else 0

        for iter_predictors in model._predictors:
            for cls_idx, predictor in enumerate(iter_predictors):
                nodes = predictor.nodes
                node_offset = len(feature_idx)
                if n_classes == 2 and n_trees_per_iter == 1:
                    class_idx = 1
                else:
                    class_idx = cls_idx
                class_roots[class_idx].append(node_offset)

                for node in nodes:
                    is_leaf = bool(node["is_leaf"])
                    if is_leaf:
                        feature_idx.append(-1)
                        threshold.append(0.0)
                        left_child.append(-1)
                        right_child.append(-1)
                        leaf_value.append(float(node["value"]) * float(model.learning_rate))
                    else:
                        feature_idx.append(int(node["feature_idx"]))
                        threshold.append(float(node["num_threshold"]))
                        left_child.append(node_offset + int(node["left"]))
                        right_child.append(node_offset + int(node["right"]))
                        leaf_value.append(0.0)

        tree_offsets: list[int] = []
        class_tree_start: list[int] = []
        class_tree_end: list[int] = []
        for cls in range(n_classes):
            class_tree_start.append(len(tree_offsets))
            tree_offsets.extend(class_roots[cls])
            class_tree_end.append(len(tree_offsets))

        self._feature_idx = np.asarray(feature_idx, dtype=np.int32)
        self._threshold = np.asarray(threshold, dtype=np.float32)
        self._left_child = np.asarray(left_child, dtype=np.int32)
        self._right_child = np.asarray(right_child, dtype=np.int32)
        self._leaf_value = np.asarray(leaf_value, dtype=np.float32)
        self._tree_offsets = np.asarray(tree_offsets, dtype=np.int32)
        self._class_tree_start = np.asarray(class_tree_start, dtype=np.int32)
        self._class_tree_end = np.asarray(class_tree_end, dtype=np.int32)
        self._baseline = baseline


@njit()
def unflatten_pixel_index(
    flat_idx: int,
    n_line: int,
    n_sample: int,
) -> tuple[int, int, int]:
    box_idx = flat_idx // (n_line * n_sample)
    intra_box_idx = flat_idx % (n_line * n_sample)
    line_idx = intra_box_idx // n_sample
    sample_idx = intra_box_idx % n_sample
    return box_idx, line_idx, sample_idx


@njit(inline="always")
def evaluate_tree_components(
    spectrum: np.ndarray,
    scalar_values: np.ndarray,
    spectral_width: int,
    root_node: int,
    feature_idx: np.ndarray,
    threshold: np.ndarray,
    left_child: np.ndarray,
    right_child: np.ndarray,
    leaf_value: np.ndarray,
) -> float:
    node = root_node

    while True:
        if left_child[node] < 0:
            return leaf_value[node]

        feature = feature_idx[node]
        if feature < spectral_width:
            value = spectrum[feature]
        else:
            scalar_idx = feature - spectral_width
            value = scalar_values[scalar_idx]

        if value <= threshold[node]:
            node = left_child[node]
        else:
            node = right_child[node]


@njit(inline="always")
def evaluate_hgb_pixel_components(
    spectrum: np.ndarray,
    scalar_values: np.ndarray,
    spectral_width: int,
    classes: np.ndarray,
    feature_idx: np.ndarray,
    threshold: np.ndarray,
    left_child: np.ndarray,
    right_child: np.ndarray,
    leaf_value: np.ndarray,
    tree_offsets: np.ndarray,
    class_tree_start: np.ndarray,
    class_tree_end: np.ndarray,
    baseline: np.ndarray,
) -> np.uint8:
    n_classes = classes.shape[0]

    if n_classes == 2:
        # Binary fast path: compare a single margin against 0.
        # This is equivalent to score1 > score0 and avoids carrying two scores.
        margin = baseline[1] - baseline[0]

        for tree_id in range(class_tree_start[1], class_tree_end[1]):
            margin += evaluate_tree_components(
                spectrum,
                scalar_values,
                spectral_width,
                tree_offsets[tree_id],
                feature_idx,
                threshold,
                left_child,
                right_child,
                leaf_value,
            )

        # Keep a fallback for binary exports that may still include class-0 trees.
        for tree_id in range(class_tree_start[0], class_tree_end[0]):
            margin -= evaluate_tree_components(
                spectrum,
                scalar_values,
                spectral_width,
                tree_offsets[tree_id],
                feature_idx,
                threshold,
                left_child,
                right_child,
                leaf_value,
            )

        if margin > 0.0:
            return classes[1]
        return classes[0]

    best_class = 0
    best_score = -np.inf

    for cls in range(n_classes):
        score = baseline[cls]

        for tree_id in range(class_tree_start[cls], class_tree_end[cls]):
            score += evaluate_tree_components(
                spectrum,
                scalar_values,
                spectral_width,
                tree_offsets[tree_id],
                feature_idx,
                threshold,
                left_child,
                right_child,
                leaf_value,
            )

        if score > best_score:
            best_score = score
            best_class = cls

    return classes[best_class]


@njit(parallel=True, fastmath=True)
def predict_hgb_chunk_components(
    chunk_reflectance: np.ndarray,
    chunk_scalar_features: np.ndarray,
    chunk_mask: np.ndarray,
    classes: np.ndarray,
    feature_idx: np.ndarray,
    threshold: np.ndarray,
    left_child: np.ndarray,
    right_child: np.ndarray,
    leaf_value: np.ndarray,
    tree_offsets: np.ndarray,
    class_tree_start: np.ndarray,
    class_tree_end: np.ndarray,
    baseline: np.ndarray,
    n_scalar_active: int,
    has_mask: bool,
    unlabeled: int,
) -> np.ndarray:
    n_box, n_line, n_sample, n_wl = chunk_reflectance.shape
    output = np.empty((n_box, n_line, n_sample), dtype=np.uint8)

    n_pixels = n_box * n_line * n_sample

    for idx in prange(n_pixels):
        box, line, sample = unflatten_pixel_index(idx, n_line, n_sample)

        if has_mask and not chunk_mask[box, line, sample]:
            output[box, line, sample] = np.uint8(unlabeled)
            continue

        valid = True

        for band in range(n_wl):
            if not np.isfinite(chunk_reflectance[box, line, sample, band]):
                valid = False
                break

        if valid and n_scalar_active > 0:
            for scalar_idx in range(n_scalar_active):
                if not np.isfinite(chunk_scalar_features[box, line, sample, scalar_idx]):
                    valid = False
                    break

        if not valid:
            output[box, line, sample] = np.uint8(unlabeled)
            continue

        spectrum = chunk_reflectance[box, line, sample, :]
        scalar_values = chunk_scalar_features[box, line, sample, :]

        output[box, line, sample] = evaluate_hgb_pixel_components(
            spectrum,
            scalar_values,
            n_wl,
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
        )

    return output


@njit(parallel=True, fastmath=True)
def sobel_2d(image: np.ndarray, axis: int) -> np.ndarray:
    n_line, n_sample = image.shape
    out = np.empty((n_line, n_sample), dtype=np.float32)

    for line in prange(n_line):
        l0 = line - 1 if line > 0 else 0
        l2 = line + 1 if line < n_line - 1 else n_line - 1
        for sample in range(n_sample):
            s0 = sample - 1 if sample > 0 else 0
            s2 = sample + 1 if sample < n_sample - 1 else n_sample - 1

            a00 = image[l0, s0]
            a01 = image[l0, sample]
            a02 = image[l0, s2]
            a10 = image[line, s0]
            a12 = image[line, s2]
            a20 = image[l2, s0]
            a21 = image[l2, sample]
            a22 = image[l2, s2]

            if axis == 1:
                val = (a00 + 2.0 * a10 + a20) - (a02 + 2.0 * a12 + a22)
            else:
                val = (a00 + 2.0 * a01 + a02) - (a20 + 2.0 * a21 + a22)

            out[line, sample] = np.float32(val)

    return out


@njit(parallel=True, fastmath=True)
def local_mean_3x3_2d(image: np.ndarray) -> np.ndarray:
    n_line, n_sample = image.shape
    out = np.empty((n_line, n_sample), dtype=np.float32)

    for line in prange(n_line):
        for sample in range(n_sample):
            total = 0.0
            for dl in range(-1, 2):
                l = line + dl
                if l < 0:
                    l = 0
                elif l >= n_line:
                    l = n_line - 1

                for ds in range(-1, 2):
                    s = sample + ds
                    if s < 0:
                        s = 0
                    elif s >= n_sample:
                        s = n_sample - 1

                    total += image[l, s]

            out[line, sample] = np.float32(total / 9.0)

    return out


@njit(parallel=True, fastmath=True)
def local_var_3x3_2d(image: np.ndarray) -> np.ndarray:
    n_line, n_sample = image.shape
    out = np.empty((n_line, n_sample), dtype=np.float32)

    for line in prange(n_line):
        for sample in range(n_sample):
            total = 0.0
            total_sq = 0.0

            for dl in range(-1, 2):
                l = line + dl
                if l < 0:
                    l = 0
                elif l >= n_line:
                    l = n_line - 1

                for ds in range(-1, 2):
                    s = sample + ds
                    if s < 0:
                        s = 0
                    elif s >= n_sample:
                        s = n_sample - 1

                    val = image[l, s]
                    total += val
                    total_sq += val * val

            mean = total / 9.0
            var = (total_sq / 9.0) - (mean * mean)
            if var < 0.0:
                var = 0.0

            out[line, sample] = np.float32(var)

    return out


def make_hgb_classifier(
    random_state: int | None = None,
    max_depth: int | None = None,
    max_iter: int = 100,
    learning_rate: float = 0.1,
) -> HGBDAClassifier:
    """Create a HistGradientBoosting classifier with project defaults."""
    return HGBDAClassifier(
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
        self._features: tuple[FeatureName, ...] = DEFAULT_FEATURES

    def validate_roi(self) -> None:
        """Validate that the dataset has an integer ROI variable."""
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
        features: list[FeatureName] | tuple[FeatureName, ...] = DEFAULT_FEATURES,
    ) -> Classifier:
        """Fit a pixel classifier from ROI-labeled pixels."""
        if estimator is None:
            raise ValueError("An estimator is required.")

        if not (hasattr(estimator, "fit") and hasattr(estimator, "predict")):
            raise ValueError("Estimator must implement fit() and predict().")

        feature_tuple = self._normalize_features(features)
        X, y = self._training_data(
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
        features: list[FeatureName] | tuple[FeatureName, ...] | None = None,
    ) -> xr.Dataset:
        """Predict pixel classes and return a dataset with the prediction variable."""
        if estimator is None:
            estimator = self._classifier

        if estimator is None:
            raise ValueError(
                "No classifier provided. Call fit_classifier() first or pass an estimator."
            )

        feature_tuple = self._features if features is None else self._normalize_features(features)

        prediction = self._predict_chunkwise(
            estimator=estimator,
            unlabeled=unlabeled,
            use_mask=use_mask,
            features=feature_tuple,
        )

        ds = self._obj
        result = ds.copy()
        result[output_name] = prediction
        return result

    def _predict_chunkwise(
        self,
        estimator: Classifier,
        unlabeled: int,
        use_mask: bool,
        features: tuple[FeatureName, ...],
    ) -> xr.DataArray:
        ds = self._obj
        self._validate_label_range(unlabeled, "unlabeled")

        reflectance = ds[REFLECTANCE_VAR]
        feature_dims = [dim for dim in reflectance.dims if dim not in PIXEL_DIMS]
        reflectance = reflectance.transpose(*PIXEL_DIMS, *feature_dims)

        if isinstance(estimator, HGBDAClassifier) and self._is_hgb_fast_path_features(features):
            predicted = self._predict_hgb(
                reflectance=reflectance,
                estimator=estimator,
                unlabeled=unlabeled,
                feature_dims=feature_dims,
                use_mask=use_mask,
                features=features,
            )
            return predicted.transpose(*PIXEL_DIMS)

        X_full = self._feature_matrix_for_prediction(reflectance, features)
        valid = np.isfinite(X_full).all(axis=1)

        predictions = np.full(X_full.shape[0], unlabeled, dtype=np.uint8)
        if valid.any():
            predicted = np.asarray(estimator.predict(X_full[valid]))
            self._validate_prediction_range(predicted)
            predictions[valid] = predicted.astype(np.uint8, copy=False)

        pixel_grid = self._prediction_pixel_grid(reflectance)
        pixel = pixel_grid.stack(pixel=PIXEL_DIMS).transpose("pixel")
        prediction = xr.DataArray(
            predictions,
            coords={"pixel": pixel.coords["pixel"]},
            dims=("pixel",),
        ).unstack("pixel")

        if use_mask and "mask" in ds:
            prediction = prediction.where(ds["mask"], unlabeled).astype(np.uint8)

        return prediction.transpose(*PIXEL_DIMS)

    def _prediction_pixel_grid(self, reflectance: xr.DataArray) -> xr.DataArray:
        feature_dims = [dim for dim in reflectance.dims if dim not in PIXEL_DIMS]
        if feature_dims:
            return reflectance.isel({dim: 0 for dim in feature_dims}, drop=True)
        return reflectance

    def _predict_hgb(
        self,
        reflectance: xr.DataArray,
        estimator: HGBDAClassifier,
        unlabeled: int,
        feature_dims: list[str],
        use_mask: bool,
        features: tuple[FeatureName, ...],
    ) -> xr.DataArray:
        if len(feature_dims) != 1 or feature_dims[0] != "wl":
            raise ValueError("HGB prediction expects reflectance with a single 'wl' feature dimension.")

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
        ) = estimator.exported_parameters()

        scalar_feature_names = [name for name in features if name != "spectral"]
        self._require_box_only_spatial_chunking(
            reflectance,
            tuple(scalar_feature_names),
        )

        scalar_tensor = self._scalar_feature_tensor_for_hgb_prediction(
            reflectance,
            tuple(scalar_feature_names),
        )

        spectral_width = reflectance.sizes["wl"] if "spectral" in features else 0
        n_scalar_active = len(scalar_feature_names)
        n_features = spectral_width + n_scalar_active
        split_features = feature_idx[feature_idx >= 0]
        max_allowed_feature = n_features - 1
        if np.any(split_features > max_allowed_feature):
            raise ValueError("HGB feature indices are out of bounds for selected feature set.")

        has_mask = use_mask and "mask" in self._obj.data_vars
        if has_mask:
            mask = self._obj["mask"].transpose(*PIXEL_DIMS)
        else:
            mask = xr.zeros_like(reflectance.isel(wl=0, drop=True), dtype=bool)

        self._validate_prediction_range(np.asarray(classes))
        classes_da = xr.DataArray(
            classes.astype(np.uint8, copy=False),
            coords={"class": np.arange(classes.shape[0])},
            dims=("class",),
        )
        feature_idx_da = xr.DataArray(
            feature_idx.astype(np.int32, copy=False),
            coords={"node": np.arange(feature_idx.shape[0])},
            dims=("node",),
        )
        threshold_da = xr.DataArray(
            threshold.astype(np.float32, copy=False),
            coords={"node": np.arange(threshold.shape[0])},
            dims=("node",),
        )
        left_child_da = xr.DataArray(
            left_child.astype(np.int32, copy=False),
            coords={"node": np.arange(left_child.shape[0])},
            dims=("node",),
        )
        right_child_da = xr.DataArray(
            right_child.astype(np.int32, copy=False),
            coords={"node": np.arange(right_child.shape[0])},
            dims=("node",),
        )
        leaf_value_da = xr.DataArray(
            leaf_value.astype(np.float32, copy=False),
            coords={"node": np.arange(leaf_value.shape[0])},
            dims=("node",),
        )
        tree_offsets_da = xr.DataArray(
            tree_offsets.astype(np.int32, copy=False),
            coords={"tree": np.arange(tree_offsets.shape[0])},
            dims=("tree",),
        )
        class_tree_start_da = xr.DataArray(
            class_tree_start.astype(np.int32, copy=False),
            coords={"class": np.arange(class_tree_start.shape[0])},
            dims=("class",),
        )
        class_tree_end_da = xr.DataArray(
            class_tree_end.astype(np.int32, copy=False),
            coords={"class": np.arange(class_tree_end.shape[0])},
            dims=("class",),
        )
        baseline_da = xr.DataArray(
            baseline.astype(np.float32, copy=False),
            coords={"class": np.arange(baseline.shape[0])},
            dims=("class",),
        )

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

    def _scalar_feature_tensor_for_hgb_prediction(
        self,
        reflectance: xr.DataArray,
        scalar_features: tuple[str, ...],
    ) -> xr.DataArray:
        if len(scalar_features) == 0:
            zeros = xr.zeros_like(reflectance.isel(wl=0, drop=True), dtype=np.float32)
            tensor = zeros.expand_dims(scalar_feature=["_no_scalar_features"])
            return tensor.transpose(*PIXEL_DIMS, "scalar_feature")

        feature_blocks: list[xr.DataArray] = []
        for name in scalar_features:
            feature_grid = self._feature_dataarray(name, reflectance, self._obj)
            feature_grid = feature_grid.astype(np.float32).expand_dims(scalar_feature=[name])
            feature_blocks.append(feature_grid)

        tensor = xr.concat(
            feature_blocks,
            dim="scalar_feature",
            coords="minimal",
            compat="override",
            join="override",
        ).transpose(*PIXEL_DIMS, "scalar_feature")

        if getattr(tensor.data, "chunks", None) is not None:
            tensor = tensor.chunk({"scalar_feature": -1})

        return tensor

    def _feature_matrix_for_prediction(
        self,
        reflectance: xr.DataArray,
        features: tuple[FeatureName, ...],
        selected_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        ds = self._obj
        row_count = int(np.prod([reflectance.sizes[d] for d in PIXEL_DIMS]))
        if selected_indices is not None:
            row_count = int(selected_indices.shape[0])

        feature_dims = [dim for dim in reflectance.dims if dim not in PIXEL_DIMS]
        spectral_width = int(np.prod([reflectance.sizes[d] for d in feature_dims])) if "spectral" in features else 0
        scalar_feature_count = sum(1 for name in features if name != "spectral")
        total_columns = spectral_width + scalar_feature_count

        if total_columns == 0:
            raise ValueError("features must contain at least one enabled feature.")

        X = np.empty((row_count, total_columns), dtype=np.float32)
        column = 0

        if "spectral" in features:
            spectral = self._spectral_feature_matrix(reflectance, selected_indices=selected_indices)
            X[:, column : column + spectral_width] = spectral
            column += spectral_width

        for name in features:
            if name == "spectral":
                continue
            feature_arr = self._feature_dataarray(name, reflectance, ds)
            values = np.asarray(feature_arr.to_numpy(), dtype=np.float32).reshape(-1)
            if selected_indices is not None:
                values = values[selected_indices]
            X[:, column] = values
            column += 1

        return X

    def _training_data(
        self,
        unlabeled: int,
        use_mask: bool,
        max_pixels: int | None,
        random_state: int | None,
        features: tuple[FeatureName, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        ds = self._obj
        self.validate_roi()

        reflectance = ds[REFLECTANCE_VAR]
        reflectance = reflectance.transpose(*PIXEL_DIMS, *[d for d in reflectance.dims if d not in PIXEL_DIMS])

        roi = ds[ROI_VAR].stack(pixel=PIXEL_DIMS).transpose("pixel")
        roi_values = np.asarray(roi.to_numpy())
        selected_mask = roi_values != unlabeled
        if use_mask and "mask" in ds:
            mask = ds["mask"].stack(pixel=PIXEL_DIMS).transpose("pixel")
            selected_mask = selected_mask & np.asarray(mask.to_numpy(), dtype=bool)

        selected_indices = np.flatnonzero(selected_mask)

        if max_pixels is not None and selected_indices.shape[0] > max_pixels:
            rng = np.random.default_rng(random_state)
            selected_indices = rng.choice(selected_indices, max_pixels, replace=False)

        y = roi_values[selected_indices]

        if len(y) == 0:
            raise ValueError("No ROI-labeled training pixels found.")

        X = self._feature_matrix_for_prediction(
            reflectance,
            features,
            selected_indices=selected_indices,
        )

        valid = np.isfinite(X).all(axis=1)
        X = X[valid]
        y = y[valid]

        if len(y) == 0:
            raise ValueError("No ROI-labeled training pixels found.")

        return X.astype(np.float32, copy=False), y

    def _spectral_feature_matrix(
        self,
        reflectance: xr.DataArray,
        selected_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        feature_dims = [dim for dim in reflectance.dims if dim not in PIXEL_DIMS]
        refl = reflectance.transpose(*PIXEL_DIMS, *feature_dims)
        feature_width = int(np.prod([refl.sizes[d] for d in feature_dims])) if feature_dims else 1

        stacked = refl.stack(pixel=PIXEL_DIMS).transpose("pixel", *feature_dims)
        if selected_indices is not None:
            stacked = stacked.isel(pixel=xr.DataArray(selected_indices, dims=("pixel",)))

        spectral = np.asarray(stacked.to_numpy(), dtype=np.float32)
        return spectral.reshape(-1, feature_width)

    def _feature_dataarray(
        self,
        name: FeatureName,
        reflectance: xr.DataArray,
        ds: xr.Dataset,
    ) -> xr.DataArray:
        if name in (
            "edge_distance",
            "sobel_h",
            "sobel_v",
            "sobel_magnitude",
            "local_mean_3x3",
            "local_var_3x3",
        ):
            self._require_box_only_spatial_chunking(reflectance, (name,))

        if name == "edge_distance":
            return self._prediction_edge_distance_grid(reflectance)
        if name == "sobel_h":
            return self._sobel_h_grid(reflectance)
        if name == "sobel_v":
            return self._sobel_v_grid(reflectance)
        if name == "sobel_magnitude":
            return self._sobel_magnitude_grid(reflectance)
        if name == "local_mean_3x3":
            return self._local_mean_3x3_grid(reflectance)
        if name == "local_var_3x3":
            return self._local_var_3x3_grid(reflectance)
        if name == "mean_reflectance":
            return self._mean_reflectance_grid(reflectance)
        if name == "spectral_std":
            return self._spectral_std_grid(reflectance)
        if name == "global_slope":
            return self._global_slope_grid(reflectance)
        if name == "deriv1_energy":
            return self._deriv1_energy_grid(reflectance)
        if name == "deriv2_energy":
            return self._deriv2_energy_grid(reflectance)

        raise ValueError(f"Unsupported feature '{name}'.")

    def _prediction_edge_distance_grid(self, reflectance: xr.DataArray) -> xr.DataArray:
        line_values = np.asarray(reflectance.coords["line"].to_numpy(), dtype=np.int64)
        sample_values = np.asarray(reflectance.coords["sample"].to_numpy(), dtype=np.int64)
        full_lines = self._obj.sizes["line"]
        full_samples = self._obj.sizes["sample"]

        line_dist = np.minimum(line_values, (full_lines - 1) - line_values)[:, np.newaxis]
        sample_dist = np.minimum(sample_values, (full_samples - 1) - sample_values)[np.newaxis, :]
        per_pixel = np.minimum(line_dist, sample_dist).astype(np.float32)

        edge_2d = xr.DataArray(
            per_pixel,
            coords={"line": reflectance.coords["line"], "sample": reflectance.coords["sample"]},
            dims=("line", "sample"),
        )
        edge = edge_2d.expand_dims(box=reflectance.coords["box"]).transpose(*PIXEL_DIMS)

        if getattr(reflectance.data, "chunks", None) is not None:
            chunk_map = {
                dim: reflectance.chunksizes[dim]
                for dim in PIXEL_DIMS
                if dim in reflectance.chunksizes
            }
            edge = edge.chunk(chunk_map)

        return edge

    def _mean_reflectance_grid(self, reflectance: xr.DataArray) -> xr.DataArray:
        feature_dims = [dim for dim in reflectance.dims if dim not in PIXEL_DIMS]
        if not feature_dims:
            return reflectance.astype(np.float32)
        return reflectance.mean(dim=feature_dims).astype(np.float32)

    def _spectral_std_grid(self, reflectance: xr.DataArray) -> xr.DataArray:
        feature_dims = [dim for dim in reflectance.dims if dim not in PIXEL_DIMS]
        if not feature_dims:
            return xr.zeros_like(reflectance, dtype=np.float32)
        return reflectance.std(dim=feature_dims).astype(np.float32)

    def _global_slope_grid(self, reflectance: xr.DataArray) -> xr.DataArray:
        if "wl" not in reflectance.dims:
            raise ValueError("global_slope feature requires reflectance with 'wl' dimension.")

        wl = np.asarray(reflectance.coords["wl"].to_numpy(), dtype=np.float32)
        if wl.size < 2:
            return xr.zeros_like(reflectance.isel(wl=0, drop=True), dtype=np.float32)

        wl_da = xr.DataArray(wl, coords={"wl": reflectance.coords["wl"]}, dims=("wl",))
        wl_centered = wl_da - wl_da.mean()
        denom = float(np.sum((wl - float(wl.mean())) ** 2))
        if denom == 0.0:
            return xr.zeros_like(reflectance.isel(wl=0, drop=True), dtype=np.float32)

        num = (reflectance * wl_centered).sum(dim="wl")
        return (num / denom).astype(np.float32)

    def _deriv1_energy_grid(self, reflectance: xr.DataArray) -> xr.DataArray:
        if "wl" not in reflectance.dims:
            raise ValueError("deriv1_energy feature requires reflectance with 'wl' dimension.")

        if reflectance.sizes["wl"] < 2:
            return xr.zeros_like(reflectance.isel(wl=0, drop=True), dtype=np.float32)

        deriv1 = reflectance.diff(dim="wl")
        return np.abs(deriv1).mean(dim="wl").astype(np.float32)

    def _deriv2_energy_grid(self, reflectance: xr.DataArray) -> xr.DataArray:
        if "wl" not in reflectance.dims:
            raise ValueError("deriv2_energy feature requires reflectance with 'wl' dimension.")

        if reflectance.sizes["wl"] < 3:
            return xr.zeros_like(reflectance.isel(wl=0, drop=True), dtype=np.float32)

        deriv1 = reflectance.diff(dim="wl")
        deriv2 = deriv1.diff(dim="wl")
        return np.abs(deriv2).mean(dim="wl").astype(np.float32)

    def _sobel_h_grid(self, reflectance: xr.DataArray) -> xr.DataArray:
        mean_grid = self._mean_reflectance_grid(reflectance).transpose(*PIXEL_DIMS)
        return self._sobel_from_mean_grid(mean_grid, axis=1)

    def _sobel_v_grid(self, reflectance: xr.DataArray) -> xr.DataArray:
        mean_grid = self._mean_reflectance_grid(reflectance).transpose(*PIXEL_DIMS)
        return self._sobel_from_mean_grid(mean_grid, axis=0)

    def _sobel_magnitude_grid(self, reflectance: xr.DataArray) -> xr.DataArray:
        mean_grid = self._mean_reflectance_grid(reflectance).transpose(*PIXEL_DIMS)
        sobel_h = self._sobel_from_mean_grid(mean_grid, axis=1)
        sobel_v = self._sobel_from_mean_grid(mean_grid, axis=0)
        return np.hypot(sobel_h, sobel_v).astype(np.float32)

    def _local_mean_3x3_grid(self, reflectance: xr.DataArray) -> xr.DataArray:
        mean_grid = self._mean_reflectance_grid(reflectance).transpose(*PIXEL_DIMS)
        self._require_box_only_spatial_chunking(mean_grid, ("local_mean_3x3",))

        return xr.apply_ufunc(
            local_mean_3x3_2d,
            mean_grid.astype(np.float32),
            input_core_dims=[["line", "sample"]],
            output_core_dims=[["line", "sample"]],
            vectorize=True,
            dask="parallelized",
            dask_gufunc_kwargs={"allow_rechunk": False},
            output_dtypes=[np.float32],
        ).transpose(*PIXEL_DIMS)

    def _local_var_3x3_grid(self, reflectance: xr.DataArray) -> xr.DataArray:
        mean_grid = self._mean_reflectance_grid(reflectance).transpose(*PIXEL_DIMS)
        self._require_box_only_spatial_chunking(mean_grid, ("local_var_3x3",))

        return xr.apply_ufunc(
            local_var_3x3_2d,
            mean_grid.astype(np.float32),
            input_core_dims=[["line", "sample"]],
            output_core_dims=[["line", "sample"]],
            vectorize=True,
            dask="parallelized",
            dask_gufunc_kwargs={"allow_rechunk": False},
            output_dtypes=[np.float32],
        ).transpose(*PIXEL_DIMS)

    def _sobel_from_mean_grid(self, mean_grid: xr.DataArray, axis: int) -> xr.DataArray:
        self._require_box_only_spatial_chunking(mean_grid, ("sobel_h", "sobel_v"))

        return xr.apply_ufunc(
            sobel_2d,
            mean_grid.astype(np.float32),
            int(axis),
            input_core_dims=[["line", "sample"], []],
            output_core_dims=[["line", "sample"]],
            vectorize=True,
            dask="parallelized",
            dask_gufunc_kwargs={"allow_rechunk": False},
            output_dtypes=[np.float32],
        ).transpose(*PIXEL_DIMS)

    def _require_box_only_spatial_chunking(
        self,
        reflectance: xr.DataArray,
        features: tuple[str, ...],
    ) -> None:
        spatial_features = {
            "edge_distance",
            "sobel_h",
            "sobel_v",
            "sobel_magnitude",
            "local_mean_3x3",
            "local_var_3x3",
        }
        if not any(feature in spatial_features for feature in features):
            return

        chunksizes = getattr(reflectance, "chunksizes", None)
        if not chunksizes:
            return

        for dim in ("line", "sample"):
            dim_chunks = chunksizes.get(dim)
            if dim_chunks is not None and len(dim_chunks) > 1:
                raise ValueError(
                    "Spatial features require box-only chunking. "
                    f"Dimension '{dim}' has multiple chunks. "
                    "Use chunking like .chunk({'box': 1, 'line': -1, 'sample': -1})."
                )

    def _normalize_features(
        self,
        features: list[FeatureName] | tuple[FeatureName, ...],
    ) -> tuple[FeatureName, ...]:
        if len(features) == 0:
            raise ValueError("features must contain at least one feature name.")

        allowed: tuple[FeatureName, ...] = (
            "spectral",
            "edge_distance",
            "sobel_h",
            "sobel_v",
            "sobel_magnitude",
            "local_mean_3x3",
            "local_var_3x3",
            "mean_reflectance",
            "spectral_std",
            "global_slope",
            "deriv1_energy",
            "deriv2_energy",
        )
        out: list[FeatureName] = []
        for feature in features:
            if feature not in allowed:
                raise ValueError(
                    "features entries must be one of: "
                    "'spectral', 'edge_distance', 'sobel_h', 'sobel_v', "
                    "'sobel_magnitude', 'local_mean_3x3', 'local_var_3x3', "
                    "'mean_reflectance', 'spectral_std', 'global_slope', 'deriv1_energy', 'deriv2_energy'."
                )
            if feature not in out:
                out.append(feature)
        return tuple(out)

    def _is_hgb_fast_path_features(self, features: tuple[FeatureName, ...]) -> bool:
        return len(features) > 0

    def _validate_label_range(self, value: int, name: str) -> None:
        if value < 0 or value > 255:
            raise ValueError(f"{name} must be in range [0, 255] for uint8 output.")

    def _validate_prediction_range(self, prediction: np.ndarray) -> None:
        if prediction.size == 0:
            return

        min_value = np.nanmin(prediction)
        max_value = np.nanmax(prediction)
        if min_value < 0 or max_value > 255:
            raise ValueError(
                "Predicted class values must be in range [0, 255] for uint8 output."
            )
