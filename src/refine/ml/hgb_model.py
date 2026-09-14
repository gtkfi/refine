import numpy as np
import xarray as xr
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.validation import check_is_fitted

from refine.ml.kernels import (
    predict_hgb_chunk_components,
    predict_hgb_proba_chunk_components,
)
from refine.ml.types import FeatureSchema


class HGBClassifier(ClassifierMixin, BaseEstimator):
    """Histogram gradient boosting with NumPy and xarray inference support.

    Fits a native sklearn classifier and exports numerical tree arrays for
    Numba inference. Constructor parameters follow sklearn naming.

    Attributes:
        classes_ (np.ndarray): Sorted uint8 class labels, available after fitting.
        n_features_in_ (int | None): Fitted feature count, or None before fitting.
        feature_schema_ (FeatureSchema | None): Ordered feature and wavelength
            schema attached by the dataset accessor. Direct matrix fitting leaves
            this unset and clears any previously attached schema.
    """

    def __init__(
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
    ) -> None:
        """Initialize HGB wrapper.

        Args:
            random_state (int | None, optional): Random seed. Defaults to ``None``.
            max_depth (int | None, optional): Maximum tree depth. Defaults to ``None``.
            max_iter (int, optional): Number of boosting iterations. Defaults to ``100``.
            learning_rate (float, optional): Boosting learning rate. Defaults to ``0.1``.
            max_leaf_nodes (int | None): Maximum leaves per tree. Defaults to 31.
            min_samples_leaf (int): Minimum samples in each leaf. Defaults to 20.
            l2_regularization (float): Nonnegative leaf-value penalty. Defaults to 0.
            class_weight (dict | str | None): Label-to-weight mapping, "balanced",
                or None for uniform weights (default).
            early_stopping (bool): Enable sklearn's random validation-based early
                stopping. Defaults to False; grouped evaluation requires False.
        """
        self.random_state = random_state
        self.max_depth = max_depth
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.class_weight = class_weight
        self.early_stopping = early_stopping

        self._model: HistGradientBoostingClassifier | None = None
        self.n_features_in_: int | None = None
        self.feature_schema_: FeatureSchema | None = None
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
        self._exported_parameter_dataarrays: tuple[xr.DataArray, ...] | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HGBClassifier":
        """Fit classifier and export tree parameters for fast inference.

        Args:
            X (np.ndarray): Finite numerical matrix ``(n_samples, n_features)``,
                converted to float32 before fitting.
            y (np.ndarray): Integer labels ``(n_samples,)`` in [0, 255].

        Raises:
            ValueError: If labels, feature values, shapes or model settings are invalid.
            RuntimeError: If the installed sklearn tree layout cannot be exported.

        Returns:
            HGBClassifier: Fitted classifier instance.
        """
        y = np.asarray(y)
        if y.dtype.kind not in ("u", "i") or np.any((y < 0) | (y > 255)):
            raise ValueError("Class labels must be integers in range [0, 255].")
        X = np.asarray(X, dtype=np.float32)
        if not np.isfinite(X).all():
            raise ValueError("Training features must be finite.")
        model = self.sklearn_estimator()
        model.fit(X, y)

        self._model = model
        self.feature_schema_ = None
        self.n_features_in_ = model.n_features_in_
        self._classes = np.asarray(model.classes_, dtype=np.uint8)
        self.classes_ = self._classes
        self._export_tree_parameters()
        return self

    def sklearn_estimator(self) -> HistGradientBoostingClassifier:
        """Create an unfitted native estimator with this wrapper's settings.

        Returns:
            HistGradientBoostingClassifier: Fresh sklearn estimator with the
            current constructor parameters, without fitted state.
        """
        return HistGradientBoostingClassifier(**self.get_params())

    @classmethod
    def from_sklearn(cls, model: HistGradientBoostingClassifier) -> "HGBClassifier":
        """Export an already fitted numerical HGB model without fitting it again.

        Args:
            model (HistGradientBoostingClassifier): Fitted native model with
                numerical features and integer class labels in [0, 255].

        Returns:
            HGBClassifier: Wrapper with exported trees, supported model settings,
            and no feature schema. Retains the supplied native model reference.

        Raises:
            NotFittedError: If the native model has not been fitted.
            ValueError: If labels are invalid or features are categorical.
            RuntimeError: If the sklearn tree-array layout is unsupported.
        """
        check_is_fitted(model)
        labels = np.asarray(model.classes_)
        if labels.dtype.kind not in ("u", "i") or np.any((labels < 0) | (labels > 255)):
            raise ValueError("Class labels must be integers in range [0, 255].")
        if getattr(model, "is_categorical_", None) is not None and np.any(
            model.is_categorical_
        ):
            raise ValueError("Categorical HGB features cannot be exported.")
        params = model.get_params()
        wrapper = cls(**{name: params[name] for name in cls().get_params()})
        wrapper._model = model
        wrapper.n_features_in_ = model.n_features_in_
        wrapper._classes = labels.astype(np.uint8)
        wrapper.classes_ = wrapper._classes
        wrapper._export_tree_parameters()
        return wrapper

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict classes using exported tree arrays.

        Args:
            X (np.ndarray): Finite feature matrix ``(n_samples, n_features)``,
                converted to float32. Columns must match the fitted feature order.

        Returns:
            np.ndarray: Predicted uint8 labels with shape ``(n_samples,)``.

        Raises:
            ValueError: If the model is unfitted, the feature count differs from
                training, or any input value is non-finite.
        """
        return self._predict_matrix(X, probabilities=False).reshape(-1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities in ``classes_`` order.

        Args:
            X (np.ndarray): Finite feature matrix ``(n_samples, n_features)``,
                converted to float32. Columns must match the fitted feature order.

        Returns:
            np.ndarray: Float64 probabilities on ``(n_samples, n_classes)``.
            Each row sums to one; columns correspond to ``classes_``.

        Raises:
            ValueError: If the model is unfitted, the feature count is incorrect,
                or input contains non-finite values.
        """
        result = self._predict_matrix(X, probabilities=True)
        return result.reshape(len(X), len(self.classes_))

    def _predict_matrix(self, X: np.ndarray, probabilities: bool) -> np.ndarray:
        """Validate matrix input and run the shared chunk inference kernel."""
        parameters = self.exported_parameters()
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.n_features_in_:
            raise ValueError("Prediction feature count must match the fitted model.")
        if not np.isfinite(X_arr).all():
            raise ValueError("Prediction features must be finite.")
        shape = (1, 1, X_arr.shape[0])
        kernel = (
            predict_hgb_proba_chunk_components
            if probabilities
            else predict_hgb_chunk_components
        )
        return kernel(
            X_arr.reshape(*shape, X_arr.shape[1]),
            np.empty((*shape, 0), dtype=np.float32),
            np.empty(shape, dtype=bool),
            *parameters,
            n_scalar_active=0,
            has_mask=False,
            unlabeled=0,
            spectral_width=X_arr.shape[1],
        )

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
        """Return exported tree arrays used by Numba prediction kernels.

        Raises:
            ValueError: If classifier has not been fitted/exported.

        Returns:
            tuple[np.ndarray, ...]: Classes, split feature indices, thresholds,
            left children, right children, leaf values, tree offsets, per-class
            tree starts, per-class tree ends, and baseline scores, in that order.
        """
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

    def exported_parameter_dataarrays(self) -> tuple[xr.DataArray, ...]:
        """Return exported parameters wrapped as cached xarray DataArrays.

        Returns:
            tuple[xr.DataArray, ...]: Parameter DataArrays in kernel argument order.
        """
        if self._exported_parameter_dataarrays is not None:
            return self._exported_parameter_dataarrays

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

        self._exported_parameter_dataarrays = (
            xr.DataArray(
                classes.astype(np.uint8, copy=False),
                coords={"class": np.arange(classes.shape[0])},
                dims=("class",),
            ),
            xr.DataArray(
                feature_idx.astype(np.int32, copy=False),
                coords={"node": np.arange(feature_idx.shape[0])},
                dims=("node",),
            ),
            xr.DataArray(
                threshold.astype(np.float64, copy=False),
                coords={"node": np.arange(threshold.shape[0])},
                dims=("node",),
            ),
            xr.DataArray(
                left_child.astype(np.int32, copy=False),
                coords={"node": np.arange(left_child.shape[0])},
                dims=("node",),
            ),
            xr.DataArray(
                right_child.astype(np.int32, copy=False),
                coords={"node": np.arange(right_child.shape[0])},
                dims=("node",),
            ),
            xr.DataArray(
                leaf_value.astype(np.float64, copy=False),
                coords={"node": np.arange(leaf_value.shape[0])},
                dims=("node",),
            ),
            xr.DataArray(
                tree_offsets.astype(np.int32, copy=False),
                coords={"tree": np.arange(tree_offsets.shape[0])},
                dims=("tree",),
            ),
            xr.DataArray(
                class_tree_start.astype(np.int32, copy=False),
                coords={"class": np.arange(class_tree_start.shape[0])},
                dims=("class",),
            ),
            xr.DataArray(
                class_tree_end.astype(np.int32, copy=False),
                coords={"class": np.arange(class_tree_end.shape[0])},
                dims=("class",),
            ),
            xr.DataArray(
                baseline.astype(np.float64, copy=False),
                coords={"class": np.arange(baseline.shape[0])},
                dims=("class",),
            ),
        )
        return self._exported_parameter_dataarrays

    def _export_tree_parameters(self) -> None:
        """Convert fitted sklearn trees into flat NumPy arrays.

        Raises:
            ValueError: If model has not been fitted.
            RuntimeError: If the installed sklearn tree layout is unsupported.
        """
        if self._model is None or self._classes is None:
            raise ValueError("HGB classifier is not fitted.")

        model = self._model
        required_fields = {
            "is_leaf",
            "value",
            "feature_idx",
            "num_threshold",
            "left",
            "right",
        }
        if not hasattr(model, "_predictors") or not hasattr(
            model, "_baseline_prediction"
        ):
            raise RuntimeError(
                "Unsupported sklearn HGB export layout; run the ML parity tests."
            )
        for predictors in model._predictors:
            for predictor in predictors:
                if not required_fields.issubset(predictor.nodes.dtype.names or ()):
                    raise RuntimeError(
                        "Unsupported sklearn HGB node layout; run the ML parity tests."
                    )
        n_classes = self._classes.shape[0]

        baseline_raw = np.asarray(model._baseline_prediction, dtype=np.float64)
        if n_classes == 2 and baseline_raw.shape[1] == 1:
            baseline = np.array([0.0, baseline_raw[0, 0]], dtype=np.float64)
        else:
            baseline = baseline_raw.reshape(-1).astype(np.float64)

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
                        leaf_value.append(float(node["value"]))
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
        self._threshold = np.asarray(threshold, dtype=np.float64)
        self._left_child = np.asarray(left_child, dtype=np.int32)
        self._right_child = np.asarray(right_child, dtype=np.int32)
        self._leaf_value = np.asarray(leaf_value, dtype=np.float64)
        self._tree_offsets = np.asarray(tree_offsets, dtype=np.int32)
        self._class_tree_start = np.asarray(class_tree_start, dtype=np.int32)
        self._class_tree_end = np.asarray(class_tree_end, dtype=np.int32)
        self._baseline = baseline
        self._exported_parameter_dataarrays = None


def make_hgb_classifier(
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
    """Create an ``HGBClassifier`` with project defaults.

    Args:
        random_state (int | None, optional): Random seed. Defaults to ``None``.
        max_depth (int | None, optional): Maximum tree depth. Defaults to ``None``.
        max_iter (int, optional): Number of boosting iterations. Defaults to ``100``.
        learning_rate (float, optional): Boosting learning rate. Defaults to ``0.1``.
        max_leaf_nodes (int | None): Maximum leaves per tree. Defaults to 31.
        min_samples_leaf (int): Minimum samples per leaf. Defaults to 20.
        l2_regularization (float): Nonnegative leaf-value penalty. Defaults to 0.
        class_weight (dict | str | None): Label weights, "balanced", or None
            for uniform weights (default).
        early_stopping (bool): Enable native early stopping. Defaults to False;
            grouped evaluation requires False.

    Returns:
        HGBClassifier: Configured HGB classifier wrapper.
    """
    return HGBClassifier(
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
