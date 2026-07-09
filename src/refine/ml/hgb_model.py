import numpy as np
import xarray as xr
from sklearn.ensemble import HistGradientBoostingClassifier

from refine.ml.kernels import evaluate_hgb_pixel_components


class HGBDAClassifier:
    """HistGradientBoosting wrapper with exported tree arrays for inference."""

    def __init__(
        self,
        random_state: int | None = None,
        max_depth: int | None = None,
        max_iter: int = 100,
        learning_rate: float = 0.1,
    ) -> None:
        """Initialize HGB wrapper.

        Args:
            random_state (int | None, optional): Random seed. Defaults to ``None``.
            max_depth (int | None, optional): Maximum tree depth. Defaults to ``None``.
            max_iter (int, optional): Number of boosting iterations. Defaults to ``100``.
            learning_rate (float, optional): Boosting learning rate. Defaults to ``0.1``.
        """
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
        self._exported_parameter_dataarrays: tuple[xr.DataArray, ...] | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HGBDAClassifier":
        """Fit classifier and export tree parameters for fast inference.

        Args:
            X (np.ndarray): Training matrix ``(n_samples, n_features)``.
            y (np.ndarray): Label vector ``(n_samples,)``.

        Returns:
            HGBDAClassifier: Fitted classifier instance.
        """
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
        """Predict classes using exported tree arrays.

        Args:
            X (np.ndarray): Feature matrix ``(n_samples, n_features)``.

        Returns:
            np.ndarray: Predicted class labels as ``uint8``.
        """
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
        """Return exported tree arrays used by Numba prediction kernels.

        Raises:
            ValueError: If classifier has not been fitted/exported.

        Returns:
            tuple[np.ndarray, ...]: Exported arrays in kernel argument order.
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
                threshold.astype(np.float32, copy=False),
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
                leaf_value.astype(np.float32, copy=False),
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
                baseline.astype(np.float32, copy=False),
                coords={"class": np.arange(baseline.shape[0])},
                dims=("class",),
            ),
        )
        return self._exported_parameter_dataarrays

    def _export_tree_parameters(self) -> None:
        """Convert fitted sklearn trees into flat NumPy arrays.

        Raises:
            ValueError: If model has not been fitted.
        """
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
        self._exported_parameter_dataarrays = None


def make_hgb_classifier(
    random_state: int | None = None,
    max_depth: int | None = None,
    max_iter: int = 100,
    learning_rate: float = 0.1,
) -> HGBDAClassifier:
    """Create an ``HGBDAClassifier`` with project defaults.

    Args:
        random_state (int | None, optional): Random seed. Defaults to ``None``.
        max_depth (int | None, optional): Maximum tree depth. Defaults to ``None``.
        max_iter (int, optional): Number of boosting iterations. Defaults to ``100``.
        learning_rate (float, optional): Boosting learning rate. Defaults to ``0.1``.

    Returns:
        HGBDAClassifier: Configured HGB classifier wrapper.
    """
    return HGBDAClassifier(
        random_state=random_state,
        max_depth=max_depth,
        max_iter=max_iter,
        learning_rate=learning_rate,
    )
