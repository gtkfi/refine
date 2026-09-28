from typing import TYPE_CHECKING

import numpy as np
from numba import njit

if TYPE_CHECKING:
    prange = range
else:
    from numba import prange


@njit()
def unflatten_pixel_index(
    flat_idx: int,
    n_line: int,
    n_sample: int,
) -> tuple[int, int, int]:
    """Convert flat pixel index to box/line/sample indices.

    Args:
        flat_idx (int): Flattened pixel index.
        n_line (int): Number of line pixels per box.
        n_sample (int): Number of sample pixels per line.

    Returns:
        tuple[int, int, int]: ``(box, line, sample)`` indices.
    """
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
    """Evaluate a single decision tree for one pixel feature vector.

    Args:
        spectrum (np.ndarray): Spectral feature values.
        scalar_values (np.ndarray): Scalar feature values.
        spectral_width (int): Number of spectral features.
        root_node (int): Root node index in flat tree arrays.
        feature_idx (np.ndarray): Split feature indices.
        threshold (np.ndarray): Split thresholds.
        left_child (np.ndarray): Left child node indices.
        right_child (np.ndarray): Right child node indices.
        leaf_value (np.ndarray): Leaf outputs.

    Returns:
        float: Tree contribution score.
    """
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
def evaluate_hgb_scores(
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
) -> np.ndarray:
    """Evaluate all class trees for a pixel and return raw class scores.

    Args:
        spectrum (np.ndarray): Spectral feature values.
        scalar_values (np.ndarray): Scalar feature values.
        spectral_width (int): Number of spectral features.
        classes (np.ndarray): Class labels.
        feature_idx (np.ndarray): Split feature indices.
        threshold (np.ndarray): Split thresholds.
        left_child (np.ndarray): Left child node indices.
        right_child (np.ndarray): Right child node indices.
        leaf_value (np.ndarray): Leaf outputs.
        tree_offsets (np.ndarray): Root-node offsets for each tree.
        class_tree_start (np.ndarray): Start index per class in ``tree_offsets``.
        class_tree_end (np.ndarray): End index per class in ``tree_offsets``.
        baseline (np.ndarray): Baseline score per class.

    Returns:
        np.ndarray: Raw class scores, with zero as the binary reference score.
    """
    n_classes = classes.shape[0]

    scores = np.empty(n_classes, dtype=np.float64)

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

        scores[cls] = score
    return scores


@njit(inline="always")
def evaluate_hgb_pixel_components(
    spectrum: np.ndarray, scalar_values: np.ndarray, spectral_width: int,
    classes: np.ndarray, feature_idx: np.ndarray, threshold: np.ndarray,
    left_child: np.ndarray, right_child: np.ndarray, leaf_value: np.ndarray,
    tree_offsets: np.ndarray, class_tree_start: np.ndarray,
    class_tree_end: np.ndarray, baseline: np.ndarray,
) -> np.uint8:
    """Return the first highest-scoring class, matching sklearn's tie handling."""
    scores = evaluate_hgb_scores(
        spectrum, scalar_values, spectral_width, classes, feature_idx, threshold,
        left_child, right_child, leaf_value, tree_offsets, class_tree_start,
        class_tree_end, baseline,
    )
    return classes[np.argmax(scores)]


@njit(inline="always")
def valid_feature_values(spectrum: np.ndarray, scalars: np.ndarray, spectral_width: int) -> bool:
    """Check only enabled features, without fast-math finite-value assumptions."""
    for band in range(spectral_width):
        if not np.isfinite(spectrum[band]):
            return False
    for feature in range(scalars.size):
        if not np.isfinite(scalars[feature]):
            return False
    return True


@njit(parallel=True)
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
    spectral_width: int | None = None,
) -> np.ndarray:
    """Predict classes for one reflectance chunk using exported HGB arrays.

    Args:
        chunk_reflectance (np.ndarray): Reflectance chunk ``(box, line, sample, wl)``.
        chunk_scalar_features (np.ndarray): Scalar feature chunk.
        chunk_mask (np.ndarray): Boolean mask chunk.
        classes (np.ndarray): Class labels.
        feature_idx (np.ndarray): Split feature indices.
        threshold (np.ndarray): Split thresholds.
        left_child (np.ndarray): Left child node indices.
        right_child (np.ndarray): Right child node indices.
        leaf_value (np.ndarray): Leaf outputs.
        tree_offsets (np.ndarray): Root-node offsets for each tree.
        class_tree_start (np.ndarray): Start index per class in ``tree_offsets``.
        class_tree_end (np.ndarray): End index per class in ``tree_offsets``.
        baseline (np.ndarray): Baseline score per class.
        n_scalar_active (int): Number of active scalar features.
        has_mask (bool): Whether mask should be enforced.
        unlabeled (int): Label assigned to invalid pixels.
        spectral_width (int | None): Enabled spectral columns, or None to use
            every wavelength. Pass zero for scalar-only models.

    Returns:
        np.ndarray: Predicted class chunk ``(box, line, sample)``.
    """
    n_box, n_line, n_sample, n_wl = chunk_reflectance.shape
    if spectral_width is None:
        spectral_width = n_wl
    output = np.empty((n_box, n_line, n_sample), dtype=np.uint8)

    n_pixels = n_box * n_line * n_sample

    for idx in prange(n_pixels):
        box, line, sample = unflatten_pixel_index(idx, n_line, n_sample)

        if has_mask and not chunk_mask[box, line, sample]:
            output[box, line, sample] = np.uint8(unlabeled)
            continue

        spectrum = chunk_reflectance[box, line, sample, :]
        scalar_values = chunk_scalar_features[box, line, sample, :n_scalar_active]
        if not valid_feature_values(spectrum, scalar_values, spectral_width):
            output[box, line, sample] = np.uint8(unlabeled)
            continue

        output[box, line, sample] = evaluate_hgb_pixel_components(
            spectrum,
            scalar_values,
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

    return output


@njit(parallel=True)
def predict_hgb_proba_chunk_components(
    chunk_reflectance: np.ndarray, chunk_scalar_features: np.ndarray,
    chunk_mask: np.ndarray, classes: np.ndarray, feature_idx: np.ndarray,
    threshold: np.ndarray, left_child: np.ndarray, right_child: np.ndarray,
    leaf_value: np.ndarray, tree_offsets: np.ndarray, class_tree_start: np.ndarray,
    class_tree_end: np.ndarray, baseline: np.ndarray, n_scalar_active: int,
    has_mask: bool, unlabeled: int = 0, spectral_width: int | None = None,
) -> np.ndarray:
    """Return class probabilities per pixel; invalid and masked rows contain NaNs."""
    n_box, n_line, n_sample, n_wl = chunk_reflectance.shape
    if spectral_width is None:
        spectral_width = n_wl
    n_classes = classes.size
    output = np.full((n_box, n_line, n_sample, n_classes), np.nan, dtype=np.float64)
    for pixel in prange(n_box * n_line * n_sample):
        box, line, sample = unflatten_pixel_index(pixel, n_line, n_sample)
        if has_mask and not chunk_mask[box, line, sample]:
            continue
        spectrum = chunk_reflectance[box, line, sample, :]
        scalars = chunk_scalar_features[box, line, sample, :n_scalar_active]
        if not valid_feature_values(spectrum, scalars, spectral_width):
            continue
        if n_classes == 1:
            output[box, line, sample, 0] = 1.0
            continue
        scores = evaluate_hgb_scores(
            spectrum, scalars, spectral_width, classes, feature_idx, threshold,
            left_child, right_child, leaf_value, tree_offsets, class_tree_start,
            class_tree_end, baseline,
        )
        probabilities = np.exp(scores - np.max(scores))
        output[box, line, sample, :] = probabilities / probabilities.sum()
    return output


@njit(parallel=True, fastmath=True)
def sobel_2d(image: np.ndarray, axis: int) -> np.ndarray:
    """Compute Sobel response on a 2D image.

    Args:
        image (np.ndarray): Input image.
        axis (int): Axis selector (0 vertical, 1 horizontal).

    Returns:
        np.ndarray: Sobel response image.
    """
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
    """Compute local 3x3 mean with edge clamping.

    Args:
        image (np.ndarray): Input image.

    Returns:
        np.ndarray: Local-mean image.
    """
    n_line, n_sample = image.shape
    out = np.empty((n_line, n_sample), dtype=np.float32)

    for line in prange(n_line):
        for sample in range(n_sample):
            total = 0.0
            for dl in range(-1, 2):
                neighbor_line = line + dl
                if neighbor_line < 0:
                    neighbor_line = 0
                elif neighbor_line >= n_line:
                    neighbor_line = n_line - 1

                for ds in range(-1, 2):
                    s = sample + ds
                    if s < 0:
                        s = 0
                    elif s >= n_sample:
                        s = n_sample - 1

                    total += image[neighbor_line, s]

            out[line, sample] = np.float32(total / 9.0)

    return out


@njit(parallel=True, fastmath=True)
def local_var_3x3_2d(image: np.ndarray) -> np.ndarray:
    """Compute local 3x3 variance with edge clamping.

    Args:
        image (np.ndarray): Input image.

    Returns:
        np.ndarray: Local-variance image.
    """
    n_line, n_sample = image.shape
    out = np.empty((n_line, n_sample), dtype=np.float32)

    for line in prange(n_line):
        for sample in range(n_sample):
            total = 0.0
            total_sq = 0.0

            for dl in range(-1, 2):
                neighbor_line = line + dl
                if neighbor_line < 0:
                    neighbor_line = 0
                elif neighbor_line >= n_line:
                    neighbor_line = n_line - 1

                for ds in range(-1, 2):
                    s = sample + ds
                    if s < 0:
                        s = 0
                    elif s >= n_sample:
                        s = n_sample - 1

                    val = image[neighbor_line, s]
                    total += val
                    total_sq += val * val

            mean = total / 9.0
            var = (total_sq / 9.0) - (mean * mean)
            if var < 0.0:
                var = 0.0

            out[line, sample] = np.float32(var)

    return out
