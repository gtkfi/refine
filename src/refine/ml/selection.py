"""Box-grouped evaluation and nested search using native sklearn estimators."""

import warnings
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import xarray as xr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import ParameterSampler, StratifiedGroupKFold

from refine.ml.hgb_model import HGBClassifier
from refine.ml.training import sample_training_indices
from refine.ml.types import TrainingData

DEFAULT_SEARCH = {
    "learning_rate": [0.03, 0.1, 0.2],
    "max_iter": [100, 200],
    "max_leaf_nodes": [7, 15, 31],
    "min_samples_leaf": [10, 20, 40],
    "l2_regularization": [0.0, 1.0, 10.0],
}


@dataclass(frozen=True)
class BoxSplit:
    """Box membership and selected source pixels for one validation fold.

    Attributes:
        train_boxes (np.ndarray): Unique training box coordinates before sampling.
            Some boxes may have no rows in the sampled training set.
        test_boxes (np.ndarray): Unique held-out box coordinates.
        train_pixel_indices (np.ndarray): Sampled training positions in the source
            dataset flattened in ``(box, line, sample)`` order.
        test_pixel_indices (np.ndarray): All eligible held-out source positions,
            using the same flattening order. Validation rows are not sampled.
    """

    train_boxes: np.ndarray
    test_boxes: np.ndarray
    train_pixel_indices: np.ndarray
    test_pixel_indices: np.ndarray


@dataclass(frozen=True)
class SearchResult:
    """Results of one parameter search, not an independent performance estimate.

    Attributes:
        best_params (dict[str, Any]): Selected parameter values, excluding base
            settings that were not searched.
        best_score (float): Highest mean score across the inner folds.
        trials (xr.Dataset): ``score`` on (candidate, fold), and ``mean_score``,
            ``std_score`` and object-valued ``params`` on candidate. Attributes
            record the scoring metric and box grouping.
        splits (tuple[BoxSplit, ...]): Fold memberships and sampled training
            indices, shared by all candidates for a fair comparison.
    """

    best_params: dict[str, Any]
    best_score: float
    trials: xr.Dataset
    splits: tuple[BoxSplit, ...]


@dataclass(frozen=True)
class ValidationResult:
    """Held-out scores and predictions for each labeled, finite pixel.

    Attributes:
        metrics (xr.Dataset): ``f1_macro`` and ``balanced_accuracy`` on fold,
            ``precision``, ``recall``, ``f1`` and ``support`` on (fold, class),
            and ``confusion_matrix`` on
            (fold, class, predicted_class). Class is the true-label axis.
        predictions (xr.Dataset): ``truth``, ``prediction`` and ``fold`` on pixel.
            Pixel coordinates are flattened source indices; box coordinates
            identify the source box for each row.
        splits (tuple[BoxSplit, ...]): Outer-fold memberships and sampled rows.
        searches (tuple[SearchResult, ...]): Inner search per outer fold for
            nested evaluation; empty for fixed-settings evaluation.

    Notes:
        Macro F1 includes all evaluation classes with undefined scores set to
        zero. Balanced accuracy averages recall over classes present in the
        held-out fold. Scores weight pixels within folds, not boxes equally.
        Per-class precision is NaN when a class has no predicted pixels; recall
        is NaN when it has no true pixels; F1 is NaN when both counts are zero.
        Support counts true held-out pixels, including zero for absent classes.
    """

    metrics: xr.Dataset
    predictions: xr.Dataset
    splits: tuple[BoxSplit, ...]
    searches: tuple[SearchResult, ...] = ()


@dataclass(frozen=True)
class TuningResult:
    """Nested evaluation and the model selected using all development boxes.

    Attributes:
        classifier (HGBClassifier): Model refitted with the final search's best
            parameters. The training-row cap still applies to this final fit.
        validation (ValidationResult): Independent outer-fold evaluation of the
            tuning procedure. Outer winners do not select the final model.
        search (SearchResult): New grouped search using all development boxes.
            Its best score is a tuning score, not an independent test score.
    """

    classifier: HGBClassifier
    validation: ValidationResult
    search: SearchResult


class _ClassificationMetrics(NamedTuple):
    """Named scores and arrays for a single held-out prediction set."""

    f1_macro: float
    balanced_accuracy: float
    precision: np.ndarray
    recall: np.ndarray
    f1: np.ndarray
    support: np.ndarray
    confusion_matrix: np.ndarray


def _make_box_splits(
    data: TrainingData, n_splits: int, random_state: int | None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build stratified box splits and reject folds missing a training class."""
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("n_splits must be an integer of at least 2.")
    if np.unique(data.groups).size < n_splits:
        raise ValueError("Not enough labeled boxes for the requested grouped folds.")
    classes = np.unique(data.y)
    if classes.size < 2:
        raise ValueError("Grouped evaluation requires at least two classes.")
    for label in classes:
        count = np.unique(data.groups[data.y == label]).size
        if count < 2:
            raise ValueError(f"Class {label} occurs in fewer than two boxes.")
        if count < n_splits:
            warnings.warn(
                f"Class {label} occurs in only {count} boxes; some validation folds may lack it.",
                UserWarning,
                stacklevel=3,
            )
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    folds = list(splitter.split(data.X, data.y, data.groups))
    for train, test in folds:
        if test.size == 0 or np.unique(data.y[train]).size != classes.size:
            raise ValueError(
                "A grouped fold is empty or lacks a training class; use fewer folds or more labeled boxes."
            )
    return folds


def _subset(data: TrainingData, indices: np.ndarray) -> TrainingData:
    """Select rows while retaining their original source pixel indices."""
    return TrainingData(
        data.X[indices],
        data.y[indices],
        data.groups[indices],
        data.pixel_indices[indices],
    )


def _sample_training_fold(
    data: TrainingData,
    train: np.ndarray,
    max_pixels: int | None,
    random_state: int | None,
    stratified: bool,
) -> np.ndarray:
    """Sample training positions without losing any available training class."""
    chosen = train[
        sample_training_indices(
            labels=data.y[train],
            max_pixels=max_pixels,
            random_state=random_state,
            stratified=stratified,
        )
    ]
    if np.unique(data.y[chosen]).size != np.unique(data.y[train]).size:
        raise ValueError(
            "Training sampling removed a class; increase max_pixels or use stratified=True."
        )
    return chosen


def _native_model(
    estimator: HGBClassifier, params: dict[str, Any], seed: int | None
) -> HistGradientBoostingClassifier:
    """Merge search settings into a fresh native model with group-safe stopping."""
    settings = estimator.get_params()
    if (
        settings["early_stopping"] is not False
        or params.get("early_stopping", False) is not False
    ):
        raise ValueError("Grouped evaluation requires early_stopping=False.")
    if set(params) - set(settings):
        raise ValueError(
            f"Unsupported search parameters: {sorted(set(params) - set(settings))}"
        )
    settings.update(params)
    if seed is not None:
        settings["random_state"] = seed
    return HistGradientBoostingClassifier(**settings)


def _metrics(
    truth: np.ndarray, predicted: np.ndarray, classes: np.ndarray
) -> _ClassificationMetrics:
    """Compute aggregate and per-class scores, retaining undefined values as NaN."""
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=classes, average=None, zero_division=np.nan
    )
    present = support > 0
    balanced = float(recall[present].mean())
    macro = f1_score(truth, predicted, labels=classes, average="macro", zero_division=0)
    return _ClassificationMetrics(
        float(macro),
        balanced,
        precision,
        recall,
        f1,
        support,
        confusion_matrix(truth, predicted, labels=classes),
    )


def _search(
    data: TrainingData,
    estimator: HGBClassifier,
    param_distributions: dict,
    n_iter: int,
    n_splits: int,
    scoring: str,
    max_pixels: int | None,
    random_state: int | None,
    stratified: bool,
) -> SearchResult:
    """Score sampled candidates using shared grouped folds and training rows."""
    if scoring not in ("f1_macro", "balanced_accuracy"):
        raise ValueError("scoring must be 'f1_macro' or 'balanced_accuracy'.")
    if isinstance(n_iter, bool) or not isinstance(n_iter, int) or n_iter < 1:
        raise ValueError("n_iter must be a positive integer.")
    candidates = list(
        ParameterSampler(param_distributions, n_iter=n_iter, random_state=random_state)
    )
    folds = _make_box_splits(data, n_splits, random_state)
    sampled_splits: list[tuple[np.ndarray, np.ndarray]] = []
    records: list[BoxSplit] = []
    for train, test in folds:
        sampled_train = _sample_training_fold(
            data=data,
            train=train,
            max_pixels=max_pixels,
            random_state=random_state,
            stratified=stratified,
        )
        sampled_splits.append((sampled_train, test))
        records.append(
            BoxSplit(
                train_boxes=np.unique(data.groups[train]),
                test_boxes=np.unique(data.groups[test]),
                train_pixel_indices=data.pixel_indices[sampled_train],
                test_pixel_indices=data.pixel_indices[test],
            )
        )
    classes = np.unique(data.y)
    scores = np.empty((len(candidates), len(folds)))
    for candidate_index, params in enumerate(candidates):
        for fold_index, (train, test) in enumerate(sampled_splits):
            model = _native_model(estimator, params, random_state)
            model.fit(data.X[train], data.y[train])
            metrics = _metrics(data.y[test], model.predict(data.X[test]), classes)
            scores[candidate_index, fold_index] = (
                metrics.f1_macro if scoring == "f1_macro" else metrics.balanced_accuracy
            )
    means = scores.mean(axis=1)
    best = int(np.argmax(means))
    trials = xr.Dataset(
        {
            "score": (("candidate", "fold"), scores),
            "mean_score": ("candidate", means),
            "std_score": ("candidate", scores.std(axis=1)),
            "params": ("candidate", np.array(candidates, dtype=object)),
        },
        coords={"candidate": np.arange(len(candidates)), "fold": np.arange(len(folds))},
        attrs={"scoring": scoring, "group_by": "box"},
    )
    return SearchResult(
        best_params=candidates[best],
        best_score=float(means[best]),
        trials=trials,
        splits=tuple(records),
    )


def evaluate_grouped(
    data: TrainingData,
    estimator: HGBClassifier,
    n_splits: int = 5,
    max_pixels: int | None = None,
    random_state: int | None = None,
    stratified: bool = True,
    param_distributions: dict | None = None,
    n_iter: int = 20,
    inner_splits: int = 3,
    scoring: str = "f1_macro",
) -> ValidationResult:
    """Evaluate fixed settings or inner-loop tuning on untouched outer boxes.

    Args:
        data (TrainingData): Finite labeled feature rows with source box groups.
        estimator (HGBClassifier): Base settings; this object is not fitted.
        n_splits (int): Outer box-grouped fold count. Defaults to 5.
        max_pixels (int | None): Training-row cap per fit; None uses all rows.
        random_state (int | None): Seed for splits, sampling, search and fitting.
            None retains the estimator's seed for fitting.
        stratified (bool): Preserve classes in training sampling. Defaults to True.
        param_distributions (dict | None): Candidate lists or distributions. None
            evaluates fixed settings without an inner search.
        n_iter (int): Candidate budget per inner search. Defaults to 20.
        inner_splits (int): Fold count per inner search. Defaults to 3.
        scoring (str): Inner selection metric: "f1_macro" (default) or
            "balanced_accuracy". Ignored when evaluating fixed settings.

    Returns:
        ValidationResult: Held-out metrics, predictions and fold memberships.

    Raises:
        ValueError: If folds, sampling, search settings or early stopping are
            incompatible with grouped evaluation, or a training class is lost.

    Notes:
        Validation rows are never sampled. Each nested inner search sees only
        the corresponding outer training boxes. No final model is fitted here.
    """
    folds = _make_box_splits(data, n_splits, random_state)
    classes = np.unique(data.y)
    predicted = np.empty_like(data.y)
    fold_ids = np.empty(data.y.size, dtype=np.int64)
    records: list[BoxSplit] = []
    searches: list[SearchResult] = []
    results: list[_ClassificationMetrics] = []
    for fold_index, (outer_train, test) in enumerate(folds):
        params = {}
        if param_distributions is not None:
            search = _search(
                data=_subset(data, outer_train),
                estimator=estimator,
                param_distributions=param_distributions,
                n_iter=n_iter,
                n_splits=inner_splits,
                scoring=scoring,
                max_pixels=max_pixels,
                random_state=random_state,
                stratified=stratified,
            )
            searches.append(search)
            params = search.best_params
        train = _sample_training_fold(
            data=data,
            train=outer_train,
            max_pixels=max_pixels,
            random_state=random_state,
            stratified=stratified,
        )
        model = _native_model(estimator, params, random_state)
        model.fit(data.X[train], data.y[train])
        predicted[test] = model.predict(data.X[test])
        fold_ids[test] = fold_index
        results.append(_metrics(data.y[test], predicted[test], classes))
        records.append(
            BoxSplit(
                train_boxes=np.unique(data.groups[outer_train]),
                test_boxes=np.unique(data.groups[test]),
                train_pixel_indices=data.pixel_indices[train],
                test_pixel_indices=data.pixel_indices[test],
            )
        )
    metrics = xr.Dataset(
        {
            "f1_macro": ("fold", [result.f1_macro for result in results]),
            "balanced_accuracy": (
                "fold",
                [result.balanced_accuracy for result in results],
            ),
            "precision": (
                ("fold", "class"),
                np.stack([result.precision for result in results]),
            ),
            "recall": (
                ("fold", "class"),
                np.stack([result.recall for result in results]),
            ),
            "f1": (
                ("fold", "class"),
                np.stack([result.f1 for result in results]),
            ),
            "support": (
                ("fold", "class"),
                np.stack([result.support for result in results]),
            ),
            "confusion_matrix": (
                ("fold", "class", "predicted_class"),
                np.stack([result.confusion_matrix for result in results]),
            ),
        },
        coords={
            "fold": np.arange(n_splits),
            "class": classes,
            "predicted_class": classes,
        },
        attrs={"group_by": "box", "nested": param_distributions is not None},
    )
    predictions = xr.Dataset(
        {
            "truth": ("pixel", data.y),
            "prediction": ("pixel", predicted),
            "fold": ("pixel", fold_ids),
        },
        coords={"pixel": data.pixel_indices, "box": ("pixel", data.groups)},
    )
    return ValidationResult(
        metrics=metrics,
        predictions=predictions,
        splits=tuple(records),
        searches=tuple(searches),
    )


def tune_grouped(
    data: TrainingData,
    estimator: HGBClassifier,
    param_distributions: dict | None = None,
    n_iter: int = 20,
    outer_splits: int = 5,
    inner_splits: int = 3,
    scoring: str = "f1_macro",
    max_pixels: int | None = None,
    random_state: int | None = None,
    stratified: bool = True,
) -> TuningResult:
    """Run nested box CV, then search all development boxes and refit once.

    Args:
        data (TrainingData): Finite labeled feature rows and aligned box groups.
        estimator (HGBClassifier): Base estimator settings; not modified.
        param_distributions (dict | None): ParameterSampler candidate lists or
            distributions. None uses DEFAULT_SEARCH.
        n_iter (int): Candidate budget for each search. Defaults to 20.
        outer_splits (int): Number of outer evaluation folds. Defaults to 5.
        inner_splits (int): Folds per inner and final all-box search. Defaults to 3.
        scoring (str): Selection metric, "f1_macro" (default) or "balanced_accuracy".
        max_pixels (int | None): Row cap per training fit, including final refit.
            None uses every eligible training row.
        random_state (int | None): Seed for search, splits, sampling and fitting.
            None retains the estimator's seed for fitting.
        stratified (bool): Preserve classes when sampling training rows. Default True.

    Returns:
        TuningResult: Independent outer evaluation, final all-box search results
        and exported refitted model. The accessor attaches the feature schema.

    Raises:
        ValueError: If fold counts, search parameters, sampling or early stopping
            are invalid, or any training split loses a class.
    """
    distributions = (
        DEFAULT_SEARCH if param_distributions is None else param_distributions
    )
    validation = evaluate_grouped(
        data=data,
        estimator=estimator,
        n_splits=outer_splits,
        max_pixels=max_pixels,
        random_state=random_state,
        stratified=stratified,
        param_distributions=distributions,
        n_iter=n_iter,
        inner_splits=inner_splits,
        scoring=scoring,
    )
    search = _search(
        data=data,
        estimator=estimator,
        param_distributions=distributions,
        n_iter=n_iter,
        n_splits=inner_splits,
        scoring=scoring,
        max_pixels=max_pixels,
        random_state=random_state,
        stratified=stratified,
    )
    train = _sample_training_fold(
        data=data,
        train=np.arange(data.y.size),
        max_pixels=max_pixels,
        random_state=random_state,
        stratified=stratified,
    )
    model = _native_model(estimator, search.best_params, random_state)
    model.fit(data.X[train], data.y[train])
    return TuningResult(
        classifier=HGBClassifier.from_sklearn(model),
        validation=validation,
        search=search,
    )
