from itertools import chain
from pathlib import Path
from typing import Iterable, Literal, Tuple, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from numpy.typing import NDArray

reference_features_path = (
    Path(__file__).parent / "../reference/spectral_features.csv"
).resolve()


def _select_features(
    feature_csv: str | Path,
    select_by_id: int | Iterable[int] | None,
    select_by_association: str | Iterable[str] | None,
) -> pd.DataFrame:
    """Selects features from the csv file by ID or association.

    Features can be selected either by ID or by association.
    ID corresponds to the central position of spectral feature in nm (int).
    Association corresponds to str names like "Amphibole" or "Nd3+".
    If no selection is provided, all features within a feature_csv will be considered
    as selected features.

    Args:
        feature_csv (str | Path): Path to the csv file containing features.
        select_by_id (int | Iterable[int] | None): Selected features by their ids.
        select_by_association (str | Iterable[str] | None): Selected features by their associations.

    Raises:
        KeyError: feature was missing from the feature_csv columns.
        KeyError: association was missing from the feature_csv columns.

    Returns:
        pd.DataFrame: Dataframe containing selected features.
    """

    feature_df = pd.read_csv(feature_csv, sep=";")

    if select_by_id is None and select_by_association is None:
        return feature_df

    if select_by_id is not None and "feature" not in feature_df.columns:
        raise KeyError("Column feature not found in feature_csv")

    if select_by_association is not None and "association" not in feature_df.columns:
        raise KeyError("Column association not found in feature_csv")

    feature_mask = pd.Series(False, index=feature_df.index)
    select_by_id = [select_by_id] if isinstance(select_by_id, int) else select_by_id
    select_by_association = (
        [select_by_association]
        if isinstance(select_by_association, str)
        else select_by_association
    )

    if select_by_id is not None:
        for sel_id in select_by_id:
            feature_mask |= feature_df["feature"].eq(sel_id).fillna(False)

    if select_by_association is not None:
        for sel_name in select_by_association:
            feature_mask |= (
                feature_df["association"]
                .astype(str)
                .str.contains(sel_name, case=False, regex=False, na=False)
            )

    selected_features = feature_df.loc[feature_mask]

    return selected_features


def _validate_wavelengths(wl: NDArray) -> None:
    if (
        wl.ndim != 1
        or wl.size == 0
        or not np.isfinite(wl).all()
        or not (np.diff(wl) > 0).all()
    ):
        raise ValueError("Dataset wavelengths must be finite and strictly increasing")


def _validate_feature_windows(
    wl: NDArray,
    cr_wl_range: tuple[float, float],
    feature_wl_range: tuple[float, float],
) -> None:
    for name, bounds in (
        ("cr_wl_range", cr_wl_range),
        ("feature_wl_range", feature_wl_range),
    ):
        if len(bounds) != 2 or not np.isfinite(bounds).all():
            raise ValueError(f"{name} must contain two finite wavelength bounds")
        if bounds[0] >= bounds[1]:
            raise ValueError(f"{name} bounds must be strictly increasing")

    if not (
        cr_wl_range[0] <= feature_wl_range[0] and feature_wl_range[1] <= cr_wl_range[1]
    ):
        raise ValueError("feature_wl_range must lie within cr_wl_range")
    if cr_wl_range[0] < wl[0] or cr_wl_range[1] > wl[-1]:
        raise ValueError("cr_wl_range must lie within the dataset wavelength coverage")
    for name, bounds in (
        ("cr_wl_range", cr_wl_range),
        ("feature_wl_range", feature_wl_range),
    ):
        count = np.count_nonzero((wl >= bounds[0]) & (wl <= bounds[1]))
        if count < 3:
            raise ValueError(
                f"{name} {bounds} must contain at least three wavelength samples; "
                f"found {count}"
            )


def _eligible_features(
    features: pd.DataFrame, wl: NDArray, require_all: bool = False
) -> pd.DataFrame:
    """Filter references by sampling, resolving zero-width fitting windows."""
    _validate_wavelengths(wl)
    required_columns = {
        "feature",
        "association",
        "absorption_type",
        "feature_start_nm",
        "feature_end_nm",
        "cr_start_nm",
        "cr_end_nm",
    }
    missing_columns = required_columns.difference(features.columns)
    if missing_columns:
        raise KeyError(
            "Columns missing from feature_csv: " + ", ".join(sorted(missing_columns))
        )
    features = features.copy()
    point_windows = (
        features["feature_start_nm"] == features["feature_end_nm"]
    ) & np.isfinite(features["feature_start_nm"])
    for fitting_bound, continuum_bound in (
        ("feature_start_nm", "cr_start_nm"),
        ("feature_end_nm", "cr_end_nm"),
    ):
        features[fitting_bound] = features[fitting_bound].where(
            ~point_windows, features[continuum_bound]
        )

    eligible, errors = [], []
    for index, feature in enumerate(features.itertuples(index=False)):
        try:
            _validate_feature_windows(
                wl,
                (cast(float, feature.cr_start_nm), cast(float, feature.cr_end_nm)),
                (
                    cast(float, feature.feature_start_nm),
                    cast(float, feature.feature_end_nm),
                ),
            )
            if str(feature.absorption_type).lower() not in ("trough", "peak"):
                raise ValueError('feature_type must be "trough" or "peak"')
        except ValueError as error:
            errors.append(f"Feature {feature.feature}: {error}")
        else:
            eligible.append(index)

    if require_all and errors:
        raise ValueError("Ineligible reference features:\n" + "\n".join(errors))
    return features.iloc[eligible]


def _feature_association_matrix(
    feature_csv: str | Path, wavelengths: NDArray
) -> Tuple[NDArray, list, list]:
    """Build a feature-association matrix for sampling-eligible references.

    Feature association matrix has feature IDs (wavelengths in nm) in the x-axis
    and associated minerals or elements in the y-axis.

    Args:
        feature_csv (str | Path): Path to the csv file containing features.
        wavelengths: Finite, strictly increasing measured wavelengths in nm.

    Raises:
        KeyError: Missing required CSV columns or duplicate eligible feature IDs.
        ValueError: Invalid dataset wavelengths.

    Returns:
        Tuple[NDArray, list, list]: feature association matrix with matching x and y labels.
    """
    feature_df = pd.read_csv(feature_csv, sep=";")
    features = _eligible_features(feature_df, wavelengths)[["feature", "association"]]

    feature_dict = {}

    for row in features.itertuples(index=False):
        if row.feature not in feature_dict:
            key = row.feature
        else:
            raise KeyError("duplicate features (keys) in feature_csv")
        for association in cast(str, row.association).split(","):
            value = association.strip()
            if key not in feature_dict:
                feature_dict[key] = [value]
            else:
                feature_dict[key].append(value)

    feature_association = list(feature_dict.values())
    feature_id = features["feature"].tolist()
    flat = list(chain.from_iterable(feature_association))
    associations = sorted(list(set(flat)))
    n_rows = len(associations)
    n_cols = len(feature_id)

    arr = np.zeros((n_rows, n_cols), dtype=np.uint8)
    for i in range(len(feature_association)):
        for assoc in feature_association[i]:
            arr[associations.index(assoc), i] = 1

    return arr, associations, feature_id


@xr.register_dataset_accessor("feat")
class Feature:
    def __init__(self, xarray_obj: xr.Dataset) -> None:
        self._obj = xarray_obj

        if "mask" in xarray_obj:
            self.mask = xarray_obj["mask"]
        else:
            dims = [d for d in xarray_obj.dims if d != "wl"]
            coords = {d: xarray_obj.coords[d] for d in dims}
            shape = tuple(xarray_obj.sizes[d] for d in dims)
            arr = np.ones(shape, dtype=bool)
            self.mask = xr.DataArray(arr, dims=dims, coords=coords, name="mask")

    def show_available_features(
        self,
        feature_csv: str | Path | None = None,
    ) -> Figure:
        """Plot reference associations supported by the measured wavelengths.

        Eligible references have at least three measured wavelengths within
        their fitting window, including its bounds. Zero-width reference fitting
        windows use the continuum window instead. Fitting bounds must lie within
        the continuum bounds, which must lie within the dataset's wavelength
        extent. Eligibility describes sampling support, not feature detection.

        Args:
            feature_csv: Semicolon-separated reference CSV, defaulting to the
                built-in table. Required columns are feature, association,
                absorption_type ("trough" or "peak"), feature_start_nm,
                feature_end_nm, cr_start_nm, and cr_end_nm. Wavelengths are in nm.

        Returns:
            Figure: Matplotlib figure containing the feature association matrix.
                If no references are eligible, the figure displays a message.

        Raises:
            ValueError: Dataset wavelengths are not finite and strictly increasing.
            KeyError: Required CSV columns are missing or eligible feature IDs
                are duplicated.
        """
        if feature_csv is None:
            feature_csv = reference_features_path

        arr, y_labels, x_labels = _feature_association_matrix(
            feature_csv=feature_csv, wavelengths=np.asarray(self._obj.wl.values)
        )
        n_rows = len(y_labels)
        n_cols = len(x_labels)

        fig, ax = plt.subplots(figsize=(9, 7))
        if n_cols == 0:
            ax.text(
                0.5,
                0.5,
                "No eligible reference features",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_axis_off()
            plt.close(fig)
            return fig

        cmap = ListedColormap(["#bfbfbf", "#000000"])
        y_edges = np.arange(n_rows + 1) - 0.5
        x_edges = np.arange(n_cols + 1) - 0.5

        ax.pcolormesh(
            x_edges,
            y_edges,
            arr,
            cmap=cmap,
            vmin=0,
            vmax=1,
            shading="flat",
            edgecolors="white",
            linewidth=1.0,
        )

        ax.set_xticks(np.arange(n_cols))
        ax.set_xticklabels(x_labels, rotation=90)
        ax.set_xlabel("Feature", fontsize=14)

        ax.set_yticks(np.arange(n_rows))
        ax.set_yticklabels(y_labels)
        ax.set_ylabel("Association", fontsize=14)

        ax.invert_yaxis()
        plt.tight_layout()
        plt.close(fig)

        return fig

    def _compute_feature_array(
        self,
        cr_wl_range: tuple[float, float],
        feature_wl_range: tuple[float, float],
        feature_type: str,
        min_strength: float = -1.0,
        non_detection: Literal["nan", "zero"] = "nan",
    ) -> xr.DataArray:
        upper = feature_type != "peak"
        fitted = (
            self._obj.sel(wl=slice(*cr_wl_range))
            .spectral.remove_continuum(upper=upper)
            .sel(wl=slice(*feature_wl_range))
            .spectral.fit_quadratic(
                min_strength=min_strength, peak=not upper, non_detection=non_detection
            )
        )
        return xr.concat(
            [fitted["feature_strength"], fitted["feature_position"]],
            dim=xr.IndexVariable("metric", ["strength", "position"]),
            combine_attrs="drop",
        ).assign_coords(
            feature_type="trough" if upper else "peak",
            strength_definition="relative_depth" if upper else "reflectance_height",
        ).assign_attrs(non_detection=non_detection)

    def _assemble_features(
        self,
        computed_features: list[xr.DataArray],
        feature_ids: Iterable[int | float],
        associations: list[list[str]],
    ) -> xr.Dataset:
        features_da = xr.concat(
            computed_features,
            dim=xr.IndexVariable("feature", list(feature_ids)),
            coords=["feature_type", "strength_definition"],
        )
        association_idx = pd.Index(associations, dtype=object)
        ds = features_da.to_dataset(name="spectral_features")
        ds = ds.assign_coords(association=("feature", association_idx))
        if "mask" in self._obj:
            ds["mask"] = self._obj["mask"].astype(bool)
        ds.attrs = self._obj.attrs
        for name in (
            "hole_num_to_name",
            "hole_id",
            "correct_origin",
            "orientation_shallow_end",
        ):
            if name in self._obj.attrs:
                ds["spectral_features"].attrs[name] = self._obj.attrs[name]
        return ds

    def compute_feature(
        self,
        cr_wl_range: tuple[float, float],
        feature_wl_range: tuple[float, float],
        feature_id: int | float | None = None,
        feature_type: str = "trough",
        association: str | list[str] | None = None,
        min_strength: float = -1.0,
        non_detection: Literal["nan", "zero"] = "nan",
    ) -> xr.Dataset:
        """Compute one user-defined spectral feature.

        Reflectance uses dimensions (box, line, sample, wl), with finite,
        strictly increasing wavelengths, as in the spectral accessor.

        Args:
            cr_wl_range: Continuum-removal bounds in nm, inclusive, within the
                dataset's wavelength extent.
            feature_wl_range: Fitting bounds in nm, inclusive, within cr_wl_range.
                Both ranges must have finite, strictly increasing bounds and
                contain at least three sampled wavelengths.
            feature_id: Nominal wavelength label, defaulting to the midpoint of
                feature_wl_range. Must lie within feature_wl_range, inclusive.
                This is not the fitted position.
            feature_type: "trough" (upper-hull division) or "peak" (lower-hull
                subtraction). Defaults to "trough".
            association: Optional label or list of labels, such as mineral names.
                A string may also contain comma-separated labels. These labels
                are user-supplied metadata, not inferred identifications.
            min_strength: Minimum relative depth for troughs or reflectance
                height for peaks. Negative values disable filtering (default -1).
                Fits below the threshold follow non_detection.
            non_detection: Strength for rejected fits: "nan" (default)
                or "zero". Includes edge extrema, flat spectra, failed
                fits, and below-threshold features. Position remains NaN.
                Masked pixels always have NaN strength and position.

        Returns:
            Dataset matching compute_features, with a length-one feature axis,
            strength and position metrics, feature metadata, and input attributes.
            Computation remains lazy for Dask-backed input.

        Raises:
            ValueError: Invalid ranges, insufficient wavelength samples, an
                unsupported feature type, or non-finite numerical parameters.
        """
        if non_detection not in ("nan", "zero"):
            raise ValueError('non_detection must be "nan" or "zero"')
        if feature_type not in ("trough", "peak"):
            raise ValueError('feature_type must be "trough" or "peak"')

        wl = np.asarray(self._obj.wl.values)
        _validate_wavelengths(wl)
        _validate_feature_windows(wl, cr_wl_range, feature_wl_range)

        if feature_id is None:
            feature_id = (feature_wl_range[0] + feature_wl_range[1]) / 2
        if not np.isfinite(feature_id) or not np.isfinite(min_strength):
            raise ValueError("feature_id and min_strength must be finite")
        if not feature_wl_range[0] <= feature_id <= feature_wl_range[1]:
            raise ValueError("feature_id must lie within feature_wl_range")

        labels = (
            [""]
            if association is None
            else association.split(",")
            if isinstance(association, str)
            else association
        )
        labels = [label.strip() for label in labels]
        computed = self._compute_feature_array(
            cr_wl_range, feature_wl_range, feature_type, min_strength, non_detection
        )
        return self._assemble_features([computed], [feature_id], [labels])

    def _compute_features_from_df(
        self, features: pd.DataFrame, non_detection: Literal["nan", "zero"] = "nan"
    ) -> tuple[list[xr.DataArray], list[int], list[str]]:
        """Compute features from an eligible, resolved reference dataframe.

        Args:
            features: Validated reference rows with nonzero-width fitting windows.
            non_detection: Strength value policy for rejected fits.

        Returns:
            Computed feature arrays, feature IDs, and association labels.
        """
        computed_features, feature_ids, feature_associations = [], [], []

        for feature in features.itertuples(index=False):
            feature_start = cast(float, feature.feature_start_nm)
            feature_end = cast(float, feature.feature_end_nm)
            da = self._compute_feature_array(
                (cast(float, feature.cr_start_nm), cast(float, feature.cr_end_nm)),
                (feature_start, feature_end),
                str(feature.absorption_type).lower(),
                non_detection=non_detection,
            )

            computed_features.append(da)
            feature_ids.append(cast(int, feature.feature))
            feature_associations.append(cast(str, feature.association))

        return computed_features, feature_ids, feature_associations

    def compute_features(
        self,
        feature_csv: str | Path | None = None,
        select_by_id: int | list[int] | None = None,
        select_by_association: str | list[str] | None = None,
        non_detection: Literal["nan", "zero"] = "nan",
    ) -> xr.Dataset:
        """Compute eligible reference features from a semicolon-separated CSV.

        With no selection, compute all eligible references from the built-in
        table or feature_csv. Explicit ID or association selections raise
        ValueError if any selected reference is ineligible, before computation.

        Eligible references have at least three measured wavelengths within
        their fitting window, including its bounds. Zero-width reference fitting
        windows use the continuum window instead. Fitting bounds must lie within
        the continuum bounds, which must lie within the dataset's wavelength
        extent.

        Features marked ``peak`` use lower-hull subtraction and quadratic maxima.
        Their ``strength`` metric is peak height in input reflectance units.
        Troughs retain upper-hull division and relative absorption depth.
        ``spectral_features`` contains ``strength`` and ``position`` along ``metric``.
        Coordinates ``feature_type`` and ``strength_definition`` describe each
        feature without adding dimensions. Strengths with different definitions
        are not directly comparable.

        Args:
            feature_csv: Semicolon-separated reference CSV, defaulting to the
                built-in table. Required columns are feature, association,
                absorption_type ("trough" or "peak"), feature_start_nm,
                feature_end_nm, cr_start_nm, and cr_end_nm. Wavelengths are in nm.
            select_by_id (int | list[int] | None, optional): Selected feature id(s). Defaults to None.
            select_by_association (str | list[str] | None, optional): Selected feature association(s). Defaults to None.
            non_detection: Strength for rejected fits: "nan" (default)
                or "zero". Includes edge extrema, flat spectra, and failed
                fits. Position remains NaN. Masked pixels always have NaN
                strength and position.

        Returns:
            xr.Dataset: Dataset containing computed features as DataArrays and their associations as coordinates.

        Raises:
            ValueError: Invalid wavelengths or non_detection policy, ineligible
                explicitly selected references, or no eligible references.
            KeyError: Required CSV columns are missing.
        """
        if non_detection not in ("nan", "zero"):
            raise ValueError('non_detection must be "nan" or "zero"')
        if feature_csv is None:
            feature_csv = reference_features_path

        selected_features = _select_features(
            feature_csv=feature_csv,
            select_by_id=select_by_id,
            select_by_association=select_by_association,
        )
        selected_features = _eligible_features(
            selected_features,
            np.asarray(self._obj.wl.values),
            require_all=select_by_id is not None or select_by_association is not None,
        )
        if selected_features.empty:
            raise ValueError("No eligible reference features to compute")

        computed_features, feature_ids, associations = self._compute_features_from_df(
            selected_features, non_detection=non_detection
        )

        splitted = [d.split(",") for d in associations]
        stripped = [[s.strip() for s in sublist] for sublist in splitted]
        return self._assemble_features(computed_features, feature_ids, stripped)
