from itertools import chain
from pathlib import Path
from typing import Iterable, Tuple, cast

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


def _feature_association_matrix(
    feature_csv: str | Path, wl_range: Tuple[float, float]
) -> Tuple[NDArray, list, list]:
    """Generates boolean feature association matrix based on the feature_csv and
       given wavelength range.

    Feature association matrix has feature IDs (wavelengths in nm) in the x-axis
    and associated minerals or elements in the y-axis.

    Args:
        feature_csv (str | Path): Path to the csv file containing features.
        wl_range (Tuple[float, float]): Tuple of floats that define the lower (wl_range[0]) and
                                        upper (wl_range[1]) bounds of the wavelength range.

    Raises:
        KeyError: Duplicate ID values for features within the feature_csv.
        ValueError: wl_range doesn't contain upper or lower wl bound.

    Returns:
        Tuple[NDArray, list, list]: feature association matrix with matching x and y labels.
    """
    if len(wl_range) != 2:
        raise ValueError("Wavelength range needs to be defined with min and max bounds")

    feature_df = pd.read_csv(feature_csv, sep=";")
    features = feature_df[["feature", "association"]]
    features = features[
        (features["feature"] > wl_range[0]) & (features["feature"] < wl_range[1])
    ]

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
        """Plots feature association matrix based on the feature_csv and dataset wavelength range.

        If feature_csv is not given, reference features will be used.

        Args:
            feature_csv (str | Path | None, optional): Path to the csv file containing features. Defaults to None.

        Returns:
            Figure: Matplotlib figure containing the feature association matrix.
        """
        if feature_csv is None:
            feature_csv = reference_features_path

        min_wl = float(self._obj.wl[0])
        max_wl = float(self._obj.wl[-1])

        arr, y_labels, x_labels = _feature_association_matrix(
            feature_csv=feature_csv, wl_range=(min_wl, max_wl)
        )
        n_rows = len(y_labels)
        n_cols = len(x_labels)

        cmap = ListedColormap(["#bfbfbf", "#000000"])
        y_edges = np.arange(n_rows + 1) - 0.5
        x_edges = np.arange(n_cols + 1) - 0.5

        fig, ax = plt.subplots(figsize=(9, 7))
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

    def _compute_features_from_df(
        self, features: pd.DataFrame
    ) -> tuple[list[xr.DataArray], list[int], list[str]]:
        """Computes features based on the input dataframe containing feature info.

        Iterates over every feature in the input dataframe and computes it.
        Each row in the features dataframe contains input/metadata for one feature.

        Args:
            features (pd.DataFrame): Dataframe that contains info about computed features.

        Returns:
            Tuple[list[xr.DataArray], list[int], list[str]]: Tuple that contains computed
                                                             features and their ids and associations.
        """
        ds = self._obj
        computed_features, feature_ids, feature_associations = [], [], []

        for feature in features.itertuples(index=False):
            if feature.feature_start_nm == feature.feature_end_nm:
                feature_start, feature_end = feature.cr_start_nm, feature.cr_end_nm
            else:
                feature_start, feature_end = (
                    feature.feature_start_nm,
                    feature.feature_end_nm,
                )

            if (feature.cr_start_nm >= ds.wl.min().item()) and (
                feature.cr_end_nm <= ds.wl.max().item()
            ):
                wl_segment = ds.sel(wl=slice(feature.cr_start_nm, feature.cr_end_nm))

                if str(feature.absorption_type).lower() == "peak":
                    upper = False
                else:
                    upper = True

                strength_position = (
                    wl_segment.spectral.remove_continuum(upper=upper)
                    .sel(wl=slice(feature_start, feature_end))
                    .spectral.fit_quadratic(peak=not upper)
                )

                da = xr.concat(
                    [
                        strength_position["feature_strength"],
                        strength_position["feature_position"],
                    ],
                    dim=xr.IndexVariable("metric", ["strength", "position"]),
                    combine_attrs="drop",
                ).assign_coords(
                    feature_type="trough" if upper else "peak",
                    strength_definition="relative_depth" if upper else "reflectance_height",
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
    ) -> xr.Dataset:
        """Computes features based on input csv and selection.

        Computes features based on feature_csv and selection which can be made with feature IDs or
        with feature associations. Feature ID is integer that relates to the central position of
        spectral feature. Association is a string, i.e. mineral or element name like "Ambibole" or "Nd3+".
        If no feature_csv is given, built-in reference features will be computed.
        If no selection is given, all features from the feature_csv will be computed.

        Features marked ``peak`` use lower-hull subtraction and quadratic maxima.
        Their ``strength`` metric is peak height in input reflectance units.
        Troughs retain upper-hull division and relative absorption depth.
        ``spectral_features`` contains ``strength`` and ``position`` along ``metric``.
        Coordinates ``feature_type`` and ``strength_definition`` describe each
        feature without adding dimensions. Strengths with different definitions
        are not directly comparable.

        Args:
            feature_csv (str | Path, optional): Path to file containing feature info. Defaults to reference_features_path.
            select_by_id (int | list[int] | None, optional): Selected feature id(s). Defaults to None.
            select_by_association (str | list[str] | None, optional): Selected feature association(s). Defaults to None.

        Returns:
            xr.Dataset: Dataset containing computed features as DataArrays and their associations as coordinates.
        """
        if feature_csv is None:
            feature_csv = reference_features_path

        selected_features = _select_features(
            feature_csv=feature_csv,
            select_by_id=select_by_id,
            select_by_association=select_by_association,
        )

        computed_features, feature_ids, associations = self._compute_features_from_df(
            selected_features
        )

        features_da = xr.concat(
            computed_features,
            dim=xr.IndexVariable("feature", feature_ids),
            coords=["feature_type", "strength_definition"],
        )

        splitted = [d.split(",") for d in associations]
        stripped = [[s.strip() for s in sublist] for sublist in splitted]
        association_idx = pd.Index(stripped, dtype=object)

        ds = features_da.to_dataset(name="spectral_features")
        ds = ds.assign_coords(association=("feature", association_idx))

        if "mask" in self._obj:
            ds["mask"] = self._obj["mask"].astype(bool)

        ds.attrs = self._obj.attrs

        return ds
