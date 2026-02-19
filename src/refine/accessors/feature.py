from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import ListedColormap
from matplotlib.pyplot import Figure

reference_features_path = (Path(__file__).parent / "../reference/spectral_features.csv").resolve()
all_features = pd.read_csv(reference_features_path, sep=";")


@xr.register_dataset_accessor("feature")
class Feature:
    def __init__(self, xarray_obj) -> None:
        self._obj = xarray_obj

        if "mask" in xarray_obj:
            self.mask = xarray_obj["mask"]
        else:
            dims = [d for d in xarray_obj.dims if d != "wl"]
            coords = {d: xarray_obj.coords[d] for d in dims}
            shape = tuple(xarray_obj.sizes[d] for d in dims)
            arr = np.ones(shape, dtype=bool)
            self.mask = xr.DataArray(arr, dims=dims, coords=coords, name="mask")

    def show_available_features(self) -> Figure:
        min_wl = float(self._obj.wl[0])
        max_wl = float(self._obj.wl[-1])

        feature = all_features[["feature_description", "feature_id"]]
        feature = feature[
            (feature["feature_id"] > min_wl) & (feature["feature_id"] < max_wl)
        ]

        feature_dict = {}

        for row in feature.itertuples(index=False):
            value = row.feature_id
            for feat in row.feature_description.split(","):
                key = feat.strip()
                if key not in feature_dict:
                    feature_dict[key] = [value]
                else:
                    feature_dict[key].append(value)

            # --- Build row & column orders ---
        row_order = list(feature_dict.keys())  # y-axis: as in feat_dict
        all_ids = feature["feature_id"].tolist()  # x-axis: original order in df

        # --- Make an ID->column index map for fast lookups ---
        id_to_col = {fid: idx for idx, fid in enumerate(all_ids)}

        # --- Build boolean array (rows: features, cols: all_ids) ---
        n_rows = len(row_order)
        n_cols = len(all_ids)
        arr = np.zeros((n_rows, n_cols), dtype=np.uint8)  # 0/1 matrix

        for r, feat in enumerate(row_order):
            for fid in set(feature_dict.get(feat, [])):
                c = id_to_col.get(fid)
                if c is not None:
                    arr[r, c] = 1

        # --- Labels for axes ---
        x_labels = all_ids  # feature_id
        y_labels = row_order  # feature names

        cmap = ListedColormap(["#bfbfbf", "#000000"])
        y_edges = np.arange(n_rows + 1) - 0.5
        x_edges = np.arange(n_cols + 1) - 0.5

        fig, ax = plt.subplots(figsize=(9, 7))
        mesh = ax.pcolormesh(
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
        ax.set_xlabel("Feature id", fontsize=14)

        ax.set_yticks(np.arange(n_rows))
        ax.set_yticklabels(y_labels)
        ax.set_ylabel("Feature description", fontsize=14)

        ax.invert_yaxis()
        plt.tight_layout()
        plt.close(fig)

        return fig

    def compute_features(self, selection=None):
        """_summary_

        Parameters
        ----------
        selection : _type_, optional
            List of features to be computed. List can contain refer features by names (str) or band centers (int). Example ["Amphibole", "Nd3+", 799]. Defaults to None.

        Returns
        -------
        _type_
            _description_
        """
        if selection is None:
            features = all_features
        else:
            feature_mask = pd.Series(False, index=all_features.index)

            for x in selection:
                if isinstance(x, (int, np.integer)):
                    feature_mask |= all_features["feature_id"].eq(x).fillna(False)
                elif isinstance(x, str):
                    feature_mask |= (
                        all_features["feature_description"]
                        .astype(str)
                        .str.contains(x, case=False, regex=False, na=False)
                    )

            features = all_features.loc[feature_mask]

        layers = []
        features_list = []
        feature_descriptions = []

        for row in features.itertuples(index=False):
            f = row.feature_id
            description = row.feature_description
            cr_start = float(row.cr_start_nm)
            cr_end = float(row.cr_end_nm)
            feature_start = float(row.feature_start_nm)
            feature_end = float(row.feature_end_nm)
            absorption_type = row.absorption_type

            if feature_start == feature_end:
                feature_start, feature_end = cr_start, cr_end

            if (cr_start >= self._obj.wl.min().item()) and (
                cr_end <= self._obj.wl.max().item()
            ):
                seg = self._obj.sel(wl=slice(cr_start, cr_end))

                if str(absorption_type).lower() == "peak":
                    seg["reflectance"] = -1.0 * seg["reflectance"]

                depth_pos = (
                    seg.spectral.remove_continuum()
                    .sel(wl=slice(feature_start, feature_end))
                    .spectral.fit_quadratic()
                )

                depth = depth_pos["absorption_depth"]
                pos = depth_pos["absorption_position"]

                da = xr.concat(
                    [depth, pos],
                    dim=xr.IndexVariable("absorption_metric", ["depth", "position"]),
                )
                layers.append(da)
                features_list.append(f)
                feature_descriptions.append(description)

        absorption_da = xr.concat(
            layers, dim=xr.IndexVariable("feature", features_list)
        )
        absorption_da = absorption_da.assign_coords(
            feature_description=("feature", feature_descriptions)
        )

        split = [desc.replace(" ", "").split(",") for desc in feature_descriptions]
        labels = sorted({lab for item in split for lab in item})
        coords = {lab: ("feature", [lab in item for item in split]) for lab in labels}

        ds = absorption_da.to_dataset(name="absorption")
        ds = ds.assign_coords(**coords)

        if "mask" in self._obj:
            ds["mask"] = self._obj["mask"].astype(bool)

        return ds
