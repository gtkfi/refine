from typing import Callable

import numpy as np
import xarray as xr

from refine.ml.kernels import local_mean_3x3_2d, local_var_3x3_2d, sobel_2d
from refine.ml.types import PIXEL_DIMS, FeatureName, FeatureTensors


class FeatureBuilder:
    """Construct per-pixel feature grids used for training and prediction."""

    def __init__(self, ds: xr.Dataset) -> None:
        """Initialize feature builder.

        Args:
            ds (xr.Dataset): Source dataset containing reflectance and coordinates.
        """
        self._ds = ds

    def normalize_features(
        self,
        features: list[FeatureName] | tuple[FeatureName, ...],
    ) -> tuple[FeatureName, ...]:
        """Validate and deduplicate feature names while preserving order.

        Args:
            features (list[FeatureName] | tuple[FeatureName, ...]): Requested feature names.

        Raises:
            ValueError: If no features are provided or any name is unsupported.

        Returns:
            tuple[FeatureName, ...]: Ordered set of valid feature names.
        """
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

    def spectral_tensor(self, reflectance: xr.DataArray) -> xr.DataArray:
        """Normalize reflectance to the canonical spectral tensor layout.

        Args:
            reflectance (xr.DataArray): Input reflectance data.

        Returns:
            xr.DataArray: Reflectance tensor with dimensions
                ``(box, line, sample, wl)``.
        """
        feature_dims = [dim for dim in reflectance.dims if dim not in PIXEL_DIMS]
        return reflectance.transpose(*PIXEL_DIMS, *feature_dims)

    def scalar_feature_tensor(
        self,
        reflectance: xr.DataArray,
        scalar_features: tuple[FeatureName, ...],
        cache: dict[str, xr.DataArray] | None = None,
    ) -> xr.DataArray:
        """Build scalar-feature tensor for requested feature names.

        Args:
            reflectance (xr.DataArray): Reflectance tensor.
            scalar_features (tuple[FeatureName, ...]): Enabled scalar feature names.

        Returns:
            xr.DataArray: Tensor with dimensions ``box``, ``line``, ``sample``,
                and ``scalar_feature``. If no scalar features are enabled, this
                returns a zero-width ``scalar_feature`` axis.
        """
        if cache is None:
            cache = {}

        if len(scalar_features) == 0:
            return (
                reflectance.isel(wl=slice(0, 0))
                .rename(wl="scalar_feature")
                .astype(np.float32)
                .transpose(*PIXEL_DIMS, "scalar_feature")
            )

        feature_blocks: list[xr.DataArray] = []
        for name in scalar_features:
            feature_grid = self.feature_dataarray(name, reflectance, cache=cache)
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

    def build_feature_tensors(
        self,
        reflectance: xr.DataArray,
        features: tuple[FeatureName, ...],
    ) -> FeatureTensors:
        """Build canonical spectral and scalar feature tensors.

        Args:
            reflectance (xr.DataArray): Reflectance data.
            features (tuple[FeatureName, ...]): Enabled feature set.

        Returns:
            FeatureTensors: Shared tensor representation for training and prediction.
        """
        spectral = self.spectral_tensor(reflectance)
        cache: dict[str, xr.DataArray] = {}
        scalar_feature_names = tuple(name for name in features if name != "spectral")
        self.require_box_only_spatial_chunking(spectral, tuple(scalar_feature_names))
        scalar = self.scalar_feature_tensor(
            spectral,
            scalar_feature_names,
            cache=cache,
        )
        return FeatureTensors(
            reflectance=spectral,
            scalar_features=scalar,
            include_spectral=("spectral" in features),
        )

    def require_box_only_spatial_chunking(
        self,
        reflectance: xr.DataArray,
        features: tuple[str, ...],
    ) -> None:
        """Ensure spatial features are applied with single line/sample chunks.

        Args:
            reflectance (xr.DataArray): Reflectance data to inspect for chunk layout.
            features (tuple[str, ...]): Feature names requested for computation.

        Raises:
            ValueError: If ``line`` or ``sample`` dimensions are split into multiple chunks
                while a spatial feature is requested.
        """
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

    def feature_dataarray(
        self,
        name: FeatureName,
        reflectance: xr.DataArray,
        cache: dict[str, xr.DataArray] | None = None,
    ) -> xr.DataArray:
        """Build a single feature grid as an ``xr.DataArray``.

        Args:
            name (FeatureName): Feature name to compute.
            reflectance (xr.DataArray): Reflectance data in pixel-first dimension order.

        Raises:
            ValueError: If the feature name is not supported.

        Returns:
            xr.DataArray: Feature grid aligned to pixel dimensions.
        """
        if cache is None:
            cache = {}

        cached = cache.get(name)
        if cached is not None:
            return cached

        if name in (
            "edge_distance",
            "sobel_h",
            "sobel_v",
            "sobel_magnitude",
            "local_mean_3x3",
            "local_var_3x3",
        ):
            self.require_box_only_spatial_chunking(reflectance, (name,))

        feature: xr.DataArray
        if name == "edge_distance":
            feature = self.edge_distance_grid(reflectance)
        elif name == "sobel_h":
            feature = self._sobel_h_grid_cached(reflectance, cache)
        elif name == "sobel_v":
            feature = self._sobel_v_grid_cached(reflectance, cache)
        elif name == "sobel_magnitude":
            sobel_h = self._sobel_h_grid_cached(reflectance, cache)
            sobel_v = self._sobel_v_grid_cached(reflectance, cache)
            feature = xr.apply_ufunc(np.hypot, sobel_h, sobel_v, dask="allowed").astype(np.float32)
        elif name == "local_mean_3x3":
            mean_grid = self._mean_reflectance_grid_cached(reflectance, cache)
            feature = self.local_mean_3x3_grid(mean_grid)
        elif name == "local_var_3x3":
            mean_grid = self._mean_reflectance_grid_cached(reflectance, cache)
            feature = self.local_var_3x3_grid(mean_grid)
        elif name == "mean_reflectance":
            feature = self._mean_reflectance_grid_cached(reflectance, cache)
        elif name == "spectral_std":
            feature = self.spectral_std_grid(reflectance)
        elif name == "global_slope":
            feature = self.global_slope_grid(reflectance)
        elif name == "deriv1_energy":
            feature = self.deriv1_energy_grid(reflectance)
        elif name == "deriv2_energy":
            feature = self.deriv2_energy_grid(reflectance)
        else:
            raise ValueError(f"Unsupported feature '{name}'.")

        cache[name] = feature
        return feature

    def _get_or_compute(
        self,
        key: str,
        cache: dict[str, xr.DataArray],
        builder: Callable[[], xr.DataArray],
    ) -> xr.DataArray:
        """Return cached feature or build and cache it.

        Args:
            key (str): Cache key.
            cache (dict[str, xr.DataArray]): Feature cache for current build.
            builder (Callable[[], xr.DataArray]): Zero-argument function returning
                a feature grid.

        Returns:
            xr.DataArray: Cached or newly built feature grid.
        """
        cached = cache.get(key)
        if cached is not None:
            return cached

        computed = builder()
        cache[key] = computed
        return computed

    def _mean_reflectance_grid_cached(
        self,
        reflectance: xr.DataArray,
        cache: dict[str, xr.DataArray],
    ) -> xr.DataArray:
        """Get cached mean-reflectance feature grid."""
        return self._get_or_compute(
            "mean_reflectance",
            cache,
            lambda: self.mean_reflectance_grid(reflectance),
        )

    def _sobel_h_grid_cached(
        self,
        reflectance: xr.DataArray,
        cache: dict[str, xr.DataArray],
    ) -> xr.DataArray:
        """Get cached horizontal Sobel feature grid."""
        return self._get_or_compute(
            "sobel_h",
            cache,
            lambda: self.sobel_from_mean_grid(
                self._mean_reflectance_grid_cached(reflectance, cache).transpose(*PIXEL_DIMS),
                axis=1,
            ),
        )

    def _sobel_v_grid_cached(
        self,
        reflectance: xr.DataArray,
        cache: dict[str, xr.DataArray],
    ) -> xr.DataArray:
        """Get cached vertical Sobel feature grid."""
        return self._get_or_compute(
            "sobel_v",
            cache,
            lambda: self.sobel_from_mean_grid(
                self._mean_reflectance_grid_cached(reflectance, cache).transpose(*PIXEL_DIMS),
                axis=0,
            ),
        )

    def edge_distance_grid(self, reflectance: xr.DataArray) -> xr.DataArray:
        """Compute edge-distance feature from line/sample coordinates.

        Args:
            reflectance (xr.DataArray): Reflectance data used for coordinates/chunking.

        Returns:
            xr.DataArray: Distance to nearest image edge per pixel.
        """
        line_values = np.asarray(reflectance.coords["line"].to_numpy(), dtype=np.int64)
        sample_values = np.asarray(reflectance.coords["sample"].to_numpy(), dtype=np.int64)
        full_lines = self._ds.sizes["line"]
        full_samples = self._ds.sizes["sample"]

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

    def mean_reflectance_grid(self, reflectance: xr.DataArray) -> xr.DataArray:
        """Compute mean reflectance over all non-pixel feature dimensions.

        Args:
            reflectance (xr.DataArray): Reflectance data.

        Returns:
            xr.DataArray: Mean reflectance per pixel.
        """
        feature_dims = [dim for dim in reflectance.dims if dim not in PIXEL_DIMS]
        if not feature_dims:
            return reflectance.astype(np.float32)
        return reflectance.mean(dim=feature_dims).astype(np.float32)

    def spectral_std_grid(self, reflectance: xr.DataArray) -> xr.DataArray:
        """Compute reflectance standard deviation over feature dimensions.

        Args:
            reflectance (xr.DataArray): Reflectance data.

        Returns:
            xr.DataArray: Standard deviation per pixel.
        """
        feature_dims = [dim for dim in reflectance.dims if dim not in PIXEL_DIMS]
        if not feature_dims:
            return xr.zeros_like(reflectance, dtype=np.float32)
        return reflectance.std(dim=feature_dims).astype(np.float32)

    def global_slope_grid(self, reflectance: xr.DataArray) -> xr.DataArray:
        """Compute slope of reflectance versus wavelength per pixel.

        Args:
            reflectance (xr.DataArray): Reflectance with ``wl`` dimension.

        Raises:
            ValueError: If wavelength dimension is missing.

        Returns:
            xr.DataArray: Least-squares slope estimate per pixel.
        """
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

    def deriv1_energy_grid(self, reflectance: xr.DataArray) -> xr.DataArray:
        """Compute first-derivative absolute mean energy along wavelength.

        Args:
            reflectance (xr.DataArray): Reflectance with ``wl`` dimension.

        Raises:
            ValueError: If wavelength dimension is missing.

        Returns:
            xr.DataArray: First-derivative energy per pixel.
        """
        if "wl" not in reflectance.dims:
            raise ValueError("deriv1_energy feature requires reflectance with 'wl' dimension.")

        if reflectance.sizes["wl"] < 2:
            return xr.zeros_like(reflectance.isel(wl=0, drop=True), dtype=np.float32)

        deriv1 = reflectance.diff(dim="wl")
        return abs(deriv1).mean(dim="wl").astype(np.float32)

    def deriv2_energy_grid(self, reflectance: xr.DataArray) -> xr.DataArray:
        """Compute second-derivative absolute mean energy along wavelength.

        Args:
            reflectance (xr.DataArray): Reflectance with ``wl`` dimension.

        Raises:
            ValueError: If wavelength dimension is missing.

        Returns:
            xr.DataArray: Second-derivative energy per pixel.
        """
        if "wl" not in reflectance.dims:
            raise ValueError("deriv2_energy feature requires reflectance with 'wl' dimension.")

        if reflectance.sizes["wl"] < 3:
            return xr.zeros_like(reflectance.isel(wl=0, drop=True), dtype=np.float32)

        deriv1 = reflectance.diff(dim="wl")
        deriv2 = deriv1.diff(dim="wl")
        return abs(deriv2).mean(dim="wl").astype(np.float32)

    def local_mean_3x3_grid(self, mean_grid: xr.DataArray) -> xr.DataArray:
        """Compute local 3x3 mean over a mean-reflectance image.

        Args:
            mean_grid (xr.DataArray): Mean reflectance grid.

        Returns:
            xr.DataArray: Local mean feature grid.
        """
        mean_grid = mean_grid.transpose(*PIXEL_DIMS)
        self.require_box_only_spatial_chunking(mean_grid, ("local_mean_3x3",))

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

    def local_var_3x3_grid(self, mean_grid: xr.DataArray) -> xr.DataArray:
        """Compute local 3x3 variance over a mean-reflectance image.

        Args:
            mean_grid (xr.DataArray): Mean reflectance grid.

        Returns:
            xr.DataArray: Local variance feature grid.
        """
        mean_grid = mean_grid.transpose(*PIXEL_DIMS)
        self.require_box_only_spatial_chunking(mean_grid, ("local_var_3x3",))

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

    def sobel_from_mean_grid(self, mean_grid: xr.DataArray, axis: int) -> xr.DataArray:
        """Apply Sobel filter on a 2D mean-reflectance grid.

        Args:
            mean_grid (xr.DataArray): Mean-reflectance grid with ``line`` and ``sample``.
            axis (int): Sobel axis selector (0 vertical, 1 horizontal).

        Returns:
            xr.DataArray: Sobel response grid.
        """
        self.require_box_only_spatial_chunking(mean_grid, ("sobel_h", "sobel_v"))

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
