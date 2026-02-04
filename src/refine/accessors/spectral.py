import numpy as np
import xarray as xr
from numba import njit


# 2D cross product of PQ and PR vectors
@njit
def orientation(p, q, r):
    val = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])
    return val


# Upper convex hull with monotone chain algorithm
@njit
def upper_convex_hull(points):
    # Initialize an array to hold the convex hull, with the same length as the number of points
    uhull = np.empty((len(points), 2), dtype=points.dtype)
    uhull_idx = 0

    for i in range(len(points)):
        pt = points[i]
        while (
            uhull_idx >= 2
            and orientation(uhull[uhull_idx - 2], uhull[uhull_idx - 1], pt) <= 0
        ):
            uhull_idx -= 1
        uhull[uhull_idx] = pt
        uhull_idx += 1

    # Return only the valid part of the array (up to uhull_idx)
    return uhull[:uhull_idx]


def continuum_removal(wl, reflectance, mask):
    if not mask:
        return np.full_like(reflectance, np.nan, dtype=float)

    points = np.column_stack([wl, reflectance])

    try:
        uhull = upper_convex_hull(points)
        interpol = np.interp(wl, uhull[:, 0], uhull[:, 1])
        result = reflectance / interpol
    except Exception:
        # Fallback in case hull fails
        result = np.full_like(reflectance, np.nan)

    return result


@njit
def compute_quadratic_terms(wavelengths, cr_reflectance):
    """
    Fit parabola through the three points around the minimum
    using direct-substitution formulas for a, b, c.
    """
    n = cr_reflectance.size
    idx = np.argmin(cr_reflectance)

    # require both neighbors
    if idx == 0 or idx == n - 1:
        return np.array([0.0, 0.0, 0.0], dtype=np.float64)

    # sample points
    lam_L = wavelengths[idx - 1]
    lam_C = wavelengths[idx]
    lam_R = wavelengths[idx + 1]

    refl_L = cr_reflectance[idx - 1]
    refl_C = cr_reflectance[idx]
    refl_R = cr_reflectance[idx + 1]

    # numerator and denominator for curvature term 'a'
    a_num = (refl_C - refl_L) * (lam_R - lam_L) - (refl_R - refl_L) * (lam_C - lam_L)
    a_den = (lam_C**2 - lam_L**2) * (lam_R - lam_L) - (lam_R**2 - lam_L**2) * (
        lam_C - lam_L
    )

    a = a_num / a_den

    # linear term 'b'
    b = ((refl_R - refl_L) - a * (lam_R**2 - lam_L**2)) / (lam_R - lam_L)

    # constant term 'c'
    c = refl_C - a * lam_C**2 - b * lam_C

    return np.array([a, b, c], dtype=np.float64)


@njit
def compute_vertex(quadratic_terms):
    try:
        a, b, c = quadratic_terms
        x_vertex = -b / (2 * a)
        y_vertex = 1 - (a * x_vertex**2 + b * x_vertex + c)
        result = np.array([x_vertex, y_vertex], dtype=np.float64)
    except Exception:
        result = np.array([np.nan, 0.0], dtype=np.float64)

    return result


def quadratic_fit(wl, reflectance, mask, min_depth=None, return_terms=False):
    # If the pixel is masked out, return NaNs immediately.
    if not mask:
        return np.full(3 if return_terms else 2, np.nan, dtype=float)

    # Compute quadratic coefficients (a, b, c) from the three-point fit.
    try:
        coefs = compute_quadratic_terms(wl, reflectance)
    except Exception:
        coefs = np.array([np.nan, np.nan, np.nan], dtype=np.float64)

    if return_terms:
        return coefs

    else:
        try:
            vertex = compute_vertex(coefs)
        except:
            vertex = np.array([np.nan, np.nan], dtype=np.float64)

    if min_depth is not None:
        depth_val = vertex[1]
        # reject if NaN or below threshold
        if np.isnan(depth_val) or depth_val < min_depth:
            vertex = np.array([np.nan, 0.0], dtype=float)

    return vertex


# ------------------Accessors-------------------------


@xr.register_dataset_accessor("spectral")
class Spectral:
    def __init__(self, xarray_obj):
        self._obj = xarray_obj

        if "mask" in xarray_obj:
            self.mask = xarray_obj["mask"]
        else:
            dims = [d for d in xarray_obj.dims if d != "wl"]
            coords = {d: xarray_obj.coords[d] for d in dims}
            shape = tuple(xarray_obj.sizes[d] for d in dims)
            arr = np.ones(shape, dtype=bool)
            self.mask = xr.DataArray(arr, dims=dims, coords=coords, name="mask")

    def remove_continuum(self):
        reflectance = self._obj["reflectance"]
        wl = self._obj["wl"]
        mask = self.mask
        result = xr.apply_ufunc(
            lambda wl, refl, m: continuum_removal(wl, refl, mask=m),
            wl,
            reflectance,
            mask,
            input_core_dims=[["wl"], ["wl"], []],
            output_core_dims=[["wl"]],
            dask_gufunc_kwargs={"output_sizes": {"wl": self._obj.sizes["wl"]}},
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
        )

        return xr.Dataset({"continuum_removed": result, "mask": mask})

    def fit_quadratic(
        self, signal="continuum_removed", min_depth=None, return_terms=False
    ):
        # Get the signal and wavelength from the dataset
        signal = self._obj[signal]
        wl = self._obj["wl"]
        mask = self.mask

        # Determine the output size:
        # 3 values when returning full polynomial terms, otherwise 2 (vertex position and depth)
        output_size = 3 if return_terms else 2

        result = xr.apply_ufunc(
            lambda wl, refl, m: quadratic_fit(
                wl, refl, mask=m, min_depth=min_depth, return_terms=return_terms
            ),
            wl,
            signal,
            mask,
            input_core_dims=[["wl"], ["wl"], []],
            output_core_dims=[["vertex"]],
            dask_gufunc_kwargs={"output_sizes": {"vertex": output_size}},
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
        )

        # Split the output DataArray into separate variables:
        if not return_terms:
            position = result.isel(vertex=0)
            depth = result.isel(vertex=1)
            ds = xr.Dataset(
                {
                    "absorption_position": position,
                    "absorption_depth": depth,
                    "mask": mask,
                }
            )
        else:
            ds = xr.Dataset(
                {
                    "a": result.isel(vertex=0),
                    "b": result.isel(vertex=1),
                    "c": result.isel(vertex=2),
                    "mask": mask,
                }
            )

        return ds

    def invert_signal(self, reflectance_scale_factor=10000):
        data_vars = {"reflectance": reflectance_scale_factor - self._obj.reflectance}

        if "mask" in self._obj:
            data_vars["mask"] = self._obj["mask"]

        return xr.Dataset(data_vars)
