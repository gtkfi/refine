from typing import TYPE_CHECKING, Literal

import numpy as np
import xarray as xr
from numba import njit
from numpy.typing import NDArray

if TYPE_CHECKING:
    prange = range
else:
    from numba import prange


@njit
def orientation(
    px: float, py: float, qx: float, qy: float, rx: float, ry: float
) -> float:
    """Compute 2D orientation (cross product sign) of three points.

    This function evaluates the signed area formed by the ordered triplet (P, Q, R).
    The sign indicates the turn direction when moving from P to Q to R.
    Positive values indicate a clockwise turn, negative values indicate
    a counterclockwise turn, and zero indicates collinearity.

    Args:
        px (float): X-coordinate of point P.
        py (float): Y-coordinate of point P.
        qx (float): X-coordinate of point Q.
        qy (float): Y-coordinate of point Q.
        rx (float): X-coordinate of point R.
        ry (float): Y-coordinate of point R.

    Returns:
        float: Signed orientation value. Sign encodes turn direction.
    """
    return (qy - py) * (rx - qx) - (qx - px) * (ry - qy)


@njit()
def unflatten_pixel_index(
    flat_idx: int, n_line: int, n_sample: int
) -> tuple[int, int, int]:
    """Convert a flattened pixel index into (box, line, sample) indices.

    This function reverses row-major (C-order) flattening of a 3D
    (box, line, sample) pixel grid. The flattened index is assumed
    to be constructed as:

        flat_idx = box * (n_line * n_sample)
                + line * n_sample
                + sample

    Args:
        flat_idx (int):
            Flattened pixel index.
        n_line (int):
            Number of lines (rows) per box.
        n_sample (int):
            Number of samples (columns) per line.

    Returns:
        tuple[int, int, int]:
            A tuple containing:
            - box_idx: Index of the box dimension.
            - line_idx: Index of the line (row) within the box.
            - sample_idx: Index of the sample (column) within the line.
    """

    box_idx = flat_idx // (n_line * n_sample)
    intra_box_idx = flat_idx % (n_line * n_sample)
    line_idx = intra_box_idx // n_sample
    sample_idx = intra_box_idx % n_sample
    return box_idx, line_idx, sample_idx


@njit
def build_convex_hull(
    wl: NDArray[np.float64],
    reflectance: NDArray[np.float64],
    is_upper: bool,
    hull_x: NDArray[np.float64],
    hull_y: NDArray[np.float64],
) -> int:
    """Construct the upper or lower convex hull of a spectral curve.

    This function builds a convex hull over a 2D curve defined by
    wavelength (`wl`) and reflectance values using Andrew's monotone
    chain (stack-based) algorithm. The hull is constructed incrementally
    by iterating over wavelengths in increasing order and discarding
    points that violate convexity.

    The resulting hull coordinates are written in-place into the
    preallocated arrays `hull_x` and `hull_y`.

    Args:
        wl (NDArray):
            1D array of wavelength values, assumed to be sorted in
            strictly increasing order.
        reflectance (NDArray):
            1D array of reflectance values corresponding to `wl`.
        is_upper (bool):
            If True, compute the upper convex hull.
            If False, compute the lower convex hull.
        hull_x (NDArray):
            Preallocated array to store the x-coordinates (wavelengths)
            of the hull points.
        hull_y (NDArray):
            Preallocated array to store the y-coordinates (reflectance)
            of the hull points.

    Returns:
        int:
            The number of points in the computed convex hull. Valid hull
            points occupy indices ``[0, return_value)`` in `hull_x` and
            `hull_y`.

    Notes:
        - `wl` must be strictly increasing; the algorithm assumes ordered input.
        - Hull coordinates are written in-place to `hull_x` and `hull_y`; only
          the first `return_value` entries are valid.
        - The caller must ensure that `hull_x` and `hull_y` have capacity at least
          equal to `len(wl)`.

    """

    stack_size = 0
    n_wl = wl.shape[0]

    for k in range(n_wl):
        px = wl[k]
        py = reflectance[k]

        while stack_size >= 2:
            area = orientation(
                hull_x[stack_size - 2],
                hull_y[stack_size - 2],
                hull_x[stack_size - 1],
                hull_y[stack_size - 1],
                px,
                py,
            )

            should_pop = (area <= 0.0) if is_upper else (area >= 0.0)

            if should_pop:
                stack_size -= 1
            else:
                break

        hull_x[stack_size] = px
        hull_y[stack_size] = py
        stack_size += 1

    return stack_size


@njit
def interpolate_continuum(
    wl: NDArray[np.float64],
    reflectance: NDArray[np.float64],
    hull_x: NDArray[np.float64],
    hull_y: NDArray[np.float64],
    hull_size: int,
    is_upper: bool,
    continuum_removed: NDArray[np.float64],
) -> None:
    """Interpolate a convex-hull continuum and remove it from reflectance.

    For each wavelength, this function linearly interpolates the continuum
    defined by a precomputed convex hull. Upper-hull removal divides reflectance
    by the continuum; lower-hull removal subtracts the continuum from reflectance.
    The result is written in-place to the provided output array.

    Args:
        wl (NDArray):
            1D array of wavelength values, sorted in increasing order.
        reflectance (NDArray):
            1D array of reflectance values corresponding to `wl`.
        hull_x (NDArray):
            1D array of hull x-coordinates (wavelengths).
        hull_y (NDArray):
            1D array of hull y-coordinates (reflectance values).
        hull_size (int):
            Number of valid hull points stored in `hull_x` and `hull_y`.
        is_upper (bool):
            If True, compute `reflectance / continuum` using the upper hull.
            If False, compute `reflectance - continuum` using the lower hull.
        continuum_removed (NDArray):
            Preallocated 1D array where the continuum-removed spectrum is written.

    Notes:
        - The hull coordinates must be ordered by increasing wavelength.
        - Continuum values are obtained by linear interpolation between
          neighboring hull points.
                - Upper-hull division returns NaN for non-positive continuum or reflectance.
                    Lower-hull subtraction accepts zero and negative values without division.
    """

    seg = 0
    n_wl = wl.shape[0]

    for k in range(n_wl):
        x = wl[k]

        while seg < hull_size - 2 and x > hull_x[seg + 1]:
            seg += 1

        dx = hull_x[seg + 1] - hull_x[seg]
        dy = hull_y[seg + 1] - hull_y[seg]
        continuum = hull_y[seg] + (x - hull_x[seg]) * (dy / dx)

        r = reflectance[k]

        if not is_upper:
            continuum_removed[k] = r - continuum
        elif continuum > 0.0 and r > 0.0:
            continuum_removed[k] = r / continuum
        else:
            continuum_removed[k] = np.nan


@njit(parallel=True, fastmath=True)
def remove_continuum_chunk(
    chunk_reflectance: NDArray[np.float64],
    chunk_mask: NDArray[np.bool_],
    wl_1d: NDArray[np.float64],
    has_mask: bool,
    is_upper: bool,
) -> NDArray:
    """Apply convex-hull-based continuum removal to a reflectance data chunk.

    This function performs continuum removal on a block (chunk) of reflectance
    data using a convex hull method. For each unmasked pixel spectrum in the
    input chunk, it constructs an upper or lower convex hull in
    (wavelength, reflectance) space and then interpolates the hull to compute
    a continuum-removed spectrum.

    The operation is performed independently for each pixel and is parallelized
    across pixels using Numba's ``prange``.

    Args:
        chunk_reflectance (NDArray):
            4D array of reflectance values with shape
            ``(n_box, n_line, n_sample, n_wl)``, where each pixel contains a
            1D reflectance spectrum over wavelength.
        chunk_mask (NDArray):
            3D mask array with shape ``(n_box, n_line, n_sample)``. Pixels with
            a value of zero are treated as invalid and their output spectra are
            filled with NaNs.
        wl_1d (NDArray):
            1D array of wavelength values corresponding to the last dimension
            of ``chunk_reflectance``. Values must be sorted in strictly
            increasing order.
        is_upper (bool):
            If True, apply upper-hull continuum removal
            (reflectance divided by continuum). If False, apply lower-hull
            continuum removal (reflectance minus continuum).

    Returns:
        NDArray:
            4D array of continuum-removed reflectance values with the same
            shape as ``chunk_reflectance``.

    Notes:
        - Each pixel spectrum is processed independently; there is no coupling
          between pixels.
        - Convex hull construction and continuum interpolation are performed
          using in-place, allocation-free helper functions.
        - The output array is newly allocated; masked pixels are filled with NaNs.
    """

    n_box, n_line, n_sample, n_wl = chunk_reflectance.shape
    chunk_continuum_removed = np.empty(
        (n_box, n_line, n_sample, n_wl), dtype=np.float64
    )

    n_pixels = n_box * n_line * n_sample

    for idx in prange(n_pixels):
        box, line, sample = unflatten_pixel_index(idx, n_line, n_sample)

        if has_mask and not chunk_mask[box, line, sample]:
            chunk_continuum_removed[box, line, sample, :] = np.nan
            continue

        pix_reflectance = chunk_reflectance[box, line, sample, :]
        pix_continuum_removed = chunk_continuum_removed[box, line, sample, :]

        hull_x = np.empty(n_wl, dtype=np.float64)
        hull_y = np.empty(n_wl, dtype=np.float64)

        hull_size = build_convex_hull(wl_1d, pix_reflectance, is_upper, hull_x, hull_y)

        interpolate_continuum(
            wl_1d,
            pix_reflectance,
            hull_x,
            hull_y,
            hull_size,
            is_upper,
            pix_continuum_removed,
        )

    return chunk_continuum_removed


@njit
def argmin_with_value(cr_spectrum: NDArray[np.float64]) -> tuple[int, np.float64]:
    """Return the index and value of the minimum in a continuum-removed spectrum.

    This function scans a 1D continuum-removed reflectance spectrum and
    identifies the location and value of its minimum.

    Args:
        cr_spectrum (NDArray[np.float64]):
            1D array of continuum-removed reflectance values.

    Returns:
        tuple[int, np.float64]:
            A tuple ``(min_idx, min_val)`` where:
            - ``min_idx`` is the index of the minimum value.
            - ``min_val`` is the minimum continuum-removed reflectance value.

    Notes:
        - The input array is assumed to contain at least one element.
        - No NaN handling is performed; behavior is undefined if NaNs are present.
    """

    n = cr_spectrum.size
    min_idx = 0
    min_val = cr_spectrum[0]

    for k in range(1, n):
        v = cr_spectrum[k]
        if v < min_val:
            min_val = v
            min_idx = k

    return min_idx, min_val


@njit
def quadratic_vertex(
    wl_1d: NDArray[np.float64], cr_spectrum: NDArray[np.float64], min_idx: int
) -> tuple[float, float, bool]:
    """Estimate an absorption minimum by three-point quadratic direct substitution.

    This function interpolates three consecutive continuum-removed reflectance
    samples with a quadratic, following Rodger et al. (2012), Section 2.2,
    Eqs. (3)-(9). The coefficients of ``q(wl) = a * wl**2 + b * wl + c``
    are solved by direct substitution, and the vertex is evaluated at
    ``x_v = -b / (2 * a)``.

    The fit is performed using the points at indices
    ``min_idx - 1``, ``min_idx``, and ``min_idx + 1``, centered on a
    previously identified minimum. Equal wavelength spacing is not required.

    Args:
        wl_1d (NDArray):
            1D array of wavelength values.
        cr_spectrum (NDArray):
            1D array of continuum removed spectral values corresponding to ``wl_1d``.
        min_idx (int):
            Index of a local minimum in ``cr_spectrum`` around which the
            quadratic fit is performed.

    Returns:
        tuple:
            A tuple ``(x_v, y_v, valid)`` where:
            - ``x_v`` (float): Wavelength of the estimated quadratic vertex.
            - ``y_v`` (float): Fitted continuum-removed reflectance at the vertex,
                            not absorption depth. The caller calculates depth as ``1 - y_v``
                            following Eq. (10) of Rodger et al. (2012).
            - ``valid`` (bool): True if a valid quadratic fit was obtained;
              False otherwise.

            If the fit is invalid, ``x_v`` is NaN, ``y_v`` is set to 0.0,
            and ``valid`` is False.

    Notes:
        - The function requires ``min_idx`` to be strictly interior
          (``0 < min_idx < len(cr_spectrum) - 1``).
        - The quadratic fit is rejected if ``abs(a_d) < 1e-15`` or
            ``a <= 0`` (zero curvature or a downward-opening parabola).
        - Differences of squared wavelengths are evaluated in factored form,
            using ``(x - y) * (x + y)`` rather than ``x**2 - y**2``.

        Implementation notation corresponding to the paper:
        - ``wl_l``, ``wl_c``, ``wl_r``: wavelengths ``lambda_{-1}``,
            ``lambda_0``, ``lambda_{+1}``, respectively.
        - ``r_l``, ``r_c``, ``r_r``: corresponding continuum-removed
            reflectances ``rho_{-1}``, ``rho_0``, ``rho_{+1}``.
        - ``wl_diff_cl`` and ``wl_diff_lr``: ``wl_c - wl_l`` and ``wl_l - wl_r``.
        - ``wl_sq_diff_cl`` and ``wl_sq_diff_rl``: ``wl_c**2 - wl_l**2``
            and ``wl_r**2 - wl_l**2``, evaluated in factored form.
        - ``a_n`` and ``a_d``: numerator and denominator of ``a``,
            following Eqs. (5)-(7).

        References:
                Rodger, A., Laukamp, C., Haest, M., and Cudahy, T. (2012).
                A simple quadratic method of absorption feature wavelength estimation
                in continuum removed spectra. Remote Sensing of Environment,
                118, 273-283.
    """

    n = cr_spectrum.size
    if min_idx == 0 or min_idx == n - 1:
        return np.nan, 0.0, False

    wl_l = wl_1d[min_idx - 1]
    wl_c = wl_1d[min_idx]
    wl_r = wl_1d[min_idx + 1]

    r_l = cr_spectrum[min_idx - 1]
    r_c = cr_spectrum[min_idx]
    r_r = cr_spectrum[min_idx + 1]

    wl_diff_cl = wl_c - wl_l
    wl_diff_lr = wl_l - wl_r
    wl_sq_diff_cl = wl_diff_cl * (wl_c + wl_l)
    wl_sq_diff_rl = (wl_r - wl_l) * (wl_r + wl_l)

    a_n = (r_c - r_l) * wl_diff_lr + (r_r - r_l) * wl_diff_cl
    a_d = wl_diff_lr * wl_sq_diff_cl + wl_diff_cl * wl_sq_diff_rl

    if abs(a_d) < 1e-15:
        return np.nan, 0.0, False

    a = a_n / a_d
    if a <= 0.0:
        return np.nan, 0.0, False

    b = ((r_c - r_l) - a * wl_sq_diff_cl) / wl_diff_cl
    c = r_l - a * wl_l * wl_l - b * wl_l

    x_v = -b / (2.0 * a)
    y_v = a * x_v * x_v + b * x_v + c

    return x_v, y_v, True


@njit(parallel=True, fastmath=True)
def quadratic_fit_chunk(
    chunk_cr_spectra: NDArray[np.float64],
    chunk_mask: NDArray[np.bool_],
    wl_1d: NDArray[np.float64],
    has_mask: bool,
    min_strength: float,
    is_peak: bool = False,
    non_detection_zero: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Refine absorption minima or reflection maxima in a chunk of spectra.

    This function processes a chunk of continuum-removed spectra and, for each
    unmasked pixel, estimates the position and depth of an absorption feature.
    The absorption minimum is first located by identifying the minimum value
    in the continuum-removed spectrum, after which a quadratic fit is applied
    to refine the wavelength and value of the minimum.

    The computation is performed independently for each pixel and is
    parallelized at the pixel level using Numba's ``prange``.

    Args:
        chunk_cr_spectra (NDArray[np.float64]):
            4D array of continuum-removed spectra with shape
            ``(n_box, n_line, n_sample, n_wl)``, where each pixel contains
            a 1D spectrum over wavelength.
        chunk_mask (NDArray):
            3D mask array with shape ``(n_box, n_line, n_sample)``.
            Pixels with a value of zero are treated as invalid and their
            output position and depth are set to NaN.
        wl_1d (NDArray):
            1D array of wavelength values corresponding to the spectral
            dimension of ``chunk_cr_spectra``.
        min_strength (float):
            Minimum allowed absorption depth or peak height. If set to a non-negative
            value, features with strength smaller than ``min_strength``
            are rejected. Negative values disable threshold filtering.
        is_peak (bool, default False):
            If True, fit maxima of lower-hull-subtracted reflectance and return
            their heights. Otherwise, fit minima of upper-hull-divided reflectance
            and return their depths relative to one.
        non_detection_zero (bool, default False):
            Return zero strength for rejected fits, including edge
            extrema and below-threshold fits. Their positions remain NaN.
            Masked pixels always have NaN strength and position.

    Returns:
        tuple[NDArray[np.float64], NDArray[np.float64]]:
            A tuple ``(chunk_position, chunk_depth)`` where:
            - ``chunk_position`` is a 3D array with shape
              ``(n_box, n_line, n_sample)`` containing the refined wavelength
              position of the absorption minimum for each pixel.
            - ``chunk_depth`` is a 3D array with the same shape containing
                            the corresponding absorption depth or peak height.

            Invalid pixels are filled with NaN values. Non-detection strength
            follows non_detection_zero; its position is always NaN.

    Notes:
        - Each pixel spectrum is processed independently; there is no
          interaction between pixels.
        - Quadratic fitting is performed using only three points around
          the local minimum.
                - Peak spectra are negated before fitting so the same minimum solver
                    and curvature checks apply. Peak height is the negated vertex value.
                - Failed fits and below-threshold fits follow the chosen
                    non-detection policy.
    """

    n_box, n_line, n_sample, n_wl = chunk_cr_spectra.shape

    chunk_position = np.empty((n_box, n_line, n_sample), dtype=np.float64)
    chunk_depth = np.empty((n_box, n_line, n_sample), dtype=np.float64)

    n_pixels = n_box * n_line * n_sample

    for idx in prange(n_pixels):
        box, line, sample = unflatten_pixel_index(idx, n_line, n_sample)

        if has_mask and not chunk_mask[box, line, sample]:
            chunk_position[box, line, sample] = np.nan
            chunk_depth[box, line, sample] = np.nan
            continue

        pix_cr_spectrum = chunk_cr_spectra[box, line, sample]

        if is_peak:
            pix_cr_spectrum = -pix_cr_spectrum

        min_idx, _ = argmin_with_value(pix_cr_spectrum)
        x_v, y_v, ok = quadratic_vertex(wl_1d, pix_cr_spectrum, min_idx)

        depth = -y_v if is_peak else 1.0 - y_v

        if not ok:
            chunk_position[box, line, sample] = np.nan
            chunk_depth[box, line, sample] = 0.0 if non_detection_zero else np.nan
            continue

        if min_strength >= 0.0 and depth < min_strength:
            chunk_position[box, line, sample] = np.nan
            chunk_depth[box, line, sample] = 0.0 if non_detection_zero else np.nan
            continue

        chunk_position[box, line, sample] = x_v
        chunk_depth[box, line, sample] = depth

    return chunk_position, chunk_depth


@xr.register_dataset_accessor("spectral")
class Spectral:
    def __init__(self, xarray_obj: xr.Dataset) -> None:
        self._obj = xarray_obj

    def remove_continuum(self, upper: bool = True) -> xr.Dataset:
        """Apply convex-hull-based continuum removal to reflectance spectra.

        This accessor applies continuum removal to hyperspectral reflectance data
        using a convex hull method. For each pixel spectrum, an upper or lower
        convex hull is constructed in wavelength-reflectance space and used to
        divide or subtract the continuum, producing a continuum-removed result.

        The computation is performed lazily and in parallel using chunk-wise execution via
        ``xarray.apply_ufunc`` and Numba-compiled kernels.

        Args:
            upper (bool, default True):
                If True, apply upper-hull continuum removal
                (reflectance divided by continuum). If False, apply lower-hull
                continuum removal (reflectance minus continuum), leaving peaks
                above a zero baseline in the input reflectance units.

        Returns:
            xr.Dataset:
                A new dataset containing:
                - ``continuum_removed``: Continuum-removed reflectance spectra with
                the same shape and coordinates as the input reflectance data.
                - ``mask``: The original mask, preserved unchanged.

        Notes:
            - The wavelength coordinate ``wl`` must be one-dimensional and sorted
            in strictly increasing order.
            - Masked pixels (where ``mask == False``) are propagated as NaNs in the
            output.
            - The output preserves the input dataset's coordinates and attributes.
                        - The ``continuum_removed`` variable records ``continuum_removal``
                            metadata so ``fit_quadratic()`` can distinguish peaks from troughs.
                        - Lower-hull removal uses subtraction, not the previous reciprocal
                            ratio. Peak heights and previous relative depths are not equivalent.
        """
        ds = self._obj
        reflectance = ds.reflectance.astype(np.float64)
        wl_1d = np.asarray(ds.wl.values, dtype=np.float64)

        has_mask = "mask" in ds.data_vars

        if has_mask:
            mask = ds["mask"]
        else:
            mask = xr.zeros_like(
                reflectance.isel(wl=0, drop=True),
                dtype=bool,
            )

        cr_spectra = xr.apply_ufunc(
            remove_continuum_chunk,
            reflectance,
            mask,
            wl_1d,
            has_mask,
            upper,
            input_core_dims=[
                ["wl"],
                [],
                ["wl"],
                [],
                [],
            ],
            output_core_dims=[["wl"]],
            vectorize=False,
            dask="parallelized",
            output_dtypes=[np.float64],
        )

        cr_spectra.attrs["continuum_removal"] = (
            "upper_hull_divide" if upper else "lower_hull_subtract"
        )
        data_vars = {"continuum_removed": cr_spectra}

        if has_mask:
            data_vars["mask"] = ds["mask"]

        return xr.Dataset(
            data_vars=data_vars,
            coords=ds.coords,
            attrs=ds.attrs,
        )

    def fit_quadratic(
        self,
        min_strength: float = -1.0,
        peak: bool | None = None,
        non_detection: Literal["nan", "zero"] = "nan",
    ) -> xr.Dataset:
        """Refine absorption troughs or reflection peaks using quadratic fitting.

        This accessor fits three samples around the deepest trough or highest
        peak in the supplied continuum-removed spectrum. If continuum-removed
        spectra are absent, upper-hull division is used for troughs and lower-hull
        subtraction for peaks.

        The computation is performed lazily and in parallel for Dask-backed
        datasets using chunk-wise execution via ``xarray.apply_ufunc`` and
        Numba-compiled kernels.

        Args:
            min_strength (float, default -1.0):
                Minimum allowed absorption depth or peak height. If non-negative,
                features with strength below this value are rejected. For peaks,
                the threshold is in input reflectance units, not relative depth.
                Negative values disable threshold filtering.
            peak (bool | None, default None):
                If True, fit a maximum of lower-hull-subtracted reflectance.
                If False, fit a minimum of upper-hull-divided reflectance.
                If None, infer from ``continuum_removed`` metadata, defaulting
                to troughs when metadata is absent. Use True for raw peak spectra
                or externally supplied lower-hull-subtracted spectra.
            non_detection: Strength for rejected fits: "nan" (default)
                or "zero". Includes edge extrema, flat spectra, failed
                fits, and below-threshold features. Position remains NaN.
                Masked pixels always have NaN strength and position.

        Returns:
            xr.Dataset:
                A dataset containing:
                - ``feature_position``: Refined wavelength position of the
                trough or peak for each pixel.
                - ``feature_strength``: Relative absorption depth for troughs,
                or fitted height above the lower hull in input reflectance units
                for peaks. Its ``strength_definition`` attribute records which
                definition applies.
                - ``mask``: The original mask, preserved unchanged.

        Notes:
            - Quadratic fitting is performed using three points around each
            identified extremum in the continuum-removed spectrum.
            - Rejected-fit strength follows non_detection. Masked
            pixels always have NaN position and strength.
            - The output preserves the input dataset's coordinates and
            attributes.
        """
        ds = self._obj
        if non_detection not in ("nan", "zero"):
            raise ValueError('non_detection must be "nan" or "zero"')

        if peak is None:
            peak = (
                "continuum_removed" in ds.data_vars
                and ds.continuum_removed.attrs.get("continuum_removal")
                == "lower_hull_subtract"
            )

        if "continuum_removed" not in ds.data_vars:
            ds = ds.spectral.remove_continuum(upper=not peak)

        wl_1d = np.asarray(ds.wl.values, dtype=np.float64)

        has_mask = "mask" in ds.data_vars

        if has_mask:
            mask = ds["mask"]
        else:
            mask = xr.zeros_like(
                ds.continuum_removed.isel(wl=0, drop=True),
                dtype=bool,
            )

        position, depth = xr.apply_ufunc(
            quadratic_fit_chunk,
            ds.continuum_removed,
            mask,
            wl_1d,
            has_mask,
            min_strength,
            peak,
            non_detection == "zero",
            input_core_dims=[
                ["wl"],
                [],
                ["wl"],
                [],
                [],
                [],
                [],
            ],
            output_core_dims=[
                [],
                [],
            ],
            vectorize=False,
            dask="parallelized",
            output_dtypes=[np.float64, np.float64],
        )

        depth.attrs["long_name"] = (
            "Peak height above lower hull" if peak else "Continuum-relative absorption depth"
        )
        depth.attrs["feature_type"] = "peak" if peak else "trough"
        depth.attrs["strength_definition"] = (
            "reflectance_height" if peak else "relative_depth"
        )
        depth.attrs["non_detection"] = non_detection
        position.attrs["long_name"] = "Spectral feature position"
        if "units" in ds.wl.attrs:
            position.attrs["units"] = ds.wl.attrs["units"]
        data_vars = {
            "feature_position": position,
            "feature_strength": depth,
        }
        if has_mask:
            data_vars["mask"] = ds["mask"]

        return xr.Dataset(
            data_vars=data_vars,
            coords=ds.coords,
            attrs=ds.attrs,
        )
