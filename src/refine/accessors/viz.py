from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.figure import Figure


@xr.register_dataarray_accessor("viz")
class VizBox:
    """Visualization accessor for to produce plots from Xarray DataArrays that contain
    data from the single corebox.
    """

    def __init__(self, da: xr.DataArray) -> None:
        self._obj = da

    def _check_dims(self, req_dims: tuple) -> None:
        """Checks that DataArray dimensions match the required dimensions."""
        da = self._obj
        if set(da.dims) != set(req_dims):
            raise AttributeError(
                f"Visualizing corebox requires dims {req_dims}, got {tuple(da.dims)}."
            )

    def _get_aspect_ratio(self) -> float:
        """Determines the aspect ratio of image.

        Aspect ratio is the same as the ratio of the horizontal dimension (sample)
        to the vertical dimension (line).

        Returns:
            aspect (float): Aspect ratio of the image
        """
        da = self._obj
        aspect = len(da.sample) / len(da.line)

        return aspect

    def _get_image_height(self, rows_per_inch: int = 100) -> float:
        """Gets the image height in inches.

        Image height in inches is calculated by dividing the height (lines) by divisor.
        Default value for divisor is 100, which gives 1 inch for 100 height pixels.

        Args:
            rows_per_inc (int, optional): Divisor, which determines how many image rows (height)
            is presented by one inch. Defaults to 100.

        Returns:
            size (float): Image height in inches.
        """
        da = self._obj
        height = len(da.line) / rows_per_inch

        return height

    def _get_image_dimensions(
        self,
        height: Optional[float] = None,
        rows_per_inch: Optional[int] = None,
        aspect_ratio: Optional[float] = None,
    ) -> tuple[float, float]:
        """Computes image dimesions (height and aspect ratio).

        Height and aspect ratio are computed based on DataArray sample and line dimensions
        if they are not given.

        Args:
            height (Optional[float]): Image height in inches. Defaults to None.
            rows_per_inch (Optional[int]): How many vertical pixels are shown per inch. Defaults to None.
            aspect_ratio (Optional[float]): Aspect ratio of the image (width/height). Defaults to None.

        Returns:
            (height, aspect_ratio) tuple[float, float]: Tuple of height and aspect_ratio.
        """
        if height is None:
            if rows_per_inch is not None:
                height = self._get_image_height(rows_per_inch=rows_per_inch)
            else:
                height = self._get_image_height()

        if aspect_ratio is None:
            aspect_ratio = self._get_aspect_ratio()

        return height, aspect_ratio

    def box_feature(
        self,
        height: Optional[float] = None,
        aspect_ratio: Optional[float] = None,
        rows_per_inch: Optional[int] = None,
        yincrease: bool = False,
        robust_scale: bool = True,
    ) -> Figure:
        """Produces plot of spectral feature within single corebox.

        Image height can be controlled either with height or rows_per_inch.
        Image width is determined by multiplying height with aspect ratio.
        yincrease determines wheter image origin is in top left (yincrease = False)
        or in bottom left (yincrease = True). If robust_scale is True, colormap range is
        computed with 2nd and 98th percentiles instead of minimum and maximum values.

        Args:
            height (Optional[float]): Image height in inches. Defaults to None.
            aspect_ratio (Optional[float]): Aspect ratio of the image (width/height). Defaults to None.
            rows_per_inch (Optional[int]): How many vertical pixels are shown per inch. Defaults to None.
            yincrease (bool = False): Wheter image origin is in the top left or bottom left corner of the image. Defaults to False (top-left).
            robust_scale (bool = True): uses 2nd and 98th percentiles instead of min and max for colormap scaling.

        Returns:
            Figure: Spectral feature within a single corebox.
        """
        self._check_dims(req_dims=("line", "sample"))
        da = self._obj
        text = "source: " + str(da.fname.values) + " \n"
        if "hole" in da.coords:
            text = text + "hole: " + str(da.hole.values) + " | "

        text = text + "box: " + str(da.box.values) + " | "
        text = text + "feature: " + str(da.feature.values) + " | "
        text = text + "absorption " + str(da.absorption_metric.values)

        if str(da.absorption_metric.values) == "position":
            cbar_label = "Absorption position (nm)"
        else:
            cbar_label = "Absorption depth"

        height, aspect_ratio = self._get_image_dimensions(
            height=height, rows_per_inch=rows_per_inch, aspect_ratio=aspect_ratio
        )

        if robust_scale:
            img = da.plot(
                aspect=aspect_ratio,
                size=height,
                robust=True,
                yincrease=yincrease,
            )
        else:
            vmin = float(da.min())
            vmax = float(da.max())

            img = da.plot(
                aspect=aspect_ratio,
                size=height,
                vmin=vmin,
                vmax=vmax,
                yincrease=yincrease,
            )
        ax = img.axes
        cbar = img.colorbar
        cbar.set_label(cbar_label)
        ax.set_title(text)

        fig = ax.figure
        plt.close(fig)

        return fig

    def box_rgb(
        self,
        scale_factor: Optional[int] = None,
        height: Optional[float] = None,
        aspect_ratio: Optional[float] = None,
        rows_per_inch: Optional[int] = None,
        yincrease: bool = False,
    ) -> Figure:
        """Extracts bands that correspond to RGB wavelengths and produces RGB image.

        Extracts bands corresponding to RGB if they are available in the wavelenght range and
        produces RGB image. If scale_factor is not given, it is guessed from the datatype. With integer datatype
        scalefactor of 10000 is used, else scalefactor is 1.

        Args:
            scale_factor (int): Scaling factor for reflectance.
            height (Optional[float]): Image height in inches. Defaults to None.
            aspect_ratio (Optional[float]): Aspect ratio of the image (width/height). Defaults to None.
            rows_per_inch (Optional[int]): How many vertical pixels are shown per inch. Defaults to None.
            yincrease (bool = False): Wheter image origin is in the top left or bottom left corner of the image. Defaults to False (top left).

        Raises:
            ValueError: Raises error if DataArray doesn't contain wavelenghts for RGB.

        Returns:
            Figure: RGB imge of the single corebox.
        """
        self._check_dims(req_dims=("line", "sample", "wl"))
        da = self._obj
        colors = da.sel(wl=[650, 550, 450], method="nearest")
        ranges = {"R": (625, 750), "G": (500, 565), "B": (450, 485)}

        for value, color in zip(colors.wl, ["R", "G", "B"], strict=True):
            lo, hi = ranges[color]
            if not (lo <= value <= hi):
                raise ValueError(
                    f"{color} ({value}) was not in range for {color}: {lo}-{hi}"
                )

        height, aspect_ratio = self._get_image_dimensions(
            height=height, rows_per_inch=rows_per_inch, aspect_ratio=aspect_ratio
        )
        width = aspect_ratio * height

        if colors.dtype.kind in ("i", "u"):
            scale_factor = 10000
        else:
            scale_factor = 1

        rgb = (colors / scale_factor).values

        ny, nx, _ = rgb.shape
        x = np.arange(nx + 1)
        y = np.arange(ny + 1)

        fig, ax = plt.subplots(figsize=(width, height))

        plt.pcolormesh(x, y, rgb, shading="flat")
        if yincrease is False:
            plt.gca().invert_yaxis()

        text = "source: " + str(da.fname.values) + " \n"
        if "hole" in da.coords:
            text = text + "hole: " + str(da.hole.values) + " | "

        text = text + "box: " + str(da.box.values)

        ax.set_title(text)

        fig = ax.figure
        plt.close(fig)

        return fig
