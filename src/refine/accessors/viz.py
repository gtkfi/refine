import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.figure import Figure
from numpy.typing import NDArray


def compute_depth(da: xr.DataArray) -> NDArray[np.float64]:
    """Processing logic for downhole plot.

    Computes depth value to be used as x-coordinate in downhole plot.
    If depth is not one of the DataArray coordinates, it is determined from the
    DataArray attributes. If depth information is not available in either place,
    ValueError is raised.

    Args:
        da (xr.DataArray): Contains data in flattened downhole form.

    Raises:
        ValueError: If depth information is not available.

    Returns:
        NDArray[np.float64]: x-coordinate values for the downhole plot.
    """
    hid = int(da.hole[0])

    depth_available = True

    if "depth" in da.coords:
        xcoord = da.depth.values
    else:
        if "hole_depth" in da.attrs.keys():
            if hid in da.attrs["hole_depths"].keys():
                start_depth, end_depth = da.attrs["hole_depths"][hid]
                xcoord = np.linspace(start_depth, end_depth, da.size)
            else:
                depth_available = False
        else:
            depth_available = False

    if not depth_available:
        raise ValueError("Depth information not available")

    return xcoord


@xr.register_dataarray_accessor("viz")
class VizBox:
    """Visualization accessor for to produce plots from Xarray DataArrays that contain
    data from the single corebox.
    """

    def __init__(self, da: xr.DataArray) -> None:
        self._obj = da

    def _check_dims(self, req_dims: tuple) -> None:
        """Checks that DataArray dimensions match the required dimensions.

        Args:
            req_dims (tuple): Required dimensions for the DataArray.

        Raises:
            AttributeError: If DataArray dimensions don't match the required dimensions.
        """
        da = self._obj
        if set(da.dims) != set(req_dims):
            raise AttributeError(
                f"Visualizing corebox requires dims {req_dims}, got {tuple(da.dims)}."
            )

    def _check_downhole(self) -> None:
        """Checks that data is in correct form for the downhole plot.

        Raises:
            AttributeError: Raises error if DataArray has not hole coordinate.
            AttributeError: Raises error if DataArray is not flattened, i.e., it doesn't have pix dimension.
            AttributeError: Raises error if DataArray contains multiple hole id's.
        """
        da = self._obj
        if "hole" not in da.coords:
            raise AttributeError(
                "Hole information is missing, hole coordinate is needed."
            )

        if set(da.dims) != set(("pix",)):
            raise AttributeError(
                f"Visualizing downhole plot requires dimensions to equal (pix), got {tuple(da.dims)}."
            )
        if np.any(da.hole != da.hole[0]):
            raise AttributeError("Multiple hole id's detected. Select only one hole.")

    def _get_aspect_ratio(self) -> float:
        """Determines the aspect ratio of image.

        Aspect ratio is the same as the ratio of the horizontal dimension (sample)
        to the vertical dimension (line).

        Returns:
            float: Aspect ratio of the image
        """
        da = self._obj
        aspect = len(da.sample) / len(da.line)

        return aspect

    def _get_image_height(self, rows_per_inch: int = 100) -> float:
        """Gets the image height in inches.

        Image height in inches is calculated by dividing the height (lines) by divisor.
        Default value for divisor is 100, which gives 1 inch for 100 height pixels.

        Args:
            rows_per_inch (int, optional): Divisor, which determines how many image rows (height)
            is presented by one inch. Defaults to 100.

        Returns:
            float: Image height in inches.
        """
        da = self._obj
        height = len(da.line) / rows_per_inch

        return height

    def _get_image_dimensions(
        self,
        height: float | None = None,
        rows_per_inch: int | None = None,
        aspect_ratio: float | None = None,
    ) -> tuple[float, float]:
        """Computes image dimesions (height and aspect ratio).

        If height and aspect ratio are not provided, they are calculated based on DataArray
        sample and line dimensions.

        Args:
            height (float | None, optional): Image height in inches. Defaults to None.
            rows_per_inch (int | None, optional): How many vertical pixels are shown per inch. Defaults to None.
            aspect_ratio (float | None, optional): Aspect ratio of the image (width/height). Defaults to None.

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
        height: float | None = None,
        aspect_ratio: float | None = None,
        rows_per_inch: int | None = None,
        yincrease: bool = False,
        robust_scale: bool = True,
    ) -> Figure:
        """Produces plot of spectral feature within single corebox.

        Image height can be controlled either with height or rows_per_inch.
        Image width is determined by multiplying height with aspect ratio.
        yincrease determines whether image origin is in top left (yincrease = False)
        or in bottom left (yincrease = True). If robust_scale is True, colormap range is
        computed with 2nd and 98th percentiles instead of minimum and maximum values.

        Args:
            height (float | None, optional): Image height in inches. Defaults to None.
            aspect_ratio (float | None, optional): Aspect ratio of the image (width/height). Defaults to None.
            rows_per_inch (int | None, optional): How many vertical pixels are shown per inch. Defaults to None.
            yincrease (bool, optional): Whether image origin is in the top left or bottom left corner of the image.
                                        Defaults to False (top-left).
            robust_scale (bool, optional): uses 2nd and 98th percentiles instead of min and max for colormap scaling.
                                           Defaults to True.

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
        scale_factor: int | None = None,
        height: float | None = None,
        aspect_ratio: float | None = None,
        rows_per_inch: int | None = None,
        yincrease: bool = False,
    ) -> Figure:
        """Extracts bands that correspond to RGB wavelengths and produces RGB image.

        Extracts bands corresponding to RGB if they are available in the wavelength range and
        produces RGB image. If scale_factor is not given, it is guessed from the datatype. With integer datatype
        a scale factor of 10000 is used, else scale factor is 1.

        Args:
            scale_factor (int | None, optional): Scaling factor for reflectance. Defaults to None.
            height (float | None, optional): Image height in inches. Defaults to None.
            aspect_ratio (float | None, optional): Aspect ratio of the image (width/height). Defaults to None.
            rows_per_inch (int | None, optional): How many vertical pixels are shown per inch. Defaults to None.
            yincrease (bool, optional): Whether image origin is in the top left or bottom left corner of the image.
                                        Defaults to False (top left).

        Raises:
            ValueError: If DataArray doesn't contain wavelengths for RGB.

        Returns:
            Figure: RGB image of the single corebox.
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

    def downhole(
        self,
        window: int | None = None,
        real_depths: bool = True,
        depth_unit: str = "m",
        print_fnames: bool = False,
        figsize: tuple = (12, 7),
    ) -> Figure:
        """Produces downhole plot form the DataArray.

        Produces downhole plot from the single drill hole, i.e. input DataArray needs to have
        data only from one drill hole. Smoothing can be applied by using rolling mean, in which
        window size is controlled with window argument. Real depth values can be plotted into
        x-axis if available. If real depths are not available corebox id is used as label in x-axis
        and corebox id locations indicate beginning of each corebox within downholeplot.

        Args:
            window (int | None, optional): Size of window used in rolling mean. Defaults to None.
            real_depths (bool, optional): Determines if real depth values are used. Defaults to True.
            depth_unit (str, optional): Unit of real depth values. Defaults to "m".
            print_fnames (bool, optional): If True, prints associated filenames below plot. Defaults to False.
            figsize (tuple, optional): Size of the plot. Defaults to (12, 7).

        Returns:
            Figure: Downhole plot of the single drill hole.
        """
        self._check_downhole()
        da = self._obj

        xcoord = np.arange(da.size)

        if real_depths:
            xcoord = compute_depth(da)

        title = "Hole: " + str(da.hole.values[0]) + "\n"
        for coord in da.coords:
            if "pix" not in da.coords[coord].dims:
                title = title + str(coord) + ": " + str(da[coord].values) + "\n"

        if window is not None:
            da = da.rolling(pix=window, min_periods=1, center=True).mean()
            title = title + "rolling mean with window of " + str(window) + " pixels"

        boxes = np.concatenate(([0], da.box.values))
        xtick_positions = np.nonzero(np.diff(boxes))[0]
        xtick_labels = da.box.values[xtick_positions]

        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111)
        ax.plot(xcoord, da.values)
        ax.set_title(title)
        ax.set_ylabel(str(da.name))

        if real_depths:
            ax.set_xlabel("Depth " + "(" + depth_unit + ")")
        else:
            ax.set_xticks(xtick_positions)
            ax.set_xticklabels(xtick_labels.astype("str"))
            ax.set_xlabel("Corebox")

        if print_fnames:
            boxes = np.concatenate(([0], da.box.values))
            fnames = [da.attrs["fname"][lab] for lab in xtick_labels]
            fnames = "files:\n" + "\n".join(fnames)
            ax.text(0.05, -0.1, fnames, va="top", transform=ax.transAxes)
        plt.close(fig)

        return fig
