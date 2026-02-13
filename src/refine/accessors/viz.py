import matplotlib.pyplot as plt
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

    def box_feature(self) -> Figure:
        """Produces plot of spectral feature within single corebox.

        Returns:
            Figure: Spectral feature within single corebox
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

        img = da.plot(figsize=(10, 10), robust=True)
        ax = img.axes
        cbar = img.colorbar
        cbar.set_label(cbar_label)
        ax.set_title(text)

        fig = ax.figure
        plt.close(fig)

        return fig

    def box_rgb(self, scale_factor: int) -> Figure:
        """Extracts bands that correspond to RGB wavelengths and produces RGB image.

        Args:
            scale_factor (int): Scaling factor for reflectance.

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

        img = (colors / scale_factor).plot.imshow(figsize=(10, 10))
        ax = img.axes

        text = "source: " + str(da.fname.values) + " \n"
        if "hole" in da.coords:
            text = text + "hole: " + str(da.hole.values) + " | "

        text = text + "box: " + str(da.box.values)

        ax.set_title(text)

        fig = ax.figure
        plt.close(fig)

        return fig
