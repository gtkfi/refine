from collections.abc import Mapping
from typing import Literal, cast

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.colors import Normalize, to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from numpy.typing import ArrayLike

from refine.accessors.downhole import compute_depth
from refine.accessors.write import _prepare_feature_tiff
from refine.holes import hole_display_name


def _rgb_channels(reflectance: xr.DataArray) -> xr.DataArray:
    colors = reflectance.sel(wl=[650, 550, 450], method="nearest")
    ranges = {"R": (625, 750), "G": (500, 565), "B": (450, 485)}
    for value, color in zip(colors.wl.values, ranges, strict=True):
        lower, upper = ranges[color]
        if not lower <= value <= upper:
            raise ValueError(
                f"{color} ({value}) was not in range for {color}: {lower}-{upper}"
            )
    return colors


@xr.register_dataset_accessor("viz")
class VizDataset:
    """Plots combining spatial variables from a single core box."""

    def __init__(self, ds: xr.Dataset) -> None:
        self._obj = ds

    def box_rgb(
        self,
        scale_factor: int | None = None,
        height: float | None = None,
        aspect_ratio: float | None = None,
        rows_per_inch: int | None = None,
        yincrease: bool = False,
        original_orientation: bool = False,
        clean: bool = False,
        horizontal: bool = False,
    ) -> Figure:
        """Plot the selected box's reflectance using the DataArray RGB method.

        Accepts the same arguments as DataArray.viz.box_rgb, including sizing,
        horizontal display, and source-orientation restoration. Dataset attrs
        supply metadata, with reflectance attrs taking precedence. Inputs are
        not modified.

        Returns:
            Closed Matplotlib Figure.

        Raises:
            KeyError: If reflectance is absent.
            ValueError: If reflectance does not have exactly line, sample, and
                wl dimensions, or visible RGB bands are unavailable.
        """
        ds = self._obj
        reflectance = ds["reflectance"]
        if set(reflectance.dims) != {"line", "sample", "wl"}:
            raise ValueError(
                "Reflectance must have dimensions (line, sample, wl); select a single box."
            )
        reflectance = reflectance.assign_attrs({**ds.attrs, **reflectance.attrs})
        return reflectance.viz.box_rgb(
            scale_factor=scale_factor,
            height=height,
            aspect_ratio=aspect_ratio,
            rows_per_inch=rows_per_inch,
            yincrease=yincrease,
            original_orientation=original_orientation,
            clean=clean,
            horizontal=horizontal,
        )

    def box_overlay(
        self,
        variable: str,
        background: Literal["auto", "rgb", "mean", "mask"] | None = "auto",
        color: str = "cyan",
        colors: Mapping[int, str] | None = None,
        class_names: Mapping[int, str] | bool | None = None,
        ignore_labels: tuple[int, ...] = (0,),
        linewidth: float = 1.0,
        height: float | None = None,
        aspect_ratio: float | None = None,
        rows_per_inch: int | None = None,
        yincrease: bool = False,
        fill: bool = False,
        alpha: float = 1.0,
        horizontal: bool = False,
        original_orientation: bool = False,
        clean: bool = False,
        *,
        background_alpha: float = 1.0,
        mode: Literal["auto", "categorical", "continuous"] = "auto",
        cmap: str = "viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        robust_scale: bool = True,
        colorbar: bool | None = None,
        colorbar_label: str | None = None,
        title: str | None = None,
    ) -> Figure:
        """Plot labels or continuous values, optionally over a core-box background.

        Args:
            variable: Dataset variable with dimensions (line, sample). Select a
                single box before calling. In auto mode, boolean data outlines
                True regions, integers outline classes, and floats show a
                continuous color map. No foreground mask is applied automatically.
            background: "auto" uses RGB when visible bands are available and
                otherwise mean reflectance. "rgb" requires visible bands.
                "mean" uses finite-band means with a 2nd--98th percentile stretch.
                "mask" shades False pixels of the boolean Dataset variable
                "mask" gray and leaves True (core) pixels transparent.
                None draws no background. Only auto/rgb/mean require reflectance.
            color: Boundary color for boolean masks.
            colors: Optional integer class ID to Matplotlib color mapping.
                Unspecified IDs use a stable, ID-based tab20 color.
            class_names: True reads names from Dataset attrs["roi_classes"].
                A mapping supplies explicit integer class ID to legend labels.
                None or False uses numeric IDs. Missing names use numeric IDs.
            ignore_labels: Integer classes omitted from outlines and legend.
                Defaults to (0,). Does not affect boolean masks.
            linewidth: Boundary width in points, greater than zero.
            height: Figure height in inches.
            aspect_ratio: Figure width divided by height.
            rows_per_inch: Image rows per inch when height is not supplied.
            yincrease: If False, place the first image row at the top.
            fill: Fill outlined regions with their boundary colors. Defaults to False.
            alpha: Categorical fill or continuous-layer opacity between 0 and 1,
                inclusive. Defaults to 1. Does not change outline opacity.
                Use 1 for an opaque continuous map.
            horizontal: Rotate portrait images 90 degrees counterclockwise for
                display, moving top-right to top-left. Landscape and square
                images are unchanged. Defaults to False. Sizing uses the
                displayed dimensions; height and aspect_ratio still override it.
            original_orientation: Undo recorded core flips and transposition to
                show the image in its input-file orientation. Does not restore
                cropped pixels or pad to the original image size. Applied to
                both reflectance and labels before any horizontal display
                rotation. Data without recorded core orientation is unchanged.
                Defaults to False.
            clean: Hide legends, titles, axis labels, ticks, and axis frames.
                Leaves image data, colors, sizing, and orientation unchanged.
                Also hides the default colorbar. Defaults to False.
            background_alpha: Background opacity between 0 and 1, inclusive.
                Defaults to 1. Does not affect foreground opacity or make
                transparent core pixels in a mask background visible.
                Has no visual effect with background=None.
            mode: "auto" chooses rendering by dtype. "continuous" also accepts
                integer measurements; "categorical" requires booleans or integers.
            cmap: Continuous-layer Matplotlib colormap name.
            vmin: Lower continuous color limit. None uses the data-derived limit.
            vmax: Upper continuous color limit. Must exceed vmin when both given.
            robust_scale: Use finite 2nd--98th percentiles for continuous limits
                instead of minimum and maximum. Defaults to True.
            colorbar: Show a continuous-layer colorbar. None follows clean;
                True allows a colorbar even with clean=True. Not used for labels.
            colorbar_label: Colorbar text; None uses the variable's long_name
                (or name), followed by units when available.
            title: Override the generated title; an empty string hides it.
                Ignored with clean=True.

        Returns:
            Closed Matplotlib Figure, consistent with the DataArray viz methods.

        Raises:
            ValueError: For invalid dimensions, background, or plot sizing,
                or missing or invalid metadata required to restore orientation.
            TypeError: For unsupported layer dtypes or a non-boolean mask background.
            KeyError: If a selected variable or required background is absent.

        Notes:
            No mask is applied to the background and inputs are not modified.
            Reflectance already removed by masking cannot be recovered. Axes
            show pixel positions, as in box_rgb. Integer RGB reflectance is
            divided by 10000; floating-point RGB reflectance is used directly.
        """
        ds = self._obj
        labels = ds[variable]
        if set(labels.dims) != {"line", "sample"}:
            raise ValueError(
                "Overlay must have dimensions (line, sample); select a single box."
            )
        if mode not in ("auto", "categorical", "continuous"):
            raise ValueError("mode must be 'auto', 'categorical', or 'continuous'.")
        continuous = mode == "continuous" or (
            mode == "auto" and labels.dtype.kind == "f"
        )
        if continuous:
            if labels.dtype.kind not in ("i", "u", "f"):
                raise TypeError("Continuous overlays must have integer or float dtype.")
        elif labels.dtype.kind not in ("b", "i", "u"):
            raise TypeError("Overlay labels must have boolean or integer dtype.")
        if class_names is True:
            legend_names = {
                str(class_id): name
                for class_id, name in ds.attrs.get("roi_classes", {}).items()
            }
        elif class_names is None or class_names is False:
            legend_names = {}
        else:
            legend_names = {
                str(class_id): name for class_id, name in class_names.items()
            }
        if background not in (None, "auto", "rgb", "mean", "mask"):
            raise ValueError(
                "background must be None, 'auto', 'rgb', 'mean', or 'mask'."
            )
        if not np.isfinite(linewidth) or linewidth <= 0:
            raise ValueError("linewidth must be greater than zero and finite.")
        for name, opacity in (("alpha", alpha), ("background_alpha", background_alpha)):
            if not np.isfinite(opacity) or not 0 <= opacity <= 1:
                raise ValueError(f"{name} must be finite and between 0 and 1.")
        for name, value in (
            ("height", height),
            ("aspect_ratio", aspect_ratio),
            ("rows_per_inch", rows_per_inch),
        ):
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be greater than zero and finite.")

        for name, value in (("vmin", vmin), ("vmax", vmax)):
            if value is not None and not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if vmin is not None and vmax is not None and vmax <= vmin:
            raise ValueError("vmax must be greater than vmin.")

        backdrop = None
        if background is not None:
            backdrop = ds["mask" if background == "mask" else "reflectance"]
            required_dims = (
                {"line", "sample"} if background == "mask" else {"line", "sample", "wl"}
            )
            if set(backdrop.dims) != required_dims:
                raise ValueError(
                    f"Background must have dimensions {sorted(required_dims)}; "
                    "select a single box."
                )
            if background == "mask" and backdrop.dtype.kind != "b":
                raise TypeError("Mask background must have boolean dtype.")
        if original_orientation:
            labels = _prepare_feature_tiff(
                labels.assign_attrs({**ds.attrs, **labels.attrs}), True, False
            )
            if backdrop is not None:
                backdrop = _prepare_feature_tiff(
                    backdrop.assign_attrs({**ds.attrs, **backdrop.attrs}), True, False
                )
        if backdrop is not None:
            xr.align(backdrop, labels, join="exact", copy=False)
        label_values = labels.transpose("line", "sample").values
        image = None
        background_cmap = None
        background_vmin = background_vmax = None
        if backdrop is not None:
            if background == "mask":
                mask = backdrop.transpose("line", "sample").values
                image = np.zeros((*mask.shape, 4))
                image[~mask] = to_rgba("gray")
            else:
                reflectance = backdrop.transpose("line", "sample", "wl")
                rgb = None
                if background != "mean":
                    try:
                        rgb = _rgb_channels(reflectance)
                    except ValueError:
                        if background == "rgb":
                            raise
                if rgb is None:
                    image = (
                        reflectance.where(np.isfinite(reflectance)).mean("wl").values
                    )
                    finite = image[np.isfinite(image)]
                    limits = np.percentile(finite, [2, 98]) if finite.size else (0, 1)
                    background_cmap = "gray"
                    background_vmin, background_vmax = (
                        float(limits[0]),
                        float(limits[1]),
                    )
                else:
                    scale = 10000 if rgb.dtype.kind in ("i", "u") else 1
                    image = np.clip(rgb.values / scale, 0, 1)
                    image = np.where(np.isfinite(image), image, 0)

        rotated = horizontal and label_values.shape[0] > label_values.shape[1]
        if rotated:
            turns = -1 if yincrease else 1
            if image is not None:
                image = np.rot90(image, k=turns, axes=(0, 1))
            label_values = np.rot90(label_values, k=turns)
        rows, columns = map(int, label_values.shape)
        if height is None:
            height = rows / (rows_per_inch if rows_per_inch is not None else 100)
        if aspect_ratio is None:
            aspect_ratio = columns / rows
        if continuous:
            finite = label_values[np.isfinite(label_values)]
            if not finite.size:
                raise ValueError("No finite overlay values to plot.")
            limits = (
                np.percentile(finite, [2, 98])
                if robust_scale
                else (finite.min(), finite.max())
            )
            lower = float(limits[0]) if vmin is None else vmin
            upper = float(limits[1]) if vmax is None else vmax
            if upper < lower:
                raise ValueError("vmax must not be less than vmin after scaling.")
            if upper == lower:
                if vmin is not None:
                    upper = lower + 0.5
                elif vmax is not None:
                    lower = upper - 0.5
                else:
                    lower, upper = lower - 0.5, upper + 0.5

        fig, ax = plt.subplots(figsize=(height * aspect_ratio, height))
        plt.close(fig)
        if image is not None:
            ax.imshow(
                image,
                origin="lower",
                extent=(0, columns, 0, rows),
                interpolation="nearest",
                aspect="auto",
                cmap=background_cmap,
                vmin=background_vmin,
                vmax=background_vmax,
                alpha=background_alpha,
            )
        if continuous:
            scalar = ax.imshow(
                np.ma.masked_invalid(label_values),
                origin="lower",
                extent=(0, columns, 0, rows),
                interpolation="nearest",
                aspect="auto",
                cmap=cmap,
                vmin=lower,
                vmax=upper,
                alpha=alpha,
                zorder=1,
            )
            ax.set_box_aspect(1 / aspect_ratio)
            show_colorbar = not clean if colorbar is None else colorbar
            if show_colorbar:
                label = colorbar_label
                if label is None:
                    label = str(labels.attrs.get("long_name", variable))
                    if labels.attrs.get("units"):
                        label += f" ({labels.attrs['units']})"
                fig.colorbar(
                    plt.cm.ScalarMappable(norm=scalar.norm, cmap=scalar.cmap),
                    ax=ax,
                    label=label,
                )
        boolean = labels.dtype.kind == "b"
        class_ids = (
            []
            if continuous
            else (
                [True]
                if boolean
                else [
                    int(class_id)
                    for class_id in np.unique(label_values)
                    if class_id not in ignore_labels
                ]
            )
        )
        handles: list[Patch | Line2D] = []
        palette = plt.get_cmap("tab20")
        fill_image = np.zeros((rows, columns, 4)) if fill and not continuous else None
        for class_id in class_ids:
            region = label_values == class_id
            if not np.any(region):
                continue
            boundary_color = (
                color
                if boolean
                else (colors or {}).get(class_id, palette(class_id % palette.N))
            )
            if fill_image is not None:
                fill_image[region] = to_rgba(boundary_color, alpha=alpha)
            ax.contour(
                np.arange(columns + 2) - 0.5,
                np.arange(rows + 2) - 0.5,
                np.pad(region, 1, constant_values=False),
                levels=[0.5],
                colors=[boundary_color],
                linewidths=linewidth,
            )
            if not boolean and not clean:
                legend_label = legend_names.get(str(class_id), str(class_id))
                if fill:
                    handles.append(
                        Patch(
                            facecolor=to_rgba(boundary_color, alpha=alpha),
                            edgecolor=boundary_color,
                            linewidth=linewidth,
                            label=legend_label,
                        )
                    )
                else:
                    handles.append(
                        Line2D(
                            [],
                            [],
                            color=boundary_color,
                            linewidth=linewidth,
                            label=legend_label,
                        )
                    )
        if fill_image is not None:
            ax.imshow(
                fill_image,
                origin="lower",
                extent=(0, columns, 0, rows),
                interpolation="nearest",
                aspect="auto",
                zorder=1,
            )
        if handles:
            ax.legend(
                handles=handles, title=variable, loc="upper left", bbox_to_anchor=(1, 1)
            )
        ax.set_xlim(0, columns)
        ax.set_ylim((0, rows) if yincrease else (rows, 0))
        if clean:
            ax.set_axis_off()
        else:
            ax.set_xlabel("line" if rotated else "sample")
            ax.set_ylabel("sample" if rotated else "line")
            title_lines = []
            if "fname" in ds.coords:
                title_lines.append(f"source: {ds.fname.item()}")
            details = []
            if "hole" in ds.coords:
                details.append(f"hole: {hole_display_name(ds.hole.values, ds.attrs)}")
            if "box" in ds.coords:
                details.append(f"box: {ds.box.item()}")
            details.append(variable)
            title_lines.append(" | ".join(details))
            ax.set_title("\n".join(title_lines) if title is None else title)
        return fig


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

    def feature_hist(
        self,
        bins: int | ArrayLike = 50,
        cmap: str = "viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        band_positions: ArrayLike | None = None,
        xlim: tuple[float, float] | None = None,
        figsize: tuple[float, float] = (7, 3.5),
    ) -> Figure:
        """Plot position counts colored by mean strength for one feature.

        Select one feature, retaining both 'position' and 'strength' metrics.
        All remaining dimensions are pooled, without applying an extra mask.
        Missing or invalid positions are excluded. Missing or invalid strengths
        are excluded from means, but not position counts. Bins without strength
        values are light gray. Selected data are computed into memory once.

        Args:
            bins: Positive bin count or finite, strictly increasing bin edges.
            cmap: Matplotlib colormap name.
            vmin: Lower mean-strength color limit; None uses the minimum.
            vmax: Upper mean-strength color limit; None uses the maximum.
            band_positions: Optional wavelengths for dashed vertical markers.
            xlim: Display limits only; does not change binning or statistics.
            figsize: Figure width and height in inches.

        Returns:
            Closed Matplotlib Figure, consistent with the other viz methods.

        Raises:
            ValueError: For missing metrics, multiple features, no valid
                positions, invalid bins, or invalid color or display limits.

        Notes:
            With no valid mean strengths, automatic color limits use (0, 1).
            Equal color limits are expanded by 0.5 on either side.
        """
        da = self._obj
        if "feature" in da.dims:
            if da.sizes["feature"] != 1:
                raise ValueError("Select a single feature before plotting.")
            da = da.isel(feature=0, drop=True)
        if "metric" not in da.dims or not {"position", "strength"}.issubset(
            da.coords["metric"].values
        ):
            raise ValueError("Retain both 'position' and 'strength' metrics.")
        for name, value in (("vmin", vmin), ("vmax", vmax)):
            if value is not None and not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if xlim is not None and (not np.all(np.isfinite(xlim)) or xlim[1] <= xlim[0]):
            raise ValueError("xlim must contain finite, increasing limits.")

        data = da.sel(metric=["position", "strength"]).compute()
        positions = data.sel(metric="position", drop=True).values.ravel()
        strengths = data.sel(metric="strength", drop=True).values.ravel()
        valid_positions = np.isfinite(positions)
        if not valid_positions.any():
            raise ValueError("No valid feature positions to plot.")
        edges = np.histogram_bin_edges(positions[valid_positions], bins=bins)
        if not np.all(np.isfinite(edges)) or not np.all(np.diff(edges) > 0):
            raise ValueError("Bin edges must be finite and strictly increasing.")
        counts, _ = np.histogram(positions[valid_positions], bins=edges)
        valid_pairs = valid_positions & np.isfinite(strengths)
        strength_counts, _ = np.histogram(positions[valid_pairs], bins=edges)
        strength_sums, _ = np.histogram(
            positions[valid_pairs], bins=edges, weights=strengths[valid_pairs]
        )
        means = np.divide(
            strength_sums,
            strength_counts,
            out=np.full(counts.shape, np.nan),
            where=strength_counts > 0,
        )
        valid_means = means[np.isfinite(means)]
        lower = float(valid_means.min()) if valid_means.size else 0.0
        upper = float(valid_means.max()) if valid_means.size else 1.0
        lower = lower if vmin is None else vmin
        upper = upper if vmax is None else vmax
        if upper < lower:
            raise ValueError("vmax must not be less than vmin.")
        if upper == lower:
            lower, upper = lower - 0.5, upper + 0.5
        norm = Normalize(vmin=lower, vmax=upper)
        colormap = plt.get_cmap(cmap)
        colors = [
            colormap(norm(mean)) if np.isfinite(mean) else to_rgba("lightgray")
            for mean in means
        ]
        fig, ax = plt.subplots(figsize=figsize)
        ax.bar(
            edges[:-1],
            counts,
            width=np.diff(edges),
            align="edge",
            color=colors,
            edgecolor="white",
            linewidth=0.5,
        )
        fig.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=colormap),
            ax=ax,
            label="Mean strength",
        )
        ax.set(xlabel="Feature position (nm)", ylabel="Pixel count")
        if xlim is not None:
            ax.set_xlim(xlim)
        limits = ax.get_xlim()
        if band_positions is not None:
            for wavelength in np.asarray(band_positions).ravel():
                if np.isfinite(wavelength) and limits[0] <= wavelength <= limits[1]:
                    ax.axvline(
                        wavelength,
                        color="gray",
                        linestyle="--",
                        linewidth=1.2,
                        alpha=1,
                    )
        ax.set_xlim(limits)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        plt.close(fig)
        return fig

    def box_feature(
        self,
        height: float | None = None,
        aspect_ratio: float | None = None,
        rows_per_inch: int | None = None,
        yincrease: bool = False,
        robust_scale: bool = True,
        ymin: float | None = None,
        ymax: float | None = None,
        original_orientation: bool = False,
        clean: bool = False,
        horizontal: bool = False,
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
            ymin (float | None, optional): Lower color-scale limit, not a spatial y-axis limit.
                                           None uses the limit determined by robust_scale.
            ymax (float | None, optional): Upper color-scale limit, not a spatial y-axis limit.
                                           None uses the limit determined by robust_scale.
            original_orientation (bool): Restore source orientation without resizing.
                                         Defaults to False.
            clean (bool): Hide the colorbar, title, axis labels, ticks, and axis
                frames without changing data, color limits, or orientation.
                No colorbar space is reserved. Defaults to False.
            horizontal (bool): Rotate portrait images 90 degrees counterclockwise
                after restoring orientation, if requested. Landscape and square
                images are unchanged. Defaults to False.

        Raises:
            ValueError: If both limits are supplied and ymax is not greater than ymin.

        Returns:
            Figure: Spectral feature within a single corebox.
        """
        self._check_dims(req_dims=("line", "sample"))
        if ymin is not None and ymax is not None and not ymax > ymin:
            raise ValueError("ymax must be greater than ymin")
        da = self._obj
        if original_orientation and da.attrs.get("correct_origin", False):
            da = _prepare_feature_tiff(da, True, False).transpose("line", "sample")
            da = da.assign_coords(
                line=np.arange(da.sizes["line"]), sample=np.arange(da.sizes["sample"])
            )
        if horizontal and da.sizes["line"] > da.sizes["sample"]:
            da = (
                da.isel(sample=slice(None, None, -1))
                .transpose("sample", "line")
                .rename({"sample": "line", "line": "sample"})
            )
            da = da.assign_coords(
                line=np.arange(da.sizes["line"]), sample=np.arange(da.sizes["sample"])
            )
        height, aspect_ratio = da.viz._get_image_dimensions(
            height=height, rows_per_inch=rows_per_inch, aspect_ratio=aspect_ratio
        )

        if robust_scale:
            img = da.plot.pcolormesh(
                aspect=aspect_ratio,
                size=height,
                robust=True,
                vmin=ymin,
                vmax=ymax,
                yincrease=yincrease,
                add_colorbar=not clean,
                add_labels=not clean,
            )
        else:
            vmin = float(da.min()) if ymin is None else ymin
            vmax = float(da.max()) if ymax is None else ymax

            img = da.plot.pcolormesh(
                aspect=aspect_ratio,
                size=height,
                vmin=vmin,
                vmax=vmax,
                yincrease=yincrease,
                add_colorbar=not clean,
                add_labels=not clean,
            )
        ax = img.axes
        assert isinstance(ax, Axes)
        if clean:
            ax.set_axis_off()
        else:
            cbar = img.colorbar
            assert cbar is not None
            if str(da.metric.values) == "position":
                cbar.set_label("Feature position (nm)")
            else:
                cbar.set_label("Feature strength")
            text = "source: " + str(da.fname.values) + " \n"
            if "hole" in da.coords:
                text = (
                    text
                    + "hole: "
                    + hole_display_name(da.hole.values, da.attrs)
                    + " | "
                )
            text = text + "box: " + str(da.box.values) + " | "
            text = text + "feature: " + str(da.feature.values) + " | "
            text = text + "feature " + str(da.metric.values)
            ax.set_title(text)

        fig = cast(Figure, ax.figure)
        plt.close(fig)

        return fig

    def box_rgb(
        self,
        scale_factor: int | None = None,
        height: float | None = None,
        aspect_ratio: float | None = None,
        rows_per_inch: int | None = None,
        yincrease: bool = False,
        original_orientation: bool = False,
        clean: bool = False,
        horizontal: bool = False,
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
            original_orientation (bool): Restore source orientation without resizing.
                                         Defaults to False.
            clean (bool): Hide the title, axis labels, ticks, and axis frames.
                Leaves RGB values, sizing, and orientation unchanged.
                Defaults to False.
            horizontal (bool): Rotate portrait images 90 degrees counterclockwise
                for display, after restoring orientation if requested. Landscape
                and square images are unchanged. Sizing uses the displayed
                dimensions. Defaults to False.

        Raises:
            ValueError: If DataArray doesn't contain wavelengths for RGB.

        Returns:
            Figure: RGB image of the single corebox.
        """
        self._check_dims(req_dims=("line", "sample", "wl"))
        da = self._obj
        if original_orientation:
            da = _prepare_feature_tiff(da, True, False)
        colors = _rgb_channels(da).transpose("line", "sample", "wl")

        if colors.dtype.kind in ("i", "u"):
            scale_factor = 10000
        else:
            scale_factor = 1

        rgb = (colors / scale_factor).values
        if horizontal and rgb.shape[0] > rgb.shape[1]:
            rgb = np.rot90(rgb, k=-1 if yincrease else 1, axes=(0, 1))

        ny, nx, _ = map(int, rgb.shape)
        if height is None:
            height = ny / (rows_per_inch if rows_per_inch is not None else 100)
        if aspect_ratio is None:
            aspect_ratio = nx / ny
        width = aspect_ratio * height
        x = np.arange(nx + 1)
        y = np.arange(ny + 1)

        fig, ax = plt.subplots(figsize=(width, height))

        plt.pcolormesh(x, y, rgb, shading="flat")
        if yincrease is False:
            plt.gca().invert_yaxis()

        if clean:
            ax.set_axis_off()
        else:
            text = "source: " + str(da.fname.values) + " \n"
            if "hole" in da.coords:
                text = (
                    text
                    + "hole: "
                    + hole_display_name(da.hole.values, da.attrs)
                    + " | "
                )
            text = text + "box: " + str(da.box.values)
            ax.set_title(text)

        plt.close(fig)

        return fig

    def downhole(
        self,
        window: int | None = None,
        real_depths: bool = True,
        depth_unit: str = "m",
        print_fnames: bool = False,
        figsize: tuple = (12, 7),
        orientation: Literal["vertical", "horizontal"] = "vertical",
        fill: bool = False,
        fill_alpha: float = 0.25,
        value_label: str | None = None,
        interpolate_gaps: bool = False,
    ) -> Figure:
        """Produces a downhole plot from the DataArray.

        Produces downhole plot from the single drill hole, i.e. input DataArray needs to have
        data only from one drill hole. Smoothing can be applied by using rolling mean, in which
        window size is controlled with window argument. Depth increases downward on the y-axis
        by default. Horizontal orientation places depth on the x-axis. Set real_depths=False
        to use pixel positions with corebox ids marking the beginning of each corebox.

        Args:
            window (int | None, optional): Size of window used in rolling mean. Defaults to None.
            real_depths (bool, optional): Determines if real depth values are used. Defaults to True.
            depth_unit (str, optional): Unit of real depth values. Defaults to "m".
            print_fnames (bool, optional): If True, prints associated filenames below plot. Defaults to False.
            figsize (tuple, optional): Size of the plot. Defaults to (12, 7).
            orientation: Depth-axis orientation. Defaults to "vertical".
                Use "horizontal" for the previous plotting layout.
            fill: Fill from the lower value-axis limit to the trace using the
                trace color, preserving the unfilled plot's axis range.
                Follows smoothing when window is provided. Defaults to False.
            fill_alpha: Fill opacity from 0 (transparent) to 1 (opaque).
                Does not affect trace opacity. Defaults to 0.25.
            value_label: Override the value-axis label (x for vertical plots,
                y for horizontal plots). None uses the DataArray name;
                an empty string hides the label. Defaults to None.
            interpolate_gaps: Linearly interpolate internal NaN gaps after
                smoothing, for both the trace and fill. Uses real depths when
                real_depths=True, otherwise pixel positions. Depths must be
                finite and non-decreasing; repeated box boundaries are allowed.
                Gaps bounded by equal depths use pixel order. Does not
                extrapolate or modify the input data. Defaults to False.

        Raises:
            ValueError: If orientation or fill_alpha is invalid, required
                downhole data or depth information is unavailable, or
                interpolation depths are not finite and non-decreasing.

        Returns:
            Figure: Downhole plot of the single drill hole.
        """
        if orientation not in ("vertical", "horizontal"):
            raise ValueError("orientation must be 'vertical' or 'horizontal'.")
        if not np.isfinite(fill_alpha) or not 0 <= fill_alpha <= 1:
            raise ValueError("fill_alpha must be finite and between 0 and 1.")
        self._check_downhole()
        da = self._obj

        depth_coord: np.ndarray = np.arange(da.size)

        if real_depths:
            depth_coord = compute_depth(da)

        title = "Hole: " + hole_display_name(da.hole.values[0], da.attrs) + "\n"
        metric = da.coords.get("metric")
        for coord in da.coords:
            if coord == "strength_definition" and (
                metric is None or metric.ndim != 0 or metric.item() != "strength"
            ):
                continue
            if "pix" not in da.coords[coord].dims:
                title = title + str(coord) + ": " + str(da[coord].values) + "\n"

        if window is not None:
            da = da.rolling(pix=window, min_periods=1, center=True).mean()
            title = title + "rolling mean with window of " + str(window) + " pixels"

        values = da.values
        if interpolate_gaps:
            if not np.all(np.isfinite(depth_coord)) or np.any(
                depth_coord[1:] < depth_coord[:-1]
            ):
                raise ValueError(
                    "interpolate_gaps requires finite, non-decreasing depths."
                )
            valid_indices = np.flatnonzero(~np.isnan(values))
            gaps = np.flatnonzero(np.diff(valid_indices) > 1)
            if gaps.size:
                values = values.copy()
                for gap in gaps:
                    left, right = valid_indices[gap : gap + 2]
                    positions = depth_coord[left : right + 1]
                    if positions[0] == positions[-1]:
                        positions = np.arange(right - left + 1)
                    values[left + 1 : right] = np.interp(
                        positions[1:-1], positions[[0, -1]], values[[left, right]]
                    )

        boxes = np.concatenate(([0], da.box.values))
        tick_positions = np.nonzero(np.diff(boxes))[0]
        tick_labels = da.box.values[tick_positions]

        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111)
        ax.set_title(title)
        depth_label = "Depth (" + depth_unit + ")" if real_depths else "Corebox"
        value_label = str(da.name) if value_label is None else value_label
        if orientation == "vertical":
            (line,) = ax.plot(values, depth_coord)
            if fill:
                value_limits = ax.get_xlim()
                ax.fill_betweenx(
                    depth_coord,
                    value_limits[0],
                    values,
                    color=line.get_color(),
                    alpha=fill_alpha,
                )
                ax.set_xlim(value_limits)
            ax.set_xlabel(value_label)
            ax.set_ylabel(depth_label)
            if not real_depths:
                ax.set_yticks(tick_positions, tick_labels.astype("str"))
            ax.invert_yaxis()
        else:
            (line,) = ax.plot(depth_coord, values)
            if fill:
                value_limits = ax.get_ylim()
                ax.fill_between(
                    depth_coord,
                    value_limits[0],
                    values,
                    color=line.get_color(),
                    alpha=fill_alpha,
                )
                ax.set_ylim(value_limits)
            ax.set_xlabel(depth_label)
            ax.set_ylabel(value_label)
            if not real_depths:
                ax.set_xticks(tick_positions, tick_labels.astype("str"))

        if print_fnames:
            filenames = [da.attrs["fname"][lab] for lab in tick_labels]
            label = "files:\n" + "\n".join(filenames)
            ax.text(0.05, -0.1, label, va="top", transform=ax.transAxes)
        plt.close(fig)

        return fig
