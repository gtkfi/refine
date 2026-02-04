from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Generator, Optional, Union

import xarray as xr
from dask.distributed import Client, LocalCluster


@contextmanager
def run_with_local_cluster(workers: int) -> Generator:
    if not isinstance(workers, int) or workers <= 0:
        raise ValueError("workers must be a positive integer")

    if LocalCluster is None or Client is None:
        raise RuntimeError("dask.distributed is required to use local workers")

    with (
        LocalCluster(
            n_workers=workers,
            threads_per_worker=1,
        ) as cluster,
        Client(cluster),
    ):
        yield


def save_zarr(ds: xr.Dataset, output_path: Union[str, Path]) -> None:
    """Save xarray dataset in zarr format.

    Args:
        ds (xr.Dataset): Xarray dataset to be saved.
        filepath (Union[str, Path]): Filepath for the saved file.

    Raises:
        ValueError: Filepath should contain .zarr suffix.
    """
    output_path = Path(output_path)

    if output_path.suffix != ".zarr":
        output_path = output_path.with_suffix(".zarr")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_zarr(output_path, mode="w", zarr_format=2)


def open_zarr(filepath: Union[str, Path]) -> xr.Dataset:
    """Open xarray dataset from zarr file format.

    Args:
        filepath (Union[str, Path]): Path to the zarr file containing the dataset.

    Returns:
        xr.Dataset: Xarray dataset.
    """
    filepath = Path(filepath)
    ds = xr.open_dataset(filepath, engine="zarr")

    return ds


def show_available_features(ds: xr.Dataset, output_path: Union[str, Path]) -> None:
    """Save available features matrix.

    Args:
        ds (xr.Dataset): Xarray dataset containing hyperspectral data.
        filepath (Union[str, Path]): Output filepath.
    """
    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = ds.feature.show_available_features()

    fig.savefig(output_path, dpi=300)


def compute_features(
    ds: xr.Dataset,
    output_path: Union[str, Path],
    selection: Optional[Union[int, str]] = None,
    workers: Optional[int] = None,
    persist: bool = False,
) -> None:
    """Computes selected features and saves them into zarr dataset.

    Args:
        ds (xr.Dataset): Xarray dataset containing hyperspectral data.
        filepath (Union[str, Path]): Output filepath for the zarr dataset.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ctx = run_with_local_cluster(workers) if workers is not None else nullcontext()

    with ctx:
        feature_ds = ds.feature.compute_features(selection)
        if persist:
            feature_ds = feature_ds.persist()
        save_zarr(feature_ds, output_path)
