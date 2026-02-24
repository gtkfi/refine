from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Generator, Optional, Union

import pandas as pd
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
        output_path (str | Path): Filepath for the saved file.

    Raises:
        ValueError: Filepath should contain .zarr suffix.
    """
    output_path = Path(output_path)

    if output_path.suffix != ".zarr":
        output_path = output_path.with_suffix(".zarr")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    association_str = [", ".join(assoc.item()) for assoc in ds.association]
    ds = ds.assign_coords(association=("feature", association_str))
    ds.to_zarr(output_path, mode="w", zarr_format=2)


def open_zarr(filepath: Union[str, Path]) -> xr.Dataset:
    """Open xarray dataset from zarr file format.

    Args:
        filepath (str | Path): Path to the zarr file containing the dataset.

    Returns:
        xr.Dataset: Xarray dataset.
    """
    filepath = Path(filepath)
    ds = xr.open_dataset(filepath, engine="zarr")
    association = [assoc.item().split(",") for assoc in ds.association]
    association_idx = pd.Index(association, dtype=object)
    ds = ds.assign_coords(association=("feature", association_idx))

    return ds


def show_available_features(
    ds: xr.Dataset,
    output_path: str | Path,
    feature_csv: str | Path | None = None,
) -> None:
    """Save available features matrix as plot.

    Args:
        ds (xr.Dataset): Xarray dataset containing hyperspectral data.
        output_path (str | Path): Output filepath.
        feature_csv (str | Path, optional): Path to file containing feature info. Defaults to None.
    """
    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = ds.feat.show_available_features(feature_csv=feature_csv)

    fig.savefig(output_path, dpi=300)


def compute_features(
    ds: xr.Dataset,
    output_path: Union[str, Path],
    feature_csv: str | Path | None = None,
    select_by_id: int | list[int] | None = None,
    select_by_association: str | list[str] | None = None,
    workers: Optional[int] = None,
    persist: bool = False,
) -> None:
    """Computes selected features and saves them into zarr dataset.

    Args:
        ds (xr.Dataset): Xarray dataset containing hyperspectral data.
        output_path (str | Path): Output filepath for the zarr dataset.
        feature_csv (str | Path, optional): Path to file containing feature info. Defaults to None.
        select_by_id (int | list[int] | None, optional): Selected feature id(s). Defaults to None.
        select_by_association (str | list[str] | None, optional): Selected feature association(s). Defaults to None.
        workers (int, optional): Number of workers to use when computing. Defaults to None
        persist (bool): If True, load the computed features into memory before saving. Defaults to False.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ctx = run_with_local_cluster(workers) if workers is not None else nullcontext()

    with ctx:
        feature_ds = ds.feat.compute_features(
            feature_csv=feature_csv,
            select_by_id=select_by_id,
            select_by_association=select_by_association,
        )
        if persist:
            feature_ds = feature_ds.persist()
        save_zarr(feature_ds, output_path)
