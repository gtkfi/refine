"""Functions for reading and validating assay interval data."""

from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import xarray as xr

__all__ = ["read_assay_csv"]


_REQUIRED_COLUMNS = {
    "hole",
    "sample",
    "from",
    "to",
}

_RESERVED_COLUMNS = {
    "interval",
    "interval_id",
    "sample_id",
}


def _normalize_column_names(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Normalize and validate assay CSV column names.

    Removes surrounding whitespace from column names and resolves the required
    ``hole``, ``sample``, ``from``, and ``to`` columns case-insensitively.

    Args:
        frame (pd.DataFrame): Assay data read from a CSV file.

    Raises:
        ValueError: If the CSV contains empty column names.
        ValueError: If duplicate column names exist after normalization.
        ValueError: If required columns are missing.
        ValueError: If an additional column uses a reserved output name.

    Returns:
        pd.DataFrame: DataFrame with normalized required column names.
    """
    frame = frame.copy()

    frame.columns = [
        str(column).strip()
        for column in frame.columns
    ]

    empty_columns = [
        index
        for index, column in enumerate(frame.columns)
        if not column
    ]

    if empty_columns:
        raise ValueError(
            "Assay CSV contains empty column names at positions "
            f"{empty_columns}."
        )

    lowercase_columns = [
        column.lower()
        for column in frame.columns
    ]

    duplicate_columns = sorted(
        {
            column
            for column in lowercase_columns
            if lowercase_columns.count(column) > 1
        }
    )

    if duplicate_columns:
        raise ValueError(
            "Assay CSV contains duplicate column names after "
            f"case normalization: {duplicate_columns}."
        )

    column_lookup = {
        column.lower(): column
        for column in frame.columns
    }

    missing = _REQUIRED_COLUMNS.difference(
        column_lookup
    )

    if missing:
        raise ValueError(
            "Assay CSV is missing required columns: "
            f"{sorted(missing)}."
        )

    required_source_columns = {
        column_lookup["hole"],
        column_lookup["sample"],
        column_lookup["from"],
        column_lookup["to"],
    }

    conflicting_columns = sorted(
        column
        for column in frame.columns
        if (
            column not in required_source_columns
            and column.lower() in _RESERVED_COLUMNS
        )
    )

    if conflicting_columns:
        raise ValueError(
            "Assay CSV contains additional columns using reserved "
            f"names: {conflicting_columns}."
        )

    return frame.rename(
        columns={
            column_lookup["hole"]: "hole",
            column_lookup["sample"]: "sample_id",
            column_lookup["from"]: "from",
            column_lookup["to"]: "to",
        }
    )


def _validate_assay_intervals(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Validate and order assay interval definitions.

    Converts interval depths to floating-point values, checks identifiers and
    depth bounds, validates that intervals do not overlap within a hole, and
    orders intervals by their first hole occurrence and start depth.

    Args:
        frame (pd.DataFrame): Normalized assay interval table.

    Raises:
        ValueError: If no assay intervals are available.
        ValueError: If hole or sample identifiers are missing.
        ValueError: If depth bounds are not numeric.
        ValueError: If depth bounds are not finite.
        ValueError: If an interval has ``to <= from``.
        ValueError: If intervals overlap within a hole.

    Returns:
        pd.DataFrame: Validated and ordered assay interval table.
    """
    if frame.empty:
        raise ValueError(
            "Assay CSV does not contain any intervals."
        )

    if frame["hole"].isna().any():
        invalid_rows = frame.index[
            frame["hole"].isna()
        ].tolist()

        raise ValueError(
            "Assay hole identifiers must not be missing. "
            f"Invalid rows: {invalid_rows}."
        )

    if frame["sample_id"].isna().any():
        invalid_rows = frame.index[
            frame["sample_id"].isna()
        ].tolist()

        raise ValueError(
            "Assay sample identifiers must not be missing. "
            f"Invalid rows: {invalid_rows}."
        )

    try:
        frame["from"] = pd.to_numeric(
            frame["from"],
            errors="raise",
        )
        frame["to"] = pd.to_numeric(
            frame["to"],
            errors="raise",
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Assay interval depth bounds must be numeric."
        ) from error

    from_depth = frame["from"].to_numpy(
        dtype=np.float64
    )
    to_depth = frame["to"].to_numpy(
        dtype=np.float64
    )

    finite = (
        np.isfinite(from_depth)
        & np.isfinite(to_depth)
    )

    if not np.all(finite):
        invalid_rows = frame.index[
            ~finite
        ].tolist()

        raise ValueError(
            "Assay interval depth bounds must be finite. "
            f"Invalid rows: {invalid_rows}."
        )

    valid_order = to_depth > from_depth

    if not np.all(valid_order):
        invalid_position = int(
            np.flatnonzero(~valid_order)[0]
        )
        invalid_row = frame.index[
            invalid_position
        ]

        raise ValueError(
            "Each assay interval must satisfy from < to. "
            f"Row {invalid_row} contains "
            f"({from_depth[invalid_position]}, "
            f"{to_depth[invalid_position]})."
        )

    ordered_groups: list[pd.DataFrame] = []

    for hole_value, hole_frame in frame.groupby(
        "hole",
        sort=False,
        dropna=False,
    ):
        hole_frame = hole_frame.sort_values(
            "from",
            kind="stable",
        )

        starts = hole_frame["from"].to_numpy(
            dtype=np.float64
        )
        ends = hole_frame["to"].to_numpy(
            dtype=np.float64
        )

        overlap = starts[1:] < ends[:-1]

        if np.any(overlap):
            overlap_position = int(
                np.flatnonzero(overlap)[0]
            )

            previous_row = hole_frame.iloc[
                overlap_position
            ]
            current_row = hole_frame.iloc[
                overlap_position + 1
            ]

            raise ValueError(
                f"Assay intervals for hole={hole_value!r} "
                "must not overlap. Intervals "
                f"({previous_row['from']}, "
                f"{previous_row['to']}) and "
                f"({current_row['from']}, "
                f"{current_row['to']}) overlap."
            )

        ordered_groups.append(hole_frame)

    return pd.concat(
        ordered_groups,
        ignore_index=True,
    )


def read_assay_csv(
    path: str | Path,
    **read_csv_kwargs: object,
) -> xr.Dataset:
    """Read assay intervals and analysis results from a CSV file.

    Reads the required ``hole``, ``sample``, ``from``, and ``to`` columns and
    retains all additional columns as interval data variables. The original
    sample identifiers are stored as ``sample_id``, while positive integer
    ``interval_id`` values are generated for interval-mask creation.

    Args:
        path (str | Path): Path to the assay CSV file.
        **read_csv_kwargs (object): Additional keyword arguments passed to
            ``pandas.read_csv``.

    Raises:
        ValueError: If required columns are missing.
        ValueError: If column names are invalid or duplicated.
        ValueError: If the CSV does not contain any intervals.
        ValueError: If hole or sample identifiers are missing.
        ValueError: If depth bounds are invalid.
        ValueError: If intervals overlap within a hole.
        ValueError: If the number of intervals exceeds the ``uint32`` range.

    Returns:
        xr.Dataset: Assay intervals and analysis results defined on the
        ``interval`` dimension.

    Notes:
        Required CSV columns are ``hole``, ``sample``, ``from``, and ``to``.
        Their names are compared case-insensitively after removing surrounding
        whitespace.

        Additional columns are retained using their CSV column names. Numeric,
        string, and Boolean assay values are supported.

        Intervals use half-open bounds when mapped to core pixels, meaning
        ``from <= depth < to``.

        Generated ``interval_id`` values begin at one because zero is reserved
        for pixels outside all assay intervals.
    """
    path = Path(path)

    frame = pd.read_csv(
        path,
        **cast(Any, read_csv_kwargs),
    )

    frame = _normalize_column_names(
        frame
    )
    frame = _validate_assay_intervals(
        frame
    )

    interval_count = len(frame)

    if interval_count > np.iinfo(np.uint32).max:
        raise ValueError(
            "The number of assay intervals exceeds "
            "the uint32 identifier range."
        )

    frame.insert(
        0,
        "interval_id",
        np.arange(
            1,
            interval_count + 1,
            dtype=np.uint32,
        ),
    )

    frame["from"] = frame["from"].astype(
        np.float64
    )
    frame["to"] = frame["to"].astype(
        np.float64
    )

    data_vars = {
        column: (
            "interval",
            frame[column].to_numpy(),
        )
        for column in frame.columns
    }

    return xr.Dataset(
        data_vars=data_vars,
        coords={
            "interval": np.arange(
                interval_count,
                dtype=np.int64,
            ),
        },
        attrs={
            "source_file": str(path),
            "interval_boundary": "[from, to)",
            "unassigned_interval_id": 0,
        },
    )