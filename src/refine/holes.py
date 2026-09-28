from collections.abc import Iterable, Mapping
from typing import Any, cast

import numpy as np


def _normalize_hole_value(hole_num: object) -> object:
    """Normalize potentially array-like hole values into a scalar-like value.

    This helper keeps display-name lookup robust when callers pass NumPy scalars
    or arrays instead of plain Python values.

    Args:
        hole_num (Any): Raw hole value.

    Returns:
        Any: Normalized scalar-like value. Empty arrays return an empty string;
             multi-value arrays return the first unique normalized value.
    """
    if isinstance(hole_num, np.generic):
        return hole_num.item()

    if isinstance(hole_num, np.ndarray):
        if hole_num.size == 0:
            return ""
        if hole_num.size == 1:
            return _normalize_hole_value(hole_num.reshape(-1)[0])

        values = [_normalize_hole_value(v) for v in hole_num.reshape(-1)]
        unique_values = list(dict.fromkeys(values))
        return unique_values[0]

    return hole_num


def hole_display_name(hole_num: object, attrs: Mapping[str, Any]) -> str:
    """Return a human-readable hole label from a raw hole value.

    The function prefers alias names from ``attrs['hole_num_to_name']`` when
    available. If no alias match is found, it falls back to a stringified
    numeric hole id or the original value.

    Args:
        hole_num (Any): Raw hole value that may be scalar-like or array-like.
        attrs (Mapping[str, Any]): Dataset attributes that may contain
            ``hole_num_to_name`` lookup mapping.

    Returns:
        str: Display label for the hole value.
    """
    mapping = attrs.get("hole_num_to_name", {})
    value = _normalize_hole_value(hole_num)

    for key in (value, str(value)):
        if key in mapping:
            return str(mapping[key])

    try:
        int_value = int(cast(int | str, value))
    except (TypeError, ValueError):
        return str(value)

    for key in (int_value, str(int_value)):
        if key in mapping:
            return str(mapping[key])

    return str(int_value)


def hole_display_names(hole_nums: Iterable[object], attrs: Mapping[str, Any]) -> list[str]:
    """Vectorized wrapper for ``hole_display_name``.

    Args:
        hole_nums (Any): Iterable of hole values.
        attrs (Mapping[str, Any]): Dataset attributes that may contain alias maps.

    Returns:
        list[str]: Display labels for each input hole value.
    """
    return [hole_display_name(hole_num, attrs) for hole_num in hole_nums]


def resolve_hole_id(
    hole_value: object,
    attrs: Mapping[str, Any],
) -> object:
    """Resolve hole names and aliases to a hole identifier.

    Examples:
        "DDH001" -> 1

    Args:
        hole_value (Any): Hole identifier or alias.
        attrs (Mapping[str, Any]): Dataset attributes that may contain
            ``hole_num_to_name`` lookup mapping.

    Returns:
        Any: Hole identifier if it can be resolved, otherwise the
            normalized input value.
    """
    value = _normalize_hole_value(hole_value)

    mapping = attrs.get("hole_num_to_name", {})

    reverse_mapping = {
        str(hole_name): hole_num
        for hole_num, hole_name in mapping.items()
    }

    if str(value) in reverse_mapping:
        return reverse_mapping[str(value)]

    try:
        return int(cast(int | str, value))
    except (TypeError, ValueError):
        return value