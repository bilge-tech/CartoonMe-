"""Discover filters and validate their shared metadata contract."""

from dataclasses import dataclass
from importlib import import_module
from inspect import signature
from math import isfinite
import pkgutil
from typing import Callable

import filters


@dataclass(frozen=True)
class Filter:
    metadata: dict
    apply: Callable


def _validate_parameter(key, spec):
    if not isinstance(key, str) or not key.isidentifier():
        raise ValueError(f"Invalid parameter name: {key!r}.")
    kind = spec["type"]
    if not isinstance(spec["label"], str) or not spec["label"].strip():
        raise ValueError(f"{key}: a display label is required.")
    default = spec["default"]
    if kind in {"int", "float"}:
        values = [spec[field] for field in ("min", "max", "default", "step")]
        allowed = (int,) if kind == "int" else (int, float)
        if any(type(value) not in allowed or not isfinite(value) for value in values):
            raise ValueError(f"{key}: expected finite {kind} values.")
        minimum, maximum, _, step = values
        if not minimum < maximum or not minimum <= default <= maximum or not 0 < step <= maximum - minimum:
            raise ValueError(f"{key}: invalid bounds, default, or step.")
    elif kind == "bool":
        if type(default) is not bool:
            raise ValueError(f"{key}: expected a boolean default.")
    elif kind == "choice":
        options = spec["options"]
        if (
            not isinstance(options, (list, tuple))
            or any(not isinstance(option, str) or not option for option in options)
            or len(set(options)) != len(options)
            or default not in options
        ):
            raise ValueError(f"{key}: provide unique text options and a matching default.")
    else:
        raise ValueError(f"{key}: unsupported parameter type {kind!r}.")


def discover_filters():
    """Return valid filters by ID and a readable error for each failed module."""
    registry = {}
    errors = []
    for module_info in sorted(pkgutil.iter_modules(filters.__path__), key=lambda item: item.name):
        name = module_info.name
        if name.startswith("_") or module_info.ispkg:
            continue
        try:
            module = import_module(f"{filters.__name__}.{name}")
            metadata = module.METADATA
            for key in ("id", "name", "description"):
                if not isinstance(metadata[key], str) or not metadata[key].strip():
                    raise ValueError(f"'{key}' must be a nonempty string.")
            filter_id = metadata["id"]
            if not filter_id.isidentifier() or filter_id in registry:
                raise ValueError(f"Invalid or duplicate filter ID: {filter_id!r}.")
            if metadata["status"] not in {"ready", "coming_soon"}:
                raise ValueError("Status must be 'ready' or 'coming_soon'.")
            techniques = metadata["techniques"]
            if not isinstance(techniques, (list, tuple)) or any(
                not isinstance(technique, str) or not technique.strip() for technique in techniques
            ):
                raise ValueError("Techniques must be a list of nonempty strings.")
            parameters = metadata["parameters"]
            if not isinstance(parameters, dict):
                raise ValueError("Parameters must be a dictionary.")
            for key, spec in parameters.items():
                _validate_parameter(key, spec)
            signature(module.apply).bind(object(), **{
                key: spec["default"] for key, spec in parameters.items()
            })
            registry[filter_id] = Filter(metadata, module.apply)
        except Exception as exc:
            errors.append(f"Could not load filters/{name}.py ({type(exc).__name__}): {exc}")
    return registry, errors
