"""What a plot is drawn from: plain arrays, numbers and text, nothing else.

A post-processor that splits into :meth:`~turbigen.post.DataPost.extract` and
:meth:`~turbigen.post.DataPost.draw` hands one to the other as a
:class:`PlotData`. The split exists so that the data can be kept and drawn
again later --- by a browser of many runs, without the grid, the config or the
code that computed it --- so what may go into one is narrow on purpose. A field
is one of:

* ``np.ndarray`` of booleans or numbers, copied when the instance is built and
  made read-only, so nothing that holds a reference can change it;
* ``float``, ``int``, ``bool`` or ``str``;
* ``X``, itself a :class:`PlotData`, for a part with parts of its own --- a
  line as its coordinates;
* ``tuple[X, ...]`` with ``X`` a :class:`PlotData`, for whatever repeats ---
  rows, span fractions, stations.

No ``None``, no dicts, no lists, no objects: something optional is an empty
tuple or a zero-length array. Then every instance is a tree whose leaves are
arrays and scalars, and any of them can be written to a file and read back
without knowing which plot it belongs to.

Both the annotations and the values are checked: a field annotated with any
other type fails when the class is defined, and a value that does not fit its
annotation fails when the instance is built, naming the field.

Subclassing does what it does for a :class:`~turbigen.node.Node`: the class
becomes a frozen, keyword-only dataclass with no decorator. Equality compares
arrays by value, with NaN equal to NaN, so two extracts of the same design
compare equal.

:func:`to_plain` turns an instance into nested dicts and lists, ready for
JSON, which a browser reads as it is; :func:`from_plain` reads it back. The
file needs no index of what it holds: the annotations of the class at the top
say everything below it.
"""

import dataclasses
import math
from typing import dataclass_transform, get_args, get_origin, get_type_hints

import numpy as np

SCALARS = (float, int, bool, str)
"""Scalar annotations a field may carry."""

ARRAY_KINDS = "biuf"
"""``dtype.kind`` an array field may hold: bool, signed and unsigned integer,
float."""


def _member(annotation):
    """Return ``X`` of ``tuple[X, ...]``, or None if `annotation` is not one."""
    if get_origin(annotation) is not tuple:
        return None
    args = get_args(annotation)
    if len(args) == 2 and args[1] is Ellipsis:
        return args[0]
    return None


def _is_data(annotation):
    """Whether `annotation` is a :class:`PlotData` class."""
    return isinstance(annotation, type) and issubclass(annotation, PlotData)


def _check_annotation(cls, name, annotation):
    """Raise TypeError unless `annotation` is one a field may carry."""
    if annotation is np.ndarray or annotation in SCALARS or _is_data(annotation):
        return
    member = _member(annotation)
    if isinstance(member, type) and issubclass(member, PlotData):
        return
    raise TypeError(
        f"{cls.__name__}.{name} is annotated {annotation!r}, but a PlotData "
        "field must be np.ndarray, float, int, bool, str, a PlotData X, or "
        "tuple[X, ...]."
    )


def _convert(annotation, value, where):
    """Return `value` as field `where` holds it, or raise TypeError."""
    if annotation is np.ndarray:
        if isinstance(value, (str, bytes)) or value is None:
            array = None
        else:
            # Copied, so nothing that still holds `value` can change the field
            try:
                array = np.array(value)
            except ValueError:
                # Ragged nested sequences, which numpy refuses outright
                array = None
            if array is not None and array.dtype.kind in ARRAY_KINDS:
                array.setflags(write=False)
                return array
        raise TypeError(
            f"{where} must be an array of booleans or numbers, got {value!r}."
        )

    if annotation is bool:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
    elif annotation is int:
        if isinstance(value, (int, np.integer)) and not isinstance(
            value, (bool, np.bool_)
        ):
            return int(value)
    elif annotation is float:
        if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
            value, (bool, np.bool_)
        ):
            return float(value)
    elif annotation is str:
        if isinstance(value, str):
            return str(value)
    elif _is_data(annotation):
        if isinstance(value, annotation):
            return value
    else:
        member = _member(annotation)
        if isinstance(value, (tuple, list)):
            items = tuple(value)
            bad = [i for i, item in enumerate(items) if not isinstance(item, member)]
            if not bad:
                return items
            where = f"{where}[{bad[0]}]"
            value = items[bad[0]]
            annotation = member

    raise TypeError(
        f"{where} must be {getattr(annotation, '__name__', annotation)}, got "
        f"{value!r} ({type(value).__name__})."
    )


def _equal(a, b):
    """Whether two field values are the same, arrays by value."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (
            isinstance(a, np.ndarray)
            and isinstance(b, np.ndarray)
            and a.shape == b.shape
            and a.dtype == b.dtype
            and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")
        )
    if isinstance(a, PlotData) or isinstance(b, PlotData):
        return type(a) is type(b) and a == b
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


@dataclass_transform(frozen_default=True, kw_only_default=True)
class PlotData:
    """Base for what a :class:`~turbigen.post.DataPost` draws from."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        dataclasses.dataclass(frozen=True, kw_only=True, eq=False)(cls)
        hints = get_type_hints(cls)
        for field in dataclasses.fields(cls):
            _check_annotation(cls, field.name, hints[field.name])
        cls._hints = {
            field.name: hints[field.name] for field in dataclasses.fields(cls)
        }

    def __post_init__(self):
        for name, annotation in self._hints.items():
            where = f"{type(self).__name__}.{name}"
            value = _convert(annotation, getattr(self, name), where)
            object.__setattr__(self, name, value)

    def __eq__(self, other):
        if type(other) is not type(self):
            return NotImplemented
        return all(
            _equal(getattr(self, name), getattr(other, name)) for name in self._hints
        )

    __hash__ = None


SIGNIFICANT = 6
"""Significant figures :func:`to_plain` keeps of a float: one part in a
million, far finer than any plot can show, and a file a fifth smaller than at
float32's seven."""


def _round(value, significant):
    """Return `value` as JSON writes it: rounded, None if not finite."""
    if not math.isfinite(value):
        return None
    if significant is None:
        return value
    return float(f"{value:.{significant}g}")


def plain(value, significant=None):
    """Return `value` as something :mod:`json` writes, numpy turned to lists.

    A :class:`PlotData` becomes a dict of its fields; an array, a nested list;
    a float not finite, None, as JSON has no NaN. With `significant`, every
    float is rounded to that many significant figures, which is most of what
    makes a file of them small: a float64 otherwise prints with seventeen.
    """
    if isinstance(value, PlotData):
        return {name: plain(getattr(value, name), significant) for name in value._hints}
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "f":
            flat = [_round(item, significant) for item in value.ravel().tolist()]
            return np.array(flat, dtype=object).reshape(value.shape).tolist()
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): plain(item, significant) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item, significant) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return _round(float(value), significant)
    if value is None or isinstance(value, str):
        return value
    return str(value)


def to_plain(data):
    """Return `data` as plain JSON-ready Python, rounded to
    :data:`SIGNIFICANT` figures: a dict per instance, keyed by field name."""
    return plain(data, SIGNIFICANT)


def _nan_for_none(value):
    """Return nested lists `value` with each None, a NaN written out, put
    back."""
    if value is None:
        return math.nan
    if isinstance(value, list):
        return [_nan_for_none(item) for item in value]
    return value


def from_plain(cls, value):
    """Return the `cls` that :func:`to_plain` made `value` from.

    Built through its constructor, so the values are checked and the arrays
    made read-only, as for an instance made any other way, and a field missing
    or not of the class fails naming it. What does not come back is what JSON
    does not keep: floats are float64 and rounded as they were written, an
    infinity is a NaN, and an empty array is one-dimensional.
    """
    if not isinstance(value, dict):
        raise TypeError(f"{cls.__name__} must be read from a dict, got {value!r}.")
    unknown = set(value) - set(cls._hints)
    if unknown:
        raise TypeError(f"{cls.__name__} has no field {sorted(unknown)[0]!r}.")
    fields = {}
    for name, annotation in cls._hints.items():
        if name not in value:
            raise TypeError(f"{cls.__name__} is missing field {name!r}.")
        item = value[name]
        member = _member(annotation)
        if member is not None and isinstance(item, list):
            fields[name] = tuple(from_plain(member, one) for one in item)
        elif _is_data(annotation):
            fields[name] = from_plain(annotation, item)
        elif annotation is np.ndarray:
            fields[name] = np.array(_nan_for_none(item))
        elif annotation is float and item is None:
            fields[name] = math.nan
        else:
            fields[name] = item
    return cls(**fields)
