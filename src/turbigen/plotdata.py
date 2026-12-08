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
* ``tuple[X, ...]`` with ``X`` itself a :class:`PlotData`, for whatever repeats
  --- rows, span fractions, stations.

No ``None``, no dicts, no lists, no objects: something optional is an empty
tuple or a zero-length array. Then every instance is a tree whose leaves are
arrays and scalars, addressed by a path of field names and tuple indices, and
any of them can be written to a file and read back without knowing which plot
it belongs to.

Both the annotations and the values are checked: a field annotated with any
other type fails when the class is defined, and a value that does not fit its
annotation fails when the instance is built, naming the field.

Subclassing does what it does for a :class:`~turbigen.node.Node`: the class
becomes a frozen, keyword-only dataclass with no decorator. Equality compares
arrays by value, with NaN equal to NaN, so two extracts of the same design
compare equal.

:func:`flatten` turns an instance into one array per leaf, keyed by its path,
for an npz file; :func:`unflatten` reads it back. The file needs no index of
what it holds: the annotations of the class at the top say everything below
it.
"""

import dataclasses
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


def _check_annotation(cls, name, annotation):
    """Raise TypeError unless `annotation` is one a field may carry."""
    if annotation is np.ndarray or annotation in SCALARS:
        return
    member = _member(annotation)
    if isinstance(member, type) and issubclass(member, PlotData):
        return
    raise TypeError(
        f"{cls.__name__}.{name} is annotated {annotation!r}, but a PlotData "
        "field must be np.ndarray, float, int, bool, str, or tuple[X, ...] of "
        "a PlotData X."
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
            # str() for a numpy string read back from a file
            return str(value)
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


def flatten(data, prefix=""):
    """Return `data` as one array per leaf, keyed by path from `prefix`.

    A field's key is `prefix` and its name. An array goes in as it is, so its
    dtype and shape are kept exactly; a scalar or a string becomes a 0-d
    array. A tuple field stores its length under its own key, and each member
    under the key, its index and a slash, so an empty tuple, or a member whose
    only fields are empty tuples, reads back as what it was.
    """
    arrays = {}
    for name, annotation in data._hints.items():
        key = f"{prefix}{name}"
        value = getattr(data, name)
        if _member(annotation) is None:
            arrays[key] = np.asarray(value)
            continue
        arrays[key] = np.asarray(len(value))
        for i, item in enumerate(value):
            arrays.update(flatten(item, f"{key}/{i}/"))
    return arrays


def unflatten(cls, arrays, prefix=""):
    """Return the `cls` that :func:`flatten` wrote into `arrays` at `prefix`.

    Built through its constructor, so the values are checked and the arrays
    made read-only, as for an instance made any other way.
    """
    fields = {}
    for name, annotation in cls._hints.items():
        key = f"{prefix}{name}"
        member = _member(annotation)
        if member is not None:
            fields[name] = tuple(
                unflatten(member, arrays, f"{key}/{i}/")
                for i in range(int(arrays[key]))
            )
        elif annotation is np.ndarray:
            fields[name] = arrays[key]
        else:
            # The 0-d array's element, a numpy scalar the constructor converts
            fields[name] = arrays[key][()]
    return cls(**fields)
