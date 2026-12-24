"""Small helpers with no home of their own.

A table formatter for the per-row quantities the design stages log, the
coordinate change that turns an angle into a distance, and the lock a frozen
object puts on the arrays it holds. Nothing here knows about a config, a design
or a machine.
"""

import dataclasses

import numpy as np


#
# REPORTING
#


def format_table(title, nrow, properties, col_w=8, paired=True):
    """Return a table of per-row turbomachinery quantities.

    Parameters
    ----------
    title : str
        Label for the top-left cell.
    nrow : int
        Number of blade rows, which is the number of column groups.
    properties : list of (label, values, spec)
        A row label, its values, and a format spec. With `paired`, a value per
        station fills the inlet and outlet columns and a value per row is
        centred over its pair.
    col_w : int
        Width of each value column.
    paired : bool
        Whether each row gets an inlet and an outlet column, or just one.

    """
    label_w = 14
    rows = []

    if paired:
        pair_w = col_w * 2
        header = f"{title:<{label_w}}"
        for i in range(nrow):
            header += f"{'  Row ' + str(i):^{pair_w}}"
        subheader = " " * label_w + f"{'Inlet':>{col_w}}{'Outlet':>{col_w}}" * nrow
        rows = [header, subheader]

        for label, values, spec in properties:
            row = f"{label:<{label_w}}"
            if len(values) == 2 * nrow:
                for value in values:
                    row += f"{value:{col_w}{spec}}"
            else:
                for value in values:
                    row += f"{value:^{pair_w}{spec}}"
            rows.append(row)
    else:
        header = f"{title:<{label_w}}"
        for i in range(nrow):
            header += f"{'Row ' + str(i):>{col_w}}"
        rows = [header]

        for label, values, spec in properties:
            row = f"{label:<{label_w}}"
            for value in values:
                row += f"{value:{col_w}{spec}}"
            rows.append(row)

    return "\n".join(rows)


def to_xrrt(xrt):
    """Return points `xrt`, shape (..., 3) or more, with their angle turned
    into a distance, shape (..., 3).

    :meth:`turbigen.blade.Blade.evaluate_section` reports angular position
    as `theta`, in radians, which `arc_length` cannot make a distance out of
    on its own; multiplying by radius turns the third component into
    `r * theta`, a physical length like the other two, so a curve reported this way measures true arc length rather
    than something angle dominates near the axis and distance dominates far
    from it.
    """
    xrt = np.asarray(xrt)
    r = xrt[..., 1]
    return np.stack((xrt[..., 0], r, r * xrt[..., 2]), axis=-1)


#
# IMMUTABILITY
#


def lock_arrays(value):
    """Make every array in `value` read-only where it is, and return `value`.

    For what an object builds and keeps for itself, such as a cache, which no
    caller holds yet. `value` may be an array or a nest of tuples, lists and
    dicts of them; anything else is left alone. What a caller hands in goes
    through :func:`locked_copy` instead, so the caller's own array is untouched.
    """
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            for item in value.flat:
                lock_arrays(item)
        else:
            value.setflags(write=False)
    elif isinstance(value, (tuple, list)):
        for item in value:
            lock_arrays(item)
    elif isinstance(value, dict):
        for item in value.values():
            lock_arrays(item)
    return value


def locked_copy(value):
    """Return `value` with every array in it replaced by a read-only copy.

    An array that is already read-only and owns its memory is kept as it is:
    nothing can write to it, so there is nothing to copy it away from. The
    containers of a nest are rebuilt, so the caller's are not changed either.
    """
    if isinstance(value, np.ndarray):
        if not value.flags.writeable and value.base is None:
            return value
        out = value.copy()
        if out.dtype == object:
            for i, item in enumerate(out.flat):
                out.flat[i] = locked_copy(item)
        out.setflags(write=False)
        return out
    if isinstance(value, tuple):
        return tuple(locked_copy(item) for item in value)
    if isinstance(value, list):
        return [locked_copy(item) for item in value]
    if isinstance(value, dict):
        return {key: locked_copy(item) for key, item in value.items()}
    return value


def lock_fields(obj, copy=True):
    """Lock the arrays in every dataclass field of `obj`: its __post_init__.

    A frozen dataclass stops a field being reassigned but not an array in it
    being written, so an object meant to be shared, as a machine is between
    every stage that reads it, locks what it holds. By default each field is
    replaced by a :func:`locked_copy`, so constructing the object leaves the
    caller's arrays as they were and nothing the caller still holds can change
    it. With `copy` false they are locked where they are, for an internal
    object whose arrays are large and handed over by code that is done with
    them.
    """
    for field in dataclasses.fields(obj):
        value = getattr(obj, field.name)
        if not copy:
            lock_arrays(value)
            continue
        locked = locked_copy(value)
        if locked is not value:
            # Past the __setattr__ a frozen dataclass blocks, as in a
            # __post_init__ that normalises its fields
            object.__setattr__(obj, field.name, locked)
