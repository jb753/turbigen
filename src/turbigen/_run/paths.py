"""Dotted paths through a config: internal, not part of the public API.

How a leaf of a config is named, ``blades[0].sections[1].dchi_TE``, and the
three things done with the names: listing every leaf of a tree
(:func:`flatten`), finding the leaves a set of trees differ in
(:func:`varying`), and setting one leaf of the dict a config is read from
(:func:`set_by_path`), as ``--set`` and a batch do.
"""

import itertools


#
# PATHS THROUGH A TREE
#


def flatten(node):
    """Return every leaf of `node`, keyed by the path that reaches it.

    Mappings are joined with a dot and sequences indexed with brackets, so a
    recamber angle is ``blades[0].sections[1].dchi_TE`` and a loss coefficient
    ``mean_line.Ys[0]``.

    This is the only definition of how a path is spelled. Anything naming one
    --- an :class:`~turbigen.iterate.Iterator` declaring which leaves it owns,
    a predictor deciding which leaves are design variables --- is written
    against this function rather than against its own idea of the convention,
    so the two cannot drift apart in spelling while agreeing in content.

    Every leaf is returned, not only the numeric ones. What counts as a design
    variable is the caller's business; what the tree contains is this
    function's.
    """
    leaves = {}
    collect_leaves(node.to_dict(), "", leaves)
    return leaves


def collect_leaves(value, prefix, leaves):
    """Collect the leaves of `value` into `leaves`, under `prefix`."""
    if isinstance(value, dict):
        for key, item in value.items():
            collect_leaves(item, f"{prefix}.{key}" if prefix else str(key), leaves)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            collect_leaves(item, f"{prefix}[{index}]", leaves)
    else:
        leaves[prefix] = value


def varying(flats):
    """Return the paths along which the trees `flats` differ, sorted.

    `flats` are what :func:`flatten` returns, one per tree. A path counts if
    every tree has it, its values are all numbers, and they are not all equal.
    The one rule for "what a set of configs differs in", shared by the
    columns of a list of runs and the axes a warm start measures distance
    along.
    """
    flats = list(flats)
    if not flats:
        return ()

    shared = set(flats[0])
    for leaves in flats[1:]:
        shared &= set(leaves)

    found = []
    for path in shared:
        values = [leaves[path] for leaves in flats]
        if all(_is_number(value) for value in values) and max(values) > min(values):
            found.append(path)

    return tuple(sorted(found))


def _is_number(value):
    """Return whether `value` is a number a distance can be measured along.

    Booleans are not, although Python says they are integers: a switch that
    happens to differ between two runs is a different machine, not a machine
    a little further along an axis.
    """
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_path(path):
    """Return the segments of `path`, the inverse of how :func:`flatten` spells one.

    Mapping keys come back as strings and sequence indices as integers, so
    ``mean_line.Ys[0]`` gives ``("mean_line", "Ys", 0)`` and is ready to walk a
    raw config dict with.

    Both spellings are accepted. ``Ys[0]`` is what `flatten` writes; ``Ys.0``
    is what ``--set`` has always taken, and a dotted integer is unambiguous
    because a mapping key that is a bare number cannot appear in a config ---
    every one of them is a field name. Accepting both is what lets a design
    variable be named identically in ``batch:``, in ``database:`` and on the
    command line, rather than each growing its own translation.
    """
    segments = []
    for part in str(path).split("."):
        name, _, rest = part.partition("[")
        if name:
            segments.append(int(name) if name.lstrip("-").isdigit() else name)
        elif not rest:
            raise ValueError(f"The path {path!r} has an empty segment.")

        while rest:
            index, bracket, rest = rest.partition("]")
            if not bracket:
                raise ValueError(f"The path {path!r} has an unclosed bracket.")
            try:
                segments.append(int(index))
            except ValueError:
                raise ValueError(
                    f"The path {path!r} indexes with {index!r}, which is not a "
                    "whole number."
                ) from None
            # Whatever follows a closing bracket is another index, so anything
            # else -- `Ys[0]x` -- is a typo rather than a name.
            if rest and not rest.startswith("["):
                raise ValueError(
                    f"The path {path!r} has {rest!r} after a closing bracket."
                )
            rest = rest[1:] if rest else ""

    if not segments:
        raise ValueError("A path must name at least one segment.")

    return tuple(segments)


def set_by_path(data, path, value):
    """Set `value` at `path` in the raw dict `data`, in place.

    Works on the dict a config is built from rather than on a `Node`, because
    both callers --- a ``--set`` override and a batch design variable --- are
    changing a value on the way *in*, before anything is validated. That is
    what makes a mistyped key an error from the strict unknown-key check
    instead of a silent no-op.

    Intermediate containers are created as the next segment implies, so a path
    may reach into a section the file leaves out entirely.
    """
    segments = parse_path(path)

    target = data
    for segment, following in itertools.pairwise(segments):
        child = _child(target, segment)
        if not isinstance(child, (dict, list)):
            child = [] if isinstance(following, int) else {}
            _set_child(target, segment, child)
        target = child

    _set_child(target, segments[-1], value)


def _child(data, segment):
    """Return data[segment] if it is there, else None, whatever the types."""
    if isinstance(segment, int):
        if isinstance(data, list) and segment < len(data):
            return data[segment]
        return None
    return data.get(segment) if isinstance(data, dict) else None


def _set_child(data, segment, value):
    """Assign data[segment] = value, growing a list with None as needed."""
    if isinstance(segment, int):
        if not isinstance(data, list):
            raise ValueError(f"Cannot index a {type(data).__name__} with {segment}.")
        data.extend([None] * (segment + 1 - len(data)))
        data[segment] = value
    else:
        if not isinstance(data, dict):
            raise ValueError(
                f"Cannot set the key {segment!r} on a {type(data).__name__}."
            )
        data[segment] = value
