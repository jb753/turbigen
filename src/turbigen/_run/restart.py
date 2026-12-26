"""Carrying a flow field from one run into the next.

A run writes what it reached to ``restart.npz`` beside its config, and a later
run can start from it instead of the crude meridional guess.

Not in the YAML, though `ARCHITECTURE.md` once proposed it. Nothing reads a
flow field out of a config file: automatic iteration passes the grid in memory,
and a manual restart names a path anyway. Putting megabytes of base64 in the
document would only slow down every reader that wants the twenty numbers under
``result:``, and cost a 4/3 inflation for the privilege.

Primitives are stored, not the conserved variables. Conserved energy is
measured from its fluid's datum, and the datum moves between runs --- the
mesher derives it from each design --- so a conserved field written by one run
would be quietly misread by the next. Pressure, temperature and velocity cross
unchanged.

The critical indices of each block are stored with it: its ends and every patch
boundary, per dimension. A remesh moves a leading edge or a tip gap relative to
the ends of its block, and a field stretched end to end would put the flow that
was at the edge a node or two away from it. Holding those indices fixed is what
ember already does from grid to grid; the file only has to carry the source
side. Where they are missing or the topology does not match, the field is
stretched end to end as it always was, because a restart is a guess and a
slightly misplaced one is still worth having.

Alongside them sits a stamp: a digest of the design the field solves. It
records provenance and gates nothing here, because applying a field is asking
whether it is a useful place to start and the answer is usually yes even when
the design has moved. The strict question --- is this field the solution to
*this* config --- is asked by :func:`turbigen._run.pipeline.reconstruct` before it will write an
answer down, and by nobody else.
"""

import dataclasses
import hashlib
import json
import logging
from pathlib import Path

import ember.block_util
import numpy as np

logger = logging.getLogger("turbigen")

RESTART_NAME = "restart.npz"
"""What a run calls the flow field it leaves behind, for a `restart:` to name."""

STATE = ember.block_util.STATE
"""What is stored per block: ember's own transfer variables, all dimensional.

Taken from ember rather than restated, so a field written here is exactly what
:meth:`ember.grid.Grid.interp_from_arrays` expects to be handed back.
"""

STAMP_KEY = "design_stamp"
"""Where the provenance hash sits in the archive, beside the block arrays."""

CRIT_KEYS = ("crit_i", "crit_j", "crit_k")
"""Suffixes of each block's critical index arrays, one per dimension."""

MESHED = (
    "fluid",
    "mean_line",
    "annulus",
    "blades",
    "spanwise",
    "mesh",
)
"""Config sections that decide what the grid is: the machine, and how it is meshed.

The mean line and its fluid as well as the shape, since the wall spacing `yplus`
asks for follows the flow. Not the operating point or the inlet profile, which act
on a grid already made.
"""

STAMPED = (*MESHED, "operating_point", "inlet_profile")
"""Config sections that decide what the stored field *is*.

Everything the grid and the flow in it depend on: the machine, the mesh it was
put on, and the conditions it was marched under. `solver` is deliberately out
--- it decides how the answer was reached and not what it is, so raising CFL or
step count must not invalidate a field --- and so are the sections that drive
the surrounding search (`iterate`, `chic`, `batch`, `database`) or only look at
the answer afterwards (`post_process`, `job`).
"""


UNSTAMPED_OPERATING_POINT = ("throttle_Kp", "throttle_Ki", "throttle_tol")
"""Operating point settings that decide how the field was reached, or whether
its pressure is recorded, not what it is, and so are left out of the stamp as
`solver` is: the throttle's gains and its tolerance. A throttled exit's
``DP_adjust`` is out too, as it says only where the controller starts."""


def design_stamp(config):
    """Return a digest of the part of `config` that determines a flow field.

    Two configs with the same stamp describe the same machine, mesh and
    operating point, so a field written under one *is* the solution to the
    other. That is a stricter question than the one :func:`apply` asks, and
    only :func:`turbigen._run.pipeline.reconstruct` asks it, for the report verb
    --- see the note there.

    Hash the *resolved* config, after `turbigen.iterate._loop.resolve`, or the two
    sides will not be comparing the same thing: resolve moves design-only knobs
    onto their targets, so an unresolved config names the guess a run started
    from rather than the viscosity it used.
    """
    subset = _sections(config, STAMPED)

    # How a throttle reaches its mass flow, not where it ends up, so out for
    # the reason `solver` is; with a throttle on, that includes the pressure it
    # starts from, which `iterate` moves from pass to pass
    point = subset.get("operating_point")
    if isinstance(point, dict):
        unstamped = UNSTAMPED_OPERATING_POINT
        if point.get("mdot_adjust") is not None:
            unstamped += ("DP_adjust",)
        subset["operating_point"] = {
            key: value for key, value in point.items() if key not in unstamped
        }

    return _digest(subset)


def mesh_stamp(config):
    """Return a digest of the part of `config` that determines its grid.

    :func:`design_stamp` without the conditions the grid is marched under, so
    that every point of a characteristic has the same one. Every setting of the
    mesher counts, a default as much as any other: a stamp that differs for no
    reason costs a mesh, and one that agrees wrongly gives the wrong grid.

    Of the *resolved* config, as for :func:`design_stamp`.
    """
    return _digest(_sections(config, MESHED))


def _sections(config, names):
    """Return the sections `names` of `config` as a dict, those it has.

    A `mesh.warp_from` is replaced by the stamp of the grid it stands for, so that a
    run and the design it was warped from can be moved, and a change to that design
    is seen.
    """
    data = config.to_dict()
    data = {key: data[key] for key in names if key in data}
    if config.mesh is not None and config.mesh.warp_from is not None:
        warped_from = mesh_stamp(warp_reference(config))
        data["mesh"] = {**data["mesh"], "warp_from": warped_from}
    return data


def warp_reference(config):
    """Return the resolved config of the design whose grid `config` is to have warped
    onto it, meshed as it generates one: any `warp_from` of its own is dropped, so
    what a file stands for never depends on another."""
    from turbigen import case
    from turbigen.iterate import _loop

    path = Path(config.mesh.warp_from)
    if not path.is_file():
        raise ValueError(f"mesh.warp_from names {path}, which does not exist.")
    found, _ = case.read(path, design=False)
    generating = dataclasses.replace(config.mesh, warp_from=None)
    if found.mesh is None or (
        dataclasses.replace(found.mesh, warp_from=None) != generating
    ):
        raise ValueError(
            f"mesh.warp_from names {path}, whose mesh: settings are not the ones "
            f"here. A warped grid has the counts and spacings of the one it came "
            f"from, so the two must agree."
        )
    return _loop.resolve(dataclasses.replace(found, mesh=generating))


def _digest(subset):
    """Return the digest of a dict of config sections."""
    # Sorted and canonically separated so the digest depends on the values and
    # not on field order or on how the dict happened to be built. `default`
    # catches numpy scalars, which `Node.to_dict` passes straight through:
    # their repr is version-dependent, where `item()` is a plain Python number.
    text = json.dumps(subset, sort_keys=True, separators=(",", ":"), default=_plain)

    return hashlib.sha256(text.encode()).hexdigest()


def _plain(value):
    """Return `value` as something json can write, for the stamp only."""
    if isinstance(value, (np.generic, np.ndarray)):
        return value.item()
    return repr(value)


def read_stamp(path):
    """Return the stamp stored at `path`, or None if it carries none.

    None means a field written before stamps existed, or by something that did
    not record one. Unknown provenance rather than bad provenance, and the
    caller is expected to treat it as the conservative case.
    """
    try:
        data = np.load(path)
    except Exception as err:
        logger.debug(f"Could not read a stamp from {path}: {err}")
        return None

    if STAMP_KEY not in data.files:
        return None

    return str(data[STAMP_KEY])


def save(path, grid, config=None):
    """Write the flow field in `grid` to `path`.

    `config` is stamped in when given, so that a later reader can tell whether
    the field is the solution to a particular design or merely a good guess at
    one. Optional because a field is worth saving either way.
    """
    arrays = {}
    for i_block, block in enumerate(grid):
        for name in STATE:
            arrays[f"b{i_block}_{name}"] = np.asarray(
                getattr(block, name), dtype=np.float32
            )
        for key, indices in zip(CRIT_KEYS, ember.block_util.critical_indices(block)):
            arrays[f"b{i_block}_{key}"] = indices

    if config is not None:
        arrays[STAMP_KEY] = np.array(design_stamp(config))

    # Uncompressed: deflating the state of a half-million cell mesh takes
    # longer than the step it was saved after, and saves only a quarter of
    # the size; `np.load` reads either, so fields written before still load.
    np.savez(path, **arrays)
    logger.debug(f"Wrote a restart field for {len(grid)} block(s) to {path}")


def apply(grid, path):
    """Write the flow field stored at `path` into `grid`, in place.

    Blocks are matched by position and interpolated in index space where the
    resolution differs, so a mesh that changed with the design is fine as long
    as its topology did not. Patch boundaries are held where they started when
    the file records them and they correspond one for one with this grid's, so
    leading edge maps to leading edge; otherwise the block is stretched end to
    end, as a field written before they were stored always was.

    **The stamp is not checked here, deliberately.** Every chained restart in
    the system is a field from a *different* design: `iterate` starts each pass
    from the last one's field, `chic` walks the operating point along a
    characteristic, and `database.warm_start` begins at a neighbour's answer.
    Refusing a mismatch would break all three. Whether a field is the solution
    to a given config is a separate and much stricter question, asked by
    whoever needs the answer rather than by everyone who wants a head start.
    """
    data = np.load(path)

    # Blocks are counted from the state arrays alone. The stamp and the
    # critical indices are not blocks, and counting them would make a field
    # look like it came from a machine with extra blocks in it.
    n_block = len(
        {
            prefix
            for prefix, _, name in (key.partition("_") for key in data.files)
            if name in STATE
        }
    )
    if n_block != len(grid):
        raise ValueError(
            f"The restart field has {n_block} block(s) but this grid has "
            f"{len(grid)}; it was written for a different machine."
        )

    for i_block, block in enumerate(grid):
        arrays = [data[f"b{i_block}_{name}"] for name in STATE]
        crit, reason = _crit_pair(data, i_block, block, arrays[0].shape)
        if crit is None:
            logger.debug(
                f"Block {i_block} of the restart field is stretched end to end: "
                f"{reason}."
            )
        ember.block_util.interp_from_arrays(block, arrays, crit=crit)

    logger.info(f"Started from the restart field in {path}")


def _crit_pair(data, i_block, block, src_shape):
    """Return the ``(src, block)`` critical indices for one block, and why not.

    None, with the reason, whenever the stored indices cannot be trusted to
    correspond to this block's: absent, malformed, or a different count in any
    dimension. That falls back to the end-to-end mapping for the whole block
    rather than one dimension of it, so a restart is either patch-aware or
    exactly what it was before.
    """
    keys = [f"b{i_block}_{key}" for key in CRIT_KEYS]
    if not all(key in data.files for key in keys):
        return None, "the file records no critical indices"

    target = ember.block_util.critical_indices(block)
    pairs = []
    for d, key in enumerate(keys):
        stored = np.asarray(data[key], dtype=np.int32)
        if (
            stored.ndim != 1
            or stored.size < 2
            or stored[0] != 0
            or stored[-1] != src_shape[d] - 1
            or np.any(np.diff(stored) <= 0)
        ):
            return None, f"its {'ijk'[d]} critical indices are malformed"
        if stored.size != target[d].size:
            return None, (
                f"it has {stored.size} critical {'ijk'[d]} indices against "
                f"{target[d].size} here"
            )
        pairs.append((stored, target[d]))

    return pairs, None
