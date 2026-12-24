"""Every cut of a solved grid that anything downstream reads, taken once.

The mix-out, the iterators and the report all read the flow off a handful of
surfaces: the traverse planes at each design station, the blade surfaces, the
walls, and blade-to-blade sections at the designed span fractions. Cut here,
straight after the solve, into one :class:`Cuts`, they are what every consumer
reads, so nothing cuts the grid twice and the grid can go once they exist.

A :class:`Cuts` is also what a run saves beside its config, as ``cuts.npz``,
a few megabytes against the grid's hundred, so that a report or a browser of
many designs needs no grid at all. The file is plain arrays and a manifest,
rebuilt into blocks through ember's public setters, so that it outlives the
ember it was written under.

Where the cuts are taken is :class:`CutSpec`, the ``cuts:`` key of a config:
the planes at :data:`~turbigen.machine.CUT_OFFSET` chords clear of each row and
the sections at every row's designed span fractions, unless it says otherwise.
Its span fractions are the only ones a run draws at: every plot of a row at
some span, flow or geometry, takes them from :meth:`CutSpec.section_spf`, and
an iterator measuring at a span not among them is refused as the config loads.
"""

import dataclasses
import json
import logging
from pathlib import Path

import ember.block
import ember.cut
import numpy as np

import turbigen._solution.surfaces
from turbigen.machine import CUT_OFFSET
from turbigen.node import Node
from turbigen._util import lock_fields

logger = logging.getLogger("turbigen")

CUTS_NAME = "cuts.npz"
"""The file a run saves its cuts to, beside its config."""

FORMAT = 2
"""Version of the layout of a cuts file, written into it and checked on load."""

N_SEGMENT_CUT = 50
"""Meridional points per annulus segment of a span curve through the machine."""

SPF_WALL = 1e-4
"""Closest span fraction to an endwall that a section is taken at.

On the endwall itself, and within about a millionth of span of it, the curve
lies along the blocks' end faces rather than crossing them, and ember refuses
the cut. A ten-thousandth is far enough to cut cleanly and too close to tell
apart on a contour map.
"""

STAMP_KEY = "design_stamp"
"""Key of the digest of the design the cuts were taken from."""


TIP_MARGIN = 0.15
"""How far a section is held off the span fractions of a blade's tip, as a
fraction of the tip gap.

A gap is one height in metres, so along the chord the tip wanders in span
fraction, and a section at a constant one near it passes in and out of a
gridded gap's blocks, which ember refuses to cut. The blocks reach a little past
the blade's edges, where the tip wanders a few percent of the gap further.
"""


def _off_tips(spf, machine):
    """Return span fraction `spf` moved to just below any blade tip of
    `machine` it grazes; above or below the tips it is returned as it is."""
    bands = []
    for i_row, row in enumerate(machine.rows):
        if row.tip_gap > 0.0:
            m = 2.0 * i_row + np.linspace(1.0, 2.0, 101)
            gap = row.tip_gap / machine.annulus.evaluate_span(m)
            margin = TIP_MARGIN * gap.max()
            bands.append((1.0 - gap.max() - margin, 1.0 - gap.min() + margin))
    # From the casing down, as moving below one tip may meet a lower one
    for low, high in sorted(bands, reverse=True):
        if low < spf < high:
            spf = float(max(low, SPF_WALL))
    return spf


class CutSpec(Node):
    """Where the cuts every consumer reads are taken.

    One specification for all of them, so that the mixed-out mean line, the
    errors the iterators step on and the pictures in the report are all of the
    same planes and sections.
    """

    offset: float = CUT_OFFSET
    """Distance of the traverse planes into the gap beside each row, in blade
    chords at mid-span."""

    spf: tuple[float, ...] = ()
    """Span fractions of the blade-to-blade sections, and of every plot drawn
    at a span [--]. Empty for every row's designed sections. One on an endwall
    is held off it by :data:`SPF_WALL`, and one grazing a blade's tip under a
    clearance is taken just below the tip."""

    def __post_init__(self):
        outside = [s for s in self.spf if not 0.0 <= s <= 1.0]
        if outside:
            raise ValueError(
                f"cuts.spf are span fractions, hub to casing, so each must "
                f"satisfy 0 <= spf <= 1, got {outside}."
            )

    def section_spf(self, machine):
        """Return the span fractions of the sections to cut `machine` at.

        Those of :meth:`span_fractions`, held off the tips of its blades.
        """
        asked = self.span_fractions(s for row in machine.rows for s in row.blade.spf)
        return tuple(dict.fromkeys(_off_tips(s, machine) for s in asked))

    def span_fractions(self, designed):
        """Return the span fractions to cut at, given those `designed`.

        :attr:`spf` if set, else the designed ones, each once, in order. Either
        way one on an endwall, as 0 or 1 in a config is, is held off it by
        :data:`SPF_WALL`, where ember can cut: a hub or tip section draws as
        the wall's own, near enough to be no different on a plot.
        """
        chosen = self.spf if self.spf else sorted({float(s) for s in designed})
        return tuple(
            dict.fromkeys(float(np.clip(s, SPF_WALL, 1.0 - SPF_WALL)) for s in chosen)
        )


def span_curve(annulus, spf):
    """Return the ``(n, 2)`` meridional curve at span fraction `spf` through
    the whole machine, ducts included.

    The surface a section is cut on, and the datum of its conformal coordinate
    ``m'``: one curve for every row puts them all on a single meridional scale.
    """
    m = np.linspace(0.0, annulus.m_max, annulus.n_segment * N_SEGMENT_CUT + 1)
    return annulus.evaluate_xr(m, spf)


def cut_planes(grid, machine, offset=CUT_OFFSET):
    """Return the traverse cut of `grid` at each design station.

    At :meth:`~turbigen.machine.Machine.cut_planes`, upstream of each row and
    downstream of it, in streamwise order. A plane that does not cut raises,
    naming its station, since ember's own error does not say which.
    """
    planes = []
    for i_station, xr in enumerate(machine.cut_planes(offset)):
        try:
            planes.append(_bare(ember.cut.structured_traverse(grid, xr)))
        except ValueError as err:
            raise ValueError(
                f"Could not cut the plane for station {i_station} at "
                f"{np.asarray(xr).tolist()}: {err}"
            ) from err
    return planes


def shaft_speeds(grid):
    """Return the angular velocity each row of `grid` was solved at [rad/s].

    Off the grid rather than the design, being what the solver actually ran.
    """
    return np.array([float(blocks[0].Omega) for blocks in grid.rows])


def blade_edges(grid):
    """Return, per row of an H-mesh `grid`, where its blade lies along the
    passage, ``(ile, ite)``, or None; None for every row of another mesh."""
    if not turbigen._solution.surfaces._is_h_mesh(grid):
        return [None] * len(grid.rows)
    edges = []
    for i_row in range(len(grid.rows)):
        passage, _ = turbigen._solution.surfaces.row_blocks(grid, i_row)
        limits = turbigen._solution.surfaces._blade_side_limits(passage)
        edges.append(None if limits is None else (int(limits[0]), int(limits[1])))
    return edges


def _bare(block):
    """Return a copy of `block` that owns its data and carries no patches."""
    out = block.copy(keep_patches=False)
    out.patches.clear()
    return out


def _section(grid, annulus, spf):
    """Return the blade-to-blade cut of `grid` at span fraction `spf`."""
    return [
        _bare(piece)
        for piece in ember.cut.structured_multiblock(grid, span_curve(annulus, spf))
    ]


@dataclasses.dataclass(frozen=True)
class Section:
    """A blade-to-blade cut through the whole machine at one span fraction."""

    spf: float
    """Span fraction the cut was taken at [--]."""

    pieces: tuple
    """The 2D blocks of the cut, as :func:`ember.cut.structured_multiblock`
    gives them: streamwise along the first axis, pitchwise along the second."""


@dataclasses.dataclass(frozen=True)
class Cuts:
    """The cuts of one solved grid, as :class:`CutSpec` places them.

    Every item is a 2D block that owns its data and carries no patches, its
    angular velocity the frame of the wall or the flow it was cut from. Lists
    per row are in the order the grid holds its rows.
    """

    blade: list
    """Per row, the blade surface as :func:`turbigen._solution.surfaces.cut_blade_surfs`
    gives it: a list of surfaces, or None for a row whose blade was not
    found."""

    hub: list
    """Per row, the hub pieces, one per block spanning the row and wall speed,
    :func:`turbigen._solution.surfaces.cut_hub_casing`."""

    casing: list
    """Per row, the casing pieces, those over a gridded clearance included,
    :func:`turbigen._solution.surfaces.cut_hub_casing`. The grid of the clearance's blocks
    runs straight from the blade tip to here, so over the gap this shows how
    they meet the blocks round them."""

    tip: list
    """Per row, the tip faces, :func:`turbigen._solution.surfaces.cut_blade_tips`; empty for
    a row with no gridded clearance."""

    periodic: list
    """Per row, the pitchwise-periodic surface, :func:`turbigen._solution.surfaces.cut_periodic`."""

    plane: list
    """The traverse cut at each design station, :func:`cut_planes`."""

    section: list
    """A :class:`Section` at each span fraction :meth:`CutSpec.section_spf`
    gives."""

    edges: list
    """Per row of an H mesh, the node indices ``(ile, ite)`` along its passage
    between which the blade lies, which a section of the passage keeps; None
    for a row of another mesh, or whose edges were not found. Read off the
    grid's patches when it is cut, since a cut carries none to find them by."""

    Omega: np.ndarray
    """Angular velocity each row was solved at [rad/s]."""

    def __post_init__(self):
        # Frozen stops a field being reassigned; this stops one being written
        lock_fields(self)

    @classmethod
    def from_grid(cls, grid, machine, spec=None):
        """Cut `grid`, meshed from `machine`, where `spec` says.

        A cut that fails raises: the planes and sections are where the design
        puts them, so one that misses the grid is a fault to fix rather than a
        case to handle. A diverged field still cuts, the cut being found from
        the coordinates alone.
        """
        if spec is None:
            spec = CutSpec()
        annulus = machine.annulus
        asked = spec.span_fractions(s for row in machine.rows for s in row.blade.spf)
        for spf in asked:
            if (moved := _off_tips(spf, machine)) != spf:
                logger.info(
                    f"Section at spf={spf:g} grazes a blade tip, so is cut at "
                    f"spf={moved:.4f}, just below it"
                )
        hub, casing = turbigen._solution.surfaces.cut_hub_casing(grid)

        return cls(
            blade=turbigen._solution.surfaces.cut_blade_surfs(grid),
            hub=hub,
            casing=casing,
            tip=turbigen._solution.surfaces.cut_blade_tips(grid),
            periodic=turbigen._solution.surfaces.cut_periodic(grid),
            plane=cut_planes(grid, machine, spec.offset),
            section=[
                Section(spf, tuple(_section(grid, annulus, spf)))
                for spf in spec.section_spf(machine)
            ],
            edges=blade_edges(grid),
            Omega=shaft_speeds(grid),
        )

    def save(self, path, stamp=None):
        """Write the cuts to `path` as an npz of plain arrays.

        A manifest says how the blocks nest; each block is its coordinates,
        conserved variables and laminar fraction, dimensional, and the scalars
        that place it. `stamp` is the digest of the design they were cut from,
        :func:`turbigen._run.restart.design_stamp`, for a reader to check against.
        """
        arrays = {}
        n_block = [0]

        def encode(item):
            if isinstance(item, ember.block.Block):
                key = f"b{n_block[0]}"
                n_block[0] += 1
                arrays[f"{key}/xrt"] = np.asarray(item.xrt, dtype=np.float32)
                arrays[f"{key}/conserved"] = np.asarray(
                    item.conserved, dtype=np.float32
                )
                arrays[f"{key}/fac_lam"] = np.asarray(item.fac_lam, dtype=np.float32)
                return {
                    "block": key,
                    "Omega": float(item.Omega),
                    "Nb": int(item.Nb),
                    "L_ref": float(item.L_ref),
                    "label": item.label,
                }
            if isinstance(item, Section):
                return {"spf": item.spf, "pieces": encode(list(item.pieces))}
            if isinstance(item, (list, tuple)):
                return [encode(x) for x in item]
            return item

        manifest = {
            "format": FORMAT,
            "Omega": [float(w) for w in self.Omega],
            **{
                field.name: encode(getattr(self, field.name))
                for field in dataclasses.fields(self)
                if field.name != "Omega"
            },
        }
        arrays["manifest"] = np.array(json.dumps(manifest))
        if stamp is not None:
            arrays[STAMP_KEY] = np.array(stamp)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path, fluid):
        """Read cuts written by :meth:`save`, in the equation of state `fluid`.

        The fluid is the design's, ``machine.mean_line.fluid``, as the grid was
        given it when meshed, so the file holds no equation of state of its
        own.
        """
        with np.load(path) as data:
            arrays = {key: data[key] for key in data.files}
        manifest = json.loads(str(arrays["manifest"]))
        if manifest.get("format") != FORMAT:
            raise ValueError(
                f"{path} is cuts format {manifest.get('format')}, and this "
                f"turbigen reads format {FORMAT}."
            )

        def decode(item):
            if isinstance(item, list):
                return [decode(x) for x in item]
            if isinstance(item, dict) and "block" in item:
                return _block(arrays, item, fluid)
            if isinstance(item, dict) and "pieces" in item:
                return Section(item["spf"], tuple(decode(item["pieces"])))
            return item

        return cls(
            Omega=np.array(manifest["Omega"]),
            **{
                field.name: decode(manifest[field.name])
                for field in dataclasses.fields(cls)
                if field.name != "Omega"
            },
        )

    @staticmethod
    def read_stamp(path):
        """Return the design stamp `path` was saved with, or None."""
        with np.load(path) as data:
            return str(data[STAMP_KEY]) if STAMP_KEY in data.files else None


def _block(arrays, meta, fluid):
    """Rebuild one block of a cuts file through ember's public setters."""
    key = meta["block"]
    xrt = arrays[f"{key}/xrt"]
    block = ember.block.Block(shape=xrt.shape[:-1])
    block.set_fluid(fluid)
    block.set_L_ref(meta["L_ref"])
    block.set_xrt(xrt)
    # A diverged field, which no setter would take, is left unset rather than
    # refused: its coordinates are still worth reading back, and its flow
    # raises when read, as an unsolved block's does
    conserved = arrays[f"{key}/conserved"]
    if np.all(np.isfinite(conserved)) and np.all(conserved[..., 0] > 0.0):
        block.set_conserved(conserved)
    block.set_fac_lam(arrays[f"{key}/fac_lam"])
    block.set_Omega(meta["Omega"])
    block.set_Nb(meta["Nb"])
    if meta["label"] is not None:
        block.set_label(meta["label"])
    return block


def load_beside(config_path, config, machine):
    """Return the cuts a run saved beside `config_path` for `config`, or None.

    None unless the file is there and was cut from this design: a cuts file
    beside a config that has since changed is of another machine.
    """
    import turbigen._run.restart

    path = Path(config_path).resolve().parent / CUTS_NAME
    if not path.is_file():
        return None
    if Cuts.read_stamp(path) != turbigen._run.restart.design_stamp(config):
        return None
    return Cuts.load(path, machine.mean_line.fluid)
