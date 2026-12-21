"""What each post-processor extracts, as the plain data it draws from.

One :class:`~turbigen.post._plotdata.PlotData` per plot, with the parts it repeats
over: a :class:`~turbigen.post.DataPost` names its own as `data_class`,
extracts one and draws it. They are what a report saves to `post.json.gz` and
what the run browser draws from, so a field renamed here is a file format
change: see :data:`turbigen.post._report.POST_DATA_FORMAT`.
"""

import numpy as np

from turbigen.post._plotdata import PlotData


class Curve(PlotData):
    """One line on a plot, abscissa against ordinate."""

    x: np.ndarray
    y: np.ndarray


class RowSpan(PlotData):
    """Base for what a :class:`~turbigen.post.RowPlot` draws of one row at one span fraction."""

    i_row: int
    """Row the section belongs to."""

    spf: float
    """Span fraction of the section [--]."""


class Polyline(PlotData):
    """One line on a meridional view.

    Its coordinates apart rather than as `(x, r)` pairs, as a plot takes them,
    and so that each point is not a bracketed pair of its own when written out.
    """

    x: np.ndarray
    """Axial coordinate of each point [m]."""

    r: np.ndarray
    """Radius of each point [m]."""

    @classmethod
    def of(cls, xr):
        """Return the line through `xr`, `(x, r)` along the last axis."""
        xr = np.asarray(xr)
        return cls(x=xr[..., 0], r=xr[..., 1])


class AnnulusData(PlotData):
    """What :class:`~turbigen.post.AnnulusPlot` draws."""

    hub: Polyline

    casing: Polyline

    cuts: tuple[Polyline, ...]
    """Hub-to-casing line at each of the plot's `m_cut`."""

    blades: tuple[Polyline, ...]
    """Edges and diagonals of every blade row."""

    outlines: tuple[Polyline, ...]
    """Closed outline of each blade row, to shade it by."""

    ends: tuple[Polyline, ...]
    """Hub-to-casing lines closing the annulus at inlet and exit."""


class SectionSpan(RowSpan):
    """One section of a :class:`~turbigen.post.SectionsPlot`."""

    surfaces: tuple[Curve, ...]
    """Each surface of the section in conformal coordinates, ``(m', theta)``."""


class SectionsData(PlotData):
    """What :class:`~turbigen.post.SectionsPlot` draws."""

    spans: tuple[SectionSpan, ...]


CELL_QUANTA = 100
"""Quanta in the shortest cell edge of a :class:`GridPiece`: each node is
stored to within half of one, a two-hundredth of the smallest cell."""


def _quantum(x, y):
    """Return the step the nodes `x`, `y` of a piece are stored in: the
    shortest of its cell edges over :data:`CELL_QUANTA`, rounded to three
    figures so that it survives the rounding of a data file exactly."""
    P = np.stack((x, y), axis=-1)
    edges = np.concatenate(
        [np.linalg.norm(np.diff(P, axis=a), axis=-1).ravel() for a in (0, 1)]
    )
    edges = edges[edges > 0.0]
    if len(edges):
        q = edges.min() / CELL_QUANTA
    else:
        # A piece of one node, or all of them coincident
        q = 1e-6 * max(np.abs(P).max(), 1.0)
    return float(f"{q:.3g}")


def _encode(a, q):
    """Return `a` in whole steps `q`, differenced along both axes."""
    n = np.round(a / q).astype(np.int64)
    return np.diff(np.diff(n, axis=0, prepend=0), axis=1, prepend=0)


def _decode(n, q):
    """Undo :func:`_encode`."""
    return q * np.cumsum(np.cumsum(n, axis=0), axis=1).astype(float)


class GridPiece(PlotData):
    """One block of a cut grid, one passage of it, as drawn.

    Its nodes in whole steps of :attr:`quantum`, a hundredth of its shortest
    cell edge, each differenced from the node before it along `i` and then
    along `k`: a file of nearly uniform cells is then mostly small, repeated
    integers, and every cell keeps its length to a two-hundredth of the
    smallest wherever in the machine the block is. :meth:`absolute` gives the
    nodes back."""

    quantum: float
    """The step :attr:`x` and :attr:`y` count in."""

    x: np.ndarray
    """Abscissa of each node, encoded, ``(ni, nk)``: axial coordinate [m] or
    ``m'`` [--]."""

    y: np.ndarray
    """Ordinate of each node, encoded, ``(ni, nk)``: radius [m] or pitchwise
    angle [rad]."""

    pitch: float
    """Pitch of the block's row [rad], zero on a meridional surface."""

    label: str
    """Name of the block the piece was cut from."""

    @classmethod
    def of(cls, x, y, pitch=0.0, label=""):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        q = _quantum(x, y)
        return cls(
            quantum=q,
            x=_encode(x, q),
            y=_encode(y, q),
            pitch=float(pitch),
            label=str(label),
        )

    def absolute(self):
        """Return the nodes `(x, y)` as coordinates."""
        return _decode(self.x, self.quantum), _decode(self.y, self.quantum)


FIELD_STEPS = 2000
"""Steps a :class:`NodeField` is stored in over its range: a hundredth of one
of the twenty or so bands it is drawn in."""


class NodeField(PlotData):
    """A value at each node of a grid, in whole steps of :attr:`quantum`,
    differenced as a :class:`GridPiece` is and for the same reason."""

    quantum: float
    """The step :attr:`values` counts in."""

    values: np.ndarray
    """The value at each node, encoded, ``(ni, nk)``."""

    @classmethod
    def of(cls, values, span=None):
        """Return `values` encoded, for a range of `span`, their own if not
        given: that of them all, where one field is in several pieces."""
        values = np.asarray(values, dtype=float)
        span = float(np.ptp(values)) if span is None else float(span)
        q = float(f"{span / FIELD_STEPS:.3g}") or 1.0
        return cls(quantum=q, values=_encode(values, q))

    def absolute(self):
        """Return the value at each node."""
        return _decode(self.values, self.quantum)


class GridEdge(PlotData):
    """A leading or trailing edge of a row on a blade-to-blade grid."""

    row: int
    """Index of the row."""

    name: str
    """``Leading Edge`` or ``Trailing Edge``."""

    centre: np.ndarray
    """The edge, ``(m', theta)``, in the passage of the grid drawn."""

    chord: float
    """The row's chord in ``m'`` at this span, for the size of a close-up."""


class MeshSection(PlotData):
    """One blade-to-blade grid, a section or a tip gap's casing."""

    spf: float
    """Span fraction it was cut at, one on a casing [--]."""

    casing: bool
    """Whether it is a tip gap's casing rather than a section."""

    pieces: tuple[GridPiece, ...]
    """Its blocks, ``(m', theta)``."""

    edges: tuple[GridEdge, ...]
    """The edges to close in on: of every row on a section, of the gapped row
    alone on a casing."""


class MeshData(PlotData):
    """What :class:`~turbigen.post.MeshPlot` draws."""

    title: str
    """Title of the meridional view, which says what surfaces it is of."""

    meridional: tuple[GridPiece, ...]
    """The meridional view's surfaces, ``(x, r)``."""

    sections: tuple[MeshSection, ...]
    """The blade-to-blade sections, then each gapped row's casing."""


class CamberSpan(RowSpan):
    """One section of a :class:`~turbigen.post.CamberPlot`."""

    m: np.ndarray
    """Meridional distance as a fraction of meridional chord [--]."""

    chi: np.ndarray
    """Metal angle [deg]."""


class CamberData(PlotData):
    """What :class:`~turbigen.post.CamberPlot` draws."""

    spans: tuple[CamberSpan, ...]

    reference: tuple[Curve, ...]
    """The `reference_csv`, if there is one."""


class ThicknessSpan(RowSpan):
    """One section of a :class:`~turbigen.post.ThicknessPlot`."""

    s: np.ndarray
    """Camber line arc length as a fraction of its whole [--]."""

    t_s: np.ndarray
    """Suction side half of the thickness over the reference length [--]."""

    t_p: np.ndarray
    """Pressure side half of the thickness over the reference length [--]."""


class ThicknessData(PlotData):
    """What :class:`~turbigen.post.ThicknessPlot` draws."""

    spans: tuple[ThicknessSpan, ...]

    reference: tuple[Curve, ...]
    """The `reference_csv`, if there is one."""


class TriangleStation(PlotData):
    """One mean-line station of a :class:`~turbigen.post.VelocityTrianglePlot`."""

    label: str
    """Which row and end, e.g. ``Row 0 inlet``."""

    Vm: float
    """Meridional velocity [m/s]."""

    Vt: float
    """Absolute circumferential velocity [m/s]."""

    Vt_rel: float
    """Relative circumferential velocity [m/s]."""

    rotating: bool
    """Whether the row turns, so has a blade speed and a relative frame."""


class TriangleData(PlotData):
    """What :class:`~turbigen.post.VelocityTrianglePlot` draws, every station in flow order."""

    stations: tuple[TriangleStation, ...]


class ConvergenceData(PlotData):
    """What :class:`~turbigen.post.ConvergencePlot` draws, one entry per logged record."""

    step: np.ndarray
    """Step each record was logged at."""

    residual: np.ndarray
    """Residual of each conserved variable, record by conserved variable."""

    err_mass: np.ndarray
    """Mass flow error as a fraction of the mean through-flow, signed."""

    err_work: np.ndarray
    """Work coefficient as a fractional error on its final value, signed."""

    err_loss: np.ndarray
    """Loss coefficient as a fractional error on its final value, signed."""


class SurfaceSpan(RowSpan):
    """One section of a :class:`~turbigen.post.SurfacePlot`."""

    zeta: np.ndarray
    """Surface distance from the stagnation point, signed by surface, as
    :func:`~turbigen._solution.surfaces.normalise_surface_distance` gives it [--]."""

    mas: np.ndarray
    """Isentropic Mach number [--]."""

    target: tuple[Curve, ...]
    """Isentropic Mach number a `clark_profile` iterator aims each surface at,
    against surface fraction; empty if none reads this section."""

    samples: tuple[Curve, ...]
    """The points that iterator measured, as one curve; empty if none."""


class SurfaceData(PlotData):
    """What :class:`~turbigen.post.SurfacePlot` draws."""

    spans: tuple[SurfaceSpan, ...]


class WallSpan(RowSpan):
    """One section of a :class:`~turbigen.post.YplusPlot`."""

    zeta: np.ndarray
    """Surface distance from the stagnation point, signed by surface [--]."""

    yplus: np.ndarray
    """Wall distance of the first cell [--]."""


class WallData(PlotData):
    """What :class:`~turbigen.post.YplusPlot` draws."""

    spans: tuple[WallSpan, ...]


class SuctionSpan(RowSpan):
    """One section of a :class:`~turbigen.post.ShapeFactorPlot`, along its suction side."""

    zeta: np.ndarray
    """Surface distance from the stagnation point [--]."""

    mas: np.ndarray
    """Isentropic Mach number [--]."""

    h: np.ndarray
    """Kinematic shape factor [--]."""


class SuctionData(PlotData):
    """What :class:`~turbigen.post.ShapeFactorPlot` draws."""

    spans: tuple[SuctionSpan, ...]


class SpanContourBlock(PlotData):
    """One block of a blade-to-blade section, one passage of it."""

    piece: GridPiece
    """Its nodes, ``(m', theta)``, those :class:`~turbigen.post.MeshPlot` draws the grid by,
    so that a file holding both has them once."""

    field: NodeField
    """The variable contoured."""


class SpanContourSection(PlotData):
    """One saved blade-to-blade section of a :class:`~turbigen.post.SpanContourPlot`."""

    spf: float
    """Span fraction the section was cut at [--]."""

    blocks: tuple[SpanContourBlock, ...]


class SpanContourData(PlotData):
    """What :class:`~turbigen.post.SpanContourPlot` draws."""

    variable: str
    """Block property contoured."""

    sections: tuple[SpanContourSection, ...]


class TargetFigure(PlotData):
    """One figure of a :class:`~turbigen.post.SpanwiseTargetPlot`: a profile and its target."""

    spf: np.ndarray
    """Span fraction of each face the profile was measured on [--]."""

    values: np.ndarray
    """The profile measured, at each face."""

    fitted: np.ndarray
    """Whether each face is one the iterator fits its knots to."""

    knots: np.ndarray
    """Span fraction of each knot [--]."""

    target: np.ndarray
    """The target at each knot."""

    s: np.ndarray
    """Span fractions the curve through the knots is sampled at [--]."""

    curve: np.ndarray
    """The curve through the knots, at `s`."""

    measured_label: str
    """Legend entry for the profile, e.g. ``Actual``."""

    target_label: str
    """Legend entry for the target, e.g. ``Target``."""

    title: str

    xlabel: str


class TargetData(PlotData):
    """What :class:`~turbigen.post.SpanwiseTargetPlot` draws."""

    figures: tuple[TargetFigure, ...]


class SpanwiseStation(PlotData):
    """One design station of a :class:`~turbigen.post.SpanwisePlot`."""

    k: int
    """Station, indexing :attr:`turbigen._solution.cuts.Cuts.plane`."""

    i_row: int
    """Row the station belongs to."""

    spf: np.ndarray
    """Span fraction of each face [--]."""

    values: np.ndarray
    """The quantity, pitch-averaged over each face."""

    label: str
    """Axis label for the quantity, reference velocity symbol filled in."""


class SpanwiseData(PlotData):
    """What :class:`~turbigen.post.SpanwisePlot` draws."""

    variable: str
    """Quantity averaged."""

    stations: tuple[SpanwiseStation, ...]


class TraverseCut(PlotData):
    """One design station of a :class:`~turbigen.post.TraverseContourPlot`."""

    k: int
    """Station, indexing :attr:`turbigen._solution.cuts.Cuts.plane`."""

    i_row: int
    """Row the station belongs to."""

    r: np.ndarray
    """Radius of each pitchwise line of nodes [m]."""

    x: np.ndarray
    """Axial coordinate of each pitchwise line of nodes [m]."""

    t: NodeField
    """Pitchwise angle of each node [rad]."""

    field: NodeField
    """The variable contoured."""

    pitch: float
    """Blade pitch of the station's row, to repeat the passage by [rad]."""


class TraverseContourData(PlotData):
    """What :class:`~turbigen.post.TraverseContourPlot` draws."""

    variable: str
    """``Ys``, or the block property contoured."""

    stations: tuple[TraverseCut, ...]


class IterationKnob(PlotData):
    """One knob's errors over the iterations of an :class:`~turbigen.post.IterationPlot`."""

    name: str

    error: np.ndarray
    """Error at each iteration, NaN where the knob was not measured."""

    clipped: np.ndarray
    """Whether the step taken from each iteration was clipped; empty where no
    step of this knob was checked against a clip."""


class IterationPage(PlotData):
    """The knobs of one iterator that share a tolerance, drawn on one page."""

    tolerance: float
    """The tolerance they share, NaN if they have none."""

    knobs: tuple[IterationKnob, ...]


class IterationOverview(PlotData):
    """One knob on the overview page, against its own tolerance."""

    name: str

    error: np.ndarray
    """Error at each iteration, NaN where the knob was not measured."""

    tolerance: float


class IterationGroup(PlotData):
    """One iterator of an :class:`~turbigen.post.IterationPlot`."""

    iterator: str
    """Its type."""

    overview: tuple[IterationOverview, ...]
    """Its knobs with a tolerance, for the overview page."""

    pages: tuple[IterationPage, ...]


class IterationData(PlotData):
    """What :class:`~turbigen.post.IterationPlot` draws."""

    n: int
    """Number of iterations."""

    groups: tuple[IterationGroup, ...]
