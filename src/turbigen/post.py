"""Post-processing.

A post-processor is a :class:`~turbigen.node.Node`, so it is configured like
any other part of the file and needs no registration or bespoke serialisation.
It *returns* figures rather than drawing into a shared document:

```python
class Post(Node):
    def report(self, config, result) -> list[Figure]
```

That is what lets one be run alone in a notebook, lets the caller decide
whether the figures become a PDF, and lets a test assert on a figure without
touching the filesystem. The package this replaces threads a `PdfPages` through
every processor, so none of those are possible.

It takes the config as well as the result, because the most useful plots
compare design intent against what was achieved, and intent lives in the
config. That is safe here only because a `Config` is frozen: the hazard in the
old interface is not reading the config but that its post-processors call
`config.apply_recamber()` and `config.undo_recamber()`, mutating the geometry
from inside a plot.
"""

import contextlib
import dataclasses
import gzip
import hashlib
import importlib.resources
import itertools
import json
import logging
import sys
from pathlib import Path
from typing import ClassVar

import ember.average
import ember.block_util
import ember.util
import numpy as np
from pykdtree.kdtree import KDTree

import turbigen.blade
import turbigen._cuts
import turbigen._util
from turbigen.node import Node
from turbigen._plotdata import PlotData, from_plain, plain, to_plain

logger = logging.getLogger("turbigen")

run_log = logging.getLogger("turbigen.run")
"""What one run produced, as :data:`turbigen._run.pipeline.run_log` records it; the
same logger, named here because this module cannot import that one."""

_STYLE = importlib.resources.files("turbigen") / "turbigen.mplstyle"
"""Shipped plotting style, applied by :func:`styled`."""

N_CHORD_PLOT = 201
"""Chordwise points to draw a curve along a blade with, clustered towards both
edges as the blade's own are."""

PLOT_STRIDE = (turbigen.blade.N_CHORD - 1) // (N_CHORD_PLOT - 1)
"""Every how many of a section's points to draw it with: the section is
evaluated at a resolution for geometry, not for a line on a page."""

PLOT_FRACTION = turbigen.blade.CHORD_FRACTION[::PLOT_STRIDE]
"""Chord fractions a curve along a blade is drawn at: every
:data:`PLOT_STRIDE`-th of the blade's own, so a camber or thickness line is
sampled where its section is, close together at the edges where it bends."""

MAS_STEP = 0.1
"""Step the isentropic Mach axis is rounded up to on a surface distribution.

Fixed at the bottom and rounded at the top rather than left to autoscale: the
distributions of several rows are read against each other, and an axis that
starts wherever a row's lowest point happened to land makes a peak look higher
on the row that stagnated harder. Zero is where the stagnation point sits and
is the one meaningful bottom.
"""

CLIP_RTOL = 1e-6
"""Relative slack on a step's size when deciding that a clip bounded it.

The stepper moves a clipped knob by exactly its clip, but the value comes back
through a config and a sum of floats, so it need only arrive within rounding.
"""

N_SPAN_ANNULUS = 10
"""Spanwise stations for the blade outline drawn on the annulus plot.

A meridional view flattens the section away, so this only has to be enough to
trace where a row sits and how it leans -- not to resolve a curve.
"""

LABELS = {
    "Ma": r"Mach Number, $\mathit{Ma}$",
    "Ma_rel": r"Relative Mach Number, $\mathit{Ma}^\mathrm{rel}$",
    "P": r"Static Pressure, $p$/Pa",
    "Po": r"Stagnation Pressure, $p_0$/Pa",
    "T": r"Static Temperature, $T$/K",
    "s": r"Specific Entropy, $s$/J kg$^{-1}$K$^{-1}$",
}
"""Axis labels for the block properties worth contouring, by attribute name."""

_SPANWISE_LABELS = {
    "Ys": r"Entropy Loss Coefficient, $Y_s$",
    "CP": r"Static Pressure, $C_p$",
    "CPo": r"Stagnation Pressure, $C_{p0}$",
    "Cho": r"Stagnation Enthalpy, $C_{h0}$",
    "Vm": r"Meridional Velocity, $V_m/{sym}$",
    "Vt": r"Circumferential Velocity, $V_\theta/{sym}$",
    "Alpha": r"Yaw Angle, $\alpha$/deg",
    "Alpha_rel": r"Relative Yaw Angle, $\alpha^\mathrm{rel}$/deg",
    "Ma": r"Mach Number, $\mathit{Ma}$",
    "Ma_rel": r"Relative Mach Number, $\mathit{Ma}^\mathrm{rel}$",
}
"""Axis labels for the quantities `SpanwisePlot` will average, by name.

Separate from `LABELS` because none of these are block properties: they are
coefficients built from a cut and a mean line, so nothing can look one up the
way `SpanContourPlot._values` looks up what it contours. ``{sym}`` is filled in
with the symbol of whatever reference velocity was available, by
`SpanwisePlot._profile`.
"""


@contextlib.contextmanager
def styled():
    """Draw with turbigen's defaults while the user's own rc still wins.

    Layers, lowest first: matplotlib's built-in defaults, turbigen's shipped
    style, then only the keys the user set explicitly in their own
    matplotlibrc. So an override behaves exactly as it would without turbigen,
    and everything left alone gets turbigen's look.

    Scoped rather than global: entering this does not disturb the matplotlib
    state a notebook caller is already working with. `write_report` wraps the
    whole report in it; a notebook running one processor by hand can do the
    same.
    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.style.core import STYLE_BLACKLIST

    with importlib.resources.as_file(_STYLE) as style_path:
        layers = [str(style_path)]

        # matplotlib has already loaded whichever rc file it found into
        # rcParams; re-apply just the lines it actually contained, so they sit
        # back on top of our style. The install default is skipped -- layering
        # it would only overwrite the style with matplotlib's own defaults --
        # and the handful of keys a style may not carry (backend and friends)
        # are dropped, since they are already in effect and warn if restated.
        user_rc = mpl.matplotlib_fname()
        default_rc = Path(mpl.get_data_path()) / "matplotlibrc"
        if user_rc and Path(user_rc) != default_rc:
            explicit = mpl.rc_params_from_file(
                user_rc, fail_on_error=False, use_default_template=False
            )
            layers.append(
                {k: v for k, v in explicit.items() if k not in STYLE_BLACKLIST}
            )

        with plt.style.context(layers):
            yield


class Post(Node):
    """Base for post-processors."""

    def report(self, config, result):
        """Return figures describing `result`.

        Parameters
        ----------
        config : Config
            The configuration that was run, for design intent.
        result : Result
            What designing and running produced.

        Returns
        -------
        list of matplotlib.figure.Figure
            Empty if there was nothing to plot, which is not an error.

        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement report(self, config, result)"
        )


class DataPost(Post):
    """Base for post-processors that compute what they draw, then draw it.

    Two steps where a `Post` has one:

    * :meth:`extract` reads the config and result and returns a
      :class:`~turbigen._plotdata.PlotData` of the physical quantities to plot,
      or None if there is nothing to plot, saying why in the log;
    * :meth:`draw` turns that into figures, reading nothing else: no config,
      no result, no file. Whatever a figure shows that depends on the design
      --- a target, a label with the reference velocity's symbol in it --- is
      in the data.

    So the data can be kept and drawn again without the run that made it, and
    a transform that is only for the picture --- folding a surface distance,
    clipping a loss at zero --- belongs in `draw`, so that what is kept does
    not depend on how it was last drawn.

    `report` is the two in sequence and is not overridden: a subclass that
    needs to draw from more than its data is a plain `Post`.
    """

    data_class: ClassVar[type] = None
    """The :class:`~turbigen._plotdata.PlotData` :meth:`extract` returns, which
    is what a file of it is read back as."""

    cosmetic_fields: ClassVar[tuple[str, ...]] = ()
    """Fields that change only how the data is drawn, never what is extracted."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "report" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} overrides report; a DataPost is drawn as "
                "draw(extract(...)), so override those instead."
            )
        names = {field.name for field in dataclasses.fields(cls)}
        unknown = [name for name in cls.cosmetic_fields if name not in names]
        if unknown:
            raise TypeError(
                f"{cls.__name__}.cosmetic_fields names {unknown}, which are not "
                "fields of it."
            )

    def extract(self, config, result):
        """Return the data to draw `result` from, or None if there is none.

        Parameters
        ----------
        config : Config
            The configuration that was run, for design intent.
        result : Result
            What designing and running produced.

        Returns
        -------
        PlotData or None
            None if there is nothing to plot, which is not an error.

        """
        raise NotImplementedError(f"{type(self).__name__} must implement extract")

    def draw(self, data):
        """Return figures of `data`, as :meth:`extract` returned it."""
        raise NotImplementedError(f"{type(self).__name__} must implement draw")

    def report(self, config, result):
        data = self.extract(config, result)
        return [] if data is None else self.draw(data)


class Curve(PlotData):
    """One line on a plot, abscissa against ordinate."""

    x: np.ndarray
    y: np.ndarray


class RowSpan(PlotData):
    """Base for what a :class:`RowPlot` draws of one row at one span fraction."""

    i_row: int
    """Row the section belongs to."""

    spf: float
    """Span fraction of the section [--]."""


class RowPlot(DataPost):
    """Base for post-processors drawing one figure per blade row, a curve per
    span fraction.

    The loop is written once here: the checks that there is something to
    draw, the loop over rows and span fractions, and leaving out a row with
    nothing drawn on it, since an empty frame in the report is worse than none
    and a legend with no lines in it warns. A subclass says what to extract
    through :attr:`~DataPost.data_class`, which holds the sections as
    ``spans``, a tuple of a :class:`RowSpan`, and the hooks `_prepare`, `_row_ready`, `_extract_span`
    and `_extras`, and how to draw it through the class variables and the
    hooks `_setup`, `_draw_span` and `_finish`.

    The data is every section drawn, in row order, each carrying its row: a
    row that could not be cut has no sections and so no figure.
    """

    title: ClassVar[str] = ""
    """Figure title, formatted with ``i_row``."""

    xlabel: ClassVar[str] = ""
    """Abscissa label."""

    ylabel: ClassVar[str] = ""
    """Ordinate label."""

    what: ClassVar[str] = ""
    """What the plot is called in a log message saying why it was skipped."""

    flow: ClassVar[bool] = False
    """Whether the plot needs a solved grid, rather than only the design.

    A march that blew up leaves a field full of NaN, which no isentropic state
    can be evaluated from, so a flow plot is skipped on the solver's own
    verdict rather than by inspecting the numbers. The convergence plot still
    draws --- a diverged run is exactly the one whose residuals someone needs
    to look at.
    """

    def extract(self, config, result):
        machine = result.machine
        rows = machine.rows if machine else ()
        if not rows or machine.annulus is None:
            logger.info(f"No blades were designed, skipping the {self.what}.")
            return None
        if self.flow and result.cuts is None:
            logger.info(f"No cuts of a solved grid, skipping the {self.what}.")
            return None
        if self.flow and result.history is not None and result.history.diverged:
            logger.info(f"The march diverged, skipping the {self.what}.")
            return None

        ctx = self._prepare(config, result)

        spans = []
        for i_row, row in enumerate(rows):
            if not self._row_ready(ctx, i_row):
                logger.info(
                    f"Could not cut the blade surface of row {i_row}, "
                    f"skipping its {self.what}."
                )
                continue

            for spf in self._spans(config, result):
                # Above a clearance gap the blade has no surface to cut, the
                # span there being trimmed off as flow rather than wall. Asked
                # for a section that is not there, say so and draw the rest.
                span = self._extract_span(config, result, ctx, i_row, spf)
                if span is None:
                    logger.info(
                        f"Row {i_row} has no blade surface at spf={spf:.2f}, "
                        "skipping that section."
                    )
                    continue
                spans.append(span)

        if not spans:
            return None
        return self.data_class(spans=spans, **self._extras(config, result))

    def draw(self, data):
        import matplotlib.pyplot as plt

        # Grouped by row, in the order extracted, which is row order
        by_row = {}
        for span in data.spans:
            by_row.setdefault(span.i_row, []).append(span)

        figures = []
        for i_row, spans in by_row.items():
            fig, ax = plt.subplots(layout="constrained")
            self._setup(ax, i_row)
            for i_spf, span in enumerate(spans):
                self._draw_span(ax, span, i_spf)
            self._finish(ax, data, spans)
            figures.append(fig)

        return figures

    @classmethod
    def from_dict(cls, data):
        # A plot of a row at some span used to choose its own; refused with
        # where the choice went, rather than as any unknown key
        if isinstance(data, dict) and "spf" in data:
            asked = list(data["spf"] or ())
            raise ValueError(
                f"{data.get('type', cls.__name__)} has no spf: every plot of a row "
                f"is drawn at the span fractions in cuts.spf"
                + (f", so move {asked} there." if asked else ".")
            )
        return super().from_dict(data)

    def _spans(self, config, result):
        """Return the span fractions to draw at: those of the cuts, one choice
        for every plot of the run, so that each draws the same sections."""
        return config.cuts.section_spf(result.machine)

    def _prepare(self, config, result):
        """Return whatever every row's figure shares, computed once; nothing
        by default."""

    def _row_ready(self, ctx, i_row):
        """Return whether row `i_row` has anything to draw from."""
        return True

    def _setup(self, ax, i_row):
        """Title, label and limit the axes of row `i_row`'s figure."""
        ax.set_title(self.title.format(i_row=i_row))
        ax.set_xlabel(self.xlabel)
        ax.set_ylabel(self.ylabel)
        ax.set_xlim(0.0, 1.0)

    def _extract_span(self, config, result, ctx, i_row, spf):
        """Return row `i_row` at span fraction `spf`, a :class:`RowSpan`, or
        None if there was no section there."""
        raise NotImplementedError(f"{type(self).__name__} must implement _extract_span")

    def _extras(self, config, result):
        """Return the fields of `data_class` other than ``spans``; none by
        default."""
        return {}

    def _draw_span(self, ax, span, i_spf):
        """Draw `span`, the `i_spf`-th of its row."""
        raise NotImplementedError(f"{type(self).__name__} must implement _draw_span")

    def _finish(self, ax, data, spans):
        """Finish a row's figure, `spans` being the row's part of `data`."""
        ax.legend()


class SectionWallPlot(RowPlot):
    """Base for row plots read off the saved blade-to-blade sections.

    What needs the flow off the wall --- the first cell's height, a boundary
    layer integrated across the passage --- exists only on a section, so these
    are drawn at the span fractions the run cut, :attr:`turbigen._cuts.Cuts.section`.
    """

    flow: ClassVar[bool] = True

    def _spans(self, config, result):
        """Return the span fractions of the saved sections."""
        return tuple(section.spf for section in result.cuts.section)

    def _prepare(self, config, result):
        """Return each section's blade walls, with y+ and the shape factor,
        keyed by span fraction."""
        # Under the law the solution was marched with, which only ember has; a
        # solver without one is read under ember's default.
        wall_law = getattr(config.solver, "wall_law", "fit")
        annulus = result.machine.annulus
        return {
            section.spf: turbigen._util.section_walls(
                section.pieces,
                turbigen._cuts.span_curve(annulus, section.spf),
                annulus,
                result.cuts.edges,
                wall_law,
            )
            for section in result.cuts.section
        }

    def _row_ready(self, ctx, i_row):
        return any(walls[i_row] is not None for walls in ctx.values())


def _blade_annulus_lines(blade):
    """Return meridional ``(x, r)`` polylines outlining a blade on the annulus.

    Four lines per row -- leading edge, trailing edge, and the two diagonals of
    the passage -- each traced hub to casing along the blade's camber surface.
    Enough to show where a row sits and how it is staggered without drawing the
    sections themselves. Ported from the annulus plot of the package this
    replaces, which had to recamber the blade first; a `Blade` is already the
    shape it will be meshed as.
    """
    spf = np.linspace(0.0, 1.0, N_SPAN_ANNULUS)

    # Chordwise position of each line at every span station: leading edge at 0,
    # trailing edge at 1, and the two diagonals crossing between them.
    m = np.stack((np.zeros_like(spf), spf, 1.0 - spf, np.ones_like(spf)))

    # The camber line takes a scalar span fraction, so the stations are walked
    # one at a time
    xr = np.stack(
        [blade.evaluate_camber(s, m=m[:, j])[:, :2] for j, s in enumerate(spf)]
    )
    # (station, line, coord) -> (line, station, coord)
    return xr.transpose(1, 0, 2)


def _blade_annulus_outline(blade):
    """Return the ``(x, r)`` outline of a blade on the annulus, closed: along
    the hub from leading to trailing edge, up that, back along the casing and
    down the leading edge. The walls are followed and not cut across, as they
    curve through a radial row."""
    s = np.linspace(0.0, 1.0, N_SPAN_ANNULUS)
    xr_hub, xr_casing = (blade.evaluate_camber(spf, m=s)[:, :2] for spf in (0.0, 1.0))
    xr_LE, _, _, xr_TE = _blade_annulus_lines(blade)
    return np.concatenate((xr_hub, xr_TE, xr_casing[::-1], xr_LE[::-1]))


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
    """What :class:`AnnulusPlot` draws."""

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


class AnnulusPlot(DataPost):
    """Meridional view of the annulus."""

    type: ClassVar[str] = "annulus"
    data_class = AnnulusData
    cosmetic_fields: ClassVar[tuple[str, ...]] = ("show_axis", "show_blades")

    m_cut: tuple[float, ...] = ()
    """Normalised meridional positions at which to draw a cut plane."""

    show_axis: bool = False
    """Draw the axis of rotation."""

    show_blades: bool = True
    """Outline each blade row with its leading and trailing edges and diagonals."""

    def extract(self, config, result):
        annulus = result.machine.annulus
        if annulus is None:
            logger.info("No annulus was designed, skipping the annulus plot.")
            return None

        # Sample the hub and casing straight from the annulus. Everything a
        # meridional view needs is a view on evaluate_xr, so nothing is added
        # to Annulus to support this: shapes wanted by one consumer belong in
        # that consumer.
        m = np.linspace(0.0, annulus.m_max, annulus.n_segment * 50 + 1)

        # A cut plane is the hub-to-casing line at one meridional position
        return AnnulusData(
            hub=Polyline.of(annulus.evaluate_xr(m, 0.0)),
            casing=Polyline.of(annulus.evaluate_xr(m, 1.0)),
            cuts=[
                Polyline.of(annulus.evaluate_xr(m_cut, [0.0, 1.0]))
                for m_cut in self.m_cut
            ],
            blades=[
                Polyline.of(xr)
                for row in result.machine.rows
                for xr in _blade_annulus_lines(row.blade)
            ],
            outlines=[
                Polyline.of(_blade_annulus_outline(row.blade))
                for row in result.machine.rows
            ],
            ends=[
                Polyline.of(annulus.evaluate_xr(m_end, [0.0, 1.0]))
                for m_end in (0.0, annulus.m_max)
            ],
        )

    def draw(self, data):
        # Imported here so that turbigen can be used without a display, and
        # without paying for matplotlib when nothing is being plotted.
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(layout="constrained")
        ax.axis("off")
        ax.axis("equal")

        for cut in data.cuts:
            ax.plot(cut.x, cut.r, "-", color="C0")

        # Blade rows, drawn before the hub and casing so those stay on top.
        if self.show_blades:
            for line in data.blades:
                ax.plot(line.x, line.r, "-", color="0.4")

        ax.plot(data.hub.x, data.hub.r, "k-")
        ax.plot(data.casing.x, data.casing.r, "k-")

        # Dotted hub-to-casing lines closing the annulus at inlet and exit.
        for end in data.ends:
            ax.plot(end.x, end.r, "k:")

        if self.show_axis:
            ax.plot(data.hub.x[[0, -1]], np.zeros(2), "k-.")

        ax.set_title("Annulus")
        return [fig]


class SectionSpan(RowSpan):
    """One section of a :class:`SectionsPlot`."""

    surfaces: tuple[Curve, ...]
    """Each surface of the section in conformal coordinates, ``(m', theta)``."""


class SectionsData(PlotData):
    """What :class:`SectionsPlot` draws."""

    spans: tuple[SectionSpan, ...]


class SectionsPlot(RowPlot):
    """Blade-to-blade sections of each row.

    Unwrapped onto the conformal ``(m', theta)`` plane exactly as the contour
    plot does it: angles and aspect ratios are preserved, so a section keeps
    the shape it has in the machine at any radius, and every row lands on one
    ``m'`` scale. The geometry is drawn as it stands; a `Blade` is already what
    it will be meshed as.
    """

    type: ClassVar[str] = "sections"
    data_class = SectionsData
    title: ClassVar[str] = "Row {i_row} Sections"
    what: ClassVar[str] = "sections plot"

    def _extract_span(self, config, result, ctx, i_row, spf):
        # The datum curve follows the section's own span, so each one sits in
        # its true conformal plane.
        xr_curve = turbigen._cuts.span_curve(result.machine.annulus, spf)
        surfaces = []
        for xrt in result.machine.rows[i_row].blade.evaluate_section(spf):
            xrt = xrt[::PLOT_STRIDE, :3]
            surfaces.append(
                Curve(
                    x=ember.util.unwrap_meridional(xr_curve, xrt[:, :2]),
                    y=xrt[:, 2],
                )
            )
        return SectionSpan(i_row=i_row, spf=spf, surfaces=surfaces)

    def _setup(self, ax, i_row):
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(self.title.format(i_row=i_row))

    def _draw_span(self, ax, span, i_spf):
        for i_surf, surface in enumerate(span.surfaces):
            ax.plot(
                surface.x,
                surface.y,
                color=f"C{i_spf}",
                label=f"spf={span.spf:.2f}" if i_surf == 0 else None,
            )

    def _finish(self, ax, data, spans):
        # Coordinate arrows below the blade, in place of the axes, framed off
        # the curves drawn
        curves = [surface for span in spans for surface in span.surfaces]
        mp_min = min(curve.x.min() for curve in curves)
        mp_max = max(curve.x.max() for curve in curves)
        th_min = min(curve.y.min() for curve in curves)
        th_max = max(curve.y.max() for curve in curves)
        span = mp_max - mp_min
        length = 0.32 * span
        gy = th_min - 0.1 * span - length
        _gnomon(ax, mp_min, gy, length, r"$m'$", r"$\theta$")
        ax.set_xlim(mp_min - 0.12 * span, mp_max + 0.05 * span)
        ax.set_ylim(gy - 0.1 * span, th_max + 0.05 * span)

        # Outside the axes on the right: the box is turned off and the gnomon
        # takes the corner, so there is nowhere clean for it inside.
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.0, 1.0),
            borderaxespad=0.0,
            frameon=False,
        )


def _arrow(ax, tail, tip, color, label=None, side=1):
    """Draw one to-scale vector in data coordinates, optionally labelled.

    annotate rather than quiver or arrow: it takes a tail and a tip straight
    from the mean line and does no scaling of its own, so the vector on the
    page is the velocity, measured against the coordinate arrows.

    A label sits at the midpoint, pushed clear of the shaft along its normal;
    `side` flips which way, for the vectors that would otherwise collide.
    """
    ax.annotate(
        "",
        xy=tip,
        xytext=tail,
        arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": 1.5},
    )
    if label is None:
        return

    dx, dy = tip[0] - tail[0], tip[1] - tail[1]
    length = np.hypot(dx, dy) or 1.0
    ax.annotate(
        label,
        xy=(0.5 * (tail[0] + tip[0]), 0.5 * (tail[1] + tip[1])),
        xytext=(side * -dy / length * 9.0, side * dx / length * 9.0),
        textcoords="offset points",
        ha="center",
        va="center",
        color=color,
        fontsize="small",
    )


def _gnomon(ax, x0, y0, length, xlabel, ylabel):
    """Draw a pair of labelled coordinate arrows in place of the axes.

    Rooted at ``(x0, y0)``, one arrow to the right and one up, both `length`
    long in data units so they read at the same scale as whatever they sit
    beside.
    """
    _arrow(ax, (x0, y0), (x0 + length, y0), "0.3")
    _arrow(ax, (x0, y0), (x0, y0 + length), "0.3")
    pad = 0.15 * length
    ax.text(x0 + length, y0 - pad, xlabel, ha="center", va="top")
    ax.text(x0 - pad, y0 + length, ylabel, ha="right", va="center")


def _spacing_steps(slices, pitches):
    """Return each cell's spacing step on planes `slices` of blocks, (x, y)
    each (ni, nk), with periods `pitches` in `y`: the largest ratio, either
    way, of its length to a neighbour's along `i` or along `k`, its length the
    mean of its two edges that way; at a face where it meets another block,
    of its first cell normal to the face to the other block's there. None for
    a slice that is not a plane of cells."""
    faces = []  # (slice, node index on the face, face node xy, normal length)
    out = []
    for n, (x, y) in enumerate(slices):
        if np.ndim(x) != 2 or min(np.shape(x)) < 2:
            out.append(None)
            continue
        P = np.stack((x, y), axis=-1).astype(float)
        di = np.linalg.norm(np.diff(P, axis=0), axis=-1)
        dk = np.linalg.norm(np.diff(P, axis=1), axis=-1)
        lengths = (0.5 * (di[:, 1:] + di[:, :-1]), 0.5 * (dk[1:] + dk[:-1]))
        log_step = np.zeros_like(lengths[0])
        with np.errstate(divide="ignore", invalid="ignore"):
            for ax, L in enumerate(lengths):
                r = np.abs(np.diff(np.log(L), axis=ax))
                before = [(0, 0), (0, 0)]
                before[ax] = (1, 0)
                after = [(0, 0), (0, 0)]
                after[ax] = (0, 1)
                log_step = np.fmax(
                    log_step, np.fmax(np.pad(r, before), np.pad(r, after))
                )
        out.append(np.nan_to_num(log_step, nan=0.0, posinf=0.0))
        # Each face's nodes but its ends, and the first edge in from each
        for side, nodes, normal in (
            ("i0", P[0, 1:-1], di[0, 1:-1]),
            ("i1", P[-1, 1:-1], di[-1, 1:-1]),
            ("k0", P[1:-1, 0], dk[1:-1, 0]),
            ("k1", P[1:-1, -1], dk[1:-1, -1]),
        ):
            faces.append((n, side, nodes, normal))
    if faces:
        pts = np.concatenate([f[2] for f in faces])
        owner = np.concatenate([np.full(len(f[2]), q) for q, f in enumerate(faces)])
        normal = np.concatenate([f[3] for f in faces])
        face_slice = np.array([f[0] for f in faces])
        # Coincident to a millionth of the extent, or to the few roundings of
        # the single precision the search is in, where that is the larger
        tol = max(
            1e-6 * float(np.ptp(pts, axis=0).max()),
            16 * float(np.finfo(np.float32).eps) * float(np.abs(pts).max()),
        )
        tree = KDTree(np.asarray(pts, dtype=np.float32))
        for q, (n, side, nodes, own) in enumerate(faces):
            if not len(nodes):
                continue
            other = np.full(len(nodes), np.nan)
            pitch = float(pitches[n] or 0.0)
            for shift in {0.0, pitch, -pitch}:
                # The nearest few, as the block's own face nodes and those of
                # its neighbours coincide
                shifted = np.asarray(nodes + [0.0, shift], dtype=np.float32)
                d, hit = tree.query(shifted, k=4, distance_upper_bound=tol)
                for c in range(d.shape[1]):
                    ok = np.isfinite(d[:, c]) & np.isnan(other)
                    ok[ok] &= face_slice[owner[hit[ok, c]]] != n
                    other[ok] = normal[hit[ok, c]]
            with np.errstate(divide="ignore", invalid="ignore"):
                across = np.abs(np.log(own / other))
            across = np.nan_to_num(across, nan=0.0, posinf=0.0)
            # Each face cell takes the larger of its two face nodes', the
            # ends of the face not matched
            node = np.concatenate(([0.0], across, [0.0]))
            cell = np.fmax(node[1:], node[:-1])
            step = out[n]
            if side == "i0":
                step[0] = np.fmax(step[0], cell)
            elif side == "i1":
                step[-1] = np.fmax(step[-1], cell)
            elif side == "k0":
                step[:, 0] = np.fmax(step[:, 0], cell)
            else:
                step[:, -1] = np.fmax(step[:, -1], cell)
    return [None if step is None else np.exp(step) for step in out]


def _step_colours(step_ok, step_max):
    """Return the norm and colour map spacing steps are shaded by: white at
    one to blue at `step_ok`, then pale to full red at `step_max` and held
    there, so a step over `step_ok` stands out at any size."""
    import matplotlib.colors

    t = (step_ok - 1.0) / (step_max - 1.0)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "step",
        [(0.0, "white"), (t, "tab:blue"), (t, "#f4a6a6"), (1.0, "tab:red")],
    )
    return matplotlib.colors.Normalize(1.0, step_max), cmap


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
    """What :class:`MeshPlot` draws."""

    title: str
    """Title of the meridional view, which says what surfaces it is of."""

    meridional: tuple[GridPiece, ...]
    """The meridional view's surfaces, ``(x, r)``."""

    sections: tuple[MeshSection, ...]
    """The blade-to-blade sections, then each gapped row's casing."""


SNAP_HALF = 0.03
"""Half-width, as a fraction of chord, of the window round an edge in which
the grid's nodes say which passage the edge is drawn in."""


def _row_shifts(machine, spf, xr_curve, slices):
    """Return the row each of `slices` is in, and the angle to turn each row
    by [rad] so that a blade-to-blade view of them all is least tall.

    `slices` is ``(m', theta)`` for each piece of a section on `xr_curve`, the
    section at `spf`. Where one row sits round the machine against the next
    means nothing in a solution with mixing planes between them, and left as
    meshed, rows that turn the flow the same way climb the page one after
    another. So each is turned until its middle is level with the first's.
    """
    n_row = len(machine.rows)
    # A mixing plane is halfway along its gap
    gaps = 2.0 * np.arange(1, n_row) + 0.5
    ends = ember.util.unwrap_meridional(
        xr_curve, machine.annulus.evaluate_xr(gaps, float(np.clip(spf, 0.0, 1.0)))
    )
    rows = [int(np.searchsorted(ends, 0.5 * (x.min() + x.max()))) for x, _ in slices]
    middle = {}
    for i_row in set(rows):
        t = [t for (_, t), i in zip(slices, rows) if i == i_row]
        middle[i_row] = 0.5 * (min(a.min() for a in t) + max(a.max() for a in t))
    datum = middle[min(middle)]
    return rows, {i_row: float(datum - m) for i_row, m in middle.items()}


class MeshPlot(DataPost):
    """Grid lines of an H or OHP mesh, meridional and blade-to-blade.

    Drawn from the cuts a run saves, so no grid is needed. The meridional view
    is the periodic surface, :func:`turbigen._util.cut_periodic`, which on an
    OHP mesh runs unbroken from inlet to outlet; on an H mesh it stops at the
    blade, whose surface fills the gap. Each blade-to-blade view is a saved
    section, :attr:`turbigen._cuts.Cuts.section`, whose lines are the grid's own
    cut at that span, its span fraction in the title, in the conformal coordinates
    ``(m', theta)`` that :class:`SpanContourPlot` draws, along the annulus line
    at that span fraction through the whole machine: a cell keeps its shape on the
    stream surface at any radius, so a radial row is not stretched out where
    its radius is large, and the grid reads directly against a contour map.
    Rows are turned to lie level with one another, :func:`_row_shifts`.
    The meridional view is drawn to scale. Every grid line, for one passage of
    each row. Then, for each row, the same blade-to-blade view closed in on
    its leading and trailing edges on each plane, and for each row with a
    gridded tip gap, the same close-ups on its casing, where the gap's own
    blocks are drawn too. A mesh of any other type draws nothing.
    """

    type: ClassVar[str] = "mesh"
    data_class = MeshData
    cosmetic_fields: ClassVar[tuple[str, ...]] = (
        "linewidth",
        "closeup",
        "debug",
        "step_max",
        "step_ok",
    )

    linewidth: float = 0.05
    """Width of the grid lines [pt]."""

    closeup: float = 0.03
    """Half-width of the square round each leading and trailing edge, as a
    fraction of the row's chord in conformal coordinates at the span drawn;
    zero for no close-ups [--]."""

    debug: bool = False
    """On the blade-to-blade views, fill each cell by its spacing step, the
    largest ratio of its length to its neighbour's along `i` or `k`, across
    the faces between blocks too, from white for none to full at
    `step_max`; and label each block."""

    step_max: float = 1.4
    """Spacing step `debug` shades a cell fully at and above; white is one,
    no step [--]."""

    step_ok: float = 1.25
    """Spacing step up to which `debug` shades from white to blue, and above
    which in red [--]."""

    def extract(self, config, result):
        if result.cuts is None:
            logger.info("No cuts of a grid, skipping the mesh plot.")
            return None
        if config.mesh is None or config.mesh.type not in ("h", "ohp"):
            logger.info("Not an H or OHP mesh, skipping the mesh plot.")
            return None

        cuts = result.cuts
        machine = result.machine
        surfaces = [surf for row in cuts.periodic for surf in row]
        title = "Meridional Grid, Periodic Surface"
        if config.mesh.type == "h":
            # The periodic faces stop at the blade, which takes over the same
            # faces between its edges
            surfaces += [surf for row in cuts.blade if row for surf in row]
            title = "Meridional Grid, Periodic and Blade Surfaces"
        meridional = [GridPiece.of(surf.x, surf.r) for surf in surfaces]

        def section(spf, xr_curve, pieces, rows, casing):
            slices = [
                (
                    ember.util.unwrap_meridional(xr_curve, piece.xrt[..., :2]),
                    np.asarray(piece.t),
                )
                for piece in pieces
            ]
            of, shift = _row_shifts(machine, spf, xr_curve, slices)
            edges = [
                dataclasses.replace(edge, centre=edge.centre + [0.0, shift[i_row]])
                for i_row in rows
                for edge in self._edges(machine, i_row, spf, xr_curve, slices)
            ]
            return MeshSection(
                spf=float(spf),
                casing=casing,
                pieces=[
                    GridPiece.of(x, y + shift[i_row], piece.pitch, piece.label)
                    for (x, y), piece, i_row in zip(slices, pieces, of)
                ],
                edges=edges,
            )

        annulus = machine.annulus
        all_rows = range(len(machine.rows))
        sections = [
            section(
                s.spf,
                turbigen._cuts.span_curve(annulus, s.spf),
                s.pieces,
                all_rows,
                False,
            )
            for s in cuts.section
        ]
        # Each row with a gridded tip gap again, on its casing: the gap's own
        # blocks run straight up to it from the blade tip, so their faces there
        # are their grid, and with the faces of the blocks round them show
        # how the gap's blocks meet the O block over the blade's outline.
        xr_casing = turbigen._cuts.span_curve(annulus, 1.0)
        sections += [
            section(1.0, xr_casing, cuts.casing[i_row], [i_row], True)
            for i_row in all_rows
            if cuts.tip[i_row]
        ]
        return MeshData(title=title, meridional=meridional, sections=sections)

    def draw(self, data):
        import matplotlib.pyplot as plt

        def figure(title, pieces, shade):
            fig, ax = plt.subplots(layout="constrained")
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(title)
            slices = [piece.absolute() for piece in pieces]
            if shade and self.debug:
                self._shade(fig, ax, slices, pieces)
            style = {"color": "k", "linewidth": self.linewidth}
            for x, y in slices:
                # Columns are lines, so this draws both families
                ax.plot(x, y, **style)
                ax.plot(x.T, y.T, **style)
            return fig

        figures = [figure(data.title, data.meridional, False)]
        for section in data.sections:
            if not section.casing:
                title = f"Blade-to-Blade Grid, spf={section.spf:.2f}"
                figures.append(figure(title, section.pieces, True))
        if self.closeup <= 0.0:
            return figures
        # Close-ups after the whole views, the sections then the casings
        for section in data.sections:
            prefix = "Tip Gap Casing " if section.casing else ""
            for edge in section.edges:
                title = f"Row {edge.row} {prefix}{edge.name}, spf={section.spf:.3f}"
                fig = figure(title, section.pieces, True)
                ax = fig.axes[0]
                half = self.closeup * edge.chord
                (x, y) = edge.centre
                ax.set_xlim(x - half, x + half)
                ax.set_ylim(y - half, y + half)
                figures.append(fig)
        return figures

    def _shade(self, fig, ax, slices, pieces):
        """Fill each cell of `slices` by its spacing step and label each
        piece, with a colour bar."""
        norm, cmap = _step_colours(self.step_ok, self.step_max)
        steps = _spacing_steps(slices, [piece.pitch for piece in pieces])
        mesh = None
        for (x, y), piece, step in zip(slices, pieces, steps):
            if step is None:
                continue
            mesh = ax.pcolormesh(
                x, y, step, norm=norm, cmap=cmap, shading="flat", rasterized=True
            )
            i, k = x.shape[0] // 2, x.shape[1] // 2
            ax.text(
                x[i, k],
                y[i, k],
                piece.label.split("_", 1)[-1],
                color="k",
                fontsize=6,
                ha="center",
                va="center",
                clip_on=True,
            )
        if mesh is None:
            return
        cbar = fig.colorbar(mesh, ax=ax, shrink=0.6, label="Spacing step", extend="max")
        ticks = np.union1d(np.linspace(1.0, self.step_max, 5), [self.step_ok])
        cbar.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
        cbar.minorticks_off()

    @staticmethod
    def _edges(machine, i_row, spf, xr_curve, slices):
        """Return a :class:`GridEdge` for each edge of row `i_row` at span
        fraction `spf`, on the slices drawn. On the blade's span, `spf` held
        to 0 to 1: a plane on an endwall can measure a hair beyond it."""
        spf = float(np.clip(spf, 0.0, 1.0))
        row = machine.rows[i_row]
        blade = row.blade
        m_edges = 2.0 * i_row + 1.0 + blade.evaluate_swept_m([0.0, 1.0], spf)
        xr = machine.annulus.evaluate_xr(m_edges, spf)
        mp = ember.util.unwrap_meridional(xr_curve, xr)
        theta = blade._surface_theta(np.array([[spf, 0.0], [spf, 1.0]])).mean(axis=-1)
        chord = abs(float(mp[1] - mp[0]))
        half = SNAP_HALF * chord
        out = []
        for name, mp_e, theta_e in zip(("Leading Edge", "Trailing Edge"), mp, theta):
            # The blade's own angle is one pitch or another from the passage
            # drawn; shifted by whole pitches onto the nodes near it
            near = [t[np.abs(x - mp_e) < half] for x, t in slices if np.ndim(x) == 2]
            near = np.concatenate([t.ravel() for t in near]) if near else []
            if len(near):
                theta_e += row.pitch * np.round((np.median(near) - theta_e) / row.pitch)
            out.append(
                GridEdge(
                    row=i_row,
                    name=name,
                    centre=np.array([float(mp_e), float(theta_e)]),
                    chord=chord,
                )
            )
        return out


def _read_reference(path):
    """Return the two columns of the CSV at `path` as a reference curve.

    A tuple of none or one :class:`Curve`, none when there is no `path` or no
    file there. Relative to the working directory, not the config: a run
    copies its config into a fresh directory, so the config's own location
    says nothing about where its data is. A file that is not there is warned
    about and skipped, since a missing overlay is no reason to lose the rest
    of a report.
    """
    if not path:
        return ()
    if not Path(path).is_file():
        logger.warning(f"No reference data at {path}, so none is drawn.")
        return ()
    data = np.loadtxt(path, delimiter=",", comments="#", ndmin=2)
    return (Curve(x=data[:, 0], y=data[:, 1]),)


def _plot_reference(ax, reference):
    """Draw each of the `reference` curves on `ax`."""
    for curve in reference:
        ax.plot(curve.x, curve.y, "k--", label="Reference")


class CamberSpan(RowSpan):
    """One section of a :class:`CamberPlot`."""

    m: np.ndarray
    """Meridional distance as a fraction of meridional chord [--]."""

    chi: np.ndarray
    """Metal angle [deg]."""


class CamberData(PlotData):
    """What :class:`CamberPlot` draws."""

    spans: tuple[CamberSpan, ...]

    reference: tuple[Curve, ...]
    """The `reference_csv`, if there is one."""


class CamberPlot(RowPlot):
    """Metal angle along the camber line of each row.

    The design-side companion to :class:`SurfacePlot`: that draws what the
    flow did with a blade, this draws the blade.

    The angle itself, in degrees, rather than a shape normalised between the
    ends. Not every camber design has such a normalised form --- a
    :class:`~turbigen.camber.CircularArc` is fixed by the end angles and says
    nothing without them --- and the one curve every shape can be drawn as is
    the angle it actually lands on. It reads directly against the metal angles
    the mean line set, and a section with no turning draws as the flat line it
    is rather than as nothing at all. The thickness wrapped around it is a
    plot of its own.
    """

    type: ClassVar[str] = "camber"
    data_class = CamberData
    cosmetic_fields: ClassVar[tuple[str, ...]] = ("normalised",)
    title: ClassVar[str] = "Row {i_row} Camber"
    xlabel: ClassVar[str] = r"Meridional Distance, $m/c_m$"
    what: ClassVar[str] = "camber plot"

    normalised: bool = False
    """Draw the angle normalised between the end angles,
    ``(chi - chi_LE) / (chi_TE - chi_LE)``, rather than in degrees."""

    reference_csv: str = ""
    """CSV of meridional fraction and the quantity drawn, to overlay for
    comparison, relative to the working directory. Empty for none."""

    def _setup(self, ax, i_row):
        super()._setup(ax, i_row)
        if self.normalised:
            ax.set_ylabel(r"Normalised Camber, $\hat{\chi}$")
        else:
            ax.set_ylabel(r"Metal Angle, $\chi$ / deg")

    def _extract_span(self, config, result, ctx, i_row, spf):
        m = PLOT_FRACTION
        camber, _ = result.machine.rows[i_row].blade._get_cam_thick(spf)
        return CamberSpan(i_row=i_row, spf=spf, m=m, chi=camber.chi(m))

    def _extras(self, config, result):
        return {"reference": _read_reference(self.reference_csv)}

    def _draw_span(self, ax, span, i_spf):
        chi = span.chi
        if self.normalised:
            chi = (chi - chi[0]) / (chi[-1] - chi[0])
        ax.plot(span.m, chi, label=f"spf={span.spf:.2f}")

    def _finish(self, ax, data, spans):
        _plot_reference(ax, data.reference)
        ax.legend()


class ThicknessSpan(RowSpan):
    """One section of a :class:`ThicknessPlot`."""

    s: np.ndarray
    """Camber line arc length as a fraction of its whole [--]."""

    t_s: np.ndarray
    """Suction side half of the thickness over the reference length [--]."""

    t_p: np.ndarray
    """Pressure side half of the thickness over the reference length [--]."""


class ThicknessData(PlotData):
    """What :class:`ThicknessPlot` draws."""

    spans: tuple[ThicknessSpan, ...]

    reference: tuple[Curve, ...]
    """The `reference_csv`, if there is one."""


class ThicknessPlot(RowPlot):
    """Thickness distribution along the camber line of each row.

    The companion to :class:`CamberPlot`, drawing the other half of a section.
    Total thickness, both surfaces summed, which is what the blade is built
    with: a :class:`~turbigen.thickness.Taylor` hangs its `t_max` off each
    side of the camber line, so it peaks here at twice that, while its `t_TE`
    is already the total. A distribution that differs between the surfaces
    draws each one's half instead, doubled to the same scale, as two lines in
    the span's style and no total: their sum sits between them and says
    nothing more. Taken from the distribution itself, so a round trailing
    edge, which the blade puts on afterwards, does not appear.
    """

    type: ClassVar[str] = "thickness"
    data_class = ThicknessData
    title: ClassVar[str] = "Row {i_row} Thickness"
    xlabel: ClassVar[str] = r"Camber Line Arc Length, $s$"
    ylabel: ClassVar[str] = r"Thickness, $t/\ell_\mathrm{ref}$"
    what: ClassVar[str] = "thickness plot"

    reference_csv: str = ""
    """CSV of camber line arc length fraction and total thickness over the
    reference length, to overlay for comparison, relative to the working
    directory. Empty for none."""

    def _extract_span(self, config, result, ctx, i_row, spf):
        s = PLOT_FRACTION
        _, thickness = result.machine.rows[i_row].blade._get_cam_thick(spf)
        t_s, t_p = thickness.thick_both(s)
        return ThicknessSpan(i_row=i_row, spf=spf, s=s, t_s=t_s, t_p=t_p)

    def _extras(self, config, result):
        return {"reference": _read_reference(self.reference_csv)}

    def _draw_span(self, ax, span, i_spf):
        s, t_s, t_p = span.s, span.t_s, span.t_p
        label = f"spf={span.spf:.2f}"
        if np.allclose(t_s, t_p):
            ax.plot(s, t_s + t_p, color=f"C{i_spf}", label=label)
        else:
            ax.plot(s, 2.0 * t_s, color=f"C{i_spf}", label=label)
            ax.plot(s, 2.0 * t_p, color=f"C{i_spf}")

    def _finish(self, ax, data, spans):
        _plot_reference(ax, data.reference)
        ax.set_ylim(bottom=0.0)
        ax.legend()


class TriangleStation(PlotData):
    """One mean-line station of a :class:`VelocityTrianglePlot`."""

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
    """What :class:`VelocityTrianglePlot` draws, every station in flow order."""

    stations: tuple[TriangleStation, ...]


class VelocityTrianglePlot(DataPost):
    """Mean-line velocity triangles at inlet and exit of each row.

    Drawn from the mean line alone, so this is the one flow plot that has
    something to show at every pipeline depth -- a design that never meshed
    still has its triangles.

    The triangles are to scale against each other but carry no annulus or blade
    geometry: meridional velocity runs along x, swirl along y, and the stations
    are spread along x by a fixed pitch so neighbours do not overlap. The
    absolute velocity is C0 and the relative velocity C1; blade speed closes
    the two, tip to tip, and is only drawn where the row rotates.
    """

    type: ClassVar[str] = "triangle"
    data_class = TriangleData

    def extract(self, config, result):
        mean_line = result.machine.mean_line if result.machine else None
        if mean_line is None or not mean_line.n_row:
            logger.info("No mean line, skipping the velocity triangle plot.")
            return None

        # Every station, in streamwise order: inlet then exit of each row.
        stations = []
        for i_row in range(mean_line.n_row):
            row = mean_line[:, i_row]
            for i_end, label in ((0, "inlet"), (1, "exit")):
                st = row[i_end]
                stations.append(
                    TriangleStation(
                        label=f"Row {i_row} {label}",
                        Vm=float(st.Vm),
                        Vt=float(st.Vt),
                        Vt_rel=float(st.Vt_rel),
                        rotating=abs(float(st.Omega)) > 0.0,
                    )
                )
        return TriangleData(stations=stations)

    def draw(self, data):
        import matplotlib.pyplot as plt

        stations = data.stations

        # One pitch for every gap, wide enough that the longest triangle clears
        # its neighbour. Meridional velocity is the only thing that reaches
        # along x, and it is never negative on a mean line.
        Vm = np.array([st.Vm for st in stations])
        pitch = 1.15 * Vm.max()

        # A row of triangles is a wide plot: widen the figure with the station
        # count rather than let the default squeeze the labels together.
        width, height = plt.rcParams["figure.figsize"]
        width = max(width, 1.2 * len(stations))
        fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title("Velocity Triangles")

        for i_station, st in enumerate(stations):
            x0 = i_station * pitch
            vm = st.Vm
            vt = st.Vt
            vt_rel = st.Vt_rel

            # Absolute velocity from the station origin.
            _arrow(ax, (x0, 0.0), (x0 + vm, vt), "C0", r"$V$")

            # Relative velocity and the blade speed that closes onto it, drawn
            # only where the frame actually rotates. Blade speed is purely
            # tangential, so it runs from the tip of the relative vector to the
            # tip of the absolute one; its label goes on the far side so it
            # clears the two arrowheads meeting there.
            if st.rotating:
                _arrow(ax, (x0, 0.0), (x0 + vm, vt_rel), "C1", r"$V^\mathrm{rel}$")
                _arrow(ax, (x0 + vm, vt_rel), (x0 + vm, vt), "k", r"$U$", side=-1)

        # annotate does not grow the data limits, so the arrows would fall
        # outside a default view. Framed from the vectors themselves.
        all_vt = np.concatenate(
            [
                [st.Vt for st in stations],
                [st.Vt_rel for st in stations],
                [0.0],
            ]
        )
        x_right = (len(stations) - 1) * pitch + Vm.max()
        y_bot = all_vt.min()

        # Station names on a single baseline below every triangle, standing in
        # for the axis that has been taken away.
        y_label = y_bot - 0.18 * pitch
        for i_station, st in enumerate(stations):
            ax.text(
                i_station * pitch + 0.5 * st.Vm,
                y_label,
                st.label,
                ha="center",
                va="top",
                fontsize="small",
            )

        # Coordinate arrows in place of the axes: meridional velocity to the
        # right, swirl up, at the same scale as everything else.
        gx = -0.7 * pitch
        _gnomon(ax, gx, y_label, 0.4 * pitch, r"$m$", r"$\theta$")

        ax.set_xlim(gx - 0.1 * pitch, x_right + 0.15 * pitch)
        ax.set_ylim(y_label - 0.15 * pitch, all_vt.max() + 0.15 * pitch)

        return [fig]


class ConvergenceData(PlotData):
    """What :class:`ConvergencePlot` draws, one entry per logged record."""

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


class ConvergencePlot(DataPost):
    """Residuals and integral errors over the course of a march."""

    type: ClassVar[str] = "convergence"
    data_class = ConvergenceData
    cosmetic_fields: ClassVar[tuple[str, ...]] = ("semilogy",)

    semilogy: bool = True
    """Draw the size of each integral error on a log scale from 0.01% to 100%,
    rather than its signed value on a linear one.
    Steady convergence is then a straight line, and the floor it settles on
    reads directly."""

    def extract(self, config, result):
        history = result.history
        if history is None:
            logger.info("No solution was marched, skipping the convergence plot.")
            return None
        if history.i_log < 0:
            logger.info("The march logged no records, skipping the convergence plot.")
            return None

        # All three errors as a fraction, so they read on one scale against one
        # question: how far is each integral quantity from where the march left
        # it? The mass error is already a fraction of the mean through-flow;
        # work and loss are referred to their own final value, (x / x[-1] - 1),
        # so a settled march sits on zero. The residuals carry the absolute
        # story; these say how close to done it is. They are drawn in percent.
        final_psi = history.psi[-1] or 1.0
        final_zeta = history.zeta[-1] or 1.0

        # A history arrives trimmed to the records actually written, so there
        # is no NaN tail to slice off here.
        return ConvergenceData(
            step=history.i_step,
            residual=history.residual,
            err_mass=history.err_mdot,
            err_work=history.psi / final_psi - 1.0,
            err_loss=history.zeta / final_zeta - 1.0,
        )

    def draw(self, data):
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker

        steps = data.step

        fig_resid, ax = plt.subplots(layout="constrained")
        names = ("rho", "rhoVx", "rhoVr", "rhorVt", "rhoe")
        for i_var, name in enumerate(names):
            ax.semilogy(steps, data.residual[:, i_var], label=name)
        ax.set_xlabel("Step")
        ax.set_ylabel("Residual")
        ax.set_title("Convergence History")
        ax.legend()

        panels = (
            (data.err_mass, r"Mass Error, $\varepsilon/\%$"),
            (data.err_work, r"Work Error, $\psi/\%$"),
            (data.err_loss, r"Loss Error, $\zeta/\%$"),
        )

        # The title names the quantity and its unit, so no ordinate label
        fig_error, axs = plt.subplots(1, 3, layout="constrained")
        for axi, (y, title) in zip(axs, panels):
            axi.set_title(title)
            axi.set_xlabel("Step")
            y = 100.0 * y

            # A fixed four decades, so marches compare panel to panel and run
            # to run. Exact zeros, as the final work and loss are by
            # construction, are left out rather than clipped onto the axis.
            if self.semilogy:
                size = np.abs(y)
                axi.semilogy(steps, np.where(size > 0.0, size, np.nan))
                axi.set_ylim(1e-2, 100.0)
                axi.yaxis.set_minor_locator(mticker.NullLocator())
                if steps[-1] > steps[0]:
                    axi.set_xlim(steps[0], steps[-1])
                continue

            axi.plot(steps, y)

            # Symmetric about zero so the approach reads by eye, autoscaled to
            # the swing but never tighter than +-2%: a converged trace should
            # look flat, not fill the panel.
            finite = np.abs(y)[np.isfinite(y)]
            span = max(1.05 * float(finite.max()), 2.0) if finite.size else 2.0
            axi.set_ylim(-span, span)

            # Integer percentages, symmetric: -2 -1 0 1 2 at the floor, and a
            # coarser integer step once the swing outgrows it.
            axi.yaxis.set_major_locator(
                mticker.MaxNLocator(nbins=4, integer=True, symmetric=True)
            )

            # A march short enough to log once has nothing to span, and asking
            # for a zero-width axis is an error rather than an empty plot.
            if steps[-1] > steps[0]:
                axi.set_xlim(steps[0], steps[-1])

        return [fig_resid, fig_error]


def _matching(config, cls, i_row, spf):
    """Return the first iterator of `cls` reading this row and span, or None."""
    for iterator in config.iterate.correct:
        if (
            isinstance(iterator, cls)
            and iterator.i_row == i_row
            # Within the wall offset: an iterator at 0 or 1 reads the section
            # the cuts hold just off that wall
            and np.isclose(
                iterator.spf, spf, rtol=0.0, atol=1.01 * turbigen._cuts.SPF_WALL
            )
        ):
            return iterator
    return None


def _clark_profile(config, result, i_row, spf, mas):
    """Return what a `clark_profile` iterator is aiming this section at.

    Two tuples of :class:`Curve`, both in isentropic Mach number: the target
    on each surface, and the samples the iterator measured, one curve of them
    or none. Both empty if no `clark_profile` reads this section.

    Two curves rather than one, and no straight lines: a
    :class:`~turbigen.iterate.ClarkProfile` shapes both surfaces against
    :mod:`turbigen._clark`, so what it aims at is drawn by asking the iterator
    for its own target rather than by rebuilding one here. A plot that drew a
    curve of its own would be free to contradict the design it describes.

    The samples are marked at one point per shape-space coefficient and per
    surface --- which is where that coefficient does the most to the blade,
    and so the part of the gap between the two curves it answers for.

    **The circles sit on a slightly different abscissa from the line.** These
    axes are `normalise_surface_distance`, measured from the flow's stagnation
    point; a `ClarkProfile` measures from the geometric leading edge, which is
    what Clark's `z` means and what keeps a target still while the thickness
    under it moves. The two differ by where the flow attached --- about a per
    cent of surface on the case this was checked against, and visible only
    near the nose. Drawn at the measured `z` regardless, because these are
    meant to be the numbers the errors were formed from rather than points
    that merely sit on the drawn line.
    """
    from turbigen.iterate import ClarkProfile
    from turbigen._loading import measure_clark_profile

    profile = _matching(config, ClarkProfile, i_row, spf)
    if profile is None:
        return (), ()

    ma_TE = 0.5 * (mas[0] + mas[-1])
    if not ma_TE:
        return (), ()

    thickness = profile._section(config).thickness

    # The target on its own abscissa, which is the surface fraction of each
    # side separately -- the two surfaces are not the same length, so one grid
    # of `z` does not serve both.
    drawn = np.linspace(0.0, 1.0, 201)
    targets = tuple(
        Curve(x=drawn, y=target * ma_TE)
        for target in profile.target(np.stack((drawn, drawn)), result.machine)
    )

    # Measured the same way the iterator measures, rather than read off the
    # curves above.
    # The control points are fractions of the camber line's arc length, and
    # the surfaces are measured against meridional distance
    m_ctl = result.machine.rows[i_row].blade.evaluate_m_of_s(spf, thickness.s_ctl)
    measured = measure_clark_profile(result, i_row, spf, m_ctl)
    if measured is None:
        return targets, ()

    return targets, (Curve(x=measured.z.ravel(), y=measured.fac.ravel() * ma_TE),)


def _draw_clark_profile(ax, span, color):
    """Draw the `clark_profile` target and samples of a :class:`SurfaceSpan`."""
    for target in span.target:
        ax.plot(target.x, target.y, linestyle="--", color=color, linewidth=1.0)
    if span.target:
        label = f"target, spf={span.spf:.2f}"
        ax.plot([], [], linestyle="--", color=color, label=label)

    for samples in span.samples:
        ax.plot(
            samples.x,
            samples.y,
            linestyle="none",
            marker="o",
            markerfacecolor="none",
            color=color,
            label=f"samples, spf={span.spf:.2f}",
        )


class SurfaceSpan(RowSpan):
    """One section of a :class:`SurfacePlot`."""

    zeta: np.ndarray
    """Surface distance from the stagnation point, signed by surface, as
    :func:`~turbigen._util.normalise_surface_distance` gives it [--]."""

    mas: np.ndarray
    """Isentropic Mach number [--]."""

    target: tuple[Curve, ...]
    """Isentropic Mach number a `clark_profile` iterator aims each surface at,
    against surface fraction; empty if none reads this section."""

    samples: tuple[Curve, ...]
    """The points that iterator measured, as one curve; empty if none."""


class SurfaceData(PlotData):
    """What :class:`SurfacePlot` draws."""

    spans: tuple[SurfaceSpan, ...]


class WallSpan(RowSpan):
    """One section of a :class:`YplusPlot`."""

    zeta: np.ndarray
    """Surface distance from the stagnation point, signed by surface [--]."""

    yplus: np.ndarray
    """Wall distance of the first cell [--]."""


class WallData(PlotData):
    """What :class:`YplusPlot` draws."""

    spans: tuple[WallSpan, ...]


class SuctionSpan(RowSpan):
    """One section of a :class:`ShapeFactorPlot`, along its suction side."""

    zeta: np.ndarray
    """Surface distance from the stagnation point [--]."""

    mas: np.ndarray
    """Isentropic Mach number [--]."""

    h: np.ndarray
    """Kinematic shape factor [--]."""


class SuctionData(PlotData):
    """What :class:`ShapeFactorPlot` draws."""

    spans: tuple[SuctionSpan, ...]


class SurfacePlot(RowPlot):
    """Isentropic Mach number around the blade surfaces.

    Whatever field was cut is what gets drawn: a solution, a restored one, or
    the meridional guess a mesh starts with, which is a legitimate way to look
    at a mesh. The saved blade surface holds every spanwise line, so any span
    fraction can be drawn.
    """

    type: ClassVar[str] = "surface"
    data_class = SurfaceData
    title: ClassVar[str] = "Row {i_row} Surface Distribution"
    xlabel: ClassVar[str] = r"Normalised Surface Distance, $|\zeta|$"
    ylabel: ClassVar[str] = r"Isentropic Mach Number, $\mathit{Ma}_s$"
    what: ClassVar[str] = "surface distribution plot"
    flow: ClassVar[bool] = True

    def _prepare(self, config, result):
        return result.cuts.blade

    def _row_ready(self, ctx, i_row):
        return ctx[i_row] is not None

    def _extract_span(self, config, result, ctx, i_row, spf):
        cut = turbigen._util.blade_section(result, i_row, spf)
        if cut is None:
            return None
        zeta, mas = turbigen._util.surface_distribution(cut, result.machine, i_row, spf)

        target, samples = _clark_profile(config, result, i_row, spf, mas)
        return SurfaceSpan(
            i_row=i_row, spf=spf, zeta=zeta, mas=mas, target=target, samples=samples
        )

    def _draw_span(self, ax, span, i_spf):
        # Folded onto the positive axis, so both surfaces run from the
        # stagnation point at zero out to the trailing edge at one and can be
        # read against each other directly.
        (line,) = ax.plot(np.abs(span.zeta), span.mas, label=f"spf={span.spf:.2f}")
        _draw_clark_profile(ax, span, line.get_color())

    def _finish(self, ax, data, spans):
        # Off the data rather than the autoscaled bound, which carries a
        # margin -- so the top is a round number the curve reaches, not a
        # round number plus five per cent. Everything drawn counts, targets
        # included: an axis that cut off the curve being iterated towards
        # would hide exactly the gap the plot is for.
        ys = [span.mas for span in spans]
        ys += [curve.y for span in spans for curve in span.target + span.samples]
        finite = np.concatenate([np.ravel(y) for y in ys])
        finite = finite[np.isfinite(finite)]
        top = float(finite.max()) if finite.size else 0.0
        if top > 0.0:
            ax.set_ylim(0.0, np.ceil(top / MAS_STEP) * MAS_STEP)
        ax.legend()


class YplusPlot(SectionWallPlot):
    """y+ around the blade surfaces, as the wall function saw it."""

    type: ClassVar[str] = "yplus"
    data_class = WallData
    title: ClassVar[str] = "Row {i_row} Wall $y^+$"
    xlabel: ClassVar[str] = r"Normalised Surface Distance, $|\zeta|$"
    ylabel: ClassVar[str] = r"Wall Distance, $y^+$"
    what: ClassVar[str] = "y+ plot"

    def _extract_span(self, config, result, ctx, i_row, spf):
        walls = ctx[spf][i_row]
        if walls is None:
            return None
        wall, yplus, _ = walls

        # Placed on the same abscissa as the surface distribution, so the two
        # read against each other.
        zeta, _ = turbigen._util.surface_distribution(wall, result.machine, i_row, spf)
        return WallSpan(i_row=i_row, spf=spf, zeta=zeta, yplus=yplus)

    def _draw_span(self, ax, span, i_spf):
        ax.plot(np.abs(span.zeta), span.yplus, label=f"spf={span.spf:.2f}")

    def _finish(self, ax, data, spans):
        ax.set_ylim(bottom=0.0)
        ax.legend()


class ShapeFactorPlot(SectionWallPlot):
    """Kinematic boundary layer shape factor along the suction surfaces."""

    type: ClassVar[str] = "shape_factor"
    data_class = SuctionData
    cosmetic_fields: ClassVar[tuple[str, ...]] = ("line",)
    title: ClassVar[str] = "Row {i_row} Suction Side Boundary Layer Shape Factor"
    xlabel: ClassVar[str] = r"Normalised Surface Distance, $|\zeta|$"
    ylabel: ClassVar[str] = r"Kinematic Shape Factor, $H = \delta^*/\theta$"
    what: ClassVar[str] = "shape factor plot"

    line: bool = False
    """Draw the linear target from behind the shock to the trailing edge,
    :func:`~turbigen._util.shape_factor_line`, with the points at a third and
    two thirds of the way along it, and give the subsonic Mach smoothness area,
    :func:`~turbigen._util.mach_smoothness`, in the legend."""

    def _extract_span(self, config, result, ctx, i_row, spf):
        walls = ctx[spf][i_row]
        if walls is None:
            return None
        wall, _, H = walls
        zeta, mas, h = turbigen._util.suction_surface(
            wall, H, result.machine, i_row, spf
        )
        return SuctionSpan(i_row=i_row, spf=spf, zeta=zeta, mas=mas, h=h)

    def _draw_span(self, ax, span, i_spf):
        zeta, mas, h = span.zeta, span.mas, span.h
        label = f"spf={span.spf:.2f}"
        if self.line:
            area, _, _ = turbigen._util.mach_smoothness(zeta, mas)
            label += rf", $\Delta A_{{sb}}={area:.2g}$"
        (curve,) = ax.plot(zeta, h, label=label)
        if self.line:
            (z0, h0), (z1, h1) = turbigen._util.shape_factor_line(zeta, mas, h)
            color = curve.get_color()
            ax.plot([z0, z1], [h0, h1], "--", color=color)
            frac = np.array([1.0, 2.0]) / 3.0
            ax.plot(z0 + frac * (z1 - z0), h0 + frac * (h1 - h0), "o", color=color)

    def _finish(self, ax, data, spans):
        # Reference trailing edge shape factor, H_TE = 2.2
        ax.axhline(2.2, color="0.5", lw=0.5, zorder=0)
        ax.set_ylim(1.0, 3.0)
        ax.legend()


class SpanContourBlock(PlotData):
    """One block of a blade-to-blade section, one passage of it."""

    piece: GridPiece
    """Its nodes, ``(m', theta)``, those :class:`MeshPlot` draws the grid by,
    so that a file holding both has them once."""

    field: NodeField
    """The variable contoured."""


class SpanContourSection(PlotData):
    """One saved blade-to-blade section of a :class:`SpanContourPlot`."""

    spf: float
    """Span fraction the section was cut at [--]."""

    blocks: tuple[SpanContourBlock, ...]


class SpanContourData(PlotData):
    """What :class:`SpanContourPlot` draws."""

    variable: str
    """Block property contoured."""

    sections: tuple[SpanContourSection, ...]


def _levels(fields, n_level, clip_percentile):
    """Return rounded band edges for `fields`, and the ``extend`` for them.

    The range is taken from the ``clip_percentile``--``100 - clip_percentile``
    span of the pooled field, not its raw extremes, then rounded outward to a
    nice step, at most `n_level` bands. ``extend`` then reports whether any
    real value falls past the rounded edges -- which the percentile trim makes
    likely -- so the colourbar grows a triangle rather than the plot silently
    clipping.
    """
    import matplotlib.ticker as mticker

    pooled = np.concatenate([field.ravel() for field in fields])
    lo, hi = np.percentile(pooled, [clip_percentile, 100 - clip_percentile])
    levels = mticker.MaxNLocator(nbins=n_level, steps=[1, 2, 5, 10]).tick_values(lo, hi)

    below = pooled.min() < levels[0]
    above = pooled.max() > levels[-1]
    extend = {(True, True): "both", (True, False): "min", (False, True): "max"}.get(
        (below, above), "neither"
    )
    return levels, extend


class SpanContourPlot(DataPost):
    """Contours of a flow variable on each saved blade-to-blade section.

    At the span fractions the run cut, :attr:`turbigen._cuts.Cuts.section`, the
    rows turned to lie level with one another, :func:`_row_shifts`.
    """

    type: ClassVar[str] = "span_contour"
    data_class = SpanContourData
    cosmetic_fields: ClassVar[tuple[str, ...]] = (
        "n_passage",
        "n_level",
        "clip_percentile",
        "cmap",
    )

    variable: str = "Ma_rel"
    """Block property to contour, e.g. ``Ma_rel``, ``P``, ``s``."""

    n_passage: int = 2
    """Passages to draw, repeated pitchwise."""

    n_level: int = 21
    """Upper bound on the number of filled bands. The band edges are rounded to
    a sensible step, so the actual count follows from that step and the range."""

    clip_percentile: float = 1.0
    """Percentile trimmed from each end of the field before the level range is
    rounded. A stagnation cell or a corner artefact should colour one pixel,
    not rescale the whole plot; 0 disables the trim."""

    cmap: str = "viridis"
    """Colour map to fill with."""

    def extract(self, config, result):
        machine = result.machine
        annulus = machine.annulus if machine else None
        if result.cuts is None or annulus is None:
            logger.info("No cuts of a grid, skipping the span contour plot.")
            return None

        if result.history is not None and result.history.diverged:
            logger.info("The march diverged, skipping the span contour plot.")
            return None

        sections = []
        for section in result.cuts.section:
            # The curve the section was cut on, through the whole machine, and
            # the datum for the conformal coordinate. Sharing it is what puts
            # every row on a single meridional scale, with no per-block offsets
            # to reconcile.
            xr_curve = turbigen._cuts.span_curve(annulus, section.spf)

            # One or more 2D blocks per row, streamwise by pitchwise, each
            # with its own row's blade count
            values = [self._values(block) for block in section.pieces]
            span = max(v.max() for v in values) - min(v.min() for v in values)
            slices = [
                (
                    ember.util.unwrap_meridional(xr_curve, block.xrt[..., :2]),
                    np.asarray(block.t),
                )
                for block in section.pieces
            ]
            of, shift = _row_shifts(machine, section.spf, xr_curve, slices)
            blocks = [
                SpanContourBlock(
                    piece=GridPiece.of(x, t + shift[i_row], block.pitch, block.label),
                    field=NodeField.of(v, span),
                )
                for (x, t), i_row, block, v in zip(slices, of, section.pieces, values)
            ]
            sections.append(SpanContourSection(spf=section.spf, blocks=blocks))

        return SpanContourData(variable=self.variable, sections=sections)

    def draw(self, data):
        import matplotlib.pyplot as plt

        figures = []
        for section in data.sections:
            # Every block and every repeated passage shares one set of levels.
            # Contoured as they came they would each get their own, and the
            # colours either side of a mixing plane would mean different
            # things. Only theta moves between passages, so the conformal
            # coordinate and the field are shared by every copy.
            fields = [block.field.absolute() for block in section.blocks]
            passages = []
            for block, values in zip(section.blocks, fields):
                mp, t = block.piece.absolute()
                for i in range(self.n_passage):
                    passages.append((mp, t + i * block.piece.pitch, values))
            levels, extend = _levels(
                fields,
                self.n_level,
                self.clip_percentile,
            )
            title = f"spf={section.spf:.2f}"
            figures.append(
                self._draw(plt, passages, levels, extend, title, data.variable)
            )

        return figures

    def _draw(self, plt, passages, levels, extend, title, variable):
        """Contour every passage of every row, on one set of axes.

        The whole machine in one frame, ducts included: rows drawn apart could
        not be read against one another, and where a wake leaves one row and
        arrives at the next is a thing the plot exists to show.
        """
        fig, ax = plt.subplots(layout="constrained")

        for mp, passage_theta, values in passages:
            filled = ax.contourf(
                mp, passage_theta, values, levels=levels, cmap=self.cmap, extend=extend
            )

            # Filled bands are drawn as separate polygons, so a vector backend
            # leaves a hairline of background between them. Giving each band an
            # edge in its own colour closes the seam.
            filled.set_edgecolor("face")
            filled.set_linewidth(0.05)

        # Equal aspect is not decoration: m' and theta are both dimensionless,
        # and scaling them alike is what makes the plane conformal, so a
        # section keeps the shape it has in the machine. Nothing is clipped, so
        # the limits are whatever was drawn and matplotlib finds them itself.
        ax.set_aspect("equal")

        # The plane carries its own scale -- m' and theta are dimensionless and
        # drawn conformal -- so the frame, ticks and axis labels only take room
        # from the field. The colourbar is the only quantitative key kept.
        ax.axis("off")
        ax.set_title(title)
        fig.colorbar(filled, label=LABELS.get(variable, variable), shrink=0.8)

        return fig

    def _values(self, block):
        """Return the variable to contour, as an array over `block`."""
        try:
            return np.asarray(getattr(block, self.variable))
        except AttributeError:
            raise ValueError(
                f"An ember block has no property {self.variable!r} to contour; "
                f"try one of {sorted(LABELS)}."
            ) from None


def _cut_spf(cut):
    """Return face-centred span fraction along a structured cut.

    A cut is not a patch, so `ember`'s own `spf` is out of reach and the span
    is measured from the cut's own meridional line: normalised arc length hub
    to casing. Face-centred, because everything `ember.average` returns is,
    and a profile plotted against nodal span would be off by half a cell.
    """
    # Index 0 of the cut runs meridionally and index 1 in theta, so any
    # constant-theta line carries the whole meridional extent.
    xr = np.asarray(cut.xrt[:, 0, :2])
    arc = np.concatenate(
        [[0.0], np.cumsum(np.sqrt((np.diff(xr, axis=0) ** 2).sum(axis=-1)))]
    )
    spf = arc / arc[-1]
    return 0.5 * (spf[:-1] + spf[1:])


_TARGET_LABELS = {
    "spanwise_work": r"Work Coefficient Offset, $\psi - \psi_\mathrm{ml}$",
    "spanwise_swirl": r"Angular Momentum Offset, $\Delta(rV_\theta)/r V_m$",
    "Vm": r"Meridional Velocity Shape, $V_m$ [knot units]",
    "rVt": r"Angular Momentum Offset, $\Delta(rV_\theta)/r V_m$",
}
"""Axis labels for what each spanwise iterator measures."""


class TargetFigure(PlotData):
    """One figure of a :class:`SpanwiseTargetPlot`: a profile and its target."""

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
    """What :class:`SpanwiseTargetPlot` draws."""

    figures: tuple[TargetFigure, ...]


class SpanwiseTargetPlot(DataPost):
    """Target against actual for every spanwise iterator.

    For spanwise_work and spanwise_swirl, one figure per iterator: what it
    measures along its row's outlet, as an offset from the mean line, and the
    target it drives the knots to. That target is the configured shape moved
    by the whole span's mean, as :meth:`~turbigen.iterate._OutletIterator.measure`
    explains, so a converged run sits on the line drawn. Faces the fit leaves
    out are drawn faint.

    For spanwise_inflow, one figure per station and profile it copies: the CFD
    profile against the curve through the station's knots.

    Measured by the iterators themselves, so the plot and the error they step
    on cannot disagree.
    """

    type: ClassVar[str] = "spanwise_targets"
    data_class = TargetData

    def extract(self, config, result):
        from turbigen import _spancurve, iterate

        kinds = (iterate._OutletIterator, iterate.SpanwiseInflow)
        iterators = [it for it in config.iterate.correct if isinstance(it, kinds)]
        if not iterators:
            logger.info("No spanwise iterators, skipping their plot.")
            return None

        if result.cuts is None or result.machine is None:
            logger.info("No cuts of a solved grid, skipping the spanwise target plot.")
            return None

        if result.history is not None and result.history.diverged:
            logger.info("The march diverged, skipping the spanwise target plot.")
            return None

        s = np.linspace(0.0, 1.0, 201)

        def draw(knots, profile, values, line, labels, title, xlabel):
            spf = np.asarray(profile["spf"])
            return TargetFigure(
                spf=spf,
                values=values,
                fitted=iterate._fitted_faces(knots, spf),
                knots=knots,
                target=line,
                s=s,
                curve=_spancurve.spline(knots, line)(s),
                measured_label=labels[0],
                target_label=labels[1],
                title=title,
                xlabel=xlabel,
            )

        figures = []
        for it in iterators:
            if isinstance(it, iterate._OutletIterator):
                m = it.measure(config, result)
                figures.append(
                    draw(
                        m["knots"],
                        m["profile"],
                        m["values"],
                        m["target"] + m["shift"],
                        ("Actual", "Target"),
                        f"Row {it.i_row} {it.type}",
                        _TARGET_LABELS[it.type],
                    )
                )
                continue

            for k, field in it._owned(config):
                profile, values = it.measure(config, result, k, field)
                nominal = np.asarray(getattr(config.spanwise.stations[k], field))
                figures.append(
                    draw(
                        iterate._knots(config, k // 2),
                        profile,
                        values,
                        nominal,
                        ("CFD", "Design"),
                        f"Station {k} {field}",
                        _TARGET_LABELS[field],
                    )
                )

        return TargetData(figures=figures)

    def draw(self, data):
        import matplotlib.pyplot as plt

        figures = []
        for f in data.figures:
            fig, ax = plt.subplots(layout="constrained")
            ax.plot(f.values, f.spf, color="C0", alpha=0.3)
            ax.plot(
                np.where(f.fitted, f.values, np.nan),
                f.spf,
                color="C0",
                label=f.measured_label,
            )
            ax.plot(f.curve, f.s, "k--", label=f.target_label)
            ax.plot(f.target, f.knots, "ko")
            ax.set_xlabel(f.xlabel)
            ax.set_ylabel("Span Fraction")
            ax.set_ylim(0.0, 1.0)
            ax.set_title(f.title)
            ax.legend()
            figures.append(fig)

        return figures


class SpanwiseStation(PlotData):
    """One design station of a :class:`SpanwisePlot`."""

    k: int
    """Station, indexing :attr:`turbigen._cuts.Cuts.plane`."""

    i_row: int
    """Row the station belongs to."""

    spf: np.ndarray
    """Span fraction of each face [--]."""

    values: np.ndarray
    """The quantity, pitch-averaged over each face."""

    label: str
    """Axis label for the quantity, reference velocity symbol filled in."""


class SpanwiseData(PlotData):
    """What :class:`SpanwisePlot` draws."""

    variable: str
    """Quantity averaged."""

    stations: tuple[SpanwiseStation, ...]


class SpanwisePlot(DataPost):
    """Pitch-averaged flow quantity against span fraction, at a design station.

    Where a row loses, rather than how much: the mixed-out mean line reduces a
    station to one number and a blade-to-blade contour shows one span fraction
    at a time, so neither can say that the loss sits in a corner or at the tip.

    Everything is referred to `result.mixed_out`, the mixed-out mean line the grid
    achieved, so the datum and the field being averaged are the same flow. A
    result that has not been mixed out yields no figures. The planes are the
    ones the mean line was mixed out on, :attr:`turbigen._cuts.Cuts.plane`.
    """

    type: ClassVar[str] = "spanwise"
    data_class = SpanwiseData

    station: tuple[int, ...] = ()
    """Stations to pitch-average at, indexing :attr:`turbigen._cuts.Cuts.plane`:
    twice the row index for its inlet, one more for its outlet."""

    variable: str = "Ys"
    """Quantity to plot: ``Ys``, ``CP``, ``CPo``, ``Cho``, ``Vm``, ``Vt``,
    ``Alpha``, ``Alpha_rel``, ``Ma`` or ``Ma_rel``."""

    def extract(self, config, result):
        machine = result.machine
        annulus = machine.annulus if machine else None
        if result.cuts is None or annulus is None:
            logger.info("No cuts of a grid, skipping the spanwise plot.")
            return None

        if result.history is not None and result.history.diverged:
            logger.info("The march diverged, skipping the spanwise plot.")
            return None

        if result.mixed_out is None:
            logger.info(
                "No mixed-out mean line to refer to, skipping the spanwise plot."
            )
            return None

        if self.variable not in _SPANWISE_LABELS:
            raise ValueError(
                f"There is no spanwise variable {self.variable!r} to plot; "
                f"try one of {sorted(_SPANWISE_LABELS)}."
            )

        stations = []
        for k in self.station:
            structured = result.cuts.plane[k]
            i_row = min(k // 2, annulus.n_row - 1)
            values, label = self._profile(structured, result.mixed_out, i_row)
            stations.append(
                SpanwiseStation(
                    k=k,
                    i_row=i_row,
                    spf=_cut_spf(structured),
                    values=values,
                    label=label,
                )
            )

        return SpanwiseData(variable=self.variable, stations=stations)

    def draw(self, data):
        import matplotlib.pyplot as plt

        figures = []
        for station in data.stations:
            fig, ax = plt.subplots(layout="constrained")
            ax.plot(station.values, station.spf)
            ax.set_xlabel(station.label)
            ax.set_ylabel("Span Fraction")
            ax.set_ylim((0.0, 1.0))
            end = "outlet" if station.k % 2 else "inlet"
            ax.set_title(
                f"{data.variable} at row {station.i_row} {end}, station {station.k}"
            )
            figures.append(fig)

        return figures

    def _profile(self, cut, mean_line, i_row):
        """Return the spanwise profile to plot, and the label for it."""
        row = mean_line[:, i_row]
        ref = mean_line.get_characteristic_station(i_row)

        def mass_avg(prop):
            return ember.average.mass_average(prop, cut, axes=(1,))

        def area_avg(prop):
            return ember.average.area_average(prop, cut, axes=(1,))

        # One reference velocity for the whole machine, so a stator profile can
        # be read against the rotor beside it. A machine that does not rotate
        # has no blade speed to scale by and falls back to the velocity of the
        # row's characteristic station, which the label then says.
        U_ref = float(np.max(np.abs(mean_line.U)))
        sym = "U"
        if not U_ref > 0.0:
            U_ref = float(ref.V)
            sym = "V"

        # Which end of the row sets the scale, on the mean line's own reading
        # of what the row does to the flow.
        is_compressor = float(row.P[1]) > float(row.P[0])
        dP = (
            float(row.Po_rel[0]) - float(row.P[0])
            if is_compressor
            else float(row.Po_rel[1]) - float(row.P[1])
        )

        if self.variable == "Ys":
            values = (
                float(row.T[1])
                * (mass_avg(cut.s) - float(row.s[0]))
                / float(ref.halfVsq_rel)
            )
        elif self.variable == "CP":
            values = (area_avg(cut.P) - float(row.Po_rel[0])) / dP
        elif self.variable == "CPo":
            values = (mass_avg(cut.Po) - float(row.Po_rel[0])) / dP
        elif self.variable == "Cho":
            values = (mass_avg(cut.ho) - float(row.ho[0])) / U_ref**2
        elif self.variable == "Vm":
            values = mass_avg(cut.Vm) / U_ref
        elif self.variable == "Vt":
            values = mass_avg(cut.Vt) / U_ref
        elif self.variable in ("Alpha", "Alpha_rel"):
            # The two quantities here that carry their own units, so they are
            # averaged and plotted as they stand rather than referred to
            # anything. Mass-weighted like the velocities, so a wake cannot
            # pull the angle around. The relative one is taken in the frame the
            # cut carries, which is the frame of the blocks it was cut from --
            # so a rotor profile is the angle its own blades see.
            values = mass_avg(getattr(cut, self.variable))
        elif self.variable in ("Ma", "Ma_rel"):
            # Dimensionless already, and in the frame the cut carries for the
            # same reason as the angles above.
            values = mass_avg(getattr(cut, self.variable))
        else:
            raise ValueError(f"Unhandled spanwise variable {self.variable!r}.")

        return values, _SPANWISE_LABELS[self.variable].replace("{sym}", sym)


def _station_plane(r, x, dt, radial):
    """Return where nodes at `r`, `x`, `dt` from the middle of the passages
    drawn lie on a station contour: looking along the axis, or for a `radial`
    cut, from outside it unrolled, arc length across and `x` up."""
    if radial:
        return r * dt, x
    return r * np.sin(dt), r * np.cos(dt)


class TraverseCut(PlotData):
    """One design station of a :class:`TraverseContourPlot`."""

    k: int
    """Station, indexing :attr:`turbigen._cuts.Cuts.plane`."""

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
    """What :class:`TraverseContourPlot` draws."""

    variable: str
    """``Ys``, or the block property contoured."""

    stations: tuple[TraverseCut, ...]


class TraverseContourPlot(DataPost):
    """Contours of a flow variable over a cut plane at a design station.

    Looking along the machine axis at the plane the mean line is reduced
    across, or radially in at one facing out across a radial exit, so where a row's loss sits --- a tip leakage vortex, a hub corner,
    a wake --- is seen over the whole passage at once, rather than as the
    pitch average :class:`SpanwisePlot` draws or one span at a time as in
    :class:`SpanContourPlot`. The cut is the one the spanwise iterators take,
    :attr:`turbigen._cuts.Cuts.plane`, so the picture is of the same flow they
    measure.
    """

    type: ClassVar[str] = "traverse_contour"
    data_class = TraverseContourData
    cosmetic_fields: ClassVar[tuple[str, ...]] = (
        "n_passage",
        "n_level",
        "clip_percentile",
        "cmap",
        "cmap_start",
    )

    station: tuple[int, ...] = (1,)
    """Stations to draw, indexing :attr:`turbigen._cuts.Cuts.plane`: twice the
    row index for its inlet, one more for its outlet. The default is the first
    row's outlet."""

    variable: str = "Ys"
    """``Ys``, the entropy rise over the row's inlet in units of its
    characteristic relative dynamic head as :class:`SpanwisePlot` takes it, or
    any block property, e.g. ``Ma_rel``, ``Po``."""

    n_passage: int = 2
    """Passages to draw, repeated pitchwise."""

    n_level: int = 21
    """Upper bound on the number of filled bands, as for :class:`SpanContourPlot`."""

    clip_percentile: float = 1.0
    """Percentile trimmed from each end of the field before the level range is
    rounded, as for :class:`SpanContourPlot`."""

    cmap: str = "cubehelix_r"
    """Colour map to fill with; reversed cubehelix by default, so that no loss
    is light and the most is dark."""

    cmap_start: float = 0.06
    """Fraction of the colour map skipped at its low end, so the lowest band is
    a light grey rather than white, and reads as part of the passage rather
    than as a hole in it."""

    def extract(self, config, result):
        machine = result.machine
        annulus = machine.annulus if machine else None
        if result.cuts is None or annulus is None:
            logger.info("No cuts of a grid, skipping the traverse contour plot.")
            return None

        if result.history is not None and result.history.diverged:
            logger.info("The march diverged, skipping the traverse contour plot.")
            return None

        if self.variable == "Ys" and result.mixed_out is None:
            logger.info(
                "No mixed-out mean line to refer Ys to, skipping the traverse "
                "contour plot."
            )
            return None

        stations = []
        for k in self.station:
            cut = result.cuts.plane[k]
            i_row = min(k // 2, annulus.n_row - 1)
            stations.append(
                TraverseCut(
                    k=k,
                    i_row=i_row,
                    # Regridded on lines of constant radius and axial
                    # position, so one of each does for a line
                    r=cut.r[:, 0],
                    x=cut.x[:, 0],
                    t=NodeField.of(cut.t),
                    field=NodeField.of(self._values(cut, result.mixed_out, i_row)),
                    # The row's pitch in theta, 2 pi / Nb: each pitchwise line
                    # of the cut spans one pitch less any solid it meets, so no
                    # line's own extent is the period to repeat by.
                    pitch=float(cut.pitch),
                )
            )
        return TraverseContourData(variable=self.variable, stations=stations)

    def draw(self, data):
        import matplotlib.colors
        import matplotlib.pyplot as plt

        figures = []
        for station in data.stations:
            k, i_row = station.k, station.i_row
            t, pitch = station.t.absolute(), station.pitch
            r = np.broadcast_to(station.r[:, None], t.shape)
            x = np.broadcast_to(station.x[:, None], t.shape)

            # Loss is a rise over the inlet, so the scale stops at zero: the
            # slightly negative values in the free stream are the round-off of
            # referring to a mixed-out inlet, not flow worth a colour.
            values = station.field.absolute()
            if data.variable == "Ys":
                values = np.maximum(values, 0.0)
            levels, extend = _levels([values], self.n_level, self.clip_percentile)

            # Where every pitchwise line spans the whole pitch, the passages
            # are joined into one field and filled once: filled separately,
            # the antialiased edges of the two fills leave a hairline seam
            # between them. Each line's last node is the next passage's first,
            # so it is dropped from all but the last. A line that meets a solid
            # spans less, and joining would fill the solid, so those passages
            # are filled one at a time instead.
            n = self.n_passage
            if np.allclose(np.ptp(t, axis=1), pitch, rtol=2.0 / FIELD_STEPS):
                tj = np.concatenate(
                    [t[:, :-1] + i * pitch for i in range(n)]
                    + [t[:, -1:] + (n - 1) * pitch],
                    axis=1,
                )
                vj = np.concatenate([values[:, :-1]] * n + [values[:, -1:]], axis=1)
                # Constant along a pitchwise line, so one column serves all
                tiles = [
                    (
                        np.broadcast_to(r[:, :1], tj.shape),
                        np.broadcast_to(x[:, :1], tj.shape),
                        tj,
                        vj,
                    )
                ]
            else:
                tiles = [(r, x, t + i * pitch, values) for i in range(n)]

            cmap = matplotlib.colors.ListedColormap(
                plt.get_cmap(self.cmap)(np.linspace(self.cmap_start, 1.0, 256))
            )

            # A cut facing along the axis is seen along it, in Cartesian y and
            # z, so the passages are the sectors of the annulus they are,
            # turned so the middle of those drawn is upright. One facing out
            # across a radial exit is a cylinder, which seen that way is a
            # sliver of arc: it is seen from outside instead, unrolled, arc
            # length across and axial position up, to scale.
            t_mid = 0.5 * (
                min(ti.min() for _, _, ti, _ in tiles)
                + max(ti.max() for _, _, ti, _ in tiles)
            )
            radial = np.ptp(r) < np.ptp(x)

            fig, ax = plt.subplots(layout="constrained")
            for ri, xi, ti, vi in tiles:
                filled = ax.contourf(
                    *_station_plane(ri, xi, ti - t_mid, radial),
                    vi,
                    levels=levels,
                    cmap=cmap,
                    extend=extend,
                )
                filled.set_edgecolor("face")
                filled.set_linewidth(0.05)

            # Equal aspect so the passage keeps its shape
            ax.set_aspect("equal")
            ax.axis("off")
            end = "outlet" if k % 2 else "inlet"
            ax.set_title(f"Row {i_row} {end}, station {k}")
            label = LABELS.get(data.variable) or _SPANWISE_LABELS.get(
                data.variable, data.variable
            )
            # Inset beside the axes rather than given a slot of its own, which
            # with an equal aspect pushes the passage to one side of the page:
            # this way the passage is centred, and the bar hangs off it.
            cax = ax.inset_axes([1.04, 0.1, 0.04, 0.8])
            fig.colorbar(filled, cax=cax, label=label)
            figures.append(fig)

        return figures

    def _values(self, cut, mean_line, i_row):
        """Return the variable to contour, nodal over `cut`."""
        if self.variable == "Ys":
            row = mean_line[:, i_row]
            ref = mean_line.get_characteristic_station(i_row)
            return (
                float(row.T[1])
                * (np.asarray(cut.s) - float(row.s[0]))
                / float(ref.halfVsq_rel)
            )
        try:
            return np.asarray(getattr(cut, self.variable))
        except AttributeError:
            raise ValueError(
                f"An ember block has no property {self.variable!r} to contour; "
                f"try one of {sorted(LABELS)}."
            ) from None


class PostChain:
    """Draws a sequence of designs, where a :class:`Post` draws one.

    A `Post` answers "what did this design do"; a `PostChain` answers "where
    is the loop going", which needs every design it has been through. So the
    signature differs --- one trajectory rather than one config and one result
    --- and that is the whole of the distinction between the two families.

    **Not a `Post` and not a `Node`.** Not a `Post` because the argument is
    not the same thing; not a `Node` because there is nothing to configure. A
    run either has a trajectory to draw or it does not, and a plot of the loop
    is wanted whenever there is a loop, so these are always on and never named
    in a config file.

    A trajectory is a sequence of ``(config, result)`` pairs, oldest first,
    each the design one iteration ran and what it achieved. Plain data: no
    grid, no filesystem, and a test can build one by hand.

    Split as a :class:`DataPost` is, into :meth:`extract` and :meth:`draw`,
    which `report` runs in sequence.
    """

    data_class = None
    """The :class:`~turbigen._plotdata.PlotData` :meth:`extract` returns."""

    def extract(self, trajectory):
        """Return the data to draw `trajectory` from, or None if there is none.

        As :meth:`DataPost.extract`, for a sequence of designs.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement extract(trajectory)"
        )

    def draw(self, data):
        """Return figures of `data`, as :meth:`extract` returned it."""
        raise NotImplementedError(f"{type(self).__name__} must implement draw")

    def report(self, trajectory):
        """Return figures describing `trajectory`, which may be empty."""
        data = self.extract(trajectory)
        return [] if data is None else self.draw(data)


class IterationKnob(PlotData):
    """One knob's errors over the iterations of an :class:`IterationPlot`."""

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
    """One iterator of an :class:`IterationPlot`."""

    iterator: str
    """Its type."""

    overview: tuple[IterationOverview, ...]
    """Its knobs with a tolerance, for the overview page."""

    pages: tuple[IterationPage, ...]


class IterationData(PlotData):
    """What :class:`IterationPlot` draws."""

    n: int
    """Number of iterations."""

    groups: tuple[IterationGroup, ...]


class IterationPlot(PostChain):
    """How each iterator's errors moved, iteration by iteration.

    The design loop's own convergence history, as
    :class:`ConvergencePlot` is the march's. A run of twenty iterations
    otherwise says nothing about itself but a table per pass in the log, and a
    table cannot show a knob walking steadily away from where it started.

    **An overview page, then one page per iterator.** The overview divides
    every error by its own tolerance, so a recamber in degrees, a loss
    coefficient and a shape-space coefficient can be read on one axis, with a
    rule at one: below it is converged. The per-iterator pages give the same
    errors in their own units, one line per knob and one page per tolerance,
    with a filled circle where the step taken from that iteration was clipped.

    **Only the iterators that read the CFD.** One that closes on the design
    alone, such as ``Re_surf``, is converged to rounding before each march and
    has nothing to show.
    """

    data_class = IterationData

    def extract(self, trajectory):
        from turbigen import iterate

        if len(trajectory) < 2:
            logger.info("Fewer than two iterations, so there is no history to draw.")
            return None

        config = trajectory[-1][0]
        if not iterate.selected(config, True).iterate.correct:
            logger.info(
                "Nothing was corrected from the CFD, skipping the iteration plot."
            )
            return None

        # Read once for every page below. A knob missing from an iteration is
        # a gap rather than a zero: an iterator that could not measure omits
        # its knobs, and a zero there would draw as converged.
        n = len(trajectory)
        errors = {}
        for i, (_, result_i) in enumerate(trajectory):
            for name, value in result_i.error.items():
                errors.setdefault(name, np.full(n, np.nan))[i] = value

        # Which steps a clip bounded is not recorded, but it can be read back:
        # the stepper scales a block until its binding knob moves exactly its
        # clip, so a knob that moved its whole clip was clipped. Marked on the
        # iteration whose error the step answered; the last has no step yet.
        clipped = {}
        for i, ((config_i, _), (config_next, _)) in enumerate(
            itertools.pairwise(trajectory)
        ):
            before = iterate.unknowns(config_i)
            after = iterate.unknowns(config_next)
            for iterator in config_i.iterate.correct:
                for name, clip in iterator.clips(config_i).items():
                    if not clip or name not in before or name not in after:
                        continue
                    if abs(after[name] - before[name]) >= (1.0 - CLIP_RTOL) * clip:
                        clipped.setdefault(name, np.zeros(n, dtype=bool))[i] = True

        groups = []
        for iterator in iterate.selected(config, True).iterate.correct:
            tolerances = iterator.tolerances(config)
            overview = [
                IterationOverview(name=name, error=errors[name], tolerance=tolerance)
                for name, tolerance in tolerances.items()
                if name in errors and tolerance
            ]

            # Knobs of one iterator need not share a tolerance, and a page
            # with a rule for each of several is unreadable, so split them into
            # a page per tolerance, in the order the knobs first appear.
            names = [name for name in iterator.unknowns(config) if name in errors]
            by_tolerance = {}
            for name in names:
                by_tolerance.setdefault(tolerances.get(name), []).append(name)
            pages = [
                IterationPage(
                    tolerance=np.nan if tolerance is None else tolerance,
                    knobs=[
                        IterationKnob(
                            name=name,
                            error=errors[name],
                            clipped=clipped.get(name, np.zeros(0, dtype=bool)),
                        )
                        for name in group
                    ],
                )
                for tolerance, group in by_tolerance.items()
            ]
            groups.append(
                IterationGroup(iterator=iterator.type, overview=overview, pages=pages)
            )

        return IterationData(n=n, groups=groups)

    def draw(self, data):
        import matplotlib.pyplot as plt

        figures = [self._overview(plt, data)]
        for group in data.groups:
            figures.extend(self._one(plt, group, data.n))
        return figures

    def _overview(self, plt, data):
        """Every knob against its own tolerance, on one axis."""
        fig, ax = plt.subplots(layout="constrained")
        ax.set_xlabel("Iteration")
        ax.set_ylabel(r"$|\epsilon|$ / tolerance")
        ax.set_yscale("log")
        ax.set_ylim(1e-2, 1e2)

        for i_iterator, group in enumerate(data.groups):
            for knob in group.overview:
                ax.plot(
                    np.arange(data.n),
                    np.abs(knob.error) / knob.tolerance,
                    color=f"C{i_iterator}",
                    linewidth=1.0,
                )
            # One legend entry per iterator, not per knob: twenty-five lines
            # named individually is a legend nobody reads.
            ax.plot([], [], color=f"C{i_iterator}", label=group.iterator)

        # Converged is below one, whatever the knob is measured in, which is
        # the whole reason for dividing through.
        ax.axhline(1.0, color="k", linestyle="--", linewidth=1.0)
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
        return fig

    def _one(self, plt, group, n):
        """One iterator's errors in their own units, a page per tolerance."""
        figures = []
        iteration = np.arange(n)
        for page in group.pages:
            tolerance = page.tolerance
            fig, ax = plt.subplots(layout="constrained")
            ax.set_title(f"{group.iterator} Iteration")
            ax.set_xlabel("Iteration")
            ax.set_ylabel(r"Error, $\epsilon$")

            for i_name, knob in enumerate(page.knobs):
                color = f"C{i_name}"
                ax.plot(iteration, knob.error, color=color, label=knob.name)
                if knob.clipped.size:
                    mask = knob.clipped
                    ax.plot(
                        iteration[mask],
                        knob.error[mask],
                        color=color,
                        linestyle="none",
                        marker="o",
                        label="_clipped",
                    )

            # The errors are signed, so a knob is converged between the rules.
            if tolerance and not np.isnan(tolerance):
                for sign in (-1.0, 1.0):
                    ax.axhline(
                        sign * tolerance, color="k", linestyle="--", linewidth=1.0
                    )

            ax.legend(fontsize="small", loc="center left", bbox_to_anchor=(1.0, 0.5))
            figures.append(fig)

        return figures


STANDARD_CHAIN = (IterationPlot(),)
"""The chain plots every report draws, there being nothing to configure.

The counterpart of :data:`STANDARD`, and separate from it because the two
families take different arguments. A tuple rather than one class so that a
second chain plot -- a `chic` sweep, say -- is one line here.
"""


STANDARD = (
    AnnulusPlot(),
    SectionsPlot(),
    ThicknessPlot(),
    CamberPlot(),
    ConvergencePlot(),
    SurfacePlot(),
)
"""Post-processors that run whether or not a config asks for them.

Cheap next to a solve, and each one degrades to no figures when what it needs
is absent, so the set is safe to run for every verb. It is not part of a
config: :func:`processors` combines it with whatever `post_process`
names, and a configured processor of the same type replaces its standard
counterpart rather than adding to it.
"""


def processors(config):
    """Return the post-processors to run, standard set first.

    A configured entry *replaces* the standard plot of its own type rather than
    adding to it, so naming one in a config tunes it instead of producing two
    of them. That was the rule in the package this replaces as well, but it got
    there by inserting into the user's own list from `__post_init__`, so the
    config that ran was not the config that was written. Nothing is mutated
    here: the standard set is a property of the report, and `post_process`
    means what it says.
    """
    configured = {p.type for p in config.post_process}
    standard = [p for p in STANDARD if p.type not in configured]
    return standard + list(config.post_process)


POST_DATA_NAME = "post.json.gz"
"""The file a report saves what it extracted to, beside `post.pdf`.

Gzipped JSON lines: a header of :data:`POST_DATA_FORMAT` and the design stamp,
then one line per plot, ``{key, type, settings, data}``, in the order the
report drew them. JSON so a browser can draw from it as it is, needing nothing
of numpy; a line per plot so the stamp is read without the rest."""

POST_DATA_FORMAT = 1
"""How a post data file is laid out, the header line and a line per plot.

Only the layout: what a plot's data holds is checked by reading it back into
its class, which fails naming the field when a file is older than the code.
Such a file is drawn again by running ``turbigen report``."""


def plot_type(processor):
    """Return the name a post data file gives `processor`'s plot.

    A post-processor's own `type`; a chain plot has none, so its class name
    without "Plot", as `iteration` for :class:`IterationPlot`.
    """
    return getattr(processor, "type", None) or type(
        processor
    ).__name__.lower().removesuffix("plot")


def data_key(processor):
    """Return the key `processor`'s data is saved under in a post data file.

    A :class:`DataPost`'s type, then a digest of its settings that change what
    it extracts: two processors that would extract the same thing share a key,
    whatever their cosmetic settings, and two that would not do not. A
    :class:`PostChain` has no settings, so is keyed by its class alone.
    """
    if isinstance(processor, PostChain):
        return f"chain@{type(processor).__name__.lower()}"
    settings = processor.to_dict()
    settings.pop("type", None)
    for name in processor.cosmetic_fields:
        settings.pop(name)
    text = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    return f"{processor.type}@{hashlib.sha1(text.encode()).hexdigest()[:12]}"


def _share_nodes(data, seen):
    """Write each grid's nodes once: in `data`, plain as :func:`to_plain`
    returns it, the nodes of every :class:`GridPiece` already in `seen` become
    ``same``, the number of the piece in the file that has them. Plots on the
    same grid, its lines and the contours of a flow on it, then share them."""
    if isinstance(data, list):
        # An array, which is most of a file, holds no pieces
        for item in data if data and isinstance(data[0], dict) else ():
            _share_nodes(item, seen)
    elif isinstance(data, dict):
        if {"quantum", "x", "y"} <= set(data):
            nodes = json.dumps([data.pop(key) for key in ("quantum", "x", "y")])
            if nodes in seen:
                data["same"] = seen[nodes]
            else:
                seen[nodes] = len(seen)
                data["quantum"], data["x"], data["y"] = json.loads(nodes)
            return
        for item in data.values():
            _share_nodes(item, seen)


def _restore_nodes(data, seen):
    """Undo :func:`_share_nodes`, `seen` the pieces with nodes read so far."""
    if isinstance(data, list):
        for item in data if data and isinstance(data[0], dict) else ():
            _restore_nodes(item, seen)
    elif isinstance(data, dict):
        if "same" in data:
            data.update(seen[data.pop("same")])
        elif {"quantum", "x", "y"} <= set(data):
            seen.append({key: data[key] for key in ("quantum", "x", "y")})
        else:
            for item in data.values():
                _restore_nodes(item, seen)


def _save_report_data(path, entries, stamp):
    """Write `entries`, ``{key: (processor, data)}``, to `path` with `stamp`.

    Each plot is its key, its type, the processor's settings, cosmetic ones
    included, so it is drawn back as it was, and its data, rounded as
    :func:`~turbigen._plotdata.to_plain` rounds it. A chain has no settings.
    """
    header = {"format": POST_DATA_FORMAT, "design_stamp": stamp}
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps(header) + "\n")
        seen = {}
        for key, (processor, data) in entries.items():
            drawn = to_plain(data)
            _share_nodes(drawn, seen)
            settings = {} if isinstance(processor, PostChain) else processor.to_dict()
            line = {
                "key": key,
                "type": plot_type(processor),
                "settings": plain(settings),
                "data": drawn,
            }
            stream.write(json.dumps(line, allow_nan=False, separators=(",", ":")))
            stream.write("\n")


def _read_header(stream, path):
    """Return the header of the post data file open as `stream`, or raise
    ValueError if it is laid out as this turbigen does not read."""
    header = json.loads(stream.readline() or "{}")
    found = header.get("format")
    if found != POST_DATA_FORMAT:
        raise ValueError(
            f"{path} is post data format {found}, and this turbigen reads "
            f"format {POST_DATA_FORMAT}."
        )
    return header


def read_report_stamp(path):
    """Return the design stamp a report saved `path` with, or None.

    Only the header line is read, so asking whether a report is this design's
    costs nothing of the plots after it. A file laid out otherwise has no
    stamp this turbigen can vouch for.
    """
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        try:
            header = _read_header(stream, path)
        except ValueError:
            return None
    return header.get("design_stamp")


def read_report_data(path):
    """Return what a report saved to `path`, ``{key: (processor, data)}``.

    In the order the report drew them. Each processor is rebuilt from the
    settings saved with it, so ``processor.draw(data)`` draws the figures the
    report did. A file laid out otherwise is refused, and a plot whose data
    no longer fits its class fails naming the field.
    """
    chains = {plot_type(chain): chain for chain in STANDARD_CHAIN}
    entries = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        _read_header(stream, path)
        seen = []
        for text in stream:
            line = json.loads(text)
            _restore_nodes(line["data"], seen)
            if line["key"].startswith("chain@"):
                processor = chains[line["type"]]
            else:
                processor = Post.from_dict(line["settings"])
            data = from_plain(processor.data_class, line["data"])
            entries[line["key"]] = (processor, data)
    return entries


def write_report(trajectory, out_dir, svg=False, history=None, draw=True):
    """Run the post-processors and collect their figures into one PDF.

    `trajectory` is the sequence of ``(config, result)`` pairs the run has been
    through, oldest first and never empty. A :class:`~turbigen.post.Post` draws
    one design and is handed the last of them; a
    :class:`~turbigen.post.PostChain` draws the sequence and is handed all of
    them. Passing the sequence rather than a pair is what lets the loop be
    drawn without a `Result` carrying anything about designs other than its
    own.

    `history`, if given, is the sequence the chain plots draw in its place:
    what a finished run recorded, read back by a report drawn after it, whose
    `trajectory` is only the design it rebuilt.

    Nothing is produced without an output directory, so the figures are only
    made when there is somewhere to put them. With one, a report is always
    written: the standard plots cost a fraction of a solve, and a run whose
    output nobody looks at is worse than a page nobody needed.

    `svg` additionally writes each figure as its own file, for a document that
    places them one at a time. Off by default, by the same rule: a directory of
    pictures nobody opens is worse than the one PDF that holds them. The names
    carry the post-processor that drew each figure rather than a page number,
    so adding a plot cannot silently rename the images after it.

    What each processor with a `data_class` extracted is saved too, as
    `post.json.gz`, stamped with the design as the cuts are, so the figures can be
    drawn again without the run: see :func:`read_report_data`. A plain
    :class:`Post`, without one, is only drawn.

    `draw` False, as ``--no-report`` asks, saves that data, draws nothing.
    """
    import turbigen._run.restart

    config, result = trajectory[-1]
    path = out_dir / "post.pdf"

    if not draw:
        # Not left beside a field it was not drawn from
        path.unlink(missing_ok=True)
        entries = {}
        for processor in processors(config):
            _extract_into(entries, processor, config, result)
        for processor in STANDARD_CHAIN:
            _extract_into(
                entries, processor, trajectory if history is None else history
            )
        if entries:
            data_path = out_dir / POST_DATA_NAME
            _save_report_data(
                data_path, entries, turbigen._run.restart.design_stamp(config)
            )
            run_log.info(f"Wrote what the report would plot to {data_path}")
        run_log.info("No report drawn, as asked.")
        return None

    # Imported here so that the CLI does not pay for matplotlib until there is
    # something to plot.
    import matplotlib

    # Only claim the backend if nothing has chosen one yet. pyplot in sys.modules
    # means a caller -- a notebook driving main(), say -- is already plotting,
    # and switching it out from under them would be rude.
    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")

    from matplotlib.backends.backend_pdf import PdfPages

    entries = {}

    def figures(processor, *args):
        """Draw `processor` on `args`, keeping what it extracted."""
        if getattr(processor, "data_class", None) is None:
            return processor.report(*args)
        data = processor.extract(*args)
        if data is None:
            return []
        entries[data_key(processor)] = (processor, data)
        return processor.draw(data)

    n_page = 0
    # styled() spans figure creation, not just savefig: rcParams are read as
    # artists are built. The user's own matplotlibrc still wins inside it.
    with styled(), PdfPages(path) as pdf:
        for i_processor, processor in enumerate(processors(config)):
            logger.debug(f"Running post-processor {processor}")
            stem = out_dir / f"post_{i_processor:02d}_{processor.type}"
            n_page += _save_figures(
                pdf, figures(processor, config, result), stem if svg else None
            )

        # After the per-design pages, and named apart from them: a chain plot
        # is not in `processors`, so numbering its figures alongside would let
        # adding one rename the images of the plots before it.
        for i_processor, processor in enumerate(STANDARD_CHAIN):
            logger.debug(f"Running chain post-processor {processor}")
            name = type(processor).__name__.lower()
            stem = out_dir / f"chain_{i_processor:02d}_{name}"
            n_page += _save_figures(
                pdf,
                figures(processor, trajectory if history is None else history),
                stem if svg else None,
            )

    if entries:
        data_path = out_dir / POST_DATA_NAME
        _save_report_data(
            data_path, entries, turbigen._run.restart.design_stamp(config)
        )
        run_log.info(f"Wrote what the report plotted to {data_path}")

    # Nothing to draw is normal -- a mean-line design gives every standard plot
    # nothing to work with -- and matplotlib writes no file for an empty
    # document, so there is no report to announce and none to find.
    if not n_page:
        run_log.info("No figures were produced, so no report was written.")
        return None

    run_log.info(f"Wrote report to {path}")
    return path


def _extract_into(entries, processor, *args):
    """Keep in `entries` what `processor` extracts from `args`, if it extracts
    anything: what :func:`write_report` saves when it draws nothing."""
    if getattr(processor, "data_class", None) is None:
        return
    data = processor.extract(*args)
    if data is not None:
        entries[data_key(processor)] = (processor, data)


def _save_figures(pdf, figures, svg_stem=None):
    """Write each of `figures` to `pdf`, and return how many there were.

    With `svg_stem`, each also goes to ``<svg_stem>_<i>.svg``. Figures are
    closed as they are written rather than collected and closed at the end, so
    a long report holds one at a time.
    """
    import matplotlib.pyplot as plt

    n_figure = 0
    for i_figure, figure in enumerate(figures):
        pdf.savefig(figure)
        if svg_stem is not None:
            figure.savefig(f"{svg_stem}_{i_figure}.svg")
        plt.close(figure)
        n_figure += 1
    return n_figure
