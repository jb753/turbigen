"""Classes to construct annulus geometry around a mean line design.

An :class:`AnnulusDesign` describes a family of hub and casing line shapes for
a turbomachine. The design is what is specified in the input file under
:ref:`annulus: <config-annulus>`, but is not in itself sufficient to construct
an annulus. Conversely, a :class:`~turbigen.meanline.MeanLine` holds mean radii
and annulus areas, but not axial coordinates or anything about the shape
between stations. To get a complete annulus, we combine a
:class:`AnnulusDesign` and a :class:`~turbigen.meanline.MeanLine` to produce an
:class:`Annulus`, which calculates the actual curves for a particular machine.

The :doc:`/tutorial` uses the built-in annulus in a complete design; this page
documents the classes in more detail. The mean line an annulus is built
against is documented at :doc:`/meanline`.


.. _annulus-designs:

Built-in annulus shapes
^^^^^^^^^^^^^^^^^^^^^^^

The annulus shapes that ship with :program:`turbigen` all define the
annulus lines using cubic splines in arc-length space, as subclasses of
:class:`PchipAnnulus`, and differ in how the meridional length of each row
and gap is stated. Both lay their values out over the segments, which alternate
gap, row, gap, row, ..., so there are ``2 * n_row + 1`` of them and the gaps
include the inlet and outlet ducts.

* :class:`FixedAxialChord` states the axial chord of each row in ``cx_row``
  and of each gap in ``cx_gap``, in metres. Note that this method only works
  for axial machines.

* :class:`AspectRatio` states the span-to-meridional-chord ratio of each row in
  ``AR_row`` and of each gap in ``AR_gap``. The aspect ratios are defined with
  respect to the mean of inlet and outlet spans for each segment. No limit is placed on
  the pitch angle, so this method works for radial machines.

* :class:`ImpellerAnnulus` is an aspect-ratio annulus for a single radial
  rotor, a compressor impeller or a radial-inflow turbine: the area through
  the row is linear in radius, the outlet duct's hub is straight, and the
  casing makes the nozzle.

Two more parameters are configurable:

* :attr:`~PchipAnnulus.nozzle_ratio` scales the exit span to achieve a desired
  nozzle area;
* :attr:`~PchipAnnulus.merge_weight` blends the annulus lines towards a curve
  through the machine inlet and outlet stations alone, instead of constraining
  the internal stations, to smooth curvature across the machine.


.. _annulus-process:

Design process
^^^^^^^^^^^^^^

Loading an input file converts its :ref:`annulus: <config-annulus>` mapping
into an instance of the :class:`AnnulusDesign` subclass
named by ``type``. Once the mean line is built,
:program:`turbigen` passes :meth:`PchipAnnulus.design` a :class:`~turbigen.meanline.MeanLine` and:

#. :meth:`~PchipAnnulus.segment_lengths` returns the meridional arc length of
   every row and gap, given spans and pitch angles;
#. Calculates points for the hub and casing from the mean-line mean
   radius, span and pitch angle at each station, with straight duct extensions
   of the required segment length added at inlet and outlet;
#. PCHIP splines are fitted through the control points in arc-length space
   iterating until until each segment's length matches its target;
#. A second spline fit through the machine inlet and outlet stations alone is made
   when :attr:`~PchipAnnulus.merge_weight` is non-zero, for the curvature blend.

Finally, the fitted splines are returned in an :class:`Annulus`. Downstream code
uses :meth:`Annulus.evaluate_xr` and so on to get the coordinates of any
position in the annulus coordinate system, described next.


.. _annulus-coordinate:

Annulus coordinate system
^^^^^^^^^^^^^^^^^^^^^^^^^

An :class:`Annulus` is addressed by a normalised meridional coordinate ``m``
and a span fraction ``spf``. At the inlet, ``m=0``, then 1 at the first row
leading edge, 2 at its trailing edge, and so on up to
:attr:`~Annulus.m_max`. Span fraction ``spf`` runs from 0 at the hub to 1 at the casing.
:meth:`Annulus.evaluate_xr` maps a pair of them to axial and radial
coordinates, and :meth:`Annulus.evaluate_mspf` maps back.

.. figure:: /_static/annulus_coordinate.svg
   :width: 100%

   Meridional view of a two-row and coordinate system.

"""

import dataclasses
import functools
import logging
from typing import ClassVar

import ember.util
import numpy as np
from pykdtree.kdtree import KDTree
from scipy.interpolate import PchipInterpolator

import turbigen._util
from turbigen.node import Node
from turbigen._util import lock_arrays, lock_fields

logger = logging.getLogger("turbigen")

_N_SWEPT_PTS = 3001
"""Points along a constant-span line when placing a section with swept edges,
over the row and the segment either side."""

_N_SEED_M = 32
"""Samples per segment along `m` of the grid that seeds the inverse map."""

_N_SEED_SPF = 9
"""Samples across the span of the grid that seeds the inverse map."""

_N_NEWTON = 20
"""Most Newton steps the inverse map takes to place a point."""

_N_DUCT = 8
"""Control-point intervals along the outlet duct, on which its area is set."""

_N_ARC = 1024
"""Samples per knot interval of the table relating `m` to the curves'
parameter."""

_TOL_ENDS = 1e-12
"""How far, as a fraction of the whole arc-length range, the inverse map may
place a point beyond the inlet or outlet and still count it inside, on top of
`_ULP_ENDS` of the rounding of its coordinates."""

_ULP_ENDS = 8.0
"""Units in the last place of the coordinates passed to the inverse map, at
their largest, that a point may lie beyond the inlet or outlet and still count
inside: a node on the outlet plane stored in single precision rounds to either
side of it."""


def _segment_average(values):
    """Average a (2*n_row,) per-station array to (2*n_row+1,) segment values."""
    inner = 0.5 * (values[:-1] + values[1:])
    return np.concatenate([[values[0]], inner, [values[-1]]])


def _interleave(row, gap, n_segment, name_row, name_gap):
    """Lay per-row and per-gap values out over the segments.

    Segments alternate gap, row, gap, ..., gap, so the gaps take the even
    positions and the rows the odd ones. The two lengths are checked here
    rather than in each design, because getting them wrong is the same mistake
    whatever the values mean.
    """
    n_row = (n_segment - 1) // 2
    row = np.asarray(row, dtype=float)
    gap = np.asarray(gap, dtype=float)

    if row.shape != (n_row,):
        raise ValueError(
            f"{name_row} must have one value per row, expected {(n_row,)} "
            f"but got {row.shape}."
        )
    if gap.shape != (n_row + 1,):
        raise ValueError(
            f"{name_gap} must have one value per gap, expected {(n_row + 1,)} "
            f"but got {gap.shape}."
        )

    values = np.empty(n_segment)
    values[::2] = gap
    values[1::2] = row
    return values


_N_ROW_AREA = 16
"""Intervals an :class:`ImpellerAnnulus` splits its row into to set the area
through it. The inlet duct, straight and of constant area, is split as
finely, so that the row's added points do not bow its hub and casing."""

_BETA_RADIAL = 45.0
"""Least pitch angle at the radial end of an :class:`ImpellerAnnulus`, the
exit of a compressor impeller or the inlet of a radial turbine rotor [deg]."""


def _row_area_points(plain, xhub, rhub, xcas, rcas, Ds, m_knot, span, r_mid):
    """Return the control points and segment lengths with points added inside
    each row, at the plain fit's mid-line, spanned so the area is linear in
    radius from the leading edge's to the trailing edge's.

    `plain` is the annulus fitted through the stations alone; the other
    arguments are its control points, segment lengths, the `m` of each point,
    and the span and mid-line radius at each. Each new point sits on the plain
    fit's mid-line, its hub and casing either side along the normal to it, as
    the stations' are.
    """
    f = np.linspace(0.0, 1.0, _N_ROW_AREA + 1)[1:-1]
    pts = [np.asarray(q, dtype=float) for q in (xhub, rhub, xcas, rcas, m_knot)]
    Ds_new = []
    for k in range(len(Ds)):
        m_le = float(m_knot[k])
        is_row = m_le % 2 == 1.0 and float(m_knot[k + 1]) == m_le + 1.0
        if k == 0:
            # The inlet duct is straight at constant span, so its points lie
            # on the lines between its ends
            new = [q[0] + f * (q[1] - q[0]) for q in (xhub, rhub, xcas, rcas)]
            pts = [np.insert(q, 1, v) for q, v in zip(pts, (*new, f * m_knot[1]))]
            Ds_new.extend(np.full(_N_ROW_AREA, Ds[0] / _N_ROW_AREA))
            continue
        if not is_row:
            Ds_new.append(Ds[k])
            continue
        # Mid-line of the plain fit through the row, finely, for arc length
        # and the normal at each new point
        m_fine = m_le + np.linspace(0.0, 1.0, 201)
        xr = plain.evaluate_xr(m_fine, 0.5)
        x_fine, r_fine = xr[..., 0], xr[..., 1]
        ds = np.hypot(np.diff(x_fine), np.diff(r_fine))
        s_fine = ember.util.cumsum0(ds)
        s_new = f * s_fine[-1]
        x_new = np.interp(s_new, s_fine, x_fine)
        r_new = np.interp(s_new, s_fine, r_fine)
        dx = np.interp(s_new, s_fine, np.gradient(x_fine, s_fine))
        dr = np.interp(s_new, s_fine, np.gradient(r_fine, s_fine))
        Beta = np.arctan2(dr, dx)

        A_le = 2.0 * np.pi * r_mid[k] * span[k]
        A_te = 2.0 * np.pi * r_mid[k + 1] * span[k + 1]
        g = (r_new - r_mid[k]) / (r_mid[k + 1] - r_mid[k])
        span_new = (A_le + g * (A_te - A_le)) / (2.0 * np.pi * r_new)

        new = (
            x_new + 0.5 * span_new * np.sin(Beta),
            r_new - 0.5 * span_new * np.cos(Beta),
            x_new - 0.5 * span_new * np.sin(Beta),
            r_new + 0.5 * span_new * np.cos(Beta),
            m_le + f,
        )
        i_ins = int(np.flatnonzero(pts[4] == m_le)[0]) + 1
        pts = [np.insert(q, i_ins, v) for q, v in zip(pts, new)]
        Ds_new.extend(np.diff(np.r_[0.0, s_new, s_fine[-1]]) / s_fine[-1] * Ds[k])
    return (*pts[:4], np.asarray(Ds_new), pts[4])


def _fit_pchips(s_init, xhub, rhub, xcas, rcas, Ds_target, rtol=1e-6, max_iter=20):
    """Fit PCHIP curves through control points, iterating on arc length.

    The control points are known in (x, r) but their spacing in arc length is
    not, so the parameterisation is refined until each segment's arc length
    matches its target.
    """
    s = np.asarray(s_init, dtype=float).copy()
    n_segment = len(s) - 1

    err = np.inf
    curves = None
    for _ in range(max_iter):
        # One vector-valued curve rather than four scalar ones. They share a
        # knot vector, so four separate interpolators repeat the same interval
        # search and the same arithmetic four times over; asking for all four
        # components at once does it once. Bit-identical, and a little under
        # twice the speed on the long queries a mesh makes.
        curves = PchipInterpolator(s, np.stack((xhub, rhub, xcas, rcas)), axis=1)

        Ds_actual = np.empty(n_segment)
        for k in range(n_segment):
            sq = np.linspace(s[k], s[k + 1], 50)
            x_hub, r_hub, x_cas, r_cas = curves(sq)
            xm = 0.5 * (x_hub + x_cas)
            rm = 0.5 * (r_hub + r_cas)
            Ds_actual[k] = ember.util.arc_length(np.stack([xm, rm], axis=-1))

        Ds_norm = Ds_actual / Ds_actual.sum() * np.asarray(Ds_target).sum()
        s_new = ember.util.cumsum0(Ds_norm)
        err = np.max(np.abs(s_new - s)) / s[-1]
        s = s_new
        if err < rtol:
            break

    if err >= rtol:
        raise RuntimeError(
            f"Annulus arc-length iteration did not converge: err={err:.2e} "
            f"after {max_iter} iterations."
        )

    # Refit on the converged knots, so the curves pass through each control
    # point at the `s` returned for it rather than at the last iterate's.
    curves = PchipInterpolator(s, np.stack((xhub, rhub, xcas, rcas)), axis=1)
    return s, curves


@dataclasses.dataclass(frozen=True, eq=False)
class RowAnnulus:
    """The annulus restricted to one blade row.

    The full hub-to-casing annulus with the meridional coordinate clamped to
    one row's range and renormalised, so ``m`` runs 0 at the leading edge to 1
    at the trailing edge. A blade design is handed one of these rather than the
    whole annulus and a row index, so that the convention mapping a row onto
    the annulus coordinate stays inside :class:`Annulus`, which is the only
    thing that defines it.
    """

    evaluate_xr_annulus: object = dataclasses.field(repr=False)
    """The annulus coordinate map this is a restriction of."""

    m_LE: float
    """Annulus meridional coordinate of this row's leading edge."""

    chord: float
    """Meridional chord of the row at mid-span [m]."""

    evaluate_mspf_annulus: object = dataclasses.field(default=None, repr=False)
    """The inverse of :attr:`evaluate_xr_annulus`."""

    def evaluate_xr(self, m, spf):
        """Return meridional coordinates within the row.

        The row-local counterpart of :meth:`Annulus.evaluate_xr`, taking its
        arguments in the same order --- but here ``m`` runs 0 at the leading
        edge to 1 at the trailing edge, rather than over the whole annulus.
        Both take two broadcastable array-likes, so a transposed call would be
        silent.

        Parameters
        ----------
        m : array_like
            Normalised meridional distance, 0 at the leading edge and 1 at the
            trailing edge. Broadcast against `spf`.
        spf : array_like
            Span fraction, 0 at the hub and 1 at the casing.

        Returns
        -------
        xr : ndarray, shape (..., 2)
            Axial and radial coordinates of each point, on the last axis.

        """
        return self.evaluate_xr_annulus(self.m_LE + np.asarray(m, dtype=float), spf)

    def section_line(self, spf, dm_LE, dm_TE):
        """Return the arc-length tables that place a section at `spf`.

        What a blade lays its sections out on, in arc length, swept or not.
        The stations are among the line's points, so a section crossing one,
        where the scale of ``m`` jumps, is placed with no kink there.

        Arc length along the constant-`spf` line at row coordinates `m_line`,
        over the row and the segment either side, which is as far as an edge
        can go; and the arc length each chordwise position `m_sec` of the
        section is moved to. Both directions of the map interpolate the same
        two tables, so each is the other's inverse to rounding.

        Raises if the section reaches off the line, or does not run downstream
        all along it.
        """
        m_line = np.linspace(-1.0, 2.0, _N_SWEPT_PTS)
        s_line = ember.util.cum_arc_length(self.evaluate_xr(m_line, spf))
        s_LE, s_TE = np.interp([0.0, 1.0], m_line, s_line)
        chord = s_TE - s_LE

        # The section's chordwise positions are the line's own inside the row,
        # so an unswept section is the line itself
        in_row = (m_line >= 0.0) & (m_line <= 1.0)
        m_sec = m_line[in_row]
        s_sec = s_line[in_row] + ((1.0 - m_sec) * dm_LE + m_sec * dm_TE) * chord

        if s_sec[0] < s_line[0] or s_sec[-1] > s_line[-1]:
            raise ValueError(
                f"Edge offsets dm_LE={dm_LE}, dm_TE={dm_TE} at spf={spf} reach "
                "beyond the segments either side of the row."
            )
        if np.any(np.diff(s_sec) <= 0.0):
            raise ValueError(
                f"Edge offsets dm_LE={dm_LE}, dm_TE={dm_TE} at spf={spf} put "
                "the leading edge downstream of the trailing edge."
            )
        return m_line, s_line, m_sec, s_sec

    def evaluate_swept_m(self, m, spf, dm_LE, dm_TE):
        """Return where points of a section with swept edges lie in the row.

        An unswept section spans the row's stations, so its own chordwise
        coordinate is the row's ``m``. A swept one is moved along its
        constant-`spf` line: the leading edge by `dm_LE` meridional chords,
        the trailing edge by `dm_TE`, and each point between by an amount
        varying linearly from one to the other along the section. The moves are
        distances along the line, not steps in ``m``, whose scale jumps at each
        station, so a section that crosses one has no kink there; and they are
        in the unswept chord at this span, so an offset means the same thing
        whatever the segments either side.

        Beyond the section, ``m`` below 0 or above 1 continues straight on in
        arc length, a whole ``m`` per swept section length, so that
        :meth:`evaluate_unswept_m` is its inverse everywhere on the line.

        Parameters
        ----------
        m : array_like
            Chordwise coordinate along the section, 0 at its leading edge and 1
            at its trailing edge, being where it lies in the row unswept.
        spf : float
            Span fraction of the section.
        dm_LE, dm_TE : float
            Offset of the leading and trailing edge from the row's stations, as
            fractions of the meridional chord at `spf`, positive downstream.

        Returns
        -------
        ndarray
            Row meridional coordinate of each point, the shape of `m`. `m`
            itself, exactly, if neither edge is offset.

        """
        m = np.asarray(m, dtype=float)
        if dm_LE == 0.0 and dm_TE == 0.0:
            return m
        m_line, s_line, m_sec, s_sec = self.section_line(spf, dm_LE, dm_TE)
        length = s_sec[-1] - s_sec[0]
        s = np.interp(m, m_sec, s_sec)
        s = np.where(m < 0.0, s_sec[0] + m * length, s)
        s = np.where(m > 1.0, s_sec[-1] + (m - 1.0) * length, s)
        return np.interp(s, s_line, m_line)

    def evaluate_unswept_m(self, m, spf, dm_LE, dm_TE):
        """Return where row coordinates `m` lie along a swept section.

        The inverse of :meth:`evaluate_swept_m`: 0 at the section's leading
        edge and 1 at its trailing edge, below 0 upstream of it and above 1
        downstream, in swept section lengths. `m` itself, exactly, if neither
        edge is offset. Arguments as there.
        """
        m = np.asarray(m, dtype=float)
        if dm_LE == 0.0 and dm_TE == 0.0:
            return m
        m_line, s_line, m_sec, s_sec = self.section_line(spf, dm_LE, dm_TE)
        length = s_sec[-1] - s_sec[0]
        s = np.interp(m, m_line, s_line)
        m_out = np.interp(s, s_sec, m_sec)
        m_out = np.where(s < s_sec[0], (s - s_sec[0]) / length, m_out)
        return np.where(s > s_sec[-1], 1.0 + (s - s_sec[-1]) / length, m_out)

    def evaluate_mspf(self, xr, tol=1e-6):
        """Return row annulus coordinates of meridional points.

        The row-local counterpart of :meth:`Annulus.evaluate_mspf`, and the
        inverse of :meth:`evaluate_xr`: ``m`` runs 0 at the leading edge to 1
        at the trailing edge, and beyond either outside the row, so is NaN
        only outside the whole annulus.

        Parameters
        ----------
        xr : array_like, shape (..., 2)
            Axial and radial coordinates of each point, on the last axis.
        tol : float
            Newton step, as a fraction of the whole arc-length range, below
            which a point is placed. The steps converge quadratically, so the
            point is then good to about `tol` squared.

        Returns
        -------
        m, spf : ndarray, shape (...)
            Row meridional coordinate and span fraction.

        """
        m, spf = self.evaluate_mspf_annulus(xr, tol)
        return np.asarray(m - self.m_LE), spf


@dataclasses.dataclass(frozen=True, eq=False)
class Annulus:
    """Hub and casing lines of a designed annulus.

    Coordinates are addressed by a normalised meridional coordinate ``m``,
    where 0 is the inlet, 1 the first row leading edge, 2 its trailing edge and
    so on, and a span fraction ``spf`` running 0 at the hub to 1 at the casing.

    Frozen, like every other result: an annulus is what the design produced and
    nothing downstream has any business changing it.
    """

    s: np.ndarray = dataclasses.field(repr=False)
    """Arc-length parameter of each control point."""

    _m_knot: np.ndarray = dataclasses.field(repr=False)
    """Normalised meridional coordinate of each control point.

    The stations are at the integers, and a segment may hold more control
    points in between, as the outlet duct does to set its area. Only the
    stations are read from it: between them `m` follows arc length.
    """

    curves: object = dataclasses.field(repr=False)
    """Fitted hub and casing curves, as one vector-valued interpolator.

    Evaluating it gives ``(x_hub, r_hub, x_cas, r_cas)`` stacked on the
    leading axis, all four in one pass over the knots rather than four passes
    over the same ones.
    """

    curves_merged: object = dataclasses.field(repr=False)
    """The same, fitted through the end segments only, for the merge blend."""

    merge_weight: float
    """Blend between the full fit at 0 and the end-segment fit at 1 [--]."""

    n_row: int
    """Number of blade rows."""

    def __post_init__(self):
        # Frozen stops a field being reassigned; this stops one being written
        lock_fields(self)

    #
    # STRUCTURE
    #

    @property
    def n_segment(self):
        """Number of segments, being the rows and the gaps between them."""
        return 2 * self.n_row + 1

    @property
    def m_max(self):
        """Largest valid value of the normalised meridional coordinate."""
        return float(self.n_segment)

    #
    # COORDINATES
    #

    def evaluate_xr(self, m, spf):
        """Return meridional coordinates within the annulus.

        Parameters
        ----------
        m : array_like
            Normalised meridional distance. Broadcast against `spf`.
        spf : array_like
            Span fraction, 0 at the hub and 1 at the casing.

        Returns
        -------
        xr : ndarray, shape (..., 2)
            Axial and radial coordinates of each point, on the last axis.

        """
        m = np.asarray(m, dtype=float)
        spf = np.asarray(spf, dtype=float)
        # The curves at `m` alone and broadcast against `spf` in the blend,
        # into the output, rather than at `m` broadcast first: a mesher calls
        # this thousands of times, and on short arrays that halves the cost.
        sq = np.interp(m, *self._m_s)
        xhub, rhub, xcas, rcas = self._hub_casing(sq)
        xr = np.empty((*np.broadcast_shapes(m.shape, spf.shape), 2))
        w = 1.0 - spf
        np.add(w * xhub, spf * xcas, out=xr[..., 0])
        np.add(w * rhub, spf * rcas, out=xr[..., 1])
        return xr

    def evaluate_mspf(self, xr, tol=1e-6):
        """Return annulus coordinates of meridional points.

        The inverse of :meth:`evaluate_xr`, so that
        ``evaluate_mspf(evaluate_xr(m, spf))`` gives back ``(m, spf)``, and
        ``evaluate_xr(*evaluate_mspf(xr))`` gives back ``xr``.

        At fixed `m` a point is a linear blend of the hub and casing, so `m` is
        where the point lies on the straight line between them, found by
        Newton's method in the curves' arc-length parameter from the nearest
        point of a seed grid; and `spf` is then where along that line it lies.
        Span fractions beyond 0 and 1 extrapolate across the hub or casing.
        The seed is found in single precision and the Newton steps taken in
        double, the splines evaluating in nothing else.

        Parameters
        ----------
        xr : array_like, shape (..., 2)
            Axial and radial coordinates of each point, on the last axis.
        tol : float
            Newton step, as a fraction of the whole arc-length range, below
            which a point is placed. The steps converge quadratically, so the
            point is then good to about `tol` squared.

        Returns
        -------
        m, spf : ndarray, shape (...)
            Normalised meridional coordinate and span fraction, in single
            precision if `xr` is, else in double; NaN for a point upstream of
            the inlet or downstream of the outlet, which :meth:`evaluate_xr`
            cannot reach.

        """
        xr = np.asarray(xr)
        dtype = np.result_type(xr, np.float32)
        shape = xr.shape[:-1]
        P = xr.astype(float).reshape(-1, 2)

        tree, m_seed = self._seed_tree
        _, i_seed = tree.query(np.ascontiguousarray(P, dtype=np.float32))
        sq = np.interp(m_seed[i_seed], *self._m_s)

        # Newton on the cross product of the point, from the hub, with the
        # line from hub to casing, which is zero where the point lies on it.
        # In the arc-length parameter, along which the curves are smooth,
        # rather than in `m`, which is piecewise linear in it.
        # Each step only on the points not yet placed.
        S = self.s[-1] - self.s[0]
        tol = tol * S
        active = np.arange(sq.size)
        for _ in range(_N_NEWTON):
            s_a = sq[active]
            xh, rh, xc, rc = self._hub_casing(s_a)
            dxh, drh, dxc, drc = self._hub_casing(s_a, nu=1)
            px, pr = P[active, 0] - xh, P[active, 1] - rh
            ax, ar = xc - xh, rc - rh
            f = px * ar - pr * ax
            df = -dxh * ar + drh * ax + px * (drc - drh) - pr * (dxc - dxh)
            step = f / df
            sq[active] = s_a - step
            active = active[~(np.abs(step) < tol)]
            if not active.size:
                break

        xh, rh, xc, rc = self._hub_casing(sq)
        ax, ar = xc - xh, rc - rh
        spf = ((P[:, 0] - xh) * ax + (P[:, 1] - rh) * ar) / (ax**2 + ar**2)
        m = np.interp(sq, *self._m_s[::-1])

        # Outside the annulus at either end, by more than the coordinates'
        # own rounding, or not placed at all
        ends = _TOL_ENDS * S + _ULP_ENDS * np.finfo(dtype).eps * np.abs(P).max(
            initial=0.0
        )
        lost = (sq < self.s[0] - ends) | (sq > self.s[-1] + ends)
        lost[active] = True
        m[lost] = spf[lost] = np.nan

        return m.reshape(shape).astype(dtype), spf.reshape(shape).astype(dtype)

    def _hub_casing(self, sq, nu=0):
        """Return ``(x_hub, r_hub, x_cas, r_cas)`` at arc-length parameter
        `sq`, blended by :attr:`merge_weight`, or their `nu`-th derivative."""
        weight = self.merge_weight
        if weight == 0.0:
            return self.curves(sq, nu)
        if weight == 1.0:
            return self.curves_merged(sq, nu)
        return (1.0 - weight) * self.curves(sq, nu) + weight * self.curves_merged(
            sq, nu
        )

    @functools.cached_property
    def _m_s(self):
        """Samples of `m` and of the curves' parameter `s` at the same points,
        between which either is interpolated from the other.

        Within each segment `m` is in proportion to the arc length of the
        mid-span line, which is what every consumer takes a step in `m` to
        mean. The parameter `s` is arc length only at the knots: in a tight
        bend spanned by few of them the line runs at a fifth above or below
        its mean speed, and `m` linear in `s` would crowd one end of a row and
        stretch the other.
        """
        # Clustered at every knot, where the speed changes fastest
        u = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, _N_ARC + 1)))[:-1]
        m_tab, s_tab = [], []
        for k in range(self.n_segment):
            knots = self.s[(self._m_knot >= k) & (self._m_knot <= k + 1)]
            sq = np.append((knots[:-1, None] + np.outer(np.diff(knots), u)), knots[-1])
            xh, rh, xc, rc = self._hub_casing(sq)
            arc = ember.util.cum_arc_length(0.5 * np.stack((xh + xc, rh + rc), axis=-1))
            m_tab.append(k + arc[:-1] / arc[-1])
            s_tab.append(sq[:-1])
        m_tab.append([float(self.n_segment)])
        s_tab.append([self.s[-1]])
        # Locked, as the fields are: a cache shared by every caller
        return lock_arrays((np.concatenate(m_tab), np.concatenate(s_tab)))

    @functools.cached_property
    def _seed_tree(self):
        """A k-d tree of a grid of points over the annulus, in single
        precision, and the `m` of each, from which :meth:`evaluate_mspf`
        starts its search.

        Cached, as :attr:`_xr_stations` is, being built once per annulus.
        """
        m = np.linspace(0.0, self.m_max, _N_SEED_M * self.n_segment + 1)
        spf = np.linspace(0.0, 1.0, _N_SEED_SPF)
        xr = self.evaluate_xr(m[:, None], spf[None, :])
        m_grid = np.broadcast_to(m[:, None], xr.shape[:-1])
        pts = lock_arrays(np.ascontiguousarray(xr.reshape(-1, 2), dtype=np.float32))
        return KDTree(pts), lock_arrays(m_grid.ravel())

    @functools.cached_property
    def _xr_stations(self):
        """Hub and casing coordinates at every row inlet and outlet.

        Cached: every station property below reads it, so printing the annulus
        table would otherwise evaluate the splines ten times over for five rows
        of numbers. Caching is safe because the annulus is frozen, and possible
        because `cached_property` writes the instance dict directly rather than
        going through the `__setattr__` that freezing blocks.
        """
        m = np.arange(1, 2 * self.n_row + 1, dtype=float)
        # Locked: the station properties hand out views of these
        return lock_arrays((self.evaluate_xr(m, spf=0.0), self.evaluate_xr(m, spf=1.0)))

    #
    # GEOMETRY AT THE STATIONS
    #

    @property
    def r_hub(self):
        """Hub radii at all row inlet and outlet stations [m]."""
        return self._xr_stations[0][..., 1]

    @property
    def r_tip(self):
        """Casing radii at all row inlet and outlet stations [m]."""
        return self._xr_stations[1][..., 1]

    @property
    def r_mid(self):
        """Mid-span radii at all row inlet and outlet stations [m]."""
        return 0.5 * (self.r_hub + self.r_tip)

    @property
    def r_rms(self):
        """Root-mean-square radii at all row inlet and outlet stations [m]."""
        return np.sqrt(0.5 * (self.r_hub**2 + self.r_tip**2))

    @property
    def htr(self):
        """Hub-to-tip ratio at all row inlet and outlet stations [--]."""
        return self.r_hub / self.r_tip

    def evaluate_span(self, m):
        """Return the hub-to-casing distance at meridional position(s) `m` [m].

        Parameters
        ----------
        m : array_like
            Normalised meridional distance.

        Returns
        -------
        span : ndarray
            Distance from hub to casing at each position [m].

        """
        xr_hub = self.evaluate_xr(m, 0.0)
        xr_cas = self.evaluate_xr(m, 1.0)
        return np.sqrt(np.sum((xr_cas - xr_hub) ** 2.0, axis=-1))

    def evaluate_Am(self, m):
        """Return the annulus area normal to the meridional flow at `m` [m^2].

        The line from hub to casing at fixed `m` is straight, since
        :meth:`evaluate_xr` is linear in span fraction, so swept round the
        axis it is the side of a cone frustum, whose area is exactly
        ``2 pi r_mid span``. That is the area :attr:`MeanLine.Am
        <turbigen.meanline.MeanLine.Am>` means, ``mdot = rho Vm Am``, and the
        two agree at the stations. It is normal to the meridional flow only
        where that line is, as a mean line assumes.

        Parameters
        ----------
        m : array_like
            Normalised meridional distance.

        Returns
        -------
        Am : ndarray
            Annulus area at each position [m^2].

        """
        xr_hub = self.evaluate_xr(m, 0.0)
        xr_cas = self.evaluate_xr(m, 1.0)
        r_mid = 0.5 * (xr_hub[..., 1] + xr_cas[..., 1])
        span = np.sqrt(np.sum((xr_cas - xr_hub) ** 2.0, axis=-1))
        return 2.0 * np.pi * r_mid * span

    def evaluate_chords(self, spf):
        """Return the meridional chord of every segment at span fraction `spf`.

        Segments alternate gap, row, gap, row, ..., gap, so there are
        ``2 * n_row + 1`` of them.
        """
        chords = np.zeros(self.n_segment)
        for i in range(self.n_segment):
            mq = np.linspace(i, i + 1, 100)
            chords[i] = ember.util.arc_length(self.evaluate_xr(mq, spf))
        return chords

    def extract_row(self, i_row):
        """Return the annulus of blade row `i_row` as a :class:`RowAnnulus`.

        Rows occupy the odd segments, so this is where the mapping from a row
        index onto the annulus meridional coordinate lives, and the only place
        it does.
        """
        if not 0 <= i_row < self.n_row:
            raise IndexError(
                f"Blade row {i_row} is out of range for an annulus with "
                f"{self.n_row} rows."
            )
        return RowAnnulus(
            self.evaluate_xr,
            2 * i_row + 1,
            self.evaluate_chords(0.5)[2 * i_row + 1],
            self.evaluate_mspf,
        )

    def to_string(self):
        """Tabular string representation of the annulus at row stations."""
        m = np.arange(1, 2 * self.n_row + 1, dtype=float)
        span = self.evaluate_span(m)
        cx_row = self.evaluate_chords(0.5)[1::2]
        span_row = 0.5 * (span[::2] + span[1::2])
        properties = [
            ("r_rms/m", self.r_rms, ".4f"),
            ("r_hub/m", self.r_hub, ".4f"),
            ("r_tip/m", self.r_tip, ".4f"),
            # Both of these are the true distance and the true area, normal to
            # the meridional flow, so that they agree with MeanLine.span and
            # MeanLine.Am. A radial difference r_tip - r_hub is the span
            # projected onto the axis, shorter by cos(Beta), and
            # pi * (r_tip**2 - r_hub**2) is the area projected the same way.
            ("Am/m2", self.evaluate_Am(m), ".4f"),
            ("htr", self.htr, ".4f"),
            ("cx/m", cx_row, ".4f"),
            ("AR", span_row / cx_row, ".4f"),
        ]
        return turbigen._util.format_table("Annulus:", self.n_row, properties)


class AnnulusDesign(Node):
    """Specify the shape of an annulus around a given mean line.

    The :doc:`/annulus` page covers the shapes that ship with
    :program:`turbigen` and how a design is run.
    """

    def design(self, mean_line) -> Annulus:
        """Return the annulus this design describes for `mean_line`."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement design(self, mean_line)"
        )


class PchipAnnulus(AnnulusDesign):
    """Hub and casing lines fitted as PCHIP curves in arc-length space.

    Everything about the fit is here: the control points placed from the mean
    line, the arc-length iteration, the duct extensions, the nozzle scaling and
    the merge blend. A member supplies one thing, :meth:`segment_lengths`, and
    that is the whole difference between the designs below.

    Deliberately not selectable --- it declares no ``type``, so it is not in
    the registry and cannot appear in a config file. It is the shared body of
    two designs, not a third one.
    """

    nozzle_ratio: float = 1.0
    """Area at the outlet over that at the last row's exit [--].

    The outlet duct runs straight on at the exit pitch angle, at the area of
    the last row's exit for :attr:`nozzle_start` of its length, then
    contracts smoothly, with no change in slope at either end, to this.
    """

    nozzle_start: float = 0.5
    """Fraction of the outlet duct's length at constant area [--]."""

    merge_weight: float = 1.0
    """Blend towards a curve fitted through the endpoints only [--].

    At 1 the hub and casing follow a curve fitted through the first and last
    segments alone, which is smooth across the rows at the cost of missing the
    mean line's area, by a few per cent, at the stations between. At 0 they pass
    through every station. Values between blend the two. All are the same on
    an annulus of one row, which has no stations between.
    """

    def segment_lengths(self, span_avg, cos_Beta_avg):
        """Return the meridional arc length of each segment [m].

        Arc length rather than axial length, because it is what both the
        parameterisation and the duct extensions are measured in; the axial
        length follows from the pitch angle. A design that states axial chords
        divides by `cos_Beta_avg` to get here, and one that states aspect
        ratios never needs it at all.

        Parameters
        ----------
        span_avg : ndarray, shape (n_segment,)
            Annulus span averaged over each segment [m].
        cos_Beta_avg : ndarray, shape (n_segment,)
            Cosine of the pitch angle averaged over each segment [--].

        Returns
        -------
        Ds : ndarray, shape (n_segment,)
            Meridional arc length of each segment [m].

        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement "
            f"segment_lengths(self, span_avg, cos_Beta_avg)"
        )

    def design(self, mean_line):
        # The annulus is addressed by station in streamwise order, whereas a
        # mean line is stored (2, n_row) by station and row.
        flat = mean_line.flat
        r_mid = np.asarray(flat.r_mid, dtype=float)
        span = np.asarray(flat.span, dtype=float)
        Beta = np.asarray(flat.Beta, dtype=float)

        n_station = r_mid.size
        n_row = n_station // 2
        n_segment = 2 * n_row + 1

        if not 0.0 <= self.merge_weight <= 1.0:
            raise ValueError(f"merge_weight={self.merge_weight} must lie in [0, 1].")
        if not 0.0 <= self.nozzle_start < 1.0:
            raise ValueError(f"nozzle_start={self.nozzle_start} must lie in [0, 1).")
        self._check_mean_line(Beta, n_row)

        # Ask the design how long each segment is, and take the axial length
        # from the pitch angle rather than the other way round.
        span_avg = _segment_average(span)
        cos_Beta = np.cos(np.radians(_segment_average(Beta)))
        Ds = np.asarray(self.segment_lengths(span_avg, cos_Beta), dtype=float)
        if Ds.shape != (n_segment,):
            raise ValueError(
                f"{type(self).__name__}.segment_lengths must return one length "
                f"per segment, expected {(n_segment,)} but got {Ds.shape}."
            )
        Dx = Ds * cos_Beta

        # Integrate for the mid-span axial coordinates, origin at the first
        # row leading edge
        x_mid = ember.util.cumsum0(Dx)
        x_mid -= x_mid[1]

        # Control points at the stations, with straight ducts at constant pitch
        # angle ahead and behind. The outlet duct has _N_DUCT intervals, so
        # that its area follows the nozzle all along rather than at its ends.
        f = np.linspace(0.0, 1.0, _N_DUCT + 1)[1:]
        sin_Beta_in, sin_Beta_out = np.sin(np.radians(Beta[[0, -1]]))
        r_duct = r_mid[-1] + f * Ds[-1] * sin_Beta_out
        A_duct = self._nozzle_area(f)
        x_duct, r_duct, span_duct = self._nozzle_lines(
            x_mid[-2] + f * Dx[-1],
            r_duct,
            span[-1] * r_mid[-1],
            A_duct,
            Beta[-1],
            span[-1],
        )
        x_mid = np.concatenate((x_mid[:-1], x_duct))
        r_mid_ext = np.concatenate(([r_mid[0] - Ds[0] * sin_Beta_in], r_mid, r_duct))
        span_ext = np.concatenate(([span[0]], span, span_duct))
        Beta_ext = np.concatenate(([Beta[0]], Beta, np.full(_N_DUCT, Beta[-1])))
        Ds = np.concatenate((Ds[:-1], np.full(_N_DUCT, Ds[-1] / _N_DUCT)))
        m_knot = np.concatenate((np.arange(n_segment, dtype=float), n_segment - 1 + f))

        # Hub and casing control points
        sin_B = np.sin(np.radians(Beta_ext))
        cos_B = np.cos(np.radians(Beta_ext))
        xhub = x_mid + 0.5 * span_ext * sin_B
        rhub = r_mid_ext - 0.5 * span_ext * cos_B
        xcas = x_mid - 0.5 * span_ext * sin_B
        rcas = r_mid_ext + 0.5 * span_ext * cos_B

        s_init = ember.util.cumsum0(Ds)
        s, curves = _fit_pchips(s_init, xhub, rhub, xcas, rcas, Ds)

        # A design that sets the lines inside its rows adds points there,
        # placed against this first fit, and the curves are fitted again
        plain = Annulus(s, m_knot, curves, curves, 0.0, n_row)
        added = self._row_points(
            plain, xhub, rhub, xcas, rcas, Ds, m_knot, span_ext, r_mid_ext
        )
        if added is not None:
            xhub, rhub, xcas, rcas, Ds, m_knot = added
            s_init = ember.util.cumsum0(Ds)
            s, curves = _fit_pchips(s_init, xhub, rhub, xcas, rcas, Ds)

        # A second fit through the endpoints only, for the merged blend. When
        # the weight is zero it is never evaluated, so do not pay for it.
        if self.merge_weight > 0.0:
            ends = np.flatnonzero((m_knot <= 1.0) | (m_knot >= n_segment - 1))
            s_ends = s_init[ends]
            _, curves_merged = _fit_pchips(
                s_ends,
                xhub[ends],
                rhub[ends],
                xcas[ends],
                rcas[ends],
                np.diff(s_ends),
            )
        else:
            curves_merged = curves

        return Annulus(
            s,
            m_knot,
            curves,
            curves_merged,
            self.merge_weight,
            n_row,
        )

    def _check_mean_line(self, Beta, n_row):
        """Refuse a mean line this design cannot make an annulus round, given
        the pitch angle at every station [deg] and the number of rows."""

    def _row_points(self, plain, xhub, rhub, xcas, rcas, Ds, m_knot, span, r_mid):
        """Return control points and segment lengths with points added inside
        the rows, or None to keep the stations' alone; see
        :func:`_row_area_points` for the arguments."""
        return None

    def _nozzle_lines(self, x, r, rs_exit, A, Beta, span_exit):
        """Return the outlet duct's mid-line `x`, `r` and span at its knots.

        `x`, `r` are the straight mid-line the duct would have at constant
        area, `rs_exit` the product of radius and span at the last row's exit,
        `A` the area at the knots over the exit's, `Beta` the duct's pitch
        angle [deg] and `span_exit` the span at the last row's exit [m]. Here
        the mid-line stays straight and the hub and casing move alike about
        it, so the span is ``A rs_exit / r``.
        """
        return x, r, A * rs_exit / r

    def _nozzle_area(self, f):
        """Return the outlet duct's area at fractions `f` of its length, over
        the area at the last row's exit [--]."""
        t = np.clip((f - self.nozzle_start) / (1.0 - self.nozzle_start), 0.0, 1.0)
        return 1.0 - (1.0 - self.nozzle_ratio) * t**2 * (3.0 - 2.0 * t)


class FixedAxialChord(PchipAnnulus):
    """Annulus with a prescribed axial chord for each row and gap.

    Note that an axial chord cannot describe a segment at 90 degrees pitch
    angle, so this method does not work for radial machines."""

    type: ClassVar[str] = "fixed_axial_chord"

    cx_row: tuple[float, ...]
    """Axial chord of each blade row [m], length n_row."""

    cx_gap: tuple[float, ...]
    """Axial chord of each gap, including the inlet and exit ducts [m],
    length n_row + 1."""

    def segment_lengths(self, span_avg, cos_Beta_avg):
        Dx = _interleave(self.cx_row, self.cx_gap, len(span_avg), "cx_row", "cx_gap")
        return Dx / cos_Beta_avg


class AspectRatio(PchipAnnulus):
    """Annulus with a prescribed span-to-chord ratio for each row and gap.

    The chord is meridional, and the span it is measured against is the mean
    of the inlet and outlet spans of each segment.
    """

    type: ClassVar[str] = "aspect_ratio"

    AR_row: tuple[float, ...]
    """Span-to-meridional-chord ratio of each blade row [--], length n_row."""

    AR_gap: tuple[float, ...]
    """Span-to-meridional-chord ratio of each gap, including the inlet and
    exit ducts [--], length n_row + 1."""

    def __post_init__(self):
        # Checked on the way in rather than at design time, because it needs
        # no mean line: a non-positive aspect ratio is wrong on sight.
        for name, given in dict(AR_row=self.AR_row, AR_gap=self.AR_gap).items():
            values = np.asarray(given, dtype=float)
            if np.any(values <= 0.0):
                raise ValueError(f"{name} must be positive, got {list(values)}.")

    def segment_lengths(self, span_avg, cos_Beta_avg):
        AR = _interleave(self.AR_row, self.AR_gap, len(span_avg), "AR_row", "AR_gap")
        return span_avg / AR


class ImpellerAnnulus(AspectRatio):
    """Annulus of a single radial rotor: a compressor impeller and the vaneless
    diffuser behind it, or a radial-inflow turbine rotor and the vaneless
    space ahead of it.

    Lengths are set by aspect ratio, as :class:`AspectRatio`'s. Two things are
    fixed rather than left to the fit:

    * Through the rotor the area is linear in the mid-line radius, from
      the leading edge's to the trailing edge's: it changes only as the
      passage moves out or in, as the relative flow's capacity does. Fitted through
      the stations alone, an impeller holds its area through the inducer and
      takes the whole change in a short stretch round the bend.
    * The outlet duct's hub runs straight on from the trailing edge at the
      exit pitch angle, a flat diffuser wall for a radial exit or a straight
      exhaust for an axial one, and the casing makes the whole of the
      nozzle's change of area.

    The nozzle contracts from the trailing edge unless :attr:`nozzle_start`
    says otherwise. There is no merge blend, since it would move the points
    that set the area. A vaneless diffuser's hub standing still is a choice
    of the mesh, under :attr:`turbigen.mesh.Mesher.endwalls`.
    """

    type: ClassVar[str] = "impeller"

    nozzle_start: float = 0.0
    """Fraction of the outlet duct's length at constant area [--]."""

    merge_weight: float = 0.0
    """Zero, the only value an impeller annulus takes [--]."""

    def __post_init__(self):
        super().__post_init__()
        if self.merge_weight != 0.0:
            raise ValueError(
                f"merge_weight={self.merge_weight}: an impeller annulus has no "
                "merge blend, which would move the points that set its area."
            )
        if len(self.AR_row) != 1:
            raise ValueError(
                f"AR_row={list(self.AR_row)}: an impeller annulus has one row."
            )

    def _check_mean_line(self, Beta, n_row):
        if n_row != 1:
            raise ValueError(
                f"An impeller annulus has one row, but the mean line has {n_row}."
            )
        if not (abs(Beta[0]) > _BETA_RADIAL or abs(Beta[-1]) > _BETA_RADIAL):
            raise ValueError(
                f"An impeller annulus needs a radial inlet or a radial exit, but the "
                f"pitch angles are {Beta[0]:.3g} and {Beta[-1]:.3g} degrees, "
                f"neither over {_BETA_RADIAL:g}."
            )

    def _row_points(self, plain, xhub, rhub, xcas, rcas, Ds, m_knot, span, r_mid):
        return _row_area_points(plain, xhub, rhub, xcas, rcas, Ds, m_knot, span, r_mid)

    def _nozzle_lines(self, x, r, rs_exit, A, Beta, span_exit):
        """Return the outlet duct's mid-line `x`, `r` and span at its knots,
        the hub held on the straight line from the trailing edge's.

        The hub is the constant-area duct's mid-line less half the exit span
        along the normal `e`, so the mid-line is that plus half the span,
        ``r + (s - span_exit) e_r / 2``, and the span is the root of
        ``(r + (s - span_exit) e_r / 2) s = A rs_exit``.
        """
        e = np.array([-np.sin(np.radians(Beta)), np.cos(np.radians(Beta))])
        c = 0.5 * e[1]
        K = A * rs_exit
        b = r - c * span_exit
        # The root that is K / r when the radius does not change across the
        # duct, in the form without cancellation
        s = 2.0 * K / (b + np.sqrt(b**2 + 4.0 * c * K))
        d = 0.5 * (s - span_exit)
        return x + d * e[0], r + d * e[1], s
