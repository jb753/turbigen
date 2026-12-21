"""Machines for turbigen's passage mesher from blade section coordinates, in a
straight annulus of constant radii."""

import csv
import dataclasses

import ember.util
import numpy as np
from scipy.interpolate import splev, splprep
import turbigen.blade


def read_loops(path, scale=1e-3):
    """Sections of a file of (rt, x) column pairs, each (n, 2) as (x, rt)."""
    with open(path) as f:
        raw = list(csv.reader(f))[2:]
    loops = []
    for c in range(len(raw[0]) // 2):
        a = np.array(
            [[float(q[2 * c + 1]), float(q[2 * c])] for q in raw if q[2 * c].strip()]
        )
        loops.append(a * scale)
    return loops


def opposite(sides, arcs, n=400):
    """Arc lengths along the two surfaces `sides` (m, 2) of points that face each other,
    at the blade's M_EVAL of the way along the line midway between them.

    They face each other where one circle inside the blade touches both. Round the edges,
    beyond the last such circles, each surface is shared out evenly."""
    a, b = (
        np.stack(
            [np.interp(np.linspace(0, s[-1], 8 * n), s, q[:, c]) for c in (0, 1)], -1
        )
        for q, s in zip(sides, arcs)
    )
    s_a, s_b = (np.linspace(0.0, s[-1], 8 * n) for s in arcs)
    d = np.gradient(a, axis=0)
    inward = np.stack((d[:, 1], -d[:, 0]), -1) / np.linalg.norm(d, axis=1)[:, None]
    at, facing = [], []
    for i in range(0, len(a), 8):
        to = b - a[i]
        ahead = to @ inward[i]
        r = np.where(
            ahead > 0.0, (to**2).sum(1) / np.maximum(2.0 * ahead, 1e-300), np.inf
        )
        k = int(np.argmin(r))
        # Not a circle that touches the same surface again first
        own = a - a[i]
        h = own @ inward[i]
        far = np.abs(s_a - s_a[i]) > 4.0 * s_a[1]
        r_own = np.where(
            (h > 0.0) & far, (own**2).sum(1) / np.maximum(2.0 * h, 1e-300), np.inf
        )
        if np.isfinite(r[k]) and r_own.min() >= 0.999 * r[k] and 0 < k < len(b) - 1:
            # Round the edges one point can face many: none much further from either edge
            # than the one it faces
            far_LE = s_a[i], s_b[k]
            far_TE = s_a[-1] - s_a[i], s_b[-1] - s_b[k]
            alike = all(max(q) < 1.6 * min(q) for q in (far_LE, far_TE))
            if alike and (not facing or s_b[k] > facing[-1]):
                at.append(s_a[i])
                facing.append(s_b[k])
    s_a, s_b = np.array([0.0, *at, arcs[0][-1]]), np.array([0.0, *facing, arcs[1][-1]])
    mid = 0.5 * sum(
        np.stack([np.interp(p, s, q[:, c]) for c in (0, 1)], -1)
        for p, s, q in zip((s_a, s_b), arcs, sides)
    )
    f = ember.util.cum_arc_length(mid)
    f += 1e-6 * f[-1] * np.linspace(0.0, 1.0, len(f))
    return [np.interp(turbigen.blade.Blade.M_EVAL, f / f[-1], p) for p in (s_a, s_b)]


def nose(xy, i_TE, n=1600):
    """The point of the closed line `xy` in the middle of its nose: the points touched by
    the circles inside it whose centres are furthest from the trailing edge `i_TE`. The
    point itself furthest from there may be well round on to the suction side."""
    step = (len(xy) - 1) // n
    P = xy[:-1:step]
    d = np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0)
    inward = np.stack((-d[:, 1], d[:, 0]), -1) / np.linalg.norm(d, axis=1)[:, None]
    if np.sum(inward * (P.mean(0) - P)) < 0.0:
        inward = -inward
    to = P[None] - P[:, None]
    ahead = np.einsum("ijk,ik->ij", to, inward)
    apart = np.abs(np.arange(len(P))[:, None] - np.arange(len(P))[None])
    apart = np.minimum(apart, len(P) - apart)
    r = np.where(
        (ahead > 0.0) & (apart > 8),
        (to**2).sum(-1) / np.maximum(2.0 * ahead, 1e-300),
        np.inf,
    ).min(1)
    off = np.linalg.norm(P + r[:, None] * inward - xy[i_TE], axis=1)
    i = int(off.argmax())
    near = off > off[i] - 0.1 * r[i]
    # The run of them that holds the furthest
    a = b = 0
    while near[(i - a - 1) % len(P)]:
        a += 1
    while near[(i + b + 1) % len(P)]:
        b += 1
    return ((i + (b - a) // 2) % len(P)) * step


N_LOOP = 8001
"""Points round each section's outline, from its trailing edge and back to it."""


def outline(loop, sigma):
    """The closed section `loop` from its trailing edge round to it again,
    (:data:`N_LOOP`, 2), evenly along it, higher side first, and how much of the way
    round its leading edge is. Smoothed to about `sigma` of its points."""
    if np.hypot(*(loop[0] - loop[-1])) > 1e-9:
        loop = np.vstack((loop, loop[:1]))
    tck, _ = splprep(loop.T, s=len(loop) * sigma**2, per=1)
    xy = np.stack(splev(np.linspace(0.0, 1.0, 40001), tck), -1)
    i_LE = nose(xy, int(xy[:, 0].argmax()))
    i_TE = nose(xy, i_LE)
    ring = np.roll(xy[:-1], -i_TE, axis=0)
    k = (i_LE - i_TE) % len(ring)
    if ring[:k, 1].mean() < ring[k:, 1].mean():
        ring, k = np.roll(ring[::-1], 1, axis=0), len(ring) - k
    ring = np.vstack((ring, ring[:1]))
    s = ember.util.cum_arc_length(ring)
    even = np.linspace(0.0, s[-1], N_LOOP)
    xy = np.stack([np.interp(even, s, ring[:, c]) for c in (0, 1)], -1)
    return xy, s[k] / s[-1]


def level(xy, at, want):
    """The outline `xy` with its points moved along it so its leading edge, `at` of the
    way round, is `want` of it. They do so smoothly, at no other rate one side of an edge
    than the other, so outlines blended point by point are as smooth there as they are."""
    f = np.linspace(0.0, 1.0, len(xy))
    moved = f + (want - at) * np.sin(np.pi * f) ** 2
    return np.stack([np.interp(f, moved, xy[:, c]) for c in (0, 1)], -1)


def split(ring, i_LE):
    """Upper then lower surface of the outline `ring`, (2, n, 2), from the leading edge to
    the trailing edge at the blade's M_EVAL along the camber line, points of one facing those
    of the other, and the fraction at which each begins to turn round the trailing
    edge."""
    sides = ring[: i_LE + 1][::-1], ring[i_LE:]
    arcs = [ember.util.cum_arc_length(side) for side in sides]
    out, caps = [], []
    for side, s, place in zip(sides, arcs, opposite(sides, arcs)):
        d = np.gradient(side, axis=0)
        phi = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        kappa = np.abs(np.gradient(phi, s))
        near = s > 0.93 * s[-1]
        edge = np.flatnonzero(near & (kappa > 0.4 * kappa[near].max()))[0]
        caps.append(float(np.interp(s[edge], place, turbigen.blade.Blade.M_EVAL)))
        out.append(np.stack([np.interp(place, s, side[:, c]) for c in (0, 1)], -1))
    return np.array(out), np.array(caps)


class Annulus:
    """Cylinders at two radii, m linear in x between the stations."""

    def __init__(self, x, r_hub, r_tip):
        self.x, self.r = np.asarray(x, float), (r_hub, r_tip)
        self.n_segment = len(self.x) - 1
        self.m_max = float(self.n_segment)

    def evaluate_xr(self, m, spf):
        x = np.interp(m, np.arange(len(self.x)), self.x)
        r = self.r[0] + np.asarray(spf, float) * (self.r[1] - self.r[0])
        return np.stack(np.broadcast_arrays(x, r), -1).astype(float)

    def m_of_x(self, x):
        return np.interp(x, self.x, np.arange(len(self.x)))

    def evaluate_mspf(self, xr, tol=None):
        xr = np.asarray(xr)
        spf = (xr[..., 1] - self.r[0]) / (self.r[1] - self.r[0])
        return self.m_of_x(xr[..., 0]), spf

    def evaluate_span(self, m):
        return np.full(np.shape(m), self.r[1] - self.r[0])

    def evaluate_chords(self, spf):
        return np.diff(self.x)


class Blade:
    """Sections at given radii, interpolated by the polynomial through them all."""

    round_TE = True
    suction_is_upper = True

    def __init__(self, loops, radii, sigma):
        made = [outline(q, sigma) for q in loops]
        self.i_LE = round(float(np.mean([at for _, at in made])) * (N_LOOP - 1))
        want = self.i_LE / (N_LOOP - 1)
        self.rings = np.array([level(xy, at, want) for xy, at in made])
        self.radii = np.atleast_1d(radii).astype(float)
        self._made = {}

    def at_r(self, r):
        """The surfaces and where they turn round the trailing edge, as :func:`split`
        gives them, at radius `r`: of the sections' outlines blended, not blended
        themselves, as facing points are not spaced alike on each."""
        if r not in self._made:
            w = [
                np.prod([(r - b) / (a - b) for b in self.radii if b != a])
                for a in self.radii
            ]
            self._made[r] = split(np.tensordot(w, self.rings, 1), self.i_LE)
        return self._made[r]

    def place(self, annulus, i_row):
        self.annulus, self.i_row = annulus, i_row
        e = np.array([self.evaluate_swept_m([0.0, 1.0], s) for s in (0, 0.5, 1)])
        self.swept = bool(np.abs(e - [0.0, 1.0]).max() > 1e-9)

    def _r(self, spf):
        return self.annulus.r[0] + spf * (self.annulus.r[1] - self.annulus.r[0])

    def xy(self, spf):
        return self.at_r(self._r(spf))[0]

    def evaluate_section(self, spf):
        r = self._r(spf)
        return tuple(
            np.stack(
                (
                    s[:, 0],
                    np.full(len(s), r),
                    s[:, 1] / r,
                    self.annulus.m_of_x(s[:, 0]),
                ),
                -1,
            )
            for s in self.xy(spf)
        )

    def evaluate_camber(self, spf, m=None):
        r = self._r(spf)
        c = self.xy(spf).mean(0)
        xrt = np.stack((c[:, 0], np.full(len(c), r), c[:, 1] / r), -1)
        if m is None:
            return xrt
        return np.stack(
            [np.interp(m, turbigen.blade.Blade.M_EVAL, xrt[:, i]) for i in range(3)], -1
        )

    def evaluate_TE_cap(self, spf):
        return tuple(self.at_r(self._r(spf))[1])

    def evaluate_swept_m(self, m, spf):
        x = self.xy(spf)[..., 0]
        x = x.min() + np.asarray(m, float) * np.ptp(x)
        return self.annulus.m_of_x(x) - (2 * self.i_row + 1)

    def evaluate_chord(self, spf):
        return float(np.ptp(self.xy(spf)[..., 0]))


@dataclasses.dataclass
class Row:
    blade: Blade
    n_blade: int
    tip_gap: float


class Machine:
    def __init__(self, blades, n_blade, tip, r_hub, r_tip, L_in, L_out):
        """Ducts L_in and L_out axial chords of the end rows long."""
        ends = []
        for b in blades:
            x = b.at_r(0.5 * (r_hub + r_tip))[0][..., 0]
            ends += [x.min(), x.max()]
        x = [
            ends[0] - L_in * (ends[1] - ends[0]),
            *ends,
            ends[-1] + L_out * (ends[-1] - ends[-2]),
        ]
        self.annulus = Annulus(x, r_hub, r_tip)
        self.rows = [Row(b, n, t) for b, n, t in zip(blades, n_blade, tip)]
        for i, b in enumerate(blades):
            b.place(self.annulus, i)
