"""Machines for turbigen's passage mesher from blade section coordinates, in a
straight annulus of constant radii."""

import csv
import dataclasses

import ember.util
import numpy as np
from scipy.interpolate import splev, splprep
from turbigen.blade import CHORD_FRACTION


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


def split(loop, sigma):
    """Upper then lower surface of a closed section, (2, n, 2), from the leading edge
    to the trailing edge at CHORD_FRACTION of their arc lengths, and the fraction at
    which each begins to turn round the trailing edge."""
    if np.hypot(*(loop[0] - loop[-1])) > 1e-9:
        loop = np.vstack((loop, loop[:1]))
    tck, _ = splprep(loop.T, s=len(loop) * sigma**2, per=1)
    u = np.linspace(0.0, 1.0, 40001)
    xy = np.stack(splev(u, tck), -1)
    # Ends furthest from each other
    i_TE = int(xy[:, 0].argmax())
    for _ in range(20):
        i_LE = int(np.hypot(*(xy - xy[i_TE]).T).argmax())
        i_new = int(np.hypot(*(xy - xy[i_LE]).T).argmax())
        if i_new == i_TE:
            break
        i_TE = i_new
    ring = np.roll(xy[:-1], -i_LE, axis=0)
    k = (i_TE - i_LE) % (len(xy) - 1)
    sides = [ring[: k + 1], np.vstack((ring[k:], ring[:1]))[::-1]]
    if sides[0][:, 1].mean() < sides[1][:, 1].mean():
        sides = sides[::-1]
    out, caps = [], []
    for side in sides:
        s = ember.util.cum_arc_length(side)
        d = np.gradient(side, axis=0)
        phi = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        kappa = np.abs(np.gradient(phi, s))
        near = s > 0.93 * s[-1]
        edge = np.flatnonzero(near & (kappa > 0.4 * kappa[near].max()))[0]
        caps.append(float(s[edge] / s[-1]))
        f = CHORD_FRACTION * s[-1]
        out.append(np.stack([np.interp(f, s, side[:, c]) for c in (0, 1)], -1))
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
        made = [split(q, sigma) for q in loops]
        self.sides = np.array([m[0] for m in made])
        self.caps = np.array([m[1] for m in made])
        self.radii = np.atleast_1d(radii).astype(float)

    def at_r(self, r, field):
        w = [
            np.prod([(r - b) / (a - b) for b in self.radii if b != a])
            for a in self.radii
        ]
        return np.tensordot(w, field, 1)

    def place(self, annulus, i_row):
        self.annulus, self.i_row = annulus, i_row
        e = np.array([self.evaluate_swept_m([0.0, 1.0], s) for s in (0, 0.5, 1)])
        self.swept = bool(np.abs(e - [0.0, 1.0]).max() > 1e-9)

    def _r(self, spf):
        return self.annulus.r[0] + spf * (self.annulus.r[1] - self.annulus.r[0])

    def xy(self, spf):
        return self.at_r(self._r(spf), self.sides)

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
        return np.stack([np.interp(m, CHORD_FRACTION, xrt[:, i]) for i in range(3)], -1)

    def evaluate_TE_cap(self, spf):
        return tuple(self.at_r(self._r(spf), self.caps))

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
            x = (
                b.at_r(0.5 * (r_hub + r_tip), b.sides)[..., 0]
                if len(b.radii) > 1
                else b.sides[0, ..., 0]
            )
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
