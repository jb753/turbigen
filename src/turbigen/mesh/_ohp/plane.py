"""Surfaces of constant span fraction as planes, and the blade on them.

What the passage mesher's modules share: conformal coordinates, the blade's outline
and arc lengths along it, and small tools for laying out blocks and spacing nodes.
"""

import functools
import itertools

import ember.util
import numpy as np
from pykdtree.kdtree import KDTree

from turbigen.mesh import _clusterfunc as clusterfunc
from turbigen.mesh import _elliptic as elliptic
from turbigen.blade import Blade

from turbigen.mesh._hmesh import _by_theta

# scipy is imported in the functions that use it, so that importing turbigen,
# as every command does, does not pay for it.

LABELS = ("O", "P", "LE", "Pin", "TE", "Pout", "up", "dn")
"""Block names, in the order blocks are held."""


CORNER_COS, CORNER_SIN = np.cos(np.pi / 3.0), np.sin(np.pi / 3.0)
"""Direction of an edge out of a corner of the O block, against the O block's
face and its outward normal there."""


DTYPE = np.float32
"""Precision the planes are held, swept, refined and polished in: the
finished grid is stored in single precision, and the sweeps run faster in
it. Only their geometry is worked out in double before."""


N_MERID = 4001
"""Samples along the annulus the conformal coordinate is integrated over."""


class ConformalMap:
    """Conformal coordinates on one surface of constant span fraction.

    Parameters
    ----------
    annulus : Annulus
        The annulus the surface is in.
    spf : float
        Span fraction of the surface.
    m_lo, m_hi : float
        Range of annulus meridional coordinate to cover.

    """

    def __init__(self, annulus, spf, m_lo, m_hi):
        self.annulus = annulus
        self.spf = spf
        # With the joins between the annulus's segments among the samples:
        # `m` runs on at a different rate either side of one, so `m'`, linear
        # in `m` between samples, would cut the corner there.
        # Less any sample a rounding error from one, which would leave a
        # segment of no length.
        joins = np.arange(np.ceil(m_lo), np.floor(m_hi) + 1.0)
        m = np.linspace(m_lo, m_hi, N_MERID)
        near = np.isclose(m[:, None], joins[None, :], rtol=0.0, atol=1e-9).any(axis=1)
        self.m = np.union1d(m[~near], joins)
        self.xr = annulus.evaluate_xr(self.m, spf)
        ds = np.linalg.norm(np.diff(self.xr, axis=0), axis=-1)
        r_mid = 0.5 * (self.xr[1:, 1] + self.xr[:-1, 1])
        self.mp = np.concatenate(([0.0], np.cumsum(ds / r_mid)))

    def m_from_mp(self, mp):
        """Return annulus meridional coordinate at conformal coordinate `mp`."""
        return np.interp(mp, self.mp, self.m)

    def mp_from_m(self, m):
        """Return conformal coordinate at annulus meridional coordinate `m`."""
        return np.interp(m, self.m, self.mp)

    def xr_from_mp(self, mp):
        """Return axial and radial coordinates (..., 2) on the surface at `mp`.

        Evaluated on the annulus itself rather than interpolated, so every node
        lies exactly on the surface it was meshed on.
        """
        mp = np.asarray(mp)
        # Allowed past the ends by the rounding of its precision there, in
        # which a node put on an end can come out a little beyond it.
        eps = np.finfo(mp.dtype).eps if mp.dtype.kind == "f" else 0.0
        tol = max(1e-9, 16 * eps * np.abs(self.mp).max())
        if mp.min() < self.mp[0] - tol or mp.max() > self.mp[-1] + tol:
            raise ValueError("Conformal coordinate outside the mapped range.")
        mp = np.clip(mp, self.mp[0], self.mp[-1])
        return self.annulus.evaluate_xr(self.m_from_mp(mp), self.spf)

    @functools.cached_property
    def _tree(self):
        """A search tree of the samples, built only if asked for."""
        return KDTree(np.asarray(self.xr, dtype=DTYPE))

    def mp_from_xr(self, xr):
        """Return the conformal coordinate of points (..., 2) on the surface.

        Each point is projected onto the nearer of the two sampled segments
        either side of its nearest sample.
        """
        pts = np.reshape(xr, (-1, 2))
        mp = _project(self.xr, self.mp, self._tree, pts)
        return mp.reshape(np.shape(xr)[:-1])


def _plane_topology(xy, pitch, stencils=True):
    """Return the topology of a plane of a row's main blocks `xy`, coarse or
    refined: the O block's blade nodes fixed, the inlet and outlet sliding,
    and where the blocks ahead of and behind the blade end; with the
    sweeps' `stencils`, or only what the polish needs."""
    shapes = [B.shape[:2] for B in xy]
    fixed = [np.zeros(sh, dtype=bool) for sh in shapes]
    slide = [np.zeros(sh, dtype=bool) for sh in shapes]
    fixed[0][:, 0] = True
    slide[6][0, :] = True
    slide[7][-1, :] = True
    # Where the blocks ahead of and behind the blade end, held where `cut`
    # and `cut_mixing` put them rather than drawn along by the smoothing: the
    # faces of the inlet and outlet blocks nearer the blade, unless a block
    # is no more than its two faces, to be extruded once refined
    if shapes[6][0] > 2:
        slide[6][-1, :] = True
    if shapes[7][0] > 2:
        slide[7][0, :] = True
    return elliptic.PlaneTopology(
        xy,
        pitch=pitch,
        fixed=fixed,
        slide=slide,
        stencils=stencils,
    )


def _project(wall, s_wall, tree, pts, closed=False):
    """Return `s_wall`, sampled along `wall` (n, 2), at the point of `wall`
    nearest each of `pts` (m, 2).

    On the segment either side of the nearest sample, so between samples
    rather than snapped to one. A `closed` line, its last sample its first
    again, has segments either side of its seam too: a point just before
    the seam, whose nearest sample may be the first, is on the last segment.
    """
    k = tree.query(np.asarray(pts, dtype=DTYPE))[1]
    if closed:
        n = len(wall) - 1
        k = k % n
        pairs = ((np.where(k == 0, n - 1, k - 1), np.where(k == 0, n, k)), (k, k + 1))
    else:
        k = np.clip(k, 1, len(wall) - 2)
        pairs = ((k - 1, k), (k, k + 1))
    best_d = np.full(len(pts), np.inf)
    best_s = np.zeros(len(pts))
    for a, b in pairs:
        A, B = wall[a], wall[b]
        AB = B - A
        t = np.clip(np.sum((pts - A) * AB, axis=1) / np.sum(AB * AB, axis=1), 0, 1)
        d = np.linalg.norm(A + t[:, None] * AB - pts, axis=1)
        better = d < best_d
        best_d[better] = d[better]
        best_s[better] = (s_wall[a] + t * (s_wall[b] - s_wall[a]))[better]
    return best_s


def _wall_arc(plane, nodes):
    """Return where `nodes` (n, 2) lie along the closed line of `plane`'s
    blade, unwrapped to increase from the first, which the last closes on."""
    wall = plane["wall"]
    # Kept with the plane, which asks for them several times
    if "wall_tree" not in plane:
        plane["wall_s"] = ember.util.cum_arc_length(wall)
        plane["wall_tree"] = KDTree(np.asarray(wall, dtype=DTYPE))
    s_wall = plane["wall_s"]
    S = s_wall[-1]
    s_c = _unwrap(_project(wall, s_wall, plane["wall_tree"], nodes, True), S)
    s_c[-1] = s_c[0] + S
    return s_c


def _unwrap(s, S):
    """Return arc lengths `s` round a closed line of length `S`, one per node
    from its start to its end, each on the side of the cut its node is.

    A node near either end can land just across the cut, at the far end of
    the line; it is put back by a turn of `S`, past the start or the end.
    """
    s = s.copy()
    half = len(s) // 2
    s[:half] = np.where(s[:half] > 0.75 * S, s[:half] - S, s[:half])
    s[half:] = np.where(s[half:] < 0.25 * S, s[half:] + S, s[half:])
    return s


def _bend(A, dA, B, dB, n):
    """Return `n + 1` points (n + 1, 2) on a cubic from `A` to `B`, leaving `A`
    along `dA` and arriving at `B` along `dB`, evenly in its parameter."""
    L = np.linalg.norm(B - A) / 3.0
    t = np.linspace(0.0, 1.0, n + 1)[:, None]
    P1, P2 = A + L * dA, B - L * dB
    return (
        (1 - t) ** 3 * A
        + 3 * (1 - t) ** 2 * t * P1
        + 3 * (1 - t) * t**2 * P2
        + t**3 * B
    )


def _pairs(marks):
    """Return the stretches between consecutive `marks`."""
    return list(itertools.pairwise(marks))


def _up8(n):
    """Return `n` rounded up to a multiple of eight, at least eight."""
    return max(8, 8 * int(np.ceil(n / 8)))


def _beyond_O(out, lay):
    """Return the length of the first cell beyond each node of the O block's
    outer face, in the refined blocks `out` of a plane.

    Taken from the passage block on the sides of the blade, the block ahead
    of the leading edge round the front, and the one behind the trailing
    edge round the rear; at a corner, the mean of the two blocks that meet
    there. Not `h`: those blocks are refined as fractions of their lengths
    set at mid-span, and on a swept plane their first cells differ from it
    by up to twice either way.
    """
    O, P, LE, _, TE = out[:5]
    n = O.shape[0]
    i3, i4, i1, i2 = lay.i_corners()
    total = np.zeros(n)
    count = np.zeros(n)
    rear = np.concatenate((np.arange(i3, -1, -1), np.arange(n - 2, i2 - 1, -1)))
    for idx, face, next_ in (
        (np.arange(i1, i2 + 1), P[:, 0], P[:, 1]),
        (np.arange(i4, i3 - 1, -1), P[:, -1], P[:, -2]),
        (np.arange(i4, i1 + 1), LE[-1], LE[-2]),
        (rear, TE[0], TE[1]),
    ):
        assert len(idx) == len(face), "O block outer face out of step"
        total[idx] += np.linalg.norm(next_ - face, axis=-1)
        count[idx] += 1
    count[-1], total[-1] = count[0], total[0]
    return total / count


def _integral(s, density, a, b):
    """Return the integral of `density` sampled at `s` from `a` to `b`."""
    t = np.linspace(a, b, 2001)
    return float(np.trapezoid(np.interp(t, s, density), t))


def _by_density(s, density, a, b, n):
    """Return `n + 1` points from `a` to `b` evenly in the integral of
    `density`, sampled at `s`."""
    t = np.linspace(a, b, 4001)
    d = np.interp(t, s, density)
    c = np.concatenate(([0.0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(t))))
    out = np.interp(np.linspace(0.0, c[-1], n + 1), c, t)
    out[0], out[-1] = a, b
    return out


def _coarse_density(wall, h_free, turn, ER, *, tune):
    """Return nodes per unit length along a closed line (n, 2), evenly spaced,
    for cells of `h_free` or less, across which it turns by no more than
    `turn` radians, growing from one to the next by `ER` at most."""
    import scipy.ndimage

    d = np.gradient(wall, axis=0)
    phi = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    ds = ember.util.arc_length(wall) / (len(wall) - 1)
    kappa = np.abs(np.gradient(phi)) / ds
    kappa = scipy.ndimage.uniform_filter1d(kappa, tune.n_smooth_turn, mode="wrap")
    h = 1.0 / np.maximum(kappa / turn, 1.0 / h_free)
    return 1.0 / _grow_limited(h, ember.util.cum_arc_length(wall), ER - 1.0)


def _grow_limited(h, s, g):
    """Return cell lengths `h` at `s` round a closed line, its last point its
    first, growing away from each short cell at `g` per unit length at most:
    the least over every point of its length plus the rise from it, as running
    minima forwards and back over three turns. A cell growing so is `1 + g`
    times the one before."""
    P = s[-1] - s[0]
    x = np.concatenate((s[:-1] - P, s[:-1], s + P))
    H = np.concatenate((h[:-1], h[:-1], h))
    fwd = g * x + np.minimum.accumulate(H - g * x)
    back = -g * x + np.minimum.accumulate((H + g * x)[::-1])[::-1]
    n = len(s) - 1
    return np.minimum(fwd, back)[n : 2 * n + 1]


def _cell_angles(B):
    """Return the worst corner of each cell of a block (ni, nk, n), folded
    onto 0 to 90 degrees, 90 square and 0 degenerate. Axes between the first two
    and the last are carried through, so a stack of planes is one call."""
    c = [B[:-1, :-1], B[1:, :-1], B[1:, 1:], B[:-1, 1:]]
    out = np.full(B[:-1, :-1, ..., 0].shape, 90.0)
    for a in range(4):
        u = c[(a + 1) % 4] - c[a]
        v = c[(a - 1) % 4] - c[a]
        cos = np.sum(u * v, -1) / np.maximum(
            np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-300
        )
        ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        out = np.minimum(out, 90.0 - np.abs(90.0 - ang))
    return out


_J = np.array([0.0, 1.0])
"""Unit vector in the direction of increasing `theta` in the conformal plane."""


def _section(blade, spf):
    """Return the two surfaces (`len(Blade.M_EVAL)`, 4) at `spf`, higher-theta first:
    `x`, `r`, `theta`, and the annulus meridional coordinate."""
    upper, lower = blade.evaluate_section(spf)
    if upper[:, 2].mean() < lower[:, 2].mean():
        upper, lower = lower, upper
    return upper, lower


def _surfaces(blade, cmap, spf):
    """Return the two surfaces in conformal coordinates, higher-theta first.

    Each (n, 2), from the leading edge to its trailing edge corner. Mapped
    from where the blade put each point along the annulus, not searched for.
    """
    upper, lower = _section(blade, spf)
    return tuple(
        np.stack((cmap.mp_from_m(s[:, 3]), s[:, 2]), axis=-1) for s in (upper, lower)
    )


def _blade_pieces(blade, cmap, spf):
    """Return the two surfaces and the trailing edge in conformal coordinates.

    Each surface (n, 2) from the leading edge to its trailing edge corner,
    higher-theta first, and the trailing edge (n, 2) from the upper corner to
    the lower. On a round trailing edge, the corners are where each surface's
    arc begins, and the trailing edge is the arc.
    """
    upper, lower = _surfaces(blade, cmap, spf)
    caps = blade.evaluate_TE_cap(spf)
    if caps is None:
        t = np.linspace(0.0, 1.0, 101)[:, None]
        return upper, lower, upper[-1:] + t * (lower[-1:] - upper[-1:])
    # Split each surface at its sample nearest where the arc begins; the
    # samples are those `_surfaces` evaluates at.
    m = Blade.M_EVAL
    m_upper, m_lower = caps if blade.suction_is_upper else caps[::-1]
    i_u, i_l = (int(np.argmin(np.abs(m - m_cap))) for m_cap in (m_upper, m_lower))
    te = np.concatenate((upper[i_u:], lower[i_l:][::-1][1:]))
    return upper[: i_u + 1], lower[: i_l + 1], te


def _at_arc(curve, s):
    """Return points on a polyline (n, 2) at arc lengths `s` from its start."""
    return _interp_rows(s, ember.util.cum_arc_length(curve), curve)


def _interp_rows(x, xp, P):
    """Return points `P` (n, m), given at `xp` (n,), at `x`, each coordinate
    alone."""
    return np.stack([np.interp(x, xp, P[:, c]) for c in range(P.shape[1])], axis=-1)


def _smoothstep(x):
    """Return the cubic smoothstep of `x`, clipped to [0, 1]."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _distance(annulus, m0, m1):
    """Return the distance along mid-span from annulus meridional coordinate
    `m0` to `m1`."""
    m = np.linspace(m0, m1, 2001)
    return float(ember.util.cum_arc_length(annulus.evaluate_xr(m, 0.5))[-1])


def _m_at_distance(annulus, m0, m1, dist):
    """Return the annulus meridional coordinate `dist` along mid-span from
    `m0` towards `m1`."""
    m = np.linspace(m0, m1, 2001)
    s = ember.util.cum_arc_length(annulus.evaluate_xr(m, 0.5))
    if dist >= s[-1]:
        raise ValueError(
            f"The end of the blocks round the blade, {dist:.3g} m from it, lies "
            f"beyond the inlet, outlet or mixing plane, {s[-1]:.3g} m from it; "
            "make cut or cut_mixing smaller."
        )
    return float(np.interp(dist, s, m))


def _closed_wall(blade, cmap):
    """Return the blade as one closed line (n, 2), from the middle of the
    trailing edge round the lower side, its surfaces as the section evaluates
    them, and so clustered at its leading edge.

    Also half the trailing edge's length, and the arc length to the leading
    edge where the two surfaces meet, at the start of the camber line they
    hang off; not the furthest point upstream, which on a staggered blade lies
    round the nose on one side.
    """
    upper, lower, te = _blade_pieces(blade, cmap, cmap.spf)
    s_te = ember.util.cum_arc_length(te)
    half = 0.5 * s_te[-1]
    wall = np.concatenate(
        (
            _at_arc(te, np.linspace(half, s_te[-1], 201)),
            lower[::-1][1:],
            upper[1:],
            _at_arc(te, np.linspace(0.0, half, 201))[1:],
        )
    )
    return wall, half, (s_te[-1] - half) + ember.util.arc_length(lower)


def _chord(blade, spf):
    """Return the meridional chord of the section at `spf`, in conformal
    units, over the mean radius of the section."""
    # One section for both, as `Blade.evaluate_chord` measures it
    upper, lower = _by_theta(blade, spf)
    r_ref = float(np.mean(upper[:, 1]))
    chord = ember.util.arc_length(np.stack((upper, lower)).mean(axis=0)[:, :2])
    return chord / r_ref


def _true_chord(blade, spf):
    """Return the true chord of the section at `spf`, leading edge to
    trailing edge in the conformal plane, in the units of :func:`_chord`:
    its meridional chord and the turn round the axis between its ends."""
    upper, lower = _by_theta(blade, spf)
    camber = np.stack((upper, lower)).mean(axis=0)
    return float(np.hypot(_chord(blade, spf), camber[-1, 2] - camber[0, 2]))


def _norm_arc(curve):
    """Return normalised arc length along a polyline (n, 2)."""
    d = np.diff(curve, axis=0)
    dx, dy = d[:, 0], d[:, 1]
    s = np.empty(len(curve))
    s[0] = 0.0
    np.cumsum(np.sqrt(dx * dx + dy * dy), out=s[1:])
    s /= s[-1]
    return s


def _outward_normals(loop, *, tune):
    """Return smoothed unit normals out of a closed clockwise loop (n, 2)."""
    pts = loop[:-1]
    t = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    t /= np.linalg.norm(t, axis=-1, keepdims=True)
    n = np.stack((-t[:, 1], t[:, 0]), axis=-1)
    for _ in range(tune.n_smooth_normal):
        n = 0.25 * np.roll(n, 1, axis=0) + 0.5 * n + 0.25 * np.roll(n, -1, axis=0)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return np.concatenate((n, n[:1]))


def _periodic_line(blade, cmap, pitch, *, tune):
    """Return `theta(m')` of the initial periodic line above the blade.

    Half a pitch above the camber line, extended straight beyond it at the
    end slopes of the camber line, limited to `slope_max_le` ahead and
    `slope_max` behind.
    """
    # The camber line along the chord and over each end evaluated together:
    # evaluated alone, an end would be stretched over the whole chord.
    m_line = ember.util.cosine_cluster(400, dtype=np.float64)
    m_ends = (
        np.linspace(0.0, tune.end_fit, tune.n_end_fit),
        np.linspace(1.0 - tune.end_fit, 1.0, tune.n_end_fit),
    )
    m_all, inverse = np.unique(np.concatenate((m_line, *m_ends)), return_inverse=True)
    cam = blade.evaluate_camber(cmap.spf, m=m_all)
    mp_all = cmap.mp_from_xr(cam[:, :2])
    i_line, i_LE, i_TE = np.split(inverse, np.cumsum([len(m_line), tune.n_end_fit]))
    mp, theta = mp_all[i_line], cam[i_line, 2] + 0.5 * pitch
    i_TE = i_TE[::-1]
    slope = (
        np.clip(
            _end_slope(mp_all[i_LE], cam[i_LE, 2]),
            -tune.slope_max_le,
            tune.slope_max_le,
        ),
        np.clip(
            _end_slope(mp_all[i_TE], cam[i_TE, 2]), -tune.slope_max, tune.slope_max
        ),
    )

    def periodic(mq):
        mq = np.asarray(mq, dtype=float)
        out = np.interp(mq, mp, theta)
        out = np.where(mq < mp[0], theta[0] + slope[0] * (mq - mp[0]), out)
        out = np.where(mq > mp[-1], theta[-1] + slope[1] * (mq - mp[-1]), out)
        return out

    return periodic


def _end_slope(mp, theta):
    """Return `dtheta/dm'` of the camber line at the end its samples `mp`,
    `theta` over the last part of chord start from.

    From a quadratic fitted over them, not differenced between the
    end's first two samples: an annulus whose `m` runs on unevenly over a
    small fraction of chord puts those a few percent out of true in `m'`, by
    an amount that jumps from span to span. Extended a chord beyond the blade,
    that shears the periodic surface by a degree where the planes crowd the
    endwalls.
    """
    return np.polyfit(mp - mp[0], theta, 2)[1]


def _line(a, b, f):
    """Return points (n, 2) on the straight line from `a` to `b` at fractions `f`."""
    pts = a + f[:, None] * (b - a)
    pts[0], pts[-1] = a, b
    return pts


def _tfi(bottom, top, left, right):
    """Return a block (ni, nk, 2) by transfinite interpolation of its edges.

    `bottom` and `top` run along `i`, `left` and `right` along `k`, and the
    corners must agree. Blended on normalised arc length rather than index, so
    a clustered edge pulls the interior with it.
    """
    c00, c10, c01, c11 = bottom[0], bottom[-1], top[0], top[-1]
    for a, b in (
        (c00, left[0]),
        (c10, right[0]),
        (c01, left[-1]),
        (c11, right[-1]),
    ):
        assert np.abs(a - b).max() <= 1e-12, f"TFI corners disagree {a} {b}"

    sb = _norm_arc(bottom)[:, None]
    st = _norm_arc(top)[:, None]
    tl = _norm_arc(left)[None, :]
    tr = _norm_arc(right)[None, :]
    dst = st - sb
    u = (sb + dst * tl) / (1.0 - dst * (tr - tl))
    v = (tr - tl) * u
    v += tl

    # The blend of the four edges less the bilinear one of the corners,
    # gathered by what each multiplies: `v` varies along `k`, `u` along `i`.
    Q = (top - bottom - (c01 - c00))[:, None]
    R = (right - left - (c10 - c00))[None]
    K = c11 - c10 - c01 + c00
    u, v = u[..., None], v[..., None]
    xy = v * Q
    xy += (bottom - c00)[:, None]
    xy += left[None]
    xy += u * (R - v * K)

    # Edges exactly as given, so shared edges are bit-identical between blocks.
    xy[:, 0], xy[:, -1] = bottom, top
    xy[0], xy[-1] = left, right
    return xy


def _mult(x, mult):
    """Return `x` resampled up to a number of intervals divisible by `mult`."""
    n_cell = len(x) - 1
    return ember.util.resample_count(x, n_cell + (-n_cell) % mult + 1)


def _radius_metric(cmap, mp_a, mp_b, r_free, n=401):
    """Lengths from `mp_a` to `mp_b` on the surface of `cmap`, in conformal
    units at radius `r_free`: `r / r_free` times the conformal length.

    Returns the ratio of that length to the conformal one, a function taking
    fractions of it from `mp_a` to the fractions of the conformal length they
    land at, and `r / r_free` at `mp_a`. Either way round, `mp_b` upstream of
    `mp_a` or downstream.
    """
    mp = np.linspace(mp_a, mp_b, n)
    w = cmap.xr_from_mp(mp)[:, 1] / r_free
    d = np.abs(np.diff(mp))
    q = np.concatenate(([0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * d)))
    p = np.concatenate(([0.0], np.cumsum(d)))
    if not p[-1] > 0.0:
        return 1.0, lambda f: np.asarray(f), float(w[0])

    def to_mp(f):
        out = np.interp(f, q / q[-1], p / p[-1])
        out[0], out[-1] = 0.0, 1.0
        return out

    return float(q[-1] / p[-1]), to_mp, float(w[0])


def _uniform(d):
    """Uniform points on the unit interval at no more than spacing `d`."""
    return np.linspace(0.0, 1.0, max(int(np.ceil(1.0 / d)), 1) + 1)


def _single(dmin, dmax, ER):
    """Single-sided clustering on the unit interval, coping with a short one."""
    if dmin * ER >= dmax or dmin >= 0.5:
        return _uniform(min(dmin, dmax))
    try:
        return clusterfunc.single.free(dmin, dmax, ER)
    except clusterfunc.exceptions.ClusteringException:
        pass
    try:
        return clusterfunc.single.free(dmin, dmax, ER, mult=1)
    except clusterfunc.exceptions.ClusteringException:
        # Too short to grow at this ratio in the fewest points it takes:
        # evenly, at the first spacing.
        return _uniform(dmin)


def _double(d0, d1, dmax, ER):
    """Double-sided clustering on the unit interval, coping with a short one."""
    if min(d0, d1) * ER >= dmax or min(d0, d1) >= 0.5:
        return _uniform(min(d0, d1, dmax))
    dmax = max(dmax, d0, d1)
    try:
        return clusterfunc.double.free(d0, d1, dmax, ER)
    except clusterfunc.exceptions.ClusteringException:
        pass
    try:
        return clusterfunc.double.free(d0, d1, dmax, ER, mult=1)
    except clusterfunc.exceptions.ClusteringException:
        # Too short to grow at this ratio: the end spacings, whatever the
        # growth between them.
        n = max(int(np.ceil(2.0 / (d0 + d1))), 2) + 1
    try:
        return clusterfunc.double.fixed(d0, d1, n)
    except clusterfunc.exceptions.ClusteringException:
        # The end cells all but fill it, or overfill it: those two alone, in
        # proportion.
        return np.array([0.0, d0 / (d0 + d1), 1.0])


def _stitch_mixing_planes(rows, labels=LABELS):
    """Force xr coordinates to match exactly at mixing planes."""
    for i_row in range(len(rows) - 1):
        dn = rows[i_row][labels.index("dn")]
        up = rows[i_row + 1][labels.index("up")]
        x = 0.5 * (dn.x[-1, :, 0] + up.x[0, :, 0])[:, None]
        r = 0.5 * (dn.r[-1, :, 0] + up.r[0, :, 0])[:, None]
        dn[-1].set_x(x)
        up[0].set_x(x)
        dn[-1].set_r(r)
        up[0].set_r(r)


OUTLINE_TURN = 3.0
"""Most the blade may turn from one sample of its outline to the next [deg]."""


def _outline(blade, cmap):
    """The blade's outline on `cmap`, as few of the section's own points as keep
    it turning by no more than :data:`OUTLINE_TURN` from one to the next, none
    further apart than a thousandth of the way round: every stretch that breaks
    either is halved until none does. Also all the points, and the arc length to
    the leading edge."""
    wall, _, s_LE = _closed_wall(blade, cmap)
    ds = np.linalg.norm(np.diff(wall, axis=0), axis=1)
    keep = np.concatenate(([True], ds > 0.0))
    wall = wall[keep]
    d = np.diff(wall, axis=0)
    s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(d, axis=1))))
    # How far the outline has turned, whichever way, up to each point: that at
    # a point is shared between the stretches it ends and starts
    at = np.abs(np.diff(np.unwrap(np.arctan2(d[:, 1], d[:, 0]))))
    turned = np.zeros(len(wall))
    turned[1:-1] = np.cumsum(at)
    turned[-1] = turned[-2]
    most, far = np.radians(OUTLINE_TURN), s[-1] / 1000
    ends = np.array([0, len(wall) - 1])
    while True:
        a, b = ends[:-1], ends[1:]
        cut = (turned[b] - turned[a] > most) | (s[b] - s[a] > far)
        cut &= b - a > 1
        if not cut.any():
            return wall[ends], wall, s_LE
        ends = np.sort(np.append(ends, (a[cut] + b[cut]) // 2))


def _up_even(x):
    """The least even whole number, two or more, no less than `x`."""
    return max(2, 2 * int(np.ceil(0.5 * x - 1e-6)))
