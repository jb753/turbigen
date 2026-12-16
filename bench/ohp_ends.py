"""The inlet and outlet blocks of a row, extruded from the rest of it.

For `ohp_stack.py`. Every plane of the row at once, so that the lines up the span
can be brought to the radial direction: each plane is slid round as a whole, by a
smooth curve that leaves the cut at the angle of the grid there and comes to the
end of the duct meridional, at the same angle round the machine as the others.
"""

import numpy as np
import scipy.ndimage
from scipy.optimize import minimize_scalar

from turbigen.ohpmesh import _mult, _radius_metric, _single, _smoothstep

UNTWIST = 20.0
"""Most that sliding the planes round may turn the lines along a duct from
meridional [deg], 0 not to slide them."""

EVEN = (16.0, 2.0)
"""Over how many lines across the pitch, and planes up the span, the first cells
outside a cut are evened. Over fewer lines they match those inside closer, but
shear the cells beyond: by 2 lines the step at the cut is gone, by 16 about 1.2."""

LAST = 0.25
"""Share of a duct over which its lines come back to meridional at its end."""


def cut_face(F, inlet):
    """The nodes on the cut, and those one cell inside it, of the refined planes
    `F`, each the first six blocks: (n_plane, nk, 2) each."""
    out = []
    for q in (0, 1):
        if inlet:
            out.append([np.concatenate((B[3][q], B[2][q, 1:])) for B in F])
        else:
            out.append([np.concatenate((B[5][-1 - q], B[4][-1 - q, 1:])) for B in F])
    return tuple(np.array(a, dtype=float) for a in out)


def stations(D, inside, cmap, lay, mp_cut, mp_end, growth):
    """Fractions of the way along each line, (n, n_plane, nk), of lengths `D`
    from the cut to the end of the duct. One spacing for all, in a multiple of
    four cells growing at `growth` to the free stream's, then each line's cells
    scaled to start from the last `inside` the cut, evened over lines and planes,
    fading to nothing at the end."""
    j = len(D) // 2
    k, to_mp, w = _radius_metric(cmap, mp_cut, mp_end, lay.r_free)
    L = float(np.median(D[j]))
    h0 = float(np.exp(np.mean(np.log(inside / D)[:, :-1]))) * L * w
    h1 = min(max(lay.H, h0), 0.5 * L * k)
    f = _mult(to_mp(_single(h0 / (L * k), h1 / (L * k), growth)), 4)
    cell = np.diff(f)[:, None, None]

    want = np.log(inside / D)[:, :-1]
    want = scipy.ndimage.gaussian_filter1d(want, EVEN[0], axis=1, mode="wrap")
    want = scipy.ndimage.gaussian_filter1d(want, EVEN[1], axis=0, mode="nearest")
    want = np.concatenate((want, want[:, :1]), axis=1)
    fade = (1.0 - np.linspace(0.0, 1.0, len(cell)))[:, None, None]
    g = want - np.log(cell[0])
    for _ in range(30):
        # Scaled to fill the line, which the first cell has to allow for
        part = cell * np.exp(g * fade)
        part /= part.sum(0)
        g += want - np.log(part[0])
    return np.concatenate((np.zeros((1, *D.shape)), np.cumsum(part, axis=0)))


def slide(a, D, R, start, cap):
    """How the planes slide round, as a function of the distance from the cut,
    (..., n_plane): from slope `a` at the cut to a steady one over a distance `R`,
    and from that to none over the last of `D`, the steady slopes such that the
    planes, from `start`, end alike. Those are the least that can, and if any is
    steeper than `cap`, all less by the same share, the planes then ending that
    much less alike. Also that share, and where each plane ends."""
    R = np.minimum(R, 0.5 * D)
    end = LAST * D
    room = D - 0.5 * R - 0.5 * end
    rest = start + 0.5 * a * R

    def steepest(to):
        return np.abs((to - rest) / room).max()

    lo, hi = rest.min(), rest.max()
    share, b = 0.0, np.zeros_like(a)
    if cap > 0.0 and hi > lo:
        to = minimize_scalar(steepest, bounds=(lo, hi), method="bounded").x
        b = (to - rest) / room
        share = min(1.0, cap / max(np.abs(b).max(), 1e-12))
        b = share * b

    def at(d):
        early, late = np.minimum(d, R), np.maximum(d - (D - end), 0.0)
        return (
            a * (early - 0.5 * early**2 / R)
            + b * (d - early + 0.5 * early**2 / R)
            - 0.5 * b * late**2 / end
        )

    return at, share, rest + b * room


def extrude(F, planes, lay, tune, inlet, untwist=UNTWIST):
    """The inlet or outlet block beyond the refined planes `F`, (ni, n_plane, nk,
    2) in the coordinates of each plane, from the upstream end, and what there is
    to say of it.

    As the mesher's own, each line leaves the cut along the one it continues, its
    angle that of the pitch on the whole but for what fades before it can cross
    its neighbours, and the lines even out across the pitch. The pitch on the
    whole goes as :func:`slide` has it."""
    face, inner = cut_face(F, inlet)
    sense = -1.0 if inlet else 1.0
    end = np.array(
        [p["cmap"].mp_from_m(lay.m_in if inlet else lay.m_out) for p in planes]
    )
    D = np.abs(end[:, None] - face[..., 0])
    j = len(F) // 2
    f = stations(
        D,
        np.abs(face[..., 0] - inner[..., 0]),
        planes[j]["cmap"],
        lay,
        float(np.median(face[j, :, 0])),
        float(end[j]),
        tune.ER_stream,
    )
    d = f * D
    chord = np.array([np.ptp(p["wall"][:, 0]) for p in planes])

    # Away from the cut, in radians round for a conformal length along
    slope = (face[..., 1] - inner[..., 1]) / np.abs(face[..., 0] - inner[..., 0])
    a = slope[:, :-1].mean(1)
    theta0 = face[..., 1]
    nk = theta0.shape[1]
    even = lay.pitch * np.linspace(0.0, 1.0, nk)
    gap = np.diff(theta0, axis=1)
    near = np.minimum(
        np.concatenate((gap[:, -1:], gap), axis=1),
        np.concatenate((gap, gap[:, :1]), axis=1),
    )
    own = slope - a[:, None]
    reach = tune.extrude_gap * near / np.maximum(np.abs(own), 1e-300)
    own = own * reach * -np.expm1(-d / np.maximum(reach, 1e-300))
    theta = theta0 + own
    middle = (theta - even)[..., :-1].mean(-1, keepdims=True)
    w = _smoothstep(d / (tune.even_theta * chord[:, None]))
    theta = (1.0 - w) * theta + w * (middle + even)

    start = (theta0 - even)[:, :-1].mean(1)
    way = D[:, :-1].mean(1)
    at, share, to = slide(
        a, way, tune.straighten * chord, start, np.tan(np.radians(untwist))
    )
    # Lines a little longer or shorter than the plane's mean go the same way
    theta = theta + at(f[..., :-1].mean(-1) * way)[..., None]
    B = np.stack((face[..., 0] + sense * d, theta), axis=-1)
    B[0] = face
    still, _, flat = slide(a, way, tune.straighten * chord, start, 0.0)
    r = np.array([p["cmap"].xr_from_mp(e)[..., 1] for p, e in zip(planes, end)])
    grow = np.abs(np.diff(np.log(np.diff(f, axis=0)), axis=0))
    said = {
        "cells": len(f) - 1,
        "grow": float(np.exp(grow.max())) if grow.size else 1.0,
        "share": share,
        # Hub to casing round the machine, in chords at the end of the duct
        "twist_cut": float(np.ptp(start) * np.median(1.0 / chord)),
        "twist_held": float(np.ptp(flat) * np.median(1.0 / chord)),
        "twist_end": float(np.ptp(to) * np.median(1.0 / chord)),
        "length": float(np.median(way / chord)),
        "radius": float(np.median(r)),
    }
    return (B[::-1] if inlet else B), said
