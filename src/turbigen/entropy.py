r"""Entropy generated in each cell of a solved block, from the second law.

In a steady flow the entropy a control volume generates is what leaves it,
carried by the flow and conducted as heat,

.. math::
    \dot{S}_\mathrm{irr} = \oint \rho s\,\mathbf{W}\cdot\mathrm{d}\mathbf{A}
        + \oint \frac{\mathbf{q}}{T}\cdot\mathrm{d}\mathbf{A} \,,

with :math:`\mathbf{W}` the velocity relative to the block, whose faces are
fixed in its frame. Taken over each primary cell of the grid, a cell between
eight nodes, this is a local entropy generation that sums over any region to
the generation in that region. It is the solver's own discretisation, not a
volume integral of modelled dissipation: whatever the scheme does to the
entropy, physical or numerical, shows up in what the faces carry.

**The fluxes are formed as ember forms its own.** The convective flux through a
face is the four-node average of :math:`\rho\mathbf{W}` dotted into the face
area, times the four-node average of the entropy, as
:func:`ember.fluxes.get_flux` takes the product of averages. The heat flux is
ember's: a Green--Gauss gradient of temperature in each cell, with the polar
correction ember's ``tau_q_at_cell`` makes, times the laminar plus turbulent
conductivity, :math:`\kappa + c_p\mu_t/\mathrm{Pr}_t`, and averaged between
the two cells that share a face. Walls carry neither mass nor heat: ember's
wall function is adiabatic.

**The datum of entropy does not enter.** A node-centred scheme filtered at the
nodes does not conserve mass cell by cell, so the convective term is taken as
:math:`\sum_f \dot{m}_f (s_f - s_c)`, against the cell's own mean entropy
:math:`s_c`. With mass conserved this is the flux balance above; without, it
is the one form a shift of entropy datum leaves alone. The price is that cells
no longer sum exactly to what crosses a region's boundary: in a converged ember
solution they recover nine tenths of it or so, the rest being entropy the
nodal filter makes and no face carries.

**Faces on the block boundary.** A face on a wall carries nothing. A face on
the pitchwise boundary open at both ends --- a periodic or cusp seam within
the block --- takes the mean heat flux of the cells either side of the seam.
Any other open boundary face takes the heat flux of the one cell it has. The
conducted entropy is a few thousandths of the generation, so this matters only
for the seams being exactly conservative, which it makes them.
"""

import numpy as np

PR_TURB = 1.0
"""Turbulent Prandtl number, as ember's mixing-length model fixes it."""


def _face_i(a):
    return 0.25 * (a[:, :-1, :-1] + a[:, 1:, :-1] + a[:, :-1, 1:] + a[:, 1:, 1:])


def _face_j(a):
    return 0.25 * (a[:-1, :, :-1] + a[1:, :, :-1] + a[:-1, :, 1:] + a[1:, :, 1:])


def _face_k(a):
    return 0.25 * (a[:-1, :-1, :] + a[1:, :-1, :] + a[:-1, 1:, :] + a[1:, 1:, :])


def cell_mean(a):
    """Mean of the eight nodes of each cell, shape ``(ni-1, nj-1, nk-1)``."""
    return 0.125 * (
        a[:-1, :-1, :-1] + a[1:, :-1, :-1] + a[:-1, 1:, :-1] + a[1:, 1:, :-1]
        + a[:-1, :-1, 1:] + a[1:, :-1, 1:] + a[:-1, 1:, 1:] + a[1:, 1:, 1:]
    )


def _outward(Fi, Fj, Fk):
    """Net outward sum, per cell, of face values oriented along +index."""
    return (
        (Fi[1:] - Fi[:-1])
        + (Fj[:, 1:] - Fj[:, :-1])
        + (Fk[:, :, 1:] - Fk[:, :, :-1])
    )


def cell_generation(block):
    """Return the entropy generated in each cell of `block` [W/K].

    Parameters
    ----------
    block : ember.block.Block
        A solved 3D block, carrying its own turbulent viscosity.

    Returns
    -------
    Sdot : ndarray
        Entropy generation rate in each cell, convected plus conducted, shape
        ``(ni-1, nj-1, nk-1)``, for one passage.
    Sdot_q : ndarray
        The conducted part alone, the same shape: what heat conduction carries
        out of each cell, which sums to nothing over a region whose boundary
        nothing conducts through.
    """
    if block.ndim != 3:
        raise ValueError(f"Entropy generation needs a 3D block, got ndim={block.ndim}.")

    f8 = np.float64
    r = np.asarray(block.r, f8)
    T = np.asarray(block.T, f8)
    s = np.asarray(block.s, f8)
    rhoW = np.asarray(block.rho, f8) * np.stack(
        [np.asarray(v, f8) for v in (block.Vx, block.Vr, block.Vt_rel)]
    )
    dAi, dAj, dAk = (np.asarray(a, f8) for a in (block.dAi, block.dAj, block.dAk))
    vol = np.asarray(block.vol, f8)
    open_i, open_j, open_k = (np.asarray(w) != 0 for w in block._face_wall_arrays)

    # Convected: face mass flux, nothing through a wall, against the cell's
    # own entropy.
    mi = sum(_face_i(rhoW[c]) * dAi[c] for c in range(3)) * open_i
    mj = sum(_face_j(rhoW[c]) * dAj[c] for c in range(3)) * open_j
    mk = sum(_face_k(rhoW[c]) * dAk[c] for c in range(3)) * open_k
    sc = cell_mean(s)
    si, sj, sk = _face_i(s), _face_j(s), _face_k(s)
    Sdot_s = (
        mi[1:] * (si[1:] - sc) - mi[:-1] * (si[:-1] - sc)
        + mj[:, 1:] * (sj[:, 1:] - sc) - mj[:, :-1] * (sj[:, :-1] - sc)
        + mk[:, :, 1:] * (sk[:, :, 1:] - sc) - mk[:, :, :-1] * (sk[:, :, :-1] - sc)
    )

    # Conducted: ember's Green-Gauss cell gradient, polar-corrected in r.
    Ti, Tj, Tk = _face_i(T), _face_j(T), _face_k(T)
    grad = np.stack(
        [_outward(Ti * dAi[c], Tj * dAj[c], Tk * dAk[c]) for c in range(3)]
    ) / vol
    grad[1] -= cell_mean(T) / cell_mean(r)
    cp = cell_mean(np.asarray(block.cp, f8))
    kappa = cell_mean(np.asarray(block.kappa, f8))
    mu_turb = np.asarray(block.mu_turb, f8)[:-1, :-1, :-1]
    q = -(kappa + mu_turb * cp / PR_TURB) * grad

    qi = np.empty((3,) + dAi.shape[1:])
    qi[:, 1:-1] = 0.5 * (q[:, 1:] + q[:, :-1])
    qi[:, 0], qi[:, -1] = q[:, 0], q[:, -1]

    qj = np.empty((3,) + dAj.shape[1:])
    qj[:, :, 1:-1] = 0.5 * (q[:, :, 1:] + q[:, :, :-1])
    qj[:, :, 0], qj[:, :, -1] = q[:, :, 0], q[:, :, -1]

    qk = np.empty((3,) + dAk.shape[1:])
    qk[:, :, :, 1:-1] = 0.5 * (q[:, :, :, 1:] + q[:, :, :, :-1])
    qk[:, :, :, 0], qk[:, :, :, -1] = q[:, :, :, 0], q[:, :, :, -1]
    seam = open_k[:, :, 0] & open_k[:, :, -1]
    mean = 0.5 * (q[:, :, :, 0] + q[:, :, :, -1])
    qk[:, :, :, 0] = np.where(seam, mean, qk[:, :, :, 0])
    qk[:, :, :, -1] = np.where(seam, mean, qk[:, :, :, -1])

    hi = sum(qi[c] * dAi[c] for c in range(3)) / Ti * open_i
    hj = sum(qj[c] * dAj[c] for c in range(3)) / Tj * open_j
    hk = sum(qk[c] * dAk[c] for c in range(3)) / Tk * open_k
    Sdot_q = _outward(hi, hj, hk)

    return Sdot_s + Sdot_q, Sdot_q
