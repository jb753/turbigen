"""Compiled kernels of the passage mesher, as an experiment.

:class:`turbigen.ohpmesh.OHPassage` with `tune.fortran` hands two stretches of
:meth:`~turbigen.ohpmesh.OHPassage.mesh_row` to ember's `meshfort` kernels,
each run from end to end with no Python between its steps:

* :func:`coarse`, K1: every control plane swept out from mid-span, polished,
  and the planes between carried from them, from the algebraic planes to
  `X_smooth`;
* :func:`fine`, K2: every plane refined, the blocks to a mixing plane
  respaced across span, and the control planes polished once refined, the
  rest carried.

Each takes its scratch from work arrays allocated here, sized from the last
call's high-water mark. Only the settings the mesher is tuned with are
covered: :func:`supported` says whether a mesher's are. Its defaults are not
all among them: `slide_ER` and `hold_fine_min` are not, so the kernels run
only with those turned off. K1 also repairs a carried plane's O block
unchecked, where the mesher keeps the repair only if it is no worse.
"""

import logging

import numpy as np

logger = logging.getLogger("turbigen")

TIMES = {"k1": [], "k2": []}
"""Seconds in parts of each kernel run, as the kernels time them: K1 sweeps,
factorisations, solves, polish, total; K2 refinement, mixing-plane
respacing, polish, angles, total."""

_NEED = {}
"""High-water marks of scratch, real, integer and single, by kernel and size."""


def _work(key, guess):
    """Work arrays for kernel `key`, at least `guess` long each."""
    n = [max(a, b) for a, b in zip(_NEED.get(key, (0, 0, 0)), guess)]
    return (
        np.empty(n[0] + 16, dtype=np.float64),
        np.empty(n[1] + 16, dtype=np.int32),
        np.empty(n[2] + 16, dtype=np.float32),
    )


def _keep_need(key, need, given):
    need = tuple(int(x) for x in need)
    _NEED[key] = need
    if any(a > len(b) for a, b in zip(need, given)):
        logger.debug(f"meshfort {key[0]}: scratch short, needed {need}")


def _i(a, n=1):
    """Contiguous int32, at least `n` long, as f2py needs no empty array."""
    a = np.ascontiguousarray(a, dtype=np.int32).ravel()
    return a if a.size >= n else np.zeros(n, dtype=np.int32)


def _f(a, n=1):
    a = np.ascontiguousarray(a, dtype=np.float32).ravel()
    return a if a.size >= n else np.zeros(n, dtype=np.float32)


ENDS_SLACK = 1.2
"""How far the kernels let each line's first cell ahead of and behind the blade
differ from the cell it continues. They hold each plane's lines to their median,
alone, not to their neighbours as :meth:`OHPassage._geometric_ends` does."""


def supported(tune):
    """Whether the kernels cover a mesher tuned by `tune`, and if not why."""
    checks = {
        "theta_even": not tune.theta_even,
        "relax_pitch": not tune.relax_pitch,
        "o_cap": not tune.o_cap,
        "o_hold": tune.o_hold > 0.0,
        "orth_taper": tune.orth_taper > 0.0,
        "polish_below": tune.polish_below > 0.0,
        "polish_smooth": tune.polish_smooth > 0,
        "geometric_ends": tune.geometric_ends,
        "beyond_O_match": tune.beyond_O_match > 1.0,
        "geometric_O_match": tune.geometric_O_match > 1.0,
        "side_corner_cells": tune.side_corner_cells == 0.0,
        "slide_ER": not tune.slide_ER,
        "hold_fine_min": tune.hold_fine_min >= tune.hold_fine,
    }
    bad = [k for k, ok in checks.items() if not ok]
    return not bad, bad


#
# K1
#


def _systems(topo, X, held):
    """The two systems of :func:`turbigen.elliptic.winslow_correction` at
    plane `X`, the fill-reducing order and the pattern of their factors, as
    SuperLU makes them, and where each term of the map lands in it."""
    import scipy.sparse
    import scipy.sparse.linalg

    X = np.asarray(X, dtype=float)
    n = topo.n_node
    sg, ss = topo.stencil_g, topo.stencil_s
    P = topo._values(X, sg, ss)
    xi = 0.5 * (P[:, 1] - P[:, 5])
    eta = 0.5 * (P[:, 3] - P[:, 7])
    a = np.sum(eta * eta, axis=1)
    b = np.sum(xi * eta, axis=1)
    c = np.sum(xi * xi, axis=1)
    r = 1.0 / (2.0 * (a + c))
    W = np.stack([a * r, -0.5 * b * r, c * r, 0.5 * b * r] * 2, axis=1)
    hold = np.zeros(n, dtype=bool)
    hold[topo.fixed] = True
    hold[np.asarray(held, dtype=int)] = True
    W_irr = topo.sweep_irr[0].tocoo()
    W_sl = topo.sweep_slide[0].tocoo()
    terms = {
        "reg": (np.repeat(sg[:, 0], 8), sg[:, 1:].ravel(), W.ravel()),
        "irr": (topo.irregular[W_irr.row], W_irr.col, W_irr.data),
        "sld": (topo.slide[W_sl.row], W_sl.col, W_sl.data),
    }
    out = []
    for groups in (("reg", "irr"), ("reg", "irr", "sld")):
        rows, cols, vals = (
            np.concatenate([terms[g][q] for g in groups]) for q in range(3)
        )
        moved = np.zeros(n, dtype=bool)
        moved[rows] = True
        free = moved & ~hold
        keep = free[rows]
        M = scipy.sparse.csr_matrix(
            (vals[keep], (rows[keep], cols[keep])), shape=(n, n)
        )
        A = (scipy.sparse.identity(n, format="csr") - M).tocsc()
        # Every term a structural entry, whatever its value
        A.data[A.data == 0.0] = 1e-30
        lu = scipy.sparse.linalg.splu(
            A,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options=dict(SymmetricMode=True),
        )
        pr, pc = lu.perm_r, lu.perm_c
        L, U = lu.L.tocsr(), lu.U.tocsr()
        L.data[:] = 1.0
        U.data[:] = 1.0
        F = (L + U).tocsr()
        F.sort_indices()
        rows_F = np.repeat(np.arange(n), np.diff(F.indptr))
        keys = rows_F.astype(np.int64) * n + F.indices

        def slots(rr, cc, ok):
            q = pr[rr].astype(np.int64) * n + pc[cc]
            s = np.clip(np.searchsorted(keys, q), 0, len(keys) - 1)
            hit = keys[s] == q
            if not hit[ok].all():
                logger.debug("meshfort: map terms outside the factor pattern dropped")
            return np.where(ok & hit, s + 1, 0)

        # The pivots, on the diagonal of the permuted matrix
        q = np.arange(n, dtype=np.int64) * (n + 1)
        dg = np.searchsorted(keys, q)
        if not (keys[np.clip(dg, 0, len(keys) - 1)] == q).all():
            raise ValueError("meshfort: a pivot is missing from the factor pattern")
        if not (pr == pc).all():
            logger.debug("meshfort: SuperLU pivoted off the diagonal of its order")
        sys = {
            "nnz": len(keys),
            "ptr": F.indptr,
            "col": F.indices + 1,
            "dg": dg + 1,
            "sid": slots(np.arange(n), np.arange(n), np.ones(n, bool)),
            "pr": pr + 1,
            "pc": pc + 1,
            "free": free.astype(np.int32),
        }
        rr, cc, _ = terms["reg"]
        sys["sreg"] = np.asfortranarray(slots(rr, cc, free[rr]).reshape(-1, 8).T)
        rr, cc, _ = terms["irr"]
        sys["sirr"] = slots(rr, cc, free[rr])
        rr, cc, _ = terms["sld"]
        sys["ssld"] = slots(rr, cc, free[rr]) if "sld" in groups else np.zeros(len(rr))
        out.append(sys)
    return out


def coarse(mesher, topo, X_alg, planes, spf, j_ctrl, j_mid, lay, freeze):
    """K1: return `X_smooth`, every plane as `mesh_row` carries it, from the
    algebraic planes `X_alg` (n_node, 2) each."""
    import ember.meshfort

    tune = mesher.tune
    n = topo.n_node
    ns = len(spf)
    pitch = float(topo.pitch or 0.0)
    gid = np.concatenate([g.ravel() for g in topo.gid]) + 1
    shf = np.concatenate([s.ravel() for s in topo.shift])
    shp = np.array(topo.shapes, dtype=np.int32).T
    fixed = np.zeros(n, dtype=np.int32)
    fixed[topo.fixed] = 1
    slide = np.zeros(n, dtype=np.int32)
    slide[topo.slide] = 1
    W_irr, c_irr = topo.sweep_irr
    W_sl, c_sl = topo.sweep_slide
    cp = topo.sweep_corner
    held = topo.gid[0].ravel()
    sx, sy = _systems(topo, X_alg[j_mid], held)

    walls = np.stack([p["wall"] for p in planes]).astype(float)
    sloop = np.stack([p["s_loop"] for p in planes]).astype(float)
    sigle = np.array([p["sigma_LE"] for p in planes], dtype=float)
    k_mid = int(np.searchsorted(j_ctrl, j_mid)) + 1
    i3, i4, i1, i2 = lay.i_corners_coarse()
    ends = np.array([0, i3, i4, i1, i2, topo.gid[0].shape[0] - 1], dtype=np.int32)
    a, b = freeze if freeze is not None else (0.0, 0.0)
    rt = np.array(
        [
            tune.relax,
            tune.correct_refactor,
            tune.correct_contract,
            tune.correct_tol,
            tune.orth,
            tune.orth_taper,
            tune.o_hold,
            tune.slide_mid,
            tune.min_gap,
            tune.freeze_le,
            tune.freeze_le_ramp,
            tune.polish_below,
            tune.polish_power,
            tune.polish_taper,
            tune.polish_gtol,
            tune.o_carry_sound,
            -1.0 if tune.slide_share is None else tune.slide_share,
            a,
            b,
        ],
        dtype=float,
    )
    it = np.array(
        [
            tune.n_sweep,
            tune.slide_warm or 0,
            int(tune.warm_span),
            -1 if tune.n_sweep_held is None else tune.n_sweep_held,
            tune.correct_every,
            tune.polish_coarse_rings,
            tune.hold_coarse,
            tune.polish_max_iter,
            tune.polish_smooth,
            tune.n_wall,
            tune.o_carry_margin,
            int(freeze is not None),
        ],
        dtype=np.int32,
    )
    n_ctrl = len(j_ctrl)
    key = ("k1", n, ns)
    guess = (
        n * (60 + 4 * n_ctrl) + 3 * (sx["nnz"] + sy["nnz"]) + 8 * walls.shape[1] * 2,
        40 * n,
        16 * n,
    )
    rw, iw, sw = _work(key, guess)
    xalg = np.ascontiguousarray(np.stack(X_alg), dtype=np.float32)
    xout, need, status = ember.meshfort.ohp_k1(
        shp,
        _i(gid),
        _i(shf),
        _i(fixed),
        _i(slide),
        pitch,
        np.asfortranarray(topo.stencil_g, dtype=np.int32),
        np.asfortranarray(topo.stencil_s, dtype=np.int32),
        _i(topo.irregular),
        _i(W_irr.indptr if len(topo.irregular) else [0, 0], 2),
        _i(W_irr.indices),
        _f(W_irr.data),
        _f(c_irr),
        len(topo.irregular),
        _i(topo.slide),
        _i(W_sl.indptr if len(topo.slide) else [0, 0], 2),
        _i(W_sl.indices),
        _f(W_sl.data),
        _f(c_sl),
        len(topo.slide),
        _i(cp["node"]),
        _i(cp["corner"]),
        _f(cp["shift"] * pitch),
        _f(cp["f"]),
        len(cp["node"]),
        *(
            v
            for s in (sx, sy)
            for v in (
                _i(s["ptr"]),
                _i(s["col"]),
                _i(s["dg"]),
                _i(s["sid"]),
                _i(s["pr"]),
                _i(s["pc"]),
                _i(s["free"]),
                np.asfortranarray(s["sreg"], dtype=np.int32),
                _i(s["sirr"]),
            )
        ),
        _i(sy["ssld"]),
        xalg.T,
        walls.T,
        sloop.T,
        sigle,
        np.asarray(spf, dtype=float),
        _i(np.asarray(j_ctrl) + 1),
        k_mid,
        ends,
        rt,
        it,
        rw,
        iw,
        sw,
    )
    _keep_need(key, need, (rw, iw, sw))
    t = ember.meshfort.ohp_timers_get()
    TIMES["k1"].append((t[0], t[1], t[2], t[3], t[7]))
    if status:
        raise FloatingPointError(f"meshfort K1: Winslow sweeps failed, status {status}")
    return [np.ascontiguousarray(xout[:, :, j].T) for j in range(ns)]


#
# K2
#


def _pad(arrays, width=None):
    """Arrays (n_i, ...) stacked, each padded with its last row to the
    longest, and their lengths."""
    n = [len(a) for a in arrays]
    m = max(n)
    out = np.stack(
        [np.concatenate((a, np.repeat(a[-1:], m - len(a), axis=0))) for a in arrays]
    )
    return out, np.array(n, dtype=np.int32)


def plane_data(planes):
    """The blade, section outline and conformal map samples of every plane,
    stacked, the ragged ones padded, as K2 takes them."""
    walls = np.stack([p["wall"] for p in planes]).astype(float)
    secs, nsec = _pad([np.asarray(p["wall_section"], float) for p in planes])
    cm_mp, nm = _pad([np.asarray(p["cmap"].mp, float) for p in planes])
    cm_r, _ = _pad([np.asarray(p["cmap"].xr[:, 1], float) for p in planes])
    return walls, secs, nsec, cm_mp, cm_r, nm


class FineRow:
    """What K2 takes for one row that is fixed once the layout is final, or
    once it changes: the refinement matrices, fine shapes and blade pieces,
    with the planes' blade, outline and map samples."""

    def __init__(
        self, mesher, topo, planes, spf, lay, refine, symmetric, j_ctrl, pdata=None
    ):
        from turbigen.ohpmesh import LABELS, _beyond_O, _spline_O  # noqa: F401

        tune = mesher.tune
        self.mesher = mesher
        self.topo = topo
        self.lay = lay
        self.spf = np.asarray(spf, dtype=float)
        self.symmetric = symmetric
        self.j_ctrl = np.asarray(j_ctrl)
        shapes_c = topo.shapes
        mats, mtab = [], np.zeros((3, 22), dtype=np.int32)
        off = 0

        def put(i, R):
            nonlocal off
            if R is None:
                return
            R = np.asarray(R, dtype=float)
            mats.append(R.ravel(order="F"))
            mtab[:, i - 1] = (off, R.shape[0], R.shape[1])
            off += R.size

        fshp = np.zeros((2, 8), dtype=np.int32)
        for b, name in enumerate(LABELS):
            R_i, R_k = refine[name]
            put(2 * b + 1, R_i)
            put(2 * b + 2, R_k)
            ni, nk = shapes_c[b]
            fshp[:, b] = (
                ni if R_i is None else R_i.shape[0],
                nk if R_k is None else R_k.shape[0],
            )
        fshp[1, 0] = lay.nk_O
        fshp[0, 2] = fshp[0, 3] = len(lay.u["in"])
        fshp[0, 4] = fshp[0, 5] = len(lay.u["out"])
        for i, key in zip(
            range(17, 22), ("P_lo", "P_out", "Pin_far", "Pout_far", "O_face")
        ):
            put(i, refine[key])
        put(22, _spline_O(shapes_c[0][1], tune=tune))
        self.mats = np.concatenate(mats)
        self.mtab = mtab
        self.fshp = fshp
        pieces = mesher._wall_pieces(lay)
        self.pa = np.array([a for a, _, _ in pieces], dtype=np.int32)
        self.pb = np.array([b for _, b, _ in pieces], dtype=np.int32)
        self.upc = np.concatenate([np.asarray(u, float) for _, _, u in pieces])
        self.pof = np.concatenate(
            ([0], np.cumsum([len(u) for _, _, u in pieces]))
        ).astype(np.int32)
        self.kappa = np.asarray(lay.u["sym_kappa"], float) if symmetric else np.zeros(1)

        def fr(u):
            u = np.asarray(u, dtype=float)
            return (u - u[0]) / (u[-1] - u[0])

        self.f_in, self.f_out = fr(lay.u["in"]), fr(lay.u["out"])
        if pdata is None:
            pdata = plane_data(planes)
        self.pdata = pdata
        self.walls, self.secs, self.nsec, self.cm_mp, self.cm_r, self.nm = pdata
        self.wsym = np.array(
            [mesher._sym_weight(float(s)) if symmetric else 0.0 for s in spf],
            dtype=float,
        )
        i3, i4, i1, i2 = lay.i_corners()
        f0, f1 = mesher._front_nodes(lay)
        self.qt = np.array(
            [
                lay.d_wall,
                tune.geometric_O_match,
                tune.o_match_smooth,
                tune.o_corner_width,
                tune.beyond_O_match,
                tune.beyond_O_smooth,
                tune.beyond_O_cells,
                tune.ends_corner,
                tune.ends_smooth,
                ENDS_SLACK,
                tune.ER_mix,
                tune.dn_smooth_spf,
                tune.polish_below,
                tune.polish_fine_below,
                tune.polish_power,
                tune.polish_taper,
                tune.polish_gtol,
            ],
            dtype=float,
        )
        self.pt = np.array(
            [
                tune.n_wall,
                lay.nk_O,
                i3,
                i4,
                i1,
                i2,
                f0,
                f1,
                int("dn" in lay.u),
                int("up" in lay.u),
                tune.polish_fine_rings,
                tune.hold_fine,
                tune.polish_max_iter,
                tune.polish_smooth,
                int(symmetric),
            ],
            dtype=np.int32,
        )
        self.nftot = int(2 * np.sum(fshp[0] * fshp[1]))

    def _blocks(self, col):
        out, o = [], 0
        for ni, nk in self.fshp.T:
            n = 2 * ni * nk
            # Single precision, as the planes are held
            out.append(col[o : o + n].reshape(ni, nk, 2).astype(np.float32))
            o += n
        return out

    def _call(self, mode, jsel, match, X_smooth, fine):
        import ember.meshfort

        topo = self.topo
        if mode == 0:
            sel = [jsel]
            xs = np.asarray(X_smooth, dtype=np.float32)[None]
        else:
            sel = slice(None)
            xs = np.ascontiguousarray(np.stack(X_smooth), dtype=np.float32)
        if fine is None:
            f_gid, f_shf = np.ones(1, np.int32), np.zeros(1, np.int32)
            f_fix, f_sld = np.zeros(1, np.int32), np.zeros(1, np.int32)
        else:
            f_gid = np.concatenate([g.ravel() for g in fine.gid]) + 1
            f_shf = np.concatenate([s.ravel() for s in fine.shift])
            f_fix = np.zeros(fine.n_node, np.int32)
            f_fix[fine.fixed] = 1
            f_sld = np.zeros(fine.n_node, np.int32)
            f_sld[fine.slide] = 1
        ns = xs.shape[0]
        nout = 1 if mode == 0 else ns
        key = ("k2", topo.n_node, ns, self.nftot)
        nf = fine.n_node if fine is not None else 1
        guess = (
            40 * self.nftot + 10 * nf * len(self.j_ctrl) + 200000,
            20 * nf + 100000,
            16,
        )
        rw, iw, sw = _work(key, guess)
        out, worst, need = ember.meshfort.ohp_k2(
            mode,
            1,
            int(match),
            np.array(topo.shapes, dtype=np.int32).T,
            _i(np.concatenate([g.ravel() for g in topo.gid]) + 1),
            _i(np.concatenate([s.ravel() for s in topo.shift])),
            self.fshp,
            _i(f_gid),
            _i(f_shf),
            _i(f_fix),
            _i(f_sld),
            float(topo.pitch or 0.0),
            self.mats,
            self.mtab,
            self.pa,
            self.pb,
            self.upc,
            self.pof,
            self.kappa,
            self.f_in,
            self.f_out,
            xs.T,
            self.walls[sel].T,
            self.secs[sel].T,
            self.nsec[sel],
            self.cm_mp[sel].T,
            self.cm_r[sel].T,
            self.nm[sel],
            self.wsym[sel],
            self.spf[sel],
            _i(self.j_ctrl + 1),
            self.qt,
            self.pt,
            self.nftot,
            nout,
            rw,
            iw,
            sw,
        )
        _keep_need(key, need, (rw, iw, sw))
        if mode:
            t = ember.meshfort.ohp_timers_get()
            TIMES["k2"].append((t[0], t[1], t[2], t[3], t[7]))
        return [self._blocks(out[:, j]) for j in range(nout)], worst

    def refine_one(self, X, j, match):
        """Plane `j`, its coarse nodes `X`, refined as `_refined` does with
        `respace_dn` off."""
        planes, _ = self._call(0, j, match, X, None)
        return planes[0]

    def fine(self, X_smooth, fine):
        """K2: every plane refined, the blocks to a mixing plane respaced
        across span, the poor control planes polished on topology `fine` and
        the polish carried; and the worst corner of each block (8, n_plane)."""
        return self._call(1, 0, True, X_smooth, fine)
