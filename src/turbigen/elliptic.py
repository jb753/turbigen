"""Topology and local optimisation of a plane of structured blocks.

A set of two-dimensional structured blocks that tile a region of a plane, some
of whose faces meet each other and some of which are periodic, is treated as
one mesh. Nothing here knows about blades. The coordinates are a pair
`(x, y)`, with `y` optionally periodic over `pitch`, and a mesher hands over
blocks and says which nodes are pinned and which slide along `y`.

Block faces that meet are not boundaries. The blocks are merged into one set
of nodes, and every node whose surroundings are four quadrilaterals gets a
nine-point stencil assembled from those four cells, whichever blocks they
belong to and whichever side of a periodic boundary, which the compiled
Winslow sweeps of :func:`ember.elliptic.winslow_sweeps` smooth with. So
interfaces and periodic lines float: a block boundary is where the bookkeeping
changes, not where the mesh does. A node with other than four cells round it,
the corner of an O block in an H block for instance, is a singular point, put
where the parallelograms of the cells round it would put it.

What the elliptic equations leave poor round the singular points is improved
by :func:`polish`, a local target-matrix optimisation.
"""

import logging

import ember.elliptic
import numpy as np
from pykdtree.kdtree import KDTree

# scipy is imported in the functions that use it, so that importing turbigen,
# as every command does, does not pay for it.

logger = logging.getLogger("turbigen")

MERGE_RTOL = 1e-9
"""Distance below which two nodes are the same, as a fraction of the extent."""

MERGE_ULP = 16
"""Distance below which two nodes are the same, in units of the rounding of
single precision at the coordinates' size, where that is the larger: the
search is in single precision, and a node shifted by a pitch rounds off its
partner by about one."""

MERGE_K = 8
"""Most instances of one node the merge looks for, more than meet at any
corner of the blocks; more raises rather than leaving one unmerged."""


class PlaneTopology:
    """Node numbering and stencils for a set of blocks, fixed once.

    Built from one instance of the coordinates, which fixes which nodes are the
    same node and which cells surround each. Every plane of a mesh with the same
    block structure reuses it, so the setup cost is paid once per topology
    rather than once per plane.

    Parameters
    ----------
    xy : list of ndarray
        Coordinates of each block, shape (2, ni, nk). Nodes shared between
        blocks must coincide, or be one `pitch` apart in `y`.
    pitch : float, optional
        Period in `y`. None for a mesh with no periodic boundary.
    fixed : list of ndarray, optional
        Per block, a boolean mask (ni, nk) of nodes that do not move.
    slide : list of ndarray, optional
        Per block, a boolean mask (ni, nk) of nodes on a boundary of constant
        `x`, which move in `y` only, to sit level with their neighbour inside
        the mesh.
    stencils : bool, optional
        Whether to classify the nodes and assemble the stencils the sweeps
        need. Without them, the topology numbers the nodes and flags the
        fixed and sliding ones, which is all :func:`polish` needs, much
        sooner.

    """

    def __init__(self, xy, pitch=None, fixed=None, slide=None, stencils=True):
        self.shapes = [blk.shape[1:] for blk in xy]
        self.pitch = pitch

        points = np.concatenate([blk.reshape(2, -1).T for blk in xy])
        self._offsets = np.cumsum([0] + [ni * nk for ni, nk in self.shapes])

        gid, shift, rep = self._merge(points)
        self.n_node = len(rep)
        self.gid = self._split(gid)
        self.shift = self._split(shift)

        is_fixed = self._flag(fixed)
        is_slide = self._flag(slide) & ~is_fixed

        if stencils:
            self._build_stencils(is_fixed, is_slide)
        else:
            self.fixed = np.flatnonzero(is_fixed)
            self.slide = np.flatnonzero(is_slide)

    #
    # SETUP
    #

    def _split(self, flat):
        """Return a flat per-instance array as one (ni, nk) array per block."""
        return [
            flat[self._offsets[b] : self._offsets[b + 1]].reshape(shape)
            for b, shape in enumerate(self.shapes)
        ]

    def _flag(self, masks):
        """Return a per-node flag set wherever any instance of the node is."""
        flag = np.zeros(self.n_node, dtype=bool)
        if masks is None:
            return flag
        for b, mask in enumerate(masks):
            if mask is not None:
                flag[self.gid[b][mask]] = True
        return flag

    def _merge(self, points):
        """Number the distinct nodes and the pitch shift of each instance.

        Two instances are the same node if they coincide, or if they are one
        pitch apart in `y`. Connected components of that relation are the
        nodes, and the shift of each instance is counted from the first
        instance of its node.

        Only instances on a block face are candidates: blocks meet at their
        faces, and a node inside a block is that block's alone. A plane
        folded before the sweeps unfold it can bring two interior nodes within
        `tol` of each other, and merged they would be one node with the wrong
        cells round it, which the sweeps then crumple about rather than undo.
        """
        import scipy.sparse
        import scipy.sparse.csgraph

        n = len(points)
        tol = max(
            MERGE_RTOL * np.ptp(points, axis=0).max(),
            MERGE_ULP * np.finfo(np.float32).eps * np.abs(points).max(),
        )
        face = np.zeros(n, dtype=bool)
        for b, (ni, nk) in enumerate(self.shapes):
            on = np.zeros((ni, nk), dtype=bool)
            on[[0, -1], :] = on[:, [0, -1]] = True
            face[self._offsets[b] : self._offsets[b + 1]] = on.ravel()
        i_face = np.flatnonzero(face)
        on_face = np.asarray(points[i_face], dtype=np.float32)
        tree = KDTree(on_face)

        # Every instance within `tol` of each, but itself
        dist, j = tree.query(on_face, k=MERGE_K, distance_upper_bound=tol)
        if np.isfinite(dist[:, -1]).any():
            raise ValueError(f"More than {MERGE_K} instances of one node to merge.")
        i = np.broadcast_to(np.arange(len(on_face))[:, None], j.shape)
        near = np.isfinite(dist) & (j != i)
        pairs = [np.stack((i[near], j[near]), axis=1)]
        if self.pitch:
            shifted = np.asarray(points[i_face] + [0.0, self.pitch], dtype=np.float32)
            dist, j = tree.query(shifted, distance_upper_bound=tol)
            hit = np.isfinite(dist)
            pairs.append(np.stack((np.flatnonzero(hit), j[hit]), axis=1))
        pairs = i_face[np.concatenate(pairs)]

        graph = scipy.sparse.coo_matrix(
            (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)
        )
        _, label = scipy.sparse.csgraph.connected_components(graph, directed=False)

        # Renumber so the nodes are in order of first appearance, and take each
        # node's coordinates from its first instance.
        _, first, gid = np.unique(label, return_index=True, return_inverse=True)
        order = np.argsort(first)
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        gid = rank[gid]
        rep = first[order]

        if self.pitch:
            shift = np.round((points[:, 1] - points[rep[gid], 1]) / self.pitch)
            shift = shift.astype(int)
        else:
            shift = np.zeros(n, dtype=int)

        err = points - points[rep[gid]]
        err[:, 1] -= shift * (self.pitch or 0.0)
        if np.abs(err).max() > tol:
            raise ValueError(
                "Merged nodes do not coincide: a node is the same as itself "
                "shifted by more than one route."
            )

        return gid, shift, rep

    def _build_stencils(self, is_fixed, is_slide):
        """Classify every node, and assemble the stencil of each regular one."""

        # Every cell, its corners counter-clockwise in index space.
        cg, cs = [], []
        for b, (ni, nk) in enumerate(self.shapes):
            g, s = self.gid[b], self.shift[b]
            corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
            cg.append(
                np.stack(
                    [g[di : ni - 1 + di, dk : nk - 1 + dk] for di, dk in corners],
                    axis=-1,
                ).reshape(-1, 4)
            )
            cs.append(
                np.stack(
                    [s[di : ni - 1 + di, dk : nk - 1 + dk] for di, dk in corners],
                    axis=-1,
                ).reshape(-1, 4)
            )
        cg = np.concatenate(cg)
        cs = np.concatenate(cs)
        n_cell = len(cg)

        # One entry per (cell, corner): the node at that corner, and the next,
        # opposite and previous corners as seen from it, with their shifts
        # relative to it. Going round the node counter-clockwise, a cell's
        # previous corner is the next cell's next corner.
        rows = []
        for r in range(4):
            node = cg[:, r]
            nb = [cg[:, (r + d) % 4] for d in (1, 2, 3)]
            rs = [cs[:, (r + d) % 4] - cs[:, r] for d in (1, 2, 3)]
            rows.append(
                np.stack(
                    [node, *nb, *rs, np.full(n_cell, r), np.arange(n_cell)], axis=1
                )
            )
        ent = np.concatenate(rows)

        # Sorted by node, and within a node with the preferred starting cell
        # first: one the node is the origin corner of, earliest block first.
        # That cell's next corner is then the node's +i neighbour in its own
        # block, so a node inside a block gets a stencil in that block's
        # orientation.
        ent = ent[np.lexsort((ent[:, 8], ent[:, 7] != 0, ent[:, 0]))]
        count = np.bincount(ent[:, 0], minlength=self.n_node)
        start = np.concatenate(([0], np.cumsum(count)))

        stencil_g, stencil_s, regular = [], [], []
        irregular, irregular_nb = [], []
        slide_nodes, slide_nb = [], []

        for node in range(self.n_node):
            e = ent[start[node] : start[node + 1]]
            nxt = [(row[1], row[4]) for row in e]
            prv = [(row[3], row[6]) for row in e]
            edge_nb = sorted(set(nxt) | set(prv))

            if is_fixed[node]:
                continue

            if is_slide[node]:
                # A node on a face between blocks, held in `x` like one on the
                # edge of the mesh, has cells all round it: it sits level with
                # its neighbours off the face, one either side of it
                if sorted(nxt) == sorted(prv):
                    inward = [nb for nb in edge_nb if not is_slide[nb[0]]]
                else:
                    inward = _crossing(nxt, prv, is_slide)
                if not inward:
                    inward = [nb for nb in edge_nb if not is_slide[nb[0]]]
                if not inward:
                    raise ValueError(f"Sliding node {node} has no neighbour inside.")
                slide_nodes.append(node)
                slide_nb.append(inward)
                continue

            closed = sorted(nxt) == sorted(prv)
            if not closed:
                raise ValueError(
                    f"Node {node} is on the edge of the mesh but neither fixed "
                    f"nor sliding."
                )

            if len(e) != 4:
                irregular.append(node)
                irregular_nb.append(_parallelogram(e))
                continue

            # Walk round the node counter-clockwise from the starting cell.
            order = [0]
            for _ in range(3):
                want = prv[order[-1]]
                order.append(nxt.index(want))
            if prv[order[-1]] != nxt[0]:
                raise ValueError(f"Cells round node {node} do not close.")

            g = [node]
            s = [0]
            for q in order:
                g += [e[q, 1], e[q, 2]]
                s += [e[q, 4], e[q, 5]]
            stencil_g.append(g)
            stencil_s.append(s)
            regular.append(node)

        self.regular = np.array(regular, dtype=int)
        self.stencil_g = np.array(stencil_g, dtype=int).reshape(-1, 9)
        self.stencil_s = np.array(stencil_s, dtype=int).reshape(-1, 9)

        self.irregular = np.array(irregular, dtype=int)
        self.irregular_nb = irregular_nb
        self.slide = np.array(slide_nodes, dtype=int)
        self.slide_nb = slide_nb
        self.fixed = np.flatnonzero(is_fixed)

        logger.debug(
            f"Plane topology: {self.n_node} nodes, {len(self.regular)} regular, "
            f"{len(self.irregular)} irregular, {len(self.slide)} sliding, "
            f"{len(self.fixed)} fixed."
        )

    #
    # COORDINATES
    #

    def gather(self, xy):
        """Return node coordinates (n_node, 2) from per-block coordinates, in
        their precision."""
        X = np.empty((self.n_node, 2), dtype=np.result_type(*xy))
        for b, blk in enumerate(xy):
            pts = blk.reshape(2, -1).T.copy()
            if self.pitch:
                pts[:, 1] -= self.shift[b].ravel() * self.pitch
            X[self.gid[b].ravel()] = pts
        return X

    def scatter(self, X):
        """Return per-block coordinates (2, ni, nk) from node coordinates."""
        out = []
        for b in range(len(self.shapes)):
            blk = X[self.gid[b]].copy()
            if self.pitch:
                blk[..., 1] += self.shift[b] * self.pitch
            out.append(np.moveaxis(blk, -1, 0))
        return out

    def _values(self, X, g, s):
        """Return coordinates of nodes `g` as seen with shifts `s`."""
        V = X[g].copy()
        if self.pitch:
            V[..., 1] += s * self.pitch
        return V


def _crossing(nxt, prv, is_slide):
    """Return the neighbours on the middle grid line(s) into a boundary node.

    The cells round a node on the edge of the mesh form an open fan, from the
    boundary on one side to the boundary on the other. The edges between
    consecutive cells are the grid lines that come into the node from inside;
    the middle one of them, or the middle two, are those that would meet the
    boundary square were the cells equal. Taking only these, rather than every
    neighbour off the boundary, keeps a node where the boundary has a corner
    from being pulled along the grid lines that run beside it. Empty, leaving
    the node to every neighbour off the boundary, unless at least two grid
    lines come in: an ordinary boundary node has one, and next to a fixed node
    the fixed neighbour is what holds the first cell open. Also empty when the
    middle line leads to another sliding node.
    """
    # The successor of a cell, going counter-clockwise, is the one whose next
    # corner is its previous corner. The fan starts at the cell with none
    # before it.
    n = len(nxt)
    order = [next(a for a in range(n) if nxt[a] not in prv)]
    while prv[order[-1]] in nxt and len(order) < n:
        order.append(nxt.index(prv[order[-1]]))
    lines = [prv[a] for a in order[:-1]]
    if len(lines) < 2:
        return []
    mid = len(lines) // 2
    pick = [lines[mid]] if len(lines) % 2 else lines[mid - 1 : mid + 1]
    if any(is_slide[g] for g, _ in pick):
        return []
    return pick


def _parallelogram(e):
    """Return the weighted neighbours (g, shift, w) of a singular point.

    Each cell round the point would put it at the sum of its two edge
    neighbours less the opposite corner, were the cell a parallelogram; the
    point sits at the mean of those. For n cells that tends to corners of 360/n
    degrees, where the mean of the neighbours alone would pull the point
    towards whichever of them lie furthest away.
    """
    m = len(e)
    w = {}
    for row in e:
        for g, s, sign in (
            (row[1], row[4], 1.0),
            (row[3], row[6], 1.0),
            (row[2], row[5], -1.0),
        ):
            w[(g, s)] = w.get((g, s), 0.0) + sign / m
    return [(g, s, wt) for (g, s), wt in sorted(w.items())]


#
# LOCAL OPTIMISATION
#

POLISH_EPS = 1e-3
"""Regularisation of the corner Jacobian in :func:`polish`, so a folded cell
has a finite, steep cost rather than none."""


def polish(
    topo,
    X,
    centres,
    rings=4,
    w_size=1.0,
    max_iter=500,
    gtol=1e-10,
    X_target=None,
    power=1.0,
    hold=None,
    smooth=0,
    taper=0.0,
):
    """Return `X` with the nodes near `centres` moved to square up their cells.

    The elliptic equations leave poor cells round the singular points of a
    multi-block mesh, where more or fewer than four cells meet and no
    neighbour stencil can be satisfied by right angles. Here the nodes within
    `rings` cells of each centre are moved to minimise, over every cell they
    touch, a measure of each cell corner against a target --- the
    target-matrix optimisation of Knupp, a discrete form of Brackbill and
    Saltzman's variational grid generation. At a corner with edges `a` along
    `i` and `b` along `k`, and target lengths `la` and `lb` read off the mesh
    as it is, `T = [a / la, b / lb]`; the shape term `|T|^2 / (2 det T)` is
    least for edges square to each other in the target ratio, and the size
    term `(det T + 1 / det T) / 2` for the target area. Only the shape of the
    cells changes, then, not the spacing the mesh was built with.

    Fixed nodes stay put and sliding nodes move only in `y`. The rest of the
    mesh is untouched, so the elliptic solution elsewhere is kept exactly.

    Parameters
    ----------
    topo : PlaneTopology
        Structure of the plane.
    X : ndarray
        Node coordinates, shape (n_node, 2).
    centres : array_like of int
        Nodes to polish round, typically ``topo.irregular``.
    rings : int
        How many cells out from each centre nodes are moved.
    w_size : float
        Weight of the size term against the shape term.
    max_iter : int
        Most iterations of the optimiser.
    gtol : float
        The optimiser stops once no component of the projected gradient of
        the cost exceeds this.
    X_target : ndarray, optional
        Mesh to read the target edge lengths off, shape (n_node, 2); `X` if
        not given.
    power : float
        Power each corner's shape term is raised to. Above one, the worst
        corners dominate the sum, so the optimiser works on them rather than
        trading them for small gains everywhere else.
    hold : array_like of int, optional
        Nodes to leave where they are, as well as the fixed ones.
    smooth : int
        Passes of smoothing of the logarithm of the target edge lengths along
        each grid line of each block, before they are averaged into each
        cell's. See :func:`_smoothed_targets`. None if zero. A step in spacing
        is a kink in the logarithm of the edge lengths, which the passes
        spread over the cells either side of it, while a steady stretching,
        a straight line in the logarithm, passes unchanged; so the size term
        draws a step out into a gradual change, and leaves the clustering the
        mesh was built with.
    taper : float
        Weight of a penalty on how far each node moves, in the shortest edge
        of its cells,
        growing as the square of its rings from the centres: none at them,
        `taper` at the last ring, so the moves die away towards the edge of
        the region rather than stop at it. None if zero.

    Returns
    -------
    ndarray
        Polished node coordinates, shape (n_node, 2).

    """
    pitch = topo.pitch or 0.0

    # Every cell as its four corner nodes and their periodic shifts, in the
    # order (i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1).
    ids, shifts = [], []
    for g, s in zip(topo.gid, topo.shift):
        corners = [
            (slice(None, -1), slice(None, -1)),
            (slice(1, None), slice(None, -1)),
            (slice(1, None), slice(1, None)),
            (slice(None, -1), slice(1, None)),
        ]
        ids.append(np.stack([g[c].ravel() for c in corners], axis=1))
        shifts.append(np.stack([s[c].ravel() for c in corners], axis=1))
    ids = np.concatenate(ids)
    shifts = np.concatenate(shifts).astype(float) * pitch

    # Nodes within `rings` cells of a centre, by growing through the cells.
    near = np.zeros(topo.n_node, dtype=bool)
    near[np.asarray(centres, dtype=int)] = True
    ring = np.zeros(topo.n_node)
    for r in range(1, rings + 1):
        grown = np.zeros(topo.n_node, dtype=bool)
        grown[ids[near[ids].any(axis=1)].ravel()] = True
        ring[grown & ~near] = r
        near |= grown
    free = np.zeros((topo.n_node, 2), dtype=bool)
    free[near] = True
    free[topo.fixed] = False
    free[topo.slide, 0] = False
    if hold is not None:
        free[np.asarray(hold, dtype=int)] = False
    if not free.any():
        return X
    cells = near[ids].any(axis=1)
    ids, shifts = ids[cells], shifts[cells]

    def corners(Xc):
        P = Xc[ids].copy()  # (n_cell, 4, 2)
        P[..., 1] += shifts
        # (node, along i, along k) at each corner, as offsets
        return [
            (P[:, 1] - P[:, 0], P[:, 3] - P[:, 0]),
            (P[:, 1] - P[:, 0], P[:, 2] - P[:, 1]),
            (P[:, 2] - P[:, 3], P[:, 2] - P[:, 1]),
            (P[:, 2] - P[:, 3], P[:, 3] - P[:, 0]),
        ]

    # Edge lengths of the mesh as it is, the mean of the cell's two edges in
    # each direction, as the targets.
    a0 = corners(X if X_target is None else X_target)
    la = 0.5 * (np.linalg.norm(a0[0][0], axis=1) + np.linalg.norm(a0[2][0], axis=1))
    lb = 0.5 * (np.linalg.norm(a0[0][1], axis=1) + np.linalg.norm(a0[1][1], axis=1))
    if smooth:
        la, lb = _smoothed_targets(topo, X if X_target is None else X_target, smooth)
        la, lb = la[cells], lb[cells]
    scale = np.sqrt(np.mean(la * lb))
    n_corner = 4.0 * len(ids)
    X0 = X.copy()

    # The cost and its gradient by ember's compiled kernel, in double
    # precision whatever the mesh is held in.
    X64 = X.astype(float)

    z0 = X0[free] / scale
    # Each node's move measured against the shortest target edge of the
    # cells round it, so a move small in a large cell is not free in a small
    h = np.full(topo.n_node, np.inf)
    np.minimum.at(h, ids, np.minimum(la, lb)[:, None])
    h = np.where(np.isfinite(h), h, scale)
    W = np.broadcast_to(
        (taper * (ring / max(rings, 1)) ** 2 * (scale / h) ** 2)[:, None],
        (topo.n_node, 2),
    )[free]

    def fun(z):
        Xc = X64.copy()
        Xc[free] = z * scale
        f, g = ember.elliptic.polish_cost(
            Xc, ids, shifts, la, lb, POLISH_EPS, power, w_size
        )
        f, g = f / n_corner, g[free] * scale / n_corner
        if taper:
            dz = z - z0
            f += np.sum(W * dz * dz) / n_corner
            g = g + 2.0 * W * dz / n_corner
        return f, g

    # Imported here so the CLI does not pay for scipy.optimize at start-up.
    import scipy.optimize

    res = scipy.optimize.minimize(
        fun,
        X0[free] / scale,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter, "gtol": gtol, "ftol": 0.0},
    )
    out = X0.copy()
    out[free] = res.x * scale
    logger.debug(
        f"Polished {free.any(axis=1).sum()} nodes in {res.nit} iterations: "
        f"{fun(X0[free] / scale)[0]:.4g} to {res.fun:.4g}, {res.message}"
    )
    return out


def _smoothed_targets(topo, X, n_pass):
    """Return target edge lengths along `i` and `k` of every cell, smoothed.

    The logarithm of each edge's length smoothed along its grid line in its
    block by `n_pass` passes of a three-point average: round a line that
    closes on itself, as an O block's does; on an open line, its end edges
    held where the line ends on a fixed node, a wall, whose spacing is kept,
    and otherwise averaged with their one neighbour. Each cell's targets the
    mean of its two edges in each direction, in the order :func:`polish`
    numbers the cells.

    Within each block only. Carried on through the junctions of blocks, a
    tip gap's lines across its H block run on into its O block's, clustered
    to the wall, and draw that clustering into the H block; and on a main
    plane, whose polish moves only the nodes near poor cells, it leaves the
    steps across the O block's outer face no better and its worst cells
    worse.
    """
    fixed = np.zeros(topo.n_node, dtype=bool)
    fixed[topo.fixed] = True
    la, lb = [], []
    for B, g in zip(topo.scatter(np.asarray(X, dtype=float)), topo.gid):
        L = []
        for axis in (1, 2):
            d = np.linalg.norm(np.diff(B, axis=axis), axis=0)
            line = np.moveaxis(np.log(np.maximum(d, 1e-300)), axis - 1, 0)
            nodes = np.moveaxis(g, axis - 1, 0)
            closed = bool((nodes[0] == nodes[-1]).all())
            hold0, hold1 = fixed[nodes[0]], fixed[nodes[-1]]
            for _ in range(n_pass if len(line) > 1 else 0):
                if closed:
                    line = 0.5 * line + 0.25 * (
                        np.roll(line, 1, axis=0) + np.roll(line, -1, axis=0)
                    )
                    continue
                new = line.copy()
                new[1:-1] = 0.5 * line[1:-1] + 0.25 * (line[:-2] + line[2:])
                new[0] = np.where(hold0, line[0], 0.75 * line[0] + 0.25 * line[1])
                new[-1] = np.where(hold1, line[-1], 0.75 * line[-1] + 0.25 * line[-2])
                line = new
            L.append(np.exp(np.moveaxis(line, 0, axis - 1)))
        Li, Lk = L
        la.append((0.5 * (Li[:, :-1] + Li[:, 1:])).ravel())
        lb.append((0.5 * (Lk[:-1, :] + Lk[1:, :])).ravel())
    return np.concatenate(la), np.concatenate(lb)


def winslow_correction(topo, X, held):
    """Return a function that corrects plane `X` for the error in it that the
    Winslow sweeps take longest to remove, and says how far it moved it.

    Point-Jacobi sweeps remove the error that varies from node to node in a
    few sweeps, and the smooth error over thousands: an H block ahead of or
    behind a blade, periodic across the pitch and held in `y` only through
    the blade, drifts in `y` long after the cells round the blade have
    settled. The returned function takes the residual of one plain sweep,
    where it would move each node, and returns the correction that removes
    it all at once were the sweep a linear map: the solution of
    ``(I - M) d = r``, `M` the sweep with the Winslow coefficients frozen at
    `X`, its singular points and the `y` of its sliding nodes as the sweeps
    move them, and the nodes `held`, the fixed nodes and those the sweeps
    have not moved by the map, not corrected. A plane the sweeps leave where
    it is has no residual, and so no correction: the sweeps converge to the
    same plane with corrections as without, in far fewer of them.

    The map is factorised once, here, and the function returns with each
    correction the most it strains the plane: the change it makes to any
    regular node's differences across its stencil, in `i` or `k`, over their
    lengths at `X`. Strained much, the coefficients are no longer those the
    map was frozen at, and a correction by it can overshoot further than the
    sweeps after it take back: the caller should then make a new one. A
    correction that moves a block bodily, as the drift it is for does,
    strains it little; so it returns too the most it moves any regular
    node, over the shorter of its lengths, which is how far the plane is
    from converged.
    """
    X = np.asarray(X, dtype=float)
    n = topo.n_node
    sg, ss = topo.stencil_g, topo.stencil_s
    P = topo._values(X, sg, ss)  # (n_reg, 9, 2)
    xi = 0.5 * (P[:, 1] - P[:, 5])
    eta = 0.5 * (P[:, 3] - P[:, 7])
    a = np.sum(eta * eta, axis=1)
    b = np.sum(xi * eta, axis=1)
    c = np.sum(xi * xi, axis=1)
    r = 1.0 / (2.0 * (a + c))
    # Lengths of the differences across each stencil, in i and k
    L_xi = np.maximum(np.sqrt(c), 1e-300)
    L_eta = np.maximum(np.sqrt(a), 1e-300)
    # Weights of E, NE, N, NW, W, SW, S, SE, as the sweeps take them
    W = np.stack([a * r, -0.5 * b * r, c * r, 0.5 * b * r] * 2, axis=1)

    hold = np.zeros(n, dtype=bool)
    hold[topo.fixed] = True
    hold[np.asarray(held, dtype=int)] = True

    rows = [np.repeat(sg[:, 0], 8)]
    cols = [sg[:, 1:].ravel()]
    vals = [W.ravel()]
    W_irr = topo.sweep_irr[0].tocoo()
    rows.append(topo.irregular[W_irr.row])
    cols.append(W_irr.col)
    vals.append(W_irr.data)
    W_sl = topo.sweep_slide[0].tocoo()

    def factor(rows, cols, vals):
        import scipy.sparse
        import scipy.sparse.linalg

        rows, cols, vals = map(np.concatenate, (rows, cols, vals))
        moved = np.zeros(n, dtype=bool)
        moved[rows] = True
        free = moved & ~hold
        keep = free[rows]
        M = scipy.sparse.csr_matrix(
            (vals[keep], (rows[keep], cols[keep])), shape=(n, n)
        )
        # Rows not corrected are the identity, their right-hand side zero
        A = scipy.sparse.identity(n, format="csr") - M
        # Ordered as for a symmetric matrix, which it nearly is: less fill
        return scipy.sparse.linalg.splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A"), free

    lu_x, free_x = factor(rows, cols, vals)
    lu_y, free_y = factor(
        rows + [topo.slide[W_sl.row]], cols + [W_sl.col], vals + [W_sl.data]
    )

    def correct(R):
        R = np.asarray(R, dtype=float)
        d = np.stack(
            (
                lu_x.solve(np.where(free_x, R[:, 0], 0.0)),
                lu_y.solve(np.where(free_y, R[:, 1], 0.0)),
            ),
            axis=1,
        )
        D = d[sg]  # pitch shifts drop out of a correction
        strain = np.maximum(
            np.linalg.norm(0.5 * (D[:, 1] - D[:, 5]), axis=1) / L_xi,
            np.linalg.norm(0.5 * (D[:, 3] - D[:, 7]), axis=1) / L_eta,
        )
        move = np.linalg.norm(D[:, 0], axis=1) / np.minimum(L_xi, L_eta)
        return d, float(strain.max(initial=0.0)), float(move.max(initial=0.0))

    return correct
