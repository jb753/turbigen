"""An axial turbine stage designed, drawn and solved by turbigen, for the page.

The same code runs in Pyodide and outside it. :class:`Stage` takes the eight design
variables as an array, in the order of `NAMES`, and finds the rest of the design, what the
design loop would otherwise settle, from the finished designs of a sweep.
"""

import contextlib
import dataclasses
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from turbigen._run import database, paths, pipeline
from turbigen._solution import cuts, mixout
from turbigen.config import Config
from turbigen.designs.axial_turbine import AxialTurbine
from turbigen.iterate import _loop

N_ETA = 5
"""Steps from one reading of efficiency to the next."""


class Stage:
    def __init__(self, folder="."):
        import yaml

        folder = Path(folder)
        with np.load(folder / "sweep.npz", allow_pickle=False) as data:
            self.table = {name: data[name] for name in data.files}
        self.datum = yaml.safe_load((folder / "datum.yaml").read_text())
        self.names = [str(name) for name in self.table["names"]]
        self.paths = [str(path) for path in self.table["paths"]]
        self.lo, self.hi = self.table["X"].min(axis=0), self.table["X"].max(axis=0)
        self.unit = (self.table["X"] - self.lo) / (self.hi - self.lo)

        # The page has a slider for reaction in place of the ratio of Mach numbers
        self.i_ratio = self.paths.index("mean_line.fac_Ma3_rel")
        found = [self.reaction(x) for x in self.table["X"]]
        middle = 0.5 * (self.lo + self.hi)
        middle[self.i_ratio] = self.reaction(middle)
        lo, hi = self.lo.copy(), self.hi.copy()
        # Most of what the sweep has, as its ends go with few settings of the rest
        lo[self.i_ratio], hi[self.i_ratio] = np.quantile(found, (0.05, 0.95))
        names = list(self.paths)
        names[self.i_ratio] = "Lam"
        self.sliders = {"paths": names, "lo": lo, "hi": hi, "start": middle}

    def reaction(self, x, ratio=None):
        """Reaction at design variables `x`, or with another ratio of Mach numbers."""
        at = {path.split(".")[-1]: float(v) for path, v in zip(self.paths, x)}
        if ratio is not None:
            at["fac_Ma3_rel"] = ratio
        fluid = self.datum["fluid"]
        design = SimpleNamespace(To1=float(self.datum["mean_line"]["To1"]), **at)
        return reaction(design, fluid["cp"], fluid["gamma"])

    def point(self, values):
        """The design variables that the page's sliders stand for."""
        x, i = np.array(values, float), self.i_ratio
        lo, hi = float(self.lo[i]), float(self.hi[i])
        low, high = self.reaction(x, lo), self.reaction(x, hi)
        if not low - 1e-6 <= x[i] <= high + 1e-6:
            raise ValueError(
                f"reaction {x[i]:.2f} is beyond the sweep, which has {low:.2f} to "
                f"{high:.2f} with the other sliders here"
            )
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if self.reaction(x, mid) < x[i] else (lo, mid)
        x[i] = 0.5 * (lo + hi)
        return x

    def config(self, x, resolution=1.0):
        """The case at design variables `x`, its other knobs interpolated."""
        x = np.asarray(x, float)
        for path, value in zip(self.paths, x):
            paths.set_by_path(self.datum, path, float(value))
        config = Config.from_dict(self.datum)
        found = database._predict(
            (x - self.lo) / (self.hi - self.lo), self.unit, self.table["U"], 2.0
        )
        found = dict(zip(self.names, map(float, found)))
        for iterator in _loop.iterators(config):
            mine = {name: found[name] for name in iterator.unknowns(config)}
            config = iterator.with_unknowns(config, mine)
        mesh = dataclasses.replace(config.mesh, resolution_factor=float(resolution))
        return dataclasses.replace(config, mesh=mesh)

    def surrogate(self, x):
        """Efficiency [%] that a Gaussian process fitted to the sweep expects."""
        t = self.table
        z = 2.0 * (np.asarray(x, float) - self.lo) / (self.hi - self.lo) - 1.0
        q = ((z - t["gp_x"]) ** 2) @ np.exp(-2.0 * t["gp_theta"][:-2])
        r = np.sqrt(5.0 * q)
        k = np.exp(2.0 * t["gp_theta"][-2] - r) * (1.0 + r + r * r / 3.0) + 10.0
        return float(t["gp_mean"] + t["gp_scale"] * (k @ t["gp_a"]))

    def shape(self, x):
        """Sections at mid-span: for each row the outline, as x and r theta, and pitch."""
        with quick_mean_line():
            machine = _loop.resolve(self.config(x)).design()
        rows = []
        for row in machine.rows:
            suction, pressure = row.blade.evaluate_section(0.5)
            pick = np.unique(np.linspace(0, len(suction) - 1, 161).astype(int))
            loop = np.concatenate((suction[pick], pressure[pick[::-1]]))
            r = loop[:, 1].mean()
            rows.append(
                {
                    "xy": np.stack((loop[:, 0], r * loop[:, 2]), -1).ravel().astype("f4"),
                    "pitch": float(r * row.pitch),
                    "count": int(row.n_blade),
                }
            )
        flat = machine.mean_line.flat
        angles = [float(flat.Alpha[0]), float(flat.Alpha[1])]
        angles += [float(flat.Alpha_rel[2]), float(flat.Alpha_rel[3])]
        return {"rows": rows, "surrogate": self.surrogate(x), "angles": angles}

    def march(self, x, show_mesh, show_step, resolution=1.0, say=lambda text: None):
        """Mesh and solve the design at `x`, telling the page of every step.

        `show_mesh` is given what to draw on, for the coarse grid and then the full one.
        `show_step` is given the number of the step, counted over both, and one array: relative Mach number at mid-span, the loss at the exit of
        each row, isentropic Mach number round each blade, the mean loss of each row, and
        efficiency [%], which is not a number at steps where it was not read.
        """
        say("Designing and meshing")
        config, machine, grid = pipeline.prepare(self.config(x, resolution))
        watch = Watch(config, machine, show_mesh, show_step)
        view = watch(grid, "full")
        # The solver settles the flow on a coarser grid first, which it makes from this
        resample = grid.resample

        def resample_and_watch(*args, **kwargs):
            coarse = resample(*args, **kwargs)
            watch(coarse, "coarse")
            return coarse

        grid.resample = resample_and_watch
        say("Preparing the solver")
        start = time.perf_counter()
        history = config.solver.solve(grid, None)
        took = time.perf_counter() - start
        del grid.update_cached_conserved, grid.resample
        return {
            "diverged": bool(history.diverged),
            "steps": watch.count - 1,
            "took": took,
            "eta": view.efficiency(),
            "nodes": int(sum(block.size for block in grid)),
        }


def velocities(design, cp, gamma):
    """The unknowns of the mean line of an axial turbine stage of a perfect gas.

    Each Mach number fixes a speed from the stagnation enthalpy in its frame, which leaves
    one equation for the blade speed `U`: that the turning gives the loading.
    """
    ho, g = cp * design.To1, gamma - 1.0
    zeta1, zeta3 = 1.0 - design.dzeta, 1.0 + design.dzeta

    def speed2(Ma, ho):
        return Ma**2 * g * ho / (1.0 + 0.5 * g * Ma**2)

    def swirls(U):
        Vt2 = math.sqrt(max(speed2(design.Ma2, ho) - (U * design.phi2) ** 2, 0.0))
        ho_rel = ho - U * Vt2 + 0.5 * U**2
        W3 = speed2(design.fac_Ma3_rel * design.Ma2, ho_rel)
        return Vt2, -math.sqrt(max(W3 - (U * design.phi2 * zeta3) ** 2, 0.0))

    lo, hi = 0.0, math.sqrt(speed2(design.Ma2, ho)) / design.phi2
    for _ in range(50):
        U = 0.5 * (lo + hi)
        Vt2, Vt3_rel = swirls(U)
        lo, hi = (U, hi) if Vt2 - Vt3_rel > U * (1.0 + design.psi) else (lo, U)
    Vt2, Vt3_rel = swirls(U)
    return {"U": U, "Vt1": (Vt3_rel + U) * zeta1 / zeta3, "Vt2": Vt2, "Vt3_rel": Vt3_rel}


def reaction(design, cp, gamma):
    """The rotor's share of the fall in static enthalpy, which the losses do not change."""
    v = velocities(design, cp, gamma)
    Vx = v["U"] * design.phi2
    Vt3 = v["Vt3_rel"] + v["U"]
    h1 = -0.5 * ((Vx * (1.0 - design.dzeta)) ** 2 + v["Vt1"] ** 2)
    h2 = -0.5 * (Vx**2 + v["Vt2"] ** 2)
    h3 = v["U"] * (Vt3 - v["Vt2"]) - 0.5 * ((Vx * (1.0 + design.dzeta)) ** 2 + Vt3**2)
    return (h2 - h3) / (h1 - h3)


@contextlib.contextmanager
def quick_mean_line():
    """Have turbigen start the mean line from its answer, and only check it.

    It does its own search if by its own measure this is not the answer. Only for drawing:
    a design that is to be solved is left to turbigen.
    """
    search = AxialTurbine.solve_for

    def solve_for(self, ml, build, unknowns, targets, *, rtol=1e-4, **kwargs):
        try:
            at = ml.fluid.set_P_T(self.Po1, self.To1)
            gas = float(ml.fluid.get_cp(*at)), float(ml.fluid.get_gamma(*at))
            found = velocities(self, *gas)
            build(**found)
            got = self.backward(ml)
            want = {k: got[v] if isinstance(v, str) else v for k, v in targets.items()}
            if all(abs(got[k] - v) <= rtol * max(abs(v), 1.0) for k, v in want.items()):
                return found
        except (ValueError, ArithmeticError):
            pass
        return search(self, ml, build, unknowns, targets, rtol=rtol, **kwargs)

    AxialTurbine.solve_for = solve_for
    try:
        yield
    finally:
        AxialTurbine.solve_for = search


class Watch:
    """Show the flow of a grid at every step that a solver takes of it."""

    def __init__(self, config, machine, show_mesh, show_step):
        self.config, self.machine = config, machine
        self.show_mesh, self.show_step = show_mesh, show_step
        self.count = 0

    def __call__(self, grid, name):
        view, update, first = View(self.config, self.machine, grid), grid.update_cached_conserved, [True]

        # The solver calls this at the start of each step and once more at the end
        def update_and_show():
            update()
            if first[0]:
                nodes = int(sum(block.size for block in grid))
                self.show_mesh({"name": name, "nodes": nodes, **view.mesh()})
                read = True
            else:
                read = self.count % N_ETA == 0
            first[0] = False
            self.show_step(self.count, view.values(read))
            self.count += 1

        grid.update_cached_conserved = update_and_show
        return view


def triangles(ni, nk, first=0):
    """Two triangles for each cell of a sheet of nodes numbered from `first`."""
    n = first + np.arange(ni * nk).reshape(ni, nk)
    a, b, c, d = n[:-1, :-1], n[1:, :-1], n[1:, 1:], n[:-1, 1:]
    return np.stack((a, b, c, a, c, d), axis=-1).ravel().astype(np.uint32)


def average(q, dm):
    return float((q * dm).sum() / dm.sum())


class View:
    """What the page draws, all of it taken at fixed indices of the grid.

    Mid-span is the j nearest it, as the nodes crowd the hub, casing and tip unevenly. The
    inlet and exit of a row are the i nearest the planes turbigen cuts, so that efficiency
    is comparable with that of the sweep.
    """

    def __init__(self, config, machine, grid):
        self.config, self.machine, self.grid = config, machine, grid
        planes = [np.mean(np.asarray(xr)[..., 0]) for xr in machine.cut_planes(config.cuts.offset)]
        self.rows = []
        for n, (block, edges) in enumerate(zip(grid, cuts.blade_edges(grid))):
            r = np.asarray(block.r)
            spf = (r - r[:, :1]) / (r[:, -1:] - r[:, :1])
            j = int(abs(spf.mean(axis=(0, 2)) - 0.5).argmin())
            x = np.asarray(block.x).mean(axis=(1, 2))
            i1, i2 = (int(abs(x - planes[2 * n + m]).argmin()) for m in (0, 1))
            self.rows.append((block, j, i1, i2, edges, self._area(block, i2), self._area(block, i1)))

    @staticmethod
    def _area(block, i):
        """Area of each cell of a plane at one x, from its diagonals."""
        r, t = np.asarray(block.r[i], float), np.asarray(block.t[i], float)
        y, z = r * np.cos(t - t.mean()), r * np.sin(t - t.mean())
        y1, z1 = y[1:, 1:] - y[:-1, :-1], z[1:, 1:] - z[:-1, :-1]
        y2, z2 = y[:-1, 1:] - y[1:, :-1], z[:-1, 1:] - z[1:, :-1]
        return (0.5 * np.abs(y1 * z2 - y2 * z1)).astype(np.float32)

    def mesh(self):
        """Nodes, triangles, and for each row where they start, how many, and blades."""
        xy, tri, draws, n, m, exits, distances = [], [], [], 0, 0, [], []
        for block, j, _, i2, (ile, ite), *_ in self.rows:
            Nb = int(block.Nb)
            x, r, t = (np.asarray(q[:, j]) for q in (block.x, block.r, block.t))
            xy.append(np.stack((x, r.mean() * t), axis=-1).reshape(-1, 2))
            tri.append(triangles(*x.shape, n))
            draws += [m, tri[-1].size, 2 * np.pi * float(r.mean()) / Nb]
            n, m = n + x.size, m + tri[-1].size
            r, t = np.asarray(block.r[i2]), np.asarray(block.t[i2])
            exits.append(
                {
                    "xy": np.stack((t, r), axis=-1).ravel().astype("f4"),
                    "tri": triangles(*r.shape),
                    "draws": np.array([0, 6 * (r.shape[0] - 1) * (r.shape[1] - 1), 2 * np.pi / Nb]),
                }
            )
            # Distance along each side of the blade, as a fraction of that side's own
            sides = []
            for k in (0, -1):
                x, r, t = (np.asarray(q[ile : ite + 1, j, k], float) for q in (block.x, block.r, block.t))
                step = np.sqrt(np.diff(x) ** 2 + np.diff(r) ** 2 + (0.5 * (r[1:] + r[:-1]) * np.diff(t)) ** 2)
                s = np.concatenate(([0.0], np.cumsum(step)))
                sides.append(s / s[-1])
            distances.append(np.concatenate((sides[0], sides[1][::-1])).astype("f4"))
        mid = {
            "xy": np.concatenate(xy).ravel().astype("f4"),
            "tri": np.concatenate(tri),
            "draws": np.array(draws, float),
        }
        return {"mid": mid, "exits": exits, "distances": distances}

    @staticmethod
    def _flow(block, at):
        """Density, energy, axial velocity, square of relative speed and of blade speed."""
        U, r = np.asarray(block.conserved_nd[at]), np.asarray(block.r[at])
        rho, rhoVx, rhoVr, rhorVt, rhoe = np.moveaxis(U, -1, 0)
        Vx, Vr, Vt = rhoVx / rho, rhoVr / rho, rhorVt / rho / (r / block.L_ref)
        u = rhoe / rho - 0.5 * (Vx**2 + Vr**2 + Vt**2)
        blade = float(np.mean(block.Omega)) * r / block.fluid.V_ref
        return rho, u, Vx, Vx**2 + Vr**2 + (Vt - blade) ** 2, blade**2

    def values(self, with_eta):
        Ma_rel, loss, Ma_is, mean = [], [], [], []
        for block, j, i1, i2, (ile, ite), A2, A1 in self.rows:
            fluid = block.fluid
            rho, u, Vx, V2, U2 = self._flow(block, np.s_[:, j])
            Ma_rel.append((np.sqrt(V2) / fluid.get_a(rho, u)).ravel())

            # Isentropic from the mean rothalpy and entropy of the row's inlet at mid-span
            t = np.asarray(block.t[i1, j])
            dm = 0.5 * ((rho * Vx)[i1, 1:] + (rho * Vx)[i1, :-1]) * np.diff(t)
            I = fluid.get_h(rho[i1], u[i1]) + 0.5 * (V2[i1] - U2[i1])
            s = fluid.get_s(rho[i1], u[i1])
            I, s = (average(0.5 * (q[1:] + q[:-1]), dm) for q in (I, s))
            wall = [np.concatenate((q[ile : ite + 1, 0], q[ile : ite + 1, -1][::-1])) for q in (rho, u, U2)]
            P = fluid.get_P(*wall[:2])
            rho, u = fluid.set_P_s(P, np.full_like(P, s))
            V2_is = 2.0 * (I - fluid.get_h(rho, u)) + wall[2]
            Ma_is.append(np.sqrt(np.maximum(V2_is, 0.0)) / fluid.get_a(rho, u))

            # T2 (s - s1) / (V2^2 / 2), with averages by mass over whole planes
            def cells(q):
                return 0.25 * (q[1:, 1:] + q[1:, :-1] + q[:-1, 1:] + q[:-1, :-1])

            rho, u, Vx, _, _ = self._flow(block, i1)
            s1 = average(cells(fluid.get_s(rho, u)), cells(rho * Vx) * A1)
            rho, u, Vx, V2, _ = self._flow(block, i2)
            dm, s = cells(rho * Vx) * A2, fluid.get_s(rho, u)
            scale = average(cells(fluid.get_T(rho, u)), dm) / (0.5 * average(cells(V2), dm))
            loss.append((scale * (s - s1)).ravel())
            mean.append(scale * (average(cells(s), dm) - s1))
        eta = self.efficiency() if with_eta else np.nan
        return np.concatenate([*Ma_rel, *loss, *Ma_is, mean, [eta]]).astype("f4")

    def efficiency(self):
        """Total to total efficiency [%], of the flow mixed out at the ends of each row."""
        try:
            faces = [cuts._bare(b[i]) for b, _, i1, i2, *_ in self.rows for i in (i1, i2)]
            mixed, _ = mixout.mean_line(faces, cuts.shaft_speeds(self.grid), self.machine)
            return 100.0 * float(self.config.mean_line.backward(mixed)["eta_tt"])
        except Exception:  # A flow on its way from a guess can have no mean to take
            return float("nan")
