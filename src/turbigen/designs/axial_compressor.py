r"""An axial compressor stage: a rotor row followed by a stator row.

The stage repeats, so the flow leaves at the angle it entered, and its mean
radius is constant. Diffusion limits what a compressor blade can do, so the
diffusion of the rotor is asked for, as its de Haller number

.. math::

    \mathit{DH} = V_2^\mathrm{rel} / V_1^\mathrm{rel} \,,

and the stage loading :math:`\psi = \Delta h_0 / U^2` is an outcome. De Haller's
limit is about 0.7, below which the endwall boundary layers separate.

With the flow coefficient :math:`\phi_1` and the reaction :math:`\Lambda`, that
fixes both velocity triangles as fractions of blade speed, whatever the fluid.
At constant radius the static enthalpy rise of the rotor is the fall of its
relative kinetic energy, so

.. math::

    \Lambda = \frac{\tfrac{1}{2}(1 - \mathit{DH}^2)\,(V_1^\mathrm{rel})^2}
    {\Delta h_0 - \tfrac{1}{2}(V_3^2 - V_1^2)} \,,

which with constant axial velocity is solved by

.. math::

    \psi = 2\left[k\Lambda - \sqrt{k^2\Lambda^2 - \phi_1^2 - \Lambda^2}\right],
    \quad k = \frac{1 + \mathit{DH}^2}{1 - \mathit{DH}^2} \,.

At a reaction of a half the stator's de Haller number is the rotor's. Below that
the stator has the more diffusion to do, so :meth:`AxialCompressor.backward`
reports its own. A reaction of :math:`1 - \psi/2` has an axial inlet.

These are numbers on the mean line. Away from it the diffusion depends on how the
swirl varies up the span, and the hub of one row or the other is usually worse.

The inlet relative Mach number then sets the blade speed, and mass flow with the
inlet hub-to-tip ratio the radius.
"""

from typing import ClassVar

import ember.set_iterative
import numpy as np

from turbigen.design import DesignError, MeanLineDesign


class AxialCompressor(MeanLineDesign):
    """An axial compressor stage."""

    type: ClassVar[str] = "axial_compressor"
    n_row: ClassVar[int] = 2

    phi1: float
    """Flow coefficient at rotor inlet, axial velocity over blade speed [--]."""

    DH: float
    """Rotor de Haller number, exit over inlet relative velocity [--]."""

    Lam: float
    """Stage reaction, the rotor's share of the static enthalpy rise [--]."""

    Ma1_rel: float
    """Rotor inlet relative Mach number [--]."""

    htr1: float
    """Hub-to-tip radius ratio at rotor inlet [--]."""

    mdot: float
    """Mass flow rate [kg/s]."""

    Ys: tuple[float, ...]
    """Pseudo entropy loss coefficient at each row exit [--]."""

    dzeta: float = 0.0
    """Axial velocity change through the stage, relative to stator inlet [--].

    Applied symmetrically about the stator inlet: ``Vx1 = (1 - dzeta) Vx2`` and
    ``Vx3 = (1 + dzeta) Vx2``, so positive accelerates the flow.
    """

    Po1: float = 1e5
    """Inlet stagnation pressure [Pa]."""

    To1: float = 300.0
    """Inlet stagnation temperature [K]."""

    #
    # SHARED DEFINITIONS
    #

    @staticmethod
    def entropy_rise(Ys, ao1, To1):
        """Entropy rise at each row exit from the pseudo loss coefficients.

        The inverse of :meth:`loss_coefficient`.
        """
        return np.asarray(Ys, dtype=float) * (0.5 * ao1**2) / To1

    def loss_coefficient(self, ml):
        """Pseudo entropy loss coefficient at each row exit.

        Non-dimensionalised on inlet stagnation conditions. The inverse of
        :meth:`entropy_rise`.
        """
        inlet = ml.inlet
        # ml[1] is the outlet station of every row
        return (ml[1].s - inlet.s) * inlet.To / (0.5 * inlet.ao**2)

    #
    # DESIGN
    #

    def velocity_triangles(self):
        """Solve for the velocities of the stage over its blade speed.

        Returns
        -------
        Vx, Vt : ndarray, shape (3,)
            Axial and absolute tangential velocity at rotor inlet, between the
            rows and at stator exit [--].

        """
        phi1, Lam = self.phi1, self.Lam
        phi2 = phi1 / (1.0 - self.dzeta)
        phi3 = phi2 * (1.0 + self.dzeta)
        DH2 = self.DH**2
        # Kinetic energy the stage adds, over that at its inlet; a repeating
        # stage has the same flow angle at both
        dK = (phi3 / phi1) ** 2 - 1.0

        # Everything is a polynomial in the relative swirl at rotor inlet,
        # w = 1 - Vt1 / U. First the loading, from the definition of reaction
        w = np.polynomial.Polynomial([0.0, 1.0])
        psi = 0.5 * (1.0 - DH2) / Lam * (phi1**2 + w**2) + 0.5 * dK * (
            phi1**2 + (1.0 - w) ** 2
        )
        # then the de Haller number, the rotor turning w to w - psi
        roots = ((w - psi) ** 2 + phi2**2 - DH2 * (phi1**2 + w**2)).roots()

        w = roots[np.abs(roots.imag) < 1e-9].real
        w = w[(w > 0.0) & (psi(w) > 0.0)]
        if not w.size:
            raise DesignError(
                f"Mean-line type {self.type!r}: no velocity triangles have a rotor "
                f"de Haller number DH={self.DH} at phi1={phi1} and Lam={Lam}. Lower "
                "phi1, or raise Lam or DH."
            )
        # Of the two, the one reached by loading the rotor up from nothing. The
        # other turns the relative flow far past axial
        w = w[np.argmin(psi(w))]

        Vt1 = 1.0 - w
        return (
            np.array([phi1, phi2, phi3]),
            np.array([Vt1, Vt1 + psi(w), Vt1 * phi3 / phi1]),
        )

    def forward(self, fluid):
        self._check_bounds()
        Vx, Vt = self.velocity_triangles()

        ml = self.allocate(fluid)
        inlet, flat = ml.inlet, ml.flat

        # Inlet stagnation state, on a scratch station
        stag = inlet.empty()
        stag.set_P_T(self.Po1, self.To1)
        ho1, s1, ao1 = stag.h, stag.s, stag.a

        # The triangles give the absolute Mach number from the relative, and so
        # the inlet state. On a placeholder radius, the true one needing the
        # density this finds
        V1, V1_rel = np.hypot(Vx[0], Vt[0]), np.hypot(Vx[0], 1.0 - Vt[0])
        Ma1 = self.Ma1_rel * V1 / V1_rel
        Alpha1 = np.degrees(np.arctan2(Vt[0], Vx[0]))
        ml.set_r(1.0)
        ember.set_iterative.set_ho_s_Ma_Alpha_Beta(inlet, ho1, s1, Ma1, Alpha1, 0.0)
        U = float(np.squeeze(inlet.V)) / V1

        # Streamwise: rotor inlet, rotor exit, stator inlet, stator exit
        station = [0, 1, 1, 2]
        Vx, Vt = Vx[station] * U, Vt[station] * U
        ho = ho1 + np.array([0.0, 1.0, 1.0, 1.0]) * U * (Vt[1] - Vt[0])
        ds = self.entropy_rise(self.Ys, ao1, self.To1)
        s = s1 + np.array([0.0, ds[0], ds[0], ds[1]])

        flat.set_h_s(ho - 0.5 * (Vx**2 + Vt**2), s)
        Am = self.mdot / flat.rho / Vx

        # Mass flow sets the area, hub-to-tip ratio the radius
        htr2 = self.htr1**2
        r = np.sqrt(Am[0] / 2.0 / np.pi * (1.0 + htr2) / (1.0 - htr2))
        ml.set_r(r)
        flat.set_Vx(Vx)
        flat.set_Vr(0.0)
        flat.set_Vt(Vt)
        flat.set_Am(Am)

        # Rotor turns, stator is stationary
        ml.set_Omega([U / r, 0.0])
        return ml

    def _check_bounds(self):
        """Refuse variables that leave no physical design."""
        problems = []
        if not self.phi1 > 0.0:
            problems.append(f"phi1={self.phi1} must be positive")
        if not 0.0 < self.DH < 1.0:
            problems.append(f"DH={self.DH} must lie strictly between 0 and 1")
        if not 0.0 < self.Lam < 1.0:
            problems.append(f"Lam={self.Lam} must lie strictly between 0 and 1")
        if not self.Ma1_rel > 0.0:
            problems.append(f"Ma1_rel={self.Ma1_rel} must be positive")
        if not 0.0 < self.htr1 < 1.0:
            problems.append(f"htr1={self.htr1} must lie strictly between 0 and 1")
        if not self.mdot > 0.0:
            problems.append(f"mdot={self.mdot} must be positive")
        if not abs(self.dzeta) < 1.0:
            problems.append(f"dzeta={self.dzeta} must lie strictly between -1 and 1")
        if len(self.Ys) != 2:
            problems.append(f"Ys={self.Ys} must have one value for each row")
        if problems:
            raise DesignError(
                f"Mean-line type {self.type!r}: " + "; ".join(problems) + "."
            )

    def backward(self, ml):
        flat = ml.flat
        h, Vx, V_rel = flat.h, flat.Vx, flat.V_rel
        U = flat.U[0]
        return {
            # Design variables
            "phi1": Vx[0] / U,
            "DH": V_rel[1] / V_rel[0],
            "Lam": (h[1] - h[0]) / (h[3] - h[0]),
            "Ma1_rel": flat.Ma_rel[0],
            "htr1": ml.inlet.htr,
            "mdot": ml.inlet.mdot,
            "Ys": self.loss_coefficient(ml),
            # The mean of its two halves, should they differ
            "dzeta": 0.5 * (Vx[3] - Vx[0]) / Vx[1],
            "Po1": ml.inlet.Po,
            "To1": ml.inlet.To,
            # Diagnostics
            "psi": (ml.outlet.ho - ml.inlet.ho) / U**2,
            "DH_stator": V_rel[3] / V_rel[2],
            "Alpha1": ml.inlet.Alpha,
            "Alpha1_rel": flat.Alpha_rel[0],
            "Alpha2_rel": flat.Alpha_rel[1],
            "Alpha2": flat.Alpha[2],
            "Alpha3": ml.outlet.Alpha,
            "Ma1": flat.Ma[0],
            "Ma2": flat.Ma[2],
            "PR_tt": ml.outlet.Po / ml.inlet.Po,
            "PR_ts": ml.outlet.P / ml.inlet.Po,
            "eta_tt": ml.eta_tt,
            "eta_ts": ml.eta_ts,
            "r_rms": ml.inlet.r,
            "htr3": ml.outlet.htr,
            "Omega": ml.inlet.Omega,
        }
