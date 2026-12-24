"""A radial-inflow turbine rotor with a swirling radial inlet and an axial exit.

The rotor alone: the swirl a nozzle would give is set by the inlet boundary
condition, from the absolute flow angle the mean line puts at the rotor
inlet. The design variables mirror those of
:class:`~turbigen.designs.radial_compressor.RadialCompressor`, with the ends
of the rotor exchanged: the axial end, here the exit, is set by its flow
coefficient, relative Mach number and hub-to-tip ratio, and the radial end,
here the inlet, by the rotor's relative velocity ratio and the relative flow
angle there. Together with the pressure ratio, the loss, the exit swirl and
the inlet state and mass flow these fix the mean line without iteration. No
radius ratio is asked for, so none can be impossible to reach; the one
condition left is that the inlet lies outside the exit shroud.

The exit is sized first. With its swirl and flow coefficient given, the ratio
of its relative to its absolute velocity depends on angles alone, so its
relative Mach number fixes its absolute one and with it the state, the area
from the mass flow, the radii from the hub-to-tip ratio, and the shaft speed
from the flow coefficient. The inlet relative velocity is the exit's over
the velocity ratio, at the inlet relative angle, and Euler's work equation
is then a quadratic in the inlet blade speed, whose positive root sets the
inlet radius.

Pressure ratio is total-to-total from rotor inlet to rotor exit, inlet over
exit, so above one.
"""

import logging
from typing import ClassVar

import ember.set_iterative
import numpy as np

from turbigen.design import DesignError, MeanLineDesign

logger = logging.getLogger("turbigen")


class RadialTurbine(MeanLineDesign):
    """A radial-inflow turbine rotor with a swirling radial inlet and an
    axial exit."""

    type: ClassVar[str] = "radial_turbine"
    n_row: ClassVar[int] = 1

    PR_tt: float
    """Total-to-total pressure ratio across the rotor, inlet over exit [--]."""

    phi2: float
    """Exit flow coefficient, meridional velocity over blade speed at the exit
    root-mean-square radius [--]."""

    Ma2_rel: float
    """Exit relative Mach number at the root-mean-square radius [--]."""

    htr2: float
    """Exit hub-to-tip radius ratio [--]."""

    DH: float
    """Rotor relative velocity ratio, exit over inlet; above one, as the rotor
    accelerates the relative flow [--]."""

    Alpha1_rel: float
    """Rotor inlet relative yaw angle [deg]; negative for flow arriving with
    less swirl than the blade speed, the usual optimum incidence."""

    mdot: float
    """Mass flow rate [kg/s]."""

    Ys: float
    """Pseudo entropy loss coefficient across the rotor [--], see
    :meth:`loss_coefficient`."""

    Alpha2: float = 0.0
    """Rotor exit absolute yaw angle [deg]."""

    Po1: float = 1e5
    """Inlet stagnation pressure [Pa]."""

    To1: float = 300.0
    """Inlet stagnation temperature [K]."""

    #
    # SHARED DEFINITIONS
    #

    @staticmethod
    def entropy_rise(Ys, ao1, To1):
        """Entropy rise implied by a pseudo loss coefficient.

        The inverse of :meth:`loss_coefficient`.
        """
        return Ys * (0.5 * ao1**2) / To1

    def loss_coefficient(self, ml):
        """Pseudo entropy loss coefficient of a mean line.

        Non-dimensionalised on inlet stagnation conditions,
        ``Ys = (s2 - s1) * To1 / (0.5 * ao1**2)``, as for the radial
        compressor. The inverse of :meth:`entropy_rise`.
        """
        inlet = ml.inlet
        return (ml.outlet.s - inlet.s) * inlet.To / (0.5 * inlet.ao**2)

    #
    # DESIGN
    #

    def forward(self, fluid):
        self._check_bounds()

        ml = self.allocate(fluid)
        inlet, outlet = ml.inlet, ml.outlet

        # Inlet stagnation state, on a scratch station
        stag = inlet.empty()
        stag.set_P_T(self.Po1, self.To1)
        ho1, s1, ao1 = stag.h, stag.s, stag.a

        # Rotor exit stagnation state follows from pressure ratio and loss
        s2 = s1 + self.entropy_rise(self.Ys, ao1, self.To1)
        stag.set_P_s(self.Po1 / self.PR_tt, s2)
        ho2 = stag.h
        Dho = ho1 - ho2

        #
        # EXIT
        #

        # With Vt2 = Vm2 tan(Alpha2) and U2 = Vm2 / phi2, the relative and
        # absolute speeds are both multiples of Vm2, so their ratio is fixed
        # by the angles and the relative Mach number gives the absolute one
        tan2 = np.tan(np.radians(self.Alpha2))
        W2_V2 = np.sqrt(1.0 + (tan2 - 1.0 / self.phi2) ** 2) / np.sqrt(1.0 + tan2**2)
        Ma2 = self.Ma2_rel / W2_V2

        # A placeholder radius for the iterative setter, written over once the
        # area is known; the swirl it stores scales with it alike
        ml.set_r(1.0)
        ember.set_iterative.set_ho_s_Ma_Alpha_Beta(
            outlet, ho2, s2, Ma2, self.Alpha2, 0.0
        )
        Vm2 = float(np.squeeze(outlet.Vm))
        Vt2 = float(np.squeeze(outlet.Vt))

        # Mass flow sets the area, hub-to-tip ratio the radius
        Am2 = self.mdot / outlet.rho / Vm2
        r2 = np.sqrt(Am2 / 2.0 / np.pi * (1.0 + self.htr2**2) / (1.0 - self.htr2**2))
        outlet.set_r(r2)
        outlet.set_Am(Am2)

        U2 = Vm2 / self.phi2
        Omega = U2 / r2
        ml.set_Omega(Omega)

        #
        # ROTOR INLET
        #

        # Relative velocity from the velocity ratio and inlet angle
        W1 = Vm2 * np.sqrt(1.0 + (tan2 - 1.0 / self.phi2) ** 2) / self.DH
        Vm1 = W1 * np.cos(np.radians(self.Alpha1_rel))
        Vt1_rel = W1 * np.sin(np.radians(self.Alpha1_rel))

        # Euler work, ho1 - ho2 = U1 Vt1 - U2 Vt2 = U1 (Vt1_rel + U1) - U2 Vt2,
        # is a quadratic in the inlet blade speed. With positive work out plus
        # exit angular momentum the roots have opposite signs and the positive
        # one is the blade speed.
        C = Dho + U2 * Vt2
        if not C > 0.0:
            raise DesignError(
                f"Mean-line type {self.type!r}: the exit swirl Alpha2="
                f"{self.Alpha2} takes back more work than the rotor extracts, "
                "so there is no inlet blade speed. Reduce Alpha2."
            )
        U1 = 0.5 * (-Vt1_rel + np.sqrt(Vt1_rel**2 + 4.0 * C))
        r1 = U1 / Omega
        Vt1 = Vt1_rel + U1

        h1 = ho1 - 0.5 * (Vm1**2 + Vt1**2)
        if not h1 > 0.0:
            raise DesignError(
                f"Mean-line type {self.type!r}: the rotor inlet velocity leaves "
                "no static enthalpy. Lower the pressure ratio or raise DH."
            )
        inlet.set_r(r1)
        inlet.set_h_s(h1, s1)
        inlet.set_Vx(0.0)
        inlet.set_Vr(-Vm1)
        inlet.set_Vt(Vt1)
        inlet.set_Am(self.mdot / inlet.rho / Vm1)

        # The inlet must lie outside the exit shroud, or there is no radial
        # passage to turn the flow through.
        r2s = float(np.squeeze(outlet.r_cas))
        r1 = float(np.squeeze(r1))
        if not r2s < r1:
            raise DesignError(
                f"Mean-line type {self.type!r}: exit shroud radius {r2s:.4g} m "
                f"is not inside the rotor inlet radius {r1:.4g} m. Raise DH, "
                "raise phi2, lower Ma2_rel or raise the pressure ratio."
            )

        Ma1 = float(np.squeeze(inlet.Ma))
        if Ma1 >= 1.0:
            logger.warning(
                f"WARNING: the rotor inlet is supersonic, Ma1={Ma1:.3g}, which "
                "a subsonic inlet boundary condition cannot hold."
            )

        return ml

    def _check_bounds(self):
        """Refuse variables that leave no physical design."""
        problems = []
        if not self.PR_tt > 1.0:
            problems.append(f"PR_tt={self.PR_tt} must exceed 1")
        if not self.phi2 > 0.0:
            problems.append(f"phi2={self.phi2} must be positive")
        if not self.Ma2_rel > 0.0:
            problems.append(f"Ma2_rel={self.Ma2_rel} must be positive")
        if not 0.0 <= self.htr2 < 1.0:
            problems.append(f"htr2={self.htr2} must lie in [0, 1)")
        if not self.DH > 0.0:
            problems.append(f"DH={self.DH} must be positive")
        for name, value in dict(Alpha1_rel=self.Alpha1_rel, Alpha2=self.Alpha2).items():
            if not abs(value) < 90.0:
                problems.append(f"{name}={value} must lie strictly between -90 and 90")
        if not self.mdot > 0.0:
            problems.append(f"mdot={self.mdot} must be positive")
        if problems:
            raise DesignError(
                f"Mean-line type {self.type!r}: " + "; ".join(problems) + "."
            )

    def backward(self, ml):
        inlet, outlet = ml.inlet, ml.outlet
        r1, r2 = inlet.r, outlet.r
        U1 = inlet.U
        Dho = inlet.ho - outlet.ho

        # Isentropic expansion from the inlet stagnation state to the exit
        # static pressure, for the blade speed ratio
        ideal = inlet.empty()
        ideal.set_P_s(outlet.P, inlet.s)
        C0 = np.sqrt(2.0 * (inlet.ho - ideal.h))

        return {
            # Design variables
            "PR_tt": inlet.Po / outlet.Po,
            "phi2": outlet.Vm / outlet.U,
            "Ma2_rel": outlet.Ma_rel,
            "htr2": ml.htr[-1],
            "DH": outlet.V_rel / inlet.V_rel,
            "Alpha1_rel": inlet.Alpha_rel,
            "mdot": inlet.mdot,
            "Ys": self.loss_coefficient(ml),
            "Alpha2": outlet.Alpha,
            "Po1": inlet.Po,
            "To1": inlet.To,
            # Diagnostics
            "psi": Dho / U1**2,
            "Alpha1": inlet.Alpha,
            "Ma1": inlet.Ma,
            "Ma1_rel": inlet.Ma_rel,
            "Ma2": outlet.Ma,
            "Omega": inlet.Omega,
            "RR": r1 / r2,
            "r1": r1,
            "b1": inlet.span,
            "r2": r2,
            "r2h": outlet.r_hub,
            "r2s": outlet.r_cas,
            "r2s_r1": outlet.r_cas / r1,
            "span2": outlet.span,
            "PR_ts": inlet.Po / outlet.P,
            "U1_C0": U1 / C0,
            "Ma_U1": U1 / inlet.ao,
            "eta_tt": ml.eta_tt,
            "eta_ts": ml.eta_ts,
        }
