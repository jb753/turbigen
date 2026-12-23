Axial turbine
=============

A stator and a rotor with a mixing plane between them, three sections up the
span of each blade and a tip gap over the rotor. Its endwalls are viscous, so
unlike the cascades its loss includes secondary flow and tip leakage. On an H
mesh, its blunt trailing edges closed by cusps.

The thickness, leading-edge recamber and count of each blade are iterated to a
loading distribution, a smooth rise to a chosen peak Mach number and a steady
diffusion after it, by a :class:`~turbigen.iterate.ClarkProfile` for each row.
The stage also repeats, as one in the middle of a multistage machine does: a
:class:`~turbigen.iterate.Repeat` passes the spanwise profile at its exit back
to its inlet.

Input file
----------

.. literalinclude:: ../../examples/axial_turbine.yaml
   :language: yaml
   :caption: examples/axial_turbine.yaml

.. include:: ../_generated/axial_turbine.rst
