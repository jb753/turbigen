Examples
========

Six worked examples, each a complete input file in the ``examples/``
directory of the repository, run through ``turbigen iterate`` until its design
settles on its own solution. Two are single axial rows on the ``axial_row``
mean line, a compressor and a turbine cascade; two are axial stages, a turbine
and a compressor; two are radial rotors on the ``impeller`` annulus, a
compressor and a turbine. All are at a surface Reynolds number of one million.

The turbine cascade, the axial turbine and the radial compressor are on H
meshes, the other three on OH meshes.

The results of each, its design variables, the convergence of its design loop,
its mesh and the plots of its report:

* `Compressor cascade <runs/index.html#run/compressor_cascade>`__
* `Turbine cascade <runs/index.html#run/turbine_cascade>`__
* `Axial turbine <runs/index.html#run/axial_turbine>`__
* `Axial compressor <runs/index.html#run/axial_compressor>`__
* `Radial compressor <runs/index.html#run/radial_compressor>`__
* `Radial turbine <runs/index.html#run/radial_turbine>`__

These are pages of the run browser, which ``python -m turbigen.serve`` opens on
any directory of runs.

The runs are kept in ``doc/gallery`` by ``bin/gallery_runs.py``, which runs
each example and keeps only its configs and the files the browser reads.

Compressor cascade
------------------

A stator of a repeating axial compressor stage on a thin annulus, with
parallel inviscid endwalls, so that it behaves as a linear cascade. The blade
count comes from the Lieblein diffusion factor on the true chord; the
deviation iterator recambers the trailing edge onto the design exit angle and
the mean-line iterator matches the loss to the solution. Meshed by the OH
passage mesher, its trailing edge round.
`Open in the run browser <runs/index.html#run/compressor_cascade>`__.

.. literalinclude:: ../examples/compressor_cascade.yaml
   :language: yaml
   :caption: examples/compressor_cascade.yaml

Turbine cascade
---------------

The same cascade approximation for a turbine stator, the stage loading
coefficient negative, its blade count from Zweifel's circulation coefficient.
On an H mesh, its blunt trailing edge closed by a cusp.
`Open in the run browser <runs/index.html#run/turbine_cascade>`__.

.. literalinclude:: ../examples/turbine_cascade.yaml
   :language: yaml
   :caption: examples/turbine_cascade.yaml

Axial turbine
-------------

A stator and a rotor with a mixing plane between them, three sections up the
span of each blade and a tip gap over the rotor. Its endwalls are viscous, so
unlike the cascades its loss includes secondary flow and tip leakage. On an H
mesh, its blunt trailing edges closed by cusps.
`Open in the run browser <runs/index.html#run/axial_turbine>`__.

.. literalinclude:: ../examples/axial_turbine.yaml
   :language: yaml
   :caption: examples/axial_turbine.yaml

Axial compressor
----------------

A rotor and a stator of a repeating stage, set by the rotor's de Haller number,
the limit on how far its flow may be slowed, with the stage loading an outcome.
C4 blades on circular-arc camber lines, their number from the Lieblein diffusion
factor, with a tip gap over the rotor. Meshed by the OH passage mesher, and
throttled to its design mass flow.
`Open in the run browser <runs/index.html#run/axial_compressor>`__.

.. literalinclude:: ../examples/axial_compressor.yaml
   :language: yaml
   :caption: examples/axial_compressor.yaml

Radial compressor
-----------------

A radial compressor impeller with axial inflow and a radial exit into a
vaneless diffuser, its stationary hub set under ``mesh.endwalls``. On an H
mesh, with a tip gap held uniform in metres along the chord, and throttled to
its design mass flow.
`Open in the run browser <runs/index.html#run/radial_compressor>`__.

.. literalinclude:: ../examples/radial_compressor.yaml
   :language: yaml
   :caption: examples/radial_compressor.yaml

Radial turbine
--------------

A radial-inflow turbine rotor alone, the swirl a nozzle would give set by the
inlet boundary condition, exhausting axially. Its blade is radial-fibred, its
metal angle zero at the inlet, and the hub of the vaneless space ahead of it
stands still. Meshed by the OH passage mesher, with a gridded tip gap.
`Open in the run browser <runs/index.html#run/radial_turbine>`__.

.. literalinclude:: ../examples/radial_turbine.yaml
   :language: yaml
   :caption: examples/radial_turbine.yaml
