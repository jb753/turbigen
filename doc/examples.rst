Examples
========

Four worked examples, each a complete input file in the ``examples/``
directory of the repository, run through ``turbigen iterate`` until its design
settles on its own solution. Two are single axial rows on the ``axial_row``
mean line, a compressor and a turbine cascade; two are radial rotors on the
``impeller`` annulus, a compressor and a turbine.

Their results are shown in the run browser that ``turbigen serve`` opens on a
directory of runs, here exported into these pages: a table of the runs, and
for each its design variables, the convergence of its design loop and the
plots of its report. Open a run from the table, or from the links below.

.. raw:: html

   <iframe src="runs/index.html" class="turbigen-runs"
           title="Run browser" loading="lazy"></iframe>

The runs are kept in ``doc/gallery`` by ``bin/gallery_runs.py``, which runs
each example and keeps only its configs and the files the browser reads.

Compressor cascade
------------------

A stator of a repeating axial compressor stage on a thin annulus, with
parallel inviscid endwalls, so that it behaves as a linear cascade. The blade
count comes from the Lieblein diffusion factor on the true chord; the
deviation iterator recambers the trailing edge onto the design exit angle and
the mean-line iterator matches the loss to the solution.
`Open in the run browser <runs/index.html#run/compressor_cascade>`__.

.. literalinclude:: ../examples/compressor_cascade.yaml
   :language: yaml
   :caption: examples/compressor_cascade.yaml

Turbine cascade
---------------

The same cascade approximation for a turbine stator, the stage loading
coefficient negative, its blade count from Zweifel's circulation coefficient.
`Open in the run browser <runs/index.html#run/turbine_cascade>`__.

.. literalinclude:: ../examples/turbine_cascade.yaml
   :language: yaml
   :caption: examples/turbine_cascade.yaml

Radial compressor
-----------------

A radial compressor impeller with axial inflow and a radial exit into a
vaneless diffuser, its stationary hub set under ``mesh.endwalls``. Meshed by
the OH passage mesher with a tip gap held uniform in metres along the chord,
and throttled to its design mass flow.
`Open in the run browser <runs/index.html#run/radial_compressor>`__.

.. literalinclude:: ../examples/radial_compressor.yaml
   :language: yaml
   :caption: examples/radial_compressor.yaml

Radial turbine
--------------

A radial-inflow turbine rotor alone, the swirl a nozzle would give set by the
inlet boundary condition, exhausting axially. Its blade is radial-fibred, its
metal angle zero at the inlet, and the hub of the vaneless space ahead of it
stands still.
`Open in the run browser <runs/index.html#run/radial_turbine>`__.

.. literalinclude:: ../examples/radial_turbine.yaml
   :language: yaml
   :caption: examples/radial_turbine.yaml
