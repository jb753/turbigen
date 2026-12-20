Examples
========

Six worked examples, each a complete input file in the ``examples/``
directory of the repository, run through ``turbigen iterate`` until its design
settles on its own solution. All are at a surface Reynolds number of one
million. Each page has the input file and the results.

.. toctree::
   :maxdepth: 1

   examples/compressor_cascade
   examples/turbine_cascade
   examples/axial_turbine
   examples/axial_compressor
   examples/radial_compressor
   examples/radial_turbine

`All six together <runs/index.html>`__ are in the run browser, which
``python -m turbigen.serve`` opens on any directory of runs.
