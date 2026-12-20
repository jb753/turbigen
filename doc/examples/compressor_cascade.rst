Compressor cascade
==================

A stator of a repeating axial compressor stage on a thin annulus, with
parallel inviscid endwalls, so that it behaves as a linear cascade. The blade
count comes from the Lieblein diffusion factor on the true chord; the
deviation iterator recambers the trailing edge onto the design exit angle and
the mean-line iterator matches the loss to the solution. Meshed by the OH
passage mesher, its trailing edge round.

`Results in the run browser <../runs/index.html#run/compressor_cascade>`__: its design
variables, flow, convergence, mesh and log.

.. literalinclude:: ../../examples/compressor_cascade.yaml
   :language: yaml
   :caption: examples/compressor_cascade.yaml
