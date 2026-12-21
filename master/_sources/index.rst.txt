.. The page's title, for the tab, the links to it and the search, hidden here
   under the logo that says it already.

.. rst-class:: front-title

turbigen
========


.. image:: turbigen-logo.svg
   :width: 30%
   :align: center
   :class: front-logo only-light

.. image:: turbigen-logo-dark.svg
   :width: 30%
   :align: center
   :class: front-logo only-dark


:program:`turbigen` is a general turbomachinery design system developed by `Dr. James Brind <https://jamesbrind.uk/>`_ of the `Whittle Laboratory <https://whittle.eng.cam.ac.uk/>`_, University of Cambridge.

Publications using :program:`turbigen`:

- Brind, J., "Data-driven radial compressor design space mapping". *J. Turbomach.* :cite:`Brind2024`.

- Torres-Gomez, A., Brind, J., and Pullan, G. "Cryogenic Radial Turbine Design for High-Efficiency Hydrogen Liquefaction Plants". *ASME Turbo Expo 2025* :cite:`TorresGomez2025`.


The documentation is in four parts:

* :doc:`getting_started`: a tutorial that designs a fan from scratch, and six
  worked examples with their results.
* :doc:`user_manual`: every key of the input file, and every command.
* :doc:`methods`: how each stage of a design is made, from the working fluid
  and the mean line to the annulus and the blades, with the classes behind
  them, and how to write a mean line of your own.
* :doc:`about`: the changes in each version, references and the licence.

.. One section to each entry of the top bar; their pages are listed in the
   sidebar of each section.

.. toctree::
   :hidden:

   getting_started
   user_manual
   methods
   about
