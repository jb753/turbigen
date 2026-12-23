.. _config:

Input file format
=================

Top-level keys
^^^^^^^^^^^^^^

Every :program:`turbigen` command takes an input YAML file describing a
turbomachine. The file holds one top-level key for each phase of the design
pipeline. Only ``fluid:`` and ``mean_line:`` are required; every other key is
optional and :program:`turbigen` will simply halt if it does not have the data
to proceed any further. Every key and subkey is described in full in the
:ref:`config-reference` below. The following table lists which key is read by
which command.

.. list-table::
   :header-rows: 1
   :widths: 25 75
   :class: config-keys

   * - Key
     - Read by
   * - :ref:`fluid: <config-fluid>`, :ref:`mean_line: <config-mean_line>`,
       :ref:`annulus: <config-annulus>`, :ref:`blades: <config-blades>`,
       :ref:`spanwise: <config-spanwise>`
     - every command, listed in :ref:`usage`
   * - :ref:`mesh: <config-mesh>`, :ref:`solver: <config-solver>`,
       :ref:`operating_point: <config-operating_point>`,
       :ref:`inlet_profile: <config-inlet_profile>`, ``restart:``
     - commands that run CFD: :ref:`run <usage-run>`,
       :ref:`iterate <usage-iterate>` and :ref:`chic <usage-chic>`
   * - :ref:`iterate: <config-iterate>`, :ref:`database: <config-database>`
     - iterative geometry updates in :ref:`iterate <usage-iterate>`, and in
       :ref:`chic <usage-chic>`, which settles the design before its sweep
   * - :ref:`chic: <config-chic>`
     - running a characteristic in :ref:`chic <usage-chic>`
   * - :ref:`batch: <config-batch>`
     - configuration sweeping in :ref:`batch <usage-batch>`
   * - :ref:`cuts: <config-cuts>`, :ref:`post_process: <config-post_process>`
     - all commands excluding :ref:`design <usage-design>` and
       :ref:`batch <usage-batch>`
   * - :ref:`job: <config-job>`
     - :ref:`run <usage-run>`, :ref:`iterate <usage-iterate>`,
       :ref:`chic <usage-chic>` and :ref:`batch <usage-batch>`, when given
       ``--queue``

A key of the file is written with the trailing colon it carries there; a
command typed at the shell is not. That tells apart the three names that are
both, so ``iterate:`` is what the file holds and :ref:`iterate <usage-iterate>`
is what runs it.

Three more top-level keys are not phases of the design: ``include:``,
described below; ``notes:``, a mapping of free text read by nothing and
carried into every config :program:`turbigen` writes, for recording where a
case came from where a YAML comment would be lost; and ``result:``, which a
finished run writes. Under ``result:`` sit what ran it under ``run:`` --- the
turbigen and ember versions as installed, the host, and the start, finish and
elapsed wall time --- the mixed-out mean line the CFD achieved, the entropy
rise the mixing-out itself introduced at each station under ``Ds_mix:``, and
the error each iterator last measured.

Duplicate keys or subkeys are refused.

The whole file is checked early before anything is designed, so a typo will
show up at the earliest opportunity.

A complete file, for a turbine cascade, is below. The :doc:`/tutorial` builds
one up a key at a time, and :doc:`/examples` has one for each kind of machine.

.. literalinclude:: ../examples/turbine_cascade.yaml
   :language: yaml

.. _config-conventions:

Conventions
^^^^^^^^^^^

These hold throughout the file, except where the description of a key says
otherwise.

Choosing a type
   Where there is more than one way to do something, the mapping has a
   ``type:`` that names one, and the other keys it takes depend on that. So
   under ``mesh:``, ``type: h`` and ``type: ohp`` each have a list of keys of
   their own.

Units
   Values are in SI units, and angles in degrees; ``dtheta:`` of a blade
   section, in radians, is the exception. Lengths of a blade section, such as
   its thickness, are fractions of its
   :ref:`reference_length: <config-blades-reference_length>`.

Rows and gaps
   Rows are listed from inlet to outlet, and are counted from zero. A list
   with an entry for each row, such as ``blades:`` or ``AR_row:``, has `n_row`
   of them. A list with an entry for each gap, such as ``AR_gap:``, has
   `n_row + 1`, because the inlet and outlet ducts count as gaps.

Angles and swirl
   Flow and blade angles are measured from the meridional direction, and are
   positive when the flow has a component in the direction of increasing
   :math:`\theta`. The rotors of the designs that come with
   :program:`turbigen` turn in that direction. The flow relative to a
   compressor rotor therefore has a negative angle, and a positive
   ``dchi_TE:`` there makes the rotor turn the flow further.

Position across the span
   ``spf:`` is a span fraction, 0 at the hub and 1 at the casing.

Position through the machine
   There are two ways of counting. A ``station:`` is an integer that counts the
   inlet and outlet of each row from zero: 0 and 1 for the first row, 2 and 3
   for the second. The meridional coordinate ``m`` is zero at the inlet of the
   whole machine, so is 1 at the leading edge of the first row and 2 at its
   trailing edge; see :ref:`annulus-coordinate`.

File names
   The files named by ``include:`` and ``restart:`` are found relative to the
   file that names them, not to the directory the command is run from; a
   ``restart:`` given on the command line is relative to that directory. The
   ``path:`` of ``database:`` is relative to the directory the run writes in:
   that of the config file, or `DIR` with `-o DIR`.


Includes
^^^^^^^^

A top-level ``include:`` names other files whose keys are merged underneath
this one's, so a site's ``job:`` settings or a standard ``solver:`` can be
written once and shared across many cases:

.. code-block:: yaml

   include:
     - common.yaml

   solver:
     n_step: 2000

The merging rules are: later beats earlier, the including file beats everything
it includes, and mappings merge exactly one level deep. So the ``solver:`` above
keeps everything `common.yaml` set and changes ``n_step:`` alone. Lists replace
whole, since merging ``blades:`` by index is never the row you meant.

Because file names are relative to the file that names them, a case directory
and its fragments can be copied anywhere together. Two files in one
``include:`` list that both set the same top-level key is an error.

Overriding values from the command line
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Any value in the file can be replaced from the command line with `-s`, which is
repeatable:

.. code-block:: console

   $ turbigen design case.yaml -s mean_line.psi=1.8
   $ turbigen design case.yaml -s mean_line.Ys=0.03 -s blades[0].count.Co=0.8

The value after the `=` is read as YAML, so lists and mappings work as well as
numbers. Keys are joined with dots, and entries in a list are indexed with
brackets --- `blades[0].sections[1].dchi_TE` --- or with a bare number between
dots, `blades.0.sections.1.dchi_TE`, if that is easier to quote in a shell. A
path names a key without giving it a value, so it carries no colon.

.. _config-reference:

Schema reference
^^^^^^^^^^^^^^^^

What follows is generated from the code that reads the file, so it lists every
key and what it may be written with. A key with a default may be left out, and
takes that default; a key with no default has to be written. A key that is a
link holds further keys of its own, listed in the section it points to.

Designs of your own, found in a `turbigen_plugins` directory, do not appear
here: this is what :program:`turbigen` ships with.

.. turbigen-config::
