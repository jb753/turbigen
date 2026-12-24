.. _usage:

Command-line interface
======================

Four of the commands are the same pipeline stopped at different points, and
each implies the stages before it:

* `design` builds the mean line and the geometry;
* `run` meshes and solves for the flow field;
* `iterate` updates the geometry and repeats a run until the CFD-predicted flow field matches the nominal design intent;
* `chic` sweeps a geometry along its mass flow characteristic.

There are three more commands:

* `report` recreates plots from a finished run;
* `batch` writes a set of configuration files over a design space;
* `serve` browses finished runs in a web browser.

Examples
^^^^^^^^

.. code-block:: console

   # Construct a design and print to console
   $ turbigen design case.yaml

   # Construct a design and write plots to disk
   $ turbigen report case.yaml

   # The same, with one design variable changed
   $ turbigen design case.yaml -s mean_line.psi=1.8

   # Design, run CFD, and post process one case
   $ turbigen run case.yaml

   # Iterate a geometry until it matches design intent
   $ turbigen iterate case.yaml

   # Sweep a characteristic
   $ turbigen chic case.yaml

   # Write configurations over a design space
   $ turbigen batch case.yaml

   # Browse the runs under a directory
   $ turbigen serve runs

A command only asks of a configuration what its own stage needs, and says so
when it is missing: `run`, `iterate` and `chic` want a
:ref:`solver: <config-solver>` key, `chic` a :ref:`chic: <config-chic>` key as
well, and `batch` a :ref:`batch: <config-batch>` key naming the design
variables to vary. `design` and `report` need neither, which is why a
configuration describing only a mean line still has two commands that work on
it. The whole file is described in :ref:`config`.

.. _usage-files:

Output files
^^^^^^^^^^^^

The `design` command only prints to console, but all other commands write files
and require a working directory. By default, all output is written in the same
directory as the input file; with the `-o DIR` switch specified
:program:`turbigen` will create `DIR` if it does not exist, copy the input file
there, and write all output there. The commands produce the following files:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - File
     - What it is
   * - `input.yaml`
     - the configuration that was run, with includes expanded, any `-s`
       applied and every default written out, so the run can be repeated
       after a default changes. Written into the working directory by
       `-o DIR`, and beside the config by `run`, `iterate` and `chic` in place.
       The name is turbigen's: keep your own config under another, such as
       `case.yaml`. A different `input.yaml` is replaced only with `-f`
   * - `output.yaml`
     - the achieved design together with the configuration that produced it,
       which may differ from the input if `-s` or `iterate` were used
   * - `post.pdf`
     - post-processed figures
   * - `post.json.gz`
     - what each figure was drawn from, its data and the settings of the plot
       that drew it, as gzipped JSON lines, so the figures can be drawn again
       without the run
   * - `restart.npz`
     - CFD-predicted flow field, to start a new run from a converged solution
   * - `cuts.npz`
     - the solved flow on the blade and endwall surfaces, the traverse planes
       and the blade-to-blade sections, where the `cuts:` key places them;
       everything a report draws, so that it needs no grid
   * - `conv.cnv`
     - the CFD convergence history
   * - `grid.emb`
     - the whole three-dimensional grid with its flow field, gzipped. Written
       only with `--grid`, or when a run diverges or its solution cannot be
       processed
   * - `log_turbigen.txt`
     - a transcript, same as the console output

`iterate` creates `iter_NNNN` directories, `chic` creates `chic_NNNN` and
`batch` creates `batch_NNNN`, one directory per iteration, operating point or
sample. Each is a complete case directory in its own right, so can be resolved
or use as an input for a new run.

Three notes on the output files:

* `output.yaml` is refused as an input file name, to prevent results being
  overwritten.
* When `iterate` settles, the last iteration's results move to the top level
  working directory, and the earlier iterations keep only `input.yaml`,
  `output.yaml` and `conv.cnv`. If the design does not settle, nothing moves
  and every iteration is kept whole.
* `chic` settles the design first in the same way, unless it has settled
  already, so the results at the top level are the design point's. Every point
  of the sweep stays in its own `chic_NNNN`.

turbigen
^^^^^^^^

.. argparse::
   :module: turbigen._cli
   :func: _make_parser
   :prog: turbigen
   :nosubcommands:

Every command below but `serve` takes one or more configuration files, and
accepts `--set` and `--verbose`.

.. _usage-design:

design
^^^^^^

.. argparse::
   :module: turbigen._cli
   :func: _make_parser
   :prog: turbigen
   :path: design

.. _usage-report:

report
^^^^^^

.. argparse::
   :module: turbigen._cli
   :func: _make_parser
   :prog: turbigen
   :path: report

.. _usage-run:

run
^^^

.. argparse::
   :module: turbigen._cli
   :func: _make_parser
   :prog: turbigen
   :path: run

.. _usage-iterate:

iterate
^^^^^^^

.. argparse::
   :module: turbigen._cli
   :func: _make_parser
   :prog: turbigen
   :path: iterate

.. _usage-chic:

chic
^^^^

.. argparse::
   :module: turbigen._cli
   :func: _make_parser
   :prog: turbigen
   :path: chic

.. _usage-batch:

batch
^^^^^

.. argparse::
   :module: turbigen._cli
   :func: _make_parser
   :prog: turbigen
   :path: batch

.. _usage-serve:

serve
^^^^^

.. argparse::
   :module: turbigen._cli
   :func: _make_parser
   :prog: turbigen
   :path: serve
