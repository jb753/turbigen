"""The whole config file, as one object.

A config is a tree of :class:`~turbigen.node.Node` values, so loading a file
is one recursive call and writing it back is its mirror image. It is frozen and
holds no results: designing returns a mean line rather than storing one, so a
config never accumulates state from a run.
"""

import dataclasses
from collections.abc import Mapping
from pathlib import Path

import ember.yaml_util

from turbigen._run import include, plugins
from turbigen.annulus import AnnulusDesign
from turbigen._run.batch import Batch
from turbigen.bconds import InletProfile, OperatingPoint
from turbigen.blade import BladeDesign
from turbigen._run.chic import Chic
from turbigen._solution.cuts import CutSpec
from turbigen._run.database import Database
from turbigen.design import MeanLineDesign
from turbigen.fluid import Fluid
from turbigen.iterate import Iteration
from turbigen.job import Job
from turbigen.machine import Machine
from turbigen.mesh import Mesher
from turbigen.node import FrozenDict, Node
from turbigen.post import Post
from turbigen.solver import Solver
from turbigen.spanwise import SpanwiseDesign, VortexExpon


def _as_notes(notes):
    """Return `notes`, a dict of strings, or raise naming what is not.

    Strings only, names and text alike, and nothing converted: by the time a
    value gets here YAML has already read ``yes`` as True, ``0123`` as 83 and
    ``1.10`` as 1.1, and writing those back as text would record something
    other than what was typed.
    """
    if not isinstance(notes, Mapping):
        raise ValueError(
            f"notes must be a mapping of names to text, got {notes!r} "
            f"({type(notes).__name__})."
        )

    for key, value in notes.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError(
                f"notes.{key} must be named and given as text, got {key!r}: "
                f"{value!r}. Quote it, as in -s \"notes.build='0123'\", for YAML "
                "otherwise reads a number or a yes as something else."
            )
    return FrozenDict(notes)


class Config(Node):
    """A complete turbigen case."""

    notes: dict = dataclasses.field(default_factory=FrozenDict)
    """Free text about this case: ``{name: text}``.

    Not used by :program:`turbigen`, but carried into every config it writes,
    where a YAML comment would be lost. Names and text must both be strings, so
    quote a value YAML would read as a number or a boolean.
    """

    fluid: Fluid
    """Working fluid and its equation of state."""

    mean_line: MeanLineDesign
    """Mean-line design."""

    annulus: AnnulusDesign | None = None
    """Annulus design. Omit it to design the mean line alone."""

    blades: tuple[BladeDesign, ...] = ()
    """Blade designs, one per row. Omit them to design the annulus alone."""

    spanwise: SpanwiseDesign = VortexExpon()
    """How the flow the blades are designed against varies from hub to
    casing. A free vortex if omitted."""

    mesh: Mesher | None = None
    """Mesh generation. Only needed by the commands that make a grid."""

    solver: Solver | None = None
    """Flow solver. Only needed by the commands that solve."""

    operating_point: OperatingPoint | None = None
    """Where to run the machine, as a departure from its design point. Changes
    the boundary conditions but not the geometry."""

    inlet_profile: InletProfile | None = None
    """What feeds the machine, if not a uniform flow. Applies at every point of
    a characteristic."""

    restart: str | None = None
    """Flow field to start the march from, a ``restart.npz`` written by a
    previous run, instead of the meridional guess.

    A path relative to the file that names it, or to the working directory when
    set on the command line with ``-s restart=PATH``. Use ``-s restart=null``
    to start from the guess. A missing file is an error.

    Starts only the first march of ``iterate`` and ``chic``: each later one
    starts from the one before. Either of them, if throttled, also takes its
    starting ``DP_adjust`` from the ``output.yaml`` beside the field. In a
    config :program:`turbigen` wrote, this records what the run started from.
    ``report`` ignores it.
    """

    iterate: Iteration = Iteration()
    """How to correct the design from its CFD. The errors it names are measured
    by every run that solves."""

    database: Database | None = None
    """Finished runs to start the iterators from, instead of from the values in
    this file."""

    chic: Chic | None = None
    """How to sweep a characteristic to its stability limit."""

    batch: Batch | None = None
    """Design variables to vary, for covering a space with runs. Left out of
    the configs a batch writes."""

    cuts: CutSpec = CutSpec()
    """Where the solved grid is cut, once, for the mix-out, the iterators and
    the report to read."""

    post_process: tuple[Post, ...] = ()
    """Plots to add to the standard ones, or to tune them.

    Every report draws ``annulus``, ``sections``, ``thickness``, ``camber``,
    ``convergence`` and ``surface``, each only if it has what it needs. An entry
    here of one of those types replaces the standard plot; any other is drawn
    after them."""

    job: Job | None = None
    """Where to execute, when ``--queue`` asks for it."""

    def __post_init__(self):
        object.__setattr__(self, "notes", _as_notes(self.notes))

        # Checked against the blades, and its defaults written out, as soon as
        # it is read: the knots are the blade sections, so only here are both
        # in hand
        if self.blades:
            n_sections = [len(blade.sections) for blade in self.blades]
            object.__setattr__(self, "spanwise", self.spanwise.filled(n_sections))
        self.iterate.validate(self)

    @classmethod
    def from_file(cls, path):
        """Read a config from a YAML file.

        User-defined designs are discovered relative to the file, since
        resolving the ``type:`` keys it contains is exactly what needs the
        registry populated. `from_dict` does no discovery: it has no path to
        anchor a search on, and a caller working from a dict is already in
        Python and can import whatever it needs.
        """
        path = Path(path)
        plugins.discover(path.parent)

        data = include.read(path)
        # A run writes its answer into the same file under `result:`. Ignore it
        # here: this returns a config. `turbigen.case.read` returns both.
        data.pop("result", None)

        return cls.from_dict(data)

    def to_file(self, path):
        """Write this config to a YAML file, defaults included."""
        path = Path(path)
        ember.yaml_util.write_yaml(include.relative(self.to_dict(), path.parent), path)

    def design(self) -> Machine:
        """Return the machine this config describes.

        Every configured stage runs. There is no stop point to pass: the depth
        of a design is set by what the config contains, so a config with no
        annulus designs only a mean line.

        This is the only verb that lives here, because it is the only one that
        is a property of the config alone. Anything combining a config with a
        result -- meshing a machine, running a grid -- is a function of both,
        and `config.mesh.mesh(machine)` already says it without a second
        spelling on `Config`.
        """
        mean_line = self.mean_line.design(self.fluid.eos())

        annulus = None
        if self.annulus is not None:
            annulus = self.annulus.design(mean_line)

        rows = ()
        if self.blades:
            if annulus is None:
                raise ValueError("Blades need an annulus to sit in.")
            if len(self.blades) != mean_line.n_row:
                raise ValueError(
                    f"Expected one blade per row, but got {len(self.blades)} "
                    f"blades for {mean_line.n_row} rows."
                )
            rows = tuple(
                blade.design(
                    mean_line[:, i_row],
                    annulus.extract_row(i_row),
                    self.spanwise,
                    i_row,
                )
                for i_row, blade in enumerate(self.blades)
            )

        machine = Machine(
            mean_line=mean_line, annulus=annulus, rows=rows, spanwise=self.spanwise
        )
        # Rows swept so far into a gap that no cut fits between them fail here,
        # not when the solution is first reduced
        if rows:
            machine.check_cuts(self.cuts.offset)
        self.iterate.check(machine)
        return machine
