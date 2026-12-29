"""Runs of many cases, each in a numbered directory of its own.

Two of them. The design loop solves a config into ``iter_NNNN`` directories,
moving the design onto its own solution each pass, and promotes the settled
answer to the directory above when it converges. A characteristic sweep holds
a converged design's geometry and steps its operating point into
``chic_NNNN`` directories until a point will not converge.

Both are built on :func:`turbigen._run.pipeline.solve`, one call per directory, and
neither knows anything of command-line arguments: :mod:`turbigen._cli` decides
where `out_dir` is and hands it over.
"""

import dataclasses
import logging
import itertools
import re
from pathlib import Path

import ember.yaml_util

from turbigen import case, iterate
from turbigen.iterate import _loop
from turbigen._run import bconds
from turbigen._run import nozzle
from turbigen._run import batch, chic, database, include, pipeline, restart, warm_field
from turbigen._run.pipeline import (
    CUTS_NAME,
    GRID_NAME,
    HISTORY_NAME,
    OUTPUT_NAME,
    RESTART_NAME,
)

logger = logging.getLogger("turbigen")


def write_input(config, out_dir, start=None):
    """Record `config` as the input of the run about to happen in `out_dir`,
    starting from the field at `start`, or from the guess if None.

    For the verbs that solve into directories they invent: an iteration's
    config exists only in memory, having been moved there by the iterator, so
    without this the only record of what `iter_0003` solved is the config half
    of its own `output.yaml`. The CLI writes the same for a run in place.

    That matters because `output.yaml` is not a file anyone may hand back to
    us. Writing the input is what keeps every directory a run happened in
    addressable: `iter_0003/input.yaml` re-solves that iteration alone, and
    reports it against the field already beside it.

    Its `restart:` is the field this run starts from, not the one the loop was
    seeded with, so that re-solving it alone starts where it did.
    """
    field = str(Path(start).resolve()) if start is not None else None
    config = dataclasses.replace(config, restart=field)
    path = out_dir / batch.INPUT_NAME
    case.write(path, config)
    logger.debug(f"Wrote the config being solved to {path}")
    return path


def settled_design(config_path, config, quiet=False):
    """Return `config` ready to sweep and the result its design point reached,
    if the design has already converged, or None if it has to be converged
    first.

    The same two-part test `database` uses to decide whether a finished run
    counts as a sample (`database.py:236`): the march reached an answer, *and*
    the iterators it was judged by are inside their tolerances. One definition
    of "this design is finished" for the whole package rather than a second one
    here.

    Two places hold such an answer. The config's own `result:`, when it is a
    copied `output.yaml`. Or the `output.yaml` beside it, which is where a run
    leaves one --- including the settled design `-o` promotes over its copy ---
    but which answers for this config only if the field beside it is stamped as
    this design's solution, since an `iterate` run in place leaves the starting
    design's config beside the settled design's answer. The stamp also sees an
    override, which the config's own `result:` cannot: `-s mean_line.psi=1.8`
    invalidates the answer beside it.

    From `output.yaml`, the config comes back at the operating point the run
    reached, as :func:`converge_design` hands one on, so the sweep departs from
    where the field was marched to rather than from the guess.

    Logged with its reason, as `batch_verb` logs its choice, so "why did this
    iterate" and "why did this not" are both answerable from the log file;
    at debug level when `quiet`, for a caller only looking ahead.
    """
    config_path = Path(config_path)
    say = logger.debug if quiet else logger.info

    found = _stored(config_path)
    if found is None:
        found = _stored_beside(config_path, config, say)
        if found is not None:
            config = dataclasses.replace(
                config, operating_point=found[0].operating_point
            )

    result = found[1] if found is not None else None
    if result is None or not result.converged:
        say("Converging the design first: this case has no converged run.")
        return None

    if not _loop.converged(config, result):
        say(
            "Converging the design first: the stored run finished, but its "
            "design errors, or its throttle's mass flow, are outside their "
            "tolerances."
        )
        return None

    say(
        "Sweeping straight away: the stored run converged with its design "
        "errors inside their tolerances."
    )
    return config, result


def restarted_design(config, field):
    """Return `config` at the operating point the run that left `field`
    reached, and its result, for a sweep that takes that run as its datum.

    Raises
    ------
    ValueError
        If there is no field, no `output.yaml` beside it, the run did not
        converge or its design errors are outside their tolerances, or the
        field is stamped for another design.
    """
    if field is None:
        raise ValueError(
            "chic.solve_datum is off, so restart: must name a converged design "
            "point's field to sweep from, and it names none."
        )
    field = Path(field)
    output = field.parent / OUTPUT_NAME
    found = _stored(output)
    if found is None:
        raise ValueError(
            f"chic.solve_datum is off, but there is no result in {output} to take as "
            "the datum."
        )
    stored, result = found
    datum = dataclasses.replace(config, operating_point=stored.operating_point)
    if restart.read_stamp(field) != restart.design_stamp(_loop.resolve(datum)):
        raise ValueError(
            f"chic.solve_datum is off, but the field {field} is stamped for another "
            "design, so it is not this design's datum."
        )
    if not result.converged or not _loop.converged(config, result):
        raise ValueError(
            f"chic.solve_datum is off, but the run in {output} did not converge, or "
            "its design errors, or its throttle's mass flow, are outside their "
            "tolerances."
        )
    logger.info(f"Sweeping straight away from the datum in {output}.")
    return datum, result


def _stored(path):
    """Return the config and result of the case file at `path`, or None if it
    holds no result or cannot be read."""
    try:
        stored, result = case.read(path, design=False)
    except Exception as err:
        logger.debug(f"No usable result in {path}: {err}")
        return None

    return None if result is None else (stored, result)


def _stored_beside(config_path, config, say):
    """Return the config and result of the `output.yaml` beside `config_path`,
    or None unless the field beside it is stamped as `config`'s solution."""
    output = config_path.parent / OUTPUT_NAME
    field = config_path.parent / RESTART_NAME
    if output.resolve() == config_path.resolve() or not field.is_file():
        return None

    if restart.read_stamp(field) != restart.design_stamp(_loop.resolve(config)):
        say(
            f"The answer in {output} is not this design's, its field being "
            "stamped for another, so it does not count as settled."
        )
        return None

    return _stored(output)


@dataclasses.dataclass
class _Chain:
    """Solve one iteration per call, chaining the field and keeping the record.

    What `iterate.converge` calls, satisfying the ``(config, i_iter, full)`` contract
    it asks for while carrying the two things that have to survive between
    calls. A closure did this and carried `previous` by `nonlocal`; a second
    piece of hidden state in a nested function is where that stops being
    reasonable.

    **It owns the trajectory because it is the only thing that sees it.**
    `converge` holds a history of its own for the Jacobian and cannot reach
    the report, which is drawn inside `solve`; this sits between the two, so
    the record can go down to the report without `converge` learning anything
    about directories. That is why nothing was added to `Result` and nothing
    was read back off disk.

    The machine, the cuts and the march history are dropped from what is kept. A
    stripped `Result` is a few hundred numbers, where the blades of a machine keep
    tens of megabytes of the sections they were meshed at, and so the difference
    between keeping every pass and keeping none.
    """

    out_dir: Path
    """Where the numbered iteration directories go."""

    previous: Path | None = None
    """The field the next call starts from, advanced as each one finishes."""

    warm: object | None = None
    """A :class:`turbigen._run.warm_field.Seed` for the first solve, when there is a
    database neighbour to start from. Used only while `previous` is None."""

    trajectory: list = dataclasses.field(default_factory=list)
    """Every ``(config, result)`` pair so far, oldest first."""

    DP_adjust: float | None = None
    """Where a throttled exit starts the next call, advanced as each one
    settles; None for where the config it is handed says."""

    meshed: Path | None = None
    """The config of the last iteration whose grid was generated, which
    `iterate.warp_mesh` has the next ones warped from; None before the first."""

    keep_grid: bool = False
    """Write every iteration's whole grid, as ``--grid`` asks; only the settled
    one's survives the prune."""

    report: bool = True
    """Draw each iteration's report; False, as ``--no-report`` asks, saves only
    what it would plot."""

    def __call__(self, config_now, i_iter, full=False):
        iter_dir = self.out_dir / f"iter_{i_iter:04d}"
        iter_dir.mkdir(parents=True, exist_ok=True)
        iterate.logger.info(f"Iteration {i_iter} in {iter_dir}")

        # The field is chained below, and a field keeps nothing of the pressure
        # that passed its flow, so that is chained here. Before `write_input`,
        # so that re-solving this iteration alone starts where it did.
        if self.DP_adjust is not None:
            config_now = dataclasses.replace(
                config_now,
                operating_point=dataclasses.replace(
                    config_now.operating_point, DP_adjust=self.DP_adjust
                ),
            )

        # From the last grid generated, not the last warped, so that every one is
        # a single step from a good one. The first takes whatever the config says.
        warping = config_now.iterate.warp_mesh and config_now.mesh is not None
        if warping and self.meshed is not None:
            config_now = _warped_from(config_now, self.meshed)

        # Where this iteration's knobs stood, which the next one moves: the
        # sequence is reproducible from the datum, but no single member of it
        # is.
        input_path = write_input(config_now, iter_dir, self.previous)

        # Chained: each iteration starts from the field the last one reached,
        # which is most of the saving. Index-space interpolation covers the
        # mesh moving with the design. The first pass has no chained field, so
        # it takes the warm seed instead when there is one.
        warm = self.warm if self.previous is None else None

        # And the first pass is the one a soft start is for, whatever field it
        # begins from: nothing of this design has been marched yet. `previous`
        # cannot answer that -- a loop handed a restart has one from the
        # outset -- but the trajectory can, being empty until a call returns.
        first = not self.trajectory

        result = pipeline.solve(
            config_now,
            iter_dir,
            self.previous,
            trajectory=self.trajectory,
            warm=warm,
            soft=first,
            retry=True,
            keep_grid=self.keep_grid,
            report=self.report,
            follow=True,
            short=not (first or full),
        )
        start, self.previous = self.previous, iter_dir / RESTART_NAME

        # The config that ran names no grid to warp if this design was too far from
        # it, and was meshed. So does its input from now on, to be re-run alike,
        # and the iterations after it are warped from here.
        if warping:
            ran, _ = case.read(iter_dir / OUTPUT_NAME, design=False)
            if ran.mesh.warp_from is None:
                if config_now.mesh.warp_from is not None:
                    config_now = _warped_from(config_now, None)
                    write_input(config_now, iter_dir, start)
                self.meshed = input_path.resolve()

        # A throttle records where it got to, arrived or not, which is nearer
        # the answer than anywhere else to start; a march that diverged is not
        # somewhere to start from.
        if result.converged and result.operating_point is not None:
            self.DP_adjust = result.operating_point.DP_adjust

        if result.inlet_profile is not None:
            config_now = dataclasses.replace(
                config_now, inlet_profile=result.inlet_profile
            )
        self.trajectory.append(
            (
                config_now,
                dataclasses.replace(result, machine=None, cuts=None, history=None),
            )
        )

        return result


def _warped_from(config, path):
    """Return `config` with its grid to be warped from that of the config at `path`,
    or generated if None."""
    mesh = dataclasses.replace(
        config.mesh, warp_from=None if path is None else str(path)
    )
    return dataclasses.replace(config, mesh=mesh)


def converge_design(
    config, out_dir, previous=None, promote_input=False, keep_grid=False, report=True
):
    """Iterate `config` to convergence, keeping every iteration under `out_dir`.

    The whole of an iteration, so that `chic` composes it rather than writing a
    second copy --- the same reason `solve` is one function that `iterate` calls
    repeatedly. Written out twice, the two would drift.

    A config with nothing to correct still gets its design point solved once,
    because the sweep that follows needs a field to start from and an answer to
    be a departure from. That branch is `chic`'s alone: `iterate` refuses an
    empty `correct:` list before it ever gets here, so the one pass is not a
    degenerate iteration but the whole of what a fixed geometry needs before it
    can be swept. It runs through the same `_Chain` as any other iteration,
    which is what keeps one definition of where an iteration writes.

    `promote_input` says the config at the root of `out_dir` is turbigen's own
    copy, made by ``-o``, and so may be replaced by the settled design's: see
    :func:`promote_final`.

    `keep_grid` writes each iteration's grid, as :func:`turbigen._run.pipeline.solve`
    does; the settled one is promoted with the field and the rest pruned.
    `report` False draws no iteration's report, as it does there.

    Returns
    -------
    config : Config
        The design that produced `result`.
    result : Result
        What the last iteration achieved.
    converged : bool
    field : Path
        The flow field it reached, for whatever runs next.

    """
    # The database is globbed and parsed once, here: the geometry blend in
    # `warm_start` and the field seed in `nearest_field` both want the same
    # finished runs, and reading a directory of result files is the cost.
    samples = (
        config.database.load_samples(config, out_dir, exclude=(out_dir,))
        if config.database is not None
        else None
    )

    def seed(cfg):
        """A neighbour's field, perturbed onto this design, or None."""
        if previous is not None or not samples:
            return None
        field = database.nearest_field(cfg, samples)
        return warm_field.Seed(field) if field is not None else None

    # Iteration -1: warm start the knobs from the database, excluding this
    # run's own directory, where its iterations will land. Skipped when there
    # are no knobs, as `warm_start` would only warn about nothing to do.
    if _loop.unknowns(config):
        config = database.warm_start(
            config, out_dir, exclude=(out_dir,), samples=samples
        )

    # Built after the warm start, never before: the seed is the nearest
    # neighbour to this design, and the warm start is what moves the design.
    runner = _Chain(
        out_dir=out_dir,
        previous=previous,
        warm=seed(config),
        DP_adjust=_field_DP_adjust(config, previous),
        keep_grid=keep_grid,
        report=report,
    )

    if config.iterate.correct:
        solver = config.solver
        config, result, converged = _loop.converge(
            config,
            runner,
            config.iterate.max_iter,
            confirm=solver is not None and 0 < solver.n_step_restart < solver.n_step,
        )
    else:
        # Nothing to correct, so the loop is one pass of it, settled only if
        # its throttle, if any, is too.
        result = runner(config, 0)
        converged = result.converged and _loop.converged(config, result)

    # The grid the design settled on, for a sweep to march on the same one
    if runner.meshed is not None:
        config = dataclasses.replace(config, mesh=runner.trajectory[-1][0].mesh)

    field = promote_final(out_dir, runner.previous.parent, converged, promote_input)

    return _with_achieved(config, result), result, converged, field


def _field_DP_adjust(config, field):
    """Return the `DP_adjust` for a throttled `config` to start from `field` at,
    or None for the config's own.

    What the `output.yaml` beside the field records, because the field itself
    holds none: the pressure a throttle settled at, or the one a run held. None
    if `config` has no throttle, if there is no converged run beside the field,
    or if that run's exit was a nozzle, whose pressure is not a back pressure.

    Taken as it stands even from another design, whose scale differs a little:
    it is only where the controller starts.
    """
    point = config.operating_point
    if field is None or point is None or point.mdot_adjust is None:
        return None

    found = _stored(Path(field).parent / OUTPUT_NAME)
    if found is None:
        return None

    stored, result = found
    reached = stored.operating_point
    if not result.converged or reached is None or reached.nozzle_area is not None:
        return None

    logger.info(
        f"Starting the throttle from DP_adjust={reached.DP_adjust:.5g}, where "
        f"the run that left {field} reached."
    )
    return reached.DP_adjust


def _with_achieved(config, result):
    """Return `config` running where `result` says the machine ended up.

    The operating point is the one thing a solve can change about the config it
    was given, a throttled exit being handed a mass flow and finding the
    pressure that passes it. Applied on the way out of `converge_design` so
    that whatever runs next -- a sweep, above all -- inherits the pressure the
    design converged at rather than the guess it started from.

    Iterators do not move it, so taking it off the last result is taking it off
    the run that produced the design being returned.
    """
    if result is None or result.operating_point is None:
        return config

    return dataclasses.replace(config, operating_point=result.operating_point)


PROMOTED = (
    OUTPUT_NAME,
    RESTART_NAME,
    CUTS_NAME,
    HISTORY_NAME,
    "post.pdf",
    "post.json.gz",
    GRID_NAME,
)
"""What a settled design leaves at the root of its directory.

Everything a `run` leaves beside its config, so that a finished `iterate`
directory reads as one: a database glob, a script reading a result and a
`restart:` need not know whether a design took one solve or six.
"""


KEPT_PER_ITERATION = (batch.INPUT_NAME, OUTPUT_NAME, HISTORY_NAME)
"""What an intermediate iteration keeps once the design has settled.

The config it solved, the answer it reached, and the march that got there ---
kilobytes apiece, and the only record of how the design moved. What goes is the
flow field and the report drawn from it, which are the megabytes and which
nothing reads again: `database` filters an unsettled iteration out by
definition, `chic` reads only the config it was given, and `report` reads
only each iteration's answer, to draw the loop again: see
:func:`recorded_trajectory`. Both are recoverable by re-running that iteration's
`input.yaml`, which is what makes deleting them a tidy-up rather than a loss.
"""


def promote_final(out_dir, iter_dir, converged, promote_input=False):
    """Move the last iteration's artefacts to `out_dir`, and prune the rest.

    Only when the design settled. **A root `output.yaml` therefore means this
    design converged**, which is a far more useful thing for the directory to
    say than "here is wherever the iteration happened to stop". An unsettled
    run keeps every iteration whole, because that is exactly when the history
    is what you came to look at.

    Moved rather than copied or linked, so that there is one answer in one
    place: `database` would count a second path to it as another run.

    With `promote_input`, the settled iteration's config goes up too, over the
    root one, so that the config beside the promoted field is the design that
    field solves: without it, `report` on the root config resolves the
    starting design, which the field's stamp does not match, and the settled
    design's own config is left with no field beside it. Its `restart:` names
    that field, so re-running it continues from its own solution; the
    `output.yaml` beside it still records where the settled run started. The
    starting design is not lost, `iter_0000` keeping its `input.yaml`. Only for
    a root config turbigen copied there itself, because one handed to it in
    place is someone's own file, and `run` leaves that alone; so it is replaced
    only under ``-o``, and otherwise kept with a note why.

    Returns the field to carry on from, which `chic` sweeps from and which has
    moved out from under the caller.
    """
    if not converged:
        iterate.logger.info(
            "The design did not settle, so every iteration is kept whole and "
            f"nothing is promoted to {out_dir}."
        )
        return iter_dir / RESTART_NAME

    # Every name cleared first, not only those the settled iteration has: a
    # grid or a report left by an earlier run would otherwise sit beside a
    # field it did not come from
    for name in PROMOTED:
        (out_dir / name).unlink(missing_ok=True)

    for name in PROMOTED:
        source = iter_dir / name
        if not source.is_file():
            continue

        destination = out_dir / name
        source.rename(destination)

        # The files it names were written relative to where it was, so they are
        # rewritten against where it is now.
        if name == OUTPUT_NAME:
            _rebase_paths(destination, iter_dir)

    if promote_input:
        _promote_input(iter_dir / batch.INPUT_NAME, out_dir / batch.INPUT_NAME)
    else:
        iterate.logger.info(
            f"Left the config in {out_dir} as it is, not being a copy made by "
            f"-o; the settled design's is {iter_dir / batch.INPUT_NAME}."
        )

    iterate.logger.info(f"Moved the settled design's artefacts to {out_dir}")

    _prune_iterations(out_dir)

    return out_dir / RESTART_NAME


def _promote_input(source, destination):
    """Write the settled config at `source` over the root one at `destination`,
    starting from the field promoted beside it.

    Copied rather than moved: the iteration keeps its own config, as every
    pruned iteration does, so its directory still reads as one run.
    """
    data = ember.yaml_util.read_yaml(source)
    data = include.relative(include.anchor(data, source.parent), destination.parent)
    data["restart"] = RESTART_NAME
    ember.yaml_util.write_yaml(data, destination)
    iterate.logger.info(f"Wrote the settled design's config over {destination}")


def _rebase_paths(path, was_in):
    """Rewrite the paths in the case file at `path`, which was written in the
    directory `was_in`, to name the same files from where it is now."""
    data = ember.yaml_util.read_yaml(path)
    if not isinstance(data, dict):
        return

    rebased = include.relative(include.anchor(data, was_in), path.parent)
    if rebased != data:
        ember.yaml_util.write_yaml(rebased, path)


def _forget_pruned_start(path):
    """Drop the `restart:` of the input at `path` if its field has been pruned.

    So that re-solving a pruned iteration alone starts from the guess, saying
    so, rather than refusing a field that no longer exists. Its `output.yaml`
    keeps the record of where it did start.
    """
    data = ember.yaml_util.read_yaml(path)
    if not isinstance(data, dict):
        return

    start = data.get("restart")
    if start is None or (path.parent / start).is_file():
        return

    data["restart"] = None
    ember.yaml_util.write_yaml(data, path)
    iterate.logger.debug(
        f"Cleared the restart: of {path}, whose field {start} was pruned; "
        "re-solving it alone starts from the guess."
    )


ITERATION_DIR = re.compile(r"iter_(\d+)")
"""The name of one iteration's directory, numbered as `_Chain` numbers it."""


def recorded_trajectory(directory):
    """Return what the design loop recorded up to the design in `directory`,
    as ``(config, result)`` pairs, oldest first.

    The trajectory `_Chain` kept in memory, read back off disk, so that a
    report drawn after the run draws the loop as the run's own did. Without it
    the iteration pages vanish whenever a finished run is plotted again.

    `directory` holds the config being reported. A loop's root has its
    iterations under it, and its own `output.yaml` is the settled one's,
    moved up; an iteration has the ones numbered before it beside it. Each is
    read from its `output.yaml`, and one with no answer recorded is skipped,
    as the loop never added it either. A run that did not iterate records one
    design, which is no history.

    A record that will not read, such as one written under an older schema,
    gives no history at all, with a warning: a loop drawn with a pass missing
    would misstate it, and the report has its other pages to draw.
    """
    directory = Path(directory)
    own = ITERATION_DIR.fullmatch(directory.name)
    parent = directory.parent if own else directory

    numbered = []
    for iter_dir in parent.glob("iter_*"):
        match = ITERATION_DIR.fullmatch(iter_dir.name)
        if match and iter_dir.is_dir():
            numbered.append((int(match[1]), iter_dir))
    earlier = [
        iter_dir
        for number, iter_dir in sorted(numbered)
        if not own or number < int(own[1])
    ]

    trajectory = []
    for where in [*earlier, directory]:
        output = where / OUTPUT_NAME
        if not output.is_file():
            continue
        try:
            config, result = case.read(output, design=False)
        except Exception as err:
            logger.warning(
                f"{output} did not read, so the design loop is not drawn: {err}"
            )
            return []
        if result is not None:
            trajectory.append((config, result))
    return trajectory


def _prune_iterations(out_dir):
    """Cut every iteration directory back to what is worth keeping."""
    removed = 0
    for iter_dir in sorted(out_dir.glob("iter_*")):
        if not iter_dir.is_dir():
            continue

        for entry in iter_dir.iterdir():
            if entry.is_file() and entry.name not in KEPT_PER_ITERATION:
                entry.unlink()
                removed += 1

    # Only once every field has gone, since an input names its neighbour's.
    for path in sorted(out_dir.glob(f"iter_*/{batch.INPUT_NAME}")):
        _forget_pruned_start(path)

    if removed:
        iterate.logger.info(
            f"Removed {removed} intermediate file(s); re-run an iteration's "
            f"{batch.INPUT_NAME} to rebuild one."
        )


def characteristic(
    config,
    out_dir,
    previous=None,
    design=None,
    promote_input=False,
    keep_grid=False,
    report=True,
):
    """Converge the design unless it has settled, then sweep it into
    ``chic_NNNN``.

    Each point is an ordinary run in a directory of its own, started from the
    field of the last point that stood, and nothing is run that is not a
    point of the characteristic. A nozzle's throat is sized one-dimensionally
    to pass the design point's flow, and not solved.

    At the design speed the design point is the datum: the stall leg closes
    the throat from its field, its first point behind a soft start as the
    nozzle goes on, and the choke leg lowers the back pressure from its own.
    At any other `chic.speed`, the datum is the sized throat at that speed,
    soft started from the design point; the stall leg closes the throat from
    it, and the choke leg departs on the open duct from the static pressure
    it reached at the machine outlet, its first point soft started as the
    throat comes off.

    `design` is the result the design point reached when it has already
    settled --- see :func:`settled_design`, which reads it from the case file
    beside a config --- and None to converge the design first, so this is a
    function of the config and the directory alone.

    Returns
    -------
    points : list of turbigen._run.chic.Point
        Every point run, in the order it was run.
    bracket : tuple of float
        As :func:`turbigen._run.chic.sweep` returns it, for the design speed's
        stall leg, or its choke leg when there is no stall leg.

    Raises
    ------
    ValueError
        If the design had to be converged first and did not converge.
    """
    # The design first, unless it is already done. Every verb implies the
    # ones before it, and a characteristic of a machine still being
    # redesigned is a characteristic of no machine in particular.
    if design is None:
        config, design, converged, previous = converge_design(
            config, out_dir, previous, promote_input, keep_grid, report
        )
        if not converged:
            raise ValueError(
                "The design did not converge, so there is no machine to "
                "sweep a characteristic of. Fix that with 'iterate' first."
            )

    counter = itertools.count()

    def run(config_now, soft=False):
        """Solve one point of the characteristic, in a directory of its own,
        from the field `previous` names."""
        nonlocal previous
        i_point = next(counter)
        point_dir = out_dir / f"chic_{i_point:04d}"
        point_dir.mkdir(parents=True, exist_ok=True)
        chic.logger.info(f"Point {i_point} in {point_dir}")

        # This point's own operating point exists nowhere else: the sweep
        # moved it, and the datum describes the whole characteristic
        # rather than any one station on it.
        write_input(config_now, point_dir, previous)

        # Chained, and near the limit this is what keeps a point
        # converging at all: the smallest perturbation from a field that
        # worked.
        result = pipeline.solve(
            config_now,
            point_dir,
            previous,
            soft=soft,
            keep_grid=keep_grid,
            report=report,
        )
        if result.converged:
            # A diverged point is not somewhere to start the next one
            # from, and the next one is a fine step on from what did work.
            previous = point_dir / RESTART_NAME

        return result

    def leg(field, soft=False):
        """Return `run` for one leg of a sweep, departing from `field`, each
        point restarted from the one `chic.sweep` names by its index; the
        first behind a soft start if `soft`, its exit changing as it moves."""
        fields = []

        def run_leg(config_now, start):
            nonlocal previous
            previous = field if start is None else fields[start]
            result = run(config_now, soft=soft and not fields)
            fields.append(previous if result.converged else None)
            return result

        return run_leg

    speed = config.chic.speed
    nozzle_on = config.chic.nozzle
    name = chic.setting_name(config)
    points, bracket = [], None

    # The open duct at the design point, where the design speed's choke leg
    # departs from; and the throat that passes its flow, sized and not solved,
    # the design point already being a point on its speedline
    open_config = config
    if nozzle_on:
        config = chic.at_nozzle(config, sized_throat(config, design))
    config_now = chic.at_speed(config, speed)

    if speed == 1.0:
        # The design point is the datum, run already: the stall leg departs
        # from its field, the first point behind a soft start when it is the
        # first with a nozzle, and the choke leg from its pressure
        field = previous
        stall_soft = nozzle_on
        config_choke, choke_soft = open_config, False
    else:
        # The sized throat at this speed, soft started from the design
        # point: the speedline's datum, and a point on it
        chic.logger.info(f"Speed {speed:.4g}: the sized throat, from the design point.")
        result = run(config_now, soft=True)
        if not result.converged:
            chic.logger.warning(
                f"The sized throat did not converge at speed {speed:.4g}, so "
                "there is no datum to sweep from."
            )
            return [chic.Point(0.0, result, False)], None
        points.append(chic.Point(0.0, result, True))
        field = previous
        chic.logger.info(
            f"Speed {speed:.4g}: datum passed mdot="
            f"{float(result.mixed_out.outlet.mdot):.5g} kg/s."
        )
        stall_soft = False
        # The choke leg on the open duct, from the pressure the datum left
        # at the machine outlet, its first point soft started as the throat
        # comes off
        config_choke = chic.at(
            chic.at_speed(open_config, speed), _outlet_DP_adjust(config, result)
        )
        choke_soft = True

    if config.chic.stall:
        stall_points, bracket = chic.sweep(config_now, leg(field, stall_soft))
        chic.logger.info(f"Speed {speed:.4g} towards stall:")
        chic.logger.info(chic.format_table(stall_points, bracket, name))
        points += stall_points

    if config.chic.choke:
        choke_points, choke_bracket = chic.sweep(
            config_choke, leg(field, choke_soft), direction=-1
        )
        choke_name = chic.setting_name(config_choke, direction=-1)
        chic.logger.info(f"Speed {speed:.4g} towards choke:")
        chic.logger.info(chic.format_table(choke_points, choke_bracket, choke_name))
        points += choke_points
        if not config.chic.stall:
            bracket = choke_bracket

    return points, bracket


def _outlet_DP_adjust(config, result):
    """Return the `DP_adjust` that holds, at the open duct's exit, the static
    pressure `result` reached at the machine outlet.

    The mixed-out mean line carried down the open duct to the exit plane, as
    the design's own exit pressure is (:func:`turbigen._run.bconds.design_exit`),
    and measured on the same scale as every other `DP_adjust`
    (:func:`turbigen._run.bconds.DP_adjust_at`). Loss-free along the duct, so near
    the pressure that passes the same flow on the open duct rather than at it:
    where a choke leg departs from, one step from which is its first point.
    """
    machine = config.design()
    at_exit = bconds.exit_flow(result.mixed_out, machine.annulus)
    return bconds.DP_adjust_at(machine, float(at_exit.P))


def sized_throat(config, design):
    """Return the throat, as a fraction of the outlet area, of a choked exit
    nozzle passing the design's flow.

    Sized one-dimensionally from the stagnation state and mass flow the design
    point reached at the machine outlet, and not solved. A throat with
    boundary layers and a spanwise profile passes a little other than the
    one-dimensional flow, but it is not rescaled to make that up: whatever it
    passes, a choked throat is a point on the speedline, which is all the
    throat a sweep closes from has to be.

    Parameters
    ----------
    config : Config
        The settled design, with a pressure at exit.
    design : Result
        What the design point achieved.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If the design point has no mixed-out mean line to size from.
    """
    if design.mixed_out is None:
        raise ValueError(
            "Sizing a nozzle needs the mixed-out mean line the design point "
            "reached, and its result holds none."
        )
    target = float(design.mixed_out.outlet.mdot)
    area = nozzle.throat_fraction(design.mixed_out.outlet, config.design().annulus)
    chic.logger.info(
        f"Sizing a choked nozzle to pass mdot={target:.5g} kg/s: a throat of "
        f"{area:.5g} of the outlet area, one-dimensionally."
    )
    return area
