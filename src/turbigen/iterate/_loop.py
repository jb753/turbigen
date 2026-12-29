"""Stepping a design towards what its CFD says: the loop the iterators drive.

Generic over the iterators: it knows the names of the variables they own, the
numbers they measure and the tolerances they hold to, and nothing about angles,
blades or mean lines. :func:`step` moves every unknown once from a solved
result; :func:`resolve` settles the design-only iterators without a solve; and
:func:`converge` alternates solving and stepping until :func:`converged`.
"""

import dataclasses
import logging

import numpy as np

from turbigen.iterate import TINY, MeasurementError, Throttle, _learn
from turbigen.result import Result

logger = logging.getLogger("turbigen.iterate")


#
# THE STEPPER
#
# Everything below is generic. It knows names, numbers and tolerances, and
# nothing about angles, blades or mean lines.
#


def iterators(config):
    """Return the iterators acting on `config`: its own, and a
    :class:`~turbigen.iterate.Throttle` if its exit is throttled and it does not name one.

    Implicit because a throttled design is always meant to settle at its mass
    flow, and an entry every throttled config needed would be one some forgot.
    Only the iteration sees it: `iterate.correct` itself is as written, so a
    throttled config with nothing else to correct is still a single run.
    """
    correct = tuple(config.iterate.correct)
    point = config.operating_point
    throttled = point is not None and point.mdot_adjust is not None
    if throttled and not any(isinstance(it, Throttle) for it in correct):
        correct += (Throttle(),)
    return correct


def selected(config, from_solution):
    """Return `config` carrying only the iterators of one speed.

    The stepper takes a config and reads `config.iterate.correct` off it, so
    selecting a subset is done by handing it a config holding only those ---
    keeps every function below generic over *which* iterators it is stepping,
    without a second argument threaded through all of them.
    """
    return dataclasses.replace(
        config,
        iterate=dataclasses.replace(
            config.iterate,
            correct=tuple(
                iterator
                for iterator in iterators(config)
                if iterator.from_solution == from_solution
            ),
        ),
    )


def unknowns(config):
    """Return every configured iterator's unknowns, merged.

    Raises if two iterators claim the same name, which would otherwise make the
    result depend on the order they happen to appear in.
    """
    merged = {}
    for iterator in iterators(config):
        for name, value in iterator.unknowns(config).items():
            if name in merged:
                raise ValueError(
                    f"Two iterators both claim the design variable {name!r}; "
                    "each one must own the variables it moves."
                )
            merged[name] = value
    return merged


def errors(config, result, strict=True):
    """Return every configured iterator's error, merged.

    **Strict by default**, which is what the iteration wants: an iterator that
    cannot measure raises :class:`~turbigen.iterate.MeasurementError`, and a loop correcting a
    design on knobs it can no longer see is worse than a loop that stops.

    `strict=False` is for a caller that is describing a run rather than
    steering one --- a report of a march that diverged has nothing to measure
    and is exactly the report someone needs. Each iterator that cannot measure
    is logged and its knobs omitted, and the rest are returned as usual.

    Tolerant of any exception, not only :class:`~turbigen.iterate.MeasurementError`: a field of
    NaNs fails wherever it is first touched, often deep in a property call that
    knows nothing of iterators, and the report it takes away is the same.
    """
    merged = {}
    for iterator in iterators(config):
        try:
            merged.update(iterator.error(config, result))
        except Exception as err:
            if strict:
                raise
            logger.warning(
                f"Leaving the knobs of {type(iterator).__name__} out of the "
                f"table, because {err}"
            )
    return merged


def converged(config, result):
    """Return whether every measured error is within its tolerance.

    An unknown whose error was not measured counts as unconverged: the run had
    nothing to say about it, which is not the same as it being right. A
    throttled exit counts too, through the :class:`~turbigen.iterate.Throttle` that
    :func:`iterators` adds.
    """
    measured = measured_errors(config, result)

    for iterator in iterators(config):
        for name, tolerance in iterator.tolerances(config).items():
            if name not in measured or not np.abs(measured[name]) <= tolerance:
                return False

    return True


def measured_errors(config, result, strict=True):
    """Return the errors `result` reports, preferring the ones it recorded.

    A run stores what its iterators measured, so re-measuring would repeat work
    that is not free --- :meth:`~turbigen.iterate.Incidence.error` cuts the grid --- and would
    fail outright for a result whose grid has since been released.
    """
    if result.error:
        return dict(result.error)
    return errors(config, result, strict=strict)


def properties(config):
    """Return the gain, clip and tolerance of every unknown, by name."""
    gain, clip, tolerance = {}, {}, {}

    for iterator in iterators(config):
        gains = iterator.gains(config)
        clips = iterator.clips(config)
        tolerances = iterator.tolerances(config)
        for name in iterator.unknowns(config):
            gain[name] = gains[name]
            clip[name] = clips[name]
            tolerance[name] = tolerances[name]

    return gain, clip, tolerance


def step(config, result, before=()):
    """Return the config to try next, from the errors `result` reports.

    ``u -= gain * e`` on every knob, each clipped to its own :attr:`~Iterator.
    clip`. The clip is the trust bound: what keeps a bad early step, taken on
    a field that has not settled, from throwing the design somewhere it cannot
    be meshed. Both are adjusted to how a knob has answered, by
    :func:`turbigen.iterate._learn.next_move`, for an iterator that asks.

    **Clipped per knob, not scaled as a whole.** Scaling the step until its
    worst knob is inside its limit hands every knob to whichever one is
    furthest over: one thickness coefficient marching against its clip every
    pass once held a circulation coefficient to a fifth of its own step for a
    whole run.

    Parameters
    ----------
    config : Config
        The design that was run.
    result : Result
        What running it achieved.
    before : sequence of (dict, dict)
        The knobs and errors of each earlier iteration, oldest first.

    """
    measured = measured_errors(config, result)
    values = unknowns(config)
    learning = {
        name
        for it in iterators(config)
        if it.learn_gain
        for name in it.unknowns(config)
    }
    gain, clip, tolerance = properties(config)

    # A knob with no gain is held, which is how an iterator says it does not
    # want to move; so is one whose tolerance is nothing to measure against.
    # Nothing else may be missing: `errors` is strict for the callers that
    # step a design, so a name absent here is a knob the loop would correct
    # without ever having looked at it.
    missing = sorted(set(values) - set(measured))
    if missing:
        raise MeasurementError(
            f"the table is missing {missing}, so those knobs would be stepped "
            f"on nothing. An iterator that cannot measure raises rather than "
            f"returning fewer knobs, so this is a caller that assembled a "
            f"table from a tolerant `errors(..., strict=False)`."
        )

    moved = {}
    for name in values:
        if not gain[name] or not tolerance[name] > TINY:
            continue
        if name in learning:
            past = [(u[name], e[name]) for u, e in before if name in u and name in e]
            u, e = zip(*past, (values[name], measured[name]))
            scale = tolerance[name]
            change = _learn.next_move(
                gain[name] * scale, clip[name], u, np.divide(e, scale)
            )
        else:
            change = -gain[name] * measured[name]
            if clip[name]:
                change = float(np.clip(change, -clip[name], clip[name]))
        moved[name] = values[name] + change

    if not moved:
        logger.debug("Nothing measured to correct towards, so nothing moves.")
        return config

    for iterator in iterators(config):
        mine = {
            name: moved[name] for name in iterator.unknowns(config) if name in moved
        }
        if mine:
            config = iterator.with_unknowns(config, mine)

    return config


def format_table(config, result):
    """Return a one-line-per-unknown summary of where the iteration stands.

    Tolerant of a knob it cannot measure, which it renders as `nan`: this
    describes a run rather than steering one, and a table that raised would
    take the log line away from exactly the run someone needs to read.
    """
    measured = measured_errors(config, result, strict=False)

    values, tolerances = {}, {}
    for iterator in iterators(config):
        values.update(iterator.reached(config, result))
        tolerances.update(iterator.tolerances(config))

    width = max(len(name) for name in values) if values else 0
    lines = [f"{'name':<{width}}  {'value':>10}  {'error':>10}  {'tol':>9}  ok"]
    for name, value in values.items():
        error = measured.get(name, np.nan)
        tolerance = tolerances[name]
        ok = "y" if np.abs(error) <= tolerance else "n"
        lines.append(
            f"{name:<{width}}  {value:10.4g}  {error:10.4g}  {tolerance:9.3g}  {ok}"
        )

    return "\n".join(lines)


def resolve(config, max_iter=10):
    """Return `config` with its design-only knobs converged.

    The same stepper as :func:`converge`, over the iterators whose error comes
    from the design rather than the solution, against a "run" that designs and
    nothing else. Pure numpy and typically two passes, so it is cheap enough to
    repeat --- which is the point: it runs inside every solve rather than once
    before them, so a knob stays consistent with a design the solution
    iterators keep moving.

    Written as its own loop rather than as :func:`converge` with a designing
    `run`, which very nearly works. What does not carry over is the rest of
    what `converge` is: a divergence guard for a march there has not been, a
    per-iteration log of directories that do not exist. Ten lines that share
    every piece of arithmetic beat a callable that has to pretend to solve.

    Parameters
    ----------
    config : Config
        Where to start. Not modified.
    max_iter : int
        Most passes before giving up.

    Returns
    -------
    config : Config
        The same config with its design-only knobs moved onto their targets,
        or `config` itself when there are none to move.

    """
    inner = selected(config, from_solution=False)
    if not inner.iterate.correct:
        return config

    # A throttled exit would bring its Throttle back to the subset, through
    # `iterators`, and that measures a solution there is not one of here.
    # Designing does not read the operating point, so it is put back at the end.
    inner = dataclasses.replace(inner, operating_point=None)

    for _ in range(max_iter):
        # No solver, no grid, no output directory: designing is the whole run.
        result = Result(machine=inner.design())

        if converged(inner, result):
            logger.debug(f"Resolved the design-only knobs: {unknowns(inner)}")
            # The full list goes back on, so what comes out of here is the
            # config that was handed in with some of its leaves moved, rather
            # than one that has quietly lost the iterators it will need next.
            return dataclasses.replace(
                inner,
                iterate=config.iterate,
                operating_point=config.operating_point,
            )

        inner = step(inner, result)

    raise ValueError(
        f"The design-only knobs {sorted(unknowns(inner))} did not converge in "
        f"{max_iter} passes. These are solved without CFD, so this is a "
        f"property of the design rather than of a march: check that the target "
        f"is reachable."
    )


def converge(config, run, max_iter=10, confirm=False):
    """Iterate `config` until every error is within tolerance.

    Parameters
    ----------
    config : Config
        Where to start. Not modified: each iteration returns a new one.
    run : callable
        Takes ``(config, i_iter)`` and returns the :class:`~turbigen.result.
        Result` of solving it. Injected rather than imported, so this module
        knows nothing of output directories, restarts or the CLI --- and a test
        can iterate a cheap analytic stand-in with no CFD at all.
    max_iter : int
        Most designs to try before giving up.
    confirm : bool
        Whether `run` cuts its solves short after the first. A design found within
        tolerance by one that was is then run again as it stands, with ``full=True``,
        and has converged only if it is still within tolerance. Otherwise the loop
        carries on from the errors of the full solve. These runs are numbered with
        the rest but are not counted in `max_iter`, as they try no new design.

    Returns
    -------
    config : Config
        The configuration that produced `result`.
    result : Result
        What the last iteration achieved.
    converged : bool

    """
    result = None
    before = []
    i_iter = n_design = 0
    # Whether this solve is to be in full only to confirm the one before
    confirming = False

    while n_design < max_iter:
        result = run(config, i_iter, full=True) if confirming else run(config, i_iter)

        # A march that blew up measures nothing: its mixed-out mean line is
        # whatever the NaNs averaged to, and stepping on that would move the
        # design somewhere arbitrary and call it a correction. Stopping leaves
        # the evidence in place -- the iteration that diverged is still on
        # disk, with its report -- which is what someone needs to see.
        if result.history is not None and not result.converged:
            logger.warning(
                f"Iteration {i_iter} diverged, so there is nothing to correct "
                "towards. Stopping with the design that produced it."
            )
            return config, result, False

        # The errors are of the profile the solve ended on, so step from that
        if result.inlet_profile is not None:
            config = dataclasses.replace(config, inlet_profile=result.inlet_profile)

        # Only the solution iterators are stepped here. A design-only knob is
        # already on its target -- `resolve` put it there inside the run that
        # just finished, on a copy -- so this config holds its old value
        # beside an error measured after the move, and stepping the pair
        # would move it somewhere neither describes. `run` still gets the
        # whole config, so the nested resolve still sees its own.
        stepping = selected(config, from_solution=True)

        # Tabled from the same view, for the same reason and one more: the
        # value this config holds for a design-only knob is the one it started
        # with, since the resolve that moved it happened on a copy inside the
        # run. Printed here it would sit beside an error measured after the
        # move, which is two different designs on one row.
        logger.info(f"Iteration {i_iter}:\n{format_table(stepping, result)}")

        if converged(stepping, result):
            # The last step was a real one, or the loop would have stopped before
            # it, and a short solve may not have seen the whole of its effect.
            if confirm and i_iter > 0 and not confirming:
                logger.info(
                    f"Within tolerance at iteration {i_iter}, on a shortened solve. "
                    "Solving the same design in full to confirm it."
                )
                confirming = True
                i_iter += 1
                continue

            logger.info(f"Converged after {i_iter + 1} iteration(s).")
            return config, result, True

        if confirming:
            logger.info(
                "Out of tolerance once solved in full, so correcting the design again."
            )
            confirming = False

        # `iterate` is put back whole because `stepping` holds only the
        # solution iterators.
        config = dataclasses.replace(
            step(stepping, result, before), iterate=config.iterate
        )
        before.append((unknowns(stepping), measured_errors(stepping, result)))
        i_iter += 1
        n_design += 1

    logger.warning(f"Not converged after {max_iter} iteration(s).")
    return config, result, False
