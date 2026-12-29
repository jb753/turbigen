"""Starting an iteration from designs already run.

:func:`~turbigen.iterate._loop.converge` begins wherever the file left its knobs,
then spends CFD on walking them to the answer. When similar machines have
already been solved, that first guess is needlessly bad: a design close to one
already run should start near its neighbour's converged recambers, not at
whatever was typed.

So a run is a *sample*: its config records the knobs it ended on, and its
``result:`` records whether it got there. Reading a directory of them gives a
scattered map of converged designs, and a new design is warm-started by
blending the nearest.

Nothing is declared: the design variables are whatever the finished runs *differ in*, and the range to
normalise them by is whatever range they cover. What is not a design variable
is told rather than guessed: an :class:`~turbigen.iterate.Iterator` declares
which config leaves it moves, and those are outputs of the iteration rather
than inputs to it.

The prediction is a trend, linear or with enough runs quadratic, plus inverse
distance weighting of what the trend misses --- see :func:`_predict` for why that.
"""

import logging
from pathlib import Path

import numpy as np

from turbigen import iterate
from turbigen._run import paths as config_paths
from turbigen.iterate import _loop
from turbigen.node import Node
from turbigen.thickness import ClarkThickness

logger = logging.getLogger("turbigen.iterate")
"""Shares the iteration's logger: a warm start is iteration -1.

Named for `iterate` rather than for a run so that the same console filter
covers both, and so the few lines describing where a design started sit beside
the table describing where it went.
"""

SUBTREE = ("fluid", "mean_line", "annulus", "blades")
"""Config keys a design variable may be found under.

The design, and nothing about how it was executed. Without this a machine run
at a finer mesh or for more steps would count as a different design, and
`solver.n_step` would become an axis of the space.

Besides these, an iterator's declared :attr:`~turbigen.iterate.Iterator.targets`
are design variables: a Clark profile aimed at a higher peak Mach number is a
different blade. The rest of `iterate` is how the answer was reached.
"""

EPS = 1e-9
"""Below this normalised distance a query is treated as sitting on a sample."""

RUNS_PER_TERM = 3
"""Samples needed for each term of a quadratic trend, below which it is linear."""


class Database(Node):
    """Finished runs to start an iteration from."""

    path: str = ""
    """Glob matching the case files to read.

    A path relative to the file that names it, or to the working directory when
    set on the command line with ``-s database.path=GLOB``.

    May be recursive, as in ``../runs/**/output.yaml``. Only runs whose design
    settled are used, so matching the iterations of an earlier `iterate`, or
    runs that failed, does no harm.
    """

    power: float = 2.0
    """Exponent on inverse distance. Higher weights the nearest sample more."""

    max_distance: float = 0.8
    """Farthest normalised distance a sample's field is used from; beyond it
    the march starts from the meridional guess.

    Each design variable is scaled to run from zero to one over the samples,
    and distance measured in that space. The field of a design too different
    from this one can diverge where the guess would not. The starting design
    variables are predicted from the samples at any distance.
    """

    variables: tuple[str, ...] = ()
    """Design variables to measure distance in, spelled as `-s` takes them.

    Normally left empty, for every design variable the runs differ in. Set it
    if they differ in something that should not count.
    """

    def load(self, config, anchor, exclude=()):
        """Return the finished designs to start `config` from.

        Parameters
        ----------
        config : Config
            The design being started, whose knobs a sample must match.
        anchor : Path
            Directory `path` is resolved against.
        exclude : sequence of Path
            Directories whose contents are not samples.

        """
        return [sample for _, sample, _ in self.load_samples(config, anchor, exclude)]

    def load_samples(self, config, anchor, exclude=()):
        """Return ``(path, config, result)`` for every sample the glob matches.

        The same walk :meth:`load` does, keeping the two things a warm start
        wants besides the knobs: where the sample lives, so its ``restart.npz``
        can be found beside it, and the :class:`~turbigen.result.Result` that
        had to be read anyway to check the run settled --- so the one
        glob-and-parse serves both the geometry blend and the field seed.

        A sample is a run :func:`~turbigen.runs.find` reads as settled on an
        answer of its own --- not one it gave a root from that root's
        iterations, which would be the same design counted twice --- whose
        knobs are this design's.
        """
        # Imported here because `runs` reads cases, and a `Config` holds a
        # `Database`: at module scope this closes a cycle through `case`.
        from turbigen import runs

        wanted = set(_loop.unknowns(config))
        identity = _profile_identity(config)
        splines = _splines(config)
        excluded = tuple(Path(directory).resolve() for directory in exclude)

        rows = []
        for run in runs.find(self.path, anchor):
            # A run whose own output is under the glob would otherwise be
            # started from itself, predicting its own answer with no error.
            if any(run.directory.is_relative_to(d) for d in excluded):
                continue

            # Either never run, a march that blew up, or a design still on its
            # way somewhere: its knobs are where the iteration happened to be
            # standing, not an answer.
            if run.status is not runs.Status.SETTLED:
                continue
            if run.answered_by != run.directory:
                continue

            if _compatible(run.path, run.config, wanted, identity, splines):
                rows.append((run.path.resolve(), run.config, run.result))

        return rows

    def candidates(self, config, samples):
        """Return the design variables to measure distance in, sorted.

        Every leaf of the design that the samples differ in, less the ones an
        iterator owns, plus the iterators' targets. A leaf they all agree on
        says nothing about which sample is nearest, and would divide by a zero
        range on the way to saying it.
        """
        if self.variables:
            return tuple(self.variables)

        owned = set()
        targets = set()
        for i_iterator, iterator in enumerate(config.iterate.correct):
            owned |= set(iterator.paths(config))
            targets |= {
                f"iterate.correct[{i_iterator}].{name}" for name in iterator.targets
            }

        # A query cannot be placed on an axis its own config does not have; a
        # sample missing one is already left out by `varying`.
        query = set(config_paths.flatten(config))

        return tuple(
            path
            for path in config_paths.varying(
                config_paths.flatten(sample) for sample in samples
            )
            if path in query
            and path not in owned
            and (_root(path) in SUBTREE or path in targets)
        )


def warm_start(config, anchor, exclude=(), samples=None):
    """Return `config` with its iterators started from designs already run.

    Returns `config` untouched, saying why, whenever there is nothing to go on:
    warm starting is an optimisation, and a design that cannot be warm-started
    is a design that starts where its file says.

    Parameters
    ----------
    config : Config
        The design about to be iterated.
    anchor : Path
        Directory the database glob is resolved against, which is the one
        holding the config file rather than the process working directory.
    exclude : sequence of Path
        Directories whose contents are not samples, normally this run's own
        output.
    samples : sequence, optional
        Rows from :meth:`Database.load_samples`, when the caller has already
        loaded them --- :func:`nearest_field` wants the same set, and the glob
        and parse behind it is the expensive part. Loaded here when not given.

    """
    if config.database is None:
        return config

    names = tuple(sorted(_loop.unknowns(config)))
    if not names:
        logger.warning("Nothing is being iterated, so there is nothing to start.")
        return config

    if samples is None:
        samples = config.database.load_samples(config, anchor, exclude)
    samples = [sample for _, sample, _ in samples]
    if not samples:
        logger.warning(
            "No finished runs matched the database, so the design starts "
            "where its file left it."
        )
        return config

    # No bail on an empty set of variables. Samples that differ in nothing are
    # repeats of one design, every one of them sits on top of the query, and
    # the mean of what they converged to is the right answer -- which is the
    # same path a lone sample takes to being copied.
    variables = config.database.candidates(config, samples)

    X = gather(samples, variables)
    knobs = [_loop.unknowns(sample) for sample in samples]
    U = np.array([[found[name] for name in names] for found in knobs], float)
    xq = gather([config], variables)[0]

    lo, span = _scale(X)
    predicted = dict(
        zip(
            names, _predict((xq - lo) / span, (X - lo) / span, U, config.database.power)
        )
    )

    logger.info(
        f"Starting from {len(samples)} finished run(s), over "
        f"{len(variables)} design variable(s):\n"
        + _format_table(_loop.unknowns(config), predicted)
    )

    for iterator in _loop.iterators(config):
        mine = {
            name: predicted[name]
            for name in iterator.unknowns(config)
            if name in predicted
        }
        if mine:
            config = iterator.with_unknowns(config, mine)

    return config


def nearest_field(config, samples):
    """Return the converged flow field to seed the CFD from, or None.

    The path to the ``restart.npz`` of the design-space nearest sample that has
    one; None when nothing qualifies.

    The geometry blend in :func:`warm_start` moves the *knobs*; this picks the
    *field* the march starts from. One field, not a blend --- interpolating two
    3D solutions node by node needs them on one grid, and the nearest converged
    neighbour already carries the boundary layers, wakes and real turning that
    the meridional guess does not.

    Only the field is returned. What that field *is* cannot be read off the
    sample it came from: :func:`turbigen._run.restart.apply` interpolates it onto
    different geometry, so the sample's own mixed-out mean line no longer
    describes it. :meth:`turbigen._run.warm_field.Seed.apply` measures it where it
    lands instead.

    `samples` are rows from :meth:`Database.load_samples`, so the caller shares
    one glob-and-parse with :func:`warm_start`.
    """
    from turbigen._run import restart

    if config.database is None or not samples:
        return None

    # The query is counted among what varies, unlike for the blend. A lone
    # sample varies in nothing, so measured over the samples alone every query
    # would sit on top of it and be seeded however far away it is.
    configs = [sample for _, sample, _ in samples]
    variables = config.database.candidates(config, [*configs, config])

    X = gather(configs, variables)
    xq = gather([config], variables)[0]
    lo, span = _seed_scale(X, xq)
    distance = np.linalg.norm((X - lo) / span - (xq - lo) / span, axis=1)

    for idx in np.argsort(distance):
        path, _, _ = samples[idx]

        # Sorted, so every candidate after this one is farther still.
        if distance[idx] > config.database.max_distance:
            logger.info(
                f"Starting the march from the meridional guess: the nearest "
                f"field is {distance[idx]:.3g} away, beyond max_distance "
                f"{config.database.max_distance:.3g}."
            )
            return None

        field = path.parent / restart.RESTART_NAME
        # A field and nothing more. `load_samples` has already turned away
        # anything that did not finish, so a `restart.npz` beside one of these is a
        # march that ran --- and even one that did not converge is a better
        # place to start than a uniform guess.
        if field.is_file():
            logger.info(f"Seeding the march from the converged field in {field}")
            return field

    return None


def gather(configs, paths):
    """Return the leaves at `paths` of each config, as rows of an array.

    How a set of samples becomes the matrix a blend or a fit is made over, one
    row per config and one column per path. Shared by the warm start and by
    :mod:`~turbigen._surrogate`, so that a design variable is read off a sample
    the same way whichever of them is reading it.
    """
    flat = [config_paths.flatten(config) for config in configs]
    return np.array([[leaves[path] for path in paths] for leaves in flat], float)


def _profile_identity(config):
    """Return the modes a design's repeat iterator writes profiles in, or None.

    None when nothing iterates an inlet profile, in which case there are no
    profile coefficients to blend and nothing to match.
    """
    if config.iterate is None:
        return None
    for iterator in config.iterate.correct:
        if isinstance(iterator, iterate.Repeat):
            return iterator.modes().identity
    return None


def _splines(config):
    """Return whether each row's thickness coefficients are those of a spline."""
    return [
        any(
            isinstance(section.thickness, ClarkThickness) and section.thickness.spline
            for section in blade.sections
        )
        for blade in config.blades
    ]


def _compatible(path, config, wanted, identity=None, splines=None):
    """Return whether the settled run at `path` can be blended with a design
    whose knobs are `wanted`.

    `identity` is the query's :func:`_profile_identity`. A sample whose inlet
    profile is written in other modes is refused even though its knobs carry
    the same names: ``inlet_profile.DPo[0]`` is a Legendre coefficient in one
    and a POD coefficient in the other, and blending the two is meaningless.
    `splines`, the query's :func:`_splines`, refuses a sample for the same reason,
    its thickness coefficients being those of another basis.
    """
    if set(_loop.unknowns(config)) != wanted:
        # A different row count, or a different set of iterators. There is no
        # correspondence between its knobs and this design's.
        return False

    if identity is not None:
        profile = config.inlet_profile
        theirs = None if profile is None else profile.identity
        if theirs != identity:
            logger.warning(
                f"Skipping {path}, whose inlet profile is written in different "
                f"modes ({theirs}) from this design's ({identity})."
            )
            return False

    if splines is not None and _splines(config) != splines:
        logger.warning(
            f"Skipping {path}, whose clark thickness differs from this design's "
            f"in which rows set spline."
        )
        return False

    return True


def _scale(X):
    """Return the offset and divisor normalising `X` onto the unit cube.

    A column every sample agrees on has no range to divide by --- which one
    sample makes true of every column --- so it is left alone rather than
    special-cased. Every query then sits at distance zero along it, which is
    the right answer: it separates nothing.
    """
    lo = X.min(axis=0)
    span = X.max(axis=0) - lo
    span[span == 0.0] = 1.0
    return lo, span


def _seed_scale(X, xq):
    """Return the offset and divisor for measuring a field seed's distance.

    The samples' range where they have one, as :func:`_scale`, so that a
    distance means the same thing as the sweep fills in. A column every sample
    agrees on has none, and there the query's own offset stands in: any
    difference from the samples along it is then a whole unit, past any
    sensible `max_distance`, rather than nothing. Only a column the query
    agrees on too is left at one, where the distance along it is zero anyway.
    """
    lo = X.min(axis=0)
    span = X.max(axis=0) - lo
    agree = span == 0.0
    span[agree] = np.abs(xq - lo)[agree]
    span[span == 0.0] = 1.0
    return lo, span


def _predict(xq, X, U, power):
    """Return the prediction of `U` at `xq`: a trend, and IDW of its misses.

    The trend is a plane until there are :data:`RUNS_PER_TERM` samples to each
    term of a quadratic, which in eight variables is 135 runs. Predicting some
    runs of a sweep of 340 from others, the quadratic was worse than the plane
    from under 90 and better from more: its error was a quarter less from 300,
    where the plane had stopped improving at about 100. Neither neural networks
    nor fits to the nearest runs did better, and a Gaussian process hardly.

    Inverse distance weighting alone has nothing to choose, but carries no
    trend: its gradient is zero at every sample, and in six or eight
    dimensions the weights are so even that it decays towards the mean of the
    samples almost everywhere. Leaving each of 80 runs of a Sobol sweep out
    and predicting it from the rest, IDW at power 2 was barely better than the
    mean, and more samples did not help. Most knobs follow a stage loading or
    flow coefficient smoothly, which a plane captures and a weighted average
    cannot.

    So the trend is fitted by least squares, one per knob, and IDW blends its
    residuals, which restore what it misses near the samples and make a design
    already run come back exactly. On the same test a plane halved the error,
    and that few runs were too few for more.

    The trend extrapolates, so each knob is clipped to the range the samples
    span. That is weaker than the convex combination IDW alone returns ---
    every knob is one some converged design used, but not necessarily in that
    combination --- and cost nothing in accuracy on the test above.

    With no more samples than a plane has coefficients there is nothing to fit
    a trend *to*: the plane would pass through every sample, and its
    extrapolation is a guess. Plain IDW is returned instead.
    """
    distance = np.linalg.norm(X - xq, axis=1)

    # Sitting on a sample, return it: exactly reproducing a design already run
    # is worth more than blending it with its neighbours, and it is what makes
    # a single sample degrade to a copy rather than to a division by zero.
    #
    # Averaged rather than first-past-the-post, because two runs of the same
    # design are both on top of the query and neither is more authoritative
    # than the other. Their knobs differ by convergence noise, and the mean of
    # them is a better answer than whichever the glob happened to sort first.
    on_top = distance < EPS
    if on_top.any():
        return U[on_top].mean(axis=0)

    weight = distance**-power
    weight /= weight.sum()

    n_sample, n_variable = X.shape
    if n_sample <= n_variable + 1:
        return weight @ U

    # A column the samples all agree on is all zeros after `_scale`, and
    # least squares gives it a zero coefficient rather than failing.
    n_quadratic = (n_variable + 1) * (n_variable + 2) // 2
    quadratic = n_sample >= RUNS_PER_TERM * n_quadratic
    A = _trend_terms(X, quadratic)
    coefficients, *_ = np.linalg.lstsq(A, U, rcond=None)
    residual = U - A @ coefficients

    trend = _trend_terms(xq[np.newaxis], quadratic)[0] @ coefficients
    predicted = trend + weight @ residual
    return np.clip(predicted, U.min(axis=0), U.max(axis=0))


def _trend_terms(X, quadratic):
    """Return the terms of a trend at each row of `X`, one to a column."""
    terms = [np.ones(len(X)), *X.T]
    if quadratic:
        i, j = np.triu_indices(X.shape[1])
        terms.extend((X[:, i] * X[:, j]).T)
    return np.column_stack(terms)


def _format_table(before, after):
    """Return a line per knob, saying where it started and where it now does."""
    width = max(len(name) for name in before)
    lines = [f"{'name':<{width}}  {'was':>10}  {'now':>10}"]
    for name in sorted(before):
        lines.append(f"{name:<{width}}  {before[name]:10.4g}  {after[name]:10.4g}")
    return "\n".join(lines)


def _root(path):
    """Return the config key a flattened path starts under."""
    return path.split(".")[0].split("[")[0]
