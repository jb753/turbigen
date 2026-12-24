"""Find runs on disk and say how good the answer each holds is.

A run is a directory a solve happened in. Every solve leaves an `input.yaml`
saying what was solved, so the runs under a directory are the glob
``**/input.yaml``, and :func:`find` takes any glob, as a warm start's
``database.path`` is one. The answer, if there is one, is the `output.yaml`
beside it.

One question is asked of each: how good is the answer here? See
:class:`Status`. Whether a job is still alive is not asked, because the files
cannot say: a run still solving and one that was killed both hold a config,
a log and no answer. An `iterate` or a `chic` shows its progress through its
children instead, each iteration or operating point being a run of its own
that is answered as it finishes.

Runs nest. An iteration's directory sits inside the run that iterated, an
operating point's inside the run that swept it, and :func:`find` gives each
run the nearest run above it as its parent, from the directories alone, with
no name looked for. What to fold away is the reader's business.
"""

import dataclasses
import enum
import logging
from pathlib import Path

from turbigen._run import paths as config_paths
from turbigen.iterate import _loop
from turbigen._run import batch

logger = logging.getLogger("turbigen")


class Status(enum.Enum):
    """How good the answer a run holds is, from least to most finished.

    Members carry no values: code compares members, and where a status leaves
    Python it goes as its name and comes back through ``Status[name]``. Not a
    string enum, so that comparing with a misspelt string cannot quietly come
    out False.
    """

    NONE = enum.auto()
    """No answer here: not run, still running, fallen over, only reported, or
    files that would not read."""

    DIVERGED = enum.auto()
    """Solved, but the march did not converge, so nothing measured off the
    field can be trusted."""

    UNSETTLED = enum.auto()
    """Converged, but an iterator's error is outside its tolerance: a true
    answer about a machine that is not quite the one asked for."""

    SETTLED = enum.auto()
    """Converged, with every iterator inside its tolerance. A run with no
    iterators settles as soon as it converges, there being nothing to
    settle."""


@dataclasses.dataclass(frozen=True)
class Run:
    """One run found on disk."""

    path: Path
    """The file the glob matched."""

    directory: Path
    """The directory the run happened in, resolved."""

    status: Status
    """How good its answer is."""

    config: object = None
    """The config it solved, or None if it would not read."""

    result: object = None
    """Its answer, or None if it has none."""

    parent: Path | None = None
    """The `directory` of the nearest run above it, or None."""

    answered_by: Path | None = None
    """The `directory` whose `output.yaml` gave `status` and `result`: its
    own, one of its children's (see :func:`find`), or None with no answer."""

    cuts: bool = False
    """Whether a `cuts.npz` beside it is stamped as this design's."""

    post: bool = False
    """Whether a `post.json.gz` beside it is stamped as this design's."""


def _classify(path):
    """Read the case file at `path` and return ``(status, config, result)``.

    A file that will not read is a run with no answer, not an error: a list
    of runs must not stop at the first one written under an older schema. It
    is logged, with the reason, which reading it again also gives.
    """
    # Imported here because `case` reads a `Config`, and a `Config` holds a
    # `Database`, which finds its samples through this module.
    from turbigen import case

    try:
        # No machine designed: the status needs only the config and the result
        config, result = case.read(path, design=False)
    except Exception as err:
        logger.warning(f"{path} did not read as a case: {err}")
        return Status.NONE, None, None

    if result is None:
        return Status.NONE, config, None
    if not result.converged:
        return Status.DIVERGED, config, result
    if not _loop.converged(config, result):
        return Status.UNSETTLED, config, result
    return Status.SETTLED, config, result


def read(path):
    """Return the :class:`Run` the file at `path` belongs to.

    An `input.yaml` is answered by the `output.yaml` beside it, if there is
    one, and otherwise holds no answer but still says what the run is of, so a
    batch member not yet run has its design. Any other file is read as the
    case it is, which covers an `output.yaml` named directly and a config
    with its answer written into it.
    """
    from turbigen._run.pipeline import OUTPUT_NAME

    path = Path(path)
    directory = path.resolve().parent
    output = directory / OUTPUT_NAME

    if path.name == batch.INPUT_NAME and not output.is_file():
        _, config, _ = _classify(path)
        status, result, answered_by = Status.NONE, None, None
    else:
        source = output if path.name == batch.INPUT_NAME else path
        status, config, result = _classify(source)
        answered_by = directory if result is not None else None

    cuts, post = _stamped(directory, config)

    return Run(
        path=path,
        directory=directory,
        status=status,
        config=config,
        result=result,
        answered_by=answered_by,
        cuts=cuts,
        post=post,
    )


def _stamped(directory, config):
    """Return whether the `cuts.npz` and `post.json.gz` in `directory` are
    stamped as the design `config` describes.

    The design is resolved, and so the machine designed, only if one of the
    files is there to compare it with.
    """
    from turbigen.post import _report
    from turbigen._solution import cuts
    from turbigen._run import restart

    files = (directory / cuts.CUTS_NAME, directory / _report.POST_DATA_NAME)
    if config is None or not any(file.is_file() for file in files):
        return False, False

    try:
        stamp = restart.design_stamp(_loop.resolve(config))
    except Exception as err:
        logger.warning(f"{directory} did not design, so its files are unstamped: {err}")
        return False, False

    readers = (cuts.Cuts.read_stamp, _report.read_report_stamp)
    return tuple(
        file.is_file() and reader(file) == stamp for file, reader in zip(files, readers)
    )


def find(pattern=f"**/{batch.INPUT_NAME}", anchor="."):
    """Return the runs `pattern` matches under `anchor`, sorted by path.

    One run per directory, however many of its files the glob matches or by
    however many routes it reaches it. A match under a hidden directory is
    skipped. Each run's `parent` is the nearest of the others above it, so
    the nesting depends only on what the glob found.

    A run with no answer of its own but with answered children takes its
    status and result from the last of them by path. An `iterate` that has
    not settled, or is still going, promotes nothing to its root, so this is
    the only way its root says how far it has got. Children with no answer
    --- the iteration under way, or one that fell over --- are passed over,
    so they never hide an earlier answer. Its config stays its own, the
    design it started from, and `answered_by` names the child.
    """
    anchor = Path(anchor)
    if Path(pattern).is_absolute():
        anchor, pattern = _split_glob(pattern)

    chosen = {}
    for match in sorted(anchor.glob(pattern)):
        relative = match.relative_to(anchor).parts[:-1]
        if any(_hidden(part) for part in relative):
            continue
        directory = match.resolve().parent
        # An `input.yaml` is kept over anything else matched in its
        # directory: reading it reaches the answer beside it anyway
        if directory not in chosen or match.name == batch.INPUT_NAME:
            chosen[directory] = match

    runs = {directory: read(path) for directory, path in chosen.items()}

    for directory, run in runs.items():
        parent = next((above for above in directory.parents if above in runs), None)
        runs[directory] = dataclasses.replace(run, parent=parent)

    children = {}
    for run in runs.values():
        children.setdefault(run.parent, []).append(run)

    for directory, run in runs.items():
        if run.answered_by is not None:
            continue
        # Read before any run is given a child's answer, so an answer is only
        # ever passed up one level, from a run that holds it itself
        answered = [
            child
            for child in children.get(directory, ())
            if child.answered_by == child.directory
        ]
        if answered:
            last = max(answered, key=lambda child: child.directory)
            runs[directory] = dataclasses.replace(
                run,
                status=last.status,
                result=last.result,
                answered_by=last.answered_by,
            )

    return sorted(runs.values(), key=lambda run: run.path)


def varying(runs):
    """Return the config paths the runs that have a config differ in, sorted.

    See :func:`turbigen._run.paths.varying`. A run not yet solved counts, its
    config being what it will solve; one that would not read has none.
    """
    return config_paths.varying(
        config_paths.flatten(run.config) for run in runs if run.config is not None
    )


def _split_glob(pattern):
    """Return the deepest directory an absolute `pattern` names, and the rest of
    it, as a glob has to be relative. By what exists, so that a directory with
    a bracket in its name is not read as part of the glob."""
    first, *parts, last = Path(pattern).parts
    anchor = Path(first)
    while parts and (anchor / parts[0]).is_dir():
        anchor /= parts.pop(0)
    return anchor, str(Path(*parts, last))


def _hidden(part):
    """Whether a path segment names a hidden directory, not `.` or `..`."""
    return part.startswith(".") and part not in (".", "..")
