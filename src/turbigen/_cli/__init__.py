"""Command line interface.

See CLI.md in this package for the full plan. Every verb it specifies is
implemented: `design`, `report`, `run`, `iterate` and `batch`.

This module is the command line and nothing else: arguments, where each run's
directory is, logging and submission. What happens to one case --- preparing a
grid, solving it, measuring it, recovering a stored answer --- is
:mod:`turbigen._run.pipeline`, and drawing it is :func:`turbigen.post._report.write_report`.
Runs of many cases, the design loop and a characteristic sweep, are
:mod:`turbigen._run.loop`.

Two conventions are worth stating.

Everything a run says goes through the logging system, on one stream, to
stderr. Nothing here is meant to be piped -- the artefacts of a run are its
files, and the tables are for a person reading along -- so there is no second
channel to keep in order, and the console and `log_turbigen.txt` are the same
transcript. Results are ordinary `INFO` records rather than a level of their
own: the existing turbigen CLI emits its tables as *warnings*, so that raising
the level to quieten a run would not also hide them, which leaves a genuine
warning with nothing to distinguish it. There is no `--quiet` here either: the
one place a run is genuinely too loud is `iterate`, which quietens the console
by logger name on its own, and a shell already knows how to redirect.

And a run writes `output.yaml` beside the config it was given. The output
location is therefore never derived, and an input file is never overwritten
*in place* by the run that reads it -- which matters because the file written
is the *resolved* config, every default expanded, and writing that over a
hand-kept file would lose its comments to the safe loader. `-o` may read an
`output.yaml` and write its result elsewhere; only a write that lands back on
the file it read is refused. One directory is one run.

`-o` moves the whole directory rather than splitting it: the config is copied
into the workdir and the run happens there, so config and output stay together
and nothing downstream has to know. It is also what keeps replacing an answer a
rare enough thing to be worth refusing -- a variant goes somewhere new, and
`-f` is for the case where you really did mean to write over what is there.

`design` writes nothing at all, ever, so it can be used to experiment with a
design, or driven from a notebook, without leaving anything behind; everything
worth keeping comes from a verb whose output is its point.
"""

import argparse
import contextlib
import dataclasses
import functools
import logging
import sys
import weakref
from collections.abc import Callable
from pathlib import Path

import ember.convergence_history
import ember.yaml_util
import yaml

import turbigen
from turbigen import case, iterate, job
from turbigen._run import paths as config_paths
from turbigen.iterate import _loop
from turbigen.post import _report
from turbigen._run import batch, include, loop, pipeline, plugins, restart
from turbigen.config import Config
from turbigen._run.pipeline import HISTORY_NAME, OUTPUT_NAME, run_log
from turbigen.result import Result

# The modules in this package log under the turbigen logger, so configure that
# one rather than introducing a second hierarchy for the same distribution.
logger = logging.getLogger("turbigen")

# ember logs its own march -- the convergence line every n_step_log steps, the
# FMG levels, a divergence -- under its own logger, which reaches no handler of
# ours by itself. Configured here, alongside ours, because logging policy
# belongs to the program and not to the library: importing turbigen from a
# notebook or another tool leaves ember's logger exactly as that caller set it.
LOGGER_NAMES = ("turbigen", "ember")


LOG_NAME = "log_turbigen.txt"
"""What a run calls its transcript, beside everything else it wrote."""

RESTART_NAME = restart.RESTART_NAME
"""Re-exported from :mod:`turbigen._run.restart`, where the name lives so that
:func:`turbigen._run.database.nearest_field` can find a neighbour's field without
importing the CLI."""


#
# CONFIG OVERRIDES
#


def apply_overrides(data, overrides):
    """Apply ``KEY=VALUE`` overrides in place on the config dict `data`.

    Values are parsed as YAML so that types, lists and mappings all work.
    Applied before the config is built, so a mistyped key is caught by the
    strict unknown-key check rather than being silently merged in.
    """
    for item in overrides:
        key, separator, raw = item.partition("=")
        if not separator:
            raise ValueError(f"override {item!r} is not in KEY=VALUE form")
        config_paths.set_by_path(data, key, yaml.safe_load(raw))


#
# PLUMBING
#


BATCH_PREFIX = "batch_"
"""What a batch of designs is called, before its number."""

PLACEHOLDER = "%"
"""Where a number goes in a directory name `-o` was given.

One spelling, not two, so which character numbers a run is never a thing to
remember.
"""

NUMBERING_ATTEMPTS = 64
"""Times to re-ask for a free number before giving up.

Each loss means another process claimed the number first, so this bounds how
many runs can be launched into one directory at the same instant rather than
how hard anything retries. Far above any real fan-out, and finite so that a
directory nothing can be created in fails rather than spinning.
"""

DIGITS = 4
"""How wide a directory number is written.

Zero-padded so directories sort in creation order, in a shell glob and in a
file browser alike. Wider numbers still parse, so a project that runs past
9999 carries on rather than colliding.
"""


def numbered_dirs(parent, head, tail=""):
    """Return the directories under `parent` named `head` + digits + `tail`."""
    return [
        entry
        for entry in Path(parent).glob(f"{head}*{tail}")
        if entry.is_dir() and dir_number(entry, head, tail) is not None
    ]


def next_numbered_dir(parent, head, tail=""):
    """Return the next free `head`NNNN`tail` under `parent`.

    Numbering carries on from the highest that already exists rather than
    counting how many there are, so a deleted directory in the middle does not
    cause the next one to overwrite a later one. That property is why this is
    one function and not two: `batch` needs it so a lost batch cannot take a
    later batch's number, and `-o` needs it for exactly the same reason.
    """
    numbers = [
        dir_number(entry, head, tail) for entry in numbered_dirs(parent, head, tail)
    ]

    return Path(parent) / f"{head}{max(numbers, default=-1) + 1:0{DIGITS}d}{tail}"


def dir_number(entry, head, tail=""):
    """Return the number in `entry`'s name, or None if it carries none."""
    name = entry.name
    if not (name.startswith(head) and name.endswith(tail)):
        return None

    middle = name[len(head) : len(name) - len(tail)] if tail else name[len(head) :]
    try:
        return int(middle)
    except ValueError:
        # Something else living beside the numbered directories, which is not
        # ours to interpret.
        return None


def existing_batches(parent):
    """Return the batch directories already under `parent`."""
    return numbered_dirs(parent, BATCH_PREFIX)


def next_batch_dir(parent):
    """Return the batch directory to write next, under `parent`.

    Where a batch goes is not a choice, for the same reason it is not one for a
    run: it goes beside the datum that generated it. That also makes the layout
    record which datum a batch came from, which nothing else does --- the
    resolved bounds are logged, but the provenance was otherwise yours to
    remember.
    """
    return next_numbered_dir(parent, BATCH_PREFIX)


def resolve_workdir(workdir):
    """Return the directory `-o` names, numbering it if it holds a `%`.

    `-o runs/v%` is the next free `runs/vNNNN`. Without a placeholder the path
    is taken as typed, so numbering is asked for rather than imposed.

    Worth noting what this does to the rest of the CLI: a numbered workdir is
    free by construction, so it can never hold an answer, and `check_clobber`
    has nothing to refuse. Numbering and `-f` are therefore the two ways of not
    losing a run, and asking for one means never needing the other.

    **A run that fails still leaves its workdir**, holding the config it tried
    and the log saying how far it got, and a numbered one still consumes its
    number. Both are intended. The transcript of a failure is the most useful
    thing in the directory at that moment, and deleting it to keep the
    numbering tidy would throw away the evidence for the sake of the filing.
    A number is cheap; the log of the run that did not work is not.

    **The directory is created here, and that is what makes the number safe to
    hold.** Scanning says what is free and creating says it is taken; between
    the two, another process asking the same question gets the same answer.
    Two runs launched together would land on one directory and interleave
    their iterations into it, silently where their configs happened to match.
    So the number is claimed by making the directory exclusively --- an atomic
    operation --- and a loser simply asks again and takes the next one. Which
    means a caller wanting the config checked before anything appears on disk
    has to check it before calling this; see :func:`each`.
    """
    text = str(workdir)
    if PLACEHOLDER not in text:
        return Path(workdir)

    if text.count(PLACEHOLDER) > 1:
        raise ValueError(
            f"-o takes at most one '{PLACEHOLDER}', which is where the number "
            f"goes; {text!r} has {text.count(PLACEHOLDER)}."
        )

    path = Path(workdir)
    if PLACEHOLDER not in path.name:
        raise ValueError(
            f"-o can only number the last part of a path, and {text!r} puts "
            f"'{PLACEHOLDER}' higher up. Number the directory being made, not "
            "one of its parents."
        )

    head, _, tail = path.name.partition(PLACEHOLDER)

    for _ in range(NUMBERING_ATTEMPTS):
        candidate = next_numbered_dir(path.parent, head, tail)
        try:
            candidate.mkdir(parents=True)
        except FileExistsError:
            # Somebody claimed it between the scan and here. Ask again: the
            # scan reads the highest that exists, so the next answer is past
            # whatever they took.
            continue
        return candidate

    raise ValueError(
        f"Could not claim a numbered directory under {path.parent} after "
        f"{NUMBERING_ATTEMPTS} attempts. Something else is making them as "
        f"fast as they can be asked for."
    )


# Weak, so a log file handler taken off and closed is forgotten with it.
_handlers = weakref.WeakSet()

# What the banner said, kept so that a log file opened later in the run starts
# with it too: the version and start time are exactly what someone reading the
# file months afterwards needs, and by then stderr is long gone.
_banner = []


def _add_handler(handler):
    """Attach a handler to every logger we drive, remembered so it can come off."""
    handler.setFormatter(logging.Formatter("%(message)s"))
    _handlers.add(handler)
    for line in _banner:
        handler.handle(
            logging.LogRecord("turbigen", logging.INFO, __file__, 0, line, None, None)
        )
    for name in LOGGER_NAMES:
        logging.getLogger(name).addHandler(handler)


def setup_logging(verbose):
    """Send everything to stderr, at a level `verbose` sets.

    Handlers this module added are replaced rather than accumulated, so that
    calling main() more than once in a process reconfigures properly.
    logging.basicConfig would not: it is a no-op after the first call, so a
    second invocation would keep writing to the first one's stderr.
    """
    removed = set()
    for name in LOGGER_NAMES:
        target = logging.getLogger(name)
        for handler in list(target.handlers):
            if handler in _handlers:
                target.removeHandler(handler)
                removed.add(handler)
        target.setLevel(logging.DEBUG if verbose else logging.INFO)

    # Closed once every logger has let go, not while one still holds it: the
    # same handler object is shared between them.
    for handler in removed:
        if isinstance(handler, logging.FileHandler):
            handler.close()

    # Ember's log messages use Greek symbols (eps, psi, zeta) for its
    # coefficients; a console whose encoding cannot represent them --- cp1252,
    # the Windows default for a redirected stream --- would otherwise crash
    # `emit` with a UnicodeEncodeError. backslashreplace degrades to `\uXXXX`
    # instead, which is always encodable, rather than losing the log line.
    stream = sys.stderr
    if hasattr(stream, "reconfigure"):
        try:
            stream.reconfigure(errors="backslashreplace")
        except Exception:
            pass
    _add_handler(logging.StreamHandler(stream))


def load_document(config_path, args):
    """Read the config file and return the document it asks for, as a dict.

    Everything that happens before validation: plugins registered, includes
    assembled, a previous answer dropped, overrides applied. What comes back is
    what the user asked for and nothing more --- no defaults filled in. What
    is written as `input.yaml` is the `Config` built from it, with every
    default spelled out (see `_write_input`).

    Separate from `load_config` because `-o` needs the document without the
    `Config`, and because the discovery it does has to happen against the
    *original* directory: the registry is global, so a design found here is
    still registered when the copy is read back from somewhere else entirely.
    """
    config_path = Path(config_path)

    # Designs must be registered before the config is built, so that the type
    # keys it names can be resolved.
    plugins.discover(config_path.parent)

    # Includes are resolved first, so an override is the last word and applies
    # to the assembled document rather than to whichever fragment defined the
    # key it names.
    data = include.read(config_path)

    # Dropped before the overrides are applied, so that `-s result.x=1` cannot
    # reach into a previous run's answer. Re-running a case rewrites it anyway.
    data.pop(case.RESULT_KEY, None)

    # A path named by `-s` has no file to be relative to, so it is relative to
    # where it was typed. Anything the file named is absolute by now.
    apply_overrides(data, args.overrides)
    data = include.anchor(data, Path.cwd())

    return data


def load_config(config_path, args):
    """Read the config file, apply overrides, and build a Config.

    Discovery is done here rather than through `Config.from_file` because the
    overrides have to be applied to the raw dict, before it is validated.
    """
    return Config.from_dict(load_document(config_path, args))


#
# TARGETS
#
# A verb acts on one config file or on many. Many is what a job array and a
# local queue are made of, and it is also the serial loop that would otherwise
# be written in bash around every batch.
#


def targets(args):
    """Return the config files this invocation acts on.

    Every verb comes through here --- `each` for five of them and `cmd_batch`
    for itself --- so the one rule about what may be handed to turbigen is
    stated once, and applies flatly.
    """
    paths = [Path(name) for name in args.CONFIG_YAML]

    for path in paths:
        check_not_output(args, path)

    return paths


def _would_overwrite_input(args, path):
    """True if this invocation's `output.yaml` is `path` itself.

    The only reason `output.yaml` is refused as a target: a run writes it, and
    writing the *resolved* config over a hand-kept one loses its comments. That
    only happens when the write lands where the file was read.

    Without `-o` it always does --- output goes beside the input. With a `%`
    placeholder it never does: the number names a directory that does not exist
    yet, and that is checked here without resolving it, so the `%` is still
    only resolved once, later. With a literal `-o dir` the run writes
    `dir/output.yaml`, which is `path` only if `path` already lives in `dir`.
    """
    workdir = args.workdir

    if workdir is None:
        return True

    if PLACEHOLDER in str(workdir):
        return False

    return Path(workdir).resolve() == path.resolve().parent


def check_not_output(args, path):
    """Raise if running on `path` would overwrite it with the run's own output.

    `output.yaml` is the file a run writes beside the config it was given.
    Handing that file back as the config is refused when the write would land
    on it --- the default, where output sits beside input --- because the file
    written is the *resolved* config, every default expanded, and writing that
    over a hand-kept file would lose its comments to the safe loader.

    It is allowed when `-o` sends the run somewhere else: the file read and the
    file written are then different files, and nothing is lost. `report`, which
    also writes here, is covered the same way.
    """
    if path.name != OUTPUT_NAME or not _would_overwrite_input(args, path):
        return

    # Named rather than described, because the whole point is that there is
    # something else to type, and guessing at it is the user's least favourite
    # part of an error message.
    siblings = sorted(
        entry.name
        for entry in path.resolve().parent.glob("*.yaml")
        if entry.name != OUTPUT_NAME
    )

    if batch.INPUT_NAME in siblings:
        # What every solve leaves beside its answer: the config it solved
        instead = f"Run on {path.parent / batch.INPUT_NAME} instead."
    elif len(siblings) == 1:
        instead = f"Run on {path.parent / siblings[0]} instead."
    elif siblings:
        listed = ", ".join(siblings)
        instead = f"The configs beside it are: {listed}."
    else:
        # Nothing left to point at: the original was deleted, or this file was
        # copied out of its run on its own. Adopting it as an input is fine,
        # but it should be a thing you did rather than a thing that happened.
        instead = (
            "Nothing else is beside it, so copy it to another name, such as "
            "case.yaml, if you mean to adopt it as an input."
        )

    raise ValueError(f"{path} is a file turbigen wrote, not one to run on. {instead}")


def out_dirs(args, paths):
    """Return the directory each target will be worked in.

    A workdir if `-o` named one, and each config's own directory otherwise.
    Computed before anything is created, so that a refusal happens before a
    directory is made rather than after.
    """
    if workdir := args.workdir:
        return [Path(workdir)]

    return [path.resolve().parent for path in paths]


def clobbered_dirs(args, paths):
    """Return the directories whose answers this invocation would replace.

    Where each target will be worked in, except for a `chic` of a design that
    has already settled, run in place: that sweeps straight away and leaves
    the `output.yaml` beside the config alone, so what it would replace is the
    points of an earlier sweep, the `chic_*` directories already there, on
    their own or under a speedline's `speed_*`.
    """
    directories = out_dirs(args, paths)
    if args.command != "chic" or args.workdir:
        return directories

    replaced = []
    for path, directory in zip(paths, directories):
        config = load_config(path, args)
        if loop.settled_design(path, config, quiet=True) is None:
            replaced.append(directory)
        else:
            replaced += sorted(
                d
                for pattern in ("chic_*", "speed_*/chic_*")
                for d in directory.glob(pattern)
                if d.is_dir()
            )

    return replaced


def check_clobber(args, directories):
    """Raise if this invocation would replace an answer already recorded.

    One rule, whatever the number of targets: the count of paths on the
    command line is a poor proxy for how much is at stake. Anything that would
    replace an answer says so, and `-o` is how you run a variant without
    replacing one.

    Two things keep this from firing where it has no business. It is **scoped
    by capability**: a verb that offers no `--force`, and so is not marked as
    one that `solves`, cannot be destroying anything, which excludes `design` (writes nothing) and `report` (never
    removes an answer it did not reach) without naming either. And it keys on a
    recorded `result:` rather than on the file existing, because `output.yaml`
    stopped meaning "a run finished here" once `report` began writing one --- so
    plotting a batch does not then block running it.
    """
    if not args.solves or args.force:
        return

    answered = [
        directory
        for directory in directories
        if _records_an_answer(Path(directory) / OUTPUT_NAME)
    ]
    if not answered:
        return

    where = answered[0] / OUTPUT_NAME
    count = (
        "" if len(answered) == 1 else f"{len(answered)} of {len(directories)} targets, "
    )
    raise ValueError(
        f"{count}{where} already records an answer. Running here would replace "
        "it; pass -f to do that, or -o to work somewhere new."
    )


def redirect(args, paths):
    """Return the targets to act on, honouring `-o` by moving the config.

    Without `-o`, the paths as given. With one, the config is copied into the
    workdir as `input.yaml` and *that* becomes the target, so everything
    downstream --- `logging_into`, `stored_field`, `prepare` --- works on a
    directory holding both the config and its output, exactly as if the file
    had always lived there. No verb learns about the flag.

    Done this way rather than as a second output path because the colocation is
    load-bearing: `report` finds `restart.npz` beside the config, `plugins`
    walks up from it, and `iterate` and `chic` write an `input.yaml` into every
    directory they invent. A flag that split the two would break all three.
    """
    workdir = args.workdir
    if workdir is None:
        return paths

    if len(paths) > 1:
        raise ValueError(
            f"-o names one directory, but {len(paths)} config files were given. "
            "One directory is one run, so run them one at a time, or leave -o "
            "off and let each write beside itself."
        )

    # Kept for `report`, the one verb whose inputs stay where they were: it
    # draws the field beside the original and writes only its pictures here.
    args.copied_from = Path(paths[0]).resolve()

    return [_copy_into_workdir(args, paths[0], Path(workdir))]


def _copy_into_workdir(args, config_path, workdir):
    """Write `config_path` into `workdir` as `input.yaml`, and return the copy."""
    copied = _write_input(args, config_path, workdir)
    logger.info(f"Copied the config to {copied}")
    return copied


def record_input(args, config_path):
    """Write the config at `config_path` beside it as `input.yaml`, for a verb
    that solves in place.

    So that every directory a solve happened in holds an `input.yaml` saying
    what was solved, every default spelled out, whether turbigen made the
    directory or the config was the user's: re-running it repeats the run
    after a default has changed, which the config it was given need not.

    The name is turbigen's, whatever the config being run is called. One
    called `input.yaml` is rewritten as what was solved, which is the same
    file for one turbigen wrote and run as it stands, and for anything else
    -- a config written by hand under that name, or one run with `-s` -- is
    refused without `-f` by `_check_not_someone_elses`. A config of the
    user's own belongs under another name, such as `case.yaml`.

    Only for the verbs that solve, told apart as `check_clobber` tells them,
    by offering `--force`: `design` writes nothing, and `report` writes no
    answer.
    """
    if not args.solves:
        return
    _write_input(args, config_path, Path(config_path).parent)


def _write_input(args, config_path, directory):
    """Write the config at `config_path` into `directory` as `input.yaml`, and
    return its path.

    What lands there is the `Config`: includes assembled, overrides applied,
    and every default written out, as for an iteration's or a batch member's.
    Expanding the includes is not optional, because their paths resolve
    against the directory the config came from and would dangle the moment it
    moves. Baking the overrides in is what makes the directory a record of
    what was asked for rather than of what was typed, and writing the defaults
    is what lets it be re-run after one of them has changed. The config as the
    user wrote it is wherever they keep it.

    Comments do not survive, the safe loader having dropped them. That is the
    cost of a generated file, and the reason the original is left alone.
    """
    # Validated before anything is written into the directory. `each` has
    # already checked this document when a `%` was resolved -- which it must,
    # the claim creating the directory -- but a `-o` naming a path outright
    # arrives here unchecked, and either way a config that will not build has
    # no business being written anywhere.
    config = Config.from_dict(load_document(config_path, args))

    # A field it names goes down relative to where it is written, as an
    # include would, so it still names the same file from there.
    data = include.relative(config.to_dict(), directory)

    path = directory / batch.INPUT_NAME
    _check_not_someone_elses(args, path, data)

    directory.mkdir(parents=True, exist_ok=True)
    ember.yaml_util.write_yaml(data, path)
    logger.debug(f"Wrote the config being solved to {path}")

    return path


def _check_not_someone_elses(args, copied, data):
    """Raise if `copied` is a config that did not come from this invocation.

    The other guards cover `output.yaml`, which is never a target, and a
    recorded answer, which `check_clobber` refuses. Neither covers a config
    sitting in the workdir with no answer beside it yet --- an unrun batch
    member, or something being drafted --- and `-o` pointed at one would
    otherwise replace it without a word. The same goes for the `input.yaml` a solve in
    place records, beside its config or over it, which may be someone's own.

    Compared as parsed documents rather than as text, so re-running `-o` into
    the same directory after a failure is silent when the config has not
    changed, which is the case where insisting on `-f` would be noise. Anything
    that will not parse counts as different: unreadable is not the same as
    absent, and the file is somebody's either way.
    """
    if args.force or not copied.is_file():
        return

    try:
        existing = ember.yaml_util.read_yaml(copied)
    except Exception:
        existing = None

    if existing == data:
        return

    # Only a verb that solves takes --force
    remedy = (
        "pass -f to do that anyway"
        if args.solves
        else "give -o another directory, or one ending in % for a new one each time"
    )
    raise ValueError(
        f"{copied} is not the config about to be solved there, every default "
        f"written out, and {batch.INPUT_NAME} is where turbigen records that. "
        f"Writing it would lose whatever it says; {remedy}. "
        f"Keep a config of your own under another name, such as case.yaml, "
        f"and turbigen writes {batch.INPUT_NAME} beside it."
    )


def each(args, one):
    """Run `one(args, config_path)` for every target, or submit them all.

    Returns the worst exit code any target reached, so a run over several
    reports failure if any of them failed and a script need not parse the log.
    A solve that did not converge is a 2 and the next target still runs: a
    diverged march is an answer about that design, not a reason to doubt the
    rest.

    **An exception stops the whole invocation, deliberately.** A config that
    will not load, a design that will not close, a mesh that cannot be built:
    these say the set of configs is wrong rather than that one member of it is
    unlucky, and the ones behind it are likely wrong the same way. Better to
    stop while the message is still on the screen than to bury it under the
    thirty that followed and have it found tomorrow.

    Two consequences to know about. The targets after the failure do not run,
    so a serial sweep is resumed by fixing the config and running the rest ---
    which `output.yaml` makes safe, the finished ones refusing to be redone.
    And `--queue` does not behave this way: it submits every path without
    loading any but the first, so the same command queued gets answers for the
    good members. That is the difference between validating locally and handing
    work to a scheduler, not an inconsistency to be ironed out.
    """
    paths = targets(args)

    # Settled once, here, rather than wherever the workdir is next wanted: a
    # `%` is resolved by looking at what exists, so asking twice invites two
    # answers. Written back onto the arguments so that everything downstream
    # sees the directory that was chosen, the same way `logging_into` records
    # where a verb wrote.
    if args.workdir is not None:
        # Before the workdir is resolved, because resolving a `%` now *makes*
        # the directory in order to claim its number -- so a config with a typo
        # in it has to fail here, or it would leave an empty numbered directory
        # behind and consume a number to say nothing. `_copy_into_workdir`
        # validates again on the document it actually writes; this is the same
        # check moved early, not a second opinion.
        for path in paths:
            config = Config.from_dict(load_document(path, args))
            # A `restart:` naming a field that is not there too, unless the
            # job is queued to wait on another, which may be what leaves it:
            # the run checks again when it starts.
            if not _waits(args):
                resolve_restart(config)

        args.workdir = str(resolve_workdir(args.workdir))

    # Checked against where the work will land, and before `redirect` creates
    # anything there.
    _check_queue_options(args)
    check_clobber(args, clobbered_dirs(args, paths))

    paths = redirect(args, paths)

    if args.queue:
        return submit_targets(args, paths)

    status = 0
    for path in paths:
        if len(paths) > 1:
            logger.info(f"--- {path}")
        # As each target starts rather than all of them first, so that one
        # that will not build stops the ones behind it, not the ones before.
        # A queued target records its own when the job runs it.
        if args.workdir is None:
            record_input(args, path)
        status = max(status, one(args, path))

    return status


#
# SUBMISSION
#


def _after(args):
    """Return the job ids --after names, however many times and however
    comma-separated it was given."""
    given = args.after or ()
    return tuple(job_id for value in given for job_id in value.split(",") if job_id)


def _waits(args):
    """Return whether this invocation is being queued to start after another
    job."""
    return bool(args.queue and _after(args))


def _check_queue_options(args):
    """Refuse --parsable and --after without --queue, there being no job to
    report or to hold back."""
    if args.queue:
        return
    if args.parsable:
        raise ValueError("--parsable reports what --queue submitted, so it needs -Q.")
    if _after(args):
        raise ValueError("--after holds back what --queue submits, so it needs -Q.")


def submit(config, paths, verb, options=(), parsable=False, after=()):
    """Send every path to the queue `config` names, and run none of them.

    The `job:` section says *how* to submit and `--queue` says *whether*, so
    submission is never implied by a config file: a run never re-executes
    itself inside a job, and no entry point needs a flag to stop it.
    """
    if config.job is None:
        raise ValueError(
            "--queue needs a job: section saying where to submit, as in "
            "'job: {type: slurm, hours: 4}'."
        )

    tasks = [
        job.Task(config=path, name=Path(path).resolve().parent.name) for path in paths
    ]

    submitted = config.job.submit(tasks, verb, options, after)

    # With --parsable, each config's job and run directory on stdout, one to
    # a line, everything else being on stderr, so a script can wait on it and
    # find what it will leave: read -r JOB DIR < <(turbigen run -Q ...)
    if parsable:
        for done in submitted:
            for job_id, path in done.jobs:
                print(f"{job_id} {Path(path).resolve().parent}", flush=True)

    return 0


def submit_targets(args, paths):
    """Submit this invocation's own targets, as the verb that was typed."""
    # The queue is read from the first target only. Which one to use is a
    # property of where you are, so a batch whose members disagreed about it
    # would be describing something that cannot happen.
    return submit(
        load_config(paths[0], args),
        paths,
        args.command,
        task_options(args),
        args.parsable,
        _after(args),
    )


def batch_verb(config):
    """Return the verb a submitted batch should be run as.

    `iterate` when the datum says how to iterate, `run` otherwise. Inferred
    from the key rather than asked for, the same way the depth of a design
    is set by what the config contains --- and the inference matters, because
    a batch submitted as `run` builds an archive `database` reads back as
    empty: a sample must have converged *and* have its errors inside their
    tolerances, which is what iterating is for.

    Logged, so that "why did this iterate" and "why did this not" are both
    answerable from the batch's own log file.
    """
    verb = "iterate" if config.iterate.correct else "run"

    reason = (
        "an iterate: key naming what to correct"
        if config.iterate.correct
        else "nothing to correct"
    )
    batch.logger.info(f"Submitting as '{verb}': the datum has {reason}.")

    return verb


def task_options(args):
    """Return the flags a submitted invocation must carry, as command line.

    Everything that changes what a run *does*, and nothing that decides where
    it happens. `--queue` is consumed here, and `-o` has already had its whole
    effect: the paths being submitted are the copies in the workdir, so passing
    it on would redirect a config that is already there.

    `--force` **is** carried, unlike the two above. Replacing an answer needs
    saying wherever the run actually happens, and a submitted job re-checks on
    the cluster: without this a queued re-run would refuse itself, hours later
    and out of sight.

    Rebuilt from the parsed arguments rather than by editing `sys.argv`, so an
    option written any of the ways argparse accepts it comes out in one form.
    """
    options = []

    if args.force:
        options.append("--force")

    for override in args.overrides:
        options += ["-s", _anchored_override(override)]

    if args.verbose:
        options.append("-v")

    if args.svg:
        options.append("--svg")

    if args.grid:
        options.append("--grid")

    if args.no_report:
        options.append("--no-report")

    # In place of `-o`, so a queued iterate or chic still promotes its settled
    # design's config over the copy, as it would have run here.
    if is_copy(args):
        options.append("--copied")

    return options


def _anchored_override(override):
    """Return `override` with a relative path it sets made absolute.

    A path named by `-s` is relative to where it was typed, and a queued job
    runs somewhere else, so it goes to the queue absolute. Every other override
    passes through as typed.
    """
    key, _, raw = override.partition("=")
    if key.split(".")[0] not in {path[0] for path in include.PATH_KEYS}:
        return override

    typed = value = yaml.safe_load(raw)
    for part in reversed(key.split(".")):
        value = {part: value}

    anchored = include.anchor(value, Path.cwd())
    for part in key.split("."):
        anchored = anchored[part]
    if anchored == typed:
        return override

    # A whole mapping, `database={path: ...}`, on the one line it was typed on
    if isinstance(anchored, dict):
        anchored = yaml.safe_dump(anchored, default_flow_style=True, width=float("inf"))
    return f"{key}={anchored.strip()}"


def is_copy(args):
    """Return whether the config being run is the copy `-o` made of one.

    Directly, with `-o` on this command line, or on the one that submitted
    this job and made the copy before it was queued.
    """
    return args.workdir is not None or args.copied


#
# VERBS
#


@dataclasses.dataclass(frozen=True)
class Verb:
    """A command that runs each config file it is given, one at a time."""

    name: str
    """What is typed after `turbigen`."""

    one: Callable
    """``one(args, config_path)``, returning an exit code for that config."""

    help: str
    """One line, for the command list in `turbigen --help`."""

    description: str
    """The paragraph at the top of `turbigen <name> --help`."""

    flags: tuple[Callable, ...] = ()
    """The `_add_*_argument` functions giving this command its options."""

    needs: tuple[str, ...] = ()
    """Keys of :data:`REQUIREMENTS` a config must satisfy, checked in order."""

    quiet: bool = False
    """Keep the per-run tables off the console, unless `-v` or `--queue`."""


REQUIREMENTS = {
    "solver": (
        lambda config: config.solver is not None,
        "needs a solver: section in the config file.",
    ),
    "iterate": (
        lambda config: bool(config.iterate.correct),
        (
            "needs an iterate: key with a correct: list saying what to correct; "
            "without one, use 'run'."
        ),
    ),
    "chic": (
        lambda config: config.chic is not None,
        "needs a chic: section saying how far to step and how finely to pin the limit.",
    ),
}
"""What a command can require of a config, and the message when it is missing."""


def require(config, command):
    """Raise unless `config` has every section the command `command` needs."""
    (verb,) = (verb for verb in VERBS if verb.name == command)
    for need in verb.needs:
        satisfied, message = REQUIREMENTS[need]
        if not satisfied(config):
            raise ValueError(f"The '{command}' command {message}")


def _dispatch(verb, args):
    """Run `verb` over every config file named, or submit them all."""
    # Once for the invocation rather than once per target: the filter is added
    # to the console handler, and adding it again for every config in a batch
    # would stack a dozen copies of the same test.
    if verb.quiet and not args.verbose and not args.queue:
        _quieten_the_runs()

    return each(args, verb.one)


def _design_one(args, config_path):
    """Design one config file, writing nothing.

    The one verb that is pure, always. Everything up to and including blade
    geometry is computation on numpy arrays, so this is what you run while
    changing a number and watching the tables move, and it must be safe to run
    anywhere without leaving anything behind. Anything worth keeping comes from
    `report`, which is the verb whose output is its point.
    """
    config = load_config(config_path, args)

    # Resolved here too, so that the tables `design` prints describe the same
    # machine `run` would solve. Nothing is written, which is the verb's whole
    # promise: the resolved config is used and discarded.
    config = _loop.resolve(config)

    machine = config.design()
    run_log.info(machine.to_string())

    # The same table `run` prints last, off the same `backward()` -- but with
    # no CFD to mix out, there is no actual to set beside the nominal, so it
    # comes back one column narrower. See `design_variable_string`.
    try:
        run_log.info(pipeline.design_variable_string(config, Result(machine=machine)))
    except Exception as err:
        logger.warning(f"Could not print design variables: {err}")

    return 0


def resolve_restart(config):
    """Return the flow field `config` starts from, or None for the guess.

    Its `restart:`, which reading the config has already made absolute. A field
    named but not there is an error rather than a quiet start from the
    meridional guess, whose answer differs.
    """
    if config.restart is None:
        return None

    restart_path = Path(config.restart)
    if not restart_path.is_file():
        raise ValueError(
            f"No flow field at {restart_path} to restart from, as the config's "
            "restart: names. Set restart: null to start from the guess."
        )
    return restart_path


def _report_one(args, config_path):
    """Draw one config file, using whatever a run has already left beside it.

    Everything the case supports and nothing it does not: a mean line alone
    gives the geometry pages, a `mesh:` section adds the grid, and a flow field
    left by a previous run turns those into a picture of the solution. Each
    standard processor draws nothing when what it needs is absent, so there is
    no mode to select and no flag to remember.

    Re-plotting is therefore the same command as plotting. A run leaves its
    cuts beside the config, and when they were cut from the same design the
    report draws from them and meshes nothing; otherwise it re-meshes, which
    costs seconds against the minutes of the march it stands in for.

    The resolved config is written too, which is the one thing a report leaves
    that is not a picture. It is also the only way to get one without paying
    for a solve, `design` having promised to write nothing at all.

    With `-o`, `config_path` is the copy in the workdir, but the field and the
    history are still read from beside the config named on the command line:
    `-o` moves where a report writes, not what it draws. The workdir is not
    made self-contained, so a later report of the copy draws geometry and mesh
    only, which is the same rule applied again.
    """
    source = Path(args.copied_from or config_path)

    with logging_into(args, config_path) as out_dir:
        config = load_config(config_path, args)

        field = pipeline.stored_field(source)
        config, machine, cut = pipeline.prepare_report(config, field, source)

        # Looked for whether or not there is a field to go with it: a history
        # beside the config means a run happened here, and its convergence page
        # is worth drawing either way.
        history = pipeline.read_history(source.parent / HISTORY_NAME)

        answer = pipeline.reconstruct(config, machine, cut, history, field)

        result = answer or Result(machine=machine, cuts=cut, history=history)

        # The loop is drawn from what the run recorded, as its answer is kept
        # when it cannot be reproduced: the history of how the design got here
        # is a record, not something drawing again could recompute
        _report.write_report(
            [(config, result)],
            out_dir,
            svg=args.svg,
            history=loop.recorded_trajectory(source.parent),
        )
        _write_report_output(config, answer, out_dir, ran=source.parent / OUTPUT_NAME)

    return 0


def _write_report_output(config, answer, out_dir, ran=None):
    """Write the resolved config, and the answer if this report reached one.

    **A report never removes a `result:` that is already there.** With an
    answer it writes one indistinguishable from the run's own; without one it
    writes the config alone -- unless that would drop an answer already on
    disk, in which case it writes nothing and says so.

    That last case is the whole reason this is not simply `_write_output`. A
    config edited since it was run still draws perfectly well, and re-plotting
    it must not be the thing that discards the answer being re-plotted.

    `ran` is the `output.yaml` holding the record of the solve that made the
    field, beside the field rather than in `out_dir` when `-o` moved the report.
    """
    path = out_dir / OUTPUT_NAME

    if answer is not None:
        answer = _with_run_record(ran or path, answer)
        case.write(path, config, answer)
        run_log.info(f"Wrote resolved configuration and its answer to {path}")
        return path

    if _records_an_answer(path):
        logger.warning(
            f"Leaving {path} as it is: this report reached no answer of its "
            "own, and the one recorded there is not this report's to discard."
        )
        return None

    case.write(path, config)
    run_log.info(f"Wrote resolved configuration to {path}")
    return path


def _with_run_record(path, answer):
    """Return `answer` with the record of what ran the solve kept from the
    result already at `path`.

    A report measures the field again but runs nothing, so it has no run of
    its own to record, and writing over the one that made the field would
    lose who ran it and how long it took.
    """
    if answer.run or not path.is_file():
        return answer

    try:
        _, stored = case.read(path, design=False)
    except Exception as err:
        logger.warning(f"Could not read the run record in {path}: {err}")
        return answer

    if stored is None or not stored.run:
        return answer
    return dataclasses.replace(answer, run=stored.run)


def _records_an_answer(path):
    """Return whether `path` is a case file that already holds a result."""
    if not path.is_file():
        return False

    try:
        _, result = case.read(path, design=False)
    except Exception as err:
        # Unreadable is not the same as empty, and overwriting a file we cannot
        # parse is exactly the mistake this guard exists to prevent.
        logger.warning(f"Could not read the answer already in {path}: {err}")
        return True

    return result is not None


def _run_one(args, config_path):
    """Solve one config file, writing everything beside it."""
    with logging_into(args, config_path) as out_dir:
        config = load_config(config_path, args)

        require(config, args.command)

        if args.svg and args.no_report:
            raise ValueError(
                "--svg writes figures and --no-report draws none; give one or the other."
            )

        result = pipeline.solve(
            config,
            out_dir,
            resolve_restart(config),
            svg=args.svg,
            soft=True,
            retry=True,
            keep_grid=args.grid,
            report=not args.no_report,
        )

    # Non-zero on a failed solve, so a script driving a sweep can tell without
    # parsing the log. Everything written above is still written: a diverged
    # run is exactly the one whose output someone needs to look at.
    return 0 if result.converged else 2


def _iterate_one(args, config_path):
    """Iterate one config file, keeping every iteration beside it."""
    with logging_into(args, config_path) as out_dir:
        config = load_config(config_path, args)

        require(config, args.command)

        # Only a config -o copied, here or before it was queued, is turbigen's
        # to replace with the settled design's.
        _, result, converged, _ = loop.converge_design(
            config,
            out_dir,
            resolve_restart(config),
            promote_input=is_copy(args),
            keep_grid=args.grid,
            report=not args.no_report,
        )

        # The answer, on a console that has been shown only the iteration
        # table. Not for a march that blew up, whose mixed-out mean line is
        # whatever its NaNs averaged to and would read as a result.
        if result is not None and result.converged and result.mixed_out is not None:
            iterate.logger.info(result.mixed_out.to_string())

    return 0 if converged else 2


def _chic_one(args, config_path):
    """Sweep one config file, keeping every point beside it."""
    with logging_into(args, config_path) as out_dir:
        config = load_config(config_path, args)

        require(config, args.command)

        previous = resolve_restart(config)

        config, design = loop.settled_design(config_path, config) or (config, None)
        if design is None and not config.chic.solve_datum:
            config, design = loop.restarted_design(config, previous)
        points, _ = loop.characteristic(
            config,
            out_dir,
            previous,
            design,
            is_copy(args),
            keep_grid=args.grid,
            report=not args.no_report,
        )

    # The sweep did its job whenever it bracketed something, which is what the
    # verb is for -- a point that refused to converge is the answer here rather
    # than a failure, unlike every other verb.
    return 0 if any(point.converged for point in points) else 2


def cmd_batch(args):
    """Write configs covering the design space, ready to be run."""
    paths = targets(args)
    if len(paths) > 1:
        raise ValueError(
            "The 'batch' command covers one design space, so it takes one "
            "config file as its datum."
        )

    _check_queue_options(args)
    config = load_config(paths[0], args)

    if config.batch is None:
        raise ValueError(
            "The 'batch' command needs a batch: section saying which design "
            "variables to vary, and between what bounds or at what values."
        )
    # Checked before anything is created, so a misspelled variable does not
    # leave an empty batch behind and burn a number on its way out.
    config.batch.check(config)
    _check_grid_options(args, config.batch)
    _check_edges_options(args, config.batch)
    _check_fill_options(args, config.batch)

    # Scanned before the new batch directory exists, so it cannot count itself.
    # A batch is never written into, only beside, so nothing can be lost.
    datum_dir = paths[0].resolve().parent

    start = 0
    taken = None
    if args.carry_on or args.fill:
        start = batch.next_index(existing_batches(datum_dir))
        batch.logger.info(f"Carrying on from index {start}.")
    if args.fill:
        taken = batch.taken_points(existing_batches(datum_dir), config.batch)

    out_dir = _open_batch(args, datum_dir)

    members = []
    for index, member in batch.generate(config, args.number, start, args.edges, taken):
        member_path = out_dir / batch.member_name(index)
        # A member is a directory, because one directory is one run: it is what
        # gives every member an `output.yaml` of its own to be run into.
        member_path.parent.mkdir(parents=True, exist_ok=True)
        member.to_file(member_path)
        members.append(member_path)

    batch.logger.info(f"Wrote {len(members)} design(s) to {out_dir}")

    if args.queue:
        submit(
            config,
            members,
            batch_verb(config),
            parsable=args.parsable,
            after=_after(args),
        )

    # The one thing this verb puts on stdout, everything else being on stderr.
    # A numbered batch cannot be named in advance, so without it a script has
    # no way to find what it just made: BATCH=$(turbigen batch case.yaml).
    # With --parsable the member lines name it already, and a bare directory
    # among them would be a line of another shape.
    if not args.parsable:
        print(out_dir, flush=True)

    return 0


def _check_grid_options(args, spec):
    """Refuse the options a grid of named values cannot honour.

    Both are properties of a *sequence*, and a grid is not one: its count is
    the product of what it names, and a finite product has no tail to carry on
    from. Refused rather than ignored, and refused here rather than inside
    `generate`, so that a batch number is not burned before the complaint.
    """
    if not spec.is_grid():
        return

    if args.number is not None:
        raise ValueError(
            "A batch: section with values: runs every combination of them, so "
            "there is no -n to choose. Use bounds: to draw a chosen number of "
            "designs from a box."
        )

    if args.carry_on:
        raise ValueError(
            "A batch: section with values: is already the whole grid, so there "
            "is nothing to --continue. Widen values: and write another batch."
        )


def _check_edges_options(args, spec):
    """Refuse ``--edges`` where it does not apply, before a number is burned.

    Like :func:`_check_grid_options`, and for the same reason: the surface of
    the box is a closed set drawn from `bounds:` alone, so it has no `-n` to
    size it and no tail to `--continue`, and there is nothing for it to walk
    when the section names its points with `values:`.
    """
    if args.edges is None:
        return

    if spec.is_grid():
        raise ValueError(
            "--edges walks the surface of a bounds: box; this batch: section "
            "names its points with values:. Give bounds: instead."
        )

    if args.number is not None:
        raise ValueError(
            "--edges sizes the batch from the box surface, so there is no -n "
            "to choose as well."
        )

    if args.carry_on:
        raise ValueError(
            "--edges is the whole surface of the box, a closed set, so there "
            "is nothing to --continue."
        )

    if args.edges < 2:
        raise ValueError(
            f"--edges is {args.edges}; it takes at least 2, the two ends of each bound."
        )


def _check_fill_options(args, spec):
    """Refuse ``--fill`` where it does not apply, before a number is burned.

    Filling draws from the `bounds:` box, so it has nothing to draw from when
    the section names its points with `values:`, and the surface of the box is
    a different set of points altogether. It always
    carries on past the batches already beside the datum, so ``--continue``
    with it is allowed and changes nothing.
    """
    if not args.fill:
        return

    if spec.is_grid():
        raise ValueError(
            "--fill draws points from a bounds: box; this batch: section "
            "names its points with values:. Give bounds: instead."
        )

    if args.edges is not None:
        raise ValueError(
            "--fill draws points between the runs already made, and --edges "
            "runs the surface of the box. Choose one."
        )


def _quieten_the_runs():
    """Keep the per-run tables and the march off the console while iterating.

    An iterate is tens of runs, and printing each one in full buries the few
    lines that describe the iteration itself. Filtered by logger name on the
    console handler alone, so `log_turbigen.txt` still holds every run
    complete; raising the level instead would lose the detail from the log
    file as well as from the screen.

    Warnings and errors are never filtered, whoever emits them.
    """

    def quiet(record):
        if record.levelno >= logging.WARNING:
            return True
        return not record.name.startswith(("turbigen.run", "ember"))

    for handler in _console_handlers():
        handler.addFilter(quiet)


def _console_handlers():
    """Return the stderr handlers this module attached, without the log file."""
    seen = {}
    for name in LOGGER_NAMES:
        for handler in logging.getLogger(name).handlers:
            if handler in _handlers and not isinstance(handler, logging.FileHandler):
                seen[id(handler)] = handler
    return list(seen.values())


@contextlib.contextmanager
def logging_into(args, config_path):
    """Yield where this verb writes for `config_path`, teeing the log into it.

    Beside the config, always: the location is never derived and never typed,
    and a verb that writes has nowhere else it could sensibly put things.

    The handler comes off again at the end, so a batch of targets leaves one
    complete transcript in each of their directories rather than every run
    after the first appending to the first one's file.
    """
    out_dir = Path(config_path).resolve().parent

    # Recorded on the arguments so that main() can name it again at the end,
    # where it is most use: a long run scrolls its first line out of sight.
    args.out_dir = out_dir

    # Explicit encoding rather than the platform default (cp1252 on Windows):
    # this file is turbigen's own artifact, read back by a text editor, not by
    # whatever console produced it, so it should always be UTF-8.
    handler = logging.FileHandler(out_dir / LOG_NAME, encoding="utf-8")
    _add_handler(handler)
    logger.info(f"Output directory: {out_dir}")

    try:
        yield out_dir
    except Exception:
        # Logged here rather than left to `main`, which does log it but only
        # after this handler has been taken away in the `finally` below --- so
        # the traceback would reach the console and never the file sitting in
        # the workdir beside the run that failed. A directory whose log stops
        # mid-iteration saying nothing is the one case where the transcript was
        # most wanted, and re-raising leaves the exit status to `main` as
        # before.
        logger.exception("The run failed, and stopped here")
        raise
    finally:
        for name in LOGGER_NAMES:
            logging.getLogger(name).removeHandler(handler)
        handler.close()


def _open_batch(args, datum_dir):
    """Create and return the directory a batch of designs is written into.

    Numbered rather than named, because a batch is many designs and hours of
    solving to come: writing into an existing one would destroy work, where a
    single run written over a single run is a recoverable mistake.
    """
    out_dir = next_batch_dir(datum_dir)
    out_dir.mkdir(parents=True)
    args.out_dir = out_dir
    _add_handler(logging.FileHandler(out_dir / LOG_NAME, encoding="utf-8"))
    logger.info(f"Output directory: {out_dir}")
    return out_dir


#
# ENTRY POINT
#


def cmd_serve(parser, args):
    """Browse, or export, the runs under ``args.directory``."""
    from turbigen._cli import serve

    if args.embed and not args.export:
        parser.error("--embed says how to --export, so it needs that too")
    if args.rst and not args.export:
        parser.error("--rst says how to --export, so it needs that too")
    if args.embed and args.rst:
        parser.error("--rst always puts a run in its page, so --embed adds nothing")

    if args.rst:
        paths = serve.export_rst(args.directory, args.export)
        print(f"Wrote {len(paths)} snippets to {args.export}.")
    elif args.export:
        serve.export(args.directory, args.export, embed=args.embed)
    else:
        serve.serve(args.directory, args.port, args.host)
    return 0


def _make_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "CONFIG_YAML",
        nargs="+",
        help=(
            "one or more configuration files in yaml format; several are run "
            "one after another"
        ),
    )
    common.add_argument(
        "-s",
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "override a config value; the value is parsed as YAML and the key "
            "is dotted, with integer segments indexing into lists, e.g. "
            "-s mean_line.psi=1.8 (repeatable)"
        ),
    )
    common.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="output more diagnostic information on stderr",
    )
    parser = argparse.ArgumentParser(
        prog="turbigen",
        description=(
            "A design system for compressors and turbines, based on "
            "computational fluid dynamics. Each command carries the design one "
            "stage further through the pipeline."
        ),
    )
    # Every option some verb lacks, at the value it takes when not given, so
    # code shared between the verbs reads each one plainly. `out_dir` and
    # `copied_from` are not options but are written onto the arguments as a
    # verb runs. `solves` is set by `--force`, the mark of a verb that records
    # an answer.
    parser.set_defaults(
        workdir=None,
        copied=False,
        copied_from=None,
        out_dir=None,
        force=False,
        solves=False,
        queue=False,
        parsable=False,
        after=None,
        svg=False,
        grid=False,
        no_report=False,
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {turbigen.__version__}",
    )

    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for verb in VERBS:
        sub = commands.add_parser(
            verb.name,
            parents=[common],
            help=verb.help,
            description=verb.description,
        )
        for add_flag in verb.flags:
            add_flag(sub)
        sub.set_defaults(func=functools.partial(_dispatch, verb))

    batch_ = commands.add_parser(
        "batch",
        parents=[common],
        help="write configs covering a design space, ready to be run",
        description=(
            "Write one config per design over the design variables the batch: "
            "section names. With bounds:, designs are drawn from a Sobol' "
            "sequence over the box; with values:, the batch is every "
            "combination of the values named, which is the parameter study a "
            "shell loop over --set cannot write. Points that cannot be "
            "designed are skipped, so no cluster time is spent finding that "
            "out. Nothing is run unless --queue asks for it. The batch is "
            "written beside the datum config, in the next free batch_NNNN, "
            "whose path is printed on stdout."
        ),
    )
    batch_.add_argument(
        "-n",
        "--number",
        type=int,
        default=None,
        metavar="N",
        help=(
            f"how many designs to draw from bounds: (default "
            f"{batch.DEFAULT_NUMBER}; Sobol' balance holds at powers of two). "
            "Not for values:, whose count is the product of what it names"
        ),
    )
    batch_.add_argument(
        "--edges",
        type=int,
        default=None,
        metavar="N",
        help=(
            "instead of drawing from bounds:, run the surface of the box: the "
            "N-level grid over it, keeping only points with a coordinate at a "
            "bound. bounds: only, and not with -n or --continue"
        ),
    )
    batch_.add_argument(
        "--fill",
        action="store_true",
        help=(
            "draw the next -n points in sequence, skipping those near a "
            "member of the batches already beside the datum config, so the "
            "gaps between them are filled, such as the margin a widened bound "
            "adds; bounds: only, and implies --continue"
        ),
    )
    _add_queue_argument(batch_)
    batch_.add_argument(
        "--continue",
        dest="carry_on",
        action="store_true",
        help=(
            "extend the batches already beside the datum config, starting "
            "after the highest member index they hold; bounds: only"
        ),
    )
    batch_.set_defaults(func=cmd_batch)

    serve_ = commands.add_parser(
        "serve",
        help="browse the runs under a directory in a web browser",
        description=(
            "Serve a page listing every run under DIR, with each run's plots, "
            "output and log, to open in a web browser. With --export, copy the "
            "page and the runs' files into a directory a static web host "
            "serves instead, and exit."
        ),
    )
    serve_.add_argument("directory", nargs="?", default=".", help="where to look")
    serve_.add_argument("--port", type=int, default=8000)
    serve_.add_argument(
        "--host",
        default="127.0.0.1",
        help="address to bind; the default is reached through an ssh tunnel",
    )
    serve_.add_argument(
        "--export",
        metavar="OUT",
        help="write the page and each run's report, output.yaml and log into "
        "OUT, laid out as under DIR, for a static web host, then exit; "
        "exporting again copies only what changed",
    )
    serve_.add_argument(
        "--embed",
        action="store_true",
        help="with --export, put the runs' files inside index.html rather than "
        "beside it, so the page opens from disk with no web host; for a few "
        "runs, as it is all read at once",
    )
    serve_.add_argument(
        "--rst",
        action="store_true",
        help="with --export, write for each run a snippet of reStructuredText to "
        "include in a page of Sphinx documentation, and the script and styles "
        "that draw its plots, instead of the browser",
    )
    serve_.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="output more diagnostic information on stderr",
    )
    serve_.set_defaults(func=functools.partial(cmd_serve, serve_))

    return parser


def _add_force_argument(parser):
    """Add --force, which allows a run to replace an answer already recorded.

    Only on the verbs that solve, which it marks as such by `solves`.
    `check_clobber` and `record_input` treat a verb without that mark as
    having nothing to destroy, so adding this to a verb that writes no answer
    would switch a guard on rather than off.
    """
    parser.set_defaults(solves=True)
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help=(
            f"replace an answer already recorded in {OUTPUT_NAME} here; "
            "without it, a directory that has been run refuses to be run again"
        ),
    )


def _add_svg_argument(parser):
    """Add --svg, for the two verbs that draw one case.

    `design` has no figures to write, and `iterate` and `chic` draw a directory
    of runs rather than a case, which is not what a document places. A flag
    rather than a config key, because how a report is consumed is a property of
    who is reading it, not of the machine being designed: one config feeds both
    a person opening post.pdf and a page placing the figures individually.
    """
    parser.add_argument(
        "--svg",
        action="store_true",
        help=(
            "also write each figure as its own SVG beside post.pdf, named "
            "after the post-processor that drew it, for embedding one at a time"
        ),
    )


def _add_report_argument(parser):
    """Add --no-report, for the verbs that solve.

    A flag rather than a config key for the same reason as --svg: whether
    anyone will open the figures is a property of who is running the case, not
    of the machine. Drawing is most of what a report costs on a small case, and
    a sweep or a script reading `output.yaml` needs none of it. What the plots
    would show is still saved, so `report` or the run browser can draw them
    later without solving again.
    """
    parser.add_argument(
        "--no-report",
        action="store_true",
        help=(
            "draw no post.pdf, saving only what it would plot to "
            f"{_report.POST_DATA_NAME}; 'report' draws it later"
        ),
    )


def _add_grid_argument(parser):
    """Add --grid, for the verbs that solve.

    A flag rather than a config key for the same reason as --svg: keeping the
    mesh is about what reads the run afterwards, not the machine being
    designed. Without it the grid is written only for a march that fell over.
    """
    parser.add_argument(
        "--grid",
        action="store_true",
        help=(
            f"also write the whole grid to {pipeline.GRID_NAME}, gzipped, "
            "whether or not the solve converged"
        ),
    )


def _add_out_dir_argument(parser):
    """Add -o, which runs a config in a directory of its own.

    A redirection of the target rather than a second output path: the config is
    copied into the workdir and the run happens there, so config and output
    stay in one directory. That is what the rest of the system assumes.
    """
    # argparse runs %-formatting over help text, so the placeholder has to be
    # doubled to survive being printed.
    shown = PLACEHOLDER * 2

    parser.add_argument(
        "-o",
        "--out-dir",
        dest="workdir",
        metavar="DIR",
        help=(
            "work in DIR instead of beside the config: the config is copied "
            f"there as {batch.INPUT_NAME}, with its includes expanded, any "
            "--set applied and every default written out, and everything the "
            "run writes lands there. This is "
            "how to try a variant without replacing the answer you already "
            f"have. A '{shown}' in the last part of DIR is replaced by the next "
            f"free number, so -o runs/v{shown} writes runs/v0000, then "
            "runs/v0001"
        ),
    )

    # What a submission passes on in place of -o: the copy has already been
    # made, so the job must not make it again, but it must still know the
    # config it was handed is turbigen's own and so its to replace.
    parser.add_argument("--copied", action="store_true", help=argparse.SUPPRESS)


def _add_queue_argument(parser):
    """Add --queue, for the verbs that cost enough time to be worth queueing.

    A flag rather than a config key deciding it, so submission is never implied
    by a file: the key says how, this says whether.
    """
    parser.add_argument(
        "-Q",
        "--queue",
        action="store_true",
        help=(
            "submit to the queue named by the job: section instead of running "
            "here; every config becomes one submission"
        ),
    )
    parser.add_argument(
        "--parsable",
        action="store_true",
        help=(
            "with --queue, print each submitted config's job id and run "
            "directory on stdout, one 'JOBID DIR' to a line"
        ),
    )
    parser.add_argument(
        "--after",
        action="append",
        metavar="JOBID",
        help=(
            "with --queue, start only once each of these jobs has finished "
            "successfully; repeat it or separate ids with commas"
        ),
    )


VERBS = (
    Verb(
        "design",
        _design_one,
        help="design the mean line and print it, writing nothing",
        description=(
            "Design the mean line and geometry from a configuration file and "
            "print them. Nothing is ever written, so this is what to run while "
            "changing a number and watching the tables move. Use 'report' for "
            "figures."
        ),
    ),
    Verb(
        "report",
        _report_one,
        help="draw a case, using whatever a run has left beside it",
        description=(
            "Design the machine, mesh it if the config says how, pick up any "
            f"{RESTART_NAME} a previous run left beside the config, and write "
            f"post.pdf and {OUTPUT_NAME}. Each standard plot draws nothing when "
            "what it needs is absent, so a mean-line design gives the geometry "
            "pages and a solved case gives the flow. Re-plotting a finished run "
            "is therefore the same command, with no flag between them. The "
            f"{OUTPUT_NAME} carries an answer only when the stored field is "
            "stamped as this design's solution, and a report never removes one "
            "it cannot reproduce. With -o the outputs go to DIR instead, while "
            f"the {RESTART_NAME} and history are still read from beside the "
            "config given. The grid itself is never written, because how "
            "a mesh is serialised is a property of the solver that will read it."
        ),
        flags=(_add_out_dir_argument, _add_svg_argument),
    ),
    Verb(
        "run",
        _run_one,
        help="design, mesh and solve, then report",
        description=(
            "Design the machine from a configuration file, mesh it, apply "
            "boundary conditions and an initial guess, and solve. Everything "
            f"is written beside the config, in {OUTPUT_NAME} and its "
            "companions. Exits 2 if the solver did not converge, having "
            "written its output anyway."
        ),
        flags=(
            _add_force_argument,
            _add_out_dir_argument,
            _add_queue_argument,
            _add_svg_argument,
            _add_grid_argument,
            _add_report_argument,
        ),
        needs=("solver",),
    ),
    Verb(
        "iterate",
        _iterate_one,
        help="run repeatedly, moving the design onto its own solution",
        description=(
            "Solve the machine, measure how far its design is from what the "
            "flow actually did, correct the design, and solve again. Each "
            "iteration is an ordinary run in a directory of its own beside the "
            "config. Once the design settles, the last iteration's results "
            "move up beside the config and the others keep only their configs, "
            "answers and convergence histories; if it does not settle, every "
            "iteration is kept whole. "
            "Needs an iterate: key naming what to correct. Exits 2 if the "
            "design had not converged by iterate.max_iter."
        ),
        flags=(
            _add_force_argument,
            _add_out_dir_argument,
            _add_queue_argument,
            _add_grid_argument,
            _add_report_argument,
        ),
        needs=("solver", "iterate"),
        quiet=True,
    ),
    Verb(
        "chic",
        _chic_one,
        help="sweep a characteristic until the solution will not stand up",
        description=(
            "Converge the design, then hold its geometry fixed and step the "
            "back pressure by chic.step_coarse until a point will not "
            "converge, then march on from the last good field by "
            "chic.step_fine until one fails again; chic.nozzle, chic.choke "
            "and chic.speed throttle with a choked exit nozzle, add a leg "
            "towards choke and sweep another speedline. Each point is an "
            "ordinary run in a "
            "directory of its own. A case whose stored result says the design "
            "has already settled skips straight to the sweep. Needs a chic: "
            "section. What it finds is where a steady solver stops "
            "converging, which is not the surge line."
        ),
        flags=(
            _add_force_argument,
            _add_out_dir_argument,
            _add_queue_argument,
            _add_grid_argument,
            _add_report_argument,
        ),
        needs=("solver", "chic"),
        quiet=True,
    ),
)
"""Every command that works through its config files one at a time, in the
order `--help` lists them. `batch` is not here: it takes one datum and has
arguments of its own, so :func:`_make_parser` adds it by hand."""
