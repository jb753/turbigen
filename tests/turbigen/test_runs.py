"""Tests for finding runs on disk and saying how good each answer is.

No CFD. A run is an `input.yaml`, and an `output.yaml` with a fabricated
`result:` when it has an answer, as `test_database` fabricates its samples.
What is under test is which files make a run, the status each gets, how runs
nest, and which config leaves they differ in.
"""

import dataclasses
import gzip
import json
import logging

import numpy as np
import pytest
from test_blade import build

from turbigen import Result, case, iterate, runs
from turbigen._run import paths as config_paths
from turbigen.iterate import _loop
from turbigen.post import _report
from turbigen._run import restart
from turbigen.runs import Status

ITERATORS = (iterate.Deviation(), iterate.Incidence())
"""What every config here iterates."""


def make(psi=1.6, **kwargs):
    """Return a two-row config at `psi`, iterating `ITERATORS`."""
    kwargs.setdefault("iterate", iterate.Iteration(correct=ITERATORS))
    config = dataclasses.replace(build(), **kwargs)
    return dataclasses.replace(
        config, mean_line=dataclasses.replace(config.mean_line, psi=psi)
    )


def answer(config, converged=True, error=0.0):
    """Return a result whose every iterator error is `error`."""
    return Result(
        converged=converged,
        error={name: error for name in _loop.unknowns(config)},
    )


def solved(directory, config=None, **kwargs):
    """Write a run into `directory`: its input, and an answer beside it."""
    config = make() if config is None else config
    directory.mkdir(parents=True, exist_ok=True)
    case.write(directory / "input.yaml", config)
    case.write(directory / "output.yaml", config, answer(config, **kwargs))
    return directory


def unsolved(directory, config=None):
    """Write a run into `directory` that has no answer yet."""
    directory.mkdir(parents=True, exist_ok=True)
    case.write(directory / "input.yaml", make() if config is None else config)
    return directory


def by_name(found, anchor):
    """Return the runs keyed by their directory relative to `anchor`, with forward
    slashes whatever the platform's own separator."""
    return {run.directory.relative_to(anchor.resolve()).as_posix(): run for run in found}


#
# HOW GOOD THE ANSWER IS
#


def test_each_status_comes_from_the_answer(tmp_path):
    solved(tmp_path / "settled")
    solved(tmp_path / "unsettled", error=1.0)
    solved(tmp_path / "diverged", converged=False)
    unsolved(tmp_path / "not_run")

    found = by_name(runs.find(anchor=tmp_path), tmp_path)

    assert {name: run.status for name, run in found.items()} == {
        "diverged": Status.DIVERGED,
        "not_run": Status.NONE,
        "settled": Status.SETTLED,
        "unsettled": Status.UNSETTLED,
    }
    assert found["settled"].answered_by == found["settled"].directory
    assert found["not_run"].answered_by is None
    assert found["not_run"].result is None


def test_a_run_with_no_iterators_settles_once_converged(tmp_path):
    config = make(iterate=iterate.Iteration())
    solved(tmp_path / "plain", config)

    (run,) = runs.find(anchor=tmp_path)

    assert run.status is Status.SETTLED


def test_an_unsolved_run_keeps_its_config(tmp_path):
    """A batch member not yet run still has a design to list."""
    unsolved(tmp_path / "member", make(1.7))
    (tmp_path / "member" / "log_turbigen.txt").write_text("started\n")

    (run,) = runs.find(anchor=tmp_path)

    assert run.status is Status.NONE
    assert run.config.mean_line.psi == 1.7


def test_an_answer_with_no_result_is_none(tmp_path):
    """What `report` leaves: the config, written out, and nothing solved."""
    directory = unsolved(tmp_path / "reported")
    case.write(directory / "output.yaml", make())

    (run,) = runs.find(anchor=tmp_path)

    assert run.status is Status.NONE
    assert run.config is not None


def test_a_file_that_will_not_read_is_listed_with_a_warning(tmp_path, caplog):
    directory = solved(tmp_path / "old")
    data = case.ember.yaml_util.read_yaml(directory / "output.yaml")
    data["mean_line"]["no_such_key"] = 1.0
    case.ember.yaml_util.write_yaml(data, directory / "output.yaml")

    with caplog.at_level(logging.WARNING, logger="turbigen"):
        (run,) = runs.find(anchor=tmp_path)

    assert run.status is Status.NONE
    assert run.config is None
    assert str(directory / "output.yaml") in caplog.text


def test_the_status_names_round_trip():
    """How a status leaves Python and comes back, for the server."""
    for status in Status:
        assert Status[status.name] is status


#
# WHICH FILE IS READ
#


def test_any_case_file_the_glob_matches_is_read_as_itself(tmp_path):
    """As `database.path` globs `runs/*/config.yaml` with answers inside."""
    config = make()
    (tmp_path / "a").mkdir()
    case.write(tmp_path / "a" / "config.yaml", config, answer(config))

    (run,) = runs.find("*/config.yaml", tmp_path)

    assert run.status is Status.SETTLED
    assert run.path.name == "config.yaml"


def test_an_output_matched_directly_is_read(tmp_path):
    solved(tmp_path / "a", error=1.0)

    (run,) = runs.find("**/output.yaml", tmp_path)

    assert run.status is Status.UNSETTLED


def test_an_absolute_glob_needs_no_anchor(tmp_path):
    """As `database.path` is once read, under a directory that looks like one."""
    root = tmp_path / "odd[1]"
    solved(root / "a")
    solved(root / "b")

    found = runs.find(str(root / "*" / "output.yaml"))
    assert [run.directory.name for run in found] == ["a", "b"]

    (run,) = runs.find(str(root / "a" / "output.yaml"))
    assert run.directory == (root / "a").resolve()

    assert not runs.find(str(tmp_path / "missing" / "*" / "output.yaml"))


def test_one_run_per_directory_however_many_files_match(tmp_path):
    solved(tmp_path / "a")

    (run,) = runs.find("**/*.yaml", tmp_path)

    assert run.path.name == "input.yaml"
    assert run.status is Status.SETTLED


def test_a_hidden_directory_is_skipped(tmp_path):
    solved(tmp_path / ".trash" / "a")
    solved(tmp_path / "b")

    assert list(by_name(runs.find(anchor=tmp_path), tmp_path)) == ["b"]


def test_a_glob_reaching_up_is_not_taken_for_hidden(tmp_path):
    solved(tmp_path / "archive" / "000")
    (tmp_path / "here").mkdir()

    found = runs.find("../archive/*/output.yaml", tmp_path / "here")

    assert [run.status for run in found] == [Status.SETTLED]


def test_runs_are_sorted_by_path(tmp_path):
    for name in ("b", "a", "c"):
        solved(tmp_path / name)

    assert [run.path.parent.name for run in runs.find(anchor=tmp_path)] == [
        "a",
        "b",
        "c",
    ]


#
# NESTING
#


def test_a_run_inside_another_is_its_child(tmp_path):
    root = solved(tmp_path / "hiload")
    solved(root / "iter_0000", error=1.0)
    solved(root / "chic_0000")
    solved(root / "speed_0.9" / "chic_0001")

    found = by_name(runs.find(anchor=tmp_path), tmp_path)

    assert found["hiload"].parent is None
    for name in ("iter_0000", "chic_0000", "speed_0.9/chic_0001"):
        assert found[f"hiload/{name}"].parent == root.resolve()


def test_nesting_is_by_directory_not_by_name(tmp_path):
    root = solved(tmp_path / "outer")
    solved(root / "anything" / "inner")

    found = by_name(runs.find(anchor=tmp_path), tmp_path)

    assert found["outer/anything/inner"].parent == root.resolve()


def test_batch_members_under_an_unsolved_datum_have_no_parent(tmp_path):
    """The datum is the user's own config, not an `input.yaml` of a run."""
    datum = tmp_path / "datum"
    datum.mkdir()
    case.write(datum / "case.yaml", make())
    unsolved(datum / "batch_0000" / "0000")

    (run,) = runs.find(anchor=tmp_path)

    assert run.parent is None


def test_a_run_the_glob_did_not_find_is_no_parent(tmp_path):
    root = solved(tmp_path / "root")
    solved(root / "iter_0000")

    (run,) = runs.find("root/iter_*/input.yaml", tmp_path)

    assert run.parent is None


#
# AN ANSWER FROM THE CHILDREN
#


def iterating(tmp_path):
    """An `iterate` that has not settled: a root with no answer of its own,
    and two unsettled iterations inside it."""
    root = unsolved(tmp_path / "hiload")
    (root / "log_turbigen.txt").write_text("iterating\n")
    solved(root / "iter_0000", make(1.6), error=1.0)
    solved(root / "iter_0001", make(1.7), error=2.0)
    return root


def test_a_root_without_an_answer_takes_its_last_iterations(tmp_path):
    root = iterating(tmp_path)

    found = by_name(runs.find(anchor=tmp_path), tmp_path)

    run = found["hiload"]
    assert run.status is Status.UNSETTLED
    assert run.answered_by == (root / "iter_0001").resolve()
    assert run.result == found["hiload/iter_0001"].result
    # Its config is still the design it started from
    assert run.config.mean_line.psi == 1.6


def test_an_iteration_under_way_does_not_hide_the_last_answer(tmp_path):
    root = iterating(tmp_path)
    unsolved(root / "iter_0002")

    found = by_name(runs.find(anchor=tmp_path), tmp_path)

    assert found["hiload"].status is Status.UNSETTLED
    assert found["hiload"].answered_by == (root / "iter_0001").resolve()
    assert found["hiload/iter_0002"].status is Status.NONE


def test_a_root_with_its_own_answer_keeps_it(tmp_path):
    root = solved(tmp_path / "hiload")
    solved(root / "iter_0000", error=1.0)

    found = by_name(runs.find(anchor=tmp_path), tmp_path)

    assert found["hiload"].status is Status.SETTLED
    assert found["hiload"].answered_by == root.resolve()


def test_a_run_with_no_answered_children_has_none(tmp_path):
    root = unsolved(tmp_path / "hiload")
    unsolved(root / "iter_0000")

    found = by_name(runs.find(anchor=tmp_path), tmp_path)

    assert found["hiload"].status is Status.NONE
    assert found["hiload"].answered_by is None


#
# WHETHER THE SAVED FILES ARE THIS DESIGN'S
#


def stamp(config):
    return restart.design_stamp(_loop.resolve(config))


def write_stamped(path, design_stamp):
    """Write a file holding nothing but `design_stamp`, as the cuts or the
    post data file would hold it."""
    if path.name == _report.POST_DATA_NAME:
        header = {"format": _report.POST_DATA_FORMAT, "design_stamp": design_stamp}
        with gzip.open(path, "wt") as stream:
            stream.write(json.dumps(header) + "\n")
    else:
        np.savez(path, design_stamp=np.asarray(design_stamp))


@pytest.mark.parametrize("name", ["cuts.npz", "post.json.gz"])
def test_a_file_stamped_as_this_design_is_flagged(tmp_path, name):
    config = make()
    directory = solved(tmp_path / "a", config)
    write_stamped(directory / name, stamp(config))

    (run,) = runs.find(anchor=tmp_path)

    flags = {"cuts.npz": run.cuts, "post.json.gz": run.post}
    assert flags[name] is True
    assert all(flag is False for key, flag in flags.items() if key != name)


@pytest.mark.parametrize("name", ["cuts.npz", "post.json.gz"])
def test_a_file_stamped_as_another_design_is_not(tmp_path, name):
    directory = solved(tmp_path / "a", make(1.6))
    write_stamped(directory / name, stamp(make(1.8)))

    (run,) = runs.find(anchor=tmp_path)

    assert (run.cuts, run.post) == (False, False)


#
# WHAT THE RUNS DIFFER IN
#


def test_varying_finds_a_numeric_leaf_that_differs(tmp_path):
    solved(tmp_path / "a", make(1.6))
    solved(tmp_path / "b", make(1.8))

    assert "mean_line.psi" in runs.varying(runs.find(anchor=tmp_path))


def test_an_unsolved_run_counts_towards_what_varies(tmp_path):
    solved(tmp_path / "a", make(1.6))
    unsolved(tmp_path / "b", make(1.8))

    assert "mean_line.psi" in runs.varying(runs.find(anchor=tmp_path))


def test_a_run_with_no_config_is_left_out_of_what_varies(tmp_path):
    solved(tmp_path / "a", make(1.6))
    solved(tmp_path / "b", make(1.6))
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "input.yaml").write_text("not: [a, config\n")

    assert runs.varying(runs.find(anchor=tmp_path)) == ()


def test_node_varying_rules():
    flats = [
        {"same": 1.0, "differs": 1.0, "switch": True, "text": "a", "partial": 1},
        {"same": 1.0, "differs": 2.0, "switch": False, "text": "b"},
    ]

    assert config_paths.varying(flats) == ("differs",)
    assert config_paths.varying([]) == ()
