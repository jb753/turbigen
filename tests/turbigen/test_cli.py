"""Tests for plugin discovery and the command line interface.

The work underneath the CLI is covered elsewhere, so these target what is
unique to the command line: that an ephemeral run really writes nothing, that
overrides reach the design, that a user's design is found without being told
where it is, and that a bad config reads as a message rather than a traceback.
"""

import logging
import os
import shutil
import sys
import textwrap

import pytest
import yaml

from turbigen import iterate
from turbigen.iterate import _loop
from turbigen.post import _report
from turbigen import _cli as cli
from turbigen._cli import main
from turbigen._run import loop, pipeline, plugins, restart

CASE = """
fluid:
  type: perfect
  cp: 1005.0
  gamma: 1.4
  mu: 1.8e-5
mean_line:
  type: axial_turbine
  psi: 1.6
  phi2: 0.8
  Ma2: 0.9
  fac_Ma3_rel: 0.8
  mdot: 10.0
  Ys: [0.05, 0.05]
  r_rms: 0.3
"""

PLUGIN_CASE = """
fluid:
  type: perfect
  cp: 1005.0
  gamma: 1.4
  mu: 1.8e-5
mean_line:
  type: {name}
  Ma: 0.6
"""


def plugin_source(name, class_name):
    """A minimal one-row design, as a user would write it in a scratch file."""
    return textwrap.dedent(f"""
        from typing import ClassVar
        from turbigen.design import MeanLineDesign

        class {class_name}(MeanLineDesign):
            type: ClassVar[str] = "{name}"
            n_row: ClassVar[int] = 1

            Ma: float
            P1: float = 1e5
            T1: float = 300.0

            def forward(self, fluid):
                ml = self.allocate(fluid)

                def build(Vx):
                    ml.set_r(0.5)
                    ml.set_Am(1.0)
                    ml.set_P_T(self.P1, self.T1)
                    ml.set_Vx(Vx)
                    ml.set_Vr(0.0)
                    ml.set_Vt(0.0)

                self.solve_for(
                    ml, build, unknowns={{"Vx": 50.0}}, targets={{"Ma": self.Ma}}
                )
                return ml

            def backward(self, ml):
                return {{"Ma": ml.outlet.Ma, "P1": ml.inlet.P, "T1": ml.inlet.T}}
    """)


@pytest.fixture
def case(tmp_path):
    """A config file in a directory of its own, one directory being one run."""
    directory = tmp_path / "case"
    directory.mkdir()
    path = directory / "case.yaml"
    path.write_text(CASE)
    return path


@pytest.fixture
def clean_registry():
    """Restore the design registry after a test loads a plugin into it."""
    from turbigen.design import MeanLineDesign
    from turbigen.node import _REGISTRY

    before = dict(_REGISTRY.get(MeanLineDesign, {}))
    yield
    _REGISTRY[MeanLineDesign].clear()
    _REGISTRY[MeanLineDesign].update(before)


#
# DISCOVERY
#


def test_finds_plugin_dir_beside_the_config(tmp_path):
    (tmp_path / plugins.PLUGIN_DIR_NAME).mkdir()

    assert plugins.find_plugin_dir(tmp_path) == tmp_path / plugins.PLUGIN_DIR_NAME


def test_walks_up_to_find_plugin_dir(tmp_path):
    """Discovery searches ancestors, so one directory can serve many cases."""
    wanted = tmp_path / plugins.PLUGIN_DIR_NAME
    wanted.mkdir()
    deep = tmp_path / "cases" / "family" / "one"
    deep.mkdir(parents=True)

    assert plugins.find_plugin_dir(deep) == wanted


def test_nearest_plugin_dir_wins(tmp_path):
    (tmp_path / plugins.PLUGIN_DIR_NAME).mkdir()
    near = tmp_path / "cases"
    near.mkdir()
    nearest = near / plugins.PLUGIN_DIR_NAME
    nearest.mkdir()

    assert plugins.find_plugin_dir(near) == nearest


def test_a_platform_without_owners_loads_but_says_so(tmp_path, monkeypatch, caplog):
    """Windows has no user ids, so the ownership check cannot run there.

    Refusing every plugin on a single-user desktop would be a worse answer than
    the check we cannot make, so the directory is used --- but it warns, rather
    than looking as though it checked and was satisfied.
    """
    monkeypatch.delattr(plugins.os, "getuid", raising=False)
    wanted = tmp_path / plugins.PLUGIN_DIR_NAME
    wanted.mkdir()

    with caplog.at_level(logging.WARNING, logger="turbigen"):
        assert plugins.find_plugin_dir(tmp_path) == wanted

    assert "without checking who owns it" in caplog.text


def test_no_plugin_dir_is_not_an_error(tmp_path):
    assert plugins.find_plugin_dir(tmp_path) is None
    assert plugins.discover(tmp_path) is None


def test_load_plugins_skips_private_and_hidden_files(tmp_path, clean_registry):
    from turbigen.design import MeanLineDesign

    plug_dir = tmp_path / plugins.PLUGIN_DIR_NAME
    (plug_dir / ".hidden").mkdir(parents=True)
    (plug_dir / "good.py").write_text(plugin_source("_t_good", "Good"))
    (plug_dir / "_private.py").write_text(plugin_source("_t_private", "Private"))
    (plug_dir / ".hidden" / "nested.py").write_text(
        plugin_source("_t_hidden", "Hidden")
    )

    plugins.load_plugins(plug_dir)

    registered = MeanLineDesign.options()
    assert "_t_good" in registered
    assert "_t_private" not in registered
    assert "_t_hidden" not in registered


def test_load_plugins_reports_a_broken_plugin(tmp_path):
    plug_dir = tmp_path / plugins.PLUGIN_DIR_NAME
    plug_dir.mkdir()
    (plug_dir / "broken.py").write_text("this is not python\n")

    with pytest.raises(RuntimeError, match="Failed to import plugin"):
        plugins.load_plugins(plug_dir)


#
# THE design VERB
#


def test_design_writes_nothing_at_all(case, capsys):
    before = set(case.parent.iterdir())

    assert main.main(["design", str(case)]) == 0

    assert set(case.parent.iterdir()) == before
    assert "Mean line:" in capsys.readouterr().err


def test_report_of_a_mean_line_design_is_not_an_error(case):
    """A report runs at every depth of case without a mode to select.

    The geometry and flow plots degrade to no figures when what they need is
    missing, but the velocity triangles are drawn from the mean line alone --
    so even this case leaves a `post.pdf`, of that one page, once it asks for
    them.
    """
    case.write_text(case.read_text() + "post_process: [{type: triangle}]\n")
    assert main.main(["report", str(case)]) == 0

    assert (case.parent / cli.LOG_NAME).is_file()
    assert (case.parent / "post.pdf").is_file()

    # The resolved config is written too: it is the one artefact a report
    # leaves that is not a picture, and the only way to get one without paying
    # for a solve. The answer still belongs to whoever has one, so there is no
    # `result:` under it.
    written = case.parent / cli.OUTPUT_NAME
    assert written.is_file()

    from turbigen import case as case_io

    _, result = case_io.read(written, design=False)
    assert result is None


def test_a_batch_is_written_beside_its_datum(batch_case):
    """No directory to name: a batch goes where the design it came from is.

    Which also makes the layout record the provenance that nothing else does --
    `--continue` cannot tell that the datum or its bounds changed between
    batches, and no file at the batch root says what generated it.
    """
    main.main(["batch", str(batch_case), "-n", "2"])
    main.main(["batch", str(batch_case), "-n", "2"])

    assert (batch_case.parent / "batch_0000").is_dir()
    assert (batch_case.parent / "batch_0001").is_dir()


def test_batch_numbering_carries_on_past_a_deleted_batch(tmp_path):
    """Counted from the highest that exists, not from how many there are."""
    (tmp_path / "batch_0000").mkdir()
    (tmp_path / "batch_0007").mkdir()

    assert cli.next_batch_dir(tmp_path) == tmp_path / "batch_0008"


def test_batch_numbering_ignores_what_is_not_a_batch(tmp_path):
    (tmp_path / "batch_0000").mkdir()
    (tmp_path / "batch_notes").mkdir()
    (tmp_path / "batch_0001.txt").write_text("")

    assert cli.next_batch_dir(tmp_path) == tmp_path / "batch_0001"


def test_the_first_batch_is_zero(tmp_path):
    assert cli.next_batch_dir(tmp_path) == tmp_path / "batch_0000"


def test_set_override_reaches_the_design(case, capsys):
    main.main(["design", str(case)])
    baseline = capsys.readouterr().err

    main.main(["design", str(case), "-s", "mean_line.psi=1.2"])
    changed = capsys.readouterr().err

    assert baseline != changed


def test_mistyped_override_key_is_rejected(case, capsys):
    assert main.main(["design", str(case), "-s", "mean_line.psii=1.2"]) == 1

    assert "psii" in capsys.readouterr().err


def test_malformed_override_is_rejected(case, capsys):
    assert main.main(["design", str(case), "-s", "no_equals_sign"]) == 1

    assert "KEY=VALUE" in capsys.readouterr().err


def test_nothing_but_batch_writes_to_stdout(case, capsys):
    """One stream for everything a run says, and it is stderr.

    stdout is reserved for the one machine-readable thing there is: the batch
    directory `batch` cannot name in advance.
    """
    assert main.main(["design", str(case)]) == 0

    assert capsys.readouterr().out == ""


def test_a_failure_shows_the_traceback(tmp_path, capsys):
    """A failure is fatal, so it reports where it happened.

    Most failures are a mistake in a config file or in a plugin, and both are
    the user's own code in the sense that matters: a line number is what tells
    them which of their lines to look at. Summarising to `Type: message` reads
    tidily for the handful of errors raised deliberately against user input,
    and hides the file and line for every other one.
    """
    assert main.main(["design", str(tmp_path / "nope.yaml")]) == 1

    captured = capsys.readouterr()
    assert "Traceback" in captured.err
    assert "FileNotFoundError" in captured.err


def test_verbose_is_not_needed_for_the_traceback(tmp_path, capsys):
    """`-v` sets the logging level and says nothing about how errors print."""
    assert main.main(["design", str(tmp_path / "nope.yaml"), "-v"]) == 1

    assert "Traceback" in capsys.readouterr().err


@pytest.mark.parametrize("verb", ["design", "report", "run", "iterate", "batch"])
def test_every_verb_can_print_its_help(verb, capsys):
    """argparse percent-formats help strings, so a bare `%` in one raises.

    The placeholder is a `%`, and describing it in the `--out` help without
    doubling it made `batch --help` fail with a ValueError from inside
    argparse rather than print anything.
    """
    with pytest.raises(SystemExit) as excinfo:
        main.main([verb, "--help"])

    assert excinfo.value.code == 0
    assert "usage:" in capsys.readouterr().out


def test_unknown_verb_exits_two(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main.main(["frobnicate", "case.yaml"])

    assert excinfo.value.code == 2


#
# DISCOVERY THROUGH THE CLI
#


def test_design_finds_a_plugin_without_being_told(tmp_path, clean_registry, capsys):
    """The point of discovery: a user's design works with no flag and no key."""
    plug_dir = tmp_path / plugins.PLUGIN_DIR_NAME
    plug_dir.mkdir()
    (plug_dir / "mine.py").write_text(plugin_source("_t_cli", "CliStage"))

    cases = tmp_path / "cases"
    cases.mkdir()
    case = cases / "stage.yaml"
    case.write_text(PLUGIN_CASE.format(name="_t_cli"))

    assert main.main(["design", str(case)]) == 0
    assert "Mean line:" in capsys.readouterr().err


def test_written_config_re_runs_from_its_output_directory(tmp_path, clean_registry):
    """An archived config still finds the plugins the original run used.

    This is why no plugin path is recorded anywhere: the output sits beside the
    case, so walking up from it reaches the same place.

    Archived under a name of its own, because `output.yaml` is not a file
    turbigen will read back. What is under test is that a resolved config finds
    its plugins from where it sits, which has nothing to do with the name.
    """
    plug_dir = tmp_path / plugins.PLUGIN_DIR_NAME
    plug_dir.mkdir()
    (plug_dir / "mine.py").write_text(plugin_source("_t_rerun", "RerunStage"))

    directory = tmp_path / "stage"
    directory.mkdir()
    case = directory / "case.yaml"
    case.write_text(PLUGIN_CASE.format(name="_t_rerun"))

    assert main.main(["design", str(case)]) == 0

    # As a run would leave it: the resolved config, in the case's directory.
    from turbigen import Config

    archived = directory / "archived.yaml"
    Config.from_file(case).to_file(archived)

    assert main.main(["design", str(archived)]) == 0


def test_run_without_a_mesh_section_is_a_message_not_a_traceback(run_case, capsys):
    """`Config` has no make_grid to hold this check, so the verb holds it.

    A missing `mesh:` section is a fact about the command the user typed, not
    about the config in the abstract -- `design` and `report` are both happy
    with the same file. Without the check `config.mesh.mesh(...)` would raise
    AttributeError on None, which is the unhelpful failure the strict config
    validation exists to avoid.
    """
    assert main.main(["run", str(run_case), "-s", "mesh=null"]) == 1

    assert "mesh: section" in capsys.readouterr().err


#
# THE RUN VERB
#
# An integration test in the literal sense: the only one that takes a config
# file all the way to a solved grid, through design, meshing, boundary
# conditions, the initial guess and the solver. Everything below it is covered
# in isolation elsewhere, so what these check is that the stages compose.
#

RUN_CASE = """
fluid: {type: perfect, cp: 1005.0, gamma: 1.4, mu: 1.8e-5}
mean_line:
  type: axial_row
  rotor: false
  phi: 0.766
  psi: -2.285
  Lam: 0.5
  Ma_blade: 0.3198
  htr: 0.99
  r_rms: 0.995
  Ys: 0.029
annulus:
  type: fixed_axial_chord
  cx_row: [0.00525]
  cx_gap: [0.0105, 0.0105]
blades:
  - count: {type: Co, Co: 0.7}
    sections:
      - spf: 0.5
        dchi_LE: -10.0
        dchi_TE: 2.0
        camber: {type: quadratic}
        thickness:
          type: taylor
          R_LE: 0.05
          t_max: 0.24
          s_tmax: 0.3
          t_TE: 0.03
          tanwedge: 0.18
mesh:
  type: h
  resolution_factor: 0.25
  dm_LE: 0.001
# A march too gentle to move the guess far in so few steps
solver: {type: ember, n_step: 10, n_step_log: 10, n_stage: 0, cfl: 0.4, n_levels: 0, sf_resid: 0.0, sf2: 0.5, dampin: 0.0}
"""
"""A single stationary row, adapted from examples/turbine_cascade.yaml.

One row means no mixing planes, and the coarsest mesh that still passes the
multigrid divisibility check, so the whole thing runs in about a second.
"""


@pytest.fixture
def run_case(tmp_path):
    directory = tmp_path / "cascade"
    directory.mkdir()
    path = directory / "case.yaml"
    path.write_text(RUN_CASE)
    return path


@pytest.fixture(scope="session")
def once(tmp_path_factory):
    """Return a function that makes a directory once per test run, for every worker.

    Called as ``once(name, make)``, with `make` filling the empty directory it is
    given. Many tests here need a case already run only to test what comes after;
    as with ``build_once``, the first worker to want one makes it, under a lock in
    the directory every worker shares, and the rest find it there. A test takes a
    copy, so it may change what it likes.
    """
    from filelock import FileLock

    root = tmp_path_factory.getbasetemp()
    if os.environ.get("PYTEST_XDIST_WORKER"):
        root = root.parent

    def get(name, make):
        directory = root / "once" / name
        done = directory.with_suffix(".done")
        directory.parent.mkdir(exist_ok=True)
        with FileLock(f"{directory}.lock"):
            if not done.is_file():
                # Whatever a make that fell over left behind
                shutil.rmtree(directory, ignore_errors=True)
                directory.mkdir()
                make(directory)
                done.touch()
        return directory

    return get


def _make_case(directory, name, text):
    path = directory / name / "case.yaml"
    path.parent.mkdir()
    path.write_text(text)
    return path


@pytest.fixture(scope="session")
def _ran(once):
    def make(directory):
        assert main.main(["run", str(_make_case(directory, "cascade", RUN_CASE))]) == 0

    return once("ran", make) / "cascade"


@pytest.fixture
def ran_case(_ran, tmp_path):
    """`run_case` already run: a copy of the one run every test shares.

    Made in a session fixture so that what the run printed is not in the output
    a test captures, and copied whole, so the copy is the directory a run in
    place leaves.
    """
    return shutil.copytree(_ran, tmp_path / "cascade") / "case.yaml"


def test_run_solves_a_case_end_to_end(run_case, capsys):
    assert main.main(["run", str(run_case), "--no-report"]) == 0

    printed = capsys.readouterr().err
    assert "Mean line:" in printed
    assert "Mesh:" in printed
    assert "Solver: converged" in printed
    # The answer to the question the config asked, and the last thing said.
    assert "Design variables:" in printed


def test_a_run_never_overwrites_its_input(run_case):
    """The whole reason the written name is not a name we were given.

    What a run writes is the resolved config, every default expanded, so
    writing it over a hand-kept file would lose the file's comments to the safe
    loader. Guaranteed by the naming rather than by a check.
    """
    before = run_case.read_text()

    assert main.main(["run", str(run_case), "--no-report"]) == 0

    assert run_case.read_text() == before


def test_run_writes_a_config_that_reads_back(ran_case):
    """The archived config is the run, defaults and all."""
    from turbigen import Config

    written = ran_case.parent / cli.OUTPUT_NAME
    assert written.exists()
    assert (ran_case.parent / cli.LOG_NAME).exists()
    assert Config.from_file(written) == Config.from_file(ran_case)


#
# A soft start: `solver.n_step_soft` steps of `soft()` -- the same problem on
# the same grid, detuned -- before the march that counts, on the first solve of
# an invocation and no other.
#


@pytest.fixture
def marches(monkeypatch):
    """Every solver configuration that marched, in the order they did.

    The whole of what a soft start has to be tested against is *which* settings
    ran and how many times, which nothing on disk records: the point of the
    feature is that the soft pass leaves no trace but the field it improved.
    """
    from turbigen.solver import Ember

    seen = []
    real = Ember.solve

    def spy(self, grid, workdir=None):
        seen.append(self)
        return real(self, grid, workdir)

    monkeypatch.setattr(Ember, "solve", spy)
    return seen


@pytest.fixture
def meshes(monkeypatch):
    """Every machine meshed, with none kept from a test before."""
    from turbigen.mesh import Mesher

    seen = []
    real = Mesher.mesh

    def spy(self, machine):
        seen.append(machine)
        return real(self, machine)

    monkeypatch.setattr(pipeline, "_kept", None)
    monkeypatch.setattr(Mesher, "mesh", spy)
    return seen


def test_a_run_does_not_soft_start_unless_asked(run_case, marches):
    """Off at its default, and the steps are not spent."""
    assert main.main(["run", str(run_case), "--no-report"]) == 0

    assert len(marches) == 1
    assert marches[0].n_step == 10


def test_a_soft_start_leaves_nothing_behind_but_the_field(run_case, marches):
    """Its history is not the run's, and its settings are not the run's either.

    The answer a run records has to describe the march that produced it. A soft
    pass is a starting guess reached expensively, so what it converged to is of
    no interest to anything downstream -- `database` above all, which fits
    against `solver:` as written.
    """
    from turbigen import case

    assert main.main(
        [
            "run",
            str(run_case),
            "-s",
            "solver.n_step_soft=5",
            "--no-report",
        ]
    ) == 0

    config, result = case.read(run_case.parent / cli.OUTPUT_NAME, design=False)

    assert config.solver.n_step_soft == 5
    assert config.solver.n_step == 10
    assert result.converged

    # One record per log step of the march that counts, and none of the other.
    history = pipeline.read_history(run_case.parent / cli.HISTORY_NAME)
    assert history.i_log + 1 == 1


def test_a_restarted_run_still_soft_starts(run_case, marches):
    """A field is not proof that this design has been marched.

    It may be a neighbour's, or this design's own from before the geometry
    moved. Both are exactly what a robust pass is for, so `restart:` is no
    reason to skip one -- unlike a loop's own previous iteration, which is.
    """
    assert main.main(["run", str(run_case), "--no-report"]) == 0
    marches.clear()

    field = run_case.parent / cli.RESTART_NAME
    code = main.main(
        [
            "run",
            str(run_case),
            "-f",
            "-s",
            "solver.n_step_soft=5",
            "-s",
            f"restart={field}",
            "--no-report",
        ]
    )

    assert code == 0
    assert [march.n_step for march in marches] == [5, 10]


def test_every_march_is_given_the_run_s_solver_directory(run_case, monkeypatch):
    """A solver that runs outside the process keeps its files per run, soft
    passes included, rather than wherever its one config would put them."""
    from turbigen.solver import Ember

    seen = []
    real = Ember.solve

    def spy(self, grid, workdir=None):
        seen.append(workdir)
        return real(self, grid, workdir)

    monkeypatch.setattr(Ember, "solve", spy)
    assert main.main(
        [
            "run",
            str(run_case),
            "-s",
            "solver.n_step_soft=5",
            "--no-report",
        ]
    ) == 0

    expected = run_case.parent / pipeline.SOLVER_DIR
    assert seen == [expected, expected]


def test_a_run_logs_how_close_its_exit_is_to_choking(run_case, caplog):
    """Whatever the solver: read off the outlet boundary after the march."""
    with caplog.at_level("INFO", logger="turbigen"):
        assert main.main(["run", str(run_case), "--no-report"]) == 0

    assert "Outlet" in caplog.text and "area-averaged Ma_m=" in caplog.text


def test_a_diverged_soft_start_stops_before_the_real_march(
    run_case, marches, monkeypatch
):
    """Marching production settings from NaNs is CFD that cannot reach an answer.

    So the soft pass's history stands as the run's own: the verb reports a
    failed solve, and what goes to disk is the field it failed in, which is the
    only record of what happened here.
    """

    real_soft_start = pipeline.soft_start

    def diverging(solver, grid, workdir=None):
        # The real pass, reported as having blown up. A genuine divergence
        # would leave NaNs that the mix-out and the report would then be tested
        # against, which is a different test from this one.
        history = real_soft_start(solver, grid, workdir=workdir)
        history.diverged = True
        return history

    monkeypatch.setattr(pipeline, "soft_start", diverging)

    assert main.main(["run", str(run_case), "-s", "solver.n_step_soft=5"]) == 2

    # The soft pass marched; nothing followed it.
    assert [march.n_step for march in marches] == [5]

    # And its evidence is on disk, as any failed march's is.
    assert (run_case.parent / cli.RESTART_NAME).is_file()
    assert (run_case.parent / cli.HISTORY_NAME).is_file()
    assert (run_case.parent / pipeline.GRID_NAME).is_file()


def test_a_negative_soft_step_count_is_a_message(run_case, capsys):
    """Not an ember error about an averaging window, several frames down."""
    assert main.main(
        [
            "run",
            str(run_case),
            "-s",
            "solver.n_step_soft=-5",
            "--no-report",
        ]
    ) == 1

    assert "n_step_soft must be >= 0" in capsys.readouterr().err


#
# A retry: a solve with no soft start that diverges is rebuilt from the same
# start and marched again behind `solver.n_step_retry` soft steps, once.
#


def diverge(monkeypatch, *which):
    """Report the marches numbered `which`, counting from zero, as diverged.

    Every march goes through `Ember.solve`, soft passes included, so counting
    calls there picks out one by its place in the sequence. The march itself is
    real; only its verdict is changed, as in the soft-start test above.
    """
    from turbigen.solver import Ember

    marched = Ember.solve
    count = [0]

    def solve(self, grid, workdir=None):
        history = marched(self, grid, workdir)
        if count[0] in which:
            history.diverged = True
        count[0] += 1
        return history

    monkeypatch.setattr(Ember, "solve", solve)


def test_a_diverged_hard_start_is_not_retried_unless_asked(
    run_case, marches, monkeypatch
):
    """Off at its default: the failure is recorded as it always was."""
    diverge(monkeypatch, 0)

    assert main.main(["run", str(run_case), "--no-report"]) == 2

    assert [march.n_step for march in marches] == [10]


def test_a_diverged_hard_start_retries_behind_a_soft_start(
    run_case, marches, meshes, monkeypatch, capsys
):
    """The first march fails, the retry soft starts, and the real march follows,
    on the grid the first was given."""
    from turbigen import case

    diverge(monkeypatch, 0)

    assert main.main(
        [
            "run",
            str(run_case),
            "-s",
            "solver.n_step_retry=5",
            "--no-report",
        ]
    ) == 0

    assert [march.n_step for march in marches] == [10, 5, 10]
    assert len(meshes) == 1
    assert "retrying from the same field with 5 soft steps" in capsys.readouterr().err

    _, result = case.read(run_case.parent / cli.OUTPUT_NAME, design=False)
    assert result.converged


def test_a_soft_started_solve_is_not_retried(run_case, marches, monkeypatch):
    """A soft pass already ran, so running it again is not going to help."""
    diverge(monkeypatch, 1)

    code = main.main(
        [
            "run",
            str(run_case),
            "-s",
            "solver.n_step_soft=5",
            "-s",
            "solver.n_step_retry=5",
            "--no-report",
        ]
    )

    assert code == 2
    assert [march.n_step for march in marches] == [5, 10]


def test_a_retry_that_diverges_is_the_recorded_failure(run_case, marches, monkeypatch):
    """Once only, and what goes to disk is the retry's field, as for any failure."""
    diverge(monkeypatch, 0, 1)

    assert main.main(
        [
            "run",
            str(run_case),
            "-s",
            "solver.n_step_retry=5",
            "--no-report",
        ]
    ) == 2

    assert [march.n_step for march in marches] == [10, 5]
    assert (run_case.parent / cli.RESTART_NAME).is_file()
    assert (run_case.parent / cli.HISTORY_NAME).is_file()
    assert (run_case.parent / pipeline.GRID_NAME).is_file()


def test_a_negative_retry_step_count_is_a_message(run_case, capsys):
    assert main.main(
        [
            "run",
            str(run_case),
            "-s",
            "solver.n_step_retry=-5",
            "--no-report",
        ]
    ) == 1

    assert "n_step_retry must be >= 0" in capsys.readouterr().err


# The march is driven unstable on purpose, so ember's warning that the outlet
# has gone supersonic is the expected behaviour rather than a problem. Without
# this the suite's `filterwarnings = error` turns it into an exception, and the
# verb reports a config error (1) instead of a failed solve (2).
#
# Overflow is the same story one step later, in writing the restart the verb
# saves so that a diverged run keeps its evidence: serialising a blown-up field
# to float32 overflows in `val *= self.fluid.P_ref`. Which of these a diverged
# march raises is down to the values it happens to reach -- NaN times P_ref is
# quiet, a large finite float32 is not -- so it appeared first on macOS and
# belongs to no platform in particular.
@pytest.mark.filterwarnings("ignore::ember.nonreflecting.UnsupportedMeanStateWarning")
@pytest.mark.filterwarnings("ignore:invalid value")
@pytest.mark.filterwarnings("ignore:divide by zero")
@pytest.mark.filterwarnings("ignore:overflow encountered")
def test_run_reports_a_failed_solve_in_its_exit_code(run_case):
    """Exit 2, and the output is still written.

    A diverged run is exactly the one whose output someone needs to look at, so
    failing must not also throw away the evidence. A distinct code from 1 keeps
    "the solver did not converge" apart from "the config was wrong", which a
    script driving a sweep has to tell apart without parsing the log.
    """
    # A CFL far past the stability limit, so it diverges within a few steps.
    code = main.main(["run", str(run_case), "-s", "solver.cfl=50.0"])

    assert code == 2
    assert (run_case.parent / cli.OUTPUT_NAME).exists()


def test_a_raising_measurement_still_leaves_the_field_and_the_log(
    run_case, monkeypatch
):
    """The CFD is paid for before anything is measured off it.

    A measurement that raises used to take the whole run down before the field
    was written, leaving a directory holding the config it tried and a log that
    stopped mid-march saying nothing --- the one case where the field and the
    transcript are what someone needs.
    """
    from turbigen import iterate
    from turbigen.iterate import _loop

    def refuse(config, result, strict=True):
        raise iterate.MeasurementError("nothing could be measured, on purpose")

    monkeypatch.setattr(cli._loop, "errors", refuse)

    assert main.main(["run", str(run_case), "--no-report"]) == 1

    directory = run_case.parent
    assert (directory / cli.RESTART_NAME).exists()
    assert (directory / cli.HISTORY_NAME).exists()

    # And the log beside them says why it stopped, rather than ending mid-march.
    log = (directory / cli.LOG_NAME).read_text()
    assert "nothing could be measured, on purpose" in log
    assert "MeasurementError" in log


def test_a_raising_measurement_leaves_the_whole_grid(run_case, monkeypatch):
    """The flow field alone cannot be read back without a mesh to hang it on.

    `restart.npz` holds primitives and a stamp, on the reasoning that the
    config beside it rebuilds the mesh --- which holds only while the mesher is
    the code that wrote it. A failure being chased across a change to that code
    is exactly the one that cannot be rebuilt, so the grid itself goes down
    beside the field.
    """
    import ember.grid

    def refuse(config, result, strict=True):
        raise iterate.MeasurementError("nothing could be measured, on purpose")

    monkeypatch.setattr(cli._loop, "errors", refuse)

    assert main.main(["run", str(run_case)]) == 1

    path = run_case.parent / pipeline.GRID_NAME
    assert path.is_file()

    # Read back through ember's own reader, carrying the geometry the field
    # does not: coordinates, and the patches that say which face an
    # index-space divergence report is pointing at.
    grid = ember.grid.Grid.read_emb(str(path))
    assert len(grid) == 1
    assert grid[0].x.shape == grid[0].P.shape
    assert grid[0].patches


def test_a_run_that_measures_leaves_no_grid(ran_case):
    """Only failures pay for it: it is tens of megabytes, written per march.

    An iteration writes one of these every pass, so a grid beside every run
    would cost more than the field does and describe geometry the config
    already determines.
    """

    assert (ran_case.parent / cli.RESTART_NAME).is_file()
    assert not (ran_case.parent / pipeline.GRID_NAME).exists()


def test_run_without_a_solver_section_is_a_message(run_case, capsys):
    text = run_case.read_text()
    trimmed = "\n".join(
        line for line in text.splitlines() if not line.startswith("solver:")
    )
    run_case.write_text(trimmed)

    assert main.main(["run", str(run_case), "--no-report"]) == 1

    assert "solver: section" in capsys.readouterr().err


def test_run_writes_its_answer_beside_the_config(ran_case):
    """The point of the whole arrangement: one file, loaded once.

    A run's mixed-out mean line goes into the same file under `result:`, so
    comparing what was achieved against what was asked for needs no second
    artefact and no repeat of the CFD.
    """
    from turbigen import case

    config, result = case.read(ran_case.parent / cli.OUTPUT_NAME)

    assert result.converged is True
    assert result.mixed_out is not None
    assert result.mixed_out.shape == result.nominal.shape

    import numpy as np

    # What it achieved is written in the design's own vocabulary, under the
    # names the config's mean_line uses, and is what the stored state gives
    assert 0.0 < float(np.ravel(result.actual["Ma_rel"])[1]) < 1.0
    # To the single precision the stored state is written in, it having been
    # worked out from the state in memory before that was written
    again = config.mean_line.backward(result.mixed_out)
    for name, value in result.actual.items():
        np.testing.assert_allclose(
            value, np.asarray(again[name], float), rtol=1e-4, atol=1e-5
        )
    # Less what the design declares it cannot invert
    assert {name for name, value in again.items() if value is None}.isdisjoint(
        result.actual
    )


def test_run_records_what_ran_it_its_notes_and_on_request_its_grid(run_case):
    """`result: run:` says what ran the solve, a note set on the command line
    is carried into the config written beside it, and --grid keeps the grid
    of a march that did not fall over."""
    from turbigen import case

    argv = ["run", str(run_case), "--grid", "-s", "notes.source=abc1234"]
    assert main.main(argv) == 0

    config, result = case.read(run_case.parent / cli.OUTPUT_NAME)
    assert result.converged is True
    assert (run_case.parent / pipeline.GRID_NAME).is_file()

    assert config.notes == {"source": "abc1234"}
    assert set(result.run) == {
        "turbigen",
        "commit",
        "ember",
        "host",
        "started",
        "finished",
        "elapsed",
    }
    assert result.run["started"] <= result.run["finished"]
    assert result.run["elapsed"] >= 0.0


def test_a_converged_run_leaves_no_grid_unless_asked(ran_case):

    assert not (ran_case.parent / pipeline.GRID_NAME).exists()


def test_no_report_draws_nothing_but_saves_what_it_would_plot(ran_case):
    """--no-report is for a run whose figures nobody will open: no post.pdf, the
    one left by the run before removed, and the data still there for a report
    drawn later."""

    out = ran_case.parent
    assert (out / "post.pdf").is_file()

    assert main.main(["run", str(ran_case), "-f", "--no-report"]) == 0

    assert not (out / "post.pdf").exists()
    assert _report.read_report_data(out / _report.POST_DATA_NAME)

    assert main.main(["report", str(ran_case)]) == 0
    assert (out / "post.pdf").is_file()


def test_no_report_and_svg_are_refused_together(run_case, capsys):
    assert main.main(["run", str(run_case), "--no-report", "--svg"]) == 1

    assert "--no-report" in capsys.readouterr().err


@pytest.mark.parametrize(
    "notes, match",
    [
        ("just text", "mapping"),
        ({"nested": {"a": 1}}, "notes.nested"),
        # What YAML makes of an unquoted 1234, yes, 0123 and 1.10, none of
        # which could be written back as what was typed
        ({"build": 1234}, "notes.build"),
        ({"ok": True}, "notes.ok"),
        ({"hash": 83}, "Quote it"),
        ({"version": 1.1}, "notes.version"),
        ({1: "text"}, "named"),
    ],
)
def test_notes_must_be_a_mapping_of_text(notes, match):
    from turbigen import Config

    data = yaml.safe_load(RUN_CASE)
    with pytest.raises(ValueError, match=match):
        Config.from_dict({**data, "notes": notes})


def test_notes_are_kept_as_written_and_not_stamped():
    """Quoted, a note is the text typed, and it never disowns a stored field."""
    from turbigen import Config

    data = yaml.safe_load(RUN_CASE + "notes: {build: '0123', ok: 'yes'}\n")
    noted = Config.from_dict(data)

    assert noted.notes == {"build": "0123", "ok": "yes"}
    del data["notes"]
    assert restart.design_stamp(noted) == restart.design_stamp(Config.from_dict(data))


@pytest.mark.parametrize("editable, expected", [(True, None), (False, "abc1234")])
def test_the_commit_is_recorded_only_for_an_installed_build(
    monkeypatch, editable, expected
):
    """An editable install's commit is the checkout's at install, gone stale
    by the next commit, so it would name code that did not run."""
    import json
    import types

    direct = {"url": "file:///src", "dir_info": {"editable": editable}}
    distribution = types.SimpleNamespace(read_text=lambda name: json.dumps(direct))
    monkeypatch.setattr(
        pipeline.importlib.metadata, "distribution", lambda name: distribution
    )
    monkeypatch.setitem(
        sys.modules,
        "turbigen._version",
        types.SimpleNamespace(__commit_id__="gabc1234"),
    )

    assert pipeline._installed_commit() == expected


def test_a_report_keeps_the_run_record_of_the_solve(ran_case):
    """A report measures the field again but runs nothing, so what ran the
    field stays as the run wrote it."""
    from turbigen import case

    output = ran_case.parent / cli.OUTPUT_NAME
    _, ran = case.read(output)

    assert main.main(["report", str(ran_case)]) == 0
    _, reported = case.read(output)

    assert ran.run
    assert reported.run == ran.run


def test_report_picks_up_the_field_a_run_left(ran_case):
    """Re-plotting needs no more than the config, and no flag at all.

    The grid is not serialised, so a report re-designs and re-meshes to put the
    stored field back -- seconds against the minutes of the march it stands in
    for, which is why serialising it would not be worth the trouble.

    Re-plotting names the input, not the `output.yaml` the run wrote: what a
    run writes is not a file to hand back to turbigen.
    """
    out = ran_case.parent

    before = (out / "post.pdf").read_bytes()
    (out / "post.pdf").unlink()

    assert main.main(["report", str(ran_case)]) == 0

    # The same pages as the run drew, from the field it left behind.
    assert (out / "post.pdf").is_file()
    assert len((out / "post.pdf").read_bytes()) == pytest.approx(len(before), rel=0.05)


def test_report_records_the_answer_a_stamped_field_holds(ran_case):
    """A re-plot archives an answer indistinguishable from the run's own.

    The run's `output.yaml` is deleted first, so that finding one afterwards
    can only mean the report measured it again: preserving what was already
    there would leave nothing to find.
    """
    from turbigen import case

    out = ran_case.parent

    _, ran = case.read(out / cli.OUTPUT_NAME, design=False)
    (out / cli.OUTPUT_NAME).unlink()

    assert main.main(["report", str(ran_case)]) == 0

    _, reported = case.read(out / cli.OUTPUT_NAME, design=False)
    assert reported is not None
    assert reported.converged is ran.converged
    assert reported.mixed_out is not None
    assert set(reported.error) == set(ran.error)


def test_report_without_a_field_records_no_answer(run_case):
    """The config is worth writing on its own; an answer is not invented."""
    from turbigen import case

    assert main.main(["report", str(run_case)]) == 0

    config, result = case.read(run_case.parent / cli.OUTPUT_NAME, design=False)
    assert result is None
    # Resolved, so it is the config a run would have solved rather than the
    # twenty lines the fixture wrote.
    assert config.solver is not None


def test_report_does_not_drop_an_answer_it_cannot_reproduce(ran_case):
    """An unstamped field is unknown provenance, which is not licence to write.

    The field is rewritten without its stamp, exactly as a run from before
    stamps existed would have left it. The report can still draw it -- and
    does -- but has no way to say which design it solves, so the recorded
    answer stays where it is.
    """
    import numpy as np

    from turbigen import case

    out = ran_case.parent

    field = out / cli.RESTART_NAME
    data = {
        key: value for key, value in np.load(field).items() if key != restart.STAMP_KEY
    }
    np.savez_compressed(field, **data)
    assert restart.read_stamp(field) is None

    assert main.main(["report", str(ran_case)]) == 0

    _, after = case.read(out / cli.OUTPUT_NAME, design=False)
    assert after is not None
    assert after.converged is True
    assert (out / "post.pdf").is_file()


#
# WHAT A RUN WRITES IS NOT A FILE TO RUN ON
#


@pytest.mark.parametrize(
    "verb", ["design", "report", "run", "iterate", "chic", "batch"]
)
def test_no_verb_will_run_on_what_a_run_wrote(ran_case, verb, capsys):
    """One flat rule, `design` included.

    `design` writes nothing and could read this safely, but a rule with an
    exception in it is one more thing to remember, and the exception would buy
    only the ability to type a name that always has an equivalent beside it.
    """

    written = ran_case.parent / cli.OUTPUT_NAME
    assert main.main([verb, str(written)]) == 1

    printed = capsys.readouterr().err
    assert "not one to run on" in printed
    # Named, because the whole point is that there is something else to type:
    # the config the run recorded beside its answer.
    assert str(ran_case.parent / "input.yaml") in printed


def test_output_may_be_run_on_when_o_writes_elsewhere(ran_case, tmp_path):
    """The refusal is about overwriting, not about the name.

    `-o` sends the write to another directory, so the `output.yaml` that was
    read and the one that will be written are different files. Nothing is
    lost, so nothing is refused.
    """

    written = ran_case.parent / cli.OUTPUT_NAME
    before = written.read_text()

    workdir = tmp_path / "variant"
    assert main.main(["run", str(written), "-o", str(workdir), "--no-report"]) == 0

    assert (workdir / cli.OUTPUT_NAME).is_file()
    # The file that was read is untouched.
    assert written.read_text() == before


def test_output_still_refused_when_o_points_back_at_it(ran_case, capsys):
    """A literal `-o` at the file's own directory would still write over it."""
    written = ran_case.parent / cli.OUTPUT_NAME

    assert main.main(
        [
            "run",
            str(written),
            "-o",
            str(ran_case.parent),
            "--no-report",
        ]
    ) == 1
    assert "not one to run on" in capsys.readouterr().err


def test_refusing_an_orphan_output_suggests_adopting_it(tmp_path, capsys):
    """Nothing beside it, so there is nothing to redirect to.

    Copying it to an input is a fine thing to do; it should just be a thing you
    did rather than a thing that happened.
    """
    orphan = tmp_path / "alone"
    orphan.mkdir()
    (orphan / cli.OUTPUT_NAME).write_text(CASE)

    assert main.main(["design", str(orphan / cli.OUTPUT_NAME)]) == 1

    assert "copy it to another name" in capsys.readouterr().err


#
# WORKING SOMEWHERE ELSE
#
# -o moves the whole directory rather than splitting config from output, so
# what these check is that the copy really is the target: everything lands
# beside it, and nothing downstream can tell the difference.
#


def test_out_dir_runs_the_case_somewhere_new(run_case, tmp_path):
    """The workdir holds the config and everything the run wrote."""
    from turbigen._run import batch

    workdir = tmp_path / "runs" / "v2"

    assert main.main(["run", str(run_case), "-o", str(workdir)]) == 0

    for name in (batch.INPUT_NAME, cli.OUTPUT_NAME, cli.RESTART_NAME, "post.pdf"):
        assert (workdir / name).is_file(), name

    # The directory the config came from is left exactly as it was.
    assert sorted(p.name for p in run_case.parent.iterdir()) == [run_case.name]


def test_out_dir_writes_the_config_with_every_default(run_case, tmp_path):
    """What lands there is the config that was run, defaults and all.

    Includes and overrides folded in, and every default written out, so the
    copy repeats the run even after a default has changed.
    """
    from turbigen import Config
    from turbigen._run import batch

    directory = run_case.parent
    fluid, _, rest = RUN_CASE.partition("mean_line:")
    (directory / "fluid.yaml").write_text(fluid)
    run_case.write_text(f"include: [fluid.yaml]\nmean_line:{rest}")

    workdir = tmp_path / "elsewhere"
    assert (
        main.main(
            [
                "run",
                str(run_case),
                "-o",
                str(workdir),
                "-s",
                "mesh.yplus=25.0",
                "--no-report",
            ]
        )
        == 0
    )

    copied = (workdir / batch.INPUT_NAME).read_text()

    # Expanded, because an include resolves against the directory it was
    # written in and would dangle the moment the config moved.
    assert "include" not in copied
    assert "cp: 1005" in copied
    # The override is baked in: the workdir records what was asked for.
    assert "yplus: 25.0" in copied
    # And every default is there: building it and writing it again adds
    # nothing.
    document = yaml.safe_load(copied)
    assert Config.from_dict(document).to_dict() == document


def test_a_run_in_place_records_its_config_beside_it(run_case, caplog):
    """Every directory a solve happened in holds an expanded `input.yaml`.

    A config run where it is, under another name, gets one written beside it,
    overrides and defaults included, the config itself left alone.
    """
    from turbigen import Config
    from turbigen._run import batch

    config = run_case.with_name("case.yaml")
    run_case.rename(config)
    text = config.read_text()

    assert main.main(["run", str(config), "-s", "mesh.yplus=25.0", "--no-report"]) == 0

    written = yaml.safe_load((config.parent / batch.INPUT_NAME).read_text())
    assert written["mesh"]["yplus"] == 25.0
    assert Config.from_dict(written).to_dict() == written
    assert config.read_text() == text

    # The same config again writes the same record, without complaint.
    assert main.main(
        [
            "run",
            str(config),
            "-s",
            "mesh.yplus=25.0",
            "-f",
            "--no-report",
        ]
    ) == 0


def test_a_run_in_place_will_not_replace_an_input_it_did_not_write(
    run_case, capsys
):
    """An `input.yaml` beside the config may be someone's own: -f to replace."""
    from turbigen._run import batch

    config = run_case.with_name("case.yaml")
    run_case.rename(config)
    draft = config.parent / batch.INPUT_NAME
    draft.write_text("# still writing this\n")

    assert main.main(["run", str(config), "--no-report"]) == 1

    assert "is not the config about to be solved" in capsys.readouterr().err
    assert draft.read_text() == "# still writing this\n"
    assert not (config.parent / cli.OUTPUT_NAME).exists()


def test_an_input_yaml_is_rewritten_as_what_was_solved(run_case, tmp_path, capsys):
    """The name is turbigen's, so one run in place is rewritten as what ran.

    As it stands it already says that, and is left as it is. With `-s` it
    would no longer say what was solved, so it is refused until `-f`.
    """
    from turbigen import Config
    from turbigen._run import batch

    directory = tmp_path / "recorded"
    directory.mkdir()
    recorded = directory / batch.INPUT_NAME
    Config.from_file(run_case).to_file(recorded)
    text = recorded.read_text()

    assert main.main(
        [
            "run",
            str(recorded),
            "-s",
            "mesh.yplus=25.0",
            "--no-report",
        ]
    ) == 1
    assert "is not the config about to be solved" in capsys.readouterr().err
    assert recorded.read_text() == text

    assert main.main(["run", str(recorded), "--no-report"]) == 0
    assert recorded.read_text() == text

    assert main.main(
        [
            "run",
            str(recorded),
            "-s",
            "mesh.yplus=25.0",
            "-f",
            "--no-report",
        ]
    ) == 0
    assert yaml.safe_load(recorded.read_text())["mesh"]["yplus"] == 25.0


def test_design_in_place_records_nothing(case):
    """A verb that solves nothing writes no input record."""
    config = case.with_name("case.yaml")
    case.rename(config)

    assert main.main(["design", str(config)]) == 0

    assert sorted(p.name for p in config.parent.iterdir()) == ["case.yaml"]


def test_out_dir_keeps_a_plugin_reachable(tmp_path, clean_registry):
    """The registry is global and filled from the config's own directory.

    Discovery happens against the original before the copy is written, so a
    workdir outside the plugin tree still resolves the type it names.
    """
    plug_dir = tmp_path / "project" / plugins.PLUGIN_DIR_NAME
    plug_dir.mkdir(parents=True)
    (plug_dir / "mine.py").write_text(plugin_source("_t_workdir", "WorkdirStage"))

    case_path = tmp_path / "project" / "stage" / "case.yaml"
    case_path.parent.mkdir()
    case_path.write_text(PLUGIN_CASE.format(name="_t_workdir"))

    # Deliberately outside the tree the plugin lives in.
    workdir = tmp_path / "far" / "away"

    assert main.main(["run", str(case_path), "-o", str(workdir), "--no-report"]) == 1

    # It got far enough to need a mesh, which means the design resolved: a
    # missing plugin fails earlier, on the unknown type.
    from turbigen._run import batch

    assert (workdir / batch.INPUT_NAME).is_file()


def test_out_dir_refuses_several_targets(run_case, tmp_path, capsys):
    """One directory is one run."""
    other = tmp_path / "second"
    other.mkdir()
    (other / "case.yaml").write_text(RUN_CASE)

    status = main.main(
        [
            "run",
            str(run_case),
            str(other / "case.yaml"),
            "-o",
            str(tmp_path / "one"),
            "--no-report",
        ]
    )

    assert status == 1
    assert "-o names one directory" in capsys.readouterr().err


def test_out_dir_is_not_created_for_a_broken_config(case, tmp_path, capsys):
    """Validated before anything is made, so a typo leaves no empty workdir."""
    workdir = tmp_path / "never"

    status = main.main(
        [
            "run",
            str(case),
            "-o",
            str(workdir),
            "-s",
            "mean_line.nope=1",
            "--no-report",
        ]
    )

    assert status == 1
    assert not workdir.exists()


def test_out_dir_keeps_the_field_a_restart_key_names(ran_case, tmp_path, caplog):
    """`-o` must not change what a `restart:` points at.

    Relative to the file that names it, like an include, and written relative
    to the copy -- so the copy still names the same field from deeper down.
    Continuing from what you have while writing somewhere new is the whole of a
    warm start.
    """
    field = ran_case.parent / cli.RESTART_NAME
    with open(ran_case, "a") as stream:
        stream.write(f"\nrestart: {cli.RESTART_NAME}\n")

    warm = tmp_path / "warm"
    with caplog.at_level("INFO", logger="turbigen"):
        status = main.main(["run", str(ran_case), "-o", str(warm), "--no-report"])

    assert status == 0
    assert f"Started from the restart field in {field}" in caplog.text

    from turbigen._run import batch

    copied = yaml.safe_load((warm / batch.INPUT_NAME).read_text())
    assert copied["restart"] == f"../cascade/{cli.RESTART_NAME}"

    # And the answer records the field it started from, relative to itself.
    output = yaml.safe_load((warm / cli.OUTPUT_NAME).read_text())
    assert output["restart"] == f"../cascade/{cli.RESTART_NAME}"


def test_out_dir_will_not_replace_a_config_it_did_not_write(run_case, tmp_path, capsys):
    """The guard the other two do not cover.

    `output.yaml` is never a target and `check_clobber` refuses a recorded
    answer, but a config sitting in the workdir with nothing beside it yet --
    an unrun batch member, or something being drafted -- used to be replaced
    without a word.
    """
    from turbigen._run import batch

    workdir = tmp_path / "notes"
    workdir.mkdir()
    draft = workdir / batch.INPUT_NAME
    draft.write_text("# still writing this\n")

    assert main.main(["run", str(run_case), "-o", str(workdir), "--no-report"]) == 1

    assert "is not the config about to be solved" in capsys.readouterr().err
    assert draft.read_text() == "# still writing this\n"

    # And -f is how you say you meant it.
    assert main.main(
        [
            "run",
            str(run_case),
            "-o",
            str(workdir),
            "-f",
            "--no-report",
        ]
    ) == 0
    assert draft.read_text() != "# still writing this\n"


def test_out_dir_repeats_the_same_config_without_complaint(run_case, tmp_path):
    """Compared as documents, so retrying after a failure is silent.

    Insisting on `-f` to write the same config over itself would be noise, and
    the case it would fire on -- picking a run back up where it fell over -- is
    the one where a prompt helps least.
    """
    workdir = tmp_path / "again"

    assert main.main(["run", str(run_case), "-o", str(workdir), "--no-report"]) == 0

    # As a run that fell over before recording anything would have left it.
    (workdir / cli.OUTPUT_NAME).unlink()
    (workdir / cli.RESTART_NAME).unlink()

    assert main.main(["run", str(run_case), "-o", str(workdir), "--no-report"]) == 0


#
# INTENDED, THOUGH IT LOOKS LIKE A WART EITHER WAY
#


def test_a_failing_target_stops_the_ones_behind_it(run_case, tmp_path, capsys):
    """An exception says the set is wrong, not that one member is unlucky.

    Deliberate: the configs behind a broken one are likely broken the same way,
    and stopping while the message is on screen beats burying it under thirty
    that followed. A solve that merely diverges is different -- that is a 2,
    and the next target still runs.
    """
    directories = []
    for name, text in (
        ("first", RUN_CASE),
        ("broken", RUN_CASE.replace("Ma_blade: 0.3198", "Ma_blade: nonsense")),
        ("third", RUN_CASE),
    ):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "case.yaml").write_text(text)
        directories.append(directory)

    status = main.main(
        [
            "run",
            *[str(d / "case.yaml") for d in directories],
            "--no-report",
        ]
    )

    assert status == 1
    assert "must be float" in capsys.readouterr().err

    assert (directories[0] / cli.OUTPUT_NAME).is_file()
    assert not (directories[2] / cli.OUTPUT_NAME).exists()


def test_a_failed_run_keeps_its_workdir(run_case, tmp_path):
    """The transcript of a failure is the most useful thing in the directory.

    A numbered workdir consumes its number too. Both are intended: deleting the
    evidence to keep the filing tidy is the wrong trade, and a number is cheap.
    """
    pattern = str(tmp_path / "runs" / "v%")

    # No mesh section, so the run fails after the workdir has been made.
    assert main.main(
        [
            "run",
            str(run_case),
            "-o",
            pattern,
            "-s",
            "mesh=null",
            "--no-report",
        ]
    ) == 1

    from turbigen._run import batch

    failed = tmp_path / "runs" / "v0000"
    assert (failed / batch.INPUT_NAME).is_file()
    assert (failed / cli.LOG_NAME).is_file()

    # And the number it burned is not handed out again.
    assert main.main(["run", str(run_case), "-o", pattern, "--no-report"]) == 0
    assert (tmp_path / "runs" / "v0001" / cli.OUTPUT_NAME).is_file()


def test_out_dir_numbers_a_placeholder(run_case, tmp_path):
    """`-o runs/v%` is the next free `runs/vNNNN`."""
    for expected in ("v0000", "v0001", "v0002"):
        assert (
            main.main(
                [
                    "run",
                    str(run_case),
                    "-o",
                    str(tmp_path / "runs" / "v%"),
                    "--no-report",
                ]
            ) == 0
        )
        assert (tmp_path / "runs" / expected / cli.OUTPUT_NAME).is_file()


def test_numbering_carries_on_past_a_deleted_directory(tmp_path):
    """Counted from the highest that exists, not from how many there are.

    The property `batch` needed first: a run deleted from the middle must not
    let the next one take a later one's number.
    """
    for name in ("v0000", "v0003"):
        (tmp_path / name).mkdir()

    assert cli.next_numbered_dir(tmp_path, "v") == tmp_path / "v0004"


def test_a_placeholder_may_carry_a_suffix(tmp_path):
    """The number goes where the % is, not always at the end."""
    (tmp_path / "x0000_hot").mkdir()

    assert cli.resolve_workdir(tmp_path / "x%_hot") == tmp_path / "x0001_hot"


def test_numbering_ignores_what_is_not_numbered(tmp_path):
    """Something else living beside them is not ours to interpret."""
    (tmp_path / "v0000").mkdir()
    (tmp_path / "vnotes").mkdir()
    (tmp_path / "v0001.txt").write_text("")

    assert cli.next_numbered_dir(tmp_path, "v") == tmp_path / "v0001"


def test_a_claimed_number_is_not_offered_twice(tmp_path):
    """Two runs launched together must not land in one directory.

    Scanning says what is free and creating says it is taken; asking without
    taking hands the same answer to everyone who asks before the first of them
    writes anything. Threaded here because the claim is a filesystem operation
    and the interleaving is what is under test, not the arithmetic.
    """
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        claimed = list(
            pool.map(lambda _: cli.resolve_workdir(tmp_path / "v%"), range(16))
        )

    assert len(set(claimed)) == len(claimed)
    assert all(path.is_dir() for path in claimed)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        f"v{i:0{cli.DIGITS}d}" for i in range(16)
    ]


def test_a_path_without_a_placeholder_is_not_created(tmp_path):
    """Only a number needs claiming; a named directory is nobody else's to take.

    So resolving one stays the pure answer it always was, and the directory
    appears where it always did --- when the config is copied into it.
    """
    resolved = cli.resolve_workdir(tmp_path / "exactly_here")

    assert not resolved.exists()


def test_a_path_without_a_placeholder_is_taken_as_typed(tmp_path):
    """Numbering is asked for, never imposed."""
    assert cli.resolve_workdir(tmp_path / "exactly_here") == tmp_path / "exactly_here"


@pytest.mark.parametrize(
    ("pattern", "message"),
    [
        ("a%/b%", "at most one"),
        ("%/case", "last part of a path"),
    ],
)
def test_a_placeholder_that_cannot_be_numbered_says_so(tmp_path, pattern, message):
    with pytest.raises(ValueError, match=message):
        cli.resolve_workdir(tmp_path / pattern)


def test_a_numbered_workdir_never_needs_force(run_case, tmp_path):
    """Free by construction, so there is never an answer in it to refuse.

    Numbering and -f are the two ways of not losing a run, and asking for one
    means never needing the other.
    """
    pattern = str(tmp_path / "runs" / "v%")

    for _ in range(2):
        assert main.main(["run", str(run_case), "-o", pattern, "--no-report"]) == 0

    assert sorted(p.name for p in (tmp_path / "runs").iterdir()) == ["v0000", "v0001"]


#
# REPLACING AN ANSWER
#


def test_running_again_refuses_to_replace_an_answer(ran_case, capsys):
    """One rule, whatever the number of targets."""

    assert main.main(["run", str(ran_case), "--no-report"]) == 1

    printed = capsys.readouterr().err
    assert "already records an answer" in printed
    # Both ways out are offered, because they mean different things.
    assert "-f" in printed and "-o" in printed


def test_force_replaces_an_answer(ran_case):

    assert main.main(["run", str(ran_case), "-f", "--no-report"]) == 0


def test_out_dir_needs_no_force(ran_case, tmp_path):
    """The point of -o: a variant goes somewhere new, so nothing is at risk."""

    assert main.main(
        [
            "run",
            str(ran_case),
            "-o",
            str(tmp_path / "variant"),
            "--no-report",
        ]
    ) == 0


def test_report_does_not_advise_a_force_it_lacks(run_case, tmp_path, capsys):
    """Refused over another config, it says what report itself can do."""
    from turbigen._run import batch

    workdir = tmp_path / "drawn"
    command = ["report", str(run_case), "-o", str(workdir)]
    assert main.main(command) == 0
    recorded = (workdir / batch.INPUT_NAME).read_text()

    assert main.main(command + ["-s", "mesh.yplus=25.0"]) == 1

    printed = capsys.readouterr().err
    assert "is not the config about to be solved" in printed
    assert "-f" not in printed and "-o" in printed
    assert (workdir / batch.INPUT_NAME).read_text() == recorded


@pytest.mark.parametrize("verb", ["design", "report"])
def test_a_verb_with_no_answer_to_lose_never_refuses(run_case, tmp_path, verb):
    """Scoped by capability, so neither needs naming.

    `design` writes nothing at all and `report` never removes an answer it did
    not reach, so neither can be the thing that loses one. Both used to refuse
    here, and to advise a --force that argparse rejects.
    """
    second = tmp_path / "second"
    second.mkdir()
    (second / "case.yaml").write_text(RUN_CASE)

    for path in (run_case, second / "case.yaml"):
        assert main.main(["run", str(path)]) == 0

    assert main.main([verb, str(run_case), str(second / "case.yaml")]) == 0


def test_a_reported_case_is_not_a_run_one(run_case):
    """A config-only `output.yaml` records no answer, so it blocks nothing.

    Plotting a batch and then running it is an ordinary thing to do, and used
    to be refused on the grounds that answers would be lost when there were
    none.
    """
    assert main.main(["report", str(run_case)]) == 0
    assert (run_case.parent / cli.OUTPUT_NAME).is_file()

    assert main.main(["run", str(run_case)]) == 0


#
# THE ITERATE VERB
#


ITERATE_CASE = (
    RUN_CASE
    + """
iterate:
  correct:
    - type: deviation
    - type: incidence
"""
)


@pytest.fixture
def iterate_case(tmp_path):
    directory = tmp_path / "iterate"
    directory.mkdir()
    path = directory / "case.yaml"
    path.write_text(ITERATE_CASE)
    return path


@pytest.fixture(scope="session")
def _iterated(once):
    def make(directory):
        case = _make_case(directory, "iterate", ITERATE_CASE)
        assert main.main(["iterate", str(case), "-o", str(directory / "run")]) == 0

    return once("iterated", make) / "run"


@pytest.fixture
def iterated_run(_iterated, tmp_path):
    """`iterate_case` iterated with `-o`: a copy of the directory it wrote, made
    once for every test that only reads or reports one."""
    return shutil.copytree(_iterated, tmp_path / "run")


def test_every_run_records_what_the_iterators_measured(iterate_case):
    """Iterating or not: these are observations of the flow, and only a solved
    grid holds them."""
    from turbigen import case

    assert main.main(["run", str(iterate_case), "--no-report"]) == 0

    _, result = case.read(iterate_case.parent / cli.OUTPUT_NAME, design=False)

    assert set(result.error) == {"dchi_TE[0]", "dchi_LE[0][0]"}
    assert all(isinstance(value, float) for value in result.error.values())


def test_a_report_hands_the_chain_the_whole_trajectory(tmp_path, monkeypatch):
    """The dispatch that lets the loop be drawn without a `Result` carrying it.

    An ordinary `Post` draws one design and is handed the last pair; a
    `PostChain` draws the sequence and is handed all of it. Both come off the
    same trajectory, so nothing has to be read back off disk and nothing about
    other designs rides on a `Result`.
    """
    from turbigen import post

    seen = {}

    class _Chained(post.PostChain):
        def report(self, trajectory):
            seen["chain"] = list(trajectory)
            return []

    class _One(post.Post):
        type = "_test_one"

        def report(self, config, result):
            seen["post"] = (config, result)
            return []

    monkeypatch.setattr(post, "STANDARD_CHAIN", (_Chained(),))
    monkeypatch.setattr(post, "STANDARD", (_One(),))

    import yaml

    from turbigen.config import Config
    from turbigen.result import Result

    config = Config.from_dict(yaml.safe_load(CASE))
    # Distinguishable, so that "the last pair" is a claim about which one and
    # not merely about the shape of it.
    trajectory = [(config, Result(error={"k": float(i)})) for i in range(3)]

    _report.write_report(trajectory, tmp_path)

    assert seen["chain"] == trajectory
    assert seen["post"][1] is trajectory[-1][1]


def _iterations_drawn(directory):
    """The iteration plot's data in the report saved in `directory`, or None."""
    from turbigen import post

    entries = _report.read_report_data(directory / _report.POST_DATA_NAME)
    found = entries.get(_report.data_key(post.IterationPlot()))
    return None if found is None else found[1]


def test_reporting_a_finished_loop_again_draws_its_iterations(iterated_run):
    """The iterations recorded under the run are read back, so plotting a
    finished run again keeps the history its own report drew."""
    out = iterated_run
    live = _iterations_drawn(out)
    assert live is not None and live.n >= 2

    from turbigen._run import batch

    assert main.main(["report", str(out / batch.INPUT_NAME)]) == 0
    again = _iterations_drawn(out)

    assert again.n == live.n
    for group_live, group_again in zip(live.groups, again.groups, strict=True):
        for page_live, page_again in zip(group_live.pages, group_again.pages, strict=True):
            for knob_live, knob_again in zip(page_live.knobs, page_again.knobs, strict=True):
                assert knob_again.name == knob_live.name
                assert list(knob_again.error) == list(knob_live.error)
                assert list(knob_again.clipped) == list(knob_live.clipped)


def test_a_report_that_cannot_reproduce_the_answer_still_draws_the_loop(iterated_run):
    """The history is a record, kept as the recorded answer is, not
    something only a reproduced answer earns."""
    out = iterated_run
    n = _iterations_drawn(out).n
    (out / restart.RESTART_NAME).unlink()

    from turbigen._run import batch

    assert main.main(["report", str(out / batch.INPUT_NAME)]) == 0

    assert _iterations_drawn(out).n == n


def test_a_record_that_will_not_read_costs_only_the_loop(iterated_run, caplog):
    """An iteration recorded under an older schema is no reason for the rest of
    the report to fail; the loop is left out, with a warning."""
    out = iterated_run
    record = out / "iter_0000" / cli.OUTPUT_NAME
    record.write_text("not_a_key: 1\n" + record.read_text())

    from turbigen._run import batch

    with caplog.at_level(logging.WARNING, logger="turbigen"):
        assert main.main(["report", str(out / batch.INPUT_NAME)]) == 0

    assert _iterations_drawn(out) is None
    assert any("design loop is not drawn" in r.getMessage() for r in caplog.records)


def test_reporting_one_iteration_draws_the_iterations_before_it(iterate_case, tmp_path):
    """An iteration's report is drawn as the loop drew it then: from the
    first iteration up to that one."""
    out = tmp_path / "run"
    main.main(["iterate", str(iterate_case), "-o", str(out), "-s", "iterate.max_iter=2"])

    from turbigen._run import batch

    assert main.main(["report", str(out / "iter_0001" / batch.INPUT_NAME)]) == 0

    assert _iterations_drawn(out / "iter_0001").n == 2


SETTLED_CASE = ITERATE_CASE.replace(
    "    - type: deviation\n", "    - type: deviation\n      tolerance: 20.0\n"
).replace("    - type: incidence\n", "")
"""One iterator, at a tolerance loose enough that a single pass settles it.

Absurd on purpose: what these check is what a settled run leaves behind, and
paying for a genuine convergence would be minutes of CFD to learn nothing more.

Incidence is dropped rather than loosened, because it is measured as a swept
angle around the nose and this mesh does not resolve one --- five nodes to a
leading edge radius, which is some twenty degrees of nose to a cell. No
tolerance makes that meaningful, and these tests are about a settled run's
directory rather than about what settled it.
"""


@pytest.fixture
def settled_case(tmp_path):
    directory = tmp_path / "settled"
    directory.mkdir()
    path = directory / "case.yaml"
    path.write_text(SETTLED_CASE)
    return path


def test_an_unsettled_design_keeps_every_iteration_whole(iterate_case):
    """The history is exactly what you came to look at when it did not settle.

    Nothing is promoted either, so a root `output.yaml` keeps its meaning:
    this design converged. A directory without one has iterations to read.
    """
    out = iterate_case.parent

    assert main.main(["iterate", str(iterate_case), "-s", "iterate.max_iter=2"]) == 2

    for i_iter in range(2):
        iter_dir = out / f"iter_{i_iter:04d}"
        for name in (cli.OUTPUT_NAME, cli.RESTART_NAME, cli.HISTORY_NAME, "post.pdf"):
            assert (iter_dir / name).is_file(), name

    assert not (out / cli.OUTPUT_NAME).exists()
    assert not (out / cli.RESTART_NAME).exists()


def test_iterations_are_warped_from_the_last_one_meshed(
    iterate_case, meshes, monkeypatch
):
    """Each input names that one's, and says so where its own was meshed instead."""
    from turbigen import case
    from turbigen.mesh._hmesh import H

    warps = iter([False, True])

    class Reference:
        """A grid that will not go onto the first design asked of it."""

        def __init__(self, grid, machine):
            self.grid = grid

        def onto(self, machine):
            return self.grid.copy() if next(warps) else None

    monkeypatch.setattr(H, "warps", True)
    monkeypatch.setattr(H, "reference", lambda self, *a: Reference(*a))

    argv = ["iterate", str(iterate_case), "--no-report"]
    argv += ["-s", "iterate.max_iter=3", "-s", "iterate.warp_mesh=true"]
    assert main.main(argv) == 0

    # The third settles, so its answer has moved up and names the same file there
    out = iterate_case.parent
    meshed = str((out / "iter_0001" / "input.yaml").resolve())
    for name, want in (
        ("iter_0000/input.yaml", None),
        ("iter_0000/output.yaml", None),
        ("iter_0001/input.yaml", None),
        ("iter_0001/output.yaml", None),
        ("iter_0002/input.yaml", meshed),
        ("output.yaml", meshed),
    ):
        config, _ = case.read(out / name, design=False)
        assert config.mesh.warp_from == want, name
    text = (out / "iter_0002" / "input.yaml").read_text()
    assert "warp_from: ../iter_0001/input.yaml" in text
    assert len(meshes) == 2


def test_only_the_first_iteration_soft_starts(iterate_case, marches):
    """Once per invocation, not once per iteration.

    Every pass after the first begins from the field the last one reached,
    which is a solution to very nearly this design -- the guess a soft start
    exists to manufacture. Paying for one again each time would be most of a
    second march, every iteration, for a field that is already there.
    """
    code = main.main(
        [
            "iterate",
            str(iterate_case),
            "-s",
            "iterate.max_iter=2",
            "-s",
            "solver.n_step_soft=5",
            "--no-report",
        ]
    )

    assert code == 2  # Two iterations is not enough to settle this design.

    # Iteration 0 marches twice, iteration 1 once.
    assert [march.n_step for march in marches] == [5, 10, 10]


def test_a_later_iteration_retries(iterate_case, marches, monkeypatch):
    """The case a retry is for: a chained restart that blows up.

    Iteration 1 starts hard from iteration 0's field, and its march is made to
    diverge. It is rebuilt from that same field and marched again behind a soft
    start, rather than ending the loop.
    """
    diverge(monkeypatch, 2)

    code = main.main(
        [
            "iterate",
            str(iterate_case),
            "-s",
            "iterate.max_iter=2",
            "-s",
            "solver.n_step_soft=5",
            "-s",
            "solver.n_step_retry=5",
            "--no-report",
        ]
    )

    assert code == 2  # Two iterations is not enough to settle this design.

    # Iteration 0 soft starts; iteration 1 diverges, retries soft, then marches.
    assert [march.n_step for march in marches] == [5, 10, 10, 5, 10]


def test_later_iterations_march_the_restart_steps(iterate_case, marches, monkeypatch):
    """The first is in full, and a retry of a later one is as short as it was."""
    diverge(monkeypatch, 1)

    code = main.main(
        [
            "iterate",
            str(iterate_case),
            "-s",
            "iterate.max_iter=2",
            "-s",
            "solver.n_step_restart=4",
            "-s",
            "solver.n_step_retry=5",
            "--no-report",
        ]
    )

    assert code == 2  # Two iterations is not enough to settle this design.
    assert [march.n_step for march in marches] == [10, 4, 5, 4]


def test_a_design_from_a_short_solve_is_confirmed(settled_case, marches, monkeypatch):
    """The last iteration solves the same design in full, and is what is kept."""
    from turbigen.iterate import _loop

    verdicts = iter([False, True, True])
    monkeypatch.setattr(_loop, "converged", lambda config, result: next(verdicts))

    out = settled_case.parent
    code = main.main(
        [
            "iterate",
            str(settled_case),
            "-s",
            "iterate.max_iter=2",
            "-s",
            "solver.n_step_restart=4",
            "--no-report",
        ]
    )

    assert code == 0
    assert [march.n_step for march in marches] == [10, 4, 10]
    assert (out / cli.OUTPUT_NAME).is_file()
    assert len(list(out.glob("iter_*"))) == 3


def test_a_settled_design_leaves_a_run_directory(settled_case):
    """A finished iterate reads as a run, because that is what it is now."""
    out = settled_case.parent

    assert main.main(["iterate", str(settled_case), "-s", "iterate.max_iter=3"]) == 0

    for name in (cli.OUTPUT_NAME, cli.RESTART_NAME, cli.HISTORY_NAME, "post.pdf"):
        assert (out / name).is_file(), name


def test_nothing_a_run_leaves_is_a_symlink(settled_case):
    """Moved, not linked. There is no `final`, and never a link to follow.

    A copy would duplicate megabytes and let two files disagree; a link avoids
    both but needs a filesystem that has them, and left one answer reachable by
    two paths -- which `database` counted twice.
    """
    out = settled_case.parent

    assert main.main(
        [
            "iterate",
            str(settled_case),
            "-s",
            "iterate.max_iter=3",
            "--no-report",
        ]
    ) == 0

    assert not (out / "final").exists()
    assert not any(entry.is_symlink() for entry in out.rglob("*"))


def test_a_settled_design_prunes_its_iterations(tmp_path):
    """Kilobytes stay, megabytes go, and the final one has moved up.

    Built by hand rather than iterated to: what is under test is the tidy-up,
    and three passes of real CFD would take minutes to produce files whose
    contents do not matter.
    """
    from turbigen._run import batch

    names = (
        batch.INPUT_NAME,
        cli.OUTPUT_NAME,
        cli.HISTORY_NAME,
        "post.pdf",
        "post.json.gz",
        pipeline.GRID_NAME,
        pipeline.CUTS_NAME,
    )
    for i_iter in range(3):
        iter_dir = tmp_path / f"iter_{i_iter:04d}"
        iter_dir.mkdir()
        for name in (*names, cli.RESTART_NAME):
            (iter_dir / name).write_text(f"{i_iter} {name}")

    field = loop.promote_final(tmp_path, tmp_path / "iter_0002", converged=True)

    # The last iteration's artefacts are the run's artefacts now.
    assert field == tmp_path / cli.RESTART_NAME
    for name in loop.PROMOTED:
        assert (tmp_path / name).read_text() == f"2 {name}"

    # Its own directory keeps the config that produced it, and nothing else.
    assert sorted(p.name for p in (tmp_path / "iter_0002").iterdir()) == [
        batch.INPUT_NAME
    ]

    # The ones before it keep what is worth keeping.
    for i_iter in range(2):
        kept = sorted(p.name for p in (tmp_path / f"iter_{i_iter:04d}").iterdir())
        assert kept == sorted(loop.KEPT_PER_ITERATION)


def test_promoting_clears_what_an_earlier_run_left(tmp_path):
    """A grid or report from before is not left beside a field it did not
    come from, when the settled iteration has none of its own."""
    from turbigen._run import batch

    iter_dir = tmp_path / "iter_0000"
    iter_dir.mkdir()
    for name in (batch.INPUT_NAME, cli.OUTPUT_NAME, cli.RESTART_NAME):
        (iter_dir / name).write_text(f"new {name}")
    for name in (pipeline.GRID_NAME, "post.pdf"):
        (tmp_path / name).write_text(f"old {name}")

    loop.promote_final(tmp_path, iter_dir, converged=True)

    assert (tmp_path / cli.RESTART_NAME).read_text() == f"new {cli.RESTART_NAME}"
    assert not (tmp_path / pipeline.GRID_NAME).exists()
    assert not (tmp_path / "post.pdf").exists()


def test_a_copied_config_is_replaced_by_the_settled_design(tmp_path):
    """Under -o the root config is turbigen's own, so the settled design's goes
    over it, starting from the field promoted beside it; otherwise the root
    config is someone's file and is left alone."""
    from turbigen._run import batch

    for promote, expected in ((True, "settled"), (False, "start")):
        out = tmp_path / str(promote)
        iter_dir = out / "iter_0000"
        iter_dir.mkdir(parents=True)
        (out / batch.INPUT_NAME).write_text(yaml.safe_dump({"design": "start"}))
        (iter_dir / batch.INPUT_NAME).write_text(
            yaml.safe_dump({"design": "settled", "restart": None})
        )
        (iter_dir / cli.RESTART_NAME).write_text("field")

        loop.promote_final(out, iter_dir, converged=True, promote_input=promote)

        root = yaml.safe_load((out / batch.INPUT_NAME).read_text())
        assert root["design"] == expected
        if promote:
            assert root["restart"] == cli.RESTART_NAME
            assert (out / cli.RESTART_NAME).is_file()

        # The iteration keeps its own config either way.
        kept = yaml.safe_load((iter_dir / batch.INPUT_NAME).read_text())
        assert kept["design"] == "settled"


def test_promoted_files_glob_the_same_database(tmp_path):
    """Both were written one directory further down."""
    from turbigen._run import batch

    iter_dir = tmp_path / "iter_0000"
    iter_dir.mkdir()
    for name in (batch.INPUT_NAME, cli.OUTPUT_NAME):
        data = {"restart": None, "database": {"path": "../../runs/*/output.yaml"}}
        (iter_dir / name).write_text(yaml.safe_dump(data))

    loop.promote_final(tmp_path, iter_dir, converged=True, promote_input=True)

    for name in (batch.INPUT_NAME, cli.OUTPUT_NAME):
        promoted = yaml.safe_load((tmp_path / name).read_text())
        assert promoted["database"]["path"] == "../runs/*/output.yaml"


def test_a_settled_copy_re_runs_from_its_own_field(settled_case, tmp_path, caplog):
    """The whole point: the promoted config and its field go together."""
    from turbigen._run import batch

    out = tmp_path / "copy"
    assert main.main(["iterate", str(settled_case), "-o", str(out), "--no-report"]) == 0

    root = out / batch.INPUT_NAME
    assert yaml.safe_load(root.read_text())["restart"] == cli.RESTART_NAME

    with caplog.at_level("INFO", logger="turbigen"):
        assert main.main(["run", str(root), "-f", "--no-report"]) == 0
    assert f"Started from the restart field in {out / cli.RESTART_NAME}" in caplog.text


def test_promotion_keeps_each_restart_record_pointing_somewhere_true(tmp_path):
    """What each file says it started from survives the move and the prune.

    The promoted `output.yaml` still names the field its run started from,
    rebased onto where it now sits, though pruning has removed it: a record.
    An input whose field was pruned is cleared, so re-solving it alone starts
    from the guess rather than refusing; one whose field survives keeps it.
    """
    from turbigen._run import batch

    seed = tmp_path / "seed.npz"
    seed.write_text("seed")
    starts = [str(seed), "../iter_0000/restart.npz", "../iter_0001/restart.npz"]
    for i_iter, start in enumerate(starts):
        iter_dir = tmp_path / f"iter_{i_iter:04d}"
        iter_dir.mkdir()
        for name in (batch.INPUT_NAME, cli.OUTPUT_NAME):
            (iter_dir / name).write_text(yaml.safe_dump({"restart": start}))
        (iter_dir / cli.RESTART_NAME).write_text(f"{i_iter}")

    loop.promote_final(tmp_path, tmp_path / "iter_0002", converged=True)

    def restart(path):
        return yaml.safe_load(path.read_text())["restart"]

    assert restart(tmp_path / cli.OUTPUT_NAME) == "iter_0001/restart.npz"
    assert restart(tmp_path / "iter_0000" / batch.INPUT_NAME) == str(seed)
    for i_iter in (1, 2):
        iter_dir = tmp_path / f"iter_{i_iter:04d}"
        assert restart(iter_dir / batch.INPUT_NAME) is None
    assert restart(tmp_path / "iter_0001" / cli.OUTPUT_NAME) == starts[1]


def test_each_iteration_records_the_field_it_started_from(iterate_case):
    """So that re-solving one alone starts where it did."""
    from turbigen._run import batch

    out = iterate_case.parent
    assert main.main(
        [
            "iterate",
            str(iterate_case),
            "-s",
            "iterate.max_iter=2",
            "--no-report",
        ]
    ) == 2

    for name in (batch.INPUT_NAME, cli.OUTPUT_NAME):
        first = yaml.safe_load((out / "iter_0000" / name).read_text())
        second = yaml.safe_load((out / "iter_0001" / name).read_text())
        assert first["restart"] is None
        assert second["restart"] == f"../iter_0000/{cli.RESTART_NAME}"


def test_an_unsettled_design_is_pruned_of_nothing(tmp_path):
    from turbigen._run import batch

    iter_dir = tmp_path / "iter_0000"
    iter_dir.mkdir()
    names = (batch.INPUT_NAME, cli.OUTPUT_NAME, cli.RESTART_NAME, "post.pdf")
    for name in names:
        (iter_dir / name).write_text(name)

    field = loop.promote_final(tmp_path, iter_dir, converged=False)

    assert field == iter_dir / cli.RESTART_NAME
    assert sorted(p.name for p in iter_dir.iterdir()) == sorted(names)
    assert not (tmp_path / cli.OUTPUT_NAME).exists()


def test_iterate_leaves_every_iteration_runnable(iterate_case):
    """Each pass records the design it solved, which exists nowhere else.

    The iterator moves the knobs in memory, so the datum plus the `iterate:`
    section reproduces the sequence but not any one member of it. Without this
    the only record of what `iter_0001` solved would be the config half of its
    own `output.yaml` -- which is not a file turbigen will read back.
    """
    from turbigen import case
    from turbigen._run import batch

    out = iterate_case.parent

    main.main(["iterate", str(iterate_case), "-s", "iterate.max_iter=2", "--no-report"])

    knobs = []
    for i_iter in range(2):
        written = out / f"iter_{i_iter:04d}" / batch.INPUT_NAME
        assert written.is_file()

        config, result = case.read(written, design=False)
        # The input to that pass, so it carries no answer of its own.
        assert result is None
        knobs.append(config.blades[0].sections[0].dchi_TE)

    # The whole point: the two passes solved different designs.
    assert knobs[0] != knobs[1]


def test_reporting_one_iteration_uses_the_field_beside_it(iterate_case):
    """An iteration directory is addressable on its own, and re-plots in place."""
    out = iterate_case.parent

    main.main(["iterate", str(iterate_case), "-s", "iterate.max_iter=2"])

    from turbigen._run import batch

    iter_dir = out / "iter_0001"
    (iter_dir / "post.pdf").unlink()

    assert main.main(["report", str(iter_dir / batch.INPUT_NAME)]) == 0

    assert (iter_dir / "post.pdf").is_file()


@pytest.mark.filterwarnings("ignore::ember.nonreflecting.UnsupportedMeanStateWarning")
@pytest.mark.filterwarnings("ignore:invalid value")
@pytest.mark.filterwarnings("ignore:divide by zero")
@pytest.mark.filterwarnings("ignore:overflow encountered")
def test_a_diverged_iteration_stops_the_loop_rather_than_crashing_it(
    iterate_case, capsys
):
    """A march that blew up is an answer about the design, not a broken tool.

    The loop has always known what to do with one -- stop, and keep the design
    that produced it -- but could not get there: measuring the iterators is
    strict, and a field of NaNs has no mixed-out mean line to read an exit
    angle off, so the `MeasurementError` came out of the solve as a traceback
    and took the whole invocation with it, exit 1 and no answer written.
    """
    code = main.main(
        [
            "iterate",
            str(iterate_case),
            "-s",
            "solver.cfl=50.0",
            "--no-report",
        ]
    )

    # A failed solve, not a failed program.
    assert code == 2

    printed = capsys.readouterr().err
    assert "diverged, so there is nothing to correct towards" in printed
    assert "Traceback" not in printed

    # And the iteration that diverged is on disk to be looked at, field,
    # history, whole grid and all.
    iter_dir = iterate_case.parent / "iter_0000"
    for name in (cli.RESTART_NAME, cli.HISTORY_NAME, pipeline.GRID_NAME):
        assert (iter_dir / name).is_file(), name


def test_iterate_puts_its_answer_where_a_run_would_have(settled_case):
    """`output.yaml` means what this run achieved, whichever verb produced it.

    A real file rather than the link this used to be, so a script reading a
    result, a database glob and a `--restart` all see one answer in one place.
    """
    from turbigen import case

    assert main.main(
        [
            "iterate",
            str(settled_case),
            "-s",
            "iterate.max_iter=3",
            "--no-report",
        ]
    ) == 0

    answer = settled_case.parent / cli.OUTPUT_NAME
    assert answer.is_file() and not answer.is_symlink()

    _, result = case.read(answer, design=False)
    assert result is not None
    assert result.converged is True


def test_iterate_moves_the_design_and_records_why(iterate_case):
    """Each iteration archives the config it ran and the error it measured.

    Together those are one sample of "this design gave that mismatch", which is
    what any later fit over an archive of runs would be built from.
    """
    from turbigen import case

    out = iterate_case.parent
    # Unclipped, so the step is the rule and nothing else. This mesh reads a
    # large incidence --- its leading edge carries some twenty degrees of nose
    # to a cell --- and the default two degree clip would bound the step before
    # the rule got to set it.
    main.main(
        [
            "iterate",
            str(iterate_case),
            "-s",
            "iterate.max_iter=2",
            "-s",
            "iterate.correct.1.clip=0",
            "--no-report",
        ]
    )

    first, first_result = case.read(out / "iter_0000" / cli.OUTPUT_NAME, design=False)
    second, _ = case.read(out / "iter_0001" / cli.OUTPUT_NAME, design=False)

    # The case recambers its leading edge 10 degrees off the flow, so the
    # incidence is measured well away from the target. Its sign follows the
    # stator's inlet angle, negative here, so the error comes out positive.
    error = first_result.error["dchi_LE[0][0]"]
    assert error > 1.0

    # By the rule the stepper states, from the error this run recorded: the
    # first iteration has no history to improve on the declared gain.
    gain = iterate.Incidence().gain
    before = first.blades[0].sections[0].dchi_LE
    after = second.blades[0].sections[0].dchi_LE
    assert after == pytest.approx(before - gain * error)


@pytest.mark.parametrize("elsewhere", [False, True])
def test_iterate_starts_from_the_database(elsewhere, iterate_case, tmp_path):
    """A design near one already solved starts where that one finished.

    The archive is fabricated rather than solved: what is under test is that
    the verb reads the key, anchors the glob on the config file and applies the
    prediction before the first run, none of which needs a march to prove. One
    sample, so every query sits on top of it and the answer is exact. The glob
    is the config file's wherever `-o` puts the run.
    """
    from turbigen import Config, Result, case

    archived = Config.from_file(iterate_case)
    archived = iterate.Deviation().with_unknowns(archived, {"dchi_TE[0]": 4.5})
    archived = iterate.Incidence().with_unknowns(archived, {"dchi_LE[0][0]": -3.25})

    directory = tmp_path / "archive" / "000"
    directory.mkdir(parents=True)
    case.write(
        directory / cli.OUTPUT_NAME,
        archived,
        Result(converged=True, error={"dchi_TE[0]": 0.0, "dchi_LE[0][0]": 0.0}),
    )

    out = tmp_path / "with_database"
    out.mkdir()
    with_database = out / "case.yaml"
    with_database.write_text(
        ITERATE_CASE + f'\ndatabase:\n  path: "../archive/*/{cli.OUTPUT_NAME}"\n'
    )

    main.main(
        [
            "iterate",
            str(with_database),
            "-s",
            "iterate.max_iter=1",
            "--no-report",
            *(["-o", str(tmp_path / "some" / "where")] if elsewhere else []),
        ]
    )
    if elsewhere:
        out = tmp_path / "some" / "where"

    started, _ = case.read(out / "iter_0000" / cli.OUTPUT_NAME, design=False)

    assert _loop.unknowns(started)["dchi_TE[0]"] == pytest.approx(4.5)
    assert _loop.unknowns(started)["dchi_LE[0][0]"] == pytest.approx(-3.25)


#
# THE BATCH VERB
#


BATCH_CASE = (
    CASE
    + """
batch:
  seed: 0
  bounds:
    mean_line.psi: [1.4, 1.8]
"""
)


@pytest.fixture
def batch_case(tmp_path):
    """A datum config, in the directory its batches will be written into."""
    directory = tmp_path / "datum"
    directory.mkdir()
    path = directory / "case.yaml"
    path.write_text(BATCH_CASE)
    return path


def test_batch_writes_members_named_by_sequence_index(batch_case):
    assert main.main(["batch", str(batch_case), "-n", "4"]) == 0

    batch = batch_case.parent / "batch_0000"

    # A directory each, because one directory is one run: it is what gives
    # every member an output.yaml of its own to be run into.
    assert sorted(p.name for p in batch.glob("*/")) == [
        "0000",
        "0001",
        "0002",
        "0003",
    ]
    assert (batch / "0000" / "input.yaml").is_file()


def test_batch_prints_the_batch_directory(batch_case, capsys):
    """The one thing on stdout: a numbered batch cannot be named in advance."""
    main.main(["batch", str(batch_case), "-n", "2"])

    assert capsys.readouterr().out.strip() == str(batch_case.parent / "batch_0000")


def test_batch_members_are_runnable_designs(batch_case):
    from turbigen import Config

    main.main(["batch", str(batch_case), "-n", "2"])

    for member in (batch_case.parent / "batch_0000").glob("*/input.yaml"):
        config = Config.from_file(member)
        assert config.batch is None
        assert 1.4 <= config.mean_line.psi <= 1.8
        config.design()


def test_batch_continue_carries_on_into_a_new_batch(batch_case):
    """Nothing is written into an existing batch, so nothing can be lost."""
    main.main(["batch", str(batch_case), "-n", "2"])
    main.main(["batch", str(batch_case), "-n", "2", "--continue"])

    datum = batch_case.parent
    assert sorted(p.name for p in (datum / "batch_0000").glob("*/")) == [
        "0000",
        "0001",
    ]
    assert sorted(p.name for p in (datum / "batch_0001").glob("*/")) == [
        "0002",
        "0003",
    ]


def test_batch_continue_is_the_tail_of_one_batch(tmp_path):
    """Two batches of two hold what one batch of four would have."""
    from turbigen import Config

    def datum(name):
        directory = tmp_path / name
        directory.mkdir()
        path = directory / "case.yaml"
        path.write_text(BATCH_CASE)
        return path

    split = datum("split")
    main.main(["batch", str(split), "-n", "2"])
    main.main(["batch", str(split), "-n", "2", "--continue"])

    whole = datum("whole")
    main.main(["batch", str(whole), "-n", "4"])

    def psi(root):
        return [
            Config.from_file(p).mean_line.psi
            for p in sorted(
                root.glob("batch_*/*/input.yaml"), key=lambda p: p.parent.name
            )
        ]

    assert psi(split.parent) == psi(whole.parent)


def test_batch_fill_picks_the_margin_a_widened_bound_adds(batch_case):
    """Runs over psi 1.4 to 1.8, then the bound widens to 2.2: fill the margin."""
    from turbigen import Config

    main.main(["batch", str(batch_case), "-n", "8"])
    batch_case.write_text(BATCH_CASE.replace("[1.4, 1.8]", "[1.4, 2.2]"))
    assert main.main(["batch", str(batch_case), "-n", "2", "--fill"]) == 0

    datum = batch_case.parent
    run = [
        Config.from_file(m).mean_line.psi for m in datum.glob("batch_0000/*/input.yaml")
    ]
    filled = sorted((datum / "batch_0001").glob("*/input.yaml"))
    assert len(filled) == 2
    for member in filled:
        assert int(member.parent.name) >= 8
        assert Config.from_file(member).mean_line.psi > max(run)


def test_batch_fill_with_edges_is_refused(batch_case, capsys):
    assert main.main(["batch", str(batch_case), "--fill", "--edges", "2"]) == 1

    assert "Choose one" in capsys.readouterr().err
    assert not (batch_case.parent / "batch_0000").exists()


def test_batch_without_a_batch_section_says_so(case, capsys):
    assert main.main(["batch", str(case)]) == 1

    assert "needs a batch: section" in capsys.readouterr().err


def test_batch_takes_one_datum(batch_case, capsys):
    """One config describes one space, so a second would be a second space."""
    assert main.main(["batch", str(batch_case), str(batch_case)]) == 1

    assert "one config file as its datum" in capsys.readouterr().err


#
# THE GRID
#


GRID_CASE = (
    CASE
    + """
batch:
  values:
    mean_line.psi: [1.4, 1.6, 1.8]
"""
)


@pytest.fixture
def grid_case(tmp_path):
    """A datum naming its points outright, rather than a box to fill."""
    directory = tmp_path / "datum"
    directory.mkdir()
    path = directory / "case.yaml"
    path.write_text(GRID_CASE)
    return path


def test_a_grid_writes_one_member_per_point(grid_case):
    """No -n: the count is the product of what the section names."""
    assert main.main(["batch", str(grid_case)]) == 0

    members = sorted(p.name for p in (grid_case.parent / "batch_0000").glob("*/"))
    assert members == ["0000", "0001", "0002"]


def test_a_grid_member_carries_its_own_point(grid_case):
    """The value is in the file, so the study is not only in shell history."""
    from turbigen import Config

    main.main(["batch", str(grid_case)])

    psi = [
        Config.from_file(member).mean_line.psi
        for member in sorted((grid_case.parent / "batch_0000").glob("*/input.yaml"))
    ]

    assert psi == [1.4, 1.6, 1.8]


def test_a_grid_refuses_a_number(grid_case, capsys):
    """The count is the product, so there is nothing for -n to choose."""
    assert main.main(["batch", str(grid_case), "-n", "8"]) == 1

    assert "no -n to choose" in capsys.readouterr().err
    # Refused before the batch is opened, so no number is burned.
    assert not list(grid_case.parent.glob("batch_*"))


def test_a_grid_refuses_to_continue(grid_case, capsys):
    """A finite product has no tail to carry on from."""
    assert main.main(["batch", str(grid_case), "--continue"]) == 1

    assert "nothing to --continue" in capsys.readouterr().err
    assert not list(grid_case.parent.glob("batch_*"))


def test_a_grid_is_reachable_from_the_command_line(batch_case):
    """The whole mapping is replaced, its keys having dots of their own."""
    assert (
        main.main(
            [
                "batch",
                str(batch_case),
                "-s",
                "batch.bounds={}",
                "-s",
                "batch.values={mean_line.psi: [1.4, 1.8]}",
            ]
        )
        == 0
    )

    members = sorted(p.name for p in (batch_case.parent / "batch_0000").glob("*/"))
    assert members == ["0000", "0001"]


def test_set_takes_a_bracketed_path(case):
    """One spelling of a path, whether it comes from a file or the shell."""
    args = cli._make_parser().parse_args(
        ["design", str(case), "-s", "mean_line.Ys[1]=0.07"]
    )

    assert cli.load_config(case, args).mean_line.Ys[1] == pytest.approx(0.07)


def test_iterate_without_iterators_says_to_use_run(run_case, capsys):
    assert main.main(["iterate", str(run_case), "--no-report"]) == 1

    assert "use 'run'" in capsys.readouterr().err


def test_report_on_an_unsolved_case_is_not_an_error(run_case):
    """No field beside it yet, so the geometry pages and nothing more."""
    assert main.main(["report", str(run_case)]) == 0

    assert (run_case.parent / "post.pdf").is_file()
    assert not (run_case.parent / cli.RESTART_NAME).exists()


def test_reporting_in_place_keeps_the_recorded_answer(ran_case):
    """A report never erases an answer, whether or not it can reproduce one.

    Two routes to the same guarantee. Reporting the case as it stands finds a
    field whose stamp matches, so it measures the answer again and archives one
    indistinguishable from the run's. Reporting it with the design overridden
    finds a stamp that does not match, so it has no answer of its own -- and
    leaves the recorded one alone rather than writing a config over it.

    The second is the case that used to need a guard. It is now the difference
    between a field that solves this design and one that is merely a good guess
    at it, which is what the stamp is for.
    """
    from turbigen import case

    out = ran_case.parent
    _, before = case.read(out / cli.OUTPUT_NAME, design=False)
    assert before.converged is True

    # Reproduced: same design, same field, so the answer is measured again.
    assert main.main(["report", str(ran_case)]) == 0

    _, same = case.read(out / cli.OUTPUT_NAME, design=False)
    assert same.converged is True
    assert same.mixed_out is not None

    # Preserved: the override moves the design, so the field beside it is no
    # longer its solution and this report has nothing to record.
    assert main.main(["report", str(ran_case), "-s", "mean_line.htr=0.98"]) == 0

    _, after = case.read(out / cli.OUTPUT_NAME, design=False)
    assert after.converged is True
    assert after.mixed_out is not None


def test_run_writes_its_convergence_history(ran_case):
    """Beside the field, so a re-plot can draw the page the run had."""

    assert (ran_case.parent / cli.HISTORY_NAME).is_file()


def test_a_replot_recovers_the_convergence_history(ran_case):

    history = pipeline.read_history(ran_case.parent / cli.HISTORY_NAME)

    assert history is not None
    assert history.i_log >= 0
    # The residuals are what the convergence plot needs and what the JSON
    # export ember offers instead would have dropped.
    assert float(history.residual.min()) > 0.0


def test_a_history_that_will_not_load_is_not_fatal(tmp_path):
    """A re-plot minus its convergence page beats a re-plot that refuses.

    CNV is a pickle, so a file written by another version may not come back.
    """
    path = tmp_path / cli.HISTORY_NAME
    path.write_text("not a pickle")

    assert pipeline.read_history(path) is None


def test_no_history_beside_a_restart_is_not_fatal(tmp_path):
    assert pipeline.read_history(tmp_path / cli.HISTORY_NAME) is None


def test_a_restart_naming_nothing_is_an_error(run_case, tmp_path, capsys):
    """Never a quiet start from the guess, and refused before `-o` claims a
    number, so a typo does not leave an empty numbered directory behind."""
    args = ["run", str(run_case), "-s", "restart=nothing.npz"]
    assert main.main(args) == 1
    assert "No flow field at" in capsys.readouterr().err

    out = tmp_path / "runs" / "run_%"
    assert main.main([*args, "-o", str(out)]) == 1
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())


def test_a_restart_key_can_be_cleared_from_the_command_line(run_case, caplog):
    """`-s restart=null` starts from the guess whatever the file says."""
    with open(run_case, "a") as stream:
        stream.write("\nrestart: nothing.npz\n")

    with caplog.at_level("INFO", logger="turbigen"):
        assert main.main(
            [
                "run",
                str(run_case),
                "-s",
                "restart=null",
                "--no-report",
            ]
        ) == 0

    assert "Started from the restart field" not in caplog.text
    output = yaml.safe_load((run_case.parent / cli.OUTPUT_NAME).read_text())
    assert output["restart"] is None


def test_a_case_moved_with_its_field_still_restarts(ran_case, tmp_path, caplog):
    """The point of resolving like an include: the two move together."""
    seed = ran_case.parent / "seed"
    seed.mkdir()
    (ran_case.parent / cli.RESTART_NAME).rename(seed / cli.RESTART_NAME)
    with open(ran_case, "a") as stream:
        stream.write(f"\nrestart: seed/{cli.RESTART_NAME}\n")

    moved = tmp_path / "elsewhere"
    ran_case.parent.rename(moved)

    with caplog.at_level("INFO", logger="turbigen"):
        assert main.main(["run", str(moved / ran_case.name), "-f", "--no-report"]) == 0

    field = moved / "seed" / cli.RESTART_NAME
    assert f"Started from the restart field in {field}" in caplog.text


def test_a_failing_plot_cannot_lose_the_solution(run_case, tmp_path, monkeypatch):
    """The flow field is written before the report, not after.

    Post-processing raises by design, and the standard plots run whether or not
    a config asks for them -- so with the two the other way round, a plot that
    fell over would throw away a march that had already been paid for.
    """
    from turbigen.post import SectionsPlot

    def boom(self, config, result):
        raise RuntimeError("plot exploded")

    monkeypatch.setattr(SectionsPlot, "extract", boom)

    assert main.main(["run", str(run_case)]) == 1

    assert (run_case.parent / "restart.npz").is_file()


#
# THE DESIGN VARIABLE TABLE
#
# What a run says at the end: the intent the config stated, beside what the CFD
# achieved, in the same units. Both columns come from one `backward()`, so a
# difference is always the flow differing rather than the two sides being
# computed differently.
#

TURBINE = {
    "fluid": {"type": "perfect", "cp": 1005.0, "gamma": 1.4, "mu": 1.8e-5},
    "mean_line": {
        "type": "axial_turbine",
        "psi": 1.6,
        "phi2": 0.8,
        "Ma2": 0.9,
        "fac_Ma3_rel": 0.8,
        "mdot": 10.0,
        "Ys": [0.05, 0.05],
        "r_rms": 0.3,
    },
}


def _table(nominal_config, actual_config=None):
    """Format a table comparing one design against another's mean line."""
    from turbigen import Config, Result

    config = Config.from_dict(nominal_config)
    machine = config.design()
    other = (
        machine if actual_config is None else Config.from_dict(actual_config).design()
    )
    return pipeline.design_variable_string(
        config, Result(machine=machine, mixed_out=other.mean_line)
    )


def test_design_variables_are_zero_against_their_own_design():
    """The datum. A machine compared with itself has no error anywhere, which
    is what says the two columns are measured through the same definitions."""
    lines = _table(TURBINE).splitlines()[3:]

    for line in lines:
        if line.startswith("-"):
            continue
        assert float(line.split()[3]) == 0.0, line


def test_design_variables_are_separated_from_diagnostics():
    """A variable you set and a number you read are different kinds of thing.

    The split is field membership, not the order `backward` returns its keys
    in, which is only the author's convention.
    """
    lines = _table(TURBINE).splitlines()
    rule = [i for i, line in enumerate(lines) if line.startswith("-")][-1]

    names = [line.split()[0] for line in lines[3:] if not line.startswith("-")]
    above = [line.split()[0] for line in lines[3:rule]]

    assert "psi" in above
    assert "Ys[0]" in above
    # Reaction and efficiency are read off the answer, not asked for.
    assert "eta_tt" in names and "eta_tt" not in above
    assert "Lam" in names and "Lam" not in above


def test_design_variables_expand_element_by_element():
    """A per-row loss coefficient is two numbers, and a mismatch is usually in
    one of them."""
    names = [line.split()[0] for line in _table(TURBINE).splitlines()[3:]]

    assert "Ys[0]" in names and "Ys[1]" in names
    assert "Ys" not in names


def test_a_solution_that_differs_shows_the_error():
    """Errors are nominal - actual, the sign the mean_line iterator already
    uses, so a row here and a row of the iteration table read the same way."""
    hotter = {**TURBINE, "mean_line": {**TURBINE["mean_line"], "psi": 1.8}}

    row = next(
        line
        for line in _table(TURBINE, hotter).splitlines()
        if line.split()[0] == "psi"
    )

    _, nominal, actual, error, relative = row.split()
    assert float(nominal) == pytest.approx(1.6)
    assert float(actual) == pytest.approx(1.8)
    assert float(error) == pytest.approx(-0.2, abs=1e-3)
    assert float(relative) == pytest.approx(-12.5, abs=0.1)


def test_a_zero_nominal_has_no_relative_error():
    """Angles are routinely zero by design, so this is the common case rather
    than a guard against the impossible.

    An axial inlet, because that zero is one the designer asked for. Reaching
    instead for whichever derived quantity happens to round to zero would pin
    the test to the arithmetic rather than to the design: a cascade's
    efficiency, for one, is a ratio of numbers that are both zero.
    """
    cascade = {
        "fluid": {"type": "perfect", "cp": 1005.0, "gamma": 1.4, "mu": 1.8e-5},
        "mean_line": {
            "type": "axial_row",
            "rotor": False,
            "phi": 0.364,
            "psi": -1.0,
            "Lam": 0.5,
            "Ma_blade": 0.6,
            "htr": 0.99,
            "Ys": 0.029,
        },
    }

    zeroed = [
        line
        for line in _table(cascade).splitlines()[3:]
        if not line.startswith("-") and float(line.split()[1]) == 0.0
    ]

    assert zeroed, "expected at least one design variable with a zero nominal"
    for line in zeroed:
        assert line.split()[-1] == "--", line


def test_a_failed_comparison_does_not_cost_the_run_its_output(run_case, monkeypatch):
    """A table is a report of a solution the CFD has already been paid for."""

    def boom(config, result):
        raise RuntimeError("table exploded")

    monkeypatch.setattr(pipeline, "design_variable_string", boom)

    assert main.main(["run", str(run_case)]) == 0

    assert (run_case.parent / "restart.npz").is_file()
    assert (run_case.parent / "output.yaml").is_file()


#
# INCLUDES THROUGH THE CLI
#
# The merging rules are covered in test_include.py. These check the two things
# only the CLI can show: that an assembled document really designs, and that an
# override still has the last word over one.
#


@pytest.fixture
def split_case(tmp_path):
    """The same case as `case`, but with its mean line in a second file."""
    directory = tmp_path / "split"
    directory.mkdir()

    fluid, _, mean_line = CASE.partition("mean_line:")
    (directory / "mean_line.yaml").write_text(f"mean_line:{mean_line}")

    path = directory / "case.yaml"
    path.write_text(f"include: [mean_line.yaml]\n{fluid}")
    return path


def _tables_from_log(text):
    """The design tables out of a run's log, without its timing line."""
    return text.split("Mean line:")[1].split("Total time")[0]


def test_a_config_assembled_from_includes_designs(split_case, case, capsys):
    """Splitting a file across two must not change what it designs."""
    assert main.main(["design", str(split_case)]) == 0
    split = capsys.readouterr().err

    assert main.main(["design", str(case)]) == 0
    whole = capsys.readouterr().err

    assert "Mean line:" in split
    assert _tables_from_log(split) == _tables_from_log(whole)


def test_an_override_beats_an_included_value(split_case, capsys):
    """Includes are resolved before `-s`, so an override applies to the
    assembled document rather than to whichever fragment defined the key."""
    assert main.main(["design", str(split_case)]) == 0
    baseline = capsys.readouterr().err

    assert main.main(["design", str(split_case), "-s", "mean_line.psi=1.2"]) == 0
    changed = capsys.readouterr().err

    assert baseline != changed


def test_an_include_key_does_not_reach_the_config(split_case):
    """Popped during resolution, so the strict unknown-key check needs no
    exception for it and a written config carries no pointer to a file that
    may since have changed."""
    from turbigen import Config

    config = Config.from_file(split_case)

    assert "include" not in config.to_dict()
    assert config == Config.from_dict(config.to_dict())


def test_a_run_writes_its_includes_out_expanded(run_case):
    """An archived run records what it ran, not where the pieces came from."""
    directory = run_case.parent

    fluid, _, rest = RUN_CASE.partition("mean_line:")
    (directory / "fluid.yaml").write_text(fluid)
    run_case.write_text(f"include: [fluid.yaml]\nmean_line:{rest}")

    assert main.main(["run", str(run_case), "--no-report"]) == 0

    written = (directory / "output.yaml").read_text()
    assert "include" not in written
    # The included value is there in full, not as a pointer to a file that may
    # since have changed.
    assert "cp: 1005" in written


#
# THE chic VERB
#
# The characteristic sweep. What is worth checking here rather than in
# test_chic.py is the composition: that a restart resolves after an iterate,
# that a converged design is not re-iterated, and that the points land where
# the layout says they do.
#

SWEEP = """
chic:
  step_coarse: 0.4
  step_fine: 0.2
  max_points: 3
"""
"""Deliberately coarse, so a sweep is three short runs rather than ten.

A cascade does not stall, so the steps are large enough to push the exit
pressure somewhere the solver will refuse.
"""

CHIC_CASE = RUN_CASE + SWEEP
"""No iterators, so the design phase is a single solve of the design point."""

CHIC_ITERATE_CASE = SETTLED_CASE + SWEEP
"""And with iterators, loose enough that one pass settles the design.

The tolerances are absurd on purpose: what this checks is that the two phases
compose, and paying for a genuine convergence would be minutes of CFD to learn
nothing more.
"""


@pytest.fixture
def chic_case(tmp_path):
    directory = tmp_path / "chic"
    directory.mkdir()
    path = directory / "case.yaml"
    path.write_text(CHIC_CASE)
    return path


@pytest.fixture
def chic_iterate_case(tmp_path):
    directory = tmp_path / "chic_iterate"
    directory.mkdir()
    path = directory / "case.yaml"
    path.write_text(CHIC_ITERATE_CASE)
    return path


@pytest.fixture(scope="session")
def _chic_iterated(once):
    def make(directory):
        case = _make_case(directory, "chic_iterate", CHIC_ITERATE_CASE)
        assert main.main(["iterate", str(case), "-o", str(directory / "copy")]) == 0

    return once("chic_iterated", make) / "copy"


@pytest.fixture
def chic_iterated_run(_chic_iterated, tmp_path):
    """`chic_iterate_case` iterated with `-o`, settled: a copy, made once."""
    return shutil.copytree(_chic_iterated, tmp_path / "copy")


def test_iterate_leaves_a_field_where_restart_looks_for_it(settled_case):
    """`run` left one beside the config and `iterate` did not, so `iterate`
    followed by `--restart` failed on a case that plainly had a field.

    A settled design, because that is now what puts a field at the root. An
    unsettled one leaves its iterations whole instead, and restarting from one
    means naming it -- which is the honest position, there being no converged
    field to point at.
    """
    assert main.main(
        [
            "iterate",
            str(settled_case),
            "-s",
            "iterate.max_iter=3",
            "--no-report",
        ]
    ) == 0

    field = settled_case.parent / cli.RESTART_NAME
    assert field.is_file() and not field.is_symlink()

    # Which is exactly what a `restart:` naming it resolves to, so the two
    # agree by test rather than by inspection.
    config = cli.load_config(
        settled_case, type("A", (), {"overrides": [f"restart={field}"]})()
    )
    assert cli.resolve_restart(config) == field


def test_chic_solves_the_design_point_then_sweeps(chic_case, meshes):
    """With no iterators the design phase is a single solve, because the sweep
    still needs a field to start from and an answer to depart from. The geometry
    never moves, so every point is marched on the one grid."""
    out = chic_case.parent

    assert main.main(["chic", str(chic_case), "--no-report"]) == 0
    assert len(meshes) == 1

    # The design point settled trivially, having no iterators to settle, so its
    # answer has moved up to the root as a run's would.
    assert (out / cli.OUTPUT_NAME).is_file()
    assert (out / "chic_0000" / cli.OUTPUT_NAME).is_file()


def test_chic_leaves_every_point_runnable(chic_case):
    """A point's own operating point exists nowhere else.

    The sweep moved it, and the datum describes the whole characteristic rather
    than any one station on it, so each directory records what it solved.
    """
    from turbigen import case
    from turbigen._run import batch

    out = chic_case.parent

    assert main.main(["chic", str(chic_case), "--no-report"]) == 0

    for point_dir in sorted(out.glob("chic_*")):
        written = point_dir / batch.INPUT_NAME
        assert written.is_file()

        _, result = case.read(written, design=False)
        assert result is None


def test_chic_iterates_the_design_first_when_it_can(chic_iterate_case, capsys):
    """The composition the verb exists for: converge, then sweep what settled."""
    out = chic_iterate_case.parent

    assert main.main(
        [
            "chic",
            str(chic_iterate_case),
            "-s",
            "iterate.max_iter=2",
            "--no-report",
        ]
    ) == 0

    assert "Converging the design first" in capsys.readouterr().err
    # The design settled, so its answer is at the root rather than in the
    # iteration that reached it.
    assert (out / cli.OUTPUT_NAME).is_file()
    assert (out / "chic_0000" / cli.OUTPUT_NAME).is_file()


def test_chic_refuses_to_sweep_a_design_that_did_not_settle(iterate_case, capsys):
    """A characteristic of a machine still being redesigned is a
    characteristic of no machine in particular."""
    unsettled = iterate_case.parent / "case.yaml"
    unsettled.write_text(ITERATE_CASE + SWEEP)

    assert main.main(
        [
            "chic",
            str(unsettled),
            "-s",
            "iterate.max_iter=1",
            "--no-report",
        ]
    ) == 1

    assert "no machine to sweep" in capsys.readouterr().err


def test_chic_skips_a_design_that_has_already_settled(chic_case, capsys):
    """The inference: a stored result that converged, with its design errors
    inside their tolerances, means the design phase is done."""
    main.main(["chic", str(chic_case), "--no-report"])
    capsys.readouterr()

    # Run again in a directory carrying the answer the first one reached.
    settled = chic_case.parent / "settled"
    settled.mkdir()
    answer = (chic_case.parent / cli.OUTPUT_NAME).resolve()
    (settled / "case.yaml").write_text(answer.read_text())

    main.main(["chic", str(settled / "case.yaml"), "--no-report"])
    printed = capsys.readouterr().err

    assert "Sweeping straight away" in printed
    assert not (settled / "iter_0000").exists()
    assert (settled / "chic_0000").is_dir()


def test_chic_sweeps_a_settled_copy_straight_away(chic_iterated_run, caplog):
    """A settled `-o` copy has its answer in the `output.yaml` beside it, not in
    the config, and a field stamped as its solution says the two go together."""
    out = chic_iterated_run
    root = out / "input.yaml"

    with caplog.at_level("INFO", logger="turbigen"):
        assert main.main(["chic", str(root), "--no-report"]) == 0

    assert "Sweeping straight away" in caplog.text
    assert f"Started from the restart field in {out / cli.RESTART_NAME}" in (
        caplog.text
    )
    assert (out / "chic_0000").is_dir()


def test_a_settled_sweep_refuses_to_replace_an_earlier_one(chic_iterated_run, capsys):
    """No -f needed to sweep a settled design, whose `output.yaml` is left
    alone, but the points of an earlier sweep are answers it would replace."""
    out = chic_iterated_run
    root = out / "input.yaml"
    assert main.main(["chic", str(root), "--no-report"]) == 0
    capsys.readouterr()

    assert main.main(["chic", str(root), "--no-report"]) == 1
    assert "chic_0000" in capsys.readouterr().err


def test_chic_does_not_take_an_answer_for_another_design(chic_iterated_run, caplog):
    """The stamp sees an override that moves the design off the stored answer,
    which a config's own `result:` cannot."""
    out = chic_iterated_run

    with caplog.at_level("INFO", logger="turbigen"):
        main.main(
            [
                "chic",
                str(out / "input.yaml"),
                "-f",
                "-s",
                "mean_line.Ma_blade=0.3",
                "--no-report",
            ]
        )

    assert "is not this design's" in caplog.text
    assert "Converging the design first" in caplog.text


def test_chic_without_a_chic_section_says_so(iterate_case, capsys):
    assert main.main(["chic", str(iterate_case), "--no-report"]) == 1

    assert "needs a chic: section" in capsys.readouterr().err


#
# REPORT -o
#
# A report into a workdir writes there but draws from beside the config it was
# given, so a re-plot elsewhere leaves the run alone and a preview leaves
# nothing among the configs.
#


def test_report_out_dir_draws_the_field_beside_the_original(ran_case, tmp_path):
    """The re-plot lands in the workdir, with the run's answer and run record,
    and the run's own directory is left exactly as it was."""
    from turbigen import case
    from turbigen._run import batch

    out = ran_case.parent
    _, ran = case.read(out / cli.OUTPUT_NAME, design=False)
    before = {p.name: p.read_bytes() for p in out.iterdir()}

    workdir = tmp_path / "replot"
    assert main.main(["report", str(ran_case), "-o", str(workdir)]) == 0

    for name in (batch.INPUT_NAME, cli.OUTPUT_NAME, cli.LOG_NAME, "post.pdf"):
        assert (workdir / name).is_file(), name

    # Read from where it was, not copied or linked.
    assert not (workdir / cli.RESTART_NAME).exists()
    assert not (workdir / cli.HISTORY_NAME).exists()
    assert str(out / cli.RESTART_NAME) in (workdir / cli.LOG_NAME).read_text()

    # The stamp matches, so the answer is measured again, and who ran the
    # solve comes from the run's own output.
    _, reported = case.read(workdir / cli.OUTPUT_NAME, design=False)
    assert reported is not None
    assert reported.converged is ran.converged
    assert reported.run == ran.run

    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_report_out_dir_previews_an_unrun_config(run_case, tmp_path):
    """No field: geometry and mesh only, and nothing written beside the config."""
    from turbigen import case

    assert main.main(["report", str(run_case), "-o", str(tmp_path / "runs" / "%")]) == 0

    workdir = tmp_path / "runs" / "0000"
    assert (workdir / "post.pdf").is_file()
    _, result = case.read(workdir / cli.OUTPUT_NAME, design=False)
    assert result is None

    assert sorted(p.name for p in run_case.parent.iterdir()) == [run_case.name]


def test_report_out_dir_with_a_changed_design_records_no_answer(ran_case, tmp_path):
    """An override that moves the design draws the original field but does not
    claim its answer, which the stamp check decides as it does in place."""
    from turbigen import case

    workdir = tmp_path / "variant"
    argv = ["report", str(ran_case), "-o", str(workdir), "-s", "mean_line.htr=0.98"]
    assert main.main(argv) == 0

    _, result = case.read(workdir / cli.OUTPUT_NAME, design=False)
    assert result is None
    assert (workdir / "post.pdf").is_file()


def test_report_out_dir_numbers_a_new_directory_each_time(ran_case, tmp_path):
    """No -f needed or offered: a `%` directory is always new."""

    pattern = str(tmp_path / "runs" / "%")
    assert main.main(["report", str(ran_case), "-o", pattern]) == 0
    assert main.main(["report", str(ran_case), "-o", pattern]) == 0

    assert sorted(p.name for p in (tmp_path / "runs").iterdir()) == ["0000", "0001"]

    # Not a flag report takes at all.
    with pytest.raises(SystemExit):
        main.main(["report", str(ran_case), "-o", pattern, "-f"])


def test_a_run_saves_its_plot_data_stamped_as_its_cuts(ran_case):
    """The extracts beside the cuts they came from, of the same design."""
    from turbigen._solution import cuts

    out = ran_case.parent
    path = out / _report.POST_DATA_NAME
    stamp = _report.read_report_stamp(path)
    assert stamp == cuts.Cuts.read_stamp(out / pipeline.CUTS_NAME)
    assert _report.read_report_data(path)


def test_a_settled_design_promotes_its_plot_data(settled_case):
    out = settled_case.parent

    assert main.main(["iterate", str(settled_case), "-s", "iterate.max_iter=3"]) == 0

    assert _report.read_report_data(out / _report.POST_DATA_NAME)
