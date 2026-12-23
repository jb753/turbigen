"""Tests for post-processing.

A post-processor returns figures rather than drawing into a shared document,
which is what makes these tests possible at all: each one can be run alone and
asserted on without a PdfPages or a filesystem.
"""

import dataclasses
import gzip
import json
import types
from pathlib import Path
from typing import ClassVar

import matplotlib

matplotlib.use("Agg")

import ember.util
import matplotlib.pyplot as plt
import numpy as np
import pytest
import yaml
from test_blade import build
from test_cli import ITERATE_CASE, RUN_CASE
from test_mesh import MESH, TIP

from turbigen import Config, Post, Result, iterate, post
from turbigen.iterate import _loop
from turbigen.post import _data
from turbigen.post import _report
from turbigen._solution import mixout
from turbigen.post import (
    AnnulusPlot,
    CamberPlot,
    ConvergencePlot,
    MeshPlot,
    SectionsPlot,
    SpanContourPlot,
    SpanwisePlot,
    SurfacePlot,
    ThicknessPlot,
    TraverseContourPlot,
    VelocityTrianglePlot,
    YplusPlot,
)
from turbigen._cli import main
from turbigen._run import pipeline
from turbigen._solution.cuts import Cuts, CutSpec, span_curve
from turbigen.post._plotdata import PlotData, from_plain, to_plain
from turbigen.post import IterationPlot, ShapeFactorPlot

FLUID = {"type": "perfect", "cp": 1005.0, "gamma": 1.4, "mu": 1.8e-5}
MEAN_LINE = {
    "type": "axial_turbine",
    "psi": 1.6,
    "phi2": 0.8,
    "Ma2": 0.9,
    "fac_Ma3_rel": 0.8,
    "mdot": 10.0,
    "Ys": [0.05, 0.05],
    "r_rms": 0.3,
}
ANNULUS = {
    "type": "fixed_axial_chord",
    "cx_row": [0.04, 0.04],
    "cx_gap": [0.06, 0.02, 0.08],
}
POST = [{"type": "annulus", "show_axis": True, "m_cut": [1.0, 2.0]}]

CASE = f"""
fluid: {FLUID}
mean_line: {MEAN_LINE}
annulus: {ANNULUS}
post_process: {POST}
"""


@pytest.fixture
def config():
    return Config.from_dict(
        {
            "fluid": FLUID,
            "mean_line": MEAN_LINE,
            "annulus": ANNULUS,
            "post_process": POST,
        }
    )


@pytest.fixture
def result(config):
    return Result(machine=config.design())


@pytest.fixture(scope="module")
def bladed():
    """The fast single-row case, which the flow plots need blades to draw."""
    return Config.from_dict(yaml.safe_load(RUN_CASE))


@pytest.fixture(scope="module")
def meshed_grid(bladed):
    """Meshed and given an initial guess, but never marched."""
    _, machine, grid = pipeline.prepare(bladed)
    return machine, grid


@pytest.fixture(scope="module")
def meshed(bladed, meshed_grid):
    """The cuts of the meshed grid, as a report of it reads them."""
    machine, grid = meshed_grid
    return Result(machine=machine, cuts=Cuts.from_grid(grid, machine, bladed.cuts))


@pytest.fixture(scope="module")
def solved_grid(bladed):
    """The same case marched briefly, for a real field and a real history."""
    _, machine, grid = pipeline.prepare(bladed)
    history = bladed.solver.solve(grid)
    return machine, grid, history


@pytest.fixture(scope="module")
def solved(bladed, solved_grid):
    """The cuts of the marched grid.

    Mixed out as well, because a spanwise profile is referred to the mean line
    the grid achieved and there is no reason for a second march to get one.
    """
    machine, grid, history = solved_grid
    cut = Cuts.from_grid(grid, machine, bladed.cuts)
    actual, Ds_mix = mixout.mean_line(cut.plane, cut.Omega, machine)
    return Result(
        machine=machine,
        cuts=cut,
        mixed_out=actual,
        Ds_mix=Ds_mix,
        converged=True,
        history=history,
    )


@pytest.fixture(scope="module")
def gapped():
    """A two-row case whose second row has a tip gap, meshed but not marched.

    The only rotating machine here, and the only one with more than one row,
    so it is what says a profile is referred to the right row and scaled by a
    blade speed.
    """
    config = build(blades=TIP, mesh=MESH)
    _, machine, grid = pipeline.prepare(config)
    cut = Cuts.from_grid(grid, machine, config.cuts)
    actual, Ds_mix = mixout.mean_line(cut.plane, cut.Omega, machine)
    return config, Result(machine=machine, cuts=cut, mixed_out=actual, Ds_mix=Ds_mix)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


#
# THE NODE PROTOCOL CARRIES A LIST OF THEM
#


def test_post_processors_are_nodes(config):
    assert isinstance(config.post_process, tuple)
    assert all(isinstance(p, Post) for p in config.post_process)
    assert isinstance(config.post_process[0], AnnulusPlot)


def test_a_list_of_post_processors_round_trips(config):
    assert Config.from_dict(config.to_dict()) == config


def test_post_processor_fields_round_trip(config):
    dumped = config.to_dict()["post_process"][0]

    assert dumped["type"] == "annulus"
    assert dumped["show_axis"] is True
    assert dumped["m_cut"] == [1.0, 2.0]


def test_nothing_is_added_implicitly():
    """What the config asks for is what runs.

    The old config inserted four processors at the front of the list in
    __post_init__ unless an isinstance check found them already there, so what
    ran was not what the file said.
    """
    bare = Config.from_dict({"fluid": FLUID, "mean_line": MEAN_LINE})

    assert bare.post_process == ()


def test_an_unknown_post_type_is_rejected():
    with pytest.raises(ValueError, match="Unknown Post type"):
        Config.from_dict(
            {
                "fluid": FLUID,
                "mean_line": MEAN_LINE,
                "post_process": [{"type": "no_such_plot"}],
            }
        )


#
# REPORTING
#


def test_report_returns_figures(config, result):
    figures = config.post_process[0].report(config, result)

    assert len(figures) == 1
    assert isinstance(figures[0], plt.Figure)


def test_report_does_not_need_a_file(config, result):
    """A processor can be run alone, in a notebook or a test."""
    post = AnnulusPlot(m_cut=(1.0,))

    figures = post.report(config, result)

    assert len(figures) == 1


def test_an_absent_annulus_is_not_an_error():
    """Skipping is normal: the same processors run at every pipeline depth."""
    config = Config.from_dict(
        {"fluid": FLUID, "mean_line": MEAN_LINE, "post_process": POST}
    )
    result = Result(machine=config.design())

    assert config.post_process[0].report(config, result) == []


def test_the_plot_draws_the_hub_and_casing(config, result):
    figures = config.post_process[0].report(config, result)
    ax = figures[0].axes[0]

    # Two m_cut planes; hub, casing and the axis of rotation; the inlet and
    # exit end lines.
    assert len(ax.lines) == 2 + 3 + 2


def test_report_leaves_the_config_untouched(config, result):
    """A plot cannot mutate the design; Config is frozen.

    The old post-processors call config.apply_recamber() and
    config.undo_recamber() from inside a plot.
    """
    before = config.to_dict()

    config.post_process[0].report(config, result)

    assert config.to_dict() == before


def test_the_plot_outlines_each_blade_row(meshed):
    """Leading edge, trailing edge and two diagonals, hub to casing, per row."""
    figures = AnnulusPlot().report(None, meshed)
    ax = figures[0].axes[0]

    # Hub, casing and the two end lines, then four lines for every row.
    assert len(ax.lines) == 4 + 4 * len(meshed.machine.rows)


def test_the_blade_outline_can_be_turned_off(meshed):
    figures = AnnulusPlot(show_blades=False).report(None, meshed)
    ax = figures[0].axes[0]

    # Hub, casing and the two end lines.
    assert len(ax.lines) == 4


#
# THE STANDARD PLOTS
#
# Each one is checked twice: that it draws what it should when its inputs are
# there, and that it returns nothing when they are not. The second half is what
# lets the set run for every verb without a switch -- a plot that raised on a
# mean-line-only design would take the whole command down with it.
#


def test_sections_plot_draws_each_row(bladed, meshed):
    figures = SectionsPlot().report(bladed, meshed)

    assert len(figures) == len(meshed.machine.rows)
    # One section, drawn as its two surfaces.
    assert len(figures[0].axes[0].lines) == 2


def test_sections_plot_draws_at_the_span_fractions_of_the_cuts(bladed, meshed):
    config = dataclasses.replace(bladed, cuts=CutSpec(spf=(0.25, 0.75)))
    figures = SectionsPlot().report(config, meshed)

    assert len(figures[0].axes[0].lines) == 4


def test_sections_plot_without_blades_is_empty(config, result):
    assert SectionsPlot().report(config, result) == []


CASCADE = {
    "type": "axial_row",
    "phi": 0.364,
    "psi": -1.0,
    "Lam": 0.5,
    "Ma_blade": 0.6,
    "htr": 0.95,
    "rotor": False,
    "Ys": 0.05,
}


def _arrows(ax):
    """The annotate() arrows, which hang off the annotation, not ax.patches.

    Two of them are the coordinate gnomon rather than a velocity vector.
    """
    tipped = [t for t in ax.texts if getattr(t, "arrow_patch", None) is not None]
    return len(tipped) - 2


def _station_labels(ax):
    return {t.get_text() for t in ax.texts if t.get_text().startswith("Row ")}


def test_velocity_triangle_plot_needs_only_a_mean_line(config, result):
    """The one flow plot with something to draw at every pipeline depth."""
    figures = VelocityTrianglePlot().report(config, result)

    assert len(figures) == 1
    assert isinstance(figures[0], plt.Figure)


def test_velocity_triangle_plot_labels_every_station(config, result):
    figures = VelocityTrianglePlot().report(config, result)
    ax = figures[0].axes[0]

    n_row = result.machine.mean_line.n_row
    assert _station_labels(ax) == {
        f"Row {i} {end}" for i in range(n_row) for end in ("inlet", "exit")
    }


def test_velocity_triangle_plot_draws_relative_vectors_only_where_it_rotates(
    config, result
):
    ml = result.machine.mean_line
    ax = VelocityTrianglePlot().report(config, result)[0].axes[0]

    # Absolute velocity everywhere; relative velocity and a closing blade
    # speed only at a station whose frame turns.
    expected = sum(
        3 if abs(float(ml[:, i][e].Omega)) > 0.0 else 1
        for i in range(ml.n_row)
        for e in (0, 1)
    )
    assert _arrows(ax) == expected


def test_velocity_triangle_plot_of_a_stationary_row_has_no_blade_speed():
    config = Config.from_dict(
        {"fluid": FLUID, "mean_line": CASCADE, "post_process": POST}
    )
    result = Result(machine=config.design())

    ax = VelocityTrianglePlot().report(config, result)[0].axes[0]

    # A cascade never rotates: one absolute vector per station, nothing else.
    assert _arrows(ax) == 2 * result.machine.mean_line.n_row


def test_velocity_triangle_plot_without_a_machine_is_empty(config):
    assert VelocityTrianglePlot().report(config, Result()) == []


#
# THE SHIPPED PLOTTING STYLE
#


def test_the_style_file_ships_with_the_package():
    assert post._STYLE.is_file()
    assert post._STYLE.read_text().strip()


def test_styled_applies_the_shipped_style_and_restores_it(tmp_path, monkeypatch):
    import matplotlib as mpl

    # An empty user rc, so the only layers in play are matplotlib's built-in
    # defaults and turbigen.mplstyle -- not whatever the machine running the
    # tests happens to have set.
    empty_rc = tmp_path / "matplotlibrc"
    empty_rc.write_text("")
    monkeypatch.setattr(mpl, "matplotlib_fname", lambda: str(empty_rc))

    keys = ("lines.linewidth", "font.size", "figure.dpi")
    before = {key: plt.rcParams[key] for key in keys}

    with post.styled():
        # Values straight out of turbigen.mplstyle.
        assert plt.rcParams["lines.linewidth"] == 1.6
        assert plt.rcParams["font.size"] == 9.0
        assert plt.rcParams["figure.dpi"] == 200.0

    assert {key: plt.rcParams[key] for key in keys} == before


def test_a_user_rc_still_wins_inside_styled(tmp_path, monkeypatch):
    """A key the user set behaves as it would without turbigen; one they did
    not gets turbigen's value."""
    import matplotlib as mpl

    rc = tmp_path / "matplotlibrc"
    rc.write_text("lines.linewidth: 5.0\n")
    monkeypatch.setattr(mpl, "matplotlib_fname", lambda: str(rc))

    with post.styled():
        assert plt.rcParams["lines.linewidth"] == 5.0  # user override wins
        assert plt.rcParams["font.size"] == 9.0  # style fills in what the user left


def test_convergence_plot_draws_residuals_and_errors(bladed, solved):
    residuals, errors = ConvergencePlot().report(bladed, solved)

    # One line per conserved variable.
    assert len(residuals.axes[0].lines) == 5
    # Mass, work and loss, side by side.
    assert len(errors.axes) == 3


def test_convergence_errors_are_on_a_log_scale_by_default(bladed, solved):
    """Their size in percent over four decades, the final work and loss being
    exactly zero and so left out, not drawn on the axis."""
    plot = ConvergencePlot()
    data = plot.extract(bladed, solved)
    _, errors = plot.draw(data)

    saved = (data.err_mass, data.err_work, data.err_loss)
    for ax, error in zip(errors.axes, saved):
        assert ax.get_yscale() == "log"
        assert ax.get_ylim() == pytest.approx((1e-2, 100.0))
        y = ax.lines[0].get_ydata()
        assert np.all(y[np.isfinite(y)] > 0.0)
        # Saved as a fraction, drawn in percent
        drawn = np.isfinite(y)
        assert y[drawn] == pytest.approx(100.0 * np.abs(error)[drawn])
    for ax in errors.axes[1:]:
        assert np.isnan(ax.lines[0].get_ydata()[-1])


def test_convergence_errors_can_be_signed_and_linear(bladed, solved):
    """With `semilogy` off, the signed error, symmetric about zero."""
    _, errors = ConvergencePlot(semilogy=False).report(bladed, solved)

    for ax in errors.axes:
        assert ax.get_yscale() == "linear"
        lo, hi = ax.get_ylim()
        assert lo == pytest.approx(-hi)


def test_convergence_plot_without_a_march_is_empty(bladed, meshed):
    """Every verb but `run` reaches here with no history at all."""
    assert ConvergencePlot().report(bladed, meshed) == []


def test_surface_plot_draws_a_physical_distribution(bladed, solved):
    figures = SurfacePlot().report(bladed, solved)

    assert len(figures) == 1
    (line,) = figures[0].axes[0].lines
    zeta, mas = line.get_xdata(), line.get_ydata()

    # Both surfaces are folded onto the positive axis, running from the
    # stagnation point at the origin out to the trailing edge at one.
    assert zeta.min() == pytest.approx(0.0, abs=1e-6)
    assert zeta.max() == pytest.approx(1.0)
    # To a tolerance that is physical rather than a property of one compiler.
    # Ten steps put the stagnation point a little off any grid node, and how
    # far off depends on the Fortran the solver was built with: gfortran 14
    # lands inside 1e-6 of a node and gfortran 13 within 2e-4, neither of which
    # is a statement about the flow. A hundredth of a Mach number is stagnation
    # by any measure that means anything here.
    assert mas.min() == pytest.approx(0.0, abs=1e-2)
    # A turbine cascade accelerating to a subsonic exit.
    assert 0.3 < mas.max() < 1.5


def test_surface_plot_overlays_nothing_without_an_iterator(bladed, solved):
    """No target configured is no claim to draw."""
    (line,) = SurfacePlot().report(bladed, solved)[0].axes[0].lines
    assert "target" not in line.get_label()


def test_surface_plot_draws_an_unmarched_grid(bladed, meshed):
    """Plotting the initial guess is a way to look at a mesh, not a mistake."""
    figures = SurfacePlot().report(bladed, meshed)

    assert len(figures) == 1


def test_surface_plot_skips_a_section_above_a_clearance_gap(gapped):
    """Over the tip there is no blade, so that section is dropped, not drawn.

    The row still gets its figure: the sections below the gap are real.
    """
    config, result = gapped
    config = dataclasses.replace(config, cuts=CutSpec(spf=(0.5, 0.99)))
    figures = SurfacePlot().report(config, result)

    # The shrouded row draws both sections, the gapped one only the section
    # that has a blade under it.
    assert [len(fig.axes[0].lines) for fig in figures] == [2, 1]


def test_surface_plot_drops_a_row_left_with_no_section(gapped):
    """An empty frame in the report is worse than no frame."""
    config, result = gapped
    config = dataclasses.replace(config, cuts=CutSpec(spf=(0.995,)))
    figures = SurfacePlot().report(config, result)

    assert len(figures) == 1


def test_surface_plot_without_a_grid_is_empty(config, result):
    assert SurfacePlot().report(config, result) == []


def test_surface_plot_skips_a_diverged_march(bladed, solved):
    """A blown-up field is NaN throughout, and no state can be found in it.

    The plot has to notice, because the standard set runs unasked: raising here
    would report a diverged run as a broken config.
    """
    import dataclasses

    history = solved.history.copy()
    history.diverged = True

    diverged = dataclasses.replace(solved, history=history)

    assert SurfacePlot().report(bladed, diverged) == []


def test_contour_plot_draws_a_blade_to_blade_view(bladed, solved):
    """One figure per saved section, holding every row that was cut."""
    figures = SpanContourPlot().report(bladed, solved)

    assert len(figures) == len(solved.cuts.section) == 1
    ax = figures[0].axes[0]

    # One filled set per block per passage, all on one colour scale.
    assert len(ax.collections) % SpanContourPlot().n_passage == 0
    assert len(ax.collections) >= SpanContourPlot().n_passage
    # The conformal plane is only conformal if both axes are scaled alike.
    assert ax.get_aspect() == 1.0


@pytest.mark.parametrize(
    "cls",
    [SectionsPlot, CamberPlot, ThicknessPlot, SurfacePlot, YplusPlot],
    ids=lambda cls: cls.__name__,
)
def test_a_row_plot_given_span_fractions_of_its_own_is_refused(cls):
    """Every plot of a row draws at those of the cuts; the message says so."""
    with pytest.raises(ValueError, match=r"cuts\.spf"):
        Post.from_dict({"type": cls.type, "spf": [0.5]})


def test_contour_plot_draws_the_designed_sections(bladed, solved):
    """The sections a run cuts by default, every row's designed ones, those on
    an endwall held just off it."""
    designed = {float(s) for row in solved.machine.rows for s in row.blade.spf}

    figures = SpanContourPlot().report(bladed, solved)

    assert len(figures) == len(designed)


def test_contour_plot_frames_the_whole_machine(bladed, solved):
    """Nothing is clipped meridionally: the ducts and every row are in frame."""
    figures = SpanContourPlot().report(bladed, solved)
    lo, hi = figures[0].axes[0].get_xlim()

    annulus = solved.machine.annulus
    curve = annulus.evaluate_xr(np.linspace(0.0, annulus.m_max, 101), 0.5)
    edges = annulus.evaluate_xr([1, 2 * annulus.n_row], 0.5)
    m_LE, m_TE = ember.util.unwrap_meridional(curve, edges)

    # Every row, from the first leading edge to the last trailing edge, with
    # the ducts either side of them still there.
    assert lo < m_LE
    assert hi > m_TE


def test_contour_plot_repeats_passages(bladed, solved):
    spans = [
        np.ptp(SpanContourPlot(n_passage=n).report(bladed, solved)[0].axes[0].get_ylim())
        for n in (1, 2, 3)
    ]

    # Each extra passage stacks one more pitch on pitchwise, so the span grows
    # by a fixed step -- not just "more", which a wider window would also give.
    assert spans[1] > spans[0]
    assert spans[2] - spans[1] == pytest.approx(spans[1] - spans[0], rel=0.05)


def test_contour_plot_without_a_grid_is_empty(config, result):
    assert SpanContourPlot().report(config, result) == []


def test_contour_plot_rejects_a_variable_no_block_carries(bladed, solved):
    with pytest.raises(ValueError, match="no property 'Wobble'"):
        SpanContourPlot(variable="Wobble").report(bladed, solved)


#
# SPANWISE PROFILES
#


def test_spanwise_plot_draws_one_profile_per_cut(bladed, solved):
    figures = SpanwisePlot(station=(0, 1)).report(bladed, solved)

    assert len(figures) == 2
    for figure in figures:
        (line,) = figure.axes[0].lines
        _, spf = line.get_data()

        # Hub to casing, in order, and face-centred -- so the ends approach 0
        # and 1 without reaching them.
        assert np.all(np.diff(spf) > 0.0)
        assert 0.0 < spf[0] < spf[-1] < 1.0
        assert figure.axes[0].get_ylim() == (0.0, 1.0)


def test_spanwise_loss_is_the_size_the_mean_line_reports(bladed, solved):
    """A units-and-blunders guard on the datum and the scaling velocity.

    The profile is the pitch average of the station the mean line is reduced
    at, which mixing out loses more on, so the two are not the same number --
    but a wrong entropy datum or the other row's kinetic energy would be out by
    far more than the mixing.
    """
    (figure,) = SpanwisePlot(station=(1,), variable="Ys").report(bladed, solved)
    Ys, _ = figure.axes[0].lines[0].get_data()

    row = solved.mixed_out[:, 0]
    reference = solved.mixed_out.get_characteristic_station(0)
    Ys_mean_line = (
        float(row.T[1]) * float(row.s[1] - row.s[0]) / float(reference.halfVsq_rel)
    )

    assert np.all(Ys > 0.0)
    assert np.mean(Ys) == pytest.approx(Ys_mean_line, rel=0.5)


def test_spanwise_plot_refers_each_cut_to_its_own_row(gapped):
    """The second row of the two-row case turns the flow the other way.

    Which is only visible if each cut is scaled by its own row's conditions:
    referred to one row throughout, both profiles would have the same sign.
    """
    config, result = gapped

    Vt = [
        SpanwisePlot(station=(k,), variable="Vt")
        .report(config, result)[0]
        .axes[0]
        .lines[0]
        .get_data()[0]
        for k in (1, 3)
    ]

    assert np.all(Vt[0] > 0.0)
    assert np.all(Vt[1] < 0.0)


def test_spanwise_velocity_is_scaled_by_blade_speed_where_there_is_one(gapped):
    config, result = gapped

    (figure,) = SpanwisePlot(station=(1,), variable="Vt").report(config, result)

    assert figure.axes[0].get_xlabel().endswith("$V_\\theta/U$")


def test_spanwise_velocity_of_a_cascade_falls_back_to_its_own_velocity(bladed, solved):
    """A cascade never rotates, so there is no blade speed to divide by.

    Scaled by the velocity of the row's characteristic station instead, which
    the label has to say -- a profile against an unnamed datum is unreadable.
    """
    (figure,) = SpanwisePlot(station=(1,), variable="Vt").report(bladed, solved)
    Vt, _ = figure.axes[0].lines[0].get_data()

    assert figure.axes[0].get_xlabel().endswith("$V_\\theta/V$")

    # The exit flow angle the cascade was asked for, which is what a velocity
    # divided by its own magnitude has to come back as.
    Alpha = np.radians(float(solved.nominal.outlet.Alpha))
    assert np.mean(Vt) == pytest.approx(np.sin(Alpha), rel=0.05)


def test_spanwise_yaw_angle_is_the_angle_the_row_turned_to(bladed, solved):
    """In degrees, and against nothing: an angle is already a number.

    Weighed against the mixed-out exit angle, which is the same average taken
    the other way -- so this is what says the profile is neither in radians nor
    referred to some scale it does not need.
    """
    (figure,) = SpanwisePlot(station=(1,), variable="Alpha").report(bladed, solved)
    Alpha, _ = figure.axes[0].lines[0].get_data()

    assert figure.axes[0].get_xlabel().endswith("/deg")
    assert np.mean(Alpha) == pytest.approx(float(solved.mixed_out[:, 0].Alpha[1]), abs=2.0)


def test_spanwise_yaw_angle_is_taken_in_the_frame_it_is_asked_for(gapped):
    """The rotor sees a different angle from the one the duct downstream does.

    Which is the whole reason the relative one is offered: on the row that
    turns, the two frames differ by the swirl the blade speed adds, and a
    profile in the wrong frame is a plausible-looking answer to another
    question.
    """
    config, result = gapped

    angles = [
        SpanwisePlot(station=(3,), variable=variable)
        .report(config, result)[0]
        .axes[0]
        .lines[0]
        .get_data()[0]
        for variable in ("Alpha", "Alpha_rel")
    ]

    assert np.all(np.abs(angles[0] - angles[1]) > 1.0)
    assert np.mean(angles[1]) == pytest.approx(
        float(result.mixed_out[:, 1].Alpha_rel[1]), abs=2.0
    )


def test_spanwise_stagnation_pressure_is_in_the_frame_of_its_row(gapped):
    """A rotor's is its relative stagnation pressure, inlet and profile both.

    An absolute profile against the relative inlet would be offset by the work
    the rotor does, which is far more than what it loses.
    """
    config, result = gapped

    (figure,) = SpanwisePlot(station=(3,), variable="CPo").report(config, result)
    CPo, _ = figure.axes[0].lines[0].get_data()

    row = result.mixed_out[:, 1]
    is_compressor = float(row.P[1]) > float(row.P[0])
    end = 0 if is_compressor else 1
    dP = float(row.Po_rel[end] - row.P[end])
    expected = float(row.Po_rel[1] - row.Po_rel[0]) / dP
    absolute = float(row.Po[1] - row.Po_rel[0]) / dP

    # The two frames are far enough apart here to tell which was plotted
    assert abs(absolute - expected) > 0.3
    assert np.mean(CPo) == pytest.approx(expected, abs=0.1)


def test_spanwise_plot_rejects_a_variable_it_cannot_build(bladed, solved):
    with pytest.raises(ValueError, match="no spanwise variable 'Wobble'"):
        SpanwisePlot(station=(1,), variable="Wobble").report(bladed, solved)


def test_spanwise_plot_without_a_grid_is_empty(config, result):
    assert SpanwisePlot(station=(1,)).report(config, result) == []


def test_spanwise_plot_without_a_mixed_out_mean_line_is_empty(bladed, meshed):
    """The datum is the mean line the grid achieved, so there is nothing to
    refer a profile to until the grid has been reduced to one."""
    assert meshed.mixed_out is None
    assert SpanwisePlot(station=(1,)).report(bladed, meshed) == []


def test_spanwise_plot_skips_a_diverged_march(bladed, solved):
    import dataclasses

    history = solved.history.copy()
    history.diverged = True
    diverged = dataclasses.replace(solved, history=history)

    assert SpanwisePlot(station=(1,)).report(bladed, diverged) == []


#
# THE STANDARD SET
#


def test_the_standard_set_runs_unasked():
    bare = Config.from_dict({"fluid": FLUID, "mean_line": MEAN_LINE})

    running = post.processors(bare)

    assert [p.type for p in running] == [p.type for p in post.STANDARD]


def test_a_configured_processor_replaces_its_standard_counterpart(config):
    """Tuning a standard plot must not give you two of them.

    The package this replaces had the same rule, but reached it by inserting
    into the user's own list from __post_init__, so the config that ran was not
    the config that was written.
    """
    running = post.processors(config)

    annulus_plots = [p for p in running if p.type == "annulus"]
    assert annulus_plots == [config.post_process[0]]
    assert len(running) == len(post.STANDARD)


def test_a_configured_processor_of_a_new_type_is_added(config):
    class Extra(Post):
        type = "extra_for_this_test"

        def report(self, config, result):
            return []

    extended = Config.from_dict(
        {**config.to_dict(), "post_process": [{"type": Extra.type}]}
    )

    running = post.processors(extended)

    # The whole standard set, and the extra one after it.
    assert len(running) == len(post.STANDARD) + 1
    assert running[-1].type == Extra.type


#
# THROUGH THE CLI
#


def test_pdf_is_written_beside_the_config(tmp_path):
    case = tmp_path / "case.yaml"
    case.write_text(CASE)

    assert main.main(["report", str(case)]) == 0

    pdf = tmp_path / "post.pdf"
    assert pdf.is_file()
    assert pdf.read_bytes().startswith(b"%PDF")


def test_writing_nothing_means_no_pdf(tmp_path):
    case = tmp_path / "case.yaml"
    case.write_text(CASE)
    before = set(tmp_path.iterdir())

    assert main.main(["design", str(case)]) == 0

    assert set(tmp_path.iterdir()) == before


def test_a_report_is_written_without_any_post_processors(tmp_path):
    """The standard plots do not have to be asked for.

    They cost a fraction of a solve and each one degrades to nothing when what
    it needs is absent, so a run with somewhere to write always gets a report.
    """
    case = tmp_path / "case.yaml"
    case.write_text(f"fluid: {FLUID}\nmean_line: {MEAN_LINE}\nannulus: {ANNULUS}\n")

    assert main.main(["report", str(case)]) == 0

    assert (tmp_path / "post.pdf").is_file()


def test_a_mean_line_only_report_still_draws_its_triangles(tmp_path):
    """The velocity triangles need no annulus or grid, so even the barest
    design has one page worth writing, once it asks for them."""
    case = tmp_path / "case.yaml"
    case.write_text(
        f"fluid: {FLUID}\nmean_line: {MEAN_LINE}\npost_process: [{{type: triangle}}]\n"
    )

    assert main.main(["report", str(case)]) == 0

    assert (tmp_path / "post.pdf").is_file()


def test_an_empty_document_is_not_written(tmp_path, monkeypatch):
    """Every standard plot returning nothing writes no file at all."""
    monkeypatch.setattr(post, "STANDARD", ())
    case = tmp_path / "case.yaml"
    case.write_text(f"fluid: {FLUID}\nmean_line: {MEAN_LINE}\n")

    assert main.main(["report", str(case)]) == 0

    assert not (tmp_path / "post.pdf").exists()


def test_a_failing_post_processor_is_not_swallowed(tmp_path, monkeypatch):
    """A broken plot must not leave a silently incomplete report.

    The old post_process_all catches every exception, prints a traceback to
    stderr rather than the log, and carries on.
    """

    def boom(self, config, result):
        raise RuntimeError("plot exploded")

    monkeypatch.setattr(AnnulusPlot, "extract", boom)

    case = tmp_path / "case.yaml"
    case.write_text(CASE)

    assert main.main(["report", str(case)]) == 1


#
# The camber line, which is design rather than flow: it draws from the machine
# geometry alone, so unlike the surface plot it needs no solution and no mesh.
#


def test_camber_plot_draws_each_row(bladed, meshed):
    figures = CamberPlot().report(bladed, meshed)

    assert len(figures) == len(meshed.machine.rows)
    # The normalised shape alone, one curve for one designed section.
    (shape,) = figures[0].axes
    assert len(shape.lines) == 1


def test_camber_plot_draws_at_the_span_fractions_of_the_cuts(bladed, meshed):
    config = dataclasses.replace(bladed, cuts=CutSpec(spf=(0.25, 0.75)))
    figures = CamberPlot().report(config, meshed)

    assert len(figures[0].axes[0].lines) == 2


def test_camber_plot_without_blades_is_empty(config, result):
    assert CamberPlot().report(config, result) == []


#
# THE DESIGN LOOP'S OWN HISTORY, which is a sequence of designs rather than one
# --- so it takes a trajectory, and a trajectory is plain data.
#


@pytest.fixture
def iterating():
    """A config with two iterators, and the knobs they own."""
    config = Config.from_dict(yaml.safe_load(ITERATE_CASE))
    return config, list(_loop.unknowns(config))


def trajectory_of(config, names, n, drop=()):
    """Return `n` passes, each erring less than the last.

    `drop` names knobs left out of the middle pass, as an iterator that could
    not measure leaves its own out.
    """
    return [
        (
            config,
            Result(
                error={
                    name: 0.5 * 0.5**k
                    for j, name in enumerate(names)
                    if not (k == n // 2 and name in drop)
                }
            ),
        )
        for k in range(n)
    ]


def test_the_iteration_plot_draws_a_page_for_each_iterator(iterating):
    """An overview that puts every knob on one axis, then one page each."""
    config, names = iterating

    figures = IterationPlot().report(trajectory_of(config, names, 4))

    assert len(figures) == 1 + len(config.iterate.correct)

    # The overview divides the errors by tolerance, and the per-iterator pages
    # give them in their own units, so every page is one axes.
    assert all(len(figure.axes) == 1 for figure in figures)
    assert [figure.axes[0].get_title() for figure in figures[1:]] == [
        f"{iterator.type} Iteration" for iterator in config.iterate.correct
    ]


def test_an_iterator_closed_on_the_design_alone_is_left_out(iterating):
    """It is converged before every march, so has nothing to show."""
    config, _ = iterating
    reynolds = iterate.SurfaceReynolds(target=4e5)
    correct = (reynolds, *config.iterate.correct)
    config = dataclasses.replace(
        config, iterate=dataclasses.replace(config.iterate, correct=correct)
    )
    names = list(_loop.unknowns(config))

    data = IterationPlot().extract(trajectory_of(config, names, 3))

    kinds = [group.iterator for group in data.groups]
    assert reynolds.type not in kinds
    assert kinds == [iterator.type for iterator in correct[1:]]


def test_one_iteration_is_not_a_history(iterating):
    """Nothing to draw from a single design, as a march with no records draws
    no convergence plot."""
    config, names = iterating

    assert IterationPlot().report(trajectory_of(config, names, 1)) == []
    assert IterationPlot().report([]) == []


def test_a_knob_nobody_measured_is_a_gap_not_a_zero(iterating):
    """An iterator that could not measure omits its knobs, and a zero there
    would draw as converged."""
    config, names = iterating
    missing = names[0]

    figures = IterationPlot().report(trajectory_of(config, names, 5, drop={missing}))

    drawn = [
        line
        for figure in figures[1:]
        for line in figure.axes[0].lines
        if line.get_label() == missing
    ]
    assert drawn, missing

    y = np.asarray(drawn[0].get_ydata(), dtype=float)
    assert np.isnan(y).sum() == 1
    assert not (y == 0.0).any()


def test_a_design_that_iterates_nothing_has_no_history(config, result):
    """The plot needs iterators to group by, and `run` configures none."""
    assert IterationPlot().report([(config, result), (config, result)]) == []


def test_a_clipped_step_is_marked_on_the_iteration_it_left(iterating):
    """A knob that moved its whole clip was clipped, and gets a circle on the
    error that step answered; a shorter step gets none."""
    config, names = iterating
    (deviation,) = [it for it in config.iterate.correct if it.type == "deviation"]
    (name,) = deviation.unknowns(config)
    clip = deviation.clips(config)[name]
    start = deviation.unknowns(config)[name]

    configs = [
        deviation.with_unknowns(config, {name: start + offset})
        for offset in (0.0, clip, 1.5 * clip)
    ]
    trajectory = [
        (config_k, Result(error={n: 0.5 * 0.5**k for n in names}))
        for k, config_k in enumerate(configs)
    ]

    figures = IterationPlot().report(trajectory)

    marked = [
        line
        for figure in figures[1:]
        for line in figure.axes[0].lines
        if line.get_marker() == "o"
    ]
    assert len(marked) == 1
    assert list(marked[0].get_xdata()) == [0]


def test_yplus_plot_draws_a_physical_distribution(bladed, solved):
    figures = YplusPlot().report(bladed, solved)

    assert len(figures) == 1
    (line,) = figures[0].axes[0].lines
    zeta, yplus = line.get_xdata(), line.get_ydata()

    # On the same folded abscissa as the surface distribution.
    assert zeta.min() == pytest.approx(0.0, abs=1e-6)
    assert zeta.max() == pytest.approx(1.0)
    # Every node of the cut is on a wall, so none reads the zero a free face
    # carries, and none is lost to a line that missed the cut.
    assert np.all(np.isfinite(yplus))
    assert np.all(yplus > 0.0)


def test_yplus_plot_skips_a_section_above_a_clearance_gap(gapped):
    config, _ = gapped
    _, machine, grid = pipeline.prepare(config)
    cut = Cuts.from_grid(grid, machine, CutSpec(spf=(0.5, 0.99)))
    result = Result(machine=machine, cuts=cut)
    figures = YplusPlot().report(config, result)

    assert [len(fig.axes[0].lines) for fig in figures] == [2, 1]


def test_yplus_plot_without_a_grid_is_empty(config, result):
    assert YplusPlot().report(config, result) == []


def test_yplus_plot_draws_the_saved_sections(bladed, solved):
    """y+ needs the flow off the wall, so it is drawn on the saved sections."""
    (figure,) = YplusPlot().report(bladed, solved)

    assert len(figure.axes[0].lines) == len(solved.cuts.section)


def test_station_contour_plot_draws_one_figure_per_station(bladed, solved):
    figures = TraverseContourPlot(station=(0, 1)).report(bladed, solved)
    assert len(figures) == 2


def test_station_contour_plot_without_a_mean_line_skips_ys(bladed, solved):
    unmixed = Result(machine=solved.machine, cuts=solved.cuts, history=solved.history)
    assert TraverseContourPlot().report(bladed, unmixed) == []
    assert len(TraverseContourPlot(variable="Ma_rel").report(bladed, unmixed)) == 1


def test_station_contour_plot_without_a_grid_is_empty(config, result):
    assert TraverseContourPlot().report(config, result) == []


def test_shape_factor_on_an_h_mesh_matches_the_blade_surface(solved_grid):
    """One value per node of the surface the distributions are drawn on."""
    import turbigen._solution.surfaces

    _, grid, _ = solved_grid
    (H,) = turbigen._solution.surfaces.blade_shape_factor(grid)
    (surface,) = turbigen._solution.surfaces.cut_blade_surfs(grid)
    assert H[0].shape == surface[0].shape
    # Mostly measurable, however briefly the march ran
    assert np.isfinite(H[0]).mean() > 0.5
    assert np.nanmin(H[0]) >= 1.0


def test_shape_factor_plot_draws_an_h_mesh(bladed, solved):
    (figure,) = ShapeFactorPlot().report(bladed, solved)
    # The section's curve, and the H_TE = 2.2 reference line under it
    curve, reference = figure.axes[0].lines
    assert list(reference.get_ydata()) == [2.2, 2.2]


def test_shape_factor_plot_without_a_grid_is_empty(config, result):
    assert ShapeFactorPlot().report(config, result) == []


def test_shape_factor_plot_draws_the_line_it_is_asked_for(bladed, solved):
    (figure,) = ShapeFactorPlot(line=True).report(bladed, solved)

    curve, line, points, _reference = figure.axes[0].lines
    assert len(line.get_xdata()) == 2
    assert len(points.get_xdata()) == 2
    assert "Delta A_{sb}" in curve.get_label()


def _grid_lines(fig):
    """The grid lines a MeshPlot figure draws, each an (n, 2) array."""
    from matplotlib.collections import LineCollection

    (lines,) = [c for c in fig.axes[0].collections if isinstance(c, LineCollection)]
    return lines.get_segments()


def test_mesh_plot_draws_every_grid_line_of_both_slices(bladed, meshed):
    meridional, blade_to_blade, *_ = MeshPlot().report(bladed, meshed)

    cuts = meshed.cuts
    # The periodic faces of an H mesh stop at the blade, whose surface fills
    # the gap; one line per index in each of the two directions of each
    surfaces = [s for row in cuts.periodic for s in row]
    surfaces += [s for row in cuts.blade for s in row]
    assert len(_grid_lines(meridional)) == sum(sum(s.shape) for s in surfaces)
    pieces = cuts.section[0].pieces
    assert len(_grid_lines(blade_to_blade)) == sum(sum(p.shape) for p in pieces)
    # Both to scale
    assert meridional.axes[0].get_aspect() == 1.0
    assert blade_to_blade.axes[0].get_aspect() == 1.0


def test_mesh_plot_draws_the_cut_surfaces(bladed, meshed):
    meridional, blade_to_blade, *_ = MeshPlot().report(bladed, meshed)
    # Each piece is drawn as saved, to within half of the step it is stored in
    data = MeshPlot().extract(bladed, meshed)
    half_meridional = 0.5 * data.meridional[0].quantum * (1.0 + 1e-6)
    half_section = 0.5 * data.sections[0].pieces[0].quantum * (1.0 + 1e-6)

    cuts = meshed.cuts
    # The first line of each is the first column of the first surface drawn
    periodic = cuts.periodic[0][0]
    x, r = _grid_lines(meridional)[0].T
    np.testing.assert_allclose(r, periodic.r[:, 0], rtol=0, atol=half_meridional)
    # The blade-to-blade view in conformal coordinates, as the contour maps:
    # theta as it is, and m' increasing downstream along the first column
    piece = cuts.section[0].pieces[0]
    mp, t = _grid_lines(blade_to_blade)[0].T
    np.testing.assert_allclose(t, piece.t[:, 0], rtol=0, atol=half_section)
    assert np.all(np.diff(mp) > 0.0)
    # dm' = dm / r: a step along the column is its meridional length over r
    x, r = piece.x[:, 0], piece.r[:, 0]
    dm = np.hypot(np.diff(x), np.diff(r))
    np.testing.assert_allclose(np.diff(mp), dm / (0.5 * (r[1:] + r[:-1])), rtol=0.02)


def test_mesh_plot_closes_in_on_each_edge_of_each_row(bladed, meshed):
    """After the two whole views, a leading and a trailing edge square per
    row, on the same grid lines, none without a close-up of zero."""
    figures = MeshPlot().report(bladed, meshed)
    n_row = len(meshed.machine.rows)
    assert len(figures) == 2 + 2 * n_row

    whole = figures[1].axes[0]
    for fig in figures[2:]:
        ax = fig.axes[0]
        assert len(ax.lines) == len(whole.lines)
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        np.testing.assert_allclose(x1 - x0, y1 - y0)
        # Much smaller than the whole view
        assert x1 - x0 < 0.2 * np.ptp(whole.dataLim.intervalx)

    assert len(MeshPlot(closeup=0.0).report(bladed, meshed)) == 2


def test_mesh_plot_data_keeps_the_smallest_cells_through_a_file(bladed, meshed):
    """Each piece is stored in whole steps of a hundredth of its shortest
    cell edge, so after the rounding of a data file every node is within half
    a step of where it was, however far into the machine the piece is."""
    plot = MeshPlot()
    data = plot.extract(bladed, meshed)
    back = from_plain(_data.MeshData, json.loads(json.dumps(to_plain(data))))

    for section, cut in zip(back.sections, meshed.cuts.section):
        xr_curve = span_curve(meshed.machine.annulus, section.spf)
        for piece, block in zip(section.pieces, cut.pieces):
            mp, t = piece.absolute()
            exact = ember.util.unwrap_meridional(xr_curve, block.xrt[..., :2])
            half = 0.5 * piece.quantum * (1.0 + 1e-6)
            np.testing.assert_allclose(mp, exact, rtol=0, atol=half)
            np.testing.assert_allclose(t, block.t, rtol=0, atol=half)
            cell = np.hypot(np.diff(exact, axis=0), np.diff(block.t, axis=0)).min()
            assert piece.quantum <= 0.0101 * cell

    # Drawn from the file as from the run, close-ups included
    figures = plot.draw(back)
    assert len(figures) == len(plot.report(bladed, meshed))
    plt.close("all")


def test_mesh_plot_without_a_grid_is_empty(config, result):
    assert MeshPlot().report(config, result) == []


def test_mesh_plot_draws_nothing_for_another_mesher(bladed, meshed):
    other = types.SimpleNamespace(mesh=types.SimpleNamespace(type="other"))
    assert MeshPlot().report(other, meshed) == []


def test_spanwise_mach_number_is_taken_in_the_frame_it_is_asked_for(gapped):
    """The rotor's relative Mach number is the one its blades see, not the duct's."""
    config, result = gapped

    Ma, Ma_rel = [
        SpanwisePlot(station=(3,), variable=variable)
        .report(config, result)[0]
        .axes[0]
        .lines[0]
        .get_data()[0]
        for variable in ("Ma", "Ma_rel")
    ]

    assert np.all(np.abs(Ma - Ma_rel) > 0.01)
    assert np.mean(Ma_rel) == pytest.approx(
        float(result.mixed_out[:, 1].Ma_rel[1]), abs=0.05
    )


def test_thickness_plot_draws_the_total_thickness_of_each_row(bladed, meshed):
    figures = ThicknessPlot().report(bladed, meshed)

    assert len(figures) == len(meshed.machine.rows)
    # A symmetric distribution is one curve, the total over both surfaces, so
    # twice the half-thickness each one carries.
    (ax,) = figures[0].axes
    (line,) = ax.lines
    _, thickness = meshed.machine.rows[0].blade._get_cam_thick(0.5)
    t_s, t_p = thickness.thick_both(line.get_xdata())
    assert line.get_ydata() == pytest.approx(t_s + t_p)
    assert line.get_ydata().max() == pytest.approx(2.0 * thickness.t_max, rel=0.01)


def test_a_two_sided_thickness_draws_each_half_and_no_total():
    """Each surface's half, doubled to the total's scale, in the span's one
    style; the sum between them is left out."""
    from turbigen.post._data import ThicknessData, ThicknessSpan

    s = np.linspace(0.0, 1.0, 11)
    t_s, t_p = 0.06 * np.sin(np.pi * s), 0.04 * np.sin(np.pi * s)
    data = ThicknessData(
        spans=[ThicknessSpan(i_row=0, spf=0.5, s=s, t_s=t_s, t_p=t_p)], reference=[]
    )

    (figure,) = ThicknessPlot().draw(data)

    (ax,) = figure.axes
    assert [line.get_ydata() for line in ax.lines] == [
        pytest.approx(2.0 * t_s),
        pytest.approx(2.0 * t_p),
    ]
    assert len({(line.get_color(), line.get_linestyle()) for line in ax.lines}) == 1
    assert [text.get_text() for text in ax.get_legend().get_texts()] == ["spf=0.50"]


def test_thickness_plot_draws_at_the_span_fractions_of_the_cuts(bladed, meshed):
    config = dataclasses.replace(bladed, cuts=CutSpec(spf=(0.25, 0.75)))
    figures = ThicknessPlot().report(config, meshed)

    assert len(figures[0].axes[0].lines) == 2


def test_thickness_plot_without_blades_is_empty(config, result):
    assert ThicknessPlot().report(config, result) == []


def test_camber_plot_normalised_runs_from_zero_to_one(bladed, meshed):
    figures = CamberPlot(normalised=True).report(bladed, meshed)

    chi = figures[0].axes[0].lines[0].get_ydata()
    assert chi[0] == pytest.approx(0.0)
    assert chi[-1] == pytest.approx(1.0)


@pytest.mark.parametrize("cls", [CamberPlot, ThicknessPlot])
def test_reference_csv_is_drawn_over_the_design(cls, bladed, meshed, tmp_path):
    path = tmp_path / "reference.csv"
    path.write_text("# m, value\n0.0, 0.1\n0.5, 0.2\n1.0, 0.3\n")

    figures = cls(reference_csv=str(path)).report(bladed, meshed)

    reference = figures[0].axes[0].lines[-1]
    assert reference.get_label() == "Reference"
    assert list(reference.get_xdata()) == [0.0, 0.5, 1.0]
    assert list(reference.get_ydata()) == [0.1, 0.2, 0.3]


@pytest.mark.parametrize("cls", [CamberPlot, ThicknessPlot])
def test_missing_reference_csv_is_skipped(cls, bladed, meshed, tmp_path):
    figures = cls(reference_csv=str(tmp_path / "absent.csv")).report(bladed, meshed)

    assert len(figures[0].axes[0].lines) == 1


#
# A DATA POST COMPUTES ITS DATA, THEN DRAWS FROM THAT ALONE --- so the data can
# be kept and drawn again without the run that made it.
#


def test_a_data_post_may_not_override_report():
    """report is extract then draw; a plot that needs more is a plain Post."""
    with pytest.raises(TypeError, match="overrides report"):

        class Overrides(post.DataPost):
            def report(self, config, result):
                return []


def test_cosmetic_fields_must_be_fields():
    with pytest.raises(TypeError, match="not fields"):

        class Misnamed(post.DataPost):
            cosmetic_fields: ClassVar[tuple[str, ...]] = ("cmap",)


SPLIT = [
    (AnnulusPlot(m_cut=(1.0, 2.0)), "meshed", {"show_axis": True, "show_blades": False}),
    (VelocityTrianglePlot(), "solved", {}),
    (ConvergencePlot(), "solved", {"semilogy": False}),
    (SectionsPlot(), "meshed", {}),
    (CamberPlot(), "meshed", {"normalised": True}),
    (ThicknessPlot(), "meshed", {}),
    (SurfacePlot(), "solved", {}),
    (YplusPlot(), "solved", {}),
    (ShapeFactorPlot(), "solved", {"line": True}),
    (
        SpanContourPlot(),
        "solved",
        {"n_passage": 3, "n_level": 11, "clip_percentile": 5.0, "cmap": "magma"},
    ),
    (SpanwisePlot(station=(0, 1)), "solved", {}),
    (
        TraverseContourPlot(station=(0, 1)),
        "solved",
        {
            "n_passage": 3,
            "n_level": 11,
            "clip_percentile": 5.0,
            "cmap": "magma",
            "cmap_start": 0.0,
        },
    ),
]
"""A plot, the result fixture to draw, and another value of each of its cosmetic
fields."""

SPLIT_SPANS = {SectionsPlot: (0.25, 0.75)}
"""Span fractions to cut at for a plot whose split is also checked over more
than one section, set on the config since a plot no longer chooses its own."""


def _split_config(bladed, plot):
    """The config `plot` is extracted from in the split tests."""
    spans = SPLIT_SPANS.get(type(plot))
    if spans is None:
        return bladed
    return dataclasses.replace(bladed, cuts=CutSpec(spf=spans))


@pytest.mark.parametrize(
    "plot, which, cosmetic", SPLIT, ids=lambda x: type(x).__name__
)
def test_a_split_plot_draws_from_its_data_alone(plot, which, cosmetic, bladed, request):
    result = request.getfixturevalue(which)
    config = _split_config(bladed, plot)
    data = plot.extract(config, result)
    assert isinstance(data, type(plot).data_class)

    n_figure = len(plot.report(config, result))
    plt.close("all")
    assert n_figure
    assert len(plot.draw(data)) == n_figure


@pytest.mark.parametrize(
    "plot, which, cosmetic", SPLIT, ids=lambda x: type(x).__name__
)
def test_cosmetic_fields_do_not_change_the_data(plot, which, cosmetic, bladed, request):
    """What is kept does not depend on how it was last drawn."""
    assert set(cosmetic) == set(type(plot).cosmetic_fields)

    result = request.getfixturevalue(which)
    config = _split_config(bladed, plot)
    data = plot.extract(config, result)
    for name, value in cosmetic.items():
        assert getattr(plot, name) != value
        changed = dataclasses.replace(plot, **{name: value})
        assert changed.extract(config, result) == data


def test_a_row_plot_keeps_each_section_with_its_row(gapped):
    """One figure per row, drawn from the sections that carry that row."""
    config, result = gapped
    config = dataclasses.replace(config, cuts=CutSpec(spf=(0.3, 0.7)))
    data = SurfacePlot().extract(config, result)

    assert [(span.i_row, span.spf) for span in data.spans] == [
        (i_row, spf) for i_row in (0, 1) for spf in (0.3, 0.7)
    ]


def test_a_surface_distance_is_kept_signed_and_drawn_folded(bladed, solved):
    """Folding the surfaces onto one axis is for the picture, not the data."""
    plot = SurfacePlot()
    (span,) = plot.extract(bladed, solved).spans
    assert span.zeta.min() < 0.0 < span.zeta.max()

    (line,) = plot.report(bladed, solved)[0].axes[0].lines
    assert np.array_equal(line.get_xdata(), np.abs(span.zeta))


def test_a_reference_csv_is_read_into_the_data(bladed, meshed, tmp_path):
    path = tmp_path / "reference.csv"
    path.write_text("0.0, 0.1\n1.0, 0.3\n")

    data = CamberPlot(reference_csv=str(path)).extract(bladed, meshed)

    (reference,) = data.reference
    assert list(reference.x) == [0.0, 1.0]
    assert list(reference.y) == [0.1, 0.3]


def test_the_iteration_plot_draws_from_its_data_alone(iterating):
    config, names = iterating
    plot = IterationPlot()
    trajectory = trajectory_of(config, names, 4)

    data = plot.extract(trajectory)

    assert isinstance(data, PlotData)
    assert [group.iterator for group in data.groups] == [
        iterator.type for iterator in config.iterate.correct
    ]
    assert len(plot.draw(data)) == len(plot.report(trajectory))


def through_json(cls, data):
    """`data` written as JSON and read back as a `cls`."""
    return from_plain(cls, json.loads(json.dumps(to_plain(data), allow_nan=False)))


@pytest.mark.parametrize(
    "plot, which, cosmetic", SPLIT, ids=lambda x: type(x).__name__
)
def test_extracted_data_round_trips_through_json(plot, which, cosmetic, bladed, request):
    """Losing nothing but the rounding to_plain does."""
    data = plot.extract(bladed, request.getfixturevalue(which))
    back = through_json(type(plot).data_class, data)
    assert to_plain(back) == to_plain(data)


def test_iteration_data_round_trips_through_json(iterating):
    config, names = iterating
    data = IterationPlot().extract(trajectory_of(config, names, 4))

    assert isinstance(data, IterationPlot.data_class)
    back = through_json(IterationPlot.data_class, data)
    assert to_plain(back) == to_plain(data)


def test_every_data_post_names_its_data_class():
    """What a saved extract is read back as."""
    todo, found = list(post.DataPost.__subclasses__()), []
    while todo:
        cls = todo.pop()
        todo += cls.__subclasses__()
        if cls.type:
            found.append(cls)
    assert found
    missing = [cls.__name__ for cls in found if cls.data_class is None]
    assert not missing


#
# A REPORT SAVES WHAT IT EXTRACTED, beside the PDF, so the figures can be drawn
# again without the run.
#


def test_a_report_saves_what_it_plotted(bladed, solved, tmp_path):
    plots = (SurfacePlot(), SpanContourPlot(cmap="magma"), MeshPlot())
    config = dataclasses.replace(bladed, post_process=plots)

    _report.write_report([(config, solved)], tmp_path)
    entries = _report.read_report_data(tmp_path / _report.POST_DATA_NAME)

    # Every plot that extracted something, in the order drawn
    running = post.processors(config)
    extracted = [(p, p.extract(config, solved)) for p in running]
    extracted = [(p, data) for p, data in extracted if data is not None]
    assert list(entries) == [_report.data_key(p) for p, _ in extracted]

    n_figure = 0
    for (processor, data), (p, fresh) in zip(entries.values(), extracted):
        # Rebuilt with its cosmetic settings, so drawn as the report drew it
        assert processor == p
        assert to_plain(data) == to_plain(fresh)
        n_figure += len(processor.draw(data))
        plt.close("all")
    assert n_figure == sum(len(p.report(config, solved)) for p, _ in extracted)


def test_saved_plot_data_is_stamped_with_the_design(bladed, solved, tmp_path):
    from turbigen._run import restart

    _report.write_report([(bladed, solved)], tmp_path)

    path = tmp_path / _report.POST_DATA_NAME
    assert _report.read_report_stamp(path) == restart.design_stamp(bladed)


def test_plots_on_one_grid_share_its_nodes_in_the_file(bladed, solved, tmp_path):
    """The contours between the blades are on the nodes the mesh plot draws, so
    a file of both has those once, and reads back whole."""
    plots = (MeshPlot(), SpanContourPlot(), TraverseContourPlot())
    entries = {_report.data_key(p): (p, p.extract(bladed, solved)) for p in plots}
    path = tmp_path / _report.POST_DATA_NAME
    _report._save_report_data(path, entries, "stamp")

    with gzip.open(path, "rt") as stream:
        lines = {line["type"]: line["data"] for line in map(json.loads, list(stream)[1:])}
    for section in lines["span_contour"]["sections"]:
        for block in section["blocks"]:
            assert "same" in block["piece"] and "x" not in block["piece"]

    back = _report.read_report_data(path)
    (_, saved), (_, read) = (d[_report.data_key(SpanContourPlot())] for d in (entries, back))
    for a, b in zip(saved.sections, read.sections, strict=True):
        for p, q in zip(a.blocks, b.blocks, strict=True):
            np.testing.assert_array_equal(p.piece.x, q.piece.x)
            np.testing.assert_array_equal(p.piece.y, q.piece.y)
            np.testing.assert_array_equal(p.field.values, q.field.values)


def test_rows_lie_level_between_the_blades():
    """Where one row is round the machine against the next is arbitrary, so
    each is turned as one for its middle to be level with the first's."""
    machine = build().design()
    curve = span_curve(machine.annulus, 0.5)
    # A mixing plane halfway along the gap, and the second row in two pieces
    ends = ember.util.unwrap_meridional(
        curve, machine.annulus.evaluate_xr([0.0, 2.5, 3.0, 5.0], 0.5)
    )
    theta = [np.array([0.0, 0.2]), np.array([0.5, 0.7]), np.array([0.6, 1.1])]
    slices = list(zip((ends[[0, 1]], ends[[1, 2]], ends[[2, 3]]), theta))

    rows, shift = post._row_shifts(machine, 0.5, curve, slices)

    assert rows == [0, 1, 1]
    assert shift[0] == 0.0
    assert 0.5 * (0.5 + 1.1) + shift[1] == pytest.approx(0.1)


def test_a_blade_is_shaded_along_the_walls_it_stands_between():
    """The outline runs on the hub and casing, not straight from edge to edge,
    which cuts the corner of a radial row."""
    example = Path(__file__).resolve().parents[2] / "examples/radial_compressor.yaml"
    machine = Config.from_file(example).design()
    data = AnnulusPlot().extract(None, Result(machine=machine))
    (outline,) = data.outlines
    xr = np.stack((outline.x, outline.r), axis=-1)

    n = len(xr) // 4
    for side, wall in ((xr[:n], data.hub), (xr[2 * n : 3 * n], data.casing)):
        points = np.stack((wall.x, wall.r), axis=-1)
        gap = np.linalg.norm(side[:, None] - points, axis=-1).min(axis=1)
        spacing = np.linalg.norm(np.diff(points, axis=0), axis=-1).max()
        assert gap.max() < spacing


def test_contoured_values_keep_to_a_fraction_of_a_band(solved):
    """Stored in steps of the field's range, far finer than it is drawn in."""
    values = np.asarray(solved.cuts.section[0].pieces[0].Ma_rel, dtype=float)
    field = _data.NodeField.of(values)

    error = np.abs(field.absolute() - values).max()
    assert error <= np.ptp(values) / _data.FIELD_STEPS


def test_cosmetic_settings_share_a_key_and_others_do_not():
    key = _report.data_key(SpanContourPlot())

    assert _report.data_key(SpanContourPlot(cmap="magma", n_passage=3)) == key
    assert _report.data_key(SpanContourPlot(variable="P")) != key
    assert _report.data_key(SurfacePlot()) != key
    assert key.startswith("span_contour@")
    assert _report.data_key(IterationPlot()) == "chain@iterationplot"


def test_plot_data_of_another_format_is_refused(tmp_path):
    path = tmp_path / _report.POST_DATA_NAME
    header = {"format": _report.POST_DATA_FORMAT + 1, "design_stamp": "x"}
    with gzip.open(path, "wt") as stream:
        stream.write(json.dumps(header) + "\n")

    with pytest.raises(ValueError, match="post data format"):
        _report.read_report_data(path)
    assert _report.read_report_stamp(path) is None


def test_saved_plot_data_is_one_line_a_plot_after_a_header(bladed, solved, tmp_path):
    """Read as it is by the browser: each line JSON, no NaN, with the type
    the page draws it by."""
    _report.write_report([(bladed, solved)], tmp_path)

    with gzip.open(tmp_path / _report.POST_DATA_NAME, "rt") as stream:
        header, *plots = [json.loads(line) for line in stream]
    assert header["format"] == _report.POST_DATA_FORMAT
    assert plots
    entries = _report.read_report_data(tmp_path / _report.POST_DATA_NAME)
    assert [plot["key"] for plot in plots] == list(entries)
    for plot, (processor, _) in zip(plots, entries.values()):
        assert plot["type"] == _report.plot_type(processor)
        assert set(plot) == {"key", "type", "settings", "data"}


def test_a_plot_drawn_at_another_turbigen_fails_naming_the_field(
    bladed, solved, tmp_path
):
    _report.write_report([(bladed, solved)], tmp_path)
    path = tmp_path / _report.POST_DATA_NAME
    with gzip.open(path, "rt") as stream:
        lines = [json.loads(line) for line in stream]
    lines[1]["data"]["renamed"] = lines[1]["data"].popitem()[1]
    with gzip.open(path, "wt") as stream:
        stream.writelines(json.dumps(line) + "\n" for line in lines)

    with pytest.raises(TypeError, match="renamed"):
        _report.read_report_data(path)


def test_a_report_with_nothing_extracted_saves_no_data(tmp_path, monkeypatch):
    monkeypatch.setattr(post, "STANDARD", ())
    case = tmp_path / "case.yaml"
    case.write_text(f"fluid: {FLUID}\nmean_line: {MEAN_LINE}\n")

    assert main.main(["report", str(case)]) == 0

    assert not (tmp_path / _report.POST_DATA_NAME).exists()


def test_the_iteration_history_is_saved_as_a_chain(iterating, tmp_path, monkeypatch):
    """Under the chain's own key. The per-design plots are left out: the
    hand-built results carry no machine to draw."""
    monkeypatch.setattr(post, "STANDARD", ())
    config, names = iterating
    trajectory = trajectory_of(config, names, 4)

    _report.write_report(trajectory, tmp_path)
    entries = _report.read_report_data(tmp_path / _report.POST_DATA_NAME)

    processor, data = entries["chain@iterationplot"]
    assert isinstance(processor, IterationPlot)
    assert to_plain(data) == to_plain(IterationPlot().extract(trajectory))
