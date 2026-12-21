"""Tests for the run browser: the files it serves, and its export.

The page reads only files laid out as the runs are on disk, so what is checked
is the layout: that the live server answers each path with the file at that
path under the root and nothing else, and that an export writes the same
files at the same paths.
"""

import base64
import dataclasses
import gzip
import json
import os
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from test_runs import answer, make, solved, unsolved

from turbigen import case
from turbigen._cli import serve
from turbigen.post import _report
from turbigen._run import restart


def report(directory, text="plots"):
    """Write a post data file into `directory` holding `text` after its
    header; what a report holds does not matter to serving it."""
    header = {"format": _report.POST_DATA_FORMAT, "design_stamp": "x"}
    with gzip.open(directory / _report.POST_DATA_NAME, "wt") as stream:
        stream.write(json.dumps(header) + "\n" + text + "\n")


@pytest.fixture
def tree(tmp_path):
    """Two runs, one nested, each with a report and a field beside it."""
    root = tmp_path / "runs"
    for relative in ("a", "b/c"):
        directory = solved(root / relative, make())
        report(directory, relative)
        (directory / restart.RESTART_NAME).write_bytes(b"field")
    return root


@pytest.fixture
def server(tree):
    """The live server on `tree`, at a free port; yields how to GET a path."""
    serve.Handler.catalogue = serve.Catalogue(tree)
    httpd = serve.ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    def get(path):
        url = f"http://127.0.0.1:{httpd.server_address[1]}/{path}"
        try:
            with urllib.request.urlopen(url) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as err:
            # Closed here, as Python 3.14 warns of an error response left open
            with err:
                return err.code, err.read()

    yield get
    httpd.shutdown()
    httpd.server_close()


#
# LIVE, EACH FILE AT ITS PATH UNDER THE ROOT
#


def test_the_listing_is_live(server):
    status, body = server("runs.json")
    listing = json.loads(body)

    assert status == 200
    assert listing["live"] is True
    assert sorted(run["id"] for run in listing["runs"]) == ["a", "b/c"]


def test_each_run_lists_a_value_per_column_in_order(tmp_path):
    """Not keyed by name, which spelled out every column for every run, and
    rounded as a report's data is."""
    solved(tmp_path / "a", make(psi=1.6))
    solved(tmp_path / "b", make(psi=1.0 / 0.6))

    listing = serve.Catalogue(tmp_path).listing(live=True)

    paths = [column["path"] for column in listing["columns"]]
    for run in listing["runs"]:
        assert len(run["params"]) == len(paths)
    i_psi = paths.index("mean_line.psi")
    by_id = {run["id"]: run["params"][i_psi] for run in listing["runs"]}
    assert by_id == {"a": 1.6, "b": 1.66667}


def test_what_a_run_achieved_is_listed(tmp_path):
    """Beside its inputs, and not blanked by a config that has no results in
    it; a quantity only another run's mean line has is left empty."""
    for name, actual in (
        ("a", {"psi": 1.5, "Ys": [0.02, 0.05]}),
        ("b", {"psi": 1.4, "PR_tt": 2.0}),
    ):
        config = make(psi=1.6 if name == "a" else 1.7)
        directory = solved(tmp_path / name, config)
        result = dataclasses.replace(answer(config), actual=actual)
        case.write(directory / "output.yaml", config, result)

    listing = serve.Catalogue(tmp_path).listing(live=True)

    paths = [column["path"] for column in listing["columns"]]
    listed = {run["id"]: dict(zip(paths, run["params"])) for run in listing["runs"]}
    assert listed["a"]["result.actual.psi"] == 1.5
    assert listed["a"]["result.actual.Ys[1]"] == 0.05
    assert listed["a"]["result.actual.PR_tt"] is None
    assert listed["b"]["result.actual.PR_tt"] == 2.0
    assert listed["a"]["mean_line.psi"] == 1.6


def test_each_run_says_how_long_it_took(tmp_path):
    """What any run has whatever its machine: a design loop's iterations, the
    time they took together, and when the last finished. A settled loop's last
    iteration has moved its answer up to the loop, and is counted once."""

    def ran(directory, elapsed, finished):
        solved(directory)
        record = {"elapsed": elapsed, "finished": finished}
        result = dataclasses.replace(answer(make()), run=record)
        case.write(directory / "output.yaml", make(), result)

    ran(tmp_path / "loop", 30.0, "2026-12-15T12:03:00+00:00")
    ran(tmp_path / "loop/iter_0000", 100.0, "2026-12-15T12:01:00+00:00")
    unsolved(tmp_path / "loop/iter_0001")
    ran(tmp_path / "going/iter_0000", 50.0, "2026-12-15T11:00:00+00:00")
    unsolved(tmp_path / "going")
    solved(tmp_path / "single")

    listing = serve.Catalogue(tmp_path).listing(live=True)

    general = {
        run["id"]: (run["iterations"], run["elapsed"], run["finished"])
        for run in listing["runs"]
    }
    assert general["loop"] == (2, 130.0, "2026-12-15T12:03:00+00:00")
    assert general["going"] == (1, 50.0, "2026-12-15T11:00:00+00:00")
    assert general["single"] == (None, None, None)
    assert {run["mean_line"] for run in listing["runs"]} == {"axial_turbine"}


@pytest.mark.parametrize("relative", ["a", "b/c"])
def test_a_report_is_served_at_its_path_as_it_is(server, tree, relative):
    status, body = server(f"{relative}/{_report.POST_DATA_NAME}")

    assert status == 200
    assert body == (tree / relative / _report.POST_DATA_NAME).read_bytes()


def test_the_page_is_served(server):
    for name in ("", *serve.PAGE):
        assert server(name)[0] == 200


@pytest.mark.parametrize(
    "path",
    [
        f"a/{restart.RESTART_NAME}",
        "a/input.yaml",
        f"b/{_report.POST_DATA_NAME}",
        f"../{_report.POST_DATA_NAME}",
        f"a/../../{_report.POST_DATA_NAME}",
        "api/runs",
    ],
)
def test_nothing_else_under_the_root_is_reachable(server, path):
    assert server(path)[0] == 404


#
# EXPORTED, THE SAME FILES AT THE SAME PATHS
#


def test_an_export_mirrors_the_runs(tree, tmp_path):
    out = tmp_path / "site"
    serve.export(tree, out)

    listing = json.loads((out / serve.LISTING).read_text())
    assert listing["live"] is False
    assert sorted(run["id"] for run in listing["runs"]) == ["a", "b/c"]
    for name in serve.PAGE:
        assert (out / name).is_file()
    for relative in ("a", "b/c"):
        for name in (_report.POST_DATA_NAME, "output.yaml"):
            exported = out / relative / name
            assert exported.read_bytes() == (tree / relative / name).read_bytes()
        assert not (out / relative / restart.RESTART_NAME).exists()
        assert not (out / relative / "input.yaml").exists()


def test_exporting_again_copies_only_what_changed(tree, tmp_path):
    out = tmp_path / "site"
    serve.export(tree, out)
    assert serve.export(tree, out) == 0

    report(tree / "a", "changed")
    assert serve.export(tree, out) == 1
    assert (out / "a" / _report.POST_DATA_NAME).read_bytes() == (
        tree / "a" / _report.POST_DATA_NAME
    ).read_bytes()


def test_a_root_that_is_a_run_exports_its_files_at_the_top(tmp_path):
    root = solved(tmp_path / "run", make())
    report(root)
    out = tmp_path / "site"

    serve.export(root, out)

    assert (out / _report.POST_DATA_NAME).is_file()
    (run,) = json.loads((out / serve.LISTING).read_text())["runs"]
    assert run["id"] == ""


def test_an_export_can_hold_its_runs_in_the_page(tree, tmp_path):
    """So that it opens from disk, where a page can read nothing beside it:
    the same files a plain export lays out, all in index.html."""
    plain, out = tmp_path / "plain", tmp_path / "embedded"
    serve.export(tree, plain)
    serve.export(tree, out, embed=True)

    assert sorted(path.name for path in out.iterdir()) == sorted(serve.PAGE)
    html = (out / "index.html").read_text()
    start = html.index('id="embedded">') + len('id="embedded">')
    held = json.loads(html[start : html.index("</script>", start)])
    beside = {
        path.relative_to(plain).as_posix(): path
        for path in plain.rglob("*")
        if path.is_file() and path.name not in serve.PAGE
    }
    assert set(held) == set(beside)
    for name, path in beside.items():
        data = base64.b64decode(held[name])
        if not name.endswith(".gz"):
            data = gzip.decompress(data)
        assert data == path.read_bytes()

    # Again over itself, the runs are in the page once
    serve.export(tree, out, embed=True)
    assert (out / "index.html").read_text().count('id="embedded"') == 1


def test_an_export_onto_its_own_runs_is_refused(tree):
    with pytest.raises(ValueError, match="onto itself"):
        serve.export(tree, tree)


#
# AS SNIPPETS OF REST, FOR A PAGE OF DOCUMENTATION
#


@pytest.fixture
def plotted(tree):
    """The tree, with a report of two plots in one run, the other's beside it."""
    lines = [json.dumps({"type": kind, "data": {}}) for kind in ("surface", "mesh")]
    report(tree / "a", "\n".join(lines))
    report(tree / "b/c", json.dumps({"type": "annulus", "data": {}}))
    (tree / "a" / "log_turbigen.txt").write_text("Starting\n\n  indented <b>\n")
    return tree


def test_a_snippet_has_a_run_s_results(plotted, tmp_path):
    out = tmp_path / "rst"
    paths = serve.export_rst(plotted, out)

    assert sorted(paths) == [out / "a.rst", out / "b/c.rst"]
    text = (out / "a.rst").read_text()
    assert text.startswith("Results\n-------\n")
    # A heading for each group the run has plots of, in order, and no other
    headings = ["Flow\n~~~~", "Mesh\n~~~~", "Log\n~~~"]
    assert sorted(headings, key=text.index) == headings
    assert "Blades" not in text
    assert 'data-run="a" data-types="surface">' in text
    assert "   Starting\n\n     indented <b>\n" in text
    for name in serve.PLOTS:
        assert (out / name).is_file()


def test_a_snippet_tabulates_the_design_against_the_cfd(tmp_path):
    """On a run of the documentation's, which has a CFD answer to set it against."""
    gallery = Path(__file__).resolve().parents[2] / "doc" / "gallery"
    serve.export_rst(gallery / "axial_compressor", tmp_path)

    # A run that is itself the root goes by its directory's name
    text = (tmp_path / "axial_compressor.rst").read_text()
    assert "   * - Variable\n     - Design\n     - CFD\n" in text
    row = re.search(r"\* - ``DH``\n +- (\S+)\n +- (\S+)\n", text)
    assert float(row[1]) == 0.72
    assert float(row[2]) == pytest.approx(0.72, rel=0.02)


def test_a_snippet_s_page_holds_its_plot_data(plotted, tmp_path):
    out = tmp_path / "rst"
    serve.export_rst(plotted, out)

    for directory, name in ((out, "a"), (out / "b", "c")):
        assert f":file: {name}.html" in (directory / f"{name}.rst").read_text()
    html = (out / "b/c.html").read_text()
    held = json.loads(html[html.index(">") + 1 : html.index("</script>")])
    (key,) = held
    # Where plots.js looks for the run the snippet's elements name
    assert key == f"b/c/{_report.POST_DATA_NAME}"
    assert 'data-run="b/c"' in (out / "b/c.rst").read_text()
    data = (plotted / key).read_bytes()
    assert base64.b64decode(held[key]) == data


def test_an_unchanged_snippet_is_not_written_again(plotted, tmp_path):
    """Or Sphinx would build every page again each time."""
    out = tmp_path / "rst"
    serve.export_rst(plotted, out)
    for path in out.rglob("*.*"):
        os.utime(path, (1, 1))
    report(plotted / "a", json.dumps({"type": "camber", "data": {}}))
    serve.export_rst(plotted, out)

    again = {p.relative_to(out).as_posix() for p in out.rglob("*.*") if p.stat().st_mtime > 1}
    assert again - set(serve.PLOTS) == {"a.rst", "a.html"}


def test_the_plots_need_nothing_of_the_browser_s():
    """plots.js is loaded without app.js by a page of documentation."""
    top = re.compile(r"^(?:async )?(?:function|const|let) (\w+)", re.MULTILINE)
    browser, plots = (
        (serve.STATIC / name).read_text() for name in ("app.js", "plots.js")
    )
    code = re.sub(r"//.*", "", plots)
    borrowed = [
        name
        for name in set(top.findall(browser)) - set(top.findall(plots))
        if re.search(rf"(?<![.\w]){name}{r'\b' if name.isupper() else '[(]'}", code)
    ]
    assert not borrowed
    # One page has both, and a name declared twice stops the second script
    assert not set(top.findall(browser)) & set(top.findall(plots))


def test_the_browser_loads_the_plotly_the_documentation_does():
    assert f'<script src="{serve.PLOTLY}">' in (serve.STATIC / "index.html").read_text()
