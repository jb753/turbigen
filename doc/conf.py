# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import datetime
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from docutils import nodes
from sphinx.util import logging

import turbigen

logger = logging.getLogger(__name__)

# -- Tutorial figures --------------------------------------------------------
# The Plotting section of the tutorial embeds the plots from step 5's report.
# The reader is shown `turbigen report case.yaml`; the SVGs it needs come from
# the --svg variant, rendered here so that step is not part of the walkthrough.

# Which report processors the tutorial shows, mapped to the static file each is
# embedded as. Keyed on processor type rather than figure index so a reordering
# of turbigen.post.STANDARD does not silently break the page. Kept in step with
# test_tutorial.py, which checks these names against the page and the report.
TUTORIAL_FIGURES = {
    "triangle": "tut_step5_triangle.svg",
    "annulus": "tut_step5_annulus.svg",
    "sections": "tut_step5_sections.svg",
}


# What a report writes beside its case, beyond the figures
TUTORIAL_OUTPUT = ("output.yaml", "log_turbigen.txt", "post.json.gz", "post.pdf")


def _render_tutorial_figures():
    here = Path(__file__).parent
    step5 = here.parent / "tutorial" / "step5"
    static = here / "_static"
    static.mkdir(exist_ok=True)

    # A report says so when it finds an answer it cannot read, left by an older
    # build, and the page shows what it says
    for name in TUTORIAL_OUTPUT:
        (step5 / name).unlink(missing_ok=True)

    subprocess.run(
        [
            sys.executable,
            "-c",
            "from turbigen._cli.main import main; raise SystemExit(main())",
            "report",
            "--svg",
            "case.yaml",
        ],
        cwd=step5,
        check=True,
        capture_output=True,
    )

    # report --svg writes post_<NN>_<type>_<fig>.svg; match on <type>. The
    # figures the tutorial does not show are deleted, not left in step5.
    for svg in step5.glob("post_*.svg"):
        figure_type = svg.stem.split("_")[2]
        if figure_type in TUTORIAL_FIGURES:
            shutil.move(str(svg), str(static / TUTORIAL_FIGURES[figure_type]))
        else:
            svg.unlink()

    missing = [
        name for name in TUTORIAL_FIGURES.values() if not (static / name).is_file()
    ]
    if missing:
        raise RuntimeError(f"the tutorial report produced no figure for {missing}")


_render_tutorial_figures()

# -- Example gallery ----------------------------------------------------------
# Each example's page includes its results, a snippet `turbigen._cli.serve` writes into
# GALLERY_RST as the build starts, whose plots the run browser's own script draws.
# The browser itself is exported into the built site too. The runs they read are committed under doc/gallery, kept there by
# bin/gallery_runs.py: each example's configs and the files the browser reads,
# never a field. Exported once the HTML is written, into GALLERY_OUT beside the
# pages, so the page and its script come from the package, as the live browser
# serves them.

GALLERY = Path(__file__).parent / "gallery"
GALLERY_OUT = "runs"
GALLERY_RST = Path(__file__).parent / "_generated"


def _export_gallery(app, exception):
    if exception is not None or app.builder.format != "html":
        return
    from turbigen._cli import serve

    # With the runs in the page, so the built docs open from disk as well
    serve.export(GALLERY, Path(app.outdir) / GALLERY_OUT, embed=True)


def _write_snippets(app):
    from turbigen._cli import serve

    serve.export_rst(GALLERY, GALLERY_RST)


def _load_plots(app, pagename, templatename, context, doctree):
    """The scripts that draw a run's plots, on the pages that have some."""
    if "turbigen-plots" in context.get("body", ""):
        from turbigen._cli import serve

        # Deferred, which keeps them in order and runs them on the whole page
        app.add_js_file(serve.PLOTLY, loading_method="defer")
        app.add_js_file("plots.js", loading_method="defer")


# -- Paths of the machine that builds -----------------------------------------
# The tutorial shows what commands print, which names where they ran.

TUTORIAL = Path(__file__).resolve().parents[1] / "tutorial"
READER = "/home/you/tutorial"
"""Where the reader has the tutorial's case, which is one directory to them."""


def _as_the_reader_s(app, doctree):
    for block in doctree.findall(nodes.literal_block):
        text = re.sub(rf"{re.escape(str(TUTORIAL))}/step\d+", READER, block.astext())
        if text != block.astext():
            block.rawsource = text
            block.children = [nodes.Text(text)]
            block.children[0].parent = block


def _refuse_local_paths(app, pagename, templatename, context, doctree):
    """Warn, which fails the build, of a page naming this machine's directories."""
    for directory in (TUTORIAL.parent, Path.home()):
        if f"{directory}/" in context.get("body", ""):
            logger.warning(f"{pagename} names a path under {directory}")


def setup(app):
    # After sphinxcontrib.programoutput puts the output in, at the default 500
    app.connect("doctree-read", _as_the_reader_s, priority=600)
    app.connect("html-page-context", _refuse_local_paths)
    app.connect("builder-inited", _write_snippets)
    app.connect("html-page-context", _load_plots)
    app.connect("build-finished", _export_gallery)


# -- Project information -----------------------------------------------------


project = "turbigen"
# Stated here rather than read off the package, which no longer carries a
# __copyright__ for this to import.
copyright = f"{datetime.date.today().year}, James Brind"
author = "James Brind"

# The full version, including alpha/beta/rc tags
release = turbigen.__version__


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinxcontrib.bibtex",
    "sphinxcontrib.programoutput",
    "sphinxarg.ext",
    "turbigen_members",
    "turbigen_schema",
]

# The mean line and its designer build on ember, so their inherited flow-field
# API is documented there, not here. This must point at the docs for the exact
# ember release pinned in pyproject.toml -- a `:meth:` in a design docstring
# resolves against this inventory, so a mismatched version silently drops or
# misdirects the link. Keep the two in sync: bump both together.
intersphinx_mapping = {
    "ember": ("https://ember-cfd.org/0.10.1/", None),
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
}

# Both documented modules are written in NumPy-style docstrings.
napoleon_google_docstring = False
napoleon_numpy_docstring = True

autodoc_member_order = "bysource"
# Sphinx 9 rewrote autodoc without the documenter classes that
# _ext/turbigen_members.py extends, and keeps the old ones behind this.
autodoc_use_legacy_class_based = True

# A method in the sidebar is listed as `forward()`, not `MeanLineDesign.forward()`.
# The class it belongs to is the entry directly above it, so repeating the name
# on every child only costs the width that would have shown the method itself.
toc_object_entries_show_parents = "hide"
# Inherited members are ember's; a mention in the prose links to its docs
# rather than pulling the whole Block API onto turbigen's page.
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
}

# Local extensions, which are not installed anywhere.
sys.path.insert(0, str(Path(__file__).parent / "_ext"))

templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = [
    "_build",
    "_doctrees",
    "Thumbs.db",
    ".DS_Store",
    "gallery",
    "_generated",
]

# -- Options for HTML output -------------------------------------------------

# pydata-sphinx-theme, which is Bootstrap 5 underneath as the run browser is,
# so the two share a top bar, a font and the colours in turbigen-brand.css.
html_theme = "pydata_sphinx_theme"

# Static files copied into the build: our own, and the colours, fonts and plots
# the run browser also uses, taken from the package so there is one copy.
html_static_path = [
    "_static",
    "turbigen-logo.svg",
    "turbigen-logo-dark.svg",
    "../src/turbigen/_cli/serve/static/turbigen-brand.css",
    "../src/turbigen/_cli/serve/static/plots.css",
    "../src/turbigen/_cli/serve/static/plots.js",
]

# Loaded after the theme, so they can override it; the names first.
html_css_files = ["turbigen-brand.css", "plots.css", "custom.css"]

html_logo = "turbigen-logo.svg"
html_favicon = "turbigen-logo.svg"

html_theme_options = {
    # The version picker, the theme's light and dark switch, then the link to
    # the source, at the right of the top bar on every page; the theme's own
    # version switcher wants a list of another shape, built in at build time
    "navbar_end": ["versions.html", "theme-switcher", "navbar-icon-links"],
    "show_toc_level": 2,
    "navigation_with_keys": False,
    # The dark page's has the logo's slate a pale grey, all but the fan's hub, which
    # stays dark on the white disc as it is in the light one
    "logo": {
        "alt_text": "turbigen",
        "image_light": "turbigen-logo.svg",
        "image_dark": "turbigen-logo-dark.svg",
    },
    "icon_links": [
        {
            "name": "Source code on GitHub",
            "url": "https://github.com/jb753/turbigen",
            "icon": "fa-brands fa-github",
        }
    ],
}

# Docs are published as one directory per version, so a build has to know the
# slug it will be served under: the rolling master build lives at "master", not
# at the release string. The picker template reads this to mark the current
# entry.
html_context = {
    "turbigen_version_slug": os.environ.get("TURBIGEN_DOCS_VERSION", release),
    # Light to start with, as the run browser is, whatever the reader's system
    # prefers: figures are drawn for a white page
    "default_mode": "light",
}

# html_baseurl is deliberately unset. Without it Sphinx emits only relative
# links, so one build tree serves correctly both from a GitHub Pages project
# subpath and from a site apex, with no rebuild in between.

bibtex_bibfiles = ["refs.bib"]
bibtex_reference_style = "author_year"

# Update copyright year
current_year = datetime.datetime.now().year

# Optional: if you want to support a range like 2020–2025
start_year = 2023
if current_year == start_year:
    copyright_year = str(start_year)
else:
    copyright_year = f"{start_year}–{current_year}"

# Define the replacement
rst_epilog = f"""
.. |ProjectVersion| replace:: {release}
.. |copyright_year| replace:: {copyright_year}
"""
