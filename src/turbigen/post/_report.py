"""Writing a report, and the post data file saved beside it.

:func:`write_report` runs every post-processor a config names, and the
standard chain plots, into `post.pdf`, and saves what each extracted to
`post.json.gz`; :func:`read_report_data` reads that back so the figures can be
drawn again without the run.
"""

import gzip
import hashlib
import json
import logging
import sys

from turbigen.post._plotdata import from_plain, plain, to_plain
from turbigen import post
from turbigen.post import Post, PostChain, processors, styled

logger = logging.getLogger("turbigen")

run_log = logging.getLogger("turbigen.run")
"""What one run produced, as :data:`turbigen._run.pipeline.run_log` records it;
the same logger, named here because this module cannot import that one."""


POST_DATA_NAME = "post.json.gz"
"""The file a report saves what it extracted to, beside `post.pdf`.

Gzipped JSON lines: a header of :data:`POST_DATA_FORMAT` and the design stamp,
then one line per plot, ``{key, type, settings, data}``, in the order the
report drew them. JSON so a browser can draw from it as it is, needing nothing
of numpy; a line per plot so the stamp is read without the rest."""


POST_DATA_FORMAT = 1
"""How a post data file is laid out, the header line and a line per plot.

Only the layout: what a plot's data holds is checked by reading it back into
its class, which fails naming the field when a file is older than the code.
Such a file is drawn again by running ``turbigen report``."""


def plot_type(processor):
    """Return the name a post data file gives `processor`'s plot.

    A post-processor's own `type`; a chain plot has none, so its class name
    without "Plot", as `iteration` for :class:`~turbigen.post.IterationPlot`.
    """
    return getattr(processor, "type", None) or type(
        processor
    ).__name__.lower().removesuffix("plot")


def data_key(processor):
    """Return the key `processor`'s data is saved under in a post data file.

    A :class:`~turbigen.post.DataPost`'s type, then a digest of its settings that change what
    it extracts: two processors that would extract the same thing share a key,
    whatever their cosmetic settings, and two that would not do not. A
    :class:`~turbigen.post.PostChain` has no settings, so is keyed by its class alone.
    """
    if isinstance(processor, PostChain):
        return f"chain@{type(processor).__name__.lower()}"
    settings = processor.to_dict()
    settings.pop("type", None)
    for name in processor.cosmetic_fields:
        settings.pop(name)
    text = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    return f"{processor.type}@{hashlib.sha1(text.encode()).hexdigest()[:12]}"


def _share_nodes(data, seen):
    """Write each grid's nodes once: in `data`, plain as :func:`to_plain`
    returns it, the nodes of every :class:`~turbigen.post._data.GridPiece` already in `seen` become
    ``same``, the number of the piece in the file that has them. Plots on the
    same grid, its lines and the contours of a flow on it, then share them."""
    if isinstance(data, list):
        # An array, which is most of a file, holds no pieces
        for item in data if data and isinstance(data[0], dict) else ():
            _share_nodes(item, seen)
    elif isinstance(data, dict):
        if {"quantum", "x", "y"} <= set(data):
            nodes = json.dumps([data.pop(key) for key in ("quantum", "x", "y")])
            if nodes in seen:
                data["same"] = seen[nodes]
            else:
                seen[nodes] = len(seen)
                data["quantum"], data["x"], data["y"] = json.loads(nodes)
            return
        for item in data.values():
            _share_nodes(item, seen)


def _restore_nodes(data, seen):
    """Undo :func:`_share_nodes`, `seen` the pieces with nodes read so far."""
    if isinstance(data, list):
        for item in data if data and isinstance(data[0], dict) else ():
            _restore_nodes(item, seen)
    elif isinstance(data, dict):
        if "same" in data:
            data.update(seen[data.pop("same")])
        elif {"quantum", "x", "y"} <= set(data):
            seen.append({key: data[key] for key in ("quantum", "x", "y")})
        else:
            for item in data.values():
                _restore_nodes(item, seen)


def _save_report_data(path, entries, stamp):
    """Write `entries`, ``{key: (processor, data)}``, to `path` with `stamp`.

    Each plot is its key, its type, the processor's settings, cosmetic ones
    included, so it is drawn back as it was, and its data, rounded as
    :func:`~turbigen.post._plotdata.to_plain` rounds it. A chain has no settings.
    """
    header = {"format": POST_DATA_FORMAT, "design_stamp": stamp}
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps(header) + "\n")
        seen = {}
        for key, (processor, data) in entries.items():
            drawn = to_plain(data)
            _share_nodes(drawn, seen)
            settings = {} if isinstance(processor, PostChain) else processor.to_dict()
            line = {
                "key": key,
                "type": plot_type(processor),
                "settings": plain(settings),
                "data": drawn,
            }
            stream.write(json.dumps(line, allow_nan=False, separators=(",", ":")))
            stream.write("\n")


def _read_header(stream, path):
    """Return the header of the post data file open as `stream`, or raise
    ValueError if it is laid out as this turbigen does not read."""
    header = json.loads(stream.readline() or "{}")
    found = header.get("format")
    if found != POST_DATA_FORMAT:
        raise ValueError(
            f"{path} is post data format {found}, and this turbigen reads "
            f"format {POST_DATA_FORMAT}."
        )
    return header


def read_report_stamp(path):
    """Return the design stamp a report saved `path` with, or None.

    Only the header line is read, so asking whether a report is this design's
    costs nothing of the plots after it. A file laid out otherwise has no
    stamp this turbigen can vouch for.
    """
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        try:
            header = _read_header(stream, path)
        except ValueError:
            return None
    return header.get("design_stamp")


def read_report_data(path):
    """Return what a report saved to `path`, ``{key: (processor, data)}``.

    In the order the report drew them. Each processor is rebuilt from the
    settings saved with it, so ``processor.draw(data)`` draws the figures the
    report did. A file laid out otherwise is refused, and a plot whose data
    no longer fits its class fails naming the field.
    """
    chains = {plot_type(chain): chain for chain in post.STANDARD_CHAIN}
    entries = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        _read_header(stream, path)
        seen = []
        for text in stream:
            line = json.loads(text)
            _restore_nodes(line["data"], seen)
            if line["key"].startswith("chain@"):
                processor = chains[line["type"]]
            else:
                processor = Post.from_dict(line["settings"])
            data = from_plain(processor.data_class, line["data"])
            entries[line["key"]] = (processor, data)
    return entries


def write_report(trajectory, out_dir, svg=False, history=None, draw=True):
    """Run the post-processors and collect their figures into one PDF.

    `trajectory` is the sequence of ``(config, result)`` pairs the run has been
    through, oldest first and never empty. A :class:`~turbigen.post.Post` draws
    one design and is handed the last of them; a
    :class:`~turbigen.post.PostChain` draws the sequence and is handed all of
    them. Passing the sequence rather than a pair is what lets the loop be
    drawn without a `Result` carrying anything about designs other than its
    own.

    `history`, if given, is the sequence the chain plots draw in its place:
    what a finished run recorded, read back by a report drawn after it, whose
    `trajectory` is only the design it rebuilt.

    Nothing is produced without an output directory, so the figures are only
    made when there is somewhere to put them. With one, a report is always
    written: the standard plots cost a fraction of a solve, and a run whose
    output nobody looks at is worse than a page nobody needed.

    `svg` additionally writes each figure as its own file, for a document that
    places them one at a time. Off by default, by the same rule: a directory of
    pictures nobody opens is worse than the one PDF that holds them. The names
    carry the post-processor that drew each figure rather than a page number,
    so adding a plot cannot silently rename the images after it.

    What each processor with a `data_class` extracted is saved too, as
    `post.json.gz`, stamped with the design as the cuts are, so the figures can be
    drawn again without the run: see :func:`read_report_data`. A plain
    :class:`~turbigen.post.Post`, without one, is only drawn.

    `draw` False, as ``--no-report`` asks, saves that data, draws nothing.
    """
    import turbigen._run.restart

    config, result = trajectory[-1]
    path = out_dir / "post.pdf"

    if not draw:
        # Not left beside a field it was not drawn from
        path.unlink(missing_ok=True)
        entries = {}
        for processor in processors(config):
            _extract_into(entries, processor, config, result)
        for processor in post.STANDARD_CHAIN:
            _extract_into(
                entries, processor, trajectory if history is None else history
            )
        if entries:
            data_path = out_dir / POST_DATA_NAME
            _save_report_data(
                data_path, entries, turbigen._run.restart.design_stamp(config)
            )
            run_log.info(f"Wrote what the report would plot to {data_path}")
        run_log.info("No report drawn, as asked.")
        return None

    # Imported here so that the CLI does not pay for matplotlib until there is
    # something to plot.
    import matplotlib

    # Only claim the backend if nothing has chosen one yet. pyplot in sys.modules
    # means a caller -- a notebook driving main(), say -- is already plotting,
    # and switching it out from under them would be rude.
    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")

    from matplotlib.backends.backend_pdf import PdfPages

    entries = {}

    def figures(processor, *args):
        """Draw `processor` on `args`, keeping what it extracted."""
        if getattr(processor, "data_class", None) is None:
            return processor.report(*args)
        data = processor.extract(*args)
        if data is None:
            return []
        entries[data_key(processor)] = (processor, data)
        return processor.draw(data)

    n_page = 0
    # styled() spans figure creation, not just savefig: rcParams are read as
    # artists are built. The user's own matplotlibrc still wins inside it.
    with styled(), PdfPages(path) as pdf:
        for i_processor, processor in enumerate(processors(config)):
            logger.debug(f"Running post-processor {processor}")
            stem = out_dir / f"post_{i_processor:02d}_{processor.type}"
            n_page += _save_figures(
                pdf, figures(processor, config, result), stem if svg else None
            )

        # After the per-design pages, and named apart from them: a chain plot
        # is not in `processors`, so numbering its figures alongside would let
        # adding one rename the images of the plots before it.
        for i_processor, processor in enumerate(post.STANDARD_CHAIN):
            logger.debug(f"Running chain post-processor {processor}")
            name = type(processor).__name__.lower()
            stem = out_dir / f"chain_{i_processor:02d}_{name}"
            n_page += _save_figures(
                pdf,
                figures(processor, trajectory if history is None else history),
                stem if svg else None,
            )

    if entries:
        data_path = out_dir / POST_DATA_NAME
        _save_report_data(
            data_path, entries, turbigen._run.restart.design_stamp(config)
        )
        run_log.info(f"Wrote what the report plotted to {data_path}")

    # Nothing to draw is normal -- a mean-line design gives every standard plot
    # nothing to work with -- and matplotlib writes no file for an empty
    # document, so there is no report to announce and none to find.
    if not n_page:
        run_log.info("No figures were produced, so no report was written.")
        return None

    run_log.info(f"Wrote report to {path}")
    return path


def _extract_into(entries, processor, *args):
    """Keep in `entries` what `processor` extracts from `args`, if it extracts
    anything: what :func:`write_report` saves when it draws nothing."""
    if getattr(processor, "data_class", None) is None:
        return
    data = processor.extract(*args)
    if data is not None:
        entries[data_key(processor)] = (processor, data)


def _save_figures(pdf, figures, svg_stem=None):
    """Write each of `figures` to `pdf`, and return how many there were.

    With `svg_stem`, each also goes to ``<svg_stem>_<i>.svg``. Figures are
    closed as they are written rather than collected and closed at the end, so
    a long report holds one at a time.
    """
    import matplotlib.pyplot as plt

    n_figure = 0
    for i_figure, figure in enumerate(figures):
        pdf.savefig(figure)
        if svg_stem is not None:
            figure.savefig(f"{svg_stem}_{i_figure}.svg")
        plt.close(figure)
        n_figure += 1
    return n_figure
