"""A browser for the runs under a directory.

One page that lists the runs :func:`turbigen.runs.find` finds, opens one, and
overlays several, drawn in the browser from the data each run's report saved
to ``post.json.gz``.

The page reads only files, laid out as the runs are on disk: ``runs.json``,
the table, beside it, and each run's :data:`SERVED` files at the run's own
path below. So it is served two ways by the same page:

* live, by :func:`serve`, as a Jupyter server is: started on the machine the
  runs are on and forwarded to a laptop over ssh, scanning again on request;
* as a copy, by :func:`export`, into a directory any static web host serves,
  or with the runs inside the page, to open from disk with no host at all.
"""

import base64
import gzip
import json
import logging
import mimetypes
import shutil
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from turbigen import node, post, runs
from turbigen.plotdata import SIGNIFICANT, plain

logger = logging.getLogger("turbigen.serve")

STATIC = Path(__file__).parent / "static"
"""The page and its script."""

SERVED = (post.POST_DATA_NAME, "output.yaml", "log_turbigen.txt")
"""What the page reads of a run's directory, and all that is served or
exported of one: never a field, a grid or the cuts."""

PAGE = ("index.html", "app.js", "turbigen-brand.css", "turbigen-logo.svg")
"""The page's own files, from :data:`STATIC`."""

LISTING = "runs.json"
"""The table of runs, beside the page."""


class _Counter(logging.Handler):
    """Counts the warnings a scan logs, so they are not printed one by one."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.count = 0

    def emit(self, record):
        self.count += 1


class Catalogue:
    """The runs under `root`, read once and kept until asked to read again."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.lock = threading.Lock()
        self.scan()

    def scan(self):
        """Read the runs under `root` again."""
        counter = _Counter()
        turbigen_logger = logging.getLogger("turbigen")
        # Counted rather than shown: hundreds of runs from an older schema
        # each warn, and the console is where the URL to open is printed
        saved = turbigen_logger.handlers, turbigen_logger.propagate
        turbigen_logger.handlers, turbigen_logger.propagate = [counter], False
        start = time.perf_counter()
        try:
            found = runs.find(anchor=self.root)
        finally:
            turbigen_logger.handlers, turbigen_logger.propagate = saved
        elapsed = time.perf_counter() - start

        # What runs of each mean line differ in, as well as what all do: runs
        # of different ones share few inputs, and the page shows the columns
        # of one kind at a time
        kinds = {}
        for run in found:
            kinds.setdefault(_mean_line(run), []).append(run)
        groups = [found, *kinds.values()]
        inputs = sorted({path for group in groups for path in runs.varying(group)})
        achieved = {self._id(run.directory): _achieved(run) for run in found}
        outputs = sorted({path for leaves in achieved.values() for path in leaves})
        # Folded to start with: what an iterator moves, an outcome rather than
        # a choice
        fold = _owned(found)
        by_id = {self._id(run.directory): run for run in found}
        # A run's own directory, and the iteration holding its answer
        directories = set(by_id) | {
            self._id(run.answered_by) for run in found if run.answered_by is not None
        }

        # What each run achieved first, then the inputs it differs in
        columns = outputs + inputs
        iterations = _iterations(found)
        rows = [
            self._row(
                run,
                columns,
                achieved[self._id(run.directory)],
                iterations.get(run.directory, []),
            )
            for run in found
        ]

        with self.lock:
            self.by_id = by_id
            self.directories = directories
            self.columns = columns
            self.fold = fold
            self.rows = rows

        logger.warning(
            f"Found {len(found)} runs under {self.root} in {elapsed:.1f} s; "
            f"{counter.count} would not read."
        )

    def _id(self, directory):
        """The id of a run: its directory relative to the root."""
        relative = Path(directory).relative_to(self.root).as_posix()
        return "" if relative == "." else relative

    def _row(self, run, columns, achieved, iterations):
        """One run as the table shows it.

        Its value in every one of `columns`, in order and None where it has
        none, rather than keyed by name: thousands of runs each spelling out
        every column's path was most of the listing. Rounded as a report's
        data is, for the same reason as there. Beside them, what any run has
        whatever its machine: how many `iterations` it took, the time spent
        solving over them all, and when it finished.
        """
        params = dict(achieved)
        if run.config is not None:
            leaves = node.flatten(run.config)
            # Only what the config has: what the run achieved is not in it
            params.update({path: leaves[path] for path in columns if path in leaves})
        return {
            "id": self._id(run.directory),
            "status": run.status.name,
            "parent": None if run.parent is None else self._id(run.parent),
            "answered_by": (
                None if run.answered_by is None else self._id(run.answered_by)
            ),
            "post": run.post,
            "mean_line": _mean_line(run),
            "iterations": len(iterations) or None,
            "elapsed": _elapsed([run, *iterations]),
            "finished": _record(run).get("finished"),
            "params": plain([params.get(path) for path in columns], SIGNIFICANT),
        }

    def file(self, relative):
        """Return the served file at `relative`, a path under the root as the
        page asks for it, or raise KeyError if it is not one.

        Only a :data:`SERVED` name in a directory the scan found a run or an
        answer in, so nothing else under the root is reachable.
        """
        directory, _, name = relative.rpartition("/")
        with self.lock:
            known = directory in self.directories
        if not known or name not in SERVED:
            raise KeyError(relative)
        return self.root / directory / name

    def files(self):
        """Return the relative path of every served file that exists."""
        with self.lock:
            directories = sorted(self.directories)
        return [
            f"{directory}/{name}" if directory else name
            for directory in directories
            for name in SERVED
            if (self.root / directory / name).is_file()
        ]

    def listing(self, live):
        """The table, as `runs.json` holds it. `live` says whether it was
        made on request, so that the page offers to scan again."""
        with self.lock:
            columns = [
                {"path": path, "fold": path in self.fold} for path in self.columns
            ]
            return {"live": live, "columns": columns, "runs": self.rows}


ACHIEVED = "result.actual."
"""The columns of what each run achieved, under their path in output.yaml."""


def _mean_line(run):
    """The type of a run's mean line, None for a config that would not read."""
    if run.config is None or run.config.mean_line is None:
        return None
    return run.config.mean_line.type


def _iterations(found):
    """The iterations of each design loop among `found`, by its directory."""
    iterations = {}
    for run in found:
        if run.parent is not None and run.directory.name.startswith("iter_"):
            iterations.setdefault(run.parent, []).append(run)
    return iterations


def _record(run):
    """What a run's answer says of its running: when, where and how long."""
    return {} if run.result is None else run.result.run


def _elapsed(parts):
    """Seconds the answers of `parts` took together, None if none says.

    Each answer once: a loop's last iteration moves its answer up to the loop
    when it settles, and a loop still going stands on its last iteration's.
    """
    answers = {
        run.answered_by: _record(run).get("elapsed")
        for run in parts
        if run.answered_by is not None
    }
    times = [seconds for seconds in answers.values() if seconds is not None]
    return sum(times) if times else None


def _achieved(run):
    """The run's `result.actual` as columns, one per number.

    Each under :data:`ACHIEVED` and its name, as output.yaml has it, with no
    grouping of its own. A quantity per row gives one column per row.
    """
    if run.result is None or not run.result.actual:
        return {}
    leaves = {}
    for name, value in run.result.actual.items():
        array = np.asarray(value, dtype=float)
        if array.ndim == 0:
            leaves[ACHIEVED + name] = float(array)
            continue
        for index in np.ndindex(array.shape):
            leaves[ACHIEVED + name + "".join(f"[{i}]" for i in index)] = float(
                array[index]
            )
    return leaves


def _owned(found):
    """Return the config leaves some run's iterators move.

    What an iterator moves is an outcome of iterating rather than a choice,
    as the warm start also tells them apart, so the page starts with these
    folded away.
    """
    owned = set()
    for run in found:
        if run.config is None or run.config.iterate is None:
            continue
        for iterator in run.config.iterate.correct:
            try:
                owned.update(iterator.paths(run.config))
            except Exception:
                # A config an iterator cannot read the knobs of says nothing
                # about which leaves are its
                continue
    return owned


class Handler(BaseHTTPRequestHandler):
    """Answers the page and its API."""

    catalogue = None
    """The :class:`Catalogue` being served, set by :func:`serve`."""

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        query = {
            key: values[0] for key, values in urllib.parse.parse_qs(url.query).items()
        }
        relative = urllib.parse.unquote(url.path).lstrip("/") or "index.html"
        try:
            if relative == LISTING:
                if query.get("rescan"):
                    self.catalogue.scan()
                self._json(self.catalogue.listing(live=True))
            elif relative in PAGE:
                self._static(relative)
            else:
                self._file(self.catalogue.file(relative))
        except KeyError:
            self._json({"error": f"nothing at {url.path}"}, 404)
        except Exception as err:
            logger.exception(f"Failed to answer {self.path}")
            self._json({"error": f"{type(err).__name__}: {err}"}, 500)

    def _file(self, path):
        """A run's file as it is on disk; the page unpacks a gzipped one."""
        if not path.is_file():
            raise KeyError(path.name)
        kind, encoding = mimetypes.guess_type(path.name)
        # Sent as the gzip file it is, as a static host sends it, not as
        # compressed JSON for the browser to unpack
        kind = "application/gzip" if encoding == "gzip" else kind or "text/plain"
        self._send(path.read_bytes(), kind)

    def _static(self, name):
        kinds = {
            ".html": "text/html",
            ".js": "text/javascript",
            ".css": "text/css",
            ".svg": "image/svg+xml",
        }
        path = STATIC / name
        self._send(path.read_bytes(), f"{kinds[path.suffix]}; charset=utf-8")

    def _json(self, value, code=200):
        body = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
        self._send(body, "application/json", code)

    def _send(self, body, kind, code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        logger.debug(format % args)


def serve(root, port=8000, host="127.0.0.1"):
    """Serve the runs under `root` on `host`:`port` until interrupted."""
    Handler.catalogue = Catalogue(root)
    server = ThreadingHTTPServer((host, port), Handler)
    logger.warning(
        f"Serving {Handler.catalogue.root} at http://{host}:{port}/\n"
        f"From another machine: ssh -L {port}:localhost:{port} <this host>, "
        f"then open http://localhost:{port}/"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def export(root, out, embed=False):
    """Write the page and the runs under `root` into `out`, for a static host.

    The page's files and `runs.json` at the top of `out`, and each run's
    :data:`SERVED` files at the same path below it as under `root`, so the
    page reads them as it reads them from :func:`serve`. Into an `out` that
    has been exported to before, a file is copied only if it changed, keeping
    its time, so a sync of `out` to the host sends only what changed; a run
    no longer under `root` is left in `out`. Returns how many run files were
    copied.

    With `embed`, `runs.json` and the runs' files go into `index.html` instead
    of beside it, and none is copied. A browser will not let a page opened
    from disk read the files next to it, so this is the one to open without a
    host; it is all read at once, so not one for many runs.
    """
    catalogue = Catalogue(root)
    out = Path(out).resolve()
    if out == catalogue.root:
        raise ValueError(f"Cannot export {catalogue.root} onto itself.")
    out.mkdir(parents=True, exist_ok=True)

    for name in PAGE:
        _copy(STATIC / name, out / name)
    listing = json.dumps(
        catalogue.listing(live=False), allow_nan=False, separators=(",", ":")
    )
    if embed:
        files = {
            name: (catalogue.root / name).read_bytes() for name in catalogue.files()
        }
        _embed(out / "index.html", {LISTING: listing.encode(), **files})
        logger.warning(
            f"Exported {catalogue.root} to {out}, with {len(files)} files in the page."
        )
        return 0
    (out / LISTING).write_text(listing)

    copied = 0
    for relative in catalogue.files():
        copied += _copy(catalogue.root / relative, out / relative)
    logger.warning(f"Exported {catalogue.root} to {out}, copying {copied} files.")
    return copied


def _embed(page, files):
    """Put `files`, ``{path: bytes}``, into the HTML file `page`, where
    ``app.js`` looks before it fetches: a block of JSON, each file gzipped,
    unless it is already, and in base 64."""
    packed = {
        path: base64.b64encode(
            data if path.endswith(".gz") else gzip.compress(data, mtime=0)
        ).decode()
        for path, data in files.items()
    }
    # Nothing in the block may read as the end of it, not even a run's name
    text = json.dumps(packed, separators=(",", ":")).replace("<", "\\u003c")
    block = f'<script type="application/json" id="embedded">{text}</script>\n'
    html = page.read_text(encoding="utf-8")
    before, script, after = html.partition('<script src="app.js">')
    assert script, "The page no longer loads app.js where data is embedded."
    # Written afresh, not through a link or a copy that kept the source's time
    page.write_text(before + block + script + after, encoding="utf-8")


def _copy(source, target):
    """Copy `source` to `target` unless it is there already; return 1 if
    copied, else 0."""
    status = source.stat()
    if target.is_file():
        there = target.stat()
        if (there.st_size, there.st_mtime_ns) == (status.st_size, status.st_mtime_ns):
            return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return 1
