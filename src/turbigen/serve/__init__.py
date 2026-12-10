"""A prototype browser for the runs under a directory.

Serves one page that lists the runs :func:`turbigen.runs.find` finds, opens
one, and overlays the isentropic Mach number of several, drawn in the browser
from the data each run's report saved to ``post.npz``. Reached as a Jupyter
server is: started on the machine the runs are on and forwarded to a laptop
over ssh.

A prototype, to find out what browsing runs should look like, so it is the
standard library's HTTP server, no tests and no CLI verb yet.
"""

import dataclasses
import json
import logging
import math
import mimetypes
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from turbigen import node, runs
from turbigen.plotdata import PlotData

logger = logging.getLogger("turbigen.serve")

STATIC = Path(__file__).parent / "static"
"""The page and its script."""

FILES = ("post.pdf", "log_turbigen.txt", "input.yaml", "output.yaml")
"""What `/api/file` will hand out of a run's directory, and nothing else."""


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

        inputs = runs.varying(found)
        achieved = {self._id(run.directory): _achieved(run) for run in found}
        outputs = sorted({path for leaves in achieved.values() for path in leaves})
        # Folded to start with: what an iterator moves, an outcome rather than
        # a choice
        fold = _owned(found)
        by_id = {self._id(run.directory): run for run in found}

        with self.lock:
            self.by_id = by_id
            # What each run achieved first, then the inputs it differs in
            self.columns = outputs + list(inputs)
            self.fold = fold
            self.rows = [
                self._row(run, inputs, achieved[self._id(run.directory)])
                for run in found
            ]

        logger.warning(
            f"Found {len(found)} runs under {self.root} in {elapsed:.1f} s; "
            f"{counter.count} would not read."
        )

    def _id(self, directory):
        """The id of a run: its directory relative to the root."""
        relative = Path(directory).relative_to(self.root).as_posix()
        return "" if relative == "." else relative

    def _row(self, run, columns, achieved):
        """One run as the table shows it."""
        params = dict(achieved)
        if run.config is not None:
            leaves = node.flatten(run.config)
            params.update({path: leaves.get(path) for path in columns})
        return {
            "id": self._id(run.directory),
            "status": run.status.name,
            "parent": None if run.parent is None else self._id(run.parent),
            "answered_by": (
                None if run.answered_by is None else self._id(run.answered_by)
            ),
            "post": run.post,
            "params": _plain(params),
        }

    def run(self, run_id):
        """The run with id `run_id`, or raise KeyError."""
        with self.lock:
            return self.by_id[run_id]

    def listing(self):
        with self.lock:
            columns = [
                {"path": path, "fold": path in self.fold} for path in self.columns
            ]
            return {"columns": columns, "runs": self.rows}


ACHIEVED = "result.actual."
"""The columns of what each run achieved, under their path in output.yaml."""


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


def _type(processor):
    """The name the page asks for `processor`'s plot by.

    A post-processor's own `type`; a chain plot has none, so its class name
    without "Plot", as `iteration` for :class:`~turbigen.post.IterationPlot`.
    """
    return getattr(processor, "type", None) or type(
        processor
    ).__name__.lower().removesuffix("plot")


REPORTS_KEPT = 256
"""How many runs' encoded reports :func:`_report_json` keeps."""

_reports = {}
_reports_lock = threading.Lock()


def _report_json(run):
    """Every plot `run`'s report saved, encoded as JSON, ``{type: {key,
    settings, data}}``, the first entry of each type.

    Read from the directory holding the answer, which for an iterate root
    still going is its last answered iteration. All at once, so a page costs
    one read of `post.npz` rather than one per plot. Kept, encoded, until the file changes, so going back to a run
    reads nothing; the oldest go first once :data:`REPORTS_KEPT` are kept.
    """
    from turbigen import post

    path = (run.answered_by or run.directory) / post.POST_DATA_NAME
    try:
        status = path.stat()
    except FileNotFoundError:
        return b"{}"
    stamp = (status.st_mtime_ns, status.st_size)

    with _reports_lock:
        kept = _reports.get(path)
    if kept is not None and kept[0] == stamp:
        return kept[1]

    report = {}
    for key, (processor, data) in post.read_report_data(path).items():
        report.setdefault(
            _type(processor),
            # The settings too: some change how the data is drawn, as the
            # annulus plot's show_blades or the camber plot's normalised
            {
                "key": key,
                "settings": _plain(
                    processor.to_dict() if hasattr(processor, "to_dict") else {}
                ),
                "data": _plain(data),
            },
        )
    encoded = json.dumps(report, allow_nan=False).encode()

    with _reports_lock:
        _reports.pop(path, None)
        _reports[path] = (stamp, encoded)
        while len(_reports) > REPORTS_KEPT:
            del _reports[next(iter(_reports))]
    return encoded


def _plain(value):
    """Return `value` as something `json` writes, NaN and infinity as None."""
    if isinstance(value, PlotData):
        return {
            field.name: _plain(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    return str(value)


class Handler(BaseHTTPRequestHandler):
    """Answers the page and its API."""

    catalogue = None
    """The :class:`Catalogue` being served, set by :func:`serve`."""

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        query = {
            key: values[0] for key, values in urllib.parse.parse_qs(url.query).items()
        }
        routes = {
            "/api/runs": self._runs,
            "/api/report": self._report,
            "/api/file": self._file,
        }
        try:
            if url.path in routes:
                routes[url.path](query)
            elif url.path in ("/", "/index.html"):
                self._static("index.html")
            elif url.path in ("/app.js", "/turbigen-logo.svg"):
                self._static(url.path[1:])
            else:
                self._json({"error": f"nothing at {url.path}"}, 404)
        except KeyError as err:
            self._json({"error": f"not found: {err}"}, 404)
        except Exception as err:
            logger.exception(f"Failed to answer {self.path}")
            self._json({"error": f"{type(err).__name__}: {err}"}, 500)

    def _runs(self, query):
        if query.get("rescan"):
            self.catalogue.scan()
        self._json(self.catalogue.listing())

    def _report(self, query):
        run = self.catalogue.run(query["run"])
        self._send(_report_json(run), "application/json")

    def _file(self, query):
        run = self.catalogue.run(query["run"])
        name = query["name"]
        if name not in FILES:
            raise KeyError(name)
        directory = run.answered_by or run.directory
        path = directory / name
        if not path.is_file():
            path = run.directory / name
        self._send(path.read_bytes(), mimetypes.guess_type(name)[0] or "text/plain")

    def _static(self, name):
        kinds = {
            ".html": "text/html",
            ".js": "text/javascript",
            ".svg": "image/svg+xml",
        }
        path = STATIC / name
        self._send(path.read_bytes(), f"{kinds[path.suffix]}; charset=utf-8")

    def _json(self, value, code=200):
        body = json.dumps(value, allow_nan=False).encode()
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
