"""Convert the post data reports saved as `post.npz` to `post.json.gz`.

    uv run python bin/convert_post_npz.py [DIR ...] [--remove] [--force]

Finds every `post.npz` under each DIR, the current directory by default, reads
it as the format 1 npz reader did, and writes what it holds beside it as
`post.json.gz`, with the same stamp, the same plots and the same data, rounded
as a report now rounds it. Nothing is designed, meshed or drawn, so a run
whose config no longer designs the machine it solved keeps its flow plots.

Two changes of layout are carried across: an annulus line was ``(x, r)``
pairs and is now its coordinates apart, and nothing else changed shape. The
section curves keep the 501 points they were drawn with; a report run again
saves 201.

A directory that already has a `post.json.gz` is left alone, being newer than
any `post.npz` beside it, unless `--force`. `--remove` deletes each `post.npz`
once its conversion is written.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

from turbigen import post
from turbigen.post import _data, _report
from turbigen.post._plotdata import _is_data, _member

OLD_NAME = "post.npz"
"""What the reports were saved as."""

OLD_FORMAT = 1
"""The one npz format there was."""


def unflatten(cls, arrays, prefix):
    """Return the `cls` the npz writer flattened into `arrays` at `prefix`.

    One array per leaf, under its path of field names and tuple indices, with
    a tuple's length under its own key. A :class:`~turbigen.post._data.Polyline` was
    one ``(x, r)`` array, `xr`, and the annulus walls bare ``(x, r)`` arrays.
    """
    if cls is _data.Polyline and f"{prefix}xr" in arrays:
        return _data.Polyline.of(arrays[f"{prefix}xr"])
    fields = {}
    for name, annotation in cls._hints.items():
        key = f"{prefix}{name}"
        member = _member(annotation)
        if member is not None:
            fields[name] = tuple(
                unflatten(member, arrays, f"{key}/{i}/")
                for i in range(int(arrays[key]))
            )
        elif annotation is _data.Polyline and key in arrays:
            fields[name] = _data.Polyline.of(arrays[key])
        elif _is_data(annotation):
            fields[name] = unflatten(annotation, arrays, f"{key}/")
        elif annotation is np.ndarray:
            fields[name] = arrays[key]
        else:
            fields[name] = arrays[key][()]
    return cls(**fields)


def read(path):
    """Return ``(stamp, entries)`` of the npz report at `path`, entries
    ``{key: (processor, data)}`` in the order it was drawn."""
    with np.load(path) as stored:
        arrays = {key: stored[key] for key in stored.files}

    found = int(arrays["format"]) if "format" in arrays else None
    if found != OLD_FORMAT:
        raise ValueError(f"npz format {found}, not {OLD_FORMAT}")

    chains = {type(chain).__name__: chain for chain in post.STANDARD_CHAIN}
    entries = {}
    for name in arrays:
        if not name.endswith("/processor"):
            continue
        key = name.removesuffix("/processor")
        spec = str(arrays[name][()])
        if key.startswith("chain@"):
            processor = chains[spec]
        else:
            processor = post.Post.from_dict(json.loads(spec))
        entries[key] = (
            processor,
            unflatten(processor.data_class, arrays, f"{key}/data/"),
        )
    return str(arrays["design_stamp"]), entries


def convert(path, force):
    """Write `path`'s conversion beside it; return what happened."""
    target = path.with_name(_report.POST_DATA_NAME)
    if target.exists() and not force:
        return "skipped"
    stamp, entries = read(path)
    _report._save_report_data(target, entries, stamp)
    # Read back as a report is, so a conversion that will not read is caught here
    _report.read_report_data(target)
    return "converted"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dirs", nargs="*", type=Path, default=[Path(".")])
    parser.add_argument(
        "--remove", action="store_true", help="delete each post.npz converted"
    )
    parser.add_argument(
        "--force", action="store_true", help="replace a post.json.gz already there"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    # A report's own reader logs nothing worth seeing a few hundred times
    logging.getLogger("turbigen").setLevel(logging.ERROR)

    paths = sorted({path for root in args.dirs for path in root.rglob(OLD_NAME)})
    counts = {"converted": 0, "skipped": 0, "failed": 0}
    before = after = 0
    for path in paths:
        try:
            outcome = convert(path, args.force)
        except Exception as err:
            outcome = "failed"
            print(f"{path}: {type(err).__name__}: {err}", file=sys.stderr)
        counts[outcome] += 1
        if outcome == "converted":
            before += path.stat().st_size
            after += path.with_name(_report.POST_DATA_NAME).stat().st_size
            if args.remove:
                path.unlink()

    print(", ".join(f"{n} {what}" for what, n in counts.items()))
    if counts["converted"]:
        print(
            f"{before / 1e3:.0f} kB of post.npz became {after / 1e3:.0f} kB of "
            "post.json.gz"
        )
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
