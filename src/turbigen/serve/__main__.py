"""Browse the runs under a directory: ``python -m turbigen.serve DIR``.

Or copy them, with the page, into a directory a static web host serves:
``python -m turbigen.serve DIR --export OUT``.
"""

import argparse
import logging

from turbigen.serve import export, serve


def main():
    parser = argparse.ArgumentParser(
        prog="python -m turbigen.serve",
        description="Browse the runs under a directory in a web browser.",
    )
    parser.add_argument("directory", nargs="?", default=".", help="where to look")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="address to bind; the default is reached through an ssh tunnel",
    )
    parser.add_argument(
        "--export",
        metavar="OUT",
        help="write the page and each run's report, output.yaml and log into "
        "OUT, laid out as under DIR, for a static web host, then exit; "
        "exporting again copies only what changed",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    if args.export:
        export(args.directory, args.export)
    else:
        serve(args.directory, args.port, args.host)


if __name__ == "__main__":
    main()
