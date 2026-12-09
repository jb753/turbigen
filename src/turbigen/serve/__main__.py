"""Start the prototype run browser: ``python -m turbigen.serve DIR``."""

import argparse
import logging

from turbigen.serve import serve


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
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    serve(args.directory, args.port, args.host)


if __name__ == "__main__":
    main()
