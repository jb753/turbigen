"""The `turbigen` command: parse the arguments and run the verb they name.

Everything a verb does lives in :mod:`turbigen._cli`; this is only the entry
point, with the banner, the error handling and the timing that frame every run.
"""

import datetime
import sys
from timeit import default_timer as timer

import turbigen
from turbigen import _cli


def _format_elapsed(seconds):
    """Human-readable elapsed time, in whichever unit reads best."""
    if seconds < 60.0:
        return f"{seconds:.1f} s"
    return f"{seconds / 60.0:.2f} min"


def main(argv=None):
    """Parse arguments and run the requested command."""
    args = _cli._make_parser().parse_args(argv)
    _cli.setup_logging(args.verbose)
    logger = _cli.logger

    # The banner says which code ran and when, so that a log file kept beside a
    # set of results still identifies them long after the run.
    started = datetime.datetime.now().replace(microsecond=0).isoformat()
    _cli._banner[:] = [
        f"*** TURBIGEN v{turbigen.__version__} ***",
        f"Starting at {started}",
    ]
    for line in _cli._banner:
        logger.info(line)
    start_tic = timer()

    try:
        return args.func(args)
    except Exception:
        # Always log the traceback. User input errors and genuine bugs both
        # arrive as ValueError, so there is no safe way to show only a summary
        # for the first kind.
        logger.exception("Error encountered, quitting...")
        return 1
    finally:
        # In a finally block so that a run which fell over still reports how
        # long it took to get there, and where it left what it had written.
        logger.info(f"Total time: {_format_elapsed(timer() - start_tic)}")
        if out_dir := getattr(args, "out_dir", None):
            logger.info(f"Output directory was: {out_dir}")


if __name__ == "__main__":
    sys.exit(main())
