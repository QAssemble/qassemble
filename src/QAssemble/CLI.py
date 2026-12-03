"""Console entry point for launching a QAssemble calculation."""
import argparse
import sys
import traceback
import warnings

from mpi4py import MPI

from .Logger import setup_logger
from .Run import Run, load_input_file, resolve_input_file


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="qassemble",
        description="Run a QAssemble calculation from a declarative input file.",
    )
    parser.add_argument(
        "input_file", nargs="?", help="QAssemble input file to read. Defaults to qassemble.in.",
    )
    args = parser.parse_args(argv)

    comm = MPI.COMM_WORLD if MPI.Is_initialized() else None
    rank = comm.Get_rank() if comm is not None else 0
    error = None
    if rank == 0:
        logfile = "stdout.log"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                data = load_input_file(resolve_input_file(args.input_file))
            logfile = data["Control"].get("LogFile", logfile)
        except Exception:
            # Run reports input errors collectively after the logger is configured.
            pass
        try:
            logger = setup_logger(logfile=logfile)
        except Exception as exc:
            error = exc
    else:
        logger = setup_logger(enabled=False)

    if comm is not None and comm.Get_size() > 1:
        error = comm.bcast(error, root=0)
    if error is not None:
        raise error
    logger.info("Calculation Start")
    try:
        Run(input_file=args.input_file)
    except Exception:
        if comm is not None and comm.Get_size() > 1:
            print(f"MPI rank {rank} failed:", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            sys.stderr.flush()
            comm.Abort(1)
        raise
    logger.info("Calculation Finish")


if __name__ == "__main__":
    main()
