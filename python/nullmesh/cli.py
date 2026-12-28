"""CLI: `nullmesh [--scene NAME] [--assert SPEC] [--detach] "<pipeline>"` or `--job-status ID`. Exit 1 on failure."""

import argparse
import json
import sys

from .dsl import Session
from .registry import NullMeshError


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="nullmesh", description=__doc__)
    parser.add_argument(
        "pipeline",
        nargs="?",
        help="pipe DSL string, or - to read it from stdin",
    )
    parser.add_argument("--scene", help="keep the scene under this name between calls")
    parser.add_argument(
        "--assert",
        dest="assertions",
        action="append",
        default=None,
        help="pre-export check (e.g. watertight=true, max_size_m=0.5, min_wall_mm=1.2, no_collisions=true); repeatable or comma-separated",
    )
    parser.add_argument(
        "--detach",
        action="store_true",
        help="run pipeline asynchronously in a detached worker and return job_id",
    )
    parser.add_argument(
        "--job-status",
        dest="job_status_id",
        metavar="ID",
        default=None,
        help="print JSON status for a detached job id (exit 1 if unknown)",
    )
    args = parser.parse_args(argv)

    if args.job_status_id is not None:
        from . import jobs

        try:
            status = jobs.job_status(args.job_status_id)
        except NullMeshError as e:
            print(json.dumps({"ok": False, "error": str(e)}))
            return 1
        print(json.dumps(status))
        return 0

    if args.pipeline is None:
        parser.error("pipeline is required unless --job-status is given")

    pipeline = sys.stdin.read() if args.pipeline == "-" else args.pipeline
    result = Session(args.scene).eval(
        pipeline,
        assertions=args.assertions,
        detach=args.detach,
    )
    print(json.dumps(result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
