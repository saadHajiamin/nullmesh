"""CLI: `nullmesh [--scene NAME] "<pipeline>"` prints one JSON object. Exit 1 on failure."""

import argparse
import json
import sys

from .dsl import Session


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="nullmesh", description=__doc__)
    parser.add_argument("pipeline", help="pipe DSL string, or - to read it from stdin")
    parser.add_argument("--scene", help="keep the scene under this name between calls")
    args = parser.parse_args(argv)
    pipeline = sys.stdin.read() if args.pipeline == "-" else args.pipeline
    result = Session(args.scene).eval(pipeline)
    print(json.dumps(result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
