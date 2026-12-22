"""Dispatch to the requested shared HTTP adapter."""
import argparse


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--adapter", choices=("agent", "dense", "bm25", "longcontext"), required=True)
    options, rest = parser.parse_known_args()
    if options.adapter == "agent":
        from components.agent import main as serve
    elif options.adapter == "dense":
        from components.dense import main as serve
    elif options.adapter == "longcontext":
        from components.longcontext import main as serve
    else:
        from components.bm25 import main as serve
    serve(rest)


if __name__ == "__main__":
    main()
