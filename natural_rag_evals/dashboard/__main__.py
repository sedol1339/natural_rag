import argparse
from pathlib import Path

from natural_rag_evals.dashboard.discovery import discover
from natural_rag_evals.dashboard.export import build
from natural_rag_evals.dashboard.server import create_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or serve a Natural RAG dashboard snapshot.")
    parser.add_argument("command", nargs="?", choices=("build", "serve"), default="serve")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", type=Path, help="Output directory (default: build/dashboard/<dataset>)")
    parser.add_argument("--port", type=int, default=8051, help="Local server port (default: 8051)")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("port must be between 0 and 65535")
    out = args.out or Path("build/dashboard") / args.dataset
    try:
        results = discover(args.dataset)
        build(results, out)
        print(f"Built {out} ({len(results.runs)} pipelines, {len(results.question_indices)} questions)")
        print("Review answers, prompts, metadata and logs before publishing.")
        if args.command == "serve":
            with create_server(out, args.port) as server:
                print(f"Serving http://127.0.0.1:{server.server_port}/", flush=True)
                server.serve_forever()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
