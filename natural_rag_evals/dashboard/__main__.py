import argparse

from natural_rag_evals.dashboard.server import create_server


def main() -> None:
    parser = argparse.ArgumentParser(description="View Natural RAG results directly from generated/.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--host", default="127.0.0.1",
        help="IPv4 bind address (default: 127.0.0.1). 0.0.0.0 exposes results and logs without authentication.",
    )
    parser.add_argument("--port", type=int, default=8051, help="Server port (default: 8051)")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("port must be between 0 and 65535")
    try:
        with create_server(args.dataset, args.port, host=args.host) as server:
            print(f"Serving {args.dataset} at http://{args.host}:{server.server_port}/", flush=True)
            server.serve_forever()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
