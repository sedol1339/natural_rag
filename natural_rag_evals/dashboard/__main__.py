import argparse
from pathlib import Path

from natural_rag_evals.dashboard.server import create_server, create_unix_server


def main() -> None:
    parser = argparse.ArgumentParser(description="View Natural RAG results directly from generated/.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--host", default="127.0.0.1",
        help="IPv4 bind address (default: 127.0.0.1). 0.0.0.0 exposes results and logs without authentication.",
    )
    parser.add_argument("--bl-analysis", action=argparse.BooleanOptionalAction, default=True,
                        help="Link BL question numbers to saved analysis sessions (default: enabled).")
    endpoint = parser.add_mutually_exclusive_group()
    endpoint.add_argument("--port", type=int, default=8051, help="Server port (default: 8051)")
    endpoint.add_argument("--unix-socket", type=Path, help="Serve on a Unix socket managed by the runner.")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("port must be between 0 and 65535")
    try:
        if args.unix_socket:
            server = create_unix_server(args.dataset, args.unix_socket, bl_analysis=args.bl_analysis)
            address = args.unix_socket
        else:
            server = create_server(args.dataset, args.port, host=args.host, bl_analysis=args.bl_analysis)
            address = f"http://{args.host}:{server.server_port}/"
        with server:
            print(f"Serving {args.dataset} at {address}", flush=True)
            server.serve_forever()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
