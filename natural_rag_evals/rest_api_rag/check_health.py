"""Check engine health and verify the parameters of an existing index."""

import argparse
import json

from natural_rag_evals.rest_api_rag.client import EngineAPIError, EngineClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Engine base URL")
    parser.add_argument("index_params", help="Expected index parameters as JSON")
    parser.add_argument("--require-ready", action="store_true", help="Require a completed index")
    args = parser.parse_args()

    try:
        health = EngineClient(args.url).health()
        if args.require_ready and health["state"] != "ready":
            raise ValueError("Индекс не готов. Сначала завершите индексацию.")
        if health["state"] == "ready" and health["params"] != json.loads(args.index_params):
            raise ValueError(f"параметры готового индекса отличаются от ожидаемых: {health['params']}")
    except (EngineAPIError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
