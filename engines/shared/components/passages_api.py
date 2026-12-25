"""Request and response formats shared by the Dense and BM25 adapters."""

from time import perf_counter

from natural_rag.rest_api_rag.protocol import validate_agent_description, validate_documents
from natural_rag.rest_api_rag.server import require_question


def index_inputs(request):
    if request.get("params") != {}:
        raise ValueError("index params must be an empty object")
    description = validate_agent_description(request.get("agent_description"))
    return validate_documents(request.get("documents")), description


def answer_params(params, default_top_k):
    if not isinstance(params, dict) or params.keys() - {"top_k", "debug"}:
        raise ValueError("answer params must be an object with optional top_k and debug")
    top_k, debug = params.get("top_k", default_top_k), params.get("debug", False)
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if type(debug) is not bool:
        raise ValueError("debug must be a boolean")
    return top_k, debug


def passage_question(request, manifest, mismatch):
    return require_question(request, manifest, mismatch=mismatch,
                            invalid="question must be a non-empty string")


def passage_response(answer, matches, debug, started):
    result = {"answer": answer, "extra": {"context": matches}}
    if debug:
        result["extra"]["debug"] = {"answer_seconds": perf_counter() - started}
    return result
