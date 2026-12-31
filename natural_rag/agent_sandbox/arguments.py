"""CLI options for sandboxed tool sessions and model calls."""

from natural_rag.agent_sandbox.tools import tool_names


def add_agent_arguments(parser):
    parser.add_argument("--tools", type=tool_names, required=True)
    parser.add_argument("--require-first-tool", action="store_true")
    parser.add_argument("--keep-final-tool-schemas", action="store_true",
                        help="Include tool schemas with tool_choice=none on a forced final step")
    parser.add_argument("--openai-base-url", default="https://api.openai.com/v1")
    parser.add_argument("--llm-model", default="gpt-4o-mini")
    parser.add_argument("--max-completion-tokens", type=int, help="Token limit per answer-model completion")
    parser.add_argument("--sandbox-socket", default="/read-ipc/agent.sock")
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--min-calls", type=int, default=0, help="Minimum tool calls before answering")
    parser.add_argument("--max-calls", type=int, default=24)
    parser.add_argument("--model-timeout", type=int, default=120)


def validate_agent_arguments(parser, args):
    if args.max_steps < 2 or args.max_calls < 1 or args.model_timeout < 1:
        parser.error("expected max-steps >= 2 and positive limits")
    if not 0 <= args.min_calls <= args.max_calls:
        parser.error("expected 0 <= --min-calls <= --max-calls")
    if args.max_completion_tokens is not None and args.max_completion_tokens < 1:
        parser.error("--max-completion-tokens must be positive")
