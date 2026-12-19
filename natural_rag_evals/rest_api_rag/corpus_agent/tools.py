"""Tool schemas and the corresponding commands inside the sandbox."""

def valid_path(path):
    return (isinstance(path, str) and not any(c in path for c in "\x00\r\n")
            and all(part not in ("", ".", "..") for part in path.split("/")))


TOOLS = {
    "bash": ("Run Bash in /corpus. Use rg, grep, sed, awk, jq and pipelines. "
             "In writable directories create or edit files with cat <<'EOF' > file, "
             "tee -a, sed -i or python3.", {"command": str}),
    "python": ("Run Python 3 code in /corpus.", {"code": str}),
    "grep": ("Search docs/ and catalog.jsonl for a case-insensitive ripgrep regex. "
             "Returns filename, line number and text.", {"pattern": str}),
    "list_files": ("List document paths.", {}),
    "read_file": ("Read inclusive 1-based lines of catalog.jsonl or a path under docs/.",
                  {"path": str, "start": int, "end": int}),
}


def tool_names(value):
    names = value.split(",")
    if len(set(names)) != len(names) or not set(names) <= TOOLS.keys():
        raise ValueError(f"expected unique tools from {', '.join(TOOLS)}")
    return names


def schema(name):
    description, fields = TOOLS[name]
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {
            "type": "object", "additionalProperties": False, "required": list(fields),
            "properties": {k: {"type": "string" if t is str else "integer"} for k, t in fields.items()},
        },
    }}


def command(name, args, allowed):
    if name not in allowed:
        raise ValueError("tool is disabled")
    fields = TOOLS[name][1]
    if (not isinstance(args, dict) or args.keys() != fields.keys()
            or any(type(args[k]) is not t for k, t in fields.items())):
        raise ValueError("invalid tool arguments")
    if name == "bash":
        return ["bash", "-o", "pipefail", "-c", args["command"]]
    if name == "python":
        return ["python", "-c", args["code"]]
    if name == "grep":
        return ["rg", "--hidden", "--no-ignore", "--sort", "path", "-inH", "--", args["pattern"], "catalog.jsonl", "docs"]
    if name == "list_files":
        return ["rg", "--hidden", "--no-ignore", "--files", "--sort", "path", "docs"]
    if args["path"] != "catalog.jsonl" and not (args["path"].startswith("docs/") and valid_path(args["path"])):
        raise ValueError("invalid corpus path")
    start, end = args["start"], args["end"]
    if not 1 <= start <= end <= 2**31 - 1:
        raise ValueError("invalid line range")
    return ["sed", "-n", f"{start},{end}p;{end}q", args["path"]]
