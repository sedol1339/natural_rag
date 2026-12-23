#!/usr/bin/env bash
# Shared build script for ya (--all) and individual engine runs.
set -euo pipefail
commit=$(git rev-parse HEAD)
shared=natural_rag/rest_api_rag
retrieval=engines/shared/components/retrieval
sandbox=natural_rag/agent_sandbox
graph_agent_tools=natural_rag/graph_agent_tools
label=org.natural-rag.build-inputs
build_dir=
trap 'if [[ -n $build_dir ]]; then rm -rf -- "$build_dir"; fi' EXIT

unset http_proxy https_proxy all_proxy no_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY
proxy_args=()
for proxy in http_proxy https_proxy all_proxy no_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY; do
    proxy_args+=(--build-arg "$proxy=")
done

build_image() {
    local image=$1 engine=$2 inputs image_id current_inputs
    shift 2
    # Keep these exclusions aligned with the Docker contexts and COPY instructions.
    inputs=$(
        git ls-tree -r "$commit" -- "$engine" "$@" |
            awk -F '\t' -v engine="$engine" -v shared="$shared" '
                index($2, engine "/analysis/") == 1 { next }
                index($2, engine "/configs/") == 1 { next }
                index($2, engine "/extensions/") == 1 { next }
                $2 == engine "/README.md" || $2 == shared "/check_health.py" { next }
                { print }
            ' |
            git hash-object --stdin
    )
    image_id=$(docker image ls --format '{{.ID}}' "$image")
    if [[ -n $image_id ]]; then
        current_inputs=$(docker image inspect --format "{{ index .Config.Labels \"$label\" }}" "$image")
        if [[ $current_inputs == "$inputs" ]]; then
            printf 'Image %s is already up to date.\n' "$image"
            return 0
        fi
    fi

    if [[ -z $build_dir ]]; then
        build_dir=$(mktemp -d)
        git archive "$commit" engines "$shared" "$sandbox" "$graph_agent_tools" | tar -xf - -C "$build_dir"
    fi
    printf 'Building image %s from %s.\n' "$image" "$commit"
    docker build "${proxy_args[@]}" --label "$label=$inputs" \
        --build-context "rest_api_rag=$build_dir/$shared" \
        --build-context "retrieval=$build_dir/$retrieval" \
        --build-context "agent_sandbox=$build_dir/$sandbox" \
        --build-context "graph_agent_tools=$build_dir/$graph_agent_tools" \
        -t "$image" "$build_dir/$engine"
}

if [[ ${1:-} == --all ]]; then
    set --
    dirs=$(git ls-tree --name-only "$commit:engines")
    while IFS= read -r name; do
        if git cat-file -e "$commit:engines/$name/Dockerfile" 2>/dev/null; then
            set -- "$@" "$name"
        fi
    done <<< "$dirs"
fi

built_sandbox=false
for name in "$@"; do
    engine="engines/$name"
    dockerfile=$(git show "$commit:$engine/Dockerfile")
    inputs=("$shared")
    if [[ $dockerfile == *--from=retrieval* ]]; then
        inputs+=("$retrieval")
    fi
    if [[ $dockerfile == *--from=graph_agent_tools* ]]; then
        inputs+=("$graph_agent_tools")
    fi
    if [[ $dockerfile == *--from=agent_sandbox* ]]; then
        if [[ $built_sandbox == false && $name != graph_agent && $dockerfile == *--from=agent_sandbox*"/agent.py"* ]]; then
            build_image natural-rag-sandbox:latest "$sandbox"
            built_sandbox=true
        fi
        inputs+=("$sandbox")
    fi
    build_image "natural-rag-${name//_/-}:latest" "$engine" "${inputs[@]}"
done
