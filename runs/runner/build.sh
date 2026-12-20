#!/usr/bin/env bash
# Те же метки и входы сборки, что у ya. Собираем только нужные движки.
set -euo pipefail
commit=$(git rev-parse HEAD)
shared=natural_rag_evals/rest_api_rag
label=org.natural-rag.build-inputs
build_dir=
trap 'if [[ -n $build_dir ]]; then rm -rf -- "$build_dir"; fi' EXIT

unset http_proxy https_proxy all_proxy no_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY
proxy_args=()
for proxy in http_proxy https_proxy all_proxy no_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY; do
    proxy_args+=(--build-arg "$proxy=")
done

for name in "$@"; do
    engine="engines/$name"
    if ! git cat-file -e "$commit:$engine/Dockerfile" 2>/dev/null; then
        echo "Нет $engine/Dockerfile" >&2
        exit 1
    fi

    image="natural-rag-${name//_/-}:latest"
    # Keep these exclusions aligned with the Docker contexts and COPY instructions.
    inputs=$(
        git ls-tree -r "$commit" -- "$engine" "$shared" |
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
            printf 'Образ %s уже актуален.\n' "$image"
            continue
        fi
    fi

    if [[ -z $build_dir ]]; then
        build_dir=$(mktemp -d)
        git archive "$commit" engines "$shared" | tar -xf - -C "$build_dir"
    fi
    printf 'Собираю образ %s из %s.\n' "$image" "$commit"
    docker build "${proxy_args[@]}" --label "$label=$inputs" \
        --build-context "rest_api_rag=$build_dir/$shared" \
        -t "$image" "$build_dir/$engine"
done
