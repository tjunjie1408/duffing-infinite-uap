#!/usr/bin/env bash
set -euo pipefail

revision=6659b050b8d03e1fdf25c3baa529bbf8566de296
checkpoint=models/duffing_w64_d2.pt
sha256=71f793b08c7eecee23f8702e6a2d58f86233e4c0154b2dcf6fda97a2a49fda40
destination=data/upstream

verify_checkpoint() {
    printf '%s  %s\n' "$sha256" "$1/$checkpoint" | sha256sum --check --strict
}

if [[ -e "$destination" ]]; then
    verify_checkpoint "$destination"
    exit
fi

mkdir -p data
staging=$(mktemp -d data/.upstream.XXXXXX)
trap 'rm -rf -- "$staging"' EXIT
mkdir "$staging/tree"
curl --fail --location --silent --show-error --retry 3 \
    "https://codeload.github.com/Asagodi/uap-infinite-time-code/tar.gz/$revision" \
    --output "$staging/upstream.tar.gz"
tar -xzf "$staging/upstream.tar.gz" --strip-components=1 -C "$staging/tree"
verify_checkpoint "$staging/tree"
mv -T -- "$staging/tree" "$destination"
