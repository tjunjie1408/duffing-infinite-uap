#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
cd -- "$(dirname -- "$(dirname -- "$PWD")")"
exec python claims/duffing_fig4/src/evaluate_duffing.py "$@"
