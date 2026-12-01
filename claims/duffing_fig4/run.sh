#!/usr/bin/env bash
set -euo pipefail

exec python claims/duffing_fig4/src/evaluate_duffing.py "$@"
