#!/usr/bin/env bash
# Run a command holding an exclusive machine-wide lock for model loads / GPU benchmarks.
# 24 GB RAM fits only one 12.7 GB model instance at a time. Usage: tools/gpu-lock.sh <cmd> [args...]
L=/tmp/qwen4-gpu.lock
until mkdir "$L" 2>/dev/null; do sleep 5; done
echo "$$ $(date) $*" > "$L/owner"
trap 'rm -rf "$L"' EXIT INT TERM
"$@"
