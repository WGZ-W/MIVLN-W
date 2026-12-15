#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if (( $# != 1 )); then
  printf 'Usage: bash scripts/validate_qwen_relatedness.sh FRESH_OUTPUT_DIR\n' >&2
  exit 2
fi

output=$1
[[ ! -e "$output" && ! -L "$output" ]] || { printf 'Choose a fresh output directory.\n' >&2; exit 2; }
client=("${RELATEDNESS_PYTHON:-python}" -B -m scripts.annotate_relatedness)
base_url=${RELATEDNESS_BASE_URL:-http://127.0.0.1:8017/v1}
model=${RELATEDNESS_MODEL:-qwen3.5-9b}

# All modes use the exact same pair roster. The gold labels are opened only
# by the final scoring command.
"${client[@]}" prepare --output-dir "$output/inputs"
"${client[@]}" predict --input-dir "$output/inputs" --output-dir "$output/predictions" \
  --base-url "$base_url" --model "$model" --mode both
"${client[@]}" score --input-dir "$output/inputs" --predictions-dir "$output/predictions" \
  --output-dir "$output/score"
printf 'Review %s/score/summary.json and comparison.jsonl\n' "$output"
