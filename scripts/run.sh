#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo 'Usage: bash scripts/run.sh [--model qwen2.5-vl-7b] [--dataset textvqa] [--data DIR] [--limit N] [--output DIR]'
  echo 'Use --list for released configurations. Default: full TextVQA validation split (5,000 examples).'
}
fail() { echo "$*" >&2; exit 2; }

model=qwen2.5-vl-7b
dataset=textvqa
limit=0
out=outputs/qwen_textvqa
data=data/textvqa
while (( $# )); do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --list) echo 'qwen2.5-vl-7b  textvqa'; exit 0 ;;
    --model|--dataset|--data|--limit|--output)
      [[ $# -ge 2 && -n $2 && $2 != --* ]] || fail "Missing value for $1"
      case "$1" in
        --model) model=$2 ;; --dataset) dataset=$2 ;; --data) data=$2 ;;
        --limit) limit=$2 ;; --output) out=$2 ;;
      esac
      shift 2 ;;
    *) fail "Unknown option: $1 (see --help)" ;;
  esac
done

case "$model/$dataset" in
  qwen2.5-vl-7b/textvqa) runner=run_textvqa.py; scorer=evaluate.py; full_size=5000 ;;
  *) fail "Unsupported configuration: $model / $dataset. See --list." ;;
esac
[[ $limit =~ ^(0|[1-9][0-9]{0,3})$ ]] && (( limit <= full_size )) || fail "Use --limit 0 through $full_size."
cd "$(dirname -- "$0")/.."
[[ -f "$data/data.json" && -d "$data/images" ]] || fail "Prepare $data as described in README.md."
[[ ! -e "$out" ]] || fail "Output already exists: $out. Choose a new directory."

python_bin="${PYTHON:-python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
expected=$full_size
if (( limit > 0 )); then expected=$limit; fi
"$python_bin" "$runner" --data "$data" --limit "$limit" --output "$out/predictions.json"
"$python_bin" "$scorer" "$out/predictions.json" "$out/scores.json" --expected "$expected"
