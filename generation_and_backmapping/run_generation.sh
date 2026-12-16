#!/bin/bash
# generation_and_backmapping/run_generation.sh
#   ./run_generation.sh <run.yaml> --run-id ID [--seeds "0 42"] [--submit]
# TM sampling only: one samples_seed<seed>/ per seed from that seed's trained
# model. GPU work; --submit runs it as a SLURM job (generation.sl). Build the
# reference with run_reference.sh and backmap with run_backmap.sh.
set -euo pipefail
MODULE="$(cd "$(dirname "$0")" && pwd)"            # generation_and_backmapping/
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: $FRAMEWORK/shared/paths.sh missing"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
source "$FRAMEWORK/shared/config.sh"
: "${RUNS:?set RUNS}"; : "${MAMBA_BIN:?set MAMBA_BIN}"
export PATH="$(dirname "$MAMBA_BIN"):$PATH"
MM="$MAMBA_BIN"
LT="$FRAMEWORK/learning_thermodynamics"
ENV="$LT/tools/idp-env"
TMPKG="$LT/tm/thermodynamic-maps"
HELPER="$FRAMEWORK/conformation_pool_generation/helper.py"

RUN_YAML=""; CLI_RUN_ID=""; CLI_SEEDS=""; SUBMIT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --run-id) CLI_RUN_ID="$2"; shift 2 ;;
    --seeds)  CLI_SEEDS="$(echo "$2" | tr ',' ' ')"; shift 2 ;;
    --submit) SUBMIT=1; shift ;;
    *) if [ -z "$RUN_YAML" ]; then RUN_YAML="$1"; shift; else echo "unexpected: $1"; exit 1; fi ;;
  esac
done
[ -n "$RUN_YAML" ] || { echo "usage: run_generation.sh <run.yaml> --run-id ID [--seeds \"0 42\"] [--submit]"; exit 1; }
RUN_YAML="$(readlink -f "$RUN_YAML")"
[ -f "$RUN_YAML" ] || { echo "ERROR: run file not found: $RUN_YAML"; exit 1; }

SPEC="$("$MM" run -p "$ENV" python "$HELPER" run-spec "$RUN_YAML")"
NAME="$(printf '%s' "$SPEC" | cut -f3)"
RUN_ID="$("$MM" run -p "$ENV" python "$HELPER" resolve-run-id "$RUN_YAML" "$CLI_RUN_ID")"
CFG="$RUNS/$NAME/$RUN_ID/config/generation.yaml"
[ -f "$CFG" ] || { echo "ERROR: missing $CFG (initialise this run with init_run.sh)"; exit 1; }
BASE="$RUNS/$NAME/$RUN_ID"
OUT="$BASE/generation_and_backmapping"
mkdir -p "$OUT"
record_config "$CFG" "$OUT/generation.used.yaml"
record_config "$RUN_YAML" "$BASE/run.used.yaml"

if [ "$SUBMIT" = "1" ]; then
  SA=( "$RUN_YAML" --run-id "$RUN_ID" ); [ -n "$CLI_SEEDS" ] && SA+=( --seeds "$CLI_SEEDS" )
  ( cd "$OUT" && sbatch --export=ALL,IDPANNEAL_ROOT="$FRAMEWORK" "$MODULE/generation.sl" "${SA[@]}" )
  echo "=== sampling submitted -> $OUT ==="
  exit 0
fi
echo "=== TM sampling: $NAME / $RUN_ID ==="

y () { "$MM" run -p "$ENV" python -c "import yaml;v=yaml.safe_load(open('$CFG')).get('$1','');print(v if not isinstance(v,list) else ' '.join(map(str,v)))"; }
SEEDS="$(y seeds)"; [ -n "$SEEDS" ] || SEEDS=42
[ -n "$CLI_SEEDS" ] && SEEDS="$CLI_SEEDS"
echo "    seeds: $SEEDS"
NSAMP="$(y num_samples)"; SBS="$(y sample_batch_size)"; CS="$(y control_strength)"
SALTS="$(y sample_salts)"
SALT_ARGS=()
if [ -n "$SALTS" ]; then
  read -r -a SALT_ARGS <<< "$SALTS"
  SALT_ARGS=( --sample-salts "${SALT_ARGS[@]}" )
elif [ -n "$(y sample_temperatures)" ]; then
  echo "Replace sample_temperatures with sample_salts (mM) in generation.yaml"; exit 1
fi
export PYTHONPATH="$TMPKG/src"
export TM_PKG_DIR="$TMPKG"
for SEED in $SEEDS; do
  echo "--- seed $SEED ---"
  TM_DIR="$BASE/learning_thermodynamics/tm_seed${SEED}"
  [ -d "$TM_DIR" ] || { echo "ERROR: no trained model at $TM_DIR (run TM with --seed $SEED)"; exit 1; }
  SAMP="$OUT/samples_seed${SEED}"
  "$MM" run -p "$ENV" python "$MODULE/sample_tm.py" \
    --metadata "$TM_DIR/outputs/training/run_metadata.pt" \
    --model-dir "$TM_DIR/models" \
    "${SALT_ARGS[@]}" \
    --num-samples "$NSAMP" --sample-batch-size "$SBS" --control-strength "$CS" \
    --output-dir "$SAMP"
done
echo "=== sampling done -> $OUT/samples_seed<seed>/ ==="
echo "    backmap with:  $MODULE/run_backmap.sh $RUN_YAML --run-id $RUN_ID --seeds \"$SEEDS\""
