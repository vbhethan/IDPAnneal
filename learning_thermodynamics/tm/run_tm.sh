#!/bin/bash
# tm/run_tm.sh  (TRAINING only; generation is module 5)
#   ./run_tm.sh <run.yaml> [--run-id ID] [--seed N] [--submit]
# Trains the ThermoMaps diffusion model on the SPIB IB-space representations,
# using the SPIB tm_manifest.json as the explicit trajectory->salt contract.
# Writes the trained model + run_metadata.pt (the module-4 -> module-5 handoff).
set -euo pipefail
MODULE="$(cd "$(dirname "$0")/.." && pwd)"           # learning_thermodynamics/
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: $FRAMEWORK/shared/paths.sh missing"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
source "$FRAMEWORK/shared/config.sh"
: "${RUNS:?set RUNS}"; : "${MAMBA_BIN:?set MAMBA_BIN}"
export PATH="$(dirname "$MAMBA_BIN"):$PATH"
MM="$MAMBA_BIN"
ENV="$MODULE/tools/idp-env"
TMPKG="$MODULE/tm/thermodynamic-maps"
HELPER="$FRAMEWORK/conformation_pool_generation/helper.py"

RUN_YAML=""; CLI_RUN_ID=""; SUBMIT=0; CLI_SEED=""; CLI_SPIB_PREFIX=""
while [ $# -gt 0 ]; do
  case "$1" in
    --run-id) CLI_RUN_ID="$2"; shift 2 ;;
    --seed)   CLI_SEED="$2"; shift 2 ;;
    --spib-prefix) CLI_SPIB_PREFIX="$2"; shift 2 ;;
    --submit) SUBMIT=1; shift ;;
    *) if [ -z "$RUN_YAML" ]; then RUN_YAML="$1"; shift; else echo "unexpected: $1"; exit 1; fi ;;
  esac
done
[ -n "$RUN_YAML" ] || { echo "usage: run_tm.sh <run.yaml> [--run-id ID] [--seed N] [--spib-prefix PREFIX] [--submit]"; exit 1; }
RUN_YAML="$(readlink -f "$RUN_YAML")"
[ -f "$RUN_YAML" ] || { echo "ERROR: run file not found: $RUN_YAML"; exit 1; }

SPEC="$("$MM" run -p "$ENV" python "$HELPER" run-spec "$RUN_YAML")"
FASTA="$(printf '%s' "$SPEC" | cut -f1)"
CGMD="$(printf '%s' "$SPEC" | cut -f2)"
NAME="$(printf '%s' "$SPEC" | cut -f3)"
RUN_ID="$("$MM" run -p "$ENV" python "$HELPER" resolve-run-id "$RUN_YAML" "$CLI_RUN_ID")"
CFG="$RUNS/$NAME/$RUN_ID/config/tm.yaml"
[ -f "$CFG" ] || { echo "ERROR: missing $CFG (initialise this run with init_run.sh)"; exit 1; }
SPIB_DIR="$RUNS/$NAME/$RUN_ID/learning_thermodynamics/spib"
# resolve the seed first: the output dir always carries it, so runs with
# different seeds share one SPIB input and module 5 can address each model
SEED="${CLI_SEED:-$("$MM" run -p "$ENV" python -c "import yaml;print(yaml.safe_load(open('$CFG')).get('seed',42))")}"
OUT="$RUNS/$NAME/$RUN_ID/learning_thermodynamics/tm_seed${SEED}"
MANIFEST="$SPIB_DIR/tm_manifest.json"
[ -d "$SPIB_DIR" ] || { echo "ERROR: no SPIB output at $SPIB_DIR (run SPIB first)"; exit 1; }
[ -f "$MANIFEST" ] || { echo "ERROR: no tm_manifest.json at $MANIFEST (re-run SPIB prep)"; exit 1; }
PROMOTED="$SPIB_DIR/promoted.json"
[ -f "$PROMOTED" ] || { echo "ERROR: no $PROMOTED — promote a screened SPIB model first (promote_spib.sh)"; exit 1; }
PREFIX="$("$MM" run -p "$ENV" python -c "import json;print(json.load(open('$PROMOTED'))['file_prefix'] or '')")"
[ -n "$PREFIX" ] || { echo "ERROR: promoted.json has no file_prefix (re-run promote_spib.sh)"; exit 1; }
if [ -n "$CLI_SPIB_PREFIX" ] && [ "$CLI_SPIB_PREFIX" != "$PREFIX" ]; then
  echo "ERROR: --spib-prefix '$CLI_SPIB_PREFIX' disagrees with promoted.json '$PREFIX'"; exit 1
fi
mkdir -p "$OUT/models" "$OUT/outputs/training"
record_config "$CFG" "$OUT/tm.used.yaml"
record_config "$RUN_YAML" "$RUNS/$NAME/$RUN_ID/run.used.yaml"

if [ "$SUBMIT" = "1" ]; then
  # tm.sl re-invokes this script inside the job; pass the run id through but
  # NOT --submit, so the in-job call runs inline instead of submitting again.
  ( cd "$OUT" && sbatch --export=ALL,IDPANNEAL_ROOT="$FRAMEWORK" \
      "$MODULE/tm/tm.sl" "$RUN_YAML" --run-id "$RUN_ID" ${CLI_SEED:+--seed "$CLI_SEED"} )
  echo "=== TM submitted; results -> $OUT ==="
  echo "    log: $OUT/slurm.out"
  exit 0
fi
echo "=== TM training: $NAME / $RUN_ID ==="

# read YAML params
y () { "$MM" run -p "$ENV" python -c "import yaml;print(yaml.safe_load(open('$CFG')).get('$1',''))"; }
SUFFIX="$(y file_suffix)"   # file_prefix now comes from promoted.json (above)
VARIANCE="$(y fixed_prior_variance)"; TILT_MIN="$(y salt_tilt_min)"; TILT_MAX="$(y salt_tilt_max)"
PERTURB="$(y perturb_scale)"; EPOCHS="$(y epochs)"; BS="$(y train_batch_size)"
LR="$(y learning_rate)"; MD="$(y model_dim)"; NR="$(y num_resolutions)"
DT="$(y diffusion_timesteps)"; CKID="$(y checkpoint_id)"; CKINT="$(y checkpoint_interval)"
# SEED was resolved above (CLI over config) and is already baked into $OUT.
# tm.used.yaml was copied from the config, so it carried the config's seed
# rather than the one that ran.
sed -i "s/^seed: .*/seed: $SEED/" "$OUT/tm.used.yaml" 2>/dev/null || true
echo "    seed=$SEED  ->  $OUT"
STRICT=""; [ "$(y strict)" = "False" ] && STRICT="--no-strict"   # default strict=true

export PYTHONPATH="$TMPKG/src"
"$MM" run -p "$ENV" python "$TMPKG/runfile/train_tm.py" \
  --manifest "$MANIFEST" \
  --data-dir "$SPIB_DIR/SPIB" \
  --file-prefix "$PREFIX" --file-suffix "$SUFFIX" \
  --fixed-prior-variance "${VARIANCE:-1.0}" --salt-tilt-min "${TILT_MIN:--1.0}" --salt-tilt-max "${TILT_MAX:-1.0}" \
  --perturb-scale "$PERTURB" \
  --epochs "$EPOCHS" --train-batch-size "$BS" --learning-rate "$LR" \
  --model-dim "$MD" --num-resolutions "$NR" --diffusion-timesteps "$DT" \
  --seed "$SEED" --checkpoint-interval "${CKINT:-0}" \
  --model-dir "$OUT/models" --checkpoint-id "$CKID" \
  --output-dir "$OUT/outputs/training" $STRICT
echo "=== TM training done -> $OUT (model + run_metadata.pt) ==="
echo "    Generation/sampling: module 5 (generation_and_backmapping), reads run_metadata.pt"
