#!/bin/bash
# spib/promote_spib.sh <run.yaml> --run-id ID (--from screening_dt/dt_<N> | --in-place) [--prefix SUBSTR]
#   Record the chosen SPIB model as the run's promoted model (writes promoted.json
#   and stamps tm_manifest.json), so module 5 and TM read it.
#     --from DIR    promote the model trained in that screening sub-dir (copies it to spib/SPIB)
#     --in-place    adopt the model already in spib/SPIB (legacy runs; no copy)
#     --prefix S    pick one model when SPIB/ holds several (S is a unique substring,
#                   e.g. 't=10' or 'b=0.0001'); only needed if ambiguous
set -euo pipefail
MODULE="$(cd "$(dirname "$0")/.." && pwd)"            # learning_thermodynamics/
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: $FRAMEWORK/shared/paths.sh missing"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
: "${RUNS:?set RUNS}"; : "${MAMBA_BIN:?set MAMBA_BIN}"
MM="$MAMBA_BIN"; ENV="$MODULE/tools/idp-env"
HELPER="$FRAMEWORK/conformation_pool_generation/helper.py"

RUN_YAML=""; CLI_RUN_ID=""; FROM=""; INPLACE=0; WANT_PREFIX=""
while [ $# -gt 0 ]; do
  case "$1" in
    --run-id)   CLI_RUN_ID="$2"; shift 2 ;;
    --from)     FROM="$2"; shift 2 ;;
    --in-place) INPLACE=1; shift ;;
    --prefix)   WANT_PREFIX="$2"; shift 2 ;;
    *) if [ -z "$RUN_YAML" ]; then RUN_YAML="$1"; shift; else echo "unexpected: $1"; exit 1; fi ;;
  esac
done
[ -n "$RUN_YAML" ] || { echo "usage: promote_spib.sh <run.yaml> --run-id ID (--from screening_dt/dt_<N> | --in-place) [--prefix SUBSTR]"; exit 1; }
if [ -n "$FROM" ] && [ "$INPLACE" = "1" ]; then echo "ERROR: use either --from or --in-place, not both"; exit 1; fi
if [ -z "$FROM" ] && [ "$INPLACE" != "1" ]; then echo "ERROR: give --from screening_dt/dt_<N> or --in-place"; exit 1; fi
RUN_YAML="$(readlink -f "$RUN_YAML")"
[ -f "$RUN_YAML" ] || { echo "ERROR: run file not found: $RUN_YAML"; exit 1; }

SPEC="$("$MM" run -p "$ENV" python "$HELPER" run-spec "$RUN_YAML")"
NAME="$(printf '%s' "$SPEC" | cut -f3)"
RUN_ID="$("$MM" run -p "$ENV" python "$HELPER" resolve-run-id "$RUN_YAML" "$CLI_RUN_ID")"
OUT="$RUNS/$NAME/$RUN_ID/learning_thermodynamics/spib"
[ -f "$OUT/tm_manifest.json" ] || { echo "ERROR: no tm_manifest.json in $OUT (re-run SPIB prep)"; exit 1; }

if [ "$INPLACE" = "1" ]; then
  SRC="$OUT"; MODELDIR="$OUT/SPIB"; COPY=0
else
  SRC="$OUT/$FROM"; MODELDIR="$SRC/SPIB"; COPY=1
fi
[ -d "$MODELDIR" ] || { echo "ERROR: no trained model at $MODELDIR"; exit 1; }

# pick the model's weight file (disambiguate with --prefix if several are present)
mapfile -t WEIGHTS < <(ls "$MODELDIR"/*_z_mean_encoder_weight0.npy 2>/dev/null | sort)
if [ -n "$WANT_PREFIX" ]; then
  mapfile -t WEIGHTS < <(printf '%s\n' "${WEIGHTS[@]}" | grep -F -- "$WANT_PREFIX" || true)
fi
if [ "${#WEIGHTS[@]}" -eq 0 ]; then
  echo "ERROR: no SPIB model (*_z_mean_encoder_weight0.npy) in $MODELDIR${WANT_PREFIX:+ matching '$WANT_PREFIX'}"; exit 1
fi
if [ "${#WEIGHTS[@]}" -gt 1 ]; then
  echo "ERROR: $MODELDIR holds several models; pass --prefix to pick one. Available:"
  for w in "${WEIGHTS[@]}"; do basename "${w%z_mean_encoder_weight0.npy}"; done
  exit 1
fi
PREFIX="$(basename "${WEIGHTS[0]%z_mean_encoder_weight0.npy}")"
DT="$(printf '%s' "$PREFIX"   | sed -n 's/.*_t=\([0-9][0-9]*\)_.*/\1/p')"
BETA="$(printf '%s' "$PREFIX" | sed -n 's/.*_b=\([^_]*\)_.*/\1/p')"
# states: prefer the screening dir's file, then the lag-matched legacy file, then any.
# Guard each candidate with -f so a missing file can't trip set -e / pipefail.
STATES=""
for _sc in "$SRC/state_count.txt" "$OUT/state_count_t${DT}.txt" "$OUT"/state_count*.txt; do
  [ -f "$_sc" ] || continue
  STATES="$(awk '/non_zero_states/{print $2}' "$_sc" | head -1 || true)"
  [ -n "$STATES" ] && break
done

if [ "$COPY" = "1" ]; then
  # A previous screen may have used a different subset of the AMINO inputs.
  "$MM" run -p "$ENV" python -c '
import json, sys
from pathlib import Path
base, screen = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
if any(base.get(k) != screen.get(k) for k in ("condition", "temperature_K", "trajectories")):
    sys.exit("ERROR: screening conditions differ from current SPIB prep. Re-run screening.")
' "$OUT/tm_manifest.json" "$SRC/tm_manifest.json"
  rm -rf "$OUT/SPIB"; cp -r "$MODELDIR" "$OUT/SPIB"
  [ -f "$SRC/config.ini" ] && cp "$SRC/config.ini" "$OUT/config.ini"
fi

cat > "$OUT/promoted.json" <<JSON
{
  "from": "${FROM:-in-place}",
  "dt": ${DT:-null},
  "beta": "${BETA}",
  "states": ${STATES:-null},
  "file_prefix": "$PREFIX"
}
JSON
"$MM" run -p "$ENV" python -c \
  "import json;p='$OUT/tm_manifest.json';d=json.load(open(p));d['spib_prefix']='$PREFIX';json.dump(d,open(p,'w'),indent=2)"

echo "promoted ${FROM:-in-place} -> $OUT/SPIB"
echo "  file_prefix=$PREFIX  dt=${DT:-?}  beta=${BETA:-?}  states=${STATES:-?}"
echo "  wrote $OUT/promoted.json and stamped tm_manifest.json"
