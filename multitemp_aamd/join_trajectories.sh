#!/bin/bash
# join_trajectories.sh
#   ./join_trajectories.sh <run.yaml> [--run-id ID] [--force]
# After a production campaign completes, join the traj*.nc segments in every
# rep_<i>/S_<mM>/ into a single continuous traj_joined.nc (trimming restart
# overlaps).
#
# Run this once production is finished. It only joins directories that have a
# simulation.finished marker (complete runs), unless --force is given.
set -euo pipefail
MODULE="$(cd "$(dirname "$0")" && pwd)"
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: $FRAMEWORK/shared/paths.sh missing"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
: "${RUNS:?set RUNS}"; : "${MAMBA_BIN:?set MAMBA_BIN}"
MM="$MAMBA_BIN"
ENV="$MODULE/tools/omm-env"           # has mdtraj + netcdf
HELPER="$FRAMEWORK/conformation_pool_generation/helper.py"

RUN_YAML=""; CLI_RUN_ID=""; FORCE=0; OUTNAME=""; MAXNS=""; TRAIN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --run-id) CLI_RUN_ID="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    --output) OUTNAME="$2"; shift 2 ;;
    --max-ns) MAXNS="$2"; shift 2 ;;
    --train) TRAIN=1; shift ;;
    *) if [ -z "$RUN_YAML" ]; then RUN_YAML="$1"; shift; else echo "unexpected: $1"; exit 1; fi ;;
  esac
done
[ -n "$RUN_YAML" ] || { echo "usage: join_trajectories.sh <run.yaml> [--run-id ID] [--force]"
                              echo "       [--train | --output NAME --max-ns N]"; exit 1; }
RUN_YAML="$(readlink -f "$RUN_YAML")"
SPEC="$("$MM" run -p "$ENV" python "$HELPER" run-spec "$RUN_YAML")"
FASTA="$(printf '%s' "$SPEC" | cut -f1)"
CGMD="$(printf '%s' "$SPEC" | cut -f2)"
NAME="$(printf '%s' "$SPEC" | cut -f3)"
RUN_ID="$("$MM" run -p "$ENV" python "$HELPER" resolve-run-id "$RUN_YAML" "$CLI_RUN_ID")"
BASE="$RUNS/$NAME/$RUN_ID/multitemp_aamd"
[ -d "$BASE" ] || { echo "ERROR: no campaign at $BASE"; exit 1; }
CFG="$RUNS/$NAME/$RUN_ID/config/sim.yaml"
[ -f "$CFG" ] || { echo "ERROR: missing $CFG (initialise this run with init_run.sh)"; exit 1; }
# --train: the training window as its own file, cut at prod_ns
if [ "$TRAIN" = "1" ]; then
  OUTNAME="${OUTNAME:-traj_train.nc}"
  if [ -z "$MAXNS" ]; then
    MAXNS="$("$MM" run -p "$ENV" python -c "import yaml;cfg=yaml.safe_load(open('$CFG'));print(cfg.get('prod_ns',cfg.get('train_ns','')))" 2>/dev/null)"
  fi
  [ -n "$MAXNS" ] || { echo "ERROR: --train needs prod_ns in sim.yaml or --max-ns"; exit 1; }
fi
OUTNAME="${OUTNAME:-traj_joined.nc}"
MAXFLAG=""; [ -n "$MAXNS" ] && MAXFLAG="--max-ns $MAXNS"
echo "=== join trajectories: $NAME / $RUN_ID -> $OUTNAME${MAXNS:+ (first $MAXNS ns)} ==="

joined=0; skipped=0
for rep in "$BASE"/rep_*/; do
  i="$(basename "$rep" | sed 's/rep_//')"
  for td in "$rep"/S_*/; do
    [ -d "$td" ] || continue
    S="$(basename "$td" | sed 's/S_//')"
    TOP="$td/system.gro"
    if [ "$FORCE" = "0" ] && [ ! -f "$td/simulation.finished" ]; then
      echo "  rep_$i S_$S: not finished -> skip (use --force to join anyway)"; skipped=$((skipped+1)); continue
    fi
    "$MM" run -p "$ENV" python "$MODULE/join_traj.py" \
      --dir "$td" --topology "$TOP" --selection "not water" -o "$OUTNAME" $MAXFLAG \
      && joined=$((joined+1)) || { echo "  rep_$i S_$S: join failed"; }
  done
done
echo "=== done: $joined joined, $skipped skipped ==="
