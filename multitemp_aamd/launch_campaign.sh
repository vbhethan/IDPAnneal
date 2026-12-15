#!/bin/bash
# =============================================================================
# launch_campaign.sh  --  idempotent launcher for the salt-dependent MD
# campaign (all centers x all salt points). Re-run it repeatedly; each run
# submits ONLY the (center,salt) runs that are neither finished nor
# already in the queue. Converges to all-finished.
#
#   ./launch_campaign.sh <run.yaml> [--run-id ID] [--max-resubmit N] [--dry-run]
#
# For each rep_<i>/S_<mM>:
#   - simulation.finished present   -> SKIP (done)
#   - a job for it is in squeue      -> SKIP (running/queued)
#   - resubmit count >= max          -> SKIP + WARN (likely broken; investigate)
#   - otherwise                      -> sbatch production.sl (resumes from
#                                       state_latest.chk via the step-accounting
#                                       fix, so it converges to the target length)
#
# Scavenger note: SLURM auto-requeues preempted jobs (production.sl has
# --requeue), so this launcher is the safety net for runs that FULLY die
# (crash, requeue disabled, wall without requeue), not for routine preemption.
# =============================================================================
set -euo pipefail
MODULE="$(cd "$(dirname "$0")" && pwd)"
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: $FRAMEWORK/shared/paths.sh missing"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
: "${RUNS:?set RUNS in shared/paths.sh}"; : "${MAMBA_BIN:?set MAMBA_BIN}"
export PATH="$(dirname "$MAMBA_BIN"):$PATH"
MM="$MAMBA_BIN"
GMX_ENV="$MODULE/tools/gmx-env"
HELPER="$FRAMEWORK/conformation_pool_generation/helper.py"

RUN_YAML=""; CLI_RUN_ID=""; MAXRESUB=20; DRYRUN=0; EXTEND=0
while [ $# -gt 0 ]; do
  case "$1" in
    --run-id)       CLI_RUN_ID="$2"; shift 2 ;;
    --max-resubmit) MAXRESUB="$2"; shift 2 ;;
    --extend) EXTEND=1; shift ;;
    --dry-run)      DRYRUN=1; shift ;;
    *) if [ -z "$RUN_YAML" ]; then RUN_YAML="$1"; shift; else echo "unexpected: $1"; exit 1; fi ;;
  esac
done
[ -n "$RUN_YAML" ] || { echo "usage: launch_campaign.sh <run.yaml> [--run-id ID] [--max-resubmit N] [--dry-run]"; exit 1; }
RUN_YAML="$(readlink -f "$RUN_YAML")"
[ -f "$RUN_YAML" ] || { echo "ERROR: run file not found: $RUN_YAML"; exit 1; }

# config getter (list -> space-joined)
ycfg () { "$MM" run -p "$GMX_ENV" python -c "import yaml;v=yaml.safe_load(open('$CFG'))['$1'];print(' '.join(map(str,v)) if isinstance(v,list) else v)"; }

SPEC="$("$MM" run -p "$GMX_ENV" python "$HELPER" run-spec "$RUN_YAML")"
FASTA="$(printf '%s' "$SPEC" | cut -f1)"
CGMD="$(printf '%s' "$SPEC" | cut -f2)"
NAME="$(printf '%s' "$SPEC" | cut -f3)"
RUN_ID="$("$MM" run -p "$GMX_ENV" python "$HELPER" resolve-run-id "$RUN_YAML" "$CLI_RUN_ID")"
BASE="$RUNS/$NAME/$RUN_ID/multitemp_aamd"
[ -d "$BASE" ] || { echo "ERROR: $BASE not found (run setup.sh first)"; exit 1; }
CFG="$RUNS/$NAME/$RUN_ID/config/sim.yaml"
[ -f "$CFG" ] || { echo "ERROR: missing $CFG (initialise this run with init_run.sh)"; exit 1; }
tasks="$BASE/prep_tasks.tsv"
[ -s "$tasks" ] && cmp -s "$CFG" "$BASE/sim.used.yaml" || {
    echo "ERROR: missing task list or sim.yaml changed. Re-run setup.sh first."
    exit 1
}
total=$(( $(wc -l < "$tasks") ))

# snapshot my current job names once (cheap; avoids a squeue call per dir)
RUNNING="$(squeue -u "$USER" -h -o '%j' 2>/dev/null || true)"

MARKER="simulation.finished"; SCRIPT="production.sl"; PREFIX="aamd"; CNTF=".resubmit_count"
BADF=".bad_node"

# Nodes the GPU probe rejected, anywhere in this campaign. A node whose GPU
# cannot create a context is broken for every trajectory, not just the one
# that found it, so the exclusion is campaign-wide.
#
# The files persist until someone removes them:
#     find "$BASE" -name .bad_node -delete
# which is what to do once a node is fixed.
BAD_NODES=""
while IFS= read -r bf; do
    [ -s "$bf" ] || continue
    bn="$(tr -d '[:space:]' < "$bf")"
    case ",$BAD_NODES," in
        *",$bn,"*) ;;
        *) BAD_NODES="${BAD_NODES:+$BAD_NODES,}$bn" ;;
    esac
done < <(find "$BASE" -name "$BADF" 2>/dev/null)
EXCL=""
if [ -n "$BAD_NODES" ]; then
    EXCL="--exclude=$BAD_NODES"
    echo "excluding nodes the GPU probe rejected: $BAD_NODES"
fi
if [ "$EXTEND" = "1" ]; then
  TOTAL="$(ycfg total_ns)"; [ -n "$TOTAL" ] || TOTAL="unknown"
  MARKER="extension_${TOTAL}.finished"; SCRIPT="extend.sl"; PREFIX="ext"
  CNTF=".extend_count_${TOTAL}"
fi
echo "=== $([ "$EXTEND" = "1" ] && echo "extension ")campaign: $NAME / $RUN_ID  ($total center/salt pairs) ==="
n_done=0; n_run=0; n_sub=0; n_block=0
while read -r i S; do
    dir="$BASE/rep_$i/S_$S"
    name="${PREFIX}_${NAME}_${i}_S${S}"
    if [ ! -s "$dir/system.gro" ] || [ ! -s "$dir/system.top" ]; then
      echo "  $name: missing prepared system (run prep_array.sl)"
      n_block=$((n_block+1))
      continue
    fi

    if [ "$EXTEND" = "1" ] && [ ! -f "$dir/simulation.finished" ]; then
      n_block=$((n_block+1))
      echo "  $name: initial production not finished -> SKIP (extend only completed runs)"
      continue
    fi
    if [ -f "$dir/$MARKER" ]; then
      n_done=$((n_done+1));  # finished
      continue
    fi
    if grep -Fqx "$name" <<< "$RUNNING"; then
      n_run=$((n_run+1)); echo "  $name: running/queued -> skip"
      continue
    fi
    # resubmit guard. A probe failure does not count: the job never ran,
    # it only discovered a bad node, and charging it to the retry budget
    # would retire a trajectory that has not actually failed once.
    cnt_file="$dir/$CNTF"; cnt=0
    [ -f "$cnt_file" ] && cnt="$(cat "$cnt_file" 2>/dev/null || echo 0)"
    probe_failed=0
    if [ -f "$dir/$BADF" ]; then
        probe_failed=1
        echo "  $name: last attempt hit a bad GPU ($(tr -d '[:space:]' < "$dir/$BADF")); not counted"
    fi
    if [ "$cnt" -ge "$MAXRESUB" ]; then
      n_block=$((n_block+1)); echo "  $name: hit max-resubmit ($cnt>=$MAXRESUB) -> SKIP, investigate $dir"
      continue
    fi
    # submit (resumes from state_latest.chk if present)
    if [ "$DRYRUN" = "1" ]; then
      echo "  $name: WOULD submit (resubmit #$((cnt+1)))"
    else
      # shellcheck disable=SC2086  # EXCL is one flag or empty, intentionally split
      ( cd "$dir" && sbatch $EXCL --job-name="$name" "$SCRIPT" >/dev/null )
      if [ "$probe_failed" = "1" ]; then
        rm -f "$dir/$BADF"        # the node is in EXCL now; clear the per-dir flag
        echo "  $name: resubmitted off the bad node (resubmit #$cnt unchanged)"
      else
        echo "$((cnt+1))" > "$cnt_file"
        echo "  $name: submitted (resubmit #$((cnt+1)))"
      fi
    fi
    n_sub=$((n_sub+1))
done < "$tasks"
echo "--- summary: finished=$n_done  running=$n_run  submitted=$n_sub  blocked=$n_block ---"
echo "    ($n_done/$total finished)"
[ "$n_sub" = "0" ] && [ "$n_run" = "0" ] && [ "$n_done" = "$total" ] && echo "=== CAMPAIGN COMPLETE ==="
exit 0
