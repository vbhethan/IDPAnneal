#!/bin/bash
#SBATCH --job-name=aamd_ext
#SBATCH --requeue
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --exclude=ihccs418,ihccs427   # bad L40S GPUs (remove when fixed)
#SBATCH --time=__EXTWALLTIME__
#SBATCH --output=slurm.out
#SBATCH --error=slurm.err
#SBATCH --mail-type=ALL
# Extension pass: continue one center at one NaCl concentration to the longer
# extend_ns target. run_production.py counts the steps already done and
# runs only the remainder, into the same trajectory files.
# Reads system.{gro,top} from this salt directory. TEMP/PROD/EQUIL filled by setup.sh.
# own micromamba lockfile per job: the default lives on shared storage
# and dozens of simultaneous jobs contend for it
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/mamba_cache_${SLURM_JOB_ID:-$$}"
mkdir -p "$XDG_CACHE_HOME"
trap 'rm -rf "$XDG_CACHE_HOME"' EXIT
set -uo pipefail
MM=__MM__; OMMENV=__OMMENV__          # filled by setup.sh from shared/paths.sh
export PYTHONUNBUFFERED=1
export PYTHONWARNINGS=ignore
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
echo "Node: $(hostname)"; nvidia-smi

# refuse a node whose GPU cannot create a context (shared/gpu_probe.sh)
. __SHAREDDIR__/gpu_probe.sh
gpu_probe_or_exit "$MM" "$OMMENV" openmm

TEMP=__TEMP__; PROD=__EXTEND__; EQUIL=__EQUIL__

[ -s system.gro ] && [ -s system.top ] || { echo "Missing prepared system in $PWD"; exit 1; }

# 1) equilibration: run it unless state0.chk already exists from a prior equil
if [ ! -f state0.chk ]; then
    echo "=== equilibration ${EQUIL} ns at ${TEMP} K ==="
    "$MM" run -p "$OMMENV" python __OMMDIR__/run_equilibrate.py -f system -t "$EQUIL" -temp "$TEMP"
fi
# seed the production restart file from the equilibration end state if not present.
# (done unconditionally so production always has state_latest.chk, even when
#  state0.chk already existed from an earlier equilibration run.)
if [ ! -f state_latest.chk ]; then
    [ -f state0.chk ] || { echo "ERROR: equilibration did not produce state0.chk"; exit 1; }
    cp state0.chk state_latest.chk
    echo "seeded state_latest.chk from state0.chk"
fi

# 2) production with NaN auto-restart
MAX_RETRIES=10; attempt=0; NAN="is NaN"
while [ ! -f __EXTMARK__ ] && [ $attempt -lt $MAX_RETRIES ]; do
    attempt=$((attempt+1)); err="ext_attempt_${attempt}.err"
    echo "=== production attempt $attempt/$MAX_RETRIES: $(date) ==="
    export SAVE_WATER_DCD=__SAVE_WATER_DCD__ SAVE_WATER_DCD_NS=__WATER_DCD_NS__ SAVE_XML_STATE=__SAVE_XML_STATE__
    "$MM" run -p "$OMMENV" python __OMMDIR__/run_production.py -f system -t "$PROD" -temp "$TEMP" \
        -restart_type checkpoint --finished-marker __EXTMARK__ 2> >(tee "$err" >&2)
    code=$?
    [ -f __EXTMARK__ ] && { echo "finished on attempt $attempt"; break; }
    if grep -q "$NAN" "$err"; then
        echo "NaN on attempt $attempt (code $code); restarting from state_latest.chk"; sleep 10; continue
    else
        echo "stopped for non-NaN reason (code $code); see $err"; exit $code
    fi
done
[ -f __EXTMARK__ ] || { echo "did not finish after $attempt attempt(s)"; exit 1; }
