#!/bin/bash
# multitemp_aamd / setup.sh
#   ./setup.sh <run.yaml> [--run-id ID]
#
# Stage a self-contained system per cluster center and added NaCl concentration.
# prep_tasks.tsv maps zero-based SLURM array indices to center IDs and mM.
set -euo pipefail
MODULE="$(cd "$(dirname "$0")" && pwd)"
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: $FRAMEWORK/shared/paths.sh missing"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
source "$FRAMEWORK/shared/config.sh"
: "${RUNS:?set RUNS in shared/paths.sh}"; : "${MAMBA_BIN:?set MAMBA_BIN}"
export PATH="$(dirname "$MAMBA_BIN"):$PATH"
MM="$MAMBA_BIN"

GMX_ENV="$MODULE/tools/gmx-env"
HELPER="$FRAMEWORK/conformation_pool_generation/helper.py"   # reuse run-spec/run-id

RUN_YAML=""; CLI_RUN_ID=""; LOCAL=0
while [ $# -gt 0 ]; do
  case "$1" in
    --run-id) CLI_RUN_ID="$2"; shift 2 ;;
    --local)  LOCAL=1; shift ;;
    *) if [ -z "$RUN_YAML" ]; then RUN_YAML="$1"; shift; else echo "unexpected: $1"; exit 1; fi ;;
  esac
done
[ -n "$RUN_YAML" ] || { echo "usage: setup.sh <run.yaml> [--run-id ID] [--local]"; exit 1; }
RUN_YAML="$(readlink -f "$RUN_YAML")"
[ -f "$RUN_YAML" ] || { echo "ERROR: run file not found: $RUN_YAML"; exit 1; }

# config getter (python via gmx-env, which has pyyaml? ensure; else use any env with yaml)
ycfg () { "$MM" run -p "$GMX_ENV" python -c "import yaml;v=yaml.safe_load(open('$CFG'))['$1'];print(' '.join(map(str,v)) if isinstance(v,list) else v)" 2>/dev/null \
          || python3 -c "import yaml;v=yaml.safe_load(open('$CFG'))['$1'];print(' '.join(map(str,v)) if isinstance(v,list) else v)"; }

read FASTA CGMD NAME < <("$MM" run -p "$GMX_ENV" python "$HELPER" run-spec "$RUN_YAML" 2>/dev/null || python3 "$HELPER" run-spec "$RUN_YAML")
RUN_ID="$("$MM" run -p "$GMX_ENV" python "$HELPER" resolve-run-id "$RUN_YAML" "$CLI_RUN_ID" 2>/dev/null || python3 "$HELPER" resolve-run-id "$RUN_YAML" "$CLI_RUN_ID")"
RUN_ROOT="$RUNS/$NAME/$RUN_ID"
CFG="$RUN_ROOT/config/sim.yaml"
[ -f "$CFG" ] || { echo "ERROR: missing $CFG (initialise this run with init_run.sh)"; exit 1; }
CENTERS_DIR="$RUN_ROOT/clustering"
OUT="$RUN_ROOT/multitemp_aamd"
[ -d "$CENTERS_DIR" ] || { echo "ERROR: no cluster centers at $CENTERS_DIR (run clustering first)"; exit 1; }
mkdir -p "$OUT"
conditions="$("$MM" run -p "$GMX_ENV" python "$MODULE/conditions.py" "$CFG" "$OUT/sim.used.yaml")"
read -r TEMP SALTS <<< "$conditions"
record_config "$RUN_YAML" "$RUN_ROOT/run.used.yaml"

# read config
FF="$(ycfg forcefield)"; WATER="$(ycfg water)"; WATERG="$(ycfg water_gmx)"
BOXD="$(ycfg box_dist)"
FFSEL="$(ycfg ff_select)"; WATSEL="$(ycfg water_select)"
EQUIL="$(ycfg equil_ns)"; PROD="$(ycfg prod_ns 2>/dev/null || ycfg train_ns)"
WALL="$(ycfg walltime)"; [ -n "$WALL" ] || WALL="23:59:59"
EXTEND="$(ycfg total_ns)"; [ -n "$EXTEND" ] || EXTEND="$PROD"
EXTWALL="$(ycfg extend_walltime)"; [ -n "$EXTWALL" ] || EXTWALL="$WALL"
EXTMARK="extension_${EXTEND}.finished"
# storage toggles -> 1/0 for the env vars run_production.py reads
_wdcd="$(ycfg save_water_dcd)"; _xml="$(ycfg save_xml_state)"; WDCD_NS="$(ycfg water_dcd_ns)"
case "$_wdcd" in True|true|1|yes) SAVE_WATER_DCD=1;; *) SAVE_WATER_DCD=0;; esac
case "$_xml"  in True|true|1|yes) SAVE_XML_STATE=1;; *) SAVE_XML_STATE=0;; esac
[ -n "$WDCD_NS" ] && [ "$WDCD_NS" != "None" ] || WDCD_NS=10
echo "=== multitemp_aamd: $NAME / $RUN_ID ==="
echo "    ff=$FF water=$WATER added_NaCl_mM=[$SALTS] box_d=$BOXD  equil=${EQUIL}ns prod=${PROD}ns temperature=${TEMP}K"

# enumerate centers
shopt -s nullglob
CENTERS=("$CENTERS_DIR"/cc_*.pdb)
[ "${#CENTERS[@]}" -gt 0 ] || { echo "ERROR: no cc_*.pdb in $CENTERS_DIR"; exit 1; }
echo "    ${#CENTERS[@]} cluster centers found"

# One row per array task, including nonconsecutive center IDs.
tasks="$OUT/prep_tasks.tsv"
for cc in "${CENTERS[@]}"; do
  id="$(basename "$cc" .pdb)"
  [[ "$id" =~ ^cc_[0-9]+$ ]] || { echo "Expected cc_<integer>.pdb: $cc"; exit 1; }
  for staged in "$OUT/rep_${id#cc_}"/S_*/input.pdb; do
    cmp -s "$cc" "$staged" || { echo "Center $id changed. Use a fresh run ID."; exit 1; }
  done
done
: > "$tasks.tmp"
for cc in "${CENTERS[@]}"; do
  i="$(basename "$cc" .pdb)"
  i="${i#cc_}"
  for S in $SALTS; do
    td="$OUT/rep_$i/S_$S"
    mkdir -p "$td"
    cp "$cc" "$td/input.pdb"
    printf '%s\t%s\n' "$i" "$S" >> "$tasks.tmp"
    # production SLURM with temp + prod length filled in
    OMMENV="$MODULE/tools/omm-env"
    sed -e "s/__TEMP__/$TEMP/g" -e "s/__PROD__/$PROD/g" -e "s/__EQUIL__/$EQUIL/g" -e "s|__WALLTIME__|$WALL|g" -e "s|__OMMENV__|$OMMENV|g" -e "s|__OMMDIR__|$MODULE/openmm|g" -e "s|__MM__|$MM|g" -e "s|__SHAREDDIR__|$FRAMEWORK/shared|g" -e "s/__SAVE_WATER_DCD__/$SAVE_WATER_DCD/g" -e "s/__WATER_DCD_NS__/$WDCD_NS/g" -e "s/__SAVE_XML_STATE__/$SAVE_XML_STATE/g" \
        "$MODULE/slurm/production.sl" > "$td/production.sl"
    sed -e "s/__TEMP__/$TEMP/g" -e "s/__PROD__/$PROD/g" -e "s|__WALLTIME__|$WALL|g" -e "s|__OMMENV__|$OMMENV|g" -e "s|__OMMDIR__|$MODULE/openmm|g" -e "s|__MM__|$MM|g" -e "s|__SHAREDDIR__|$FRAMEWORK/shared|g" -e "s/__SAVE_WATER_DCD__/$SAVE_WATER_DCD/g" -e "s/__WATER_DCD_NS__/$WDCD_NS/g" -e "s/__SAVE_XML_STATE__/$SAVE_XML_STATE/g" \
        "$MODULE/slurm/restart.sl" > "$td/restart.sl"
    sed -e "s/__TEMP__/$TEMP/g" -e "s/__EXTEND__/$EXTEND/g" -e "s/__EXTMARK__/$EXTMARK/g" -e "s/__EQUIL__/$EQUIL/g" -e "s|__EXTWALLTIME__|$EXTWALL|g" -e "s|__OMMENV__|$OMMENV|g" -e "s|__OMMDIR__|$MODULE/openmm|g" -e "s|__MM__|$MM|g" -e "s|__SHAREDDIR__|$FRAMEWORK/shared|g" -e "s/__SAVE_WATER_DCD__/$SAVE_WATER_DCD/g" -e "s/__WATER_DCD_NS__/$WDCD_NS/g" -e "s/__SAVE_XML_STATE__/$SAVE_XML_STATE/g" \
        "$MODULE/slurm/extend.sl" > "$td/extend.sl"
  done
done

mv "$tasks.tmp" "$tasks"

# Render run-specific GROMACS inputs without changing the shared templates.
mkdir -p "$OUT/mdp"
cp "$MODULE"/gmx/mdp/*.mdp "$OUT/mdp/"
for stage in nvt npt; do
  sed -e "s/^ref_t .*/ref_t = $TEMP $TEMP/" -e "s/^gen_temp .*/gen_temp = $TEMP/" \
    "$MODULE/gmx/mdp/$stage.mdp" > "$OUT/mdp/$stage.mdp"
done
NMAX=$(( $(wc -l < "$tasks") - 1 ))
sed -e "s|__OUT__|$OUT|g" -e "s|__MODULE__|$MODULE|g" -e "s|__FFDIR__|$MODULE/forcefields|g" \
    -e "s|__MDPDIR__|$OUT/mdp|g" -e "s|__GMXENV__|$GMX_ENV|g" -e "s|__MM__|$MM|g" -e "s|__SHAREDDIR__|$FRAMEWORK/shared|g" \
    -e "s|__FF__|$FF|g" -e "s|__WATER__|$WATER|g" -e "s|__WATERG__|$WATERG|g" \
    -e "s|__BOXD__|$BOXD|g" -e "s|__FFSEL__|$FFSEL|g" -e "s|__WATSEL__|$WATSEL|g" \
    -e "s|__NMAX__|$NMAX|g" \
    "$MODULE/slurm/prep_array.sl" > "$OUT/prep_array.sl"

echo
record_config "$CFG" "$OUT/sim.used.yaml"
echo "Setup complete -> $OUT"
if [ "$LOCAL" = 1 ]; then
  for ((task=0; task<=NMAX; task++)); do
    SLURM_ARRAY_TASK_ID=$task bash "$OUT/prep_array.sl"
  done
else
  echo "Prepare systems: sbatch $OUT/prep_array.sl"
fi
echo "After prep: bash $MODULE/launch_campaign.sh $RUN_YAML --run-id $RUN_ID"
