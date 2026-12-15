#!/bin/bash
# setup_system.sh -- GROMACS prep for ONE structure: pdb2gmx -> solvate ->
# ions -> minimize -> short NVT/NPT. Produces system.gro + system.top for OpenMM.
# All parameters passed in (nothing hardcoded).
#
#   setup_system.sh <pdb> <ff> <water> <water_gmx> <salt> <box_d> <ff_sel> <wat_sel> <ffdir> <mdpdir>
set -euo pipefail

PDB="$1"; FF="$2"; WATER="$3"; WATERG="$4"; SALT="$5"; BOXD="$6"
FFSEL="$7"; WATSEL="$8"; FFDIR="$9"; MDPDIR="${10}"

proot="$(basename "${PDB%.pdb}")"
fileroot="${proot}_${FF}_${WATER}"

# make the chosen force field visible to gmx (it looks in CWD for <ff>.ff)
ln -sfn "$FFDIR/${FF}.ff" "./${FF}.ff"

mkdir -p data/{cpt,ene,gro,output,pdb,rama,tpr,trr,xtc}

# Resolve the water-model menu number by NAME, not a hardcoded position: the
# order in watermodels.dat differs between force fields (e.g. tip4p2005s is #5
# in amber03ws but #8 in amber99sbws-*), so a fixed number would pick the wrong
# water for some force fields. If WATSEL is given as a water-model name (matching
# the WATER key), look up its line number in this force field's watermodels.dat;
# a numeric WATSEL is used as-is for backward compatibility.
# Resolve the water-model menu number from its NAME in this force field's
# watermodels.dat, so the number does not have to be set by hand and is correct
# per force field (e.g. tip4p2005s is #5 in amber03ws, #8 in amber99sbws-*).
# A numeric water_select is used as-is.
WMDAT="$FFDIR/${FF}.ff/watermodels.dat"
if [[ "$WATSEL" =~ ^[0-9]+$ ]]; then
    RESOLVED_WATSEL="$WATSEL"
else
    RESOLVED_WATSEL="$(awk -v w="$WATSEL" '$1==w {print NR; exit}' "$WMDAT")"
    [ -n "$RESOLVED_WATSEL" ] || { echo "ERROR: water model '$WATSEL' not in $WMDAT"; exit 1; }
    echo "[setup] water '$WATSEL' -> menu #$RESOLVED_WATSEL for ${FF}.ff"
    echo "[setup] water '$WATSEL' -> menu #$RESOLVED_WATSEL in ${FF}.ff"
fi

# pdb2gmx: FFSEL picks the local force field, RESOLVED_WATSEL the water model
{ echo "$FFSEL"; echo "$RESOLVED_WATSEL"; } | \
gmx pdb2gmx -f "$PDB" -p "${fileroot}.top" \
    -i "${fileroot}_posre.itp" -o "data/gro/${fileroot}_vac.gro" \
    -ignh -ter -chainsep id_or_ter -renum

# box (octahedron, -d padding) + vacuum minimization
gmx editconf -f "data/gro/${fileroot}_vac.gro" -o "data/gro/${fileroot}_ed.gro" -bt octahedron -c -d "$BOXD"
gmx grompp -v -f "$MDPDIR/mini.mdp" -c "data/gro/${fileroot}_ed.gro" -o "data/tpr/${fileroot}_vac_mini.tpr" -p "${fileroot}.top" -maxwarn 2
gmx mdrun -v -s "data/tpr/${fileroot}_vac_mini.tpr" -o "data/trr/${fileroot}_vac_mini.trr" \
    -c "data/gro/${fileroot}_vac_mini.gro" -e "data/ene/${fileroot}_vac_mini.ene" -g "data/output/${fileroot}_vac_mini.log"

# solvate + minimize
gmx solvate -cp "data/gro/${fileroot}_vac_mini.gro" -cs "${WATERG}.gro" -o "data/gro/${fileroot}_wat.gro" -p "${fileroot}.top"
gmx grompp -v -f "$MDPDIR/mini.mdp" -c "data/gro/${fileroot}_wat.gro" -p "${fileroot}.top" -o "data/tpr/${fileroot}_mini.tpr" -maxwarn 2
gmx mdrun -v -s "data/tpr/${fileroot}_mini.tpr" -o "data/trr/${fileroot}_mini.trr" \
    -c "data/gro/${fileroot}_wat_mini.gro" -e "data/ene/${fileroot}_mini.ene" -g "data/output/${fileroot}_mini.log"

# SALT is added NaCl in mol/L. Neutralizing counterions are additional.
gmx grompp -v -f "$MDPDIR/pme.mdp" -c "data/gro/${fileroot}_wat_mini.gro" -o pme.tpr -p "${fileroot}.top" -maxwarn 2
cp "${fileroot}.top" "${fileroot}_ions.top"
echo 'SOL' | gmx genion -s pme.tpr -p "${fileroot}_ions.top" -o "data/gro/${fileroot}_ions.gro" -neutral -conc "$SALT" -pname NA -nname CL

# short NVT + NPT pre-equilibration
gmx grompp -v -f "$MDPDIR/nvt.mdp" -c "data/gro/${fileroot}_ions.gro" -r "data/gro/${fileroot}_ions.gro" -o "data/tpr/${fileroot}_nvt.tpr" -p "${fileroot}_ions.top" -maxwarn 2
gmx mdrun -v -s "data/tpr/${fileroot}_nvt.tpr" -o "data/trr/${fileroot}_nvt.trr" -c "data/gro/${fileroot}_nvt.gro" -e "data/ene/${fileroot}_nvt.ene" -g "data/output/${fileroot}_nvt.log"
gmx grompp -v -f "$MDPDIR/npt.mdp" -c "data/gro/${fileroot}_nvt.gro" -r "data/gro/${fileroot}_nvt.gro" -o "data/tpr/${fileroot}_npt.tpr" -p "${fileroot}_ions.top" -maxwarn 2
gmx mdrun -v -s "data/tpr/${fileroot}_npt.tpr" -o "data/trr/${fileroot}_npt.trr" -c "data/gro/${fileroot}_npt.gro" -e "data/ene/${fileroot}_npt.ene" -x "data/xtc/${fileroot}_npt.xtc" -cpo "data/cpt/${fileroot}_npt.cpt" -g "data/output/${fileroot}_npt.log"

# the deliverables OpenMM consumes: system.gro + system.top
cp "data/gro/${fileroot}_npt.gro" system.gro
cp "${fileroot}_ions.top" system.top
rm -f \#* 2>/dev/null || true
echo "setup_system.sh done -> system.gro + system.top"
