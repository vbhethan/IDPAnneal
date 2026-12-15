# Module 3: multitemp_aamd

Module 3 prepares a separate solvated system for each cluster center and
added NaCl concentration. All simulations share one target temperature.

- Input is `runs/<system>/<run_id>/clustering/cc_*.pdb`.
- Each `multitemp_aamd/rep_<i>/S_<mM>/` contains its own `system.gro`,
  `system.top`, job scripts, checkpoints and trajectories.
- Row 1 of `prep_tasks.tsv` is array task 0. The columns are center ID and mM.
  Wait for the array to finish before regenerating the task list.

## Force fields and water models

Several force fields for disordered proteins are included under `forcefields/`,
each a self-contained GROMACS force field shipping its water models. This work
uses **amber03ws** and **amber03wsc** (`amber03w-sc`); the others are available
as options and can be selected or extended. The water-scaled Amber force fields
ship TIP4P/2005 and the recommended scaled TIP4P/2005s; a99SB-disp ships its own
TIP4P-D-based water.

| Force field | Description |
|-------------|-------------|
| `amber03ws` | Amber03w with protein-water interactions scaled (Best et al. 2014). The default; used for the validated runs. Includes the Luo & Roux (2010) potassium parameters. |
| `amber03w-sc` | Amber03w with side-chain-water interactions scaled (Phan et al. 2025). |
| `amber99sbws-STQp` | Water-scaled ff99SB variant (Phan et al. 2025). |
| `amber99sbws` | ff99SBws, water-scaled ff99SB (Best et al. 2014). |
| `amber99sbws-stq` | ff99SBws with polar-residue (STQ) corrections for low-complexity IDPs (Tang et al. 2020). |
| `a99SBdisp` | a99SB-disp (Robustelli et al. 2018), with its own TIP4P-D-based water model. |

Choose a force field with the `forcefield` key and its water model by name with
`water_select` (e.g. `tip4p2005s`) in `config/sim.yaml`. The pdb2gmx menu number
for that water is derived from the force field's `watermodels.dat` automatically,
so it need not be set by hand and is correct for each force field. See `CONFIG.md`.

## Environments

System preparation and MD production use separate environments:
- `gmx-env` — GROMACS (CPU), for system preparation
- `omm-env` — OpenMM (CUDA), for equilibration and production

## Install (one time)
```bash
cd ../shared && cp paths.sh.template paths.sh && vim paths.sh    # vim/nano/your editor; if not done
cd ../multitemp_aamd && ./install.sh      # builds tools/gmx-env (CPU) + tools/omm-env (CUDA)
```
Both environments are built under `tools/` by `install.sh`.

## Config

Edit `runs/<system>/<run_id>/config/sim.yaml`. New runs inherit
`config/sim.default.yaml`. Replace the old `temperatures` and `salt_conc` keys.

```yaml
temperature: 300
salt_concentrations: [0, 12.5, 50, 150, 300]
```

Use unique, nonnegative concentrations in mM. Fractional values are allowed.
For example, `12.5` creates `S_12.5`, and `50.0` uses the existing `S_50` directory.
GROMACS receives mol/L via
`genion -conc` and adds neutralizing ions separately via `-neutral`.
Zero requests neutralization only. Ion counts are discrete and depend on
the box volume. For later ionic strength estimates use the counts in
`system.top` and the appropriate box volume. The generated NVT and NPT
inputs and the OpenMM jobs use the same target temperature in kelvin.

Set `prod_ns` for the initial production length. Older configs can still use
`train_ns`. If both keys are present, `prod_ns` takes precedence.

To add points, append values and rerun setup and prep. Prep skips complete
systems. Use a fresh run ID for a different temperature, changed preparation
settings, different starting structures or migration from a temperature scan.
Rerun setup after changes to simulation lengths before launching extensions.

## Force fields
`forcefields/<name>.ff/` — add more here and point `forcefield:` at them.
Ships with `amber03ws.ff`.

## Run
```bash
# From multitemp_aamd/
RUN=../runs/MyProtein/MyProtein.yaml
ID=run_000
./setup.sh "$RUN" --run-id "$ID"
sbatch "../runs/MyProtein/$ID/multitemp_aamd/prep_array.sl"

# After the CPU array finishes
./launch_campaign.sh "$RUN" --run-id "$ID" --dry-run
./launch_campaign.sh "$RUN" --run-id "$ID"
```

## Running the full campaign

`launch_campaign.sh` is an **idempotent** launcher: re-run it periodically and it
submits only the runs that are neither finished nor already queued, converging to
all-finished.

```bash
./launch_campaign.sh ../runs/<system>/<system>.yaml           # submit all unfinished
./launch_campaign.sh ../runs/<system>/<system>.yaml --dry-run # show what it would do
```
Per rep_<i>/S_<mM>: skips if `simulation.finished` exists, skips if a job is in
the queue, otherwise submits `production.sl` (which resumes from
`state_latest.chk`). A per-run `.resubmit_count` guards against a broken run being
resubmitted forever (`--max-resubmit N`, default 20).

Thanks to the step-accounting in `run_production.py`, each run converges to
exactly `prod_ns` regardless of how many times it is interrupted or resumed.

## Joining trajectories

Each restart/resume writes a new `traj<N>.nc`, so an interrupted run leaves
`traj1.nc`, `traj2.nc`, ... in a production directory. After the campaign
finishes, join these into one continuous trajectory per `rep_<i>/S_<mM>/`:

```bash
./join_trajectories.sh ../runs/<system>/<system>.yaml [--run-id ID]
```

This trims frames that overlap across restart boundaries and writes
`traj_joined.nc` in each directory. The no-water trajectories include
ions, so atom counts may vary across salt points. Run `join_trajectories.sh` with
`--train` to write the `traj_train.nc` files AMINO expects. AMINO retains
only the protein for feature calculations. SPIB pools those features across
salt concentrations.
