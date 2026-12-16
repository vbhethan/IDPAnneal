# IDPAnneal run schema

A **run** is identified by `(system, run_id)` and flows through the modules.
All module outputs live under one tree so each module finds the previous one's
results predictably:

```
runs/<system>/<run_id>/<module>/
```

- `<system>`  : protein name (FASTA header), e.g. `AAQAA3`
- `<run_id>`  : experiment id. `default` if unspecified; a user name
                (`test_calvados2`); or a timestamp via `--run-id auto`
                (`20261023_143022`).
- `<module>`  : one of
    - `conformation_pool/`        (module 1: conformation_pool_generation)
    - `clustering/`               (module 2)
    - `multitemp_aamd/`           (module 3)
    - `learning_thermodynamics/`  (module 4)
    - `generation_and_backmapping/` (module 5)

## Per-module output contracts (what each stage produces and the next consumes)

Each stage reads the previous stage's output from the shared tree and writes its
own. The key deliverables:

**Module 1 — conformation_pool/** (the all-atom conformational pool)
```
conformation_pool/
  AF2_rMSA/<depth>/AF2sample.dcd + AF2sample_top.pdb   (per MSA depth, e.g. 8_16/)
  calvados/traj_AA.dcd           + top_AA.pdb
  hps_ss/traj_AA.dcd             + top_AA.pdb
```
All generators produce all-atom `traj_AA.dcd` + topology. With `STANDARDIZE=1`
they share one amber14 all-atom topology.

**Module 2 — clustering/** (representative initial structures)
```
clustering/
  selected_structures/cc_*.pdb        (cluster-center structures that seed module 3)
  (CV selection + clustering diagnostics)
```

**Module 3 — multitemp_aamd/** (all-atom MD across added NaCl concentrations)
```
multitemp_aamd/
  rep_<i>/S_<mM>/traj*.nc           (production segments; traj0 = equilibration)
  rep_<i>/S_<mM>/traj_joined.nc     (continuous trajectory, after join_trajectories.sh)
  rep_<i>/S_<mM>/system.gro, system.top  (per-condition coordinates and topology)
```
Restarts write successive traj<N>.nc; `join_trajectories.sh` stitches them into
`traj_joined.nc`, which the learning stage reads (falling back to raw traj*.nc).

**Module 4 — learning_thermodynamics/** (order parameters, states, generative model)
```
learning_thermodynamics/
  amino/   selected order parameters + colvar_<i>_<T>.npy + scaling
  spib/    reaction coordinate, metastable states, tm_manifest.json, SPIB/
  tm_seed<seed>/  models/ + outputs/training/run_metadata.pt   (the module-4 -> 5 contract)
```

**Module 5 — generation_and_backmapping/** (generated + backmapped ensembles)
```
generation_and_backmapping/
  training.pkl                        (MD reference: observables + RC values)
  idpanneal_<seed>.pkl                (generated, backmapped ensemble per added NaCl concentration in mM)
  samples_seed<seed>/                 (samples.json + S_<mM>/samples_idx=<i>.npz)
```

## Collision policy

- Output dir absent -> create and run.
- Output dir exists and non-empty -> **stop with a warning** (no overwrite).
- `--force` -> replace ONLY the selected stage's outputs.
- Overwriting a stage whose outputs feed later modules prints a **staleness
  warning** naming the downstream dirs that exist; it does NOT delete them.
