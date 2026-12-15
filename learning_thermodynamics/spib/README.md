# SPIB — learning thermodynamics, stage 2

State Predictive Information Bottleneck (SPIB) learns a low-dimensional reaction
coordinate and a set of metastable states from the AMINO order parameters.

## Inputs and outputs

```
Input:  runs/<system>/<run_id>/learning_thermodynamics/amino/
Output: runs/<system>/<run_id>/learning_thermodynamics/spib/
          pca_labels/       initial state labels (PCA + k-means), shared by all lags
          tm_manifest.json  fixed temperature and trajectory-to-salt mapping
          screening_dt/     one dt_<N>/ per lag: SPIB/, config.ini, state_count.txt,
                            figures; summary.txt lists dt | states
          SPIB/             the promoted model (after promote_spib.sh)
          config.ini  promoted.json   which lag was promoted, its file_prefix, states
```

AMINO supplies `amino_provenance.json` and
`spib_inputs/colvar_<center>_S_<mM>.npy`. Set `salt_concentrations` in
the run's `config/spib.yaml` to select a subset, e.g. `[0, 12.5, 100]`.
By default SPIB uses every concentration in AMINO's provenance. It sorts
numerically by added NaCl concentration and then center ID. PCA and k-means
use pooled features. SPIB learns one shared representation while keeping
trajectory boundaries intact.

## Running

```bash
./run_spib.sh <system-file> --run-id ID                 # screen every lag, then promote
./run_spib.sh <system-file> --run-id ID --prep-only     # shared prep only (CPU)
./run_spib.sh <system-file> --run-id ID --no-analysis   # screen without per-lag figures
./run_spib.sh <system-file> --run-id ID --screen-beta   # also scan beta at the first lag
./promote_spib.sh <system-file> --run-id ID --from screening_dt/dt_<N>   # from a screening scan
./promote_spib.sh <system-file> --run-id ID --in-place --prefix t=<N>    # adopt a model already in spib/SPIB
```

Preparation (the shared PCA-KMeans labels and `tm_manifest.json`) runs on CPU.
`run_spib.sh` then lays out one `screening_dt/dt_<N>/` per lag in `spib.yaml`'s
`dt` list and submits a single GPU job that trains and (unless `--no-analysis`)
analyses each in turn, writing `screening_dt/summary.txt`. `analyze_spib.py`
produces the per-lag diagnostics: the reaction-coordinate space coloured by
state, the free-energy surface, the number of occupied states, and the
free energy grouped by added NaCl in mM (`free_energy_per_salt.png`).
Each screening directory gets a local manifest matching its `config.ini`.
The older `spib_prep.ipynb` illustrates the temperature workflow.

Promotion is explicit, never automatic. `promote_spib.sh --from
screening_dt/dt_<N>` copies that lag's model to `spib/SPIB`, derives its
`file_prefix` from the model's own filenames, reads its state count, writes
`promoted.json` (`from`, `dt`, `beta`, `states`, `file_prefix`), and stamps the
prefix into `tm_manifest.json`. TM and module 5 read `promoted.json`.

`--in-place` records a model already sitting in `spib/SPIB` rather than copying
one from a screening dir. When `spib/SPIB` holds several models, `--prefix SUBSTR` (a unique
substring such as `t=100` or `b=0.0001`) selects one; match it to the lag the
run's TM was trained on (the `file_prefix` in its `tm.used.yaml`).

## Configuration

The run uses `config/spib.yaml`. The main keys are the lag time (`dt`), the
reaction-coordinate dimension (`d`), and the information-bottleneck strength
(`beta`, which controls how many metastable states are resolved). The number of
initial states (`num_init_labels`) is refined downward during training. See
`CONFIG.md` for the full list.

## Outputs for the next stage

The manifest records `condition` as `salt_concentration` and copies
`temperature_K` from AMINO. Each entry in `trajectories` maps a zero-based
`traj` index to `center`, `salt_mM` and the AMINO input basename (`file`).
The index follows `config.ini` and identifies the promoted model's
`traj<k>_mean_representation0.npy` using the prefix in `promoted.json`.
Concentrations stay in physical units. The ThermoMaps loader still needs
to be adapted to this manifest before training on the salt scan.
