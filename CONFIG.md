# Configuration reference

Every stage of IDPAnneal is driven by a YAML config file. This document
describes every key. Values shown are examples; edit them per system.

All configs are plain YAML. A commented-out key means the key is optional and
the stage falls back to a sensible default (or derives the value automatically
when run through a module's orchestrator script).

### Default, working copy, and record

Each module config exists in three forms:

| File | Tracked? | Purpose |
|------|----------|---------|
| `config/X.default.yaml` | yes | reference values; never edited in place |
| `config/X.yaml` | no (gitignored) | your working copy — edit this one |
| `<stage output>/X.used.yaml` | n/a | copy of the config that produced that output |
| `runs/<sys>/<rid>/run.used.yaml` | n/a | copy of the run file that produced that run |

The working copy is created from the default the first time a module runs, so a
fresh clone needs no setup step. Because it is gitignored, tuning a config for
one system never shows up as a repo change. The paths listed below are the
working copies.

To go back to the shipped values, delete the working copy and let the next run
recreate it:

```bash
rm learning_thermodynamics/config/amino.yaml   # recreated from amino.default.yaml
```

Contents:
- [Framework paths (`shared/paths.sh`)](#framework-paths)
- [Run files (`runs/<system>/<system>.yaml`)](#run-files)
- [Module 1 — conformation pool generation](#module-1)
- [Module 2 — clustering](#module-2)
- [Module 3 — all-atom MD across salt concentrations](#module-3)
- [Module 4 — learning thermodynamics (AMINO / SPIB / TM)](#module-4)
- [Module 5 — generation and backmapping](#module-5)

---

## Framework paths

`shared/paths.sh` holds the cluster-wide locations every module sources. Copy
the template and edit:

```bash
cd shared && cp paths.sh.template paths.sh && vim paths.sh   # vim, or nano / your editor
```

| Key | Meaning |
|-----|---------|
| `IDPANNEAL_ROOT` | The framework directory. Auto-detected; usually leave as-is. |
| `RUNS` | Where per-system outputs are written: `runs/<system>/<run_id>/<module>/`. Point this at large, fast, shared storage on your cluster. |
| `MAMBA_ROOT_PREFIX`, `MAMBA_BIN` | Your micromamba (or conda) root prefix and binary. Environments are built under each module's `tools/`. |
| `TMPDIR` | Temp dir for env builds (defaults to `$RUNS/tmp`). Point at large/fast storage; a small node-local `/tmp` can overflow during large conda/pip extraction. |
| `COLABFOLD_TAG`, `OPENMM_CUDA_VERSION` | Optional CUDA overrides for the module-1 install (leave empty to auto-detect). Set the OpenMM CUDA version at or below your driver's CUDA version. |

---

## Run files

A run file names one system and its inputs. Module orchestrators read it to
resolve the output location `runs/<system>/<run_id>/`.

```yaml
fasta: TDP43_CR.fasta          # sequence, relative to this file (module 1 input)

colabfold:
  msa_depths:                  # [max_seq, max_extra_seq] pairs; [] skips ColabFold
    - [8, 16]

cgmd: calvados                 # CG engine: calvados | hps-ss | empty to skip
# run_id: default              # output subdirectory; --run-id overrides it
```

The system name is **not** set here: it comes from the FASTA header, so
`>TDP43_CR` puts the outputs under `runs/TDP43_CR/<run_id>/`. Start from
`conformation_pool_generation/run.template.yaml`, which carries the full set of
keys with comments.

---

## Module 1
### conformation pool generation — `conformation_pool_generation/config/`

Generates a diverse starting pool of conformations (AlphaFold reduced-MSA
sampling + a coarse-grained simulation, backmapped to all-atom). See the module
README for the per-generator keys; the common ones are the MSA-depth sweep for
the AlphaFold sampling and the length/temperature of the coarse-grained run.

---

## Module 2
### clustering — `clustering/config/clustering.yaml`

Pools the conformations, selects collective variables, filters unphysical
frames, and clusters to pick representative initial structures.

| Key | Meaning |
|-----|---------|
| `cv_mode` | `target` (auto-tune to ~`cv_target` CVs) or `threshold` (fixed `cv_threshold`). |
| `cv_target` | Target number of collective variables in `target` mode. |
| `cv_threshold` | Fixed CV cutoff in `threshold` mode (inspect the CV histogram in the picking notebook first). |
| `n_init` | k-means restarts. |
| `cluster_method` | `kmeans`, `regular_space`, or `both`. |
| `n_clusters` | Number of representative structures to pick (the cluster centers that seed module 3). |
| filters | Steric-clash and peptide-bond distance cutoffs that drop unphysical frames (reported per source). |

---

## Module 3
### all-atom MD across salt concentrations — `runs/<system>/<run_id>/config/sim.yaml`

Takes the cluster centers and runs all-atom MD at fixed temperature and several added NaCl concentrations, with
GROMACS system preparation and OpenMM production.

| Key | Meaning |
|-----|---------|
| `forcefield` | Force field name (a directory under `forcefields/`): `amber03ws` (default), `amber03w-sc`, `amber99sbws`, `amber99sbws-stq`, `amber99sbws-STQp`, or `a99SBdisp`. |
| `water` | Water model written into the topology, e.g. `tip4p2005s` (scaled TIP4P/2005) or `tip4p2005`. |
| `water_select` | Water-model name (e.g. `tip4p2005s`). Its pdb2gmx menu number is derived from the force field's `watermodels.dat` automatically, so it need not be set by hand and is correct per force field. A bare number is also accepted. |
| `salt_concentrations` | Unique, nonnegative added NaCl concentrations in mM, e.g. `[0, 12.5, 50, 150]`. Neutralizing ions are additional. |
| `box_dist` | Minimum solute–box distance (nm). |
| `equil_ns` | Equilibration length (ns). |
| `prod_ns` | Initial production length per center and salt concentration (ns). |
| `temperature` | Shared target temperature (K) for GROMACS and OpenMM. |
| `save_water_dcd` | Also save the full system WITH water as DCD (large). `false` = only the no-water `.nc` (default). |
| `water_dcd_ns` | DCD frame interval in ns when `save_water_dcd` is true (default 10). |
| `save_xml_state` | Also save `state_latest.xml` (portable but ~doubles checkpoint size). `false` = binary `.chk` only (default). |

Production is restart-safe: a run resumes from its checkpoint and only
simulates the remaining steps toward `prod_ns`, so preemption on a shared
cluster does not lose or double-count sampling.

---

## Module 4
### learning thermodynamics

Three stages, each with its own config: **AMINO** → **SPIB** → **TM**.

### AMINO — `learning_thermodynamics/config/amino.yaml`

Reduces the many pairwise distances from the MD into a small, non-redundant set
of order parameters.

**Data location**
| Key | Meaning |
|-----|---------|
| `data_dir` | The module-3 MD output. Set via the orchestrator from the run file, or here/`--mt-dir`. |
| `out_dir` | Where AMINO writes its output. |
| `salt_concentrations` | Added NaCl concentrations in mM. Omit to use all tasks in `prep_tasks.tsv`. |

**Data layout** (adapts AMINO to how the trajectories are stored)
| Key | Meaning |
|-----|---------|
| `topology` | Topology in each `rep_<i>/S_<mM>/` directory (default `system.gro`). |
| `traj_glob` | Defaults to `traj_train.nc` from `join_trajectories.sh --train`. |
| `selection` | Matches the NetCDF atoms (`not water`). Only protein atoms enter AMINO. |

**Frame budget**
| Key | Meaning |
|-----|---------|
| `keep_frames` | Frames to keep per trajectory (first N). Sets the frames used downstream by SPIB. |
| `keep_ns` / `frames_per_ns` | Alternative to `keep_frames`, expressed in nanoseconds. |
| `cv_frames_per_traj` | For the CV-selection pass only, stride each trajectory down to ~this many frames (keeps the ranking cheap). |

**Features and CV selection**
| Key | Meaning |
|-----|---------|
| `atom_type` | `CA` or `CB` — which atoms form the pairwise-distance features. |
| `cv_mode` | **`target` (default)** auto-tunes the cutoff to ~`cv_target` features. `threshold` uses the fixed `cv_threshold` — set it only after inspecting the CV histogram in the picking notebook. |
| `cv_target` | Target feature count in `target` mode (default ~500). |
| `cv_threshold` | Fixed cutoff in `threshold` mode (commented out by default). |

**AMINO**
| Key | Meaning |
|-----|---------|
| `amino_n` | Maximum number of order parameters to select (AMINO may select fewer). |
| `amino_bins`, `amino_kde_bandwidth` | Internals of AMINO's mutual-information estimate. |

**Correlation pruning (optional)**
| Key | Meaning |
|-----|---------|
| `ignore_correlated_feats` | If true, drop order parameters correlated above `corr_threshold` after AMINO. |
| `corr_threshold` | The correlation cutoff for the above. |

### SPIB — `learning_thermodynamics/config/spib.yaml`

Learns a low-dimensional reaction coordinate and metastable states from the
AMINO order parameters.

**Input/output**
| Key | Meaning |
|-----|---------|
| `amino_colvar_dir` | AMINO's output (the order-parameter time series + scaling). |
| `out_dir` | Where SPIB writes labels, its config, the manifest, and the trained model. |
| `salt_concentrations` | Optional subset of added NaCl concentrations in mM. Defaults to all concentrations in `amino_provenance.json`. |

**Initial state labels** (SPIB is bootstrapped with PCA + k-means labels)
| Key | Meaning |
|-----|---------|
| `pca_n_comp` | PCA dimensions before clustering. |
| `num_init_labels` | Number of initial states; SPIB refines these down during training. |
| `random_seed` | Reproducibility of the PCA/k-means. |

**SPIB hyperparameters** (the `spib:` block)
| Key | Meaning |
|-----|---------|
| `dt` | Time-delay / lag in frames. Sets the timescale of the learned states. List syntax sweeps multiple lags. |
| `d` | Reaction-coordinate (bottleneck) dimension — e.g. `2` for a 2D latent space. |
| `encoder_type` | `Linear` or `Nonlinear`. |
| `neuron_num1`, `neuron_num2` | Hidden-layer sizes. |
| `batch_size`, `learning_rate` | Training basics. |
| `beta` | Information-bottleneck strength. Higher compresses harder (fewer states); the main knob for the number of states. |
| `threshold`, `patience`, `refinements` | Convergence control: a refinement round ends when the state-population change stays under `threshold` for `patience` checks; `refinements` rounds are done. |
| `lr_scheduler_step_size`, `lr_scheduler_gamma` | Learning-rate decay. |
| `log_interval` | Logging frequency. |
| `seed` | Training seed. |
| `UpdateLabel` | Let SPIB refine state labels during training (core of the method). |
| `SaveTrajResults` | Write the per-trajectory representations/labels/populations (consumed by TM and the analysis). |

### TM — `learning_thermodynamics/config/tm.yaml`

Trains a salt-conditioned diffusion model over the SPIB latent space at a fixed MD temperature.

**Input/output**
| Key | Meaning |
|-----|---------|
| `spib_dir` | The SPIB output (representations + manifest). Set by the orchestrator. |
| `out_dir` | Where the trained model and metadata are written. |
| `file_suffix` | SPIB representation suffix. The prefix comes from `promoted.json`. |

**Conditioning**
| Key | Meaning |
|-----|---------|
| `fixed_prior_variance` | Positive variance shared by every salt concentration (default 1). |
| `salt_tilt_min`, `salt_tilt_max` | Gaussian means at the lowest and highest retained NaCl concentrations (defaults −1 and +1). Intermediate concentrations interpolate linearly in mM. One concentration gives zero tilt. |
| `perturb_scale` | Noise on the explicit variance channel only (default 0). The prior variance stays fixed. |
| `strict` | **`true` (default)** hard-fails if any trajectory listed in the manifest is missing from disk, guaranteeing the complete dataset is used. `false` skips missing files with a warning (tolerant of incomplete/uneven data). |

**Training**
| Key | Meaning |
|-----|---------|
| `epochs` | Training epochs. |
| `train_batch_size`, `learning_rate` | Training basics. |
| `model_dim` | Model width (capacity). |
| `num_resolutions` | Model depth. |
| `diffusion_timesteps` | Number of diffusion steps. |
| `seed` | Training seed. Generation uses the same seed(s). |
| `checkpoint_id` | Checkpoint filename prefix. |
| `checkpoint_interval` | Save a numbered checkpoint every N epochs (plus a rolling latest); 0 keeps only the latest. |

---

## Module 5
### generation and backmapping — `generation_and_backmapping/config/generation.yaml`

Generates new latent-space samples from the trained TM model and backmaps them
to real structures by nearest-neighbour matching against the MD reference.

**Reference build** (`training.pkl` / `validation.pkl`)
| Key | Meaning |
|-----|---------|
| `md_layout` | How the MD is stored: `framework` (per-temperature subdirectories) or `legacy`. |
| `traj_name` | Production trajectory filename. |
| `topology` | Topology filename. |
| `md_selection` | Selection that matches the trajectory atom count. |
| `protein_selection` | Atoms used for the observables (rg/dssp/e2e). |
| `keep_frames` | Frame cap per trajectory (aligns with the SPIB frames). |
| `amino_features`, `amino_scaling_dir` | For the validation reference only: the AMINO features + scaling, used to project new MD through the trained SPIB. Derived automatically when omitted. |

**Generation**
| Key | Meaning |
|-----|---------|
| `seeds` | Which trained TM seed models to sample (the same seeds used in training). One output pickle per seed. |
| `num_samples` | Samples to generate per temperature. |
| `sample_batch_size` | Generation batch size. |
| `control_strength` | Conditioning strength during sampling. |
| `sample_temperatures` | Temperatures to generate at. Omit to use the MD training temperatures; add more to interpolate/extrapolate. |
| `sample_pressures` | Pressures to generate at (single value for constant-pressure data). |

**Backmapping**
| Key | Meaning |
|-----|---------|
| `backmap_max_distance` | Latent-space acceptance cutoff. A generated sample is accepted if its nearest reference frame is within this distance. |
| `emit_structures` | If true, also write the matched frames as a structure trajectory per temperature. |

---

## Common tuning knobs

The keys most often changed per system:

- **AMINO**: `cv_target` (feature count), `amino_n` (order-parameter count)
- **SPIB**: `dt` (lag/timescale), `d` (latent dimension), `beta` (compression → number of states)
- **TM**: `epochs`, `fixed_prior_variance`, `salt_tilt_min`/`max`, `model_dim`
- **Generation**: `sample_temperatures` (which temperatures to generate), `num_samples`, `backmap_max_distance`
