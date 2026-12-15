# IDPAnneal

> This branch replaces the original multi-temperature MD step with a fixed-temperature [NaCl scan](multitemp_aamd/README.md). AMINO, SPIB and ThermoMaps training support the salt scan. Stage 5 still expects temperature scans and needs to be updated.

IDPAnneal is an end-to-end framework for predicting temperature-dependent,
state-resolved ensembles of intrinsically disordered proteins (IDPs). The
workflow has five stages:

1. **Pool generation** — a suite of physics- and AI-based methods (CALVADOS2,
   HPS-SS, AF2-rMSA) generates a broad pool of candidate structures that,
   regardless of individual physical fidelity, collectively span the rugged IDP
   energy landscape. New methods can be added to the suite.
2. **Clustering** — the structures are clustered into a compact set of
   representative conformations.
3. **Multi-temperature MD** — each representative seeds short all-atom MD
   simulations at several temperatures, broadening access to poorly sampled
   basins and providing the thermodynamic contrast needed to learn
   temperature-dependent state populations.
4. **Learning thermodynamics** — features from these simulations train SPIB,
   which identifies the metastable states and the slow degrees of freedom; the
   generative model (Thermodynamic Maps, TM) is then trained in this
   low-dimensional latent space rather than in high-dimensional coordinates,
   for efficiency.
5. **Generation + backmapping** — the trained TM model generates samples at
   arbitrary temperatures, which are backmapped to fully atomistic structures,
   yielding thermodynamically weighted, state-resolved ensembles at
   out-of-distribution temperatures and enhancing sampling at the training
   temperatures.

The underlying TM model (exponentially tilted Thermodynamic Maps) also supports
pressure and chemical potential, so the framework extends to other environmental
variables; any suitable latent-to-structure reconstruction method can be used
for backmapping.

![IDPAnneal workflow](docs/fig1_idpanneal.png)

*The IDPAnneal workflow: (A) build an initial conformation pool (CG-MD + AF2-rMSA),
(B) select representative structures by clustering, (C) run multi-temperature
all-atom MD, (D) learn the thermodynamics (AMINO feature reduction, SPIB latent
space, Thermodynamic Maps generative model), (E) generate atomistic ensembles at
any temperature via nearest-neighbour backmapping, with (F) validation MD and
(G) ensemble-level evaluation.*

## Pipeline

```
sequence
  |
  v  (1) conformation pool generation      diverse starting conformations
  |
  v  (2) clustering                         representative initial structures
  |
  v  (3) multi-temperature all-atom MD      equilibrium sampling across temperatures
  |
  v  (4) learning thermodynamics            order parameters -> reaction coordinate
  |          AMINO -> SPIB -> ThermoMaps     -> metastable states -> generative model
  |
  v  (5) generation and backmapping         new ensembles at any temperature,
             sample -> backmap                mapped back to structures
```

| # | Module | Input | Output |
|---|--------|-------|--------|
| 1 | `conformation_pool_generation` | sequence | diverse conformational pool |
| 2 | `clustering` | pool | representative initial structures |
| 3 | `multitemp_aamd` | initial structures | multi-temperature all-atom MD |
| 4 | `learning_thermodynamics` | MD trajectories | reaction coordinate, states, generative model |
| 5 | `generation_and_backmapping` | generative model | generated + backmapped ensembles |

An optional **`example/`** folder provides analysis notebooks that compare a
generated ensemble against the training MD and an independent longer validation
MD (radius of gyration, secondary structure, free-energy surface, state
populations).

## How a run flows through the framework

Work is organized by **run**: a `(system, run_id)` pair. Every module writes its
output to a shared tree, so each stage reads the previous stage's output by
convention:

```
runs/<system>/<run_id>/
  conformation_pool/
  clustering/
  multitemp_aamd/
  learning_thermodynamics/   amino/  spib/  tm/
  generation_and_backmapping/
```

Each run also keeps its own `config/` (one YAML per stage), copied from the
module defaults when the run is created and edited to tune that run:

```
runs/<system>/<run_id>/
  config/                    per-run stage configs (edit these)
  conformation_pool/  clustering/  multitemp_aamd/
  learning_thermodynamics/   amino/  spib/  tm/
  generation_and_backmapping/
```

Create a system and its first run with `new_run.sh`, and add further runs with
`init_run.sh`. Each module's orchestrator then takes the **system file** (a short
YAML naming the FASTA and the module-1 choices) plus `--run-id`, and resolves the
run's paths and `config/` automatically.

## Repository layout

```
IDPAnneal/
  README.md                       this file
  CONFIG.md                       complete configuration reference
  new_run.sh                      create a system and its first run
  init_run.sh                     add a run to an existing system
  shared/
    paths.sh.template             framework-wide locations (copy to paths.sh)
  conformation_pool_generation/   module 1
  clustering/                      module 2
  multitemp_aamd/                 module 3
  learning_thermodynamics/        module 4  (amino/ spib/ tm/)
  generation_and_backmapping/     module 5
  example/                     analysis notebooks (not a pipeline stage)
  runs/<system>/<run_id>/<module>/  all per-run outputs
```

## Requirements

- Linux with an NVIDIA GPU (CUDA). The GPU stages (MD production, model
  training, generation) require it; the CPU stages (featurization, clustering,
  analysis) do not.
- [micromamba](https://mamba.readthedocs.io/) (recommended, and what the install
  was tested with) or conda, for building the per-module environments. If you have
  only conda, point `MAMBA_BIN` at your `conda` binary — the scripts use the shared
  `create -p` / `run -p` / `install -p` interface both provide. If you have
  neither, Installation step 0 below shows how to install micromamba.
- A SLURM scheduler is assumed by the provided batch scripts, but every stage
  can also be run directly (the batch scripts simply call the same orchestrators).

The framework is cluster-agnostic: all site-specific locations live in one file
(`shared/paths.sh`), and the SLURM scripts use standard directives you adjust
for your partitions and account.

## Installation

```bash
# 0. if you do not already have micromamba (or conda), install micromamba --
#    a single self-contained binary, no root needed. Two ways:
#
#    (a) manual extract to a location you choose (recommended on HPC: use
#        project/scratch space, not a quota-limited home):
mkdir -p <prefix>/bin
curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C <prefix> bin/micromamba
<prefix>/bin/micromamba --version
#
#    (b) the official installer (interactive; prompts for location + shell init):
#        "${SHELL}" <(curl -L micro.mamba.pm/install.sh)

git clone <repository-url> IDPAnneal
cd IDPAnneal

# 1. set your cluster's locations
cd shared && cp paths.sh.template paths.sh && vim paths.sh   # vim, or nano / your editor
#    set MAMBA_BIN=<prefix>/bin/micromamba (required).
#    (if you already have conda, point MAMBA_BIN at your conda binary instead)
#    RUNS defaults to <repo>/runs; set it to large storage if runs/ shouldn't live in the repo.
#    Optional: COLABFOLD_TAG / OPENMM_CUDA_VERSION if you need to pin CUDA builds.
cd ..

# 2. build each module's environment (once per module). The lighter modules
#    first, then conformation_pool_generation last (its ColabFold step needs a
#    container runtime and is the slowest).
cd clustering              && ./install.sh && cd ..
cd multitemp_aamd          && ./install.sh && cd ..
cd learning_thermodynamics && ./install.sh && cd ..   # builds the shared idp-env
#    (module 5, generation_and_backmapping, reuses this idp-env)

# 3. conformation_pool_generation -- two separate installers:
cd conformation_pool_generation
./install_cg.sh                                       # CALVADOS + cg2all + HPS-SS (no container needed)
module load apptainer 2>/dev/null                     # ColabFold needs a container runtime
./install_colabfold.sh                                # ColabFold (container + AF2 weights)
cd ..
#    ./install.sh in this module runs both; run them separately to skip ColabFold
#    on clusters without a container runtime.
```

Each `install.sh` builds a self-contained environment under that module's
`tools/` directory, so modules do not interfere with each other. Modules 4 and 5
share a single environment (`idp-env`).

**Install-time notes (HPC):**
- The `install.sh` scripts build environments from conda-forge (and pytorch/nvidia
  for the GPU env), using `--override-channels` so only the named channels are
  used — a fresh micromamba otherwise falls back to the Anaconda default channel,
  which can stall the solve.
- Environment builds need internet. On clusters where compute nodes have no
  outbound access, run `install.sh` on a login node (or a node that can reach
  conda-forge); the SLURM jobs that follow run on compute/GPU nodes and need no
  internet.
- On login nodes with tight memory limits, the large GPU env build can be killed
  mid-link. If that happens, retry with `SPLIT_BUILD=1 ./install.sh`, which builds
  it in two smaller transactions (light packages, then PyTorch), or build on a
  compute/interactive node with more memory.
- The ColabFold generator (module 1) needs an Apptainer/Singularity container
  runtime on PATH (on module-based clusters, `module load apptainer`).

## Running the pipeline

Create a system and its first run from a FASTA, then run each module's
orchestrator against the system file with `--run-id`:

```bash
# create a system (named from the FASTA header) + its first run (run_000)
./new_run.sh MyProtein.fasta --msa-depths "8,16" --cgmd calvados
#   -> runs/MyProtein/{MyProtein.fasta, MyProtein.yaml}, and run_000/config/
#   omit --msa-depths to skip ColabFold; omit --cgmd to skip the CG half
./init_run.sh runs/MyProtein/MyProtein.yaml            # a further run -> run_001/config/
RUN=runs/MyProtein/MyProtein.yaml ; ID=run_000

# 1. conformation pool   (stage: colabfold | cgmd | all; default all)
conformation_pool_generation/run_pool.sh $RUN --run-id $ID all            # inline
#   add --submit to run it as a GPU batch job (log -> the run's conformation_pool/)

# 2. clustering
clustering/run_clustering.sh $RUN --run-id $ID

# 3. Fixed-temperature NaCl scan
multitemp_aamd/setup.sh $RUN --run-id $ID                     # build rep_*/S_*/
sbatch runs/MyProtein/$ID/multitemp_aamd/prep_array.sl        # GROMACS prep; setup.sh prints this path
multitemp_aamd/launch_campaign.sh $RUN --run-id $ID           # submit + resume production
multitemp_aamd/join_trajectories.sh $RUN --run-id $ID --train # traj_train.nc (then without --train for traj_joined.nc)

# 4. learning thermodynamics (temperature data only)
learning_thermodynamics/amino/run_amino.sh   $RUN --run-id $ID             # AMINO
learning_thermodynamics/spib/run_spib.sh     $RUN --run-id $ID             # SPIB: trains every lag under screening_dt/
learning_thermodynamics/spib/promote_spib.sh $RUN --run-id $ID --from screening_dt/dt_10   # choose one
learning_thermodynamics/tm/run_tm.sh         $RUN --run-id $ID --seed 42 --submit          # ThermoMaps

# 5. generation and backmapping
generation_and_backmapping/run_reference.sh  $RUN --run-id $ID                     # training.pkl
generation_and_backmapping/run_generation.sh $RUN --run-id $ID --seeds 42 --submit # TM samples
generation_and_backmapping/run_backmap.sh    $RUN --run-id $ID --seeds 42          # idpanneal_42.pkl
```

The system name comes from the FASTA header, not from the run file or its name:
`>MyProtein` puts the outputs under `runs/MyProtein/<run_id>/`. Every module
resolves that same path from the run file, which is how each one finds the
previous module's output.

`launch_campaign.sh` is idempotent and only submits production: re-run it to
pick up runs that died, and it skips anything finished or already queued. It
requires `setup.sh` and the prep array to have run first.

### What a run directory records

Each run carries both its live configs and a snapshot of what produced each
output:

```
runs/MyProtein/<run_id>/
├── config/                        the live per-run configs (edit to tune the run)
│   ├── colabfold.yaml  calvados.yaml  hpsss.yaml  clustering.yaml  sim.yaml
│   └── amino.yaml  spib.yaml  tm.yaml  generation.yaml
├── run.used.yaml                  the system file this run was launched with
├── conformation_pool/
│   ├── colabfold.used.yaml        the config that stage actually read
│   └── calvados.used.yaml
└── ...
```

`config/` is what the next stage will read; each `*.used.yaml` is the snapshot a
stage copied beside its output. They differ only if a config is edited between
two stages of the same run, so the settings behind a result stay recoverable.

Each module's README documents its specific inputs, outputs, configuration, and
batch-submission script. All configuration keys are described in
[`CONFIG.md`](CONFIG.md).

## Configuration

Behaviour is controlled entirely by YAML config files plus the system file.
Nothing is hard-coded per system. Each run's configs live in
`runs/<system>/<run_id>/config/` (copied from the module `config/*.default.yaml`
at run creation); edit those to tune a run. See [`CONFIG.md`](CONFIG.md) for a
complete reference; the keys most often tuned per system are:

- **AMINO** — the number of collective variables and order parameters
- **SPIB** — the lag time, latent dimension, and information-bottleneck strength
  (which sets the number of metastable states)
- **ThermoMaps** — training epochs, fixed prior variance and salt tilt range
- **Generation** — which temperatures to generate at and how many samples


## References

The framework integrates established methods and tools; please cite the relevant
work when using IDPAnneal. Full BibTeX entries are in [`references.bib`](references.bib).

**Conformational pool generation (module 1)**
- AlphaFold2 — Jumper et al., *Nature* (2021) [`jumper2021highly`]
- AF2-rMSA (reduced-MSA conformational sampling) — Del Alamo et al., *eLife*
  (2022) [`del2022sampling`]
- ColabFold — Mirdita et al., *Nature Methods* (2022) [`mirdita2022colabfold`]
- CALVADOS — Tesei & Lindorff-Larsen, *Open Res. Eur.* (2023) [`tesei2023improved`];
  Tesei et al., *PNAS* (2021) [`tesei2021accurate`]
- cg2all backmapping — Heo & Feig, *Structure* (2024) [`heo2024one`]
- HPS-SS coarse-grained model — Rizuan et al., *JCIM* (2022) [`rizuan2022developing`],
  run with HOOMD-blue — Anderson et al., *Comput. Mater. Sci.* (2020) [`anderson2020hoomd`]

**Multi-temperature all-atom MD (module 3)**
- OpenMM — Eastman et al., *PLoS Comput. Biol.* (2017) [`eastman2017openmm`]
- GROMACS — Páll et al., *J. Chem. Phys.* (2020) [`pall2020heterogeneous`]
- Protein force fields — this work uses Amber03ws (Best et al., *JCTC* 2014
  [`best2014balanced`]) and Amber03wsc (Phan et al., *Nat. Commun.* 2025
  [`phan2025optimized`]). Several other Amber force fields for disordered proteins
  are included as options and can be selected or extended:
  Amber99SBws [`best2014balanced`], Amber99SBws-STQp [`phan2025optimized`],
  Amber99SBws-stq (Tang, Fawzi & Mittal, *JPCB* 2020 [`tang2020refining`]), and
  a99SB-disp (Robustelli et al., *PNAS* 2018 [`robustelli2018developing`])
- Ion parameters — Luo & Roux, *JPCL* (2010) [`luo2010simulation`]
- TIP4P/2005 water — Abascal & Vega, *J. Chem. Phys.* (2005) [`abascal2005general`]

**Learning thermodynamics (module 4)**
- AMINO — Ravindra, Smith & Tiwary, *Mol. Syst. Des. Eng.* (2020) [`ravindra2020automatic`]
- SPIB — Wang & Tiwary, *J. Chem. Phys.* (2021) [`wang2021state`]
- Thermodynamic Maps — Wang, Herron & Tiwary, *PNAS* (2022) [`wang2022from`];
  Herron et al., *PNAS* (2024) [`herron2024inferring`]
- Exponentially tilted Thermodynamic Maps (temperature, pressure, chemical
  potential) — Lee et al., *Nat. Commun.* (2026) [`lee2026predicting`]
- AlphaFold2-RAVE / af2rave (feature and filtering methods) — Vani et al., *JCTC*
  (2023) [`vani2023af2rave`]; Teng et al., *Digital Discovery* (2025) [`teng2025af2rave`]

**Analysis and underlying methods**
- MDTraj — McGibbon et al., *Biophys. J.* (2015) [`mcgibbon2015mdtraj`]
- DSSP secondary structure — Kabsch & Sander, *Biopolymers* (1983) [`kabsch1983dictionary`]
- Denoising diffusion probabilistic models — Ho et al. (2020) [`ho2020denoising`]


## License

IDPAnneal is released under the MIT License (see [`LICENSE`](LICENSE)). The
framework integrates third-party tools — AMINO and af2rave, SPIB, and
Thermodynamic Maps (Tiwary group); CALVADOS; cg2all; ColabFold/AlphaFold2 —
each of which retains its own license and terms; see the respective projects.
