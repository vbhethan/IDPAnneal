# ThermoMaps — learning thermodynamics, stage 3

ThermoMaps (TM) learns a distribution over SPIB coordinates at each added
NaCl concentration in a fixed-temperature MD campaign. [Module 5](../../generation_and_backmapping/README.md)
uses these checkpoints for salt-conditioned sampling and backmapping.

## Salt conditioning

The loader standardizes SPIB coordinates across all retained frames. For
each concentration `c` in mM it uses the same Gaussian mean on each latent
coordinate and the same variance at every concentration.

```text
mean(c) = salt_tilt_min + (salt_tilt_max - salt_tilt_min) * (c - c_min) / (c_max - c_min)
variance = fixed_prior_variance
```

The defaults map the lowest and highest training concentrations to −1 and
+1 with variance 1. A single training concentration gives zero mean.
This linear map is a model encoding of added NaCl. The MD temperature in
kelvin is retained as metadata. The existing expTM API calls the variance
`temperatures` and the mean `pressures`.

### NOTE: Future joint temperature and salt scans
This branch hardcodes single temperature. In future, for simultaneous T and mu change, will need to revist the configuration flow

## Inputs and outputs

```
Input:  runs/<system>/<run_id>/learning_thermodynamics/spib/
          (per-trajectory representations + tm_manifest.json)
Output: runs/<system>/<run_id>/learning_thermodynamics/tm_seed<seed>/
          models/                          trained checkpoints
          outputs/training/run_metadata.pt  normalization, salt scaling,
                                            and model configuration
```

`run_metadata.pt` includes `training_salts_mM`, `temperature_K`, retained
trajectory entries, variance and tilt bounds, latent normalization and model
settings. Sampling applies `scale_salt` with the saved training
extrema even when requesting a subset or interpolating.

## Running

```bash
tm/run_tm.sh <system-file> --run-id ID --seed 42 --submit
```

Promote a SPIB model before training. For each `traj` in `tm_manifest.json`,
the loader reads `salt_mM` and loads `SPIB/<prefix>traj<k><suffix>` using
the prefix from `promoted.json`. The manifest's `file` identifies the original
AMINO input. An optional `--spib-prefix` must agree with the promoted model.

## Configuration

Set `fixed_prior_variance`, `salt_tilt_min` and `salt_tilt_max` in the run's
`config/tm.yaml`. Existing configs without these keys use the defaults above.
The old temperature scaling bounds are ignored for salt training. The
standalone positional grid interface remains available without `--manifest`.

By default `strict: true` requires every representation. With `strict: false`,
missing files are skipped with a warning and the tilt range is fitted to
the remaining concentrations. See `CONFIG.md` for training settings.
