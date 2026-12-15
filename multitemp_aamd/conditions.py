"""Validate the salt scan before staging jobs or reusing checkpoints."""
from decimal import Decimal
import math
from pathlib import Path
import sys

import yaml


def conditions(config):
    salts = config.get("salt_concentrations")
    temp = config.get("temperature")
    if "salt_conc" in config or "temperatures" in config:
        raise SystemExit("Replace salt_conc and temperatures with salt_concentrations (mM) and temperature (K) in sim.yaml")
    if (not isinstance(salts, list) or not salts
            or any(type(s) not in (int, float) or not math.isfinite(s) or s < 0 for s in salts)
            or len(set(salts)) != len(salts)):
        raise SystemExit("salt_concentrations must be a nonempty list of unique finite nonnegative numbers (mM)")
    if type(temp) not in (int, float) or not math.isfinite(temp) or temp <= 0:
        raise SystemExit("temperature must be a positive number (K)")
    return temp, salts


if __name__ == "__main__":
    cfg, snapshot = map(Path, sys.argv[1:])
    config = yaml.safe_load(cfg.read_text())
    temp, salts = conditions(config)
    if snapshot.exists():
        previous = yaml.safe_load(snapshot.read_text())
        prep_keys = ("temperature", "forcefield", "water", "water_gmx", "box_dist",
                     "ff_select", "water_select")
        if any(previous.get(key) != config.get(key) for key in prep_keys):
            raise SystemExit("Use a new run ID for changed system preparation or temperature.")
        if not set(previous.get("salt_concentrations", [])).issubset(salts):
            raise SystemExit("Use a new run ID to remove salt points.")
    # Keep directory and job names stable for equivalent inputs like 50 and 50.0.
    labels = [str(int(s)) if s == int(s) else format(Decimal(str(s)), "f") for s in salts]
    print(temp, *labels)
