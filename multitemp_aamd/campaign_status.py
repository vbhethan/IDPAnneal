#!/usr/bin/env python3
"""Status of a salt-dependent MD production/extension campaign.

Lives in multitemp_aamd/. Reports, per run, how many (rep, salt concentration) cells
have reached each stage, how many are running/pending, and a rep x salt concentration
table of each trajectory length (ns). Read-only; submits nothing.

Length and stage are read per (rep, salt concentration) cell and shown as a rep x
salt concentration table plus a summary.

Stage markers (authoritative; written by the jobs):
  simulation.finished            base production reached prod_ns
  extension_<N>.finished         a staged extension reached N ns (total_ns at that stage)
These form a chain, e.g. simulation.finished (200) -> extension_500.finished (500)
-> extension_750.finished (750). The script discovers every extension_<N> present.

Length (ns) is measured from the protein-subset NetCDF frame counts:
  traj_joined.nc present -> its frames + any traj<N>.nc newer than it
  else                   -> sum of all traj<N>.nc segments   (traj0 is equilibration, excluded)
frames x ns-per-frame (default 0.05). -t in production/extend is the cumulative
target, so this total is the trajectory's current length.

Run in an env with netCDF4 (e.g. the MD env):
  "$MAMBA_BIN" run -p multitemp_aamd/tools/omm-env \
      python campaign_status.py --mt <run>/multitemp_aamd [--target 750]
"""
from decimal import Decimal
import argparse, os, glob, re, subprocess, getpass
from netCDF4 import Dataset


def nframes(p):
    try:
        with Dataset(p) as nc:
            return nc.dimensions["frame"].size
    except Exception:
        return 0


def read_prod_ns(mt):
    """Initial production target from the run's config/sim.yaml (the simulation.finished
    length), by a plain regex so no yaml dependency is needed. None if unreadable."""
    cfg = os.path.join(os.path.dirname(mt), "config", "sim.yaml")
    try:
        legacy = None
        for line in open(cfg):
            m = re.match(r"\s*(prod_ns|train_ns)\s*:\s*([0-9.]+)", line)
            if m:
                if m.group(1) == "prod_ns":
                    return float(m.group(2))
                legacy = float(m.group(2))
        return legacy
    except Exception:
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mt", required=True, help="a run's multitemp_aamd/ dir")
    ap.add_argument("--target", type=float, default=None,
                    help="current stage target, ns (default: the largest extension_<N> marker present)")
    ap.add_argument("--ns-per-frame", type=float, default=0.05)
    ap.add_argument("--user", default=getpass.getuser())
    ap.add_argument("--job-prefix", default=None, help="SLURM job-name prefix (default both aamd_<system> and ext_<system>)")
    a = ap.parse_args()
    root = os.path.abspath(a.mt); nspf = a.ns_per_frame
    system = os.path.basename(os.path.dirname(os.path.dirname(root)))
    prefix = re.escape(a.job_prefix) if a.job_prefix else rf"(?:aamd|ext)_{re.escape(system)}"
    prod_ns = read_prod_ns(root)

    cells = glob.glob(os.path.join(root, "rep_*", "S_*"))
    if not cells:
        print(f"no rep_*/S_* under {root}"); return
    reps  = sorted({int(re.search(r"rep_(\d+)", c).group(1)) for c in cells})
    salts = sorted({os.path.basename(c)[2:] for c in cells}, key=Decimal)

    state = {}
    try:
        out = subprocess.run(["squeue", "-u", a.user, "-h", "-o", "%T %j"],
                             capture_output=True, text=True).stdout
        pat = re.compile(rf"^{prefix}_(\d+)_S(\d+(?:\.\d+)?)$")
        for line in out.splitlines():
            st, _, name = line.strip().partition(" ")
            m = pat.match(name)
            if m:
                state[(int(m.group(1)), m.group(2))] = st
    except Exception:
        pass

    info = {}
    ext_ns_seen = set()
    for c in cells:
        rep = int(re.search(r"rep_(\d+)", c).group(1))
        salt   = os.path.basename(c)[2:]
        sim = os.path.isfile(os.path.join(c, "simulation.finished"))
        exts = set()
        for p in glob.glob(os.path.join(c, "extension_*.finished")):
            m = re.search(r"extension_(\d+)\.finished$", p)
            if m:
                exts.add(int(m.group(1)))
        ext_ns_seen |= exts
        bad = os.path.isfile(os.path.join(c, ".bad_node"))
        j = os.path.join(c, "traj_joined.nc")
        if os.path.isfile(j):
            frames = nframes(j) + sum(nframes(p) for p in glob.glob(os.path.join(c, "traj[1-9]*.nc"))
                                      if os.path.getmtime(p) > os.path.getmtime(j))
            src = "joined"
        else:
            frames = sum(nframes(p) for p in glob.glob(os.path.join(c, "traj[1-9]*.nc")))
            src = "segments"
        ns = frames * nspf
        # stage confirmed by markers (highest N), independent of the measured ns
        stage = max([n for n in exts], default=(prod_ns if sim else 0.0))
        info[(rep, salt)] = dict(ns=ns, src=src, sim=sim, exts=exts, bad=bad, stage=stage,
                              measured=(frames > 0))

    stages = sorted(ext_ns_seen)
    target = a.target if a.target is not None else (stages[-1] if stages else (prod_ns or 0))
    ncell = len(reps) * len(salts)
    run  = sum(1 for v in state.values() if v == "RUNNING")
    pend = sum(1 for v in state.values() if v == "PENDING")
    bad_cnt = sum(1 for d in info.values() if d["bad"])

    sim_cnt = sum(1 for d in info.values() if d["sim"])
    print(f"system {system}   ({nspf} ns/frame)")
    print(f"base production (simulation.finished, prod_ns="
          f"{int(prod_ns) if prod_ns else '?'} ns): {sim_cnt}/{ncell}")
    for N in stages:
        c = sum(1 for d in info.values() if N in d["exts"])
        mark = "  <- current target" if N == target else ""
        print(f"extension_{N}.finished: {c}/{ncell}{mark}")
    fin = sum(1 for d in info.values() if (target in d["exts"]) or d["stage"] >= target)
    print(f"current target {int(target)} ns: finished {fin}/{ncell}   running {run}   pending {pend}"
          + (f"   bad-node {bad_cnt}" if bad_cnt else ""))
    tot = sum(d["ns"] for d in info.values()); need = ncell * target if target else 0
    if need:
        print(f"measured length total {tot:,.0f} / {need:,.0f} ns  ({100*tot/need:.1f}% of target)")
    print()

    # rep x salt concentration table of measured length (ns) + 1-char flag
    w = max(7, 1 + max(map(len, salts)))
    print("measured length (ns)   f=target-done R=running p=pending b=bad-node .=no production ~=marker-only")
    print("rep/mM".ljust(6) + "".join(f"{t:>{w}}" for t in salts))
    for rep in reps:
        row = f"rep_{rep}".ljust(6)
        for salt in salts:
            if (rep, salt) not in info:
                row += "-".rjust(w)
                continue
            d = info[(rep, salt)]; ns = d["ns"]
            if   (target in d["exts"]) or d["stage"] >= target: mk = "f"
            elif state.get((rep, salt)) == "RUNNING":              mk = "R"
            elif state.get((rep, salt)) == "PENDING":              mk = "p"
            elif d["bad"]:                                       mk = "b"
            elif not d["measured"] and d["stage"] > 0:           mk = "~"; ns = d["stage"]
            elif ns <= 1e-6:                                     mk = "."
            else:                                                mk = " "
            row += f"{int(round(ns)):>{w-1}}{mk}"
        print(row)

    # consistency: markers vs measured length
    warn = []
    for (rep, salt), d in info.items():
        if d["measured"]:
            top = max(d["exts"], default=(prod_ns if d["sim"] else 0))
            if top and d["ns"] < top - 5:
                warn.append(f"rep_{rep}/S_{salt}: marker says {int(top)} ns but measured {d['ns']:.0f} ns "
                            f"(unjoined/stale join, or segments missing)")
            if d["exts"] and not d["sim"]:
                warn.append(f"rep_{rep}/S_{salt}: has extension marker(s) but no simulation.finished")
    if warn:
        print("\nconsistency checks:")
        for wln in warn:
            print("  !", wln)


if __name__ == "__main__":
    main()
