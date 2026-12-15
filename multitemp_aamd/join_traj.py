"""
join_traj.py
============
Join the traj*.nc segments in one production directory into a single continuous
trajectory. Production writes a new traj<N>.nc on each restart/resume, so a run
that was interrupted leaves traj1.nc, traj2.nc, ...; this joins them, trimming
frames from the end of each segment that overlap the start of the next (the
overlap produced by resuming from a checkpoint). traj0.nc (equilibration) is
skipped.

Usage
-----
  python join_traj.py --dir <rep_i/S_mM> --topology <system.gro> [-o traj_joined.nc]

Writes <dir>/<output> (default traj_joined.nc). With a single traj1.nc it simply
copies it through; with none, it exits without writing.
"""

import argparse
import glob
import os
import re
import sys

import mdtraj as md
import numpy as np


def parse_index(path):
    base = os.path.splitext(os.path.basename(path))[0]
    m = re.search(r"(\d+)$", base)
    if m is None:
        raise ValueError(f"cannot parse index from filename: {path}")
    return int(m.group(1))


def main():
    ap = argparse.ArgumentParser(
        description="Join traj*.nc in a directory, trimming restart overlaps.")
    ap.add_argument("--dir", required=True, help="production directory holding traj*.nc")
    ap.add_argument("--topology", required=True, help="topology (e.g. system.gro)")
    ap.add_argument("--selection", default="not water",
                    help="topology subset matching the .nc atoms (default: not water)")
    ap.add_argument("-o", "--output", default="traj_joined.nc")
    ap.add_argument("--max-ns", type=float, default=None,
                    help="keep only the first N ns of production "
                         "(measured from the first production frame)")
    ap.add_argument("--frame-ps", type=float, default=50.0,
                    help="nc frame interval (ps) for gap tolerance (default 50)")
    a = ap.parse_args()

    out_file = os.path.join(a.dir, a.output)
    nowat_top = md.load(a.topology).topology
    sub = nowat_top.select(a.selection)
    nowat_top = nowat_top.subset(sub)

    # traj[0-9]*: skips traj_equil.nc from the staged equilibration, which has
    # no index to parse (traj0.nc still matches and is dropped below)
    nc_files = sorted(glob.glob(os.path.join(a.dir, "traj[0-9]*.nc")), key=parse_index)
    if not nc_files:
        print(f"[join] no traj*.nc in {a.dir}"); sys.exit(1)

    trajs = []
    for nc_path in nc_files:
        idx = parse_index(nc_path)
        if idx == 0:
            continue                       # equilibration
        try:
            t = md.load(nc_path, top=nowat_top)
        except (OSError, ValueError, KeyError) as e:
            # A job that died before writing frames leaves a stub: 32 bytes
            # (no header -> OSError) or 4 kB (header but no "coordinates"
            # variable -> KeyError from mdtraj). Both hold nothing; the
            # frames went to the next segment after the restart.
            print(f"[join] skip {os.path.basename(nc_path)} "
                  f"(empty/corrupt: {type(e).__name__})"); continue
        if t.n_frames:
            trajs.append((idx, t))
    if not trajs:
        print(f"[join] no usable production traj*.nc in {a.dir}"); sys.exit(1)

    total_raw = sum(t.n_frames for _, t in trajs)
    slices = []
    for i, (idx, t) in enumerate(trajs):
        times = t.time
        if i + 1 < len(trajs):
            next_start = trajs[i + 1][1].time[0]
            keep = times < next_start      # drop frames overlapping the next segment
        else:
            keep = np.ones(len(times), dtype=bool)
        kidx = np.where(keep)[0]
        if len(kidx) == 0:
            continue
        if slices:                          # report any gap between kept segments
            gap = times[kidx[0]] - slices[-1].time[-1]
            if gap > a.frame_ps + 1e-3:
                print(f"[join] GAP {slices[-1].time[-1]:.1f} -> {times[kidx[0]]:.1f} ps "
                      f"({gap/1000:.4f} ns missing) before traj{idx}.nc")
        slices.append(t[kidx])

    if not slices:
        print(f"[join] no frames remain in {a.dir}"); sys.exit(1)

    joined = md.join(slices, discard_overlapping_frames=False)
    if a.max_ns is not None:
        rel = joined.time - joined.time[0]
        keep = rel < a.max_ns * 1000.0
        if not keep.any():
            print(f'[join] nothing within {a.max_ns} ns in {a.dir}'); sys.exit(1)
        if not keep.all():
            print(f'[join] cut to the first {a.max_ns} ns: '
                  f'{int(keep.sum())}/{joined.n_frames} frames')
        joined = joined[keep]
    joined.save_netcdf(out_file)
    total_kept = joined.n_frames
    span_ns = (joined.time[-1] - joined.time[0]) / 1000.0
    print(f"[join] {a.dir}: {len(trajs)} segments, {total_raw} raw -> "
          f"{total_kept} frames ({span_ns:.3f} ns) -> {os.path.basename(out_file)}")


if __name__ == "__main__":
    main()
