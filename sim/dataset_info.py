#!/usr/bin/env python3
"""What physical setup is this .npz for?

    python3 sim/dataset_info.py path/to/spongenet_mcx_dataset.npz
    python3 sim/dataset_info.py A.npz B.npz        # compare two

WHY
---
Two dataset files that differ in block thickness, insertion face or nail shape
are indistinguishable by size, date or name. Train on the wrong one and nothing
downstream looks unusual: the loss curve is normal, the held-out error is
normal, and every prediction is wrong in a way no plot reveals.

This is not hypothetical. A browser that appends "(1)" to a download, or a
Drive folder holding one run from before a geometry fix and one from after, is
all it takes.

Datasets generated before 2026-08-20 carry no geometry metadata at all. That
absence is itself the answer: they are from the 40 mm / single-cone era and
must not be used with the current hardware.
"""
import os
import sys

import numpy as np

PROFILE_KEYS = ("tip_dia_mm", "shaft_dia_mm", "head_dia_mm",
                "taper_len_mm", "shaft_len_mm", "head_len_mm")


def _get(d, key, default=None):
    if key not in d:
        return default
    v = d[key]
    try:
        if v.shape == ():
            return v.item()
    except AttributeError:
        pass
    return v


def describe(path):
    d = np.load(path, allow_pickle=True)
    X = np.asarray(d["X"])
    Y = np.asarray(d["Y"])
    info = {
        "path": path,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "labels": [str(s) for s in _get(d, "y_labels", [])],
        "entry": _get(d, "nail_entry"),
        "sponge_mm": _get(d, "sponge_mm"),
        "nail_len_mm": _get(d, "nail_len_mm"),
        "profile": _get(d, "nail_profile"),
        "z_range": _get(d, "z_tip_range_mm"),
        "voxel_mm": _get(d, "voxel_mm"),
        "n_photons": _get(d, "n_photons"),
        "y_min": Y.min(axis=0),
        "y_max": Y.max(axis=0),
        "dod_median": float(np.median(np.abs(X))),
        "dod_max": float(np.abs(X).max()),
        "keys": sorted(d.files),
    }
    return info


def fingerprint(info):
    """The fields that must match the physical rig. Two datasets with the same
    fingerprint are interchangeable; two that differ are not, however similar
    everything else looks."""
    prof = info["profile"]
    prof = tuple(round(float(x), 3) for x in prof) if prof is not None else None
    sp = info["sponge_mm"]
    sp = tuple(round(float(x), 2) for x in sp) if sp is not None else None
    return (info["entry"], sp, prof, info["n_features"])


def report(info):
    p = info
    print(f"\n=== {os.path.basename(p['path'])} ===")
    print(f"  samples      : {p['n_samples']}")
    print(f"  features     : {p['n_features']} pairs")

    if p["entry"] is None:
        print("\n  *** NO GEOMETRY METADATA ***")
        print("  This file predates 2026-08-20 and does not record the block")
        print("  size, the insertion face or the nail shape. It is from the")
        print("  40 mm / single-cone era. DO NOT TRAIN ON IT for the current")
        print("  hardware - it will produce a model that looks fine and is")
        print("  wrong. Regenerate with the current notebook.")
        return

    sx, sy, sz = [float(v) for v in p["sponge_mm"]]
    print(f"  sponge       : {sx:.0f} x {sy:.0f} x {sz:.0f} mm")
    print(f"  insertion    : {p['entry']} face")
    if p["profile"] is not None:
        v = {k: float(x) for k, x in zip(PROFILE_KEYS, p["profile"])}
        print(f"  nail         : {float(p['nail_len_mm']):.0f} mm total")
        print(f"                 taper {v['taper_len_mm']:.0f} mm "
              f"({v['tip_dia_mm']:.1f} -> {v['shaft_dia_mm']:.1f} mm dia)")
        print(f"                 shaft {v['shaft_len_mm']:.0f} mm "
              f"({v['shaft_dia_mm']:.1f} mm dia)")
        print(f"                 head  {v['head_len_mm']:.0f} mm "
              f"({v['head_dia_mm']:.1f} mm dia)")
    if p["z_range"] is not None:
        lo, hi = [float(v) for v in p["z_range"]]
        print(f"  z_tip range  : {lo:.0f} - {hi:.0f} mm below the optode face")
    if p["voxel_mm"] is not None:
        print(f"  voxel        : {float(p['voxel_mm'])} mm")
    if p["n_photons"] is not None:
        print(f"  photons/src  : {float(p['n_photons']):.0e}")

    print(f"  label ranges :")
    for nm, lo, hi in zip(p["labels"] or ["x", "y", "z"], p["y_min"], p["y_max"]):
        print(f"                 {nm:>10}: {lo:7.2f} .. {hi:7.2f}")
    print(f"  |dOD|        : median {p['dod_median']:.5f}, "
          f"max {p['dod_max']:.5f}")


def main():
    paths = sys.argv[1:]
    if not paths:
        sys.exit(__doc__)
    infos = []
    for path in paths:
        if not os.path.exists(path):
            sys.exit(f"no such file: {path}")
        info = describe(path)
        report(info)
        infos.append(info)

    if len(infos) > 1:
        print("\n=== comparison ===")
        fps = [fingerprint(i) for i in infos]
        if len(set(fps)) == 1:
            print("  identical physical setup - interchangeable.")
        else:
            print("  THESE ARE DIFFERENT PHYSICAL SETUPS. Only one of them")
            print("  matches your rig; the other will train a plausible,")
            print("  wrong model. Check each line above against the bench.")
            for i, f in zip(infos, fps):
                print(f"    {os.path.basename(i['path']):40s} "
                      f"entry={f[0]} sponge={f[1]} pairs={f[3]}")
        newest = max(infos, key=lambda i: os.path.getmtime(i["path"]))
        print(f"\n  most recently written: {os.path.basename(newest['path'])}")
        print("  (newest is usually right, but confirm the geometry above -")
        print("   a re-download of an old file is newer than a correct one.)")


if __name__ == "__main__":
    main()
