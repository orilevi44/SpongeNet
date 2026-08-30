"""
=============================================================================
SpongeNet  -  which 8 of the 16 detectors should be wired to the AD7606?
=============================================================================
Exhaustive search over every C(16,8) = 12 870 combination, scored by how well
the resulting array can LOCALISE an anomaly in 3D.

Method
------
Localisation ability is not "how much signal" - it is "how fast does the
measurement CHANGE as the object moves". So for every candidate voxel in the
region of interest we build the Fisher information matrix

    F(p) = sum over pairs   w_pair * grad_p(J_pair) grad_p(J_pair)^T

where J is the Rytov sensitivity  phi_src(p) * phi_det(p)  and w weights each
pair by its expected detected photon count (long separations are noisier and
should count for less).

The score is mean over the ROI of log det F. That is D-optimal design: det F is
inversely proportional to the VOLUME of the uncertainty ellipsoid, so it goes to
zero if any single axis is unresolved. Maximising the total signal instead would
happily pick 8 detectors in a huddle.

Key trick that makes exhaustive search instant: every source illuminates every
detector, so F for a subset is just the sum of per-detector contributions,

    F(subset) = sum over d in subset of T[d]

T[d] is precomputed once per candidate detector. Each subset is then 8 adds.

Usage
-----
    python detector_selection.py                 # uses CANDIDATES below
    python detector_selection.py --write-map     # also emit the new JSON
=============================================================================
"""

import argparse
import itertools
import json
import math
import os

import numpy as np

# --- optical properties, white dry foam at 850 nm ---------------------------
MUA, MUSP = 0.003, 1.5
MUEFF = math.sqrt(3 * MUA * (MUA + MUSP))
DIFF = 1.0 / (3.0 * (MUA + MUSP))
ZB = 1.0 / MUSP

MIN_SEP_MM = 15.0
MAP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "config", "optode_map.json")

# =============================================================================
# ALL 16 DETECTORS ON THE BOARD  -  a physical fact, not a configuration
# =============================================================================
# Deliberately NOT derived from optode_map.json. That file records the CURRENT
# wiring and gets rewritten by --write-map; deriving the candidate list from it
# means a second run sees only 12 unique candidates and silently searches the
# wrong space. The board has 16 detectors whatever is currently soldered.
#
# Geometry from the hand-drawn blueprint:
#   four rows at y = +15.5, +6.0, -6.0, -15.5  (gaps 9.5 / 12.0 / 9.5 mm)
#   four columns at x = -13.75, -4.75, +4.75, +13.75
#   symmetric about y = 0; the full set is exactly D9..D24, no gaps or repeats.
#
# Names CORRECTED 2026-08-09 against the physical silkscreen: D17 and D20 were
# transcribed the wrong way round in the first blueprint.
ALL_DETECTORS = {
    # row 1   y = +15.5
    "D13": (-13.75, 15.5), "D9":  (-4.75, 15.5),
    "D15": (4.75, 15.5),   "D11": (13.75, 15.5),
    # row 2   y = +6.0
    "D10": (-13.75, 6.0),  "D14": (-4.75, 6.0),
    "D12": (4.75, 6.0),    "D16": (13.75, 6.0),
    # row 3   y = -6.0        <- D20 here, NOT D17
    "D20": (-13.75, -6.0), "D22": (-4.75, -6.0),
    "D24": (4.75, -6.0),   "D18": (13.75, -6.0),
    # row 4   y = -15.5       <- D17 here, NOT D20
    "D23": (-13.75, -15.5), "D17": (-4.75, -15.5),
    "D19": (4.75, -15.5),  "D21": (13.75, -15.5),
}

# The original factory wiring, kept only as a comparison baseline.
ORIGINAL_WIRING = ["D16", "D12", "D14", "D10", "D11", "D15", "D9", "D13"]


def load_map(path=MAP_PATH):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def fluence(points, optode):
    """Semi-infinite CW diffusion, extrapolated-boundary image source.
    Good enough for a COMPARATIVE design metric; absolute values are irrelevant
    because every candidate is scored the same way."""
    points = np.atleast_2d(points)
    real = np.array([optode[0], optode[1], ZB])
    image = np.array([optode[0], optode[1], -ZB - 2 * 0.7])
    r1 = np.maximum(np.linalg.norm(points - real, axis=1), 0.5)
    r2 = np.maximum(np.linalg.norm(points - image, axis=1), 0.5)
    return (np.exp(-MUEFF * r1) / r1 - np.exp(-MUEFF * r2) / r2) / (4 * math.pi * DIFF)


def build_roi(step=3.0):
    """The volume the array is actually expected to work in: under the optode
    footprint, 5-23 mm deep (the rho/2 rule over our 15.7-51.3 mm separations)."""
    return np.array([[x, y, z]
                     for x in np.arange(-22, 13, step)
                     for y in np.arange(-20, 21, step)
                     for z in np.arange(5, 24, step)])


def per_detector_fisher(candidates, sources, roi, h=1.0):
    """T[d] = sum over sources of w * outer(grad J, grad J), shape (nroi,3,3)."""
    T = {}
    for dname, dpos in candidates.items():
        acc = np.zeros((len(roi), 3, 3))
        for spos in sources.values():
            sep = math.hypot(spos[0] - dpos[0], spos[1] - dpos[1])
            if sep < MIN_SEP_MM:
                continue                        # same rule the instrument uses
            grad = np.zeros((len(roi), 3))
            for k in range(3):
                off = np.zeros(3); off[k] = h
                grad[:, k] = (fluence(roi + off, spos) * fluence(roi + off, dpos)
                              - fluence(roi - off, spos) * fluence(roi - off, dpos)) / (2 * h)
            weight = math.exp(-MUEFF * sep) / sep ** 2      # ~ detected photons
            acc += weight * np.einsum("vi,vj->vij", grad, grad)
        T[dname] = acc
    return T


def score_subsets(T, names, k=8, chunk=400):
    """mean over ROI of log det F, for every k-subset. Vectorised."""
    order = list(names)
    nroi = T[order[0]].shape[0]
    flat = np.stack([T[n].reshape(nroi * 9) for n in order])     # (N, nroi*9)
    subsets = list(itertools.combinations(range(len(order)), k))
    scores = np.empty(len(subsets))

    for start in range(0, len(subsets), chunk):
        block = subsets[start:start + chunk]
        sel = np.zeros((len(block), len(order)))
        for i, s in enumerate(block):
            sel[i, list(s)] = 1.0
        F = (sel @ flat).reshape(len(block), nroi, 3, 3)
        # closed-form 3x3 determinant, far cheaper than np.linalg.det here
        a, b, c = F[..., 0, 0], F[..., 0, 1], F[..., 0, 2]
        d, e, f = F[..., 1, 0], F[..., 1, 1], F[..., 1, 2]
        g, hh, i2 = F[..., 2, 0], F[..., 2, 1], F[..., 2, 2]
        det = a * (e * i2 - f * hh) - b * (d * i2 - f * g) + c * (d * hh - e * g)
        scores[start:start + len(block)] = np.mean(np.log(np.maximum(det, 1e-300)), axis=1)
    return subsets, scores


def axis_report(F):
    """Marginal per-axis uncertainty and the anisotropy, median over the ROI."""
    Finv = np.linalg.inv(F + np.eye(3) * 1e-25)
    marg = np.sqrt(np.abs(np.diagonal(Finv, axis1=1, axis2=2)))
    ev = np.linalg.eigvalsh(F + np.eye(3) * 1e-30)
    sig = 1.0 / np.sqrt(np.maximum(ev, 1e-30))          # ev ascending
    return {"sigma_xyz": np.median(marg, axis=0),
            "worst": float(np.median(sig[:, 0])),
            "best": float(np.median(sig[:, 2]))}


def valid_pairs(dets, sources):
    return sum(1 for d in dets.values() for s in sources.values()
               if math.hypot(s[0] - d[0], s[1] - d[1]) >= MIN_SEP_MM)


def write_map(chosen, candidates, path=MAP_PATH, out=None):
    """Rewrite detectors_VBPW34S with the chosen 8 assigned to ch0..ch7.

    Channel ORDER carries no information - it is a permutation - but it must
    match the physical wiring and the DETS[] table in arduino_scanner.ino.
    We sort by y then x so the mapping is predictable at the bench."""
    j = load_map(path)
    ordered = sorted(chosen, key=lambda n: (-candidates[n][1], candidates[n][0]))
    j["detectors_VBPW34S"] = {
        n: {"adc_channel": f"ch{i}",
            "x_mm": candidates[n][0], "y_mm": candidates[n][1]}
        for i, n in enumerate(ordered)}
    j["_detector_selection"] = {
        "selected_on": "PENDING",
        "method": "exhaustive C(16,8) search, D-optimal (mean log det Fisher)",
        "chosen": ordered,
        "WIRING": {f"ch{i}": n for i, n in enumerate(ordered)},
        "REMINDER": "Update DETS[] in arduino_scanner.ino to match, re-run "
                    "--calibrate, and retake every baseline. The old calibration "
                    "and baselines are void once the detectors move."}
    out = out or path
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(j, fh, indent=4)
    return out, ordered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-map", action="store_true")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()

    j = load_map()
    active = {k: (v["x_mm"], v["y_mm"]) for k, v in j["detectors_VBPW34S"].items()}
    sources = {k: (v["x_mm"], v["y_mm"]) for k, v in j["leds_850nm"].items()}
    excluded = set(j.get("_dataset_exclusions", {}).get("excluded_sources", []))
    sources = {k: v for k, v in sources.items() if k not in excluded}

    candidates = dict(ALL_DETECTORS)
    baseline = {n: ALL_DETECTORS[n] for n in ORIGINAL_WIRING}

    print(f"sources in use : {sorted(sources)}  (excluded {sorted(excluded)})")
    print(f"candidates     : {len(candidates)} (all detectors on the board)")
    print(f"currently wired: {sorted(active)}")
    unknown = set(active) - set(ALL_DETECTORS)
    if unknown:
        raise ValueError(f"optode_map.json names detectors not on the board: {unknown}")

    roi = build_roi()
    print(f"ROI            : {len(roi)} voxels")
    print("building per-detector Fisher contributions...")
    T = per_detector_fisher(candidates, sources, roi)

    names = list(candidates)
    print(f"scoring C({len(names)},8) = "
          f"{math.comb(len(names), 8)} combinations...")
    subsets, scores = score_subsets(T, names, 8)

    order = np.argsort(scores)[::-1]
    cur = tuple(sorted(names.index(n) for n in ORIGINAL_WIRING))
    cur_rank = next((r for r, i in enumerate(order)
                     if tuple(sorted(subsets[i])) == cur), None)

    print(f"\n{'rank':>5} {'score':>9}  detectors")
    for r in range(args.top):
        i = order[r]
        sel = [names[k] for k in subsets[i]]
        print(f"{r+1:>5} {scores[i]:>9.2f}  {' '.join(sorted(sel))}")

    if cur_rank is not None:
        print(f"\nORIGINAL factory wiring ranks {cur_rank+1} of {len(subsets)} "
              f"(score {scores[order[cur_rank]]:.2f})")

    best = [names[k] for k in subsets[order[0]]]
    Fb = sum(T[n] for n in best)
    Fc = sum(T[n] for n in ORIGINAL_WIRING)
    rb, rc = axis_report(Fb), axis_report(Fc)
    print("\n--- best vs ORIGINAL factory wiring ---")
    print(f"{'':<14}{'original':>14}{'best':>14}{'gain':>10}")
    for k, lab in enumerate("xyz"):
        print(f"  sigma_{lab:<8}{rc['sigma_xyz'][k]:>14.3e}"
              f"{rb['sigma_xyz'][k]:>14.3e}{rc['sigma_xyz'][k]/rb['sigma_xyz'][k]:>9.2f}x")
    print(f"  anisotropy  {rc['worst']/rc['best']:>13.1f}x"
          f"{rb['worst']/rb['best']:>13.1f}x")
    print(f"  valid pairs {valid_pairs(baseline, sources):>13}"
          f"{valid_pairs({n: candidates[n] for n in best}, sources):>13}")

    if args.write_map:
        out, ordered = write_map(best, candidates)
        print(f"\nwrote {out}")
        print("  wiring:", ", ".join(f"ch{i}={n}" for i, n in enumerate(ordered)))
        print("  REMEMBER: update DETS[] in arduino_scanner.ino, re-run")
        print("  --calibrate, and retake every baseline.")


if __name__ == "__main__":
    main()
