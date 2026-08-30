"""
=============================================================================
SpongeNet  -  hardware inference, and the sim-vs-real check that must precede it
=============================================================================

Two subcommands:

  compare   build the measured dOD vector from a baseline + anomaly capture
            and hold it against the simulation. Run this FIRST.

  predict   the same vector, fed to the trained network.

WHY compare COMES FIRST
-----------------------
The network was validated against zero-mean noise that we generated ourselves
from our own measurements. It has never seen a SYSTEMATIC error, and the
sim-to-real gap is almost entirely systematic:

    mu_eff off by 5%              ->  ~5% coherent shift across all pairs
    optode position off by 1 mm   ->  ~2% coherent
    pencil source vs a real LED   -> ~10% coherent
    sponge inhomogeneity          -> ~15% coherent

A coherent 10% shift is roughly 30x the noise the network was trained against,
and unlike noise it does not average away - it moves every prediction the same
direction. A model that scores 1.88 mm on simulated test data can be
arbitrarily wrong on the rig without anything looking broken.

compare answers the only question that matters up front: does the measured dOD
even RESEMBLE the simulated dOD? It separates two very different failures:

  high correlation, wrong scale  ->  calibration. Fixable, often with one
                                     scalar, and the geometry is sound.
  low correlation                ->  the physics does not transfer. No amount
                                     of retraining fixes that; the forward
                                     model is wrong.

PAIR ORDER
----------
The feature vector is built by explicit (source, detector) lookup against the
order stored with the dataset - never by CSV row order. A silently permuted
feature vector produces confident, wrong, entirely plausible-looking numbers,
and it is the single most likely way to get this wrong.
=============================================================================
"""

import argparse
import csv
import json as _json
import math
import os
import sys
from collections import defaultdict

import numpy as np


# =============================================================================
# PAIR ORDER  -  the one thing that must not drift
# =============================================================================
def pair_order_from_npz(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    src = [str(s) for s in d["pair_src"]]
    det = [str(s) for s in d["pair_det"]]
    sep = np.asarray(d["pair_sep_mm"], dtype=float)
    return list(zip(src, det)), sep


def pair_order_from_map(map_path):
    """Rebuild the pair order from optode_map.json alone.

    Lets you build and inspect a measured dOD vector before the simulated
    dataset exists, or on a machine that has not got it. It reproduces the
    generator's ordering exactly: sources in FIRMWARE FIRING ORDER, detectors
    by ADC channel, pairs at or beyond the minimum separation.

    That firing order is not alphabetical and not the JSON key order - it is
    the LEDS[] table in arduino_scanner.ino. Getting it wrong permutes the
    feature vector, which is the one failure that looks like nothing at all.
    """
    import json
    with open(map_path, "r", encoding="utf-8") as fh:
        j = json.load(fh)
    dets = {k: (v["x_mm"], v["y_mm"], int(str(v["adc_channel"])[2:]))
            for k, v in j["detectors_VBPW34S"].items()}
    srcs = {k: (v["x_mm"], v["y_mm"]) for k, v in j["leds_850nm"].items()}
    min_sep = float(j["acquisition"]["min_valid_separation_mm"])
    src_order = ["D30", "D26", "D6", "D2", "D29", "D25", "D5", "D3"]
    det_order = sorted(dets, key=lambda k: dets[k][2])
    if set(src_order) != set(srcs):
        raise ValueError(
            f"the map's 850 nm sources {sorted(srcs)} do not match the "
            f"firmware firing order {src_order}")
    pairs, sep = [], []
    for s in src_order:
        for d in det_order:
            r = math.hypot(srcs[s][0] - dets[d][0], srcs[s][1] - dets[d][1])
            if r >= min_sep:
                pairs.append((s, d))
                sep.append(r)
    return pairs, np.array(sep)


def pair_order_from_checkpoint(ckpt_path):
    import torch
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src = [str(s) for s in ck["pair_src"]]
    det = [str(s) for s in ck["pair_det"]]
    return list(zip(src, det)), np.asarray(ck["pair_sep_mm"], dtype=float), ck


# =============================================================================
# MEASUREMENT  ->  FEATURE VECTOR
# =============================================================================
def read_frames(csv_path):
    """Mean signal per (source, detector) over every frame in the file.

    Returns (means, meta) where meta records how many frames contributed and
    which pairs were ever flagged unusable.
    """
    tot = defaultdict(float)
    cnt = defaultdict(int)
    flags = defaultdict(int)
    frames = set()
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            k = (row["led_name"], row["det_name"])
            try:
                v = float(row["signal_counts"])
            except (KeyError, ValueError):
                continue
            tot[k] += v
            cnt[k] += 1
            frames.add(row.get("frame_id", "0"))
            if int(row.get("railed", 0) or 0) or int(row.get("near_rail", 0) or 0):
                flags[k] += 1
    means = {k: tot[k] / cnt[k] for k in tot if cnt[k]}
    return means, {"n_frames": len(frames), "flagged": dict(flags),
                   "n_pairs": len(means)}


def build_delta_od(baseline_csv, anomaly_csv, pairs, eps=1e-12):
    """dOD = log10(baseline / anomaly), in the model's exact pair order.

    Same definition as the simulator's delta_od(): positive means the anomaly
    ATTENUATED that path.

    baseline_csv may be ONE path or a LIST of them. Given two, they are
    averaged IN LOG SPACE, which is the whole point:

        dOD = 0.5*(log B1 + log B2) - log N

    If the rig drifts linearly between B1 and B2 and the anomaly was captured
    between them, that average is the drift-free baseline at the anomaly's own
    moment, and the drift cancels exactly. Averaging the counts instead would
    not cancel it, because dOD is a log quantity.

    This exists because of the 2026-08-20 measurements: repeat captures with
    nothing touched wandered by up to 0.005 dOD in 45 s, entirely as a uniform
    offset across all 58 pairs. That is the same size as a real nail signal on
    the weaker pairs. Bracketing removes it for the cost of one extra capture.
    """
    if isinstance(baseline_csv, (str, bytes, os.PathLike)):
        baseline_csv = [baseline_csv]
    baseline_csv = list(baseline_csv)
    if not baseline_csv:
        raise ValueError("at least one baseline capture is required")
    if len(baseline_csv) > 2:
        raise ValueError(
            f"{len(baseline_csv)} baselines given; 1 or 2 are supported.\n"
            f"Two is the bracket (baseline, anomaly, baseline). More than two "
            f"implies a capture order this cannot infer, so it refuses rather "
            f"than averaging things that may straddle the anomaly wrongly.")

    bs = [read_frames(p) for p in baseline_csv]
    a, ma = read_frames(anomaly_csv)

    missing = sorted({p for p in pairs
                      if p not in a or any(p not in b for b, _ in bs)})
    if missing:
        raise KeyError(
            f"{len(missing)} of {len(pairs)} model pairs are absent from the "
            f"captures, e.g. {missing[:5]}.\n"
            f"The feature vector cannot be built. Check that all files come "
            f"from the same optode map and the same firmware LED order.")

    nonpos = [p for p in pairs
              if a[p] <= 0 or any(b[p] <= 0 for b, _ in bs)]

    def log_base(p):
        return sum(math.log10(max(b[p], eps)) for b, _ in bs) / len(bs)

    x = np.array([log_base(p) - math.log10(max(a[p], eps)) for p in pairs])

    meta = {"baseline": bs[0][1], "anomaly": ma, "nonpositive": nonpos,
            "n_baselines": len(bs),
            "baseline_csvs": [os.path.abspath(p) for p in baseline_csv]}

    # How much did the rig move between the two baselines? This is the
    # operator's noise floor, measured on their own rig during their own
    # experiment, and it is the number that says whether a signal is real.
    if len(bs) == 2:
        b0, b1 = bs[0][0], bs[1][0]
        d = np.array([math.log10(max(b0[p], eps)) - math.log10(max(b1[p], eps))
                      for p in pairs])
        meta["bracket_drift"] = {
            "median_abs_dod": float(np.median(np.abs(d))),
            "max_abs_dod": float(np.max(np.abs(d))),
            "uniform_offset_dod": float(np.mean(d)),
            "note": "Change between the two baselines with nothing touched. "
                    "Treat it as the noise floor: a signal below it is not "
                    "evidence of anything. A large uniform_offset_dod means "
                    "the drift was a global coupling or source change, which "
                    "bracketing has now removed.",
        }
    return x, meta


def emit(payload, as_json):
    """One exit path for both humans and machines.

    When --json is set NOTHING else may reach stdout, or the caller's parse
    fails on a stray print. Errors are emitted as JSON too - a GUI should never
    have to distinguish a traceback from a result.
    """
    if as_json:
        print(_json.dumps(payload, indent=2, default=_jsonable))
    return 0 if payload.get("ok") else 1


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _clean(v):
    """NaN is not valid JSON. Emit null rather than something unparseable."""
    return None if (v is None or not np.isfinite(v)) else float(v)



# =============================================================================
# DISPLAY ORIGIN
# =============================================================================
DEFAULT_MAP = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "config", "optode_map.json")


def origin_offset(map_path, name):
    """(x, y) of a named optode, for re-expressing predictions relative to it.

    The MODEL always works in PCB coordinates - this is presentation only, and
    it is applied at the very last step. Nothing upstream is aware of it.

    A frame change is a quiet way to ruin a validation campaign: measure ground
    truth against D30, compare it to a PCB-frame prediction, and every result is
    off by a constant that looks exactly like a systematic bias. So every number
    that leaves this module carries its frame with it, and the JSON reports BOTH
    frames plus the offset used.
    """
    import json
    if name in (None, "", "PCB", "pcb", "none", "NONE"):
        return "PCB", 0.0, 0.0
    with open(map_path, "r", encoding="utf-8") as fh:
        j = json.load(fh)
    for block in ("leds_850nm", "leds_740nm", "detectors_VBPW34S"):
        if name in j.get(block, {}):
            e = j[block][name]
            return name, float(e["x_mm"]), float(e["y_mm"])
    valid = sorted(set(list(j.get("leds_850nm", {})) +
                       list(j.get("detectors_VBPW34S", {}))))
    raise KeyError(f"'{name}' is not an optode in {os.path.basename(map_path)}. "
                   f"Valid names: {', '.join(valid)}")


# =============================================================================
# COMPARISON
# =============================================================================
def nearest_sim(npz_path, target_xyz, k=5):
    """The k simulated samples closest to a nominal position, as a reference.

    The dataset IS the forward model - no need to re-run MCX to get a
    simulated dOD for a given nail placement.
    """
    d = np.load(npz_path, allow_pickle=True)
    X, Y = np.asarray(d["X"], float), np.asarray(d["Y"], float)
    dist = np.sqrt(((Y - np.asarray(target_xyz, float)[None, :]) ** 2).sum(axis=1))
    idx = np.argsort(dist)[:k]
    return X[idx], Y[idx], dist[idx]


def agreement(measured, simulated):
    """How well a measured dOD vector matches a simulated one.

    Reports SHAPE and SCALE separately, because they fail for different
    reasons and have different fixes.
    """
    m = np.asarray(measured, float)
    s = np.asarray(simulated, float)
    ok = np.isfinite(m) & np.isfinite(s)
    m, s = m[ok], s[ok]
    if len(m) < 3 or s.std() == 0 or m.std() == 0:
        return {"n": int(len(m)), "r": float("nan"), "scale": float("nan"),
                "resid_rms": float("nan"), "sign_agree": float("nan")}
    r = float(np.corrcoef(m, s)[0, 1])
    scale = float((m @ s) / (s @ s))          # least-squares gain, no intercept
    resid = m - scale * s
    sign = float(np.mean(np.sign(m) == np.sign(s)))
    return {"n": int(len(m)), "r": r, "scale": scale,
            "resid_rms": float(np.sqrt((resid ** 2).mean())),
            "sign_agree": sign}


# Verdict CODES, so a GUI never has to parse English. `ok_to_predict` is the
# single flag a caller should gate its Predict control on - if the physics does
# not transfer, a prediction is a confidently wrong number, and the interface
# should make that unreachable rather than merely discouraged.
VERDICT_CODES = {
    "NO_DATA":       {"ok_to_predict": False},
    "BELOW_NOISE":   {"ok_to_predict": False},
    "NO_TRANSFER":   {"ok_to_predict": False},
    "PARTIAL":       {"ok_to_predict": False},
    "SCALE_MISMATCH":{"ok_to_predict": False},
    "GOOD":          {"ok_to_predict": True},
}

# BELOW_NOISE outranks every other code, including GOOD.
#
# It exists because of 2026-08-20. A capture pair produced a clean 0.046 dOD
# with all 58 pairs moving the same way - it looked exactly like a detection.
# Removing the nail left 83% of it in place: the rig had drifted, and the drift
# happened to be smooth and global, which is precisely what correlates well
# against a simulated nail. Shape agreement CANNOT distinguish a real anomaly
# from a coherent instrument drift, so r and scale must not be consulted until
# the signal is known to clear the operator's own measured floor.
#
# That floor only exists when they bracketed. Without a second baseline this
# check cannot run, and the result is reported as unverified rather than passed.
MIN_SIGNAL_OVER_DRIFT = 3.0


def verdict_code(ag, sod=None):
    """sod = signal-over-drift ratio, or None when it could not be measured."""
    r, sc = ag["r"], ag["scale"]
    # Checked BEFORE shape, deliberately. A drifting rig can score r > 0.9.
    if sod is not None and sod < MIN_SIGNAL_OVER_DRIFT:
        return "BELOW_NOISE"
    if not np.isfinite(r):
        return "NO_DATA"
    if r < 0.3:
        return "NO_TRANSFER"
    if r < 0.7:
        return "PARTIAL"
    if not (0.5 <= sc <= 2.0):
        return "SCALE_MISMATCH"
    return "GOOD"


def signal_over_drift(x, meta):
    """Measured signal divided by the drift between the operator's baselines.

    Returns None when they gave only one baseline - there is then no measured
    floor and this check is simply unavailable.
    """
    bd = (meta or {}).get("bracket_drift")
    if not bd or not bd.get("median_abs_dod"):
        return None
    sig = float(np.median(np.abs(np.asarray(x, float))))
    return sig / float(bd["median_abs_dod"])


VERDICT_TEXT = {
    "NO_DATA": "NO VERDICT - not enough finite pairs",
    "BELOW_NOISE": ("SIGNAL IS BELOW YOUR OWN NOISE FLOOR. The change between "
                    "your two baselines - with nothing touched - is comparable "
                    "to or larger than the change you are attributing to the "
                    "anomaly. Whatever the pattern looks like, it cannot be "
                    "told apart from the rig drifting. Re-capture; if it "
                    "persists, the anomaly is outside the sensitive volume."),
    "NO_TRANSFER": ("PHYSICS DOES NOT TRANSFER. The measured pattern is "
                    "unrelated to the simulated one. Retraining cannot fix "
                    "this - the forward model or the geometry is wrong."),
    "PARTIAL": ("PARTIAL. Some structure is shared but a lot is not. Suspect "
                "geometry: optode positions, source profile, or a nail "
                "position far from the nominal one you gave."),
    "SCALE_MISMATCH": ("SHAPE MATCHES, SCALE DOES NOT. This is a calibration "
                       "problem, not a physics one - the pattern is right. "
                       "Likely mu_eff or the nail's effective size."),
    "GOOD": ("GOOD. Shape and scale both transfer. The network's simulated "
             "accuracy is a reasonable expectation on the rig."),
}


def verdict(ag, sod=None):
    code = verdict_code(ag, sod)
    if code == "BELOW_NOISE":
        return (f"SIGNAL IS {sod:.2f}x YOUR OWN NOISE FLOOR (need "
                f"{MIN_SIGNAL_OVER_DRIFT:.0f}x). " +
                VERDICT_TEXT[code].split(". ", 1)[1])
    if code == "SCALE_MISMATCH":
        return f"SHAPE MATCHES, SCALE DOES NOT ({ag['scale']:.2f}x). " + \
               VERDICT_TEXT[code].split(". ", 1)[1]
    return VERDICT_TEXT[code]


def cmd_compare(a):
    out = {"command": "compare", "ok": False, "error": None,
           "measured": None, "comparison": None,
           "verdict": {"code": "NO_DATA", "text": VERDICT_TEXT["NO_DATA"],
                       "ok_to_predict": False}}
    q = not a.json
    try:
        if a.npz:
            pairs, sep = pair_order_from_npz(a.npz)
            order_src = "dataset"
        elif a.map:
            pairs, sep = pair_order_from_map(a.map)
            order_src = "optode_map"
            if q:
                print("[order] pair order rebuilt from the optode map")
        else:
            raise ValueError("give --npz (preferred) or --map")
        x, meta = build_delta_od(a.baseline, a.anomaly, pairs)
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        if q:
            print(f"[error] {out['error']}", file=sys.stderr)
        return emit(out, a.json)

    out["measured"] = {
        "pair_order_source": order_src,
        "n_pairs": len(pairs),
        "n_frames_baseline": meta["baseline"]["n_frames"],
        "n_frames_anomaly": meta["anomaly"]["n_frames"],
        "dod_median_abs": _clean(np.median(np.abs(x))),
        "dod_max_abs": _clean(np.abs(x).max()),
        "n_positive": int((x > 0).sum()),
        "nonpositive_pairs": [f"{s_}->{d_}" for s_, d_ in meta["nonpositive"]],
        "n_baselines": meta["n_baselines"],
        "baseline_csv": meta["baseline_csvs"][0],
        "baseline_csvs": meta["baseline_csvs"],
        "anomaly_csv": os.path.abspath(a.anomaly),
        "bracket_drift": meta.get("bracket_drift"),
    }
    sod = signal_over_drift(x, meta)
    out["measured"]["signal_over_drift"] = _clean(sod) if sod is not None else None
    out["ok"] = True

    if q:
        print(f"[measure] baseline {meta['baseline']['n_frames']} frame(s) "
              f"x{meta['n_baselines']}, anomaly {meta['anomaly']['n_frames']} frame(s)")
        print(f"[measure] {len(pairs)} pairs in model order")
        if meta["nonpositive"]:
            print(f"[measure] WARNING {len(meta['nonpositive'])} pair(s) had a "
                  f"non-positive signal: {meta['nonpositive'][:5]}")
        print(f"[measure] dOD: median |x| {np.median(np.abs(x)):.5f}  "
              f"max {np.abs(x).max():.5f}  positive {int((x>0).sum())}/{len(x)}")
        bd = meta.get("bracket_drift")
        if bd is not None:
            print(f"[measure] your two baselines differ by "
                  f"{bd['median_abs_dod']:.5f} dOD with nothing touched")
            print(f"[measure] signal / drift = {sod:.2f}x  "
                  f"(need {MIN_SIGNAL_OVER_DRIFT:.0f}x to be believable)")
        else:
            print(f"[measure] NOTE only one baseline given, so there is no")
            print(f"[measure] measured noise floor to judge this against.")
            print(f"[measure] Pass two (--baseline BEFORE.csv AFTER.csv) to")
            print(f"[measure] bracket the anomaly and cancel rig drift.")

    # Below the operator's own floor, the shape comparison is not merely
    # uninformative - it is actively misleading, because smooth global drift
    # scores well against a simulated nail. So return before computing it.
    if sod is not None and sod < MIN_SIGNAL_OVER_DRIFT:
        out["verdict"] = {"code": "BELOW_NOISE",
                          "text": verdict({"r": float("nan"),
                                           "scale": float("nan")}, sod),
                          "ok_to_predict": False}
        if q:
            print(f"\n[compare] {out['verdict']['text']}")
        return emit(out, a.json)

    if a.nominal is None or not a.npz:
        if q:
            if a.nominal is not None and not a.npz:
                print("\n[compare] --nominal needs --npz for the simulated reference.")
            print("\n[compare] no simulated reference requested - the numbers")
            print("[compare] above only confirm the feature vector builds.")
        return emit(out, a.json)

    # --nominal MUST be interpreted in the same frame the predictions are
    # displayed in, or the operator measures against D30, types those numbers
    # here, and the lookup silently searches the wrong part of the volume.
    try:
        oname, ox, oy = origin_offset(a.map_json, a.origin)
    except (KeyError, OSError) as e:
        # ok was set True once the measured vector built. It must be cleared
        # here or a bad --origin returns ok=true with an error attached, and a
        # caller that checks only ok sails straight past it.
        out["ok"] = False
        out["error"] = f"{type(e).__name__}: {e}"
        if q:
            print(f"[error] {out['error']}", file=sys.stderr)
        return emit(out, a.json)
    nominal_pcb = [a.nominal[0] + ox, a.nominal[1] + oy, a.nominal[2]]
    out["origin"] = {"name": oname, "x_mm": ox, "y_mm": oy}
    if q and oname != "PCB":
        print(f"\n[origin] --nominal read in the {oname} frame "
              f"-> PCB ({nominal_pcb[0]:+.2f}, {nominal_pcb[1]:+.2f}, "
              f"{nominal_pcb[2]:.2f})")
    Xs, Ys, dist = nearest_sim(a.npz, nominal_pcb, k=a.k)
    rows, best = [], None
    for i2 in range(len(Xs)):
        ag = agreement(x, Xs[i2])
        rows.append({"sim_label": {"x_mm": float(Ys[i2, 0]), "y_mm": float(Ys[i2, 1]),
                                   "z_tip_mm": float(Ys[i2, 2])},
                     "label_distance_mm": float(dist[i2]),
                     "r": _clean(ag["r"]), "scale": _clean(ag["scale"]),
                     "sign_agreement": _clean(ag["sign_agree"]),
                     "residual_rms": _clean(ag["resid_rms"])})
        if best is None or (np.isfinite(ag["r"]) and ag["r"] > best[0]["r"]):
            best = (ag, i2)
    code = verdict_code(best[0], sod)
    out["comparison"] = {
        "nominal": {"x_mm": a.nominal[0], "y_mm": a.nominal[1],
                    "z_tip_mm": a.nominal[2], "frame": oname},
        "nominal_pcb_frame": {"x_mm": nominal_pcb[0], "y_mm": nominal_pcb[1],
                              "z_tip_mm": nominal_pcb[2]},
        "neighbours": rows,
        "best": rows[best[1]],
    }
    out["verdict"] = {"code": code, "text": verdict(best[0], sod),
                      "ok_to_predict": VERDICT_CODES[code]["ok_to_predict"]}

    if q:
        print(f"\n[compare] nominal nail at {tuple(a.nominal)} mm")
        print(f"[compare] {a.k} nearest simulated samples, "
              f"label distance {dist.min():.2f}-{dist.max():.2f} mm")
        print(f"\n  {'#':>3} {'sim label (x,y,z)':>24} {'dist':>6} {'r':>7} "
              f"{'scale':>7} {'sign':>6} {'resid rms':>10}")
        for i2, rr in enumerate(rows):
            L = rr["sim_label"]
            lbl = f"({L['x_mm']:+.1f},{L['y_mm']:+.1f},{L['z_tip_mm']:.1f})"
            print(f"  {i2:>3} {lbl:>24} {rr['label_distance_mm']:6.2f} "
                  f"{(rr['r'] if rr['r'] is not None else float('nan')):7.3f} "
                  f"{(rr['scale'] if rr['scale'] is not None else float('nan')):7.3f} "
                  f"{(rr['sign_agreement'] if rr['sign_agreement'] is not None else float('nan')):6.2f} "
                  f"{(rr['residual_rms'] if rr['residual_rms'] is not None else float('nan')):10.5f}")
        print(f"\n[verdict] {out['verdict']['text']}")

    if a.dump:
        with open(a.dump, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["src", "det", "sep_mm", "dod_measured", "dod_sim_best"])
            for j2, (s_, d_) in enumerate(pairs):
                w.writerow([s_, d_, f"{sep[j2]:.2f}", f"{x[j2]:.6f}",
                            f"{Xs[best[1]][j2]:.6f}"])
        out["per_pair_dump"] = os.path.abspath(a.dump)
        if q:
            print(f"[compare] per-pair dump -> {a.dump}")
    return emit(out, a.json)


# =============================================================================
# PREDICTION
# =============================================================================
def cmd_predict(a):
    out = {"command": "predict", "ok": False, "error": None,
           "prediction": None, "measured": None, "warnings": [],
           "accuracy_reference": {
               "x_mm": 0.55, "y_mm": 0.68, "z_tip_mm": 1.41,
               "euclidean_mm": 1.88,
               "basis": "simulated held-out test set, 2026-08-15",
               "caveat": ("These are SIMULATION figures. They apply to the rig "
                          "only if `compare` returned verdict GOOD.")}}
    q = not a.json
    try:
        import torch
        pairs, sep, ck = pair_order_from_checkpoint(a.model)
        x, meta = build_delta_od(a.baseline, a.anomaly, pairs)
        arch = ck["arch"]
        if len(x) != arch["n_in"]:
            raise ValueError(f"feature vector is {len(x)} long, model expects "
                             f"{arch['n_in']}")
        sys.path.insert(0, os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "sim"))
        from spongenet_train import build_model
        model = build_model(arch["n_in"], 3, arch["width"], arch["depth"],
                            arch["dropout"])
        model.load_state_dict(ck["state_dict"])
        model.eval()
        xz = (x - ck["x_mean"]) / ck["x_std"]
        with torch.no_grad():
            yz = model(torch.tensor(xz, dtype=torch.float32)[None, :]).numpy()[0]
        y = yz * ck["y_std"] + ck["y_mean"]
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        if q:
            print(f"[error] {out['error']}", file=sys.stderr)
        return emit(out, a.json)

    try:
        oname, ox, oy = origin_offset(a.map, a.origin)
    except (KeyError, OSError) as e:
        out["error"] = f"{type(e).__name__}: {e}"
        if q:
            print(f"[error] {out['error']}", file=sys.stderr)
        return emit(out, a.json)

    # PCB frame is what the model produces; the display frame is a pure
    # translation of it. z is untouched - the reference optode sits on the
    # surface, so depth means the same thing in both frames.
    out["prediction_pcb_frame"] = {"x_mm": float(y[0]), "y_mm": float(y[1]),
                                   "z_tip_mm": float(y[2])}
    out["prediction"] = {"x_mm": float(y[0] - ox), "y_mm": float(y[1] - oy),
                         "z_tip_mm": float(y[2]), "frame": oname}
    out["origin"] = {
        "name": oname, "x_mm": ox, "y_mm": oy,
        "note": (f"x and y are measured from {oname}. z_tip is depth below the "
                 f"foam surface and is identical in both frames."
                 if oname != "PCB" else
                 "x and y are in PCB coordinates (the model's native frame).")}
    out["measured"] = {
        "n_pairs": len(pairs),
        "n_frames_baseline": meta["baseline"]["n_frames"],
        "n_frames_anomaly": meta["anomaly"]["n_frames"],
        "dod_median_abs": _clean(np.median(np.abs(x))),
        "dod_max_abs": _clean(np.abs(x).max()),
        "n_baselines": meta["n_baselines"],
        "bracket_drift": meta.get("bracket_drift"),
    }
    # A prediction is only as trustworthy as its margin over the operator's own
    # measured noise floor. When they bracketed, we HAVE that floor, so say so
    # rather than making them eyeball two numbers in different places.
    bd = meta.get("bracket_drift")
    if bd and bd["median_abs_dod"] > 0:
        ratio = float(np.median(np.abs(x))) / bd["median_abs_dod"]
        out["measured"]["signal_over_drift"] = _clean(ratio)
        if ratio < 3.0:
            out["warnings"].append(
                f"LOW_MARGIN: the signal is only {ratio:.1f}x the drift measured "
                f"between your own two baselines ({bd['median_abs_dod']:.5f} dOD). "
                f"Below about 3x, a coordinate is not distinguishable from the "
                f"rig moving. Treat these numbers as provisional and repeat the "
                f"capture before acting on them.")
    if y[2] < 8:
        out["warnings"].append(
            "SHALLOW_TIP: a 4 mm insertion displaces 18x less volume than a "
            "22 mm one, so lateral accuracy degrades near the surface - "
            "measured x-MAE was 1.02 mm in the 4-8 mm band against 0.33 mm "
            "at 12-16 mm.")
    if np.median(np.abs(x)) < 2e-4:
        out["warnings"].append(
            "TINY_SIGNAL: median |dOD| is at the instrument noise floor. "
            "Either no anomaly is present or it is outside the array's "
            "sensitive volume. Treat the coordinates as meaningless.")
    out["ok"] = True

    if q:
        print(f"[measure] baseline {meta['baseline']['n_frames']} frame(s), "
              f"anomaly {meta['anomaly']['n_frames']} frame(s)")
        pr = out["prediction"]
        print(f"[predict] frame = origin at {oname}"
              + (f"  (PCB {ox:+.2f}, {oy:+.2f})" if oname != "PCB" else ""))
        print(f"[predict] x     = {pr['x_mm']:+7.2f} mm  from {oname}")
        print(f"[predict] y     = {pr['y_mm']:+7.2f} mm  from {oname}")
        print(f"[predict] z_tip = {pr['z_tip_mm']:7.2f} mm  below the surface")
        if oname != "PCB":
            print(f"[predict]   (PCB frame: x {y[0]:+.2f}, y {y[1]:+.2f})")
        print()
        print("  Simulated-test accuracy: x 0.55, y 0.68, z 1.41 mm MAE.")
        print("  Those are SIMULATION numbers - they hold on the rig only if")
        print("  `compare` returned GOOD.")
        for w in out["warnings"]:
            print(f"\n  WARNING {w}")
    return emit(out, a.json)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compare", help="sim-vs-real dOD check - run this first")
    c.add_argument("--baseline", required=True, nargs="+",
                   metavar="CSV",
                   help="baseline capture. Give TWO (one before the anomaly, one after) to bracket it: they are averaged in log space, which cancels any linear drift of the rig between them and reports the leftover as your measured noise floor.")
    c.add_argument("--anomaly", required=True)
    c.add_argument("--npz", default=None, help="the simulated dataset")
    c.add_argument("--map", default=None,
                   help="optode_map.json - use instead of --npz to build the "
                        "measured vector before the dataset exists")
    c.add_argument("--nominal", nargs=3, type=float, metavar=("X", "Y", "Z"),
                   default=None, help="known nail position, mm")
    c.add_argument("--k", type=int, default=5)
    c.add_argument("--dump", default=None, help="write a per-pair CSV")
    c.add_argument("--json", action="store_true",
                   help="emit a single JSON object on stdout and nothing else")
    c.add_argument("--origin", default="D30",
                   help="optode that --nominal is measured from. 'PCB' for the "
                        "model's native frame. Default D30.")
    c.add_argument("--map-json", default=DEFAULT_MAP,
                   help="optode_map.json, for resolving --origin")
    c.set_defaults(func=cmd_compare)

    p = sub.add_parser("predict", help="run the trained model on a capture")
    p.add_argument("--baseline", required=True, nargs="+",
                   metavar="CSV",
                   help="baseline capture. Give TWO (one before the anomaly, one after) to bracket it: they are averaged in log space, which cancels any linear drift of the rig between them and reports the leftover as your measured noise floor.")
    p.add_argument("--anomaly", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--json", action="store_true",
                   help="emit a single JSON object on stdout and nothing else")
    p.add_argument("--origin", default="D30",
                   help="report x,y measured from this optode. 'PCB' for the "
                        "model's native frame. Default D30.")
    p.add_argument("--map", default=DEFAULT_MAP,
                   help="optode_map.json, for resolving --origin")
    p.set_defaults(func=cmd_predict)

    a = ap.parse_args()
    sys.exit(a.func(a))


if __name__ == "__main__":
    main()
