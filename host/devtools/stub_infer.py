#!/usr/bin/env python3
"""
STUB spongenet_infer.py - development only.

Emits JSON matching the real tool's schema so inference_gui.py can be exercised
without a dataset, a model, or hardware. It runs no model and computes nothing;
every number below is invented.

It does check that the baseline and anomaly files it was handed actually exist,
so dev mode still catches path-plumbing bugs in the GUI.

Scenario is chosen by environment variables set by the GUI's dev dropdowns:

    SPONGENET_DEV_VERDICT  GOOD | SCALE_MISMATCH | PARTIAL | NO_TRANSFER
                           | NO_DATA | ERROR
    SPONGENET_DEV_PREDICT  normal | shallow | tiny | nulls | error
"""

import argparse
import json
import os
import sys

VERDICT = os.environ.get("SPONGENET_DEV_VERDICT", "GOOD").strip().upper()
PREDICT = os.environ.get("SPONGENET_DEV_PREDICT", "normal").strip().lower()

VERDICT_TEXT = {
    "GOOD": ("GOOD. Shape and scale both transfer. The network's simulated "
             "accuracy is a reasonable guide here. [SIMULATED]"),
    "SCALE_MISMATCH": ("SHAPE MATCHES, SCALE DOES NOT. This is a calibration "
                       "issue, not a geometry one. [SIMULATED]"),
    "PARTIAL": ("PARTIAL. Some structure is shared but a lot is not. Suspect "
                "the optode geometry. [SIMULATED]"),
    "NO_TRANSFER": ("PHYSICS DOES NOT TRANSFER. The measured pattern is "
                    "unrelated to the simulation. [SIMULATED]"),
    "NO_DATA": "NO VERDICT - not enough finite pairs [SIMULATED]",
    "BELOW_NOISE": ("SIGNAL IS BELOW YOUR OWN NOISE FLOOR. The change between "
                    "your two baselines - with nothing touched - is comparable "
                    "to the change you are attributing to the anomaly. "
                    "[SIMULATED]"),
}
OK_TO_PREDICT = {"GOOD": True}


def emit(payload):
    print(json.dumps(payload, indent=2))
    return 0 if payload.get("ok") else 1


def missing(paths):
    flat = []
    for p in paths:
        flat.extend(p if isinstance(p, (list, tuple)) else [p])
    return [p for p in flat if p and not os.path.exists(p)]


ORIGINS = {"D30": (8.25, 21.5), "PCB": (0.0, 0.0)}


def sod_for(n_baselines, code):
    """Signal-over-drift: measurable only with two bracketing baselines."""
    if n_baselines < 2:
        return None
    return 1.4 if code == "BELOW_NOISE" else 8.7


def do_compare(a):
    gone = missing([a.baseline, a.anomaly])
    if gone:
        return emit({
            "command": "compare", "ok": False,
            "error": f"FileNotFoundError: {gone[0]}",
            "measured": None, "comparison": None,
            "verdict": {"code": "NO_DATA", "text": VERDICT_TEXT["NO_DATA"],
                        "ok_to_predict": False}})

    if VERDICT == "ERROR":
        return emit({
            "command": "compare", "ok": False,
            "error": ("Pair count mismatch: the baseline has 58 pairs, the "
                      "anomaly has 52. Re-run both captures without moving "
                      "the PCB. [SIMULATED]"),
            "measured": None, "comparison": None,
            "verdict": {"code": "NO_DATA", "text": VERDICT_TEXT["NO_DATA"],
                        "ok_to_predict": False}})

    code = VERDICT if VERDICT in VERDICT_TEXT else "GOOD"
    metrics = {
        "GOOD":           dict(r=0.93, scale=1.07, sign=0.91, res=0.0031),
        "SCALE_MISMATCH": dict(r=0.89, scale=3.42, sign=0.87, res=0.0210),
        "PARTIAL":        dict(r=0.54, scale=1.31, sign=0.66, res=0.0122),
        "NO_TRANSFER":    dict(r=0.08, scale=0.21, sign=0.49, res=0.0301),
        "NO_DATA":        dict(r=None, scale=None, sign=None, res=None),
        # Shape can look fine and still be drift: sod is checked first.
        "BELOW_NOISE":    dict(r=0.91, scale=1.04, sign=0.88, res=0.0044),
    }[code]

    comparison = None
    if a.nominal and code != "NO_DATA":
        best = {
            "sim_label": {"x_mm": a.nominal[0] - 0.2,
                          "y_mm": a.nominal[1] + 0.3,
                          "z_tip_mm": a.nominal[2] - 0.2},
            "label_distance_mm": 0.41,
            "r": metrics["r"], "scale": metrics["scale"],
            "sign_agreement": metrics["sign"], "residual_rms": metrics["res"],
        }
        comparison = {"nominal": {"x_mm": a.nominal[0], "y_mm": a.nominal[1],
                                  "z_tip_mm": a.nominal[2]},
                      "neighbours": [best], "best": best}
    elif not a.nominal:
        code = "NO_DATA"

    nb = len(a.baseline)
    ox, oy = ORIGINS.get(a.origin, ORIGINS["PCB"])
    return emit({
        "command": "compare", "ok": True, "error": None,
        "measured": {"pair_order_source": "dataset", "n_pairs": 58,
                     "n_frames_baseline": 20, "n_frames_anomaly": 20,
                     "dod_median_abs": 0.00079, "dod_max_abs": 0.01264,
                     "n_positive": 23, "nonpositive_pairs": [],
                     "n_baselines": nb,
                     "signal_over_drift": sod_for(nb, code),
                     "bracket_drift": ({"median_abs_dod": 0.00009}
                                       if nb >= 2 else None),
                     "baseline_csv": os.path.abspath(a.baseline[0]),
                     "anomaly_csv": os.path.abspath(a.anomaly)},
        "comparison": comparison,
        "origin": {"name": a.origin, "x_mm": ox, "y_mm": oy},
        "verdict": {"code": code, "text": VERDICT_TEXT[code],
                    "ok_to_predict": OK_TO_PREDICT.get(code, False)}})


def do_predict(a):
    gone = missing([a.baseline, a.anomaly, a.model])
    if gone:
        return emit({"command": "predict", "ok": False,
                     "error": f"FileNotFoundError: {gone[0]}",
                     "prediction": None, "measured": None, "warnings": [],
                     "accuracy_reference": None})

    if PREDICT == "error":
        return emit({"command": "predict", "ok": False,
                     "error": ("The model expects 58 inputs but the capture "
                               "provided 52. [SIMULATED]"),
                     "prediction": None, "measured": None, "warnings": [],
                     "accuracy_reference": None})

    pred = {"x_mm": -4.87, "y_mm": 0.42, "z_tip_mm": 11.63}
    warnings, median = [], 0.00602

    if PREDICT == "shallow":
        pred = {"x_mm": -4.87, "y_mm": 0.42, "z_tip_mm": 4.6}
        warnings = ["SHALLOW_TIP: a 4 mm insertion displaces 18x less volume "
                    "than a 22 mm one; lateral accuracy degrades. [SIMULATED]"]
    elif PREDICT == "tiny":
        median = 0.0000041
        warnings = ["TINY_SIGNAL: median |dOD| is at the instrument noise "
                    "floor. Either no anomaly is present or it is outside the "
                    "sensitive region. [SIMULATED]"]
    elif PREDICT == "nulls":
        pred = {"x_mm": None, "y_mm": 0.42, "z_tip_mm": None}
        median = None

    # The model works in PCB coordinates; `prediction` is that translated into
    # the --origin frame, exactly as the real tool reports it.
    nb = len(a.baseline)
    ox, oy = ORIGINS.get(a.origin, ORIGINS["PCB"])
    pcb = dict(pred)
    if pred.get("x_mm") is not None and pred.get("y_mm") is not None:
        pred = {"x_mm": pcb["x_mm"] - ox, "y_mm": pcb["y_mm"] - oy,
                "z_tip_mm": pcb["z_tip_mm"], "frame": a.origin}
    return emit({
        "command": "predict", "ok": True, "error": None,
        "prediction": pred,
        "prediction_pcb_frame": pcb,
        "origin": {"name": a.origin, "x_mm": ox, "y_mm": oy},
        "measured": {"n_pairs": 58, "n_frames_baseline": 20,
                     "n_frames_anomaly": 20, "dod_median_abs": median,
                     "n_baselines": nb,
                     "signal_over_drift": sod_for(nb, "GOOD"),
                     "dod_max_abs": 0.31},
        "warnings": warnings,
        "accuracy_reference": {
            "x_mm": 0.55, "y_mm": 0.68, "z_tip_mm": 1.41,
            "euclidean_mm": 1.88,
            "basis": "SIMULATED STUB - not a real held-out test set",
            "caveat": ("These numbers come from a development stub and mean "
                       "nothing about instrument performance.")}})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    # --baseline takes one OR two files: two brackets the anomaly
    # (B1 -> nail -> B2) and yields a measured noise floor.
    c = sub.add_parser("compare")
    c.add_argument("--baseline", required=True, nargs="+")
    c.add_argument("--anomaly", required=True)
    c.add_argument("--npz", default=None)
    c.add_argument("--map", default=None)
    c.add_argument("--map-json", default=None)
    c.add_argument("--nominal", nargs=3, type=float, default=None)
    c.add_argument("--k", type=int, default=5)
    c.add_argument("--dump", default=None)
    c.add_argument("--origin", default="D30")
    c.add_argument("--json", action="store_true")

    p = sub.add_parser("predict")
    p.add_argument("--baseline", required=True, nargs="+")
    p.add_argument("--anomaly", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--map", default=None)
    p.add_argument("--origin", default="D30")
    p.add_argument("--json", action="store_true")

    a = ap.parse_args()
    return do_compare(a) if a.cmd == "compare" else do_predict(a)


if __name__ == "__main__":
    sys.exit(main())
