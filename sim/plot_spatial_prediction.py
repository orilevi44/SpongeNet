#!/usr/bin/env python3
"""One held-out sample, drawn in the foam block: true nail against predicted.

    python3 sim/plot_spatial_prediction.py
    python3 sim/plot_spatial_prediction.py --sample best
    python3 sim/plot_spatial_prediction.py --sample 17

A scatter plot says the error is 1.88 mm. This says what 1.88 mm looks like
next to a 90 mm block, a 20 mm nail and an optode array - which is the only way
most readers will form an intuition for whether that number is good.

WHICH SAMPLE IS SHOWN
---------------------
By default the sample whose 3D error is closest to the MEDIAN of the held-out
set. Not the best one. A figure captioned "a prediction" that quietly shows the
single luckiest sample out of 150 is a way of lying with a true picture, and
the alternatives are one flag away for anyone who wants to check:

    --sample median   (default)   --sample best
    --sample worst                --sample <index into the test split>

The chosen sample's error is printed and annotated so it can be read against
the distribution rather than taken as typical by assumption.

TWO PANELS RATHER THAN ONE 3D VIEW
----------------------------------
A 3D axis looks impressive and is hard to read a millimetre off. The operator's
question is "where in the block, and how deep", so the figure answers those
separately: a top-down plan with the optodes for scale, and a side elevation
with depth increasing downwards as it does physically.

GEOMETRY
--------
Drawn for the geometry the DELIVERED checkpoint was trained on, which is the
superseded one: an 80 x 90 x 40 mm block entered from the optode face. The
current generator uses 80 x 90 x 25 mm entered from the far face. The block
outline is taken from the dataset when it records its own geometry and falls
back to the superseded numbers when it does not, so this figure follows
whatever it is pointed at rather than asserting one.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from plot_holdout_performance import load_checkpoint, predict   # noqa: E402

# Used only when the dataset carries no geometry of its own.
LEGACY_BLOCK = (80.0, 90.0, 40.0)
LEGACY_ENTRY = "top"

INK = "#1b1b1b"
TRUE_C = "#1b7f3b"
PRED_C = "#c1121f"
SRC_C = "#c77400"
DET_C = "#1b5fa8"


def block_geometry(d):
    """(sx, sy, sz, entry) from the dataset, or the superseded defaults."""
    if "sponge_mm" in d:
        sx, sy, sz = [float(v) for v in np.asarray(d["sponge_mm"]).ravel()]
        entry = str(d["nail_entry"].item()) if "nail_entry" in d else "bottom"
        return sx, sy, sz, entry, True
    return LEGACY_BLOCK[0], LEGACY_BLOCK[1], LEGACY_BLOCK[2], LEGACY_ENTRY, False


def load_optodes(map_path):
    with open(map_path, "r", encoding="utf-8") as fh:
        j = json.load(fh)
    src = {k: (float(v["x_mm"]), float(v["y_mm"]))
           for k, v in j.get("leds_850nm", {}).items()}
    det = {k: (float(v["x_mm"]), float(v["y_mm"]))
           for k, v in j.get("detectors_VBPW34S", {}).items()}
    return src, det


def nail_span(z_tip, sz, entry):
    """(z_near, z_far) of the metal. z_tip is depth below the optode face in
    both modes; the entry face decides which side of it the shaft lies on."""
    return (0.0, z_tip) if entry == "top" else (z_tip, sz)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=os.path.join(REPO, "spongenet_model.pt"))
    ap.add_argument("--npz", default=os.path.join(REPO, "data",
                                                  "spongenet_mcx_dataset.npz"))
    ap.add_argument("--map", default=os.path.join(REPO, "config",
                                                  "optode_map.json"))
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "img",
                                                  "spatial_prediction.png"))
    ap.add_argument("--sample", default="median",
                    help="median | best | worst | an integer index into the "
                         "test split")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()

    for p in (a.model, a.npz, a.map):
        if not os.path.exists(p):
            sys.exit(f"not found: {p}")

    import spongenet_train as T

    ck, how = load_checkpoint(a.model)
    d = np.load(a.npz, allow_pickle=True)
    X = np.asarray(d["X"], dtype=np.float64)
    Y = np.asarray(d["Y"], dtype=np.float64)

    if list(zip([str(s) for s in ck["pair_src"]],
                [str(s) for s in ck["pair_det"]])) != \
       list(zip([str(s) for s in d["pair_src"]],
                [str(s) for s in d["pair_det"]])):
        sys.exit("checkpoint and dataset disagree on the pair set or its "
                 "order; any position drawn from this pairing would be wrong.")

    _, _, te = T.split_indices(len(X), seed=a.seed)
    P = predict(ck, X[te])
    Yt = Y[te]
    err3 = np.sqrt(((P - Yt) ** 2).sum(axis=1))

    if a.sample == "median":
        k = int(np.argsort(err3)[len(err3) // 2])
        how_chosen = "median error of the held-out set"
    elif a.sample == "best":
        k = int(np.argmin(err3)); how_chosen = "smallest error in the set"
    elif a.sample == "worst":
        k = int(np.argmax(err3)); how_chosen = "largest error in the set"
    else:
        k = int(a.sample); how_chosen = f"index {k}, chosen manually"
        if not 0 <= k < len(te):
            sys.exit(f"--sample must be 0..{len(te)-1}")

    true_xyz, pred_xyz = Yt[k], P[k]
    e = pred_xyz - true_xyz
    e3 = float(err3[k])
    sx, sy, sz, entry, from_data = block_geometry(d)
    src, det = load_optodes(a.map)

    print(f"[load]   checkpoint via {how}")
    print(f"[split]  seed {a.seed}, test n={len(te)}")
    print(f"[sample] test index {k} ({how_chosen})")
    print(f"[block]  {sx:.0f} x {sy:.0f} x {sz:.0f} mm, {entry}-face entry "
          f"({'from the dataset' if from_data else 'superseded defaults'})")
    print(f"[true]   x {true_xyz[0]:+7.2f}  y {true_xyz[1]:+7.2f}  "
          f"z_tip {true_xyz[2]:6.2f} mm")
    print(f"[pred]   x {pred_xyz[0]:+7.2f}  y {pred_xyz[1]:+7.2f}  "
          f"z_tip {pred_xyz[2]:6.2f} mm")
    print(f"[error]  dx {e[0]:+.2f}  dy {e[1]:+.2f}  dz {e[2]:+.2f} mm; "
          f"3D {e3:.2f} mm  (set median {np.median(err3):.2f}, "
          f"mean {err3.mean():.2f})")

    # ---------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, (axp, axs) = plt.subplots(1, 2, figsize=(11.0, 5.2))

    # ---- (a) plan view, looking down at the optode face --------------------
    axp.add_patch(Rectangle((-sx / 2, -sy / 2), sx, sy, facecolor="#faf7f0",
                            edgecolor=INK, lw=1.3, zorder=0))
    axp.scatter([p[0] for p in src.values()], [p[1] for p in src.values()],
                marker="s", s=26, c=SRC_C, edgecolor="white", linewidth=0.4,
                zorder=3, label=f"sources ({len(src)})")
    axp.scatter([p[0] for p in det.values()], [p[1] for p in det.values()],
                marker="o", s=26, c=DET_C, edgecolor="white", linewidth=0.4,
                zorder=3, label=f"detectors ({len(det)})")
    axp.plot([true_xyz[0], pred_xyz[0]], [true_xyz[1], pred_xyz[1]],
             color="0.35", lw=1.0, ls="--", zorder=4)
    axp.scatter([true_xyz[0]], [true_xyz[1]], marker="P", s=170, c=TRUE_C,
                edgecolor="white", linewidth=1.0, zorder=5, label="true")
    axp.scatter([pred_xyz[0]], [pred_xyz[1]], marker="X", s=170, c=PRED_C,
                edgecolor="white", linewidth=1.0, zorder=5, label="predicted")
    axp.set_xlabel("x  (mm)")
    axp.set_ylabel("y  (mm)")
    axp.set_title("(a)  Plan view of the optode face", fontsize=10.5)
    axp.set_xlim(-sx / 2 - 4, sx / 2 + 4)
    axp.set_ylim(-sy / 2 - 4, sy / 2 + 4)
    axp.set_aspect("equal", adjustable="box")
    axp.grid(True, ls=":", lw=0.6, color="0.75", zorder=1)
    axp.legend(loc="upper right", fontsize=8, framealpha=0.95)

    # A sub-millimetre lateral error on an 80 mm block puts the two markers on
    # top of each other, which hides the very thing the panel is for. The
    # inset holds the scale context and the error at the same time.
    lat = float(np.hypot(e[0], e[1]))
    from mpl_toolkits.axes_grid1.inset_locator import (inset_axes,
                                                       mark_inset)
    pad = max(1.5, lat * 1.8)
    axi = inset_axes(axp, width="38%", height="38%", loc="lower left",
                     borderpad=0.9)
    axi.add_patch(Rectangle((-sx / 2, -sy / 2), sx, sy, facecolor="#faf7f0",
                            edgecolor="none", zorder=0))
    axi.plot([true_xyz[0], pred_xyz[0]], [true_xyz[1], pred_xyz[1]],
             color="0.35", lw=1.1, ls="--", zorder=2)
    axi.scatter([true_xyz[0]], [true_xyz[1]], marker="P", s=150, c=TRUE_C,
                edgecolor="white", linewidth=1.0, zorder=3)
    axi.scatter([pred_xyz[0]], [pred_xyz[1]], marker="X", s=150, c=PRED_C,
                edgecolor="white", linewidth=1.0, zorder=3)
    cx, cy = (true_xyz[0] + pred_xyz[0]) / 2, (true_xyz[1] + pred_xyz[1]) / 2
    axi.set_xlim(cx - pad, cx + pad)
    axi.set_ylim(cy - pad, cy + pad)
    axi.set_aspect("equal", adjustable="box")
    axi.grid(True, ls=":", lw=0.5, color="0.75")
    # No tick labels: at the left edge of the parent they collide with its
    # own, and the number that matters is in the title.
    axi.set_xticklabels([]); axi.set_yticklabels([])
    axi.tick_params(length=2)
    for sp in axi.spines.values():
        sp.set_edgecolor("0.45")
    axi.set_title(f"detail: {lat:.2f} mm lateral", fontsize=8, pad=3)
    # a 1 mm bar, so the zoom keeps a sense of scale without tick labels
    bx = cx - pad * 0.72
    by = cy - pad * 0.78
    axi.plot([bx, bx + 1.0], [by, by], color=INK, lw=2.0,
             solid_capstyle="butt", zorder=4)
    axi.text(bx + 0.5, by + pad * 0.06, "1 mm", fontsize=6.5, ha="center",
             va="bottom", color=INK)
    mark_inset(axp, axi, loc1=2, loc2=4, fc="none", ec="0.55", lw=0.7)

    # ---- (b) side elevation, depth increasing downwards --------------------
    axs.add_patch(Rectangle((-sx / 2, 0), sx, sz, facecolor="#faf7f0",
                            edgecolor=INK, lw=1.3, zorder=0))
    axs.axhline(0.0, color=INK, lw=1.6, zorder=2)
    axs.scatter([p[0] for p in src.values()], [0] * len(src), marker="s",
                s=22, c=SRC_C, edgecolor="white", linewidth=0.4, zorder=4,
                clip_on=False)
    axs.scatter([p[0] for p in det.values()], [0] * len(det), marker="o",
                s=22, c=DET_C, edgecolor="white", linewidth=0.4, zorder=4,
                clip_on=False)

    for xyz, colour, name, off in ((true_xyz, TRUE_C, "true", -0.9),
                                   (pred_xyz, PRED_C, "predicted", +0.9)):
        z0, z1 = nail_span(xyz[2], sz, entry)
        axs.plot([xyz[0] + off, xyz[0] + off], [z0, z1], color=colour, lw=3.4,
                 solid_capstyle="butt", alpha=0.9, zorder=3, label=f"{name} nail")
        axs.scatter([xyz[0] + off], [xyz[2]], marker="v" if entry == "top"
                    else "^", s=64, c=colour, edgecolor="white", linewidth=0.8,
                    zorder=5)

    axs.set_xlabel("x  (mm)")
    axs.set_ylabel("depth below the optode face  (mm)")
    axs.set_title("(b)  Side elevation", fontsize=10.5)
    axs.set_xlim(-sx / 2 - 4, sx / 2 + 4)
    axs.set_ylim(sz + 2, -3)                      # depth downwards
    axs.grid(True, ls=":", lw=0.6, color="0.75", zorder=1)
    axs.legend(loc="lower right", fontsize=8, framealpha=0.95)
    axs.text(0.02, 0.03,
             f"$\\Delta x$ {e[0]:+.2f}   $\\Delta y$ {e[1]:+.2f}   "
             f"$\\Delta z$ {e[2]:+.2f} mm\n3D error {e3:.2f} mm  "
             f"({how_chosen})",
             transform=axs.transAxes, fontsize=8.5, va="bottom",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                       edgecolor="0.7"))

    fig.suptitle("A single held-out prediction, drawn to scale in the "
                 f"{sx:.0f} x {sy:.0f} x {sz:.0f} mm block", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight")
    print(f"[save]   {a.out}  ({a.dpi} dpi)")


if __name__ == "__main__":
    main()
