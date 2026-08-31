#!/usr/bin/env python3
"""Predicted against true tip depth on the held-out test split.

    python3 sim/plot_holdout_performance.py
    python3 sim/plot_holdout_performance.py --npz data/other.npz --out fig.png

Produces a figure of the network's performance on data it never saw during
training. Nothing here touches hardware: this is the model's behaviour on the
simulated forward model alone, which is the upper bound on what the instrument
could achieve if the simulation described it perfectly.

THE SPLIT IS THE WHOLE PROBLEM
------------------------------
A checkpoint does not record which samples it trained on. Plotting against the
wrong split is the easy mistake and it flatters the model silently: samples it
memorised are scored as though they were new, the scatter tightens, and nothing
in the figure looks wrong.

The split is therefore RECONSTRUCTED with the training script's own
split_indices() at its default seed, and then VERIFIED against the accuracy the
report already publishes. If the reconstruction is wrong the numbers will not
match and the script says so rather than drawing a prettier plot than the model
deserves. Evidence that seed 0 is right:

    seed 0 -> 0.55 / 0.68 / 1.41 mm, 1.88 mm in 3D   (the published figures)
    seed 1 -> 0.49 / 0.60 / 1.19 mm, 1.64 mm         (too good: leaks training data)
    seed 2 -> 0.47 / 0.53 / 1.13 mm, 1.53 mm
    train  -> 1.05 mm on z, against 1.41 mm on test  (a real holdout gap)

TORCH IS OPTIONAL
-----------------
The network is a plain MLP - Linear, LayerNorm, GELU, Dropout - so the forward
pass is reimplemented in numpy as a fallback. Both paths were checked to give
the same answer. This keeps the figure reproducible on a machine that has no
torch, which includes most machines that only need to read the report.
"""
import argparse
import io
import os
import pickle
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# Published in Section 3.9.5, used here as a self-check on the split.
PUBLISHED_MAE = (0.55, 0.68, 1.41)
PUBLISHED_3D = 1.88
TOL = 0.05          # mm


# ---------------------------------------------------------------------------
# Checkpoint loading, with and without torch
# ---------------------------------------------------------------------------
_NP_DTYPE = {"FloatStorage": np.float32, "DoubleStorage": np.float64,
             "LongStorage": np.int64, "IntStorage": np.int32,
             "HalfStorage": np.float16, "ByteStorage": np.uint8,
             "BoolStorage": np.bool_}


class _Storage:
    def __init__(self, arr):
        self.arr = arr


def _rebuild_tensor(storage, offset, size, stride, *a, **k):
    arr = storage.arr if isinstance(storage, _Storage) else storage
    size = tuple(size)
    n = int(np.prod(size)) if size else 1
    return np.array(arr[offset:offset + n]).reshape(size)


def load_checkpoint(path):
    """Return the checkpoint dict with tensors as numpy arrays."""
    try:
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        return {k: (v.detach().cpu().numpy() if hasattr(v, "detach") else v)
                for k, v in ck.items()}, "torch"
    except ImportError:
        pass

    z = zipfile.ZipFile(path)
    root = z.namelist()[0].split("/")[0]

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith("torch"):
                if name.startswith("_rebuild_tensor"):
                    return _rebuild_tensor
                return type(name, (), {})
            return super().find_class(module, name)

        def persistent_load(self, pid):
            tag, stype, key, _loc, numel = pid
            assert tag == "storage"
            nm = getattr(stype, "__name__", str(stype))
            raw = z.read(f"{root}/data/{key}")
            arr = np.frombuffer(raw, dtype=_NP_DTYPE.get(nm, np.float32))
            return _Storage(arr[:numel])

    ck = _Unpickler(io.BytesIO(z.read(f"{root}/data.pkl"))).load()
    ck["state_dict"] = {k: np.asarray(v) for k, v in ck["state_dict"].items()}
    return ck, "numpy"


# ---------------------------------------------------------------------------
# Forward pass
# ---------------------------------------------------------------------------
def _gelu(x):
    from scipy.special import erf as _erf          # noqa: F401  (optional)
    return 0.5 * x * (1.0 + _erf(x / np.sqrt(2.0)))


def _gelu_fallback(x):
    import math
    e = np.vectorize(math.erf)
    return 0.5 * x * (1.0 + e(x / np.sqrt(2.0)))


def _layernorm(x, w, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = x.var(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def predict(ck, X):
    """Standardise, run the MLP, undo the label standardisation.

    Dropout is identity at evaluation time, so it is simply absent here.
    """
    sd = ck["state_dict"]
    try:
        gelu = _gelu
        gelu(np.zeros(1))
    except Exception:
        gelu = _gelu_fallback

    depth = int(ck["arch"]["depth"])
    h = (X - ck["x_mean"]) / ck["x_std"]
    for blk in range(depth):
        lin, norm = 4 * blk, 4 * blk + 1
        h = h @ sd[f"{lin}.weight"].T + sd[f"{lin}.bias"]
        h = _layernorm(h, sd[f"{norm}.weight"], sd[f"{norm}.bias"])
        h = gelu(h)
    out = 4 * depth
    h = h @ sd[f"{out}.weight"].T + sd[f"{out}.bias"]
    return h * ck["y_std"] + ck["y_mean"]


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=os.path.join(REPO, "spongenet_model.pt"))
    ap.add_argument("--npz",
                    default=os.path.join(REPO, "data",
                                         "spongenet_mcx_dataset.npz"))
    # docs/img/ so the README can reference it with a stable relative path
    # that renders on GitHub. Regenerating overwrites the published figure
    # rather than leaving a second copy somewhere else.
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "img",
                                                  "holdout_z_tip.png"))
    ap.add_argument("--seed", type=int, default=0,
                    help="split seed; must match training (default 0)")
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()

    for p in (a.model, a.npz):
        if not os.path.exists(p):
            sys.exit(f"not found: {p}")

    import spongenet_train as T

    ck, how = load_checkpoint(a.model)
    d = np.load(a.npz, allow_pickle=True)
    X = np.asarray(d["X"], dtype=np.float64)
    Y = np.asarray(d["Y"], dtype=np.float64)

    # ---- the check that matters more than the plot ----------------------
    # A permuted feature vector still produces a plausible scatter. Refuse
    # rather than draw one.
    ck_pairs = list(zip([str(s) for s in ck["pair_src"]],
                        [str(s) for s in ck["pair_det"]]))
    ds_pairs = list(zip([str(s) for s in d["pair_src"]],
                        [str(s) for s in d["pair_det"]]))
    if ck_pairs != ds_pairs:
        sys.exit("the checkpoint and the dataset disagree on pair order or "
                 "pair set. Every number from this pairing would be wrong.\n"
                 f"  checkpoint: {len(ck_pairs)} pairs, dataset: "
                 f"{len(ds_pairs)} pairs")

    tr, va, te = T.split_indices(len(X), seed=a.seed)
    idx = te if a.split == "test" else va

    P = predict(ck, X[idx])
    err = P - Y[idx]
    mae = np.abs(err).mean(axis=0)
    e3d = np.sqrt((err ** 2).sum(axis=1)).mean()

    zt, zp = Y[idx, 2], P[:, 2]
    rmse_z = float(np.sqrt(((zp - zt) ** 2).mean()))
    ss_res = float(((zp - zt) ** 2).sum())
    ss_tot = float(((zt - zt.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    bias = float((zp - zt).mean())

    print(f"[load]  checkpoint via {how}; {len(ck_pairs)} pairs verified")
    print(f"[split] seed {a.seed}: train {len(tr)}, val {len(va)}, "
          f"test {len(te)}  ->  evaluating {a.split} (n={len(idx)})")
    print(f"[error] MAE  x {mae[0]:.2f}  y {mae[1]:.2f}  z {mae[2]:.2f} mm; "
          f"3D {e3d:.2f} mm")
    print(f"[depth] z: RMSE {rmse_z:.2f} mm, bias {bias:+.2f} mm, "
          f"R2 {r2:.3f}")

    if a.split == "test":
        ok = (all(abs(m - p) < TOL for m, p in zip(mae, PUBLISHED_MAE))
              and abs(e3d - PUBLISHED_3D) < TOL)
        if ok:
            print("[check] reproduces the published held-out figures - the "
                  "split is the training split")
        else:
            print("[check] *** does NOT reproduce the published figures "
                  f"{PUBLISHED_MAE} / {PUBLISHED_3D} mm ***")
            print("[check] the split, the checkpoint or the dataset is not "
                  "the delivered one. Treat this figure as unverified.")

    # ---- figure ----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lo = float(min(zt.min(), zp.min())) - 1.0
    hi = float(max(zt.max(), zp.max())) + 1.0

    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    ax.plot([lo, hi], [lo, hi], color="0.25", lw=1.2, zorder=2,
            label="ideal ($\\hat{z}=z$)")
    ax.fill_between([lo, hi], [lo - mae[2], hi - mae[2]],
                    [lo + mae[2], hi + mae[2]], color="0.85", zorder=1,
                    label=f"$\\pm$MAE ({mae[2]:.2f} mm)")
    ax.scatter(zt, zp, s=22, facecolor="#1b5fa8", edgecolor="white",
               linewidth=0.4, alpha=0.85, zorder=3,
               label=f"held-out samples (n={len(idx)})")

    ax.set_xlabel("True tip depth $z_{tip}$  (mm)")
    ax.set_ylabel("Predicted tip depth $\\hat{z}_{tip}$  (mm)")
    ax.set_title("Depth recovery on the held-out simulated test set",
                 fontsize=11)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, which="major", ls=":", lw=0.7, color="0.7", zorder=0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=9)

    ax.text(0.97, 0.04,
            f"MAE {mae[2]:.2f} mm\nRMSE {rmse_z:.2f} mm\n"
            f"bias {bias:+.2f} mm\n$R^2$ {r2:.3f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="0.7"))

    fig.tight_layout()
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight")
    print(f"[save]  {a.out}  ({a.dpi} dpi)")


if __name__ == "__main__":
    main()
