"""
=============================================================================
SpongeNet  -  train (x, y, z_tip) regression from 58 dOD features
=============================================================================
Consumes spongenet_mcx_dataset.npz from the MCX/pMC generator.

Design notes that matter more than the architecture:

1. THE STORED sigma_and_nuisance IS NOT USED FOR NOISE INJECTION.
   The generator that produced the first 1000-sample dataset used a
   0.005/gain instrument model, which is 9x to 16x more pessimistic than the
   noise we actually measured on 2026-08-15. Injecting that would teach the
   network the array is far worse than it is. Noise is rebuilt here from the
   MEASURED per-detector table.

2. THE EXCLUSION MASK IS DELIBERATELY NOT APPLIED.
   pair_excluded in the npz still carries excluded_sources=[D30] from a
   diagnosis that later turned out to be an artefact of averaging over
   near-floor pairs. D30 measured 0.00055 dOD drift - tied best on the array.
   Applying the mask would silently drop 7 of 58 features, including some of
   the cleanest. Pass --apply-exclusions only if you mean it.

3. NOISE IS INJECTED FRESH EVERY EPOCH, not once.
   Adding it once is data corruption. Adding it per batch is augmentation:
   the network sees the same nail under many noise draws and is pushed toward
   the noise-robust solution rather than memorising one realisation.

4. THE TRIVIAL BASELINE IS REPORTED ALONGSIDE EVERY NUMBER.
   Predicting the training mean for every sample gives a specific MAE in mm.
   A model that does not beat it by a wide margin has learned nothing, and
   that is easy to miss when looking at a loss curve alone.
=============================================================================
"""

import argparse
import json
import math
import os

import numpy as np

# Measured end-to-end dOD repeatability per detector, from the two 20-frame
# baselines 132 s apart that passed the acceptance gate on 2026-08-15.
HW_SIGMA_DOD = {
    "D15": 0.00055, "D12": 0.00057, "D24": 0.00055, "D19": 0.00070,
    "D14": 0.00209, "D22": 0.00153, "D10": 0.00988, "D20": 0.00827,
}
HW_SIGMA_DEFAULT = 0.002
LABELS = ("x_mm", "y_mm", "z_tip_mm")


# =============================================================================
# DATA
# =============================================================================
def dataset_provenance(d):
    """The physical setup the dataset was generated for, or None if the file
    predates the metadata."""
    if "nail_entry" not in d:
        return None
    def item(k, default=None):
        if k not in d:
            return default
        v = d[k]
        return v.item() if getattr(v, "shape", None) == () else v
    return {
        "nail_entry": str(item("nail_entry")),
        "sponge_mm": [float(v) for v in item("sponge_mm", [])],
        "nail_len_mm": float(item("nail_len_mm", float("nan"))),
        "nail_profile": [float(v) for v in item("nail_profile", [])],
        "nail_profile_keys": [str(s) for s in item("nail_profile_keys", [])],
        "z_tip_range_mm": [float(v) for v in item("z_tip_range_mm", [])],
        "voxel_mm": float(item("voxel_mm", float("nan"))),
    }


def load_dataset(path, apply_exclusions=False, verbose=True,
                 allow_no_provenance=False):
    d = np.load(path, allow_pickle=True)
    X = np.asarray(d["X"], dtype=np.float64)
    Y = np.asarray(d["Y"], dtype=np.float64)
    det = np.asarray([str(s) for s in d["pair_det"]])
    src = np.asarray([str(s) for s in d["pair_src"]])
    sep = np.asarray(d["pair_sep_mm"], dtype=np.float64)
    excl = np.asarray(d["pair_excluded"]).astype(bool) if "pair_excluded" in d \
        else np.zeros(X.shape[1], dtype=bool)

    prov = dataset_provenance(d)
    if prov is None and not allow_no_provenance:
        raise SystemExit(
            f"\n{path} carries no geometry metadata.\n\n"
            f"  It was generated before 2026-08-20, which means a 40 mm block, "
            f"a single-cone nail\n"
            f"  and top insertion. Training on it produces a model that scores "
            f"normally on its own\n"
            f"  held-out split and is wrong on the rig, with nothing in the "
            f"output to show it.\n\n"
            f"  If two .npz files are sitting side by side - one with a '(1)' "
            f"in the name, say -\n"
            f"  run:  python3 sim/dataset_info.py FILE_A.npz FILE_B.npz\n\n"
            f"  Pass --allow-no-provenance only to reproduce an old result "
            f"deliberately.")

    if verbose:
        print(f"[data] {path}")
        if prov:
            sx, sy, sz = prov["sponge_mm"]
            zlo, zhi = prov["z_tip_range_mm"]
            pf = dict(zip(prov["nail_profile_keys"], prov["nail_profile"]))
            print(f"[data] generated for: {sx:.0f}x{sy:.0f}x{sz:.0f} mm block, "
                  f"{prov['nail_entry']}-face insertion")
            print(f"[data]   nail {prov['nail_len_mm']:.0f} mm: "
                  f"taper {pf.get('taper_len_mm', 0):.0f} "
                  f"({pf.get('tip_dia_mm', 0):.1f}->{pf.get('shaft_dia_mm', 0):.1f} mm), "
                  f"shaft {pf.get('shaft_len_mm', 0):.0f}, "
                  f"head {pf.get('head_len_mm', 0):.0f} "
                  f"({pf.get('head_dia_mm', 0):.1f} mm)")
            print(f"[data]   z_tip {zlo:.0f}-{zhi:.0f} mm, "
                  f"voxel {prov['voxel_mm']} mm")
            print(f"[data] CHECK THAT AGAINST THE BENCH before reading any "
                  f"accuracy number below.")
        else:
            print(f"[data] *** no geometry metadata (pre-2026-08-20 file) ***")
        print(f"[data] X {X.shape}  Y {Y.shape}")
        for j, name in enumerate(LABELS):
            print(f"[data]   {name:>10}: {Y[:, j].min():7.2f} .. {Y[:, j].max():7.2f}")

    if excl.any():
        srcs = sorted(set(src[excl]))
        if apply_exclusions:
            keep = ~excl
            X, det, src, sep = X[:, keep], det[keep], src[keep], sep[keep]
            if verbose:
                print(f"[data] APPLIED exclusion mask: dropped {int(excl.sum())} "
                      f"pairs from {srcs}")
        elif verbose:
            print(f"[data] exclusion mask present ({int(excl.sum())} pairs, "
                  f"sources {srcs}) and NOT applied.")
            print(f"[data]   That mask is stale - D30 was excluded on evidence")
            print(f"[data]   that turned out to be an artefact. Use")
            print(f"[data]   --apply-exclusions only if you have re-verified it.")
    return X, Y, det, src, sep, prov


def measured_sigma(det_names):
    """Per-FEATURE dOD noise, from the measured per-detector table."""
    return np.array([HW_SIGMA_DOD.get(d, HW_SIGMA_DEFAULT) for d in det_names])


def split_indices(n, seed=0, frac=(0.70, 0.15, 0.15)):
    """Deterministic disjoint split. Returns (train, val, test) index arrays."""
    if abs(sum(frac) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_tr = int(round(frac[0] * n))
    n_va = int(round(frac[1] * n))
    return idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]


class Standardizer:
    """z-score, fitted on TRAIN ONLY.

    Fitting on the whole set leaks test statistics into training and quietly
    flatters every number downstream.
    """

    def __init__(self, eps=1e-12):
        self.mean = None
        self.std = None
        self.eps = eps

    def fit(self, A):
        self.mean = A.mean(axis=0)
        self.std = A.std(axis=0)
        self.std = np.where(self.std < self.eps, 1.0, self.std)
        return self

    def transform(self, A):
        return (A - self.mean) / self.std

    def inverse(self, A):
        return A * self.std + self.mean


def inject_noise(X, sigma, rng):
    """Fresh Gaussian draw at each feature's MEASURED noise level."""
    return X + rng.normal(0.0, 1.0, size=X.shape) * sigma[None, :]


# =============================================================================
# METRICS
# =============================================================================
def per_axis_errors(Y_true, Y_pred):
    err = Y_pred - Y_true
    return {
        "mae": np.abs(err).mean(axis=0),
        "rmse": np.sqrt((err ** 2).mean(axis=0)),
        "bias": err.mean(axis=0),
        "p90": np.percentile(np.abs(err), 90, axis=0),
    }


def trivial_baseline(Y_train, Y_eval):
    """Predict the training mean for everything. The number every model must
    beat, and the one most easily forgotten."""
    pred = np.repeat(Y_train.mean(axis=0)[None, :], len(Y_eval), axis=0)
    return per_axis_errors(Y_eval, pred)


def euclidean_error(Y_true, Y_pred):
    return np.sqrt(((Y_pred - Y_true) ** 2).sum(axis=1))


def error_by_depth(Y_true, Y_pred, edges=None, n_bins=5):
    """Localisation error vs tip depth. Diffuse optics loses depth resolution
    fast, so a single average hides the part we most need to know.

    Bin edges are derived from the DATA by default. They used to be hardcoded
    at (4, 8, 12, 16, 19, 22), which was the old 4-22 mm range; against the
    current 5-18 mm labels that silently produced an empty top bin and an
    under-populated bottom one, so the report looked thinner than the data
    actually was.
    """
    z = Y_true[:, 2]
    if edges is None:
        lo, hi = float(np.min(z)), float(np.max(z))
        edges = np.linspace(lo, hi + 1e-9, n_bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (z >= lo) & (z < hi)
        if m.sum() == 0:
            continue
        out.append({
            "lo": float(lo), "hi": float(hi), "n": int(m.sum()),
            "mae_xyz": np.abs(Y_pred[m] - Y_true[m]).mean(axis=0),
            "euclid": float(euclidean_error(Y_true[m], Y_pred[m]).mean()),
        })
    return out


def format_report(name, Y_train, Y_true, Y_pred):
    e = per_axis_errors(Y_true, Y_pred)
    b = trivial_baseline(Y_train, Y_true)
    lines = [f"\n=== {name}  (n={len(Y_true)}) ===",
             f"{'axis':>10} {'MAE':>8} {'RMSE':>8} {'p90':>8} {'bias':>8} "
             f"{'baseline MAE':>13} {'gain':>7}"]
    for j, lab in enumerate(LABELS):
        gain = b["mae"][j] / max(e["mae"][j], 1e-12)
        lines.append(f"{lab:>10} {e['mae'][j]:8.2f} {e['rmse'][j]:8.2f} "
                     f"{e['p90'][j]:8.2f} {e['bias'][j]:+8.2f} "
                     f"{b['mae'][j]:13.2f} {gain:6.1f}x")
    d = euclidean_error(Y_true, Y_pred)
    lines.append(f"{'3D':>10} {d.mean():8.2f} {'':>8} {np.percentile(d,90):8.2f}"
                 f"   (mean / p90 Euclidean, mm)")
    lines.append("\n  error vs tip depth:")
    lines.append(f"  {'z range':>12} {'n':>5} {'MAE x':>7} {'MAE y':>7} "
                 f"{'MAE z':>7} {'3D':>7}")
    for r in error_by_depth(Y_true, Y_pred):
        band = "{}-{} mm".format(r["lo"], r["hi"])
        lines.append(f"  {band:>12} "
                     f"{r['n']:5d} {r['mae_xyz'][0]:7.2f} {r['mae_xyz'][1]:7.2f} "
                     f"{r['mae_xyz'][2]:7.2f} {r['euclid']:7.2f}")
    return "\n".join(lines)


# =============================================================================
# MODEL  (torch is imported lazily so the pipeline above stays testable)
# =============================================================================
def build_model(n_in, n_out=3, width=128, depth=3, dropout=0.10):
    import torch.nn as nn
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.LayerNorm(width), nn.GELU(),
                   nn.Dropout(dropout)]
        d = width
    layers += [nn.Linear(d, n_out)]
    return nn.Sequential(*layers)


def train(npz, out_dir, epochs=400, batch=64, lr=2e-3, weight_decay=1e-4,
          width=128, depth=3, dropout=0.10, seed=0, noise=True,
          noise_scale=1.0, apply_exclusions=False, patience=60,
          allow_no_provenance=False):
    # Dataset first, torch second. Validating the data costs milliseconds and
    # needs no GPU; importing torch is slow and environment-dependent. With the
    # order reversed, a missing torch masked a wrong-dataset error, and the
    # provenance gate could not be exercised anywhere torch was unavailable.
    X, Y, det, src, sep, prov = load_dataset(
        npz, apply_exclusions, allow_no_provenance=allow_no_provenance)

    import torch
    sigma = measured_sigma(det)
    print(f"[noise] injection {'ON' if noise else 'OFF'}, scale {noise_scale}, "
          f"per-feature sigma {sigma.min():.5f}..{sigma.max():.5f} dOD")

    tr, va, te = split_indices(len(X), seed)
    print(f"[split] train {len(tr)}  val {len(va)}  test {len(te)}")

    xs = Standardizer().fit(X[tr])
    ys = Standardizer().fit(Y[tr])

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    model = build_model(X.shape[1], 3, width, depth, dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = torch.nn.MSELoss()
    rng = np.random.default_rng(seed + 1)

    def to_t(a):
        return torch.tensor(a, dtype=torch.float32, device=dev)

    Xva = to_t(xs.transform(X[va]))
    Yva = to_t(ys.transform(Y[va]))

    best, best_state, bad = np.inf, None, 0
    hist = []
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(tr))
        tot = 0.0
        for lo in range(0, len(perm), batch):
            b = tr[perm[lo:lo + batch]]
            xb = X[b]
            if noise:
                # fresh draw every batch, every epoch - augmentation, not
                # a one-off corruption of the dataset
                xb = inject_noise(xb, sigma * noise_scale, rng)
            xb = to_t(xs.transform(xb))
            yb = to_t(ys.transform(Y[b]))
            opt.zero_grad()
            out = model(xb)
            l = lossf(out, yb)
            l.backward()
            opt.step()
            tot += float(l) * len(b)
        sched.step()

        model.eval()
        with torch.no_grad():
            vl = float(lossf(model(Xva), Yva))
        hist.append((ep, tot / len(tr), vl))
        if vl < best - 1e-6:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print(f"[train] early stop at epoch {ep} (no val gain for {patience})")
                break
        if ep % 25 == 0 or ep == epochs - 1:
            print(f"[train] epoch {ep:4d}  train {tot/len(tr):.5f}  val {vl:.5f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    def predict(A):
        with torch.no_grad():
            return ys.inverse(model(to_t(xs.transform(A))).cpu().numpy())

    print(format_report("VALIDATION (clean features)", Y[tr], Y[va], predict(X[va])))
    print(format_report("TEST (clean features)", Y[tr], Y[te], predict(X[te])))

    # The number that actually predicts hardware behaviour: evaluate on
    # features carrying the measured instrument noise.
    Xte_noisy = inject_noise(X[te], sigma, np.random.default_rng(12345))
    print(format_report("TEST (+ measured hardware noise)", Y[tr], Y[te],
                        predict(Xte_noisy)))

    os.makedirs(out_dir, exist_ok=True)
    ckpt = os.path.join(out_dir, "spongenet_model.pt")
    torch.save({"state_dict": model.state_dict(),
                "x_mean": xs.mean, "x_std": xs.std,
                "y_mean": ys.mean, "y_std": ys.std,
                "pair_det": det, "pair_src": src, "pair_sep_mm": sep,
                "labels": list(LABELS),
                # The physical setup this model is valid for. Without it a
                # checkpoint is just weights, and weights trained for
                # bottom-face insertion into a 25 mm block will happily emit
                # three confident numbers for any other setup.
                "provenance": prov,
                "dataset": os.path.abspath(npz),
                "arch": {"n_in": X.shape[1], "width": width, "depth": depth,
                         "dropout": dropout}}, ckpt)
    with open(os.path.join(out_dir, "history.json"), "w") as fh:
        json.dump([{"epoch": e, "train": t, "val": v} for e, t, v in hist], fh, indent=1)
    print(f"\n[save] {ckpt}")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="spongenet_mcx_dataset.npz")
    ap.add_argument("--out", default="model")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-noise", action="store_true",
                    help="disable measured-noise augmentation (for A/B only)")
    ap.add_argument("--noise-scale", type=float, default=1.0)
    ap.add_argument("--allow-no-provenance", action="store_true",
                    help="train on a pre-2026-08-20 dataset that does not "
                         "record its geometry. Only for reproducing old "
                         "results deliberately.")
    ap.add_argument("--apply-exclusions", action="store_true",
                    help="honour pair_excluded. Stale as of 2026-08-15 - see the header.")
    a = ap.parse_args()
    train(a.npz, a.out, a.epochs, a.batch, a.lr, a.weight_decay, a.width,
          a.depth, a.dropout, a.seed, not a.no_noise, a.noise_scale,
          a.apply_exclusions,
          allow_no_provenance=a.allow_no_provenance)


if __name__ == "__main__":
    main()
