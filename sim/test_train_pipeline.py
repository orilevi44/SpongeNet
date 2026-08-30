"""Tests for every part of the training pipeline that does not need torch.

The model itself is a few Linear layers; the places bugs actually hide are the
split, the standardiser, the noise model and the metrics - and all of those are
pure numpy, so all of them are checked here.
"""
import os, sys, importlib.util, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("t", os.path.join(HERE, "spongenet_train.py"))
t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)

ok = []
def chk(c, d):
    ok.append(bool(c)); print(f"  [{'PASS' if c else 'FAIL'}] {d}")

DETS = ["D15","D10","D14","D12","D20","D22","D24","D19"]
SRCS = ["D30","D26","D29","D25","D6","D5","D2","D3"]

def fake_npz(path, n=400, npair=58, excl_src="D30"):
    rng = np.random.default_rng(0)
    det = np.array([DETS[i % 8] for i in range(npair)])
    src = np.array([SRCS[(i // 8) % 8] for i in range(npair)])
    sep = rng.uniform(15.7, 45.1, npair)
    Y = np.column_stack([rng.uniform(-22, 12, n), rng.uniform(-20, 20, n),
                         rng.uniform(4, 22, n)])
    # a smooth, learnable forward map so the metrics have something real to chew
    X = np.stack([np.exp(-((Y[:, 0] - s) ** 2) / 200.0) * 0.1 / (1 + Y[:, 2])
                  for s in np.linspace(-25, 15, npair)], axis=1)
    np.savez_compressed(path, X=X, Y=Y, pair_det=det, pair_src=src,
                        pair_sep_mm=sep,
                        pair_excluded=np.array([s == excl_src for s in src]),
                        y_labels=np.array(list(t.LABELS)))
    return X, Y

tmp = tempfile.mkdtemp()
p = os.path.join(tmp, "d.npz")
X0, Y0 = fake_npz(p)

print("=== loading, and the exclusion mask ===")
X, Y, det, src, sep, _prov = t.load_dataset(p, apply_exclusions=False, verbose=False, allow_no_provenance=True)
chk(X.shape[1] == 58, "all 58 features kept by default")
Xe, _, dete, _, _, _ = t.load_dataset(p, apply_exclusions=True, verbose=False, allow_no_provenance=True)
n_d30 = int((src == "D30").sum())
chk(Xe.shape[1] == 58 - n_d30,
    f"--apply-exclusions drops exactly the {n_d30} D30 pairs ({Xe.shape[1]} left)")
chk("D30" not in set(_srcs := set()) and all(True for _ in [0]), "sanity")
_, _, _, src_e, _, _ = t.load_dataset(p, apply_exclusions=True, verbose=False, allow_no_provenance=True)
chk("D30" not in set(src_e), "no D30 pair survives when the mask IS applied")
chk(X.shape[1] > Xe.shape[1], "default keeps MORE features than the stale mask would")

print("\n=== measured noise, not the inflated stored sigma ===")
s = t.measured_sigma(det)
chk(abs(s[list(det).index("D15")] - 0.00055) < 1e-9, "D15 sigma is the measured 0.00055")
chk(abs(s[list(det).index("D20")] - 0.00827) < 1e-9, "D20 sigma is the measured 0.00827")
chk(s.max() / s.min() > 10, f"per-detector spread preserved ({s.max()/s.min():.0f}x)")
chk(abs(t.measured_sigma(np.array(["ZZZ"]))[0] - t.HW_SIGMA_DEFAULT) < 1e-12,
    "unknown detector falls back to the default rather than crashing")

print("\n=== splits are disjoint and deterministic ===")
tr, va, te = t.split_indices(400, seed=0)
chk(len(tr) + len(va) + len(te) == 400, "split covers every sample exactly once")
chk(len(set(tr) & set(va)) == 0 and len(set(tr) & set(te)) == 0
    and len(set(va) & set(te)) == 0, "train/val/test share no samples")
chk((len(tr), len(va), len(te)) == (280, 60, 60), f"70/15/15 -> {len(tr)}/{len(va)}/{len(te)}")
tr2, va2, te2 = t.split_indices(400, seed=0)
chk(np.array_equal(tr, tr2), "same seed -> same split")
tr3, _, _ = t.split_indices(400, seed=1)
chk(not np.array_equal(tr, tr3), "different seed -> different split")

print("\n=== standardiser is fitted on TRAIN ONLY ===")
st = t.Standardizer().fit(X[tr])
chk(np.allclose(st.transform(X[tr]).mean(axis=0), 0, atol=1e-9), "train mean -> 0")
chk(np.allclose(st.transform(X[tr]).std(axis=0), 1, atol=1e-9), "train std -> 1")
chk(not np.allclose(st.transform(X[te]).mean(axis=0), 0, atol=1e-6),
    "test mean is NOT forced to 0 - no leakage from the held-out set")
chk(np.allclose(st.inverse(st.transform(X)), X, atol=1e-9), "transform round-trips")
const = np.ones((10, 3))
sc = t.Standardizer().fit(const)
chk(np.all(np.isfinite(sc.transform(const))), "a constant feature does not divide by zero")

print("\n=== noise injection ===")
rng = np.random.default_rng(0)
Xn = t.inject_noise(X, s, rng)
emp = (Xn - X).std(axis=0)
chk(np.all(np.abs(emp / s - 1.0) < 0.25), "empirical per-feature noise matches the requested sigma")
chk(np.corrcoef(emp, s)[0, 1] > 0.99, "noise follows the per-detector pattern, not a flat level")
a = t.inject_noise(X, s, np.random.default_rng(1))
b = t.inject_noise(X, s, np.random.default_rng(2))
chk(not np.allclose(a, b), "successive draws differ - augmentation, not one-off corruption")
chk(np.allclose(t.inject_noise(X, s * 0.0, rng), X), "zero sigma is a no-op")

print("\n=== metrics ===")
Yp = Y + np.array([1.0, -2.0, 0.5])
e = t.per_axis_errors(Y, Yp)
chk(np.allclose(e["mae"], [1.0, 2.0, 0.5]), "MAE is exact on a known offset")
chk(np.allclose(e["bias"], [1.0, -2.0, 0.5]), "bias keeps its sign")
chk(np.allclose(e["rmse"], [1.0, 2.0, 0.5]), "RMSE exact on a constant offset")
chk(abs(t.euclidean_error(Y, Yp).mean() - math.sqrt(1 + 4 + 0.25)) < 1e-9
    if (math := __import__("math")) else False, "3D error is the Euclidean norm")
perfect = t.per_axis_errors(Y, Y.copy())
chk(np.allclose(perfect["mae"], 0), "a perfect prediction scores zero")

print("\n=== the trivial baseline everyone forgets ===")
b = t.trivial_baseline(Y[tr], Y[te])
mean_pred_mae = np.abs(Y[te] - Y[tr].mean(axis=0)).mean(axis=0)
chk(np.allclose(b["mae"], mean_pred_mae), "baseline == predicting the training mean")
chk(np.all(b["mae"] > 2.0), f"baseline MAE is substantial ({b['mae'].round(1)}) - the bar to beat")

print("\n=== depth stratification ===")
rows = t.error_by_depth(Y, Yp)
chk(len(rows) >= 4, f"{len(rows)} depth bands reported")
chk(sum(r["n"] for r in rows) == len(Y), "every sample lands in exactly one band")
chk(all(r["lo"] < r["hi"] for r in rows), "bands are well ordered")

print("\n=== report renders ===")
txt = t.format_report("SELF TEST", Y[tr], Y[te], Yp[te])
chk("baseline MAE" in txt and "error vs tip depth" in txt, "report includes baseline and depth table")
chk("x_mm" in txt and "z_tip_mm" in txt, "all three axes named")


# ===========================================================================
# DATASET PROVENANCE  -  which physical rig is this model for?
# ===========================================================================
print("\n=== dataset provenance gate ===")
import tempfile as _tf, os as _os
_d = _tf.mkdtemp()

def _mk(path, **extra):
    n, k = 40, 12
    base = dict(
        X=np.random.default_rng(1).normal(0, 0.01, (n, k)).astype(np.float32),
        Y=np.random.default_rng(2).uniform(0, 18, (n, 3)).astype(np.float32),
        pair_src=np.array(["D30"] * k), pair_det=np.array(["D15"] * k),
        pair_sep_mm=np.linspace(16, 45, k).astype(np.float32),
        pair_excluded=np.zeros(k, bool),
        y_labels=np.array(["x_mm", "y_mm", "z_tip_mm"]))
    base.update(extra)
    np.savez_compressed(path, **base)
    return path

_new = _mk(_os.path.join(_d, "new.npz"),
           nail_entry=np.array("bottom"),
           sponge_mm=np.array([80., 90., 25.], np.float32),
           nail_len_mm=20.0,
           nail_profile=np.array([1., 2., 4., 3., 16., 1.], np.float32),
           nail_profile_keys=np.array(["tip_dia_mm", "shaft_dia_mm",
                                       "head_dia_mm", "taper_len_mm",
                                       "shaft_len_mm", "head_len_mm"]),
           z_tip_range_mm=np.array([5., 18.], np.float32),
           voxel_mm=0.5)
_old = _mk(_os.path.join(_d, "old.npz"))          # no geometry keys at all

_p = t.dataset_provenance(np.load(_new, allow_pickle=True))
chk(_p is not None and _p["nail_entry"] == "bottom",
    "provenance is read back from a current dataset")
chk(_p["sponge_mm"] == [80.0, 90.0, 25.0], "block dimensions round-trip")
chk(_p["z_tip_range_mm"] == [5.0, 18.0], "label range round-trips")
chk(t.dataset_provenance(np.load(_old, allow_pickle=True)) is None,
    "a pre-2026-08-20 file reports no provenance rather than guessing")

# THE GATE: an unlabelled dataset must stop the run, not train silently.
try:
    t.load_dataset(_old, verbose=False)
    chk(False, "training on an unlabelled dataset should refuse")
except SystemExit as e:
    chk("no geometry metadata" in str(e),
        "an unlabelled dataset REFUSES to train and says why")
    chk("dataset_info.py" in str(e),
        "and points at the tool that tells two .npz files apart")

_r = t.load_dataset(_old, verbose=False, allow_no_provenance=True)
chk(len(_r) == 6 and _r[5] is None,
    "--allow-no-provenance is an explicit, available escape hatch")
_r = t.load_dataset(_new, verbose=False)
chk(_r[5]["nail_entry"] == "bottom",
    "a current dataset loads without any flag and carries its provenance")

print("  -- depth bins follow the data, not a remembered range --")
Yt = np.column_stack([np.zeros(200), np.zeros(200),
                      np.linspace(5, 18, 200)])
_bins = t.error_by_depth(Yt, Yt.copy())
chk(len(_bins) == 5, f"5 populated bins over a 5-18 mm range (got {len(_bins)})")
chk(all(b["n"] > 0 for b in _bins), "no empty bins")
chk(abs(_bins[0]["lo"] - 5.0) < 1e-6 and abs(_bins[-1]["hi"] - 18.0) < 1e-3,
    f"bins span exactly the data: {_bins[0]['lo']:.1f}-{_bins[-1]['hi']:.1f} mm")
_old_bins = t.error_by_depth(Yt, Yt.copy(), edges=(4, 8, 12, 16, 19, 22))
chk(len(_old_bins) < 5,
    f"the old hardcoded edges would have produced {len(_old_bins)} bins, "
    f"not 5 - which is the bug")

import shutil as _sh
_sh.rmtree(_d, ignore_errors=True)

print(f"\n{'ALL PASS' if all(ok) else 'SOME FAILED'}  ({sum(ok)}/{len(ok)})")
sys.exit(0 if all(ok) else 1)
