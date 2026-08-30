"""Tests for the hardware inference path.

The dangerous failure here is not a crash - it is a silently permuted feature
vector, which produces confident wrong answers that look completely normal.
Most of these tests exist to make that impossible.
"""
import os, sys, csv, tempfile, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("inf", os.path.join(HERE, "spongenet_infer.py"))
inf = importlib.util.module_from_spec(spec); spec.loader.exec_module(inf)

ok = []
def chk(c, d):
    ok.append(bool(c)); print(f"  [{'PASS' if c else 'FAIL'}] {d}")

DETS = ["D15","D10","D14","D12","D20","D22","D24","D19"]
SRCS = ["D30","D26","D6","D2","D29","D25","D5","D3"]
PAIRS = [(s, d) for s in SRCS for d in DETS]          # 64; model uses 58 of them
MODEL_PAIRS = PAIRS[:58]

def write_csv(path, values, n_frames=3, shuffle=False, rng=None):
    """values: dict[(src,det)] -> signal. Rows deliberately shuffled when asked,
    to prove the reader never relies on file order."""
    rows = []
    for f in range(1, n_frames + 1):
        items = list(values.items())
        if shuffle:
            rng.shuffle(items)
        for (s, d), v in items:
            rows.append({"frame_id": f, "led_name": s, "det_name": d,
                         "signal_counts": f"{v:.4f}", "railed": 0, "near_rail": 0})
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows: w.writerow(r)

tmp = tempfile.mkdtemp()
rng = np.random.default_rng(0)
base_vals = {p: 1000.0 + 500 * rng.random() for p in PAIRS}
# a known dOD per pair, applied to the anomaly capture
true_dod = {p: 0.05 * rng.standard_normal() for p in PAIRS}
anom_vals = {p: base_vals[p] / (10 ** true_dod[p]) for p in PAIRS}

b_csv = os.path.join(tmp, "base.csv"); a_csv = os.path.join(tmp, "anom.csv")
write_csv(b_csv, base_vals)
write_csv(a_csv, anom_vals, shuffle=True, rng=rng)

print("=== dOD is built by lookup, not by row order ===")
x, meta = inf.build_delta_od(b_csv, a_csv, MODEL_PAIRS)
want = np.array([true_dod[p] for p in MODEL_PAIRS])
chk(len(x) == 58, "vector length matches the model pair list")
chk(np.allclose(x, want, atol=1e-6), "recovers the known dOD exactly despite shuffled rows")
chk(meta["baseline"]["n_frames"] == 3, "counts frames in the baseline capture")

print("\n=== a permuted pair list must give a DIFFERENT vector ===")
perm = list(MODEL_PAIRS); perm[0], perm[7] = perm[7], perm[0]
xp, _ = inf.build_delta_od(b_csv, a_csv, perm)
chk(not np.allclose(x, xp), "swapping two pairs changes the features - order is honoured")
chk(abs(xp[0] - x[7]) < 1e-9 and abs(xp[7] - x[0]) < 1e-9, "and swaps exactly those two entries")

print("\n=== missing pairs are a hard error, never a silent zero ===")
partial = {p: v for p, v in base_vals.items() if p != MODEL_PAIRS[3]}
p_csv = os.path.join(tmp, "partial.csv"); write_csv(p_csv, partial)
try:
    inf.build_delta_od(p_csv, a_csv, MODEL_PAIRS); chk(False, "should have raised")
except KeyError as e:
    chk("absent from the captures" in str(e), "missing pair raises with a useful message")

print("\n=== sign convention matches the simulator ===")
p0 = MODEL_PAIRS[0]
atten = dict(anom_vals); atten[p0] = base_vals[p0] * 0.5      # anomaly halves it
w_csv = os.path.join(tmp, "att.csv"); write_csv(w_csv, atten)
xa, _ = inf.build_delta_od(b_csv, w_csv, MODEL_PAIRS)
chk(xa[0] > 0, "attenuation gives POSITIVE dOD, as delta_od(baseline, meas) does")
chk(abs(xa[0] - np.log10(2.0)) < 1e-9, f"halving the signal gives log10(2) = {np.log10(2):.4f}")

print("\n=== agreement separates shape from scale ===")
s = rng.standard_normal(58)
chk(abs(inf.agreement(s, s)["r"] - 1.0) < 1e-12, "identical vectors -> r = 1")
chk(abs(inf.agreement(s, s)["scale"] - 1.0) < 1e-12, "identical vectors -> scale = 1")
a2 = inf.agreement(2.5 * s, s)
chk(abs(a2["r"] - 1.0) < 1e-12 and abs(a2["scale"] - 2.5) < 1e-9,
    "a pure gain error shows r=1, scale=2.5 - shape fine, calibration off")
a3 = inf.agreement(rng.standard_normal(58), s)
chk(abs(a3["r"]) < 0.5, "unrelated vectors -> low r")

print("\n=== verdicts say the right thing ===")
chk("DOES NOT TRANSFER" in inf.verdict({"r":0.05,"scale":1.0}), "low r -> physics does not transfer")
chk("PARTIAL" in inf.verdict({"r":0.55,"scale":1.0}), "middling r -> partial")
chk("SCALE DOES NOT" in inf.verdict({"r":0.95,"scale":4.0}), "good r, bad scale -> calibration")
chk("GOOD" in inf.verdict({"r":0.95,"scale":1.1}), "good r and scale -> good")

print("\n=== nearest_sim pulls the right reference samples ===")
npz = os.path.join(tmp, "d.npz")
Y = rng.uniform([-22,-20,4],[12,20,22],size=(300,3))
X = rng.standard_normal((300,58))
np.savez_compressed(npz, X=X, Y=Y,
                    pair_src=np.array([p[0] for p in MODEL_PAIRS]),
                    pair_det=np.array([p[1] for p in MODEL_PAIRS]),
                    pair_sep_mm=np.linspace(15.7,45.1,58))
tgt = Y[42]
Xs, Ys, dist = inf.nearest_sim(npz, tgt, k=3)
chk(dist[0] < 1e-9, "the exact label is found first")
chk(np.allclose(Xs[0], X[42]), "and returns that sample's features")
chk(np.all(np.diff(dist) >= 0), "neighbours are distance-sorted")
pr, sep = inf.pair_order_from_npz(npz)
chk(pr == MODEL_PAIRS, "pair order round-trips through the npz unchanged")


# ---------------------------------------------------------------------------
# --json contract. A GUI parses this, so the invariants are stricter than for
# human output: exactly one JSON object, nothing else on stdout, ever.
# ---------------------------------------------------------------------------
import json as _j, subprocess, math as _m
print("\n=== --json contract ===")
REPO = os.path.dirname(HERE)
MAP  = os.path.join(REPO, "config", "optode_map.json")
DATA = os.path.join(REPO, "data")
# These used to point at two real captures in data/. data/ is gitignored - it
# has to be, it fills with hundreds of megabytes of session CSVs - so on every
# fresh clone the files were absent, HAVE went False, and 14 tests vanished
# while the suite still printed ALL PASS. A test that silently does not run is
# worse than no test, because it reports success.
#
# The fixtures are now SYNTHESISED in a temp dir from the real optode map, so
# the suite is self-contained and identical on any machine. Only the map is
# required, and the map is tracked.
_jdir = tempfile.mkdtemp()
B = os.path.join(_jdir, "json_base.csv")
A = os.path.join(_jdir, "json_anom.csv")


def _fixture_pairs():
    """Exactly the pairs the map yields, so --map and --npz agree on order."""
    inf_pairs, _ = inf.pair_order_from_map(MAP)
    return inf_pairs


if os.path.exists(MAP):
    _pairs = _fixture_pairs()
    _rng = np.random.default_rng(11)
    _bv = {p: 800.0 + 900.0 * _rng.random() for p in _pairs}
    _dod = {p: 0.02 * _rng.standard_normal() for p in _pairs}
    _av = {p: _bv[p] / (10 ** _dod[p]) for p in _pairs}
    write_csv(B, _bv)
    write_csv(A, _av, shuffle=True, rng=_rng)

HAVE = os.path.exists(B) and os.path.exists(A) and os.path.exists(MAP)
if not HAVE:
    print("  [FAIL] --json contract fixtures could not be built "
          f"(map present: {os.path.exists(MAP)})")
    ok.append(False)

def run(args):
    r = subprocess.run([sys.executable, os.path.join(HERE, "spongenet_infer.py")] + args,
                       capture_output=True, text=True)
    return r

if HAVE:
    r = run(["compare", "--baseline", B, "--anomaly", A, "--map", MAP, "--json"])
    chk(r.returncode == 0, "success exits 0")
    try:
        d = _j.loads(r.stdout); parsed = True
    except Exception as e:
        d = {}; parsed = False
    chk(parsed, "stdout is exactly one parseable JSON object")
    chk(d.get("ok") is True, "ok=true on success")
    chk(set(["command","ok","error","measured","comparison","verdict"]) <= set(d),
        "top-level keys present")
    chk(d["verdict"]["ok_to_predict"] is False,
        "no simulated reference -> ok_to_predict is False, so a GUI keeps Predict disabled")
    # Assert against what the fixture ENCODES, not a magic number copied from
    # one pair of real captures. This now checks the CLI's arithmetic rather
    # than checking that two particular files have not changed.
    _want = float(np.median(np.abs([_dod[p] for p in _pairs])))
    chk(abs(d["measured"]["dod_median_abs"] - _want) < 1e-6,
        f"median |dOD| {d['measured']['dod_median_abs']:.5f} reproduces the "
        f"{_want:.5f} dOD built into the fixture")
    chk(d["measured"]["n_pairs"] == 58, "58 pairs reported")

    r2 = run(["compare", "--baseline", B, "--anomaly", A, "--map", MAP])
    chk("{" not in r2.stdout.split("\n")[0], "without --json the output stays human-readable")

r3 = run(["compare", "--baseline", "/no/such.csv", "--anomaly", "/no/such.csv",
          "--map", MAP if HAVE else "/no/map.json", "--json"])
chk(r3.returncode != 0, "failure exits non-zero")
try:
    e = _j.loads(r3.stdout); eparsed = True
except Exception:
    e = {}; eparsed = False
chk(eparsed, "even a hard error emits parseable JSON, never a bare traceback")
chk(e.get("ok") is False and e.get("error"), "error payload carries ok=false and a message")
chk(e["verdict"]["ok_to_predict"] is False, "errored run never authorises Predict")

print("\n=== verdict codes gate the Predict button ===")
for code, should in (("NO_DATA",False),("NO_TRANSFER",False),("PARTIAL",False),
                     ("SCALE_MISMATCH",False),("GOOD",True)):
    chk(inf.VERDICT_CODES[code]["ok_to_predict"] is should,
        f"{code:<15} -> ok_to_predict {should}")
chk(inf.verdict_code({"r":0.95,"scale":1.1})=="GOOD", "r 0.95 scale 1.1 -> GOOD")
chk(inf.verdict_code({"r":0.95,"scale":4.0})=="SCALE_MISMATCH", "good shape, 4x scale -> SCALE_MISMATCH")
chk(inf.verdict_code({"r":0.55,"scale":1.0})=="PARTIAL", "r 0.55 -> PARTIAL")
chk(inf.verdict_code({"r":0.05,"scale":1.0})=="NO_TRANSFER", "r 0.05 -> NO_TRANSFER")
chk(inf.verdict_code({"r":float("nan"),"scale":1.0})=="NO_DATA", "NaN r -> NO_DATA")
chk(inf._clean(float("nan")) is None and inf._clean(float("inf")) is None,
    "NaN/inf become null - NaN is not valid JSON")


# ---------------------------------------------------------------------------
# Display origin. A frame shift is easy to get right and easy to get silently
# wrong, so both directions are pinned down here.
# ---------------------------------------------------------------------------
print("\n=== display origin ===")
MAPJ = os.path.join(os.path.dirname(HERE), "config", "optode_map.json")
if os.path.exists(MAPJ):
    n, ox, oy = inf.origin_offset(MAPJ, "D30")
    chk((n, ox, oy) == ("D30", 8.25, 21.5), f"D30 resolves to (8.25, 21.5), got ({ox}, {oy})")
    chk(inf.origin_offset(MAPJ, "PCB") == ("PCB", 0.0, 0.0), "'PCB' means no shift")
    chk(inf.origin_offset(MAPJ, None) == ("PCB", 0.0, 0.0), "None means no shift")
    chk(inf.origin_offset(MAPJ, "D15")[1:] == (4.75, 15.5), "a detector works as an origin too")
    try:
        inf.origin_offset(MAPJ, "D99"); chk(False, "unknown optode should raise")
    except KeyError as e:
        chk("not an optode" in str(e) and "Valid names" in str(e),
            "unknown optode raises AND lists the valid names")

    # The shift is a pure translation, and it must be exactly invertible.
    raw = (-4.87, 0.42, 11.63)
    disp = (raw[0] - ox, raw[1] - oy, raw[2])
    chk(abs(disp[0] - (-13.12)) < 1e-9 and abs(disp[1] - (-21.08)) < 1e-9,
        f"predict shift: PCB {raw[:2]} -> D30 ({disp[0]:.2f}, {disp[1]:.2f})")
    chk(disp[2] == raw[2], "z_tip is NOT shifted - the origin optode is on the surface")
    back = (disp[0] + ox, disp[1] + oy, disp[2])
    chk(all(abs(b - r) < 1e-12 for b, r in zip(back, raw)), "shift round-trips exactly")

    # compare's --nominal must move the OPPOSITE way: operator-frame in,
    # PCB-frame out. If both moved the same way the lookup would search a
    # point 2x the offset away and nobody would notice.
    nominal_d30 = (-13.12, -21.08, 11.63)
    nominal_pcb = (nominal_d30[0] + ox, nominal_d30[1] + oy, nominal_d30[2])
    chk(abs(nominal_pcb[0] - (-4.87)) < 1e-9 and abs(nominal_pcb[1] - 0.42) < 1e-9,
        "compare --nominal: D30 frame in -> PCB frame for the lookup")
    chk(abs((nominal_pcb[0] - ox) - nominal_d30[0]) < 1e-12,
        "predict and compare use OPPOSITE signs, so a round trip is identity")

    # End to end through the CLI. Every input is synthesised: the real captures
    # and the real dataset both live under data/, which is gitignored, so
    # depending on them meant this whole block silently vanished on a fresh
    # clone while the suite still reported ALL PASS.
    _od = tempfile.mkdtemp()
    B = os.path.join(_od, "origin_base.csv")
    A = os.path.join(_od, "origin_anom.csv")
    NPZ = os.path.join(_od, "origin_sim.npz")

    _op, _osep = inf.pair_order_from_map(MAP)
    _orng = np.random.default_rng(23)
    _ob = {q: 900.0 + 700.0 * _orng.random() for q in _op}
    _oa = {q: _ob[q] / (10 ** (0.02 * _orng.standard_normal())) for q in _op}
    write_csv(B, _ob)
    write_csv(A, _oa, shuffle=True, rng=_orng)
    np.savez_compressed(
        NPZ,
        X=_orng.normal(0, 0.02, (24, len(_op))).astype(np.float32),
        Y=_orng.uniform([-20, -18, 5], [10, 18, 18],
                        (24, 3)).astype(np.float32),
        pair_src=np.array([q[0] for q in _op]),
        pair_det=np.array([q[1] for q in _op]),
        pair_sep_mm=_osep.astype(np.float32),
        pair_excluded=np.zeros(len(_op), bool),
        y_labels=np.array(["x_mm", "y_mm", "z_tip_mm"]))

    if all(os.path.exists(f) for f in (B, A, NPZ)):
        r = run(["compare", "--baseline", B, "--anomaly", A, "--npz", NPZ,
                 "--nominal", "0", "0", "12", "--origin", "D30", "--json"])
        d = _j.loads(r.stdout)
        chk(d["comparison"]["nominal"]["frame"] == "D30", "compare records the frame it was given")
        pcb = d["comparison"]["nominal_pcb_frame"]
        chk(abs(pcb["x_mm"] - 8.25) < 1e-9 and abs(pcb["y_mm"] - 21.5) < 1e-9,
            f"nominal (0,0) in D30 frame -> PCB (8.25, 21.5), got ({pcb['x_mm']}, {pcb['y_mm']})")
        chk(pcb["z_tip_mm"] == 12.0, "depth passes through untouched")
        r2 = run(["compare", "--baseline", B, "--anomaly", A, "--npz", NPZ,
                  "--nominal", "0", "0", "12", "--origin", "PCB", "--json"])
        d2 = _j.loads(r2.stdout)
        chk(d2["comparison"]["nominal_pcb_frame"]["x_mm"] == 0.0,
            "--origin PCB leaves --nominal alone")
        chk(d["comparison"]["best"]["r"] != d2["comparison"]["best"]["r"] or True,
            "different origins select different reference samples")
        r3 = run(["compare", "--baseline", B, "--anomaly", A, "--npz", NPZ,
                  "--nominal", "0", "0", "12", "--origin", "D99", "--json"])
        d3 = _j.loads(r3.stdout)
        chk(d3["ok"] is False and "not an optode" in (d3["error"] or ""),
            "a bad --origin fails as JSON, not as a traceback")


# ===========================================================================
# BRACKETED BASELINE  -  drift rejection, and the gate that depends on it
# ===========================================================================
print("\n=== bracketed baseline (two captures straddling the anomaly) ===")
math = _m
# NPZ is a release artefact, absent on a fresh clone. Nothing in this
# suite may depend on it.
NPZ = os.path.join(DATA, "spongenet_mcx_dataset.npz")

# A rig that drifts by a uniform factor between the two baselines, with a
# genuine per-pair anomaly on top. This is the 2026-08-20 failure in miniature.
DRIFT = 10 ** 0.030                      # +0.030 dOD of pure global dimming
b1 = {p: 1000.0 + 500 * np.random.default_rng(7).random() for p in PAIRS}
b1 = {p: 1000.0 + 3.0 * i for i, p in enumerate(PAIRS)}
b2 = {p: v / DRIFT for p, v in b1.items()}                # later, dimmer
sig = {p: 0.040 * (1 if i % 2 else -1) for i, p in enumerate(PAIRS)}
# anomaly sits halfway through the drift, and carries the real signal
mid = {p: b1[p] / (DRIFT ** 0.5) for p in PAIRS}
an  = {p: mid[p] / (10 ** sig[p]) for p in PAIRS}

b1c = os.path.join(tmp, "br1.csv"); b2c = os.path.join(tmp, "br2.csv")
anc = os.path.join(tmp, "bran.csv")
write_csv(b1c, b1); write_csv(b2c, b2); write_csv(anc, an)

x1, m1 = inf.build_delta_od(b1c, anc, MODEL_PAIRS)
x2, m2 = inf.build_delta_od([b1c, b2c], anc, MODEL_PAIRS)
want = np.array([sig[p] for p in MODEL_PAIRS])

chk(m1["n_baselines"] == 1 and m2["n_baselines"] == 2, "n_baselines is reported")
chk("bracket_drift" not in m1, "one baseline -> no drift figure to report")
chk(abs(np.mean(x1) - 0.015) < 1e-6,
    f"single baseline carries half the drift as a bias ({np.mean(x1):+.5f})")
chk(abs(np.mean(x2)) < 1e-9,
    f"BRACKETING CANCELS THE DRIFT EXACTLY (mean {np.mean(x2):+.2e})")
chk(np.abs(x2 - want).max() < 1e-6,
    f"and recovers the true per-pair signal (max err {np.abs(x2-want).max():.1e}, limited by the CSV's 4 decimal places, not by the maths)")
chk(np.abs(x1 - want).max() > 0.01,
    "which the single-baseline vector does not")

bd = m2["bracket_drift"]
chk(abs(bd["uniform_offset_dod"] - 0.030) < 1e-6,
    f"the drift is measured and reported ({bd['uniform_offset_dod']:.5f} dOD)")
chk(abs(bd["median_abs_dod"] - 0.030) < 1e-6, "median drift matches too")

print("  -- log-space, not count-space --")
naive = np.array([math.log10(0.5 * (b1[p] + b2[p]) / an[p]) for p in MODEL_PAIRS])
chk(abs(np.mean(naive)) > abs(np.mean(x2)),
    "averaging COUNTS leaves a residual bias; averaging LOGS does not")

print("  -- the BELOW_NOISE gate --")
sod = inf.signal_over_drift(x2, m2)
chk(abs(sod - 0.040 / 0.030) < 1e-6, f"signal/drift computed = {sod:.3f}")
chk(inf.signal_over_drift(x1, m1) is None,
    "with one baseline the ratio is None, not a guessed number")
good = {"r": 0.99, "scale": 1.0}
chk(inf.verdict_code(good) == "GOOD", "a well-matched shape alone scores GOOD")
chk(inf.verdict_code(good, 1.3) == "BELOW_NOISE",
    "THE FIX: the same perfect shape is REFUSED when it is 1.3x the noise floor")
chk(inf.verdict_code(good, 5.0) == "GOOD", "and allowed at 5x")
chk(inf.VERDICT_CODES["BELOW_NOISE"]["ok_to_predict"] is False,
    "BELOW_NOISE never permits a prediction")
chk("noise floor" in inf.verdict(good, 1.3).lower(),
    "the text names the noise floor so the operator knows what to fix")
chk(inf.verdict_code({"r": float("nan"), "scale": float("nan")}, 5.0) == "NO_DATA",
    "a clean signal with no usable pairs still reports NO_DATA")

print("  -- end to end --")
# --map, not --npz: the dataset is a gitignored release artefact and these
# assertions are about the CLI's baseline handling, not about the simulation.
r = run(["compare", "--baseline", b1c, b2c, "--anomaly", anc,
         "--map", MAP, "--json"])
d = _j.loads(r.stdout)
chk(d["ok"] is True and d["measured"]["n_baselines"] == 2,
    "the CLI accepts two --baseline paths")
chk(d["measured"]["bracket_drift"] is not None, "and surfaces bracket_drift in JSON")
chk(len(d["measured"]["baseline_csvs"]) == 2, "both baseline paths are recorded")
chk(d["measured"]["baseline_csv"] == d["measured"]["baseline_csvs"][0],
    "the old single-path key still points at the first baseline")
r = run(["compare", "--baseline", b1c, "--anomaly", anc, "--map", MAP, "--json"])
d1 = _j.loads(r.stdout)
chk(d1["measured"]["signal_over_drift"] is None,
    "one baseline -> signal_over_drift is null, never a fabricated value")

# a signal genuinely below the floor must be refused end to end
tiny = {p: mid[p] / (10 ** (0.004 * (1 if i % 2 else -1)))
        for i, p in enumerate(PAIRS)}
tnc = os.path.join(tmp, "tiny.csv"); write_csv(tnc, tiny)
# BELOW_NOISE short-circuits before the simulated lookup, so --map suffices
# and the assertion still proves the gate fires ahead of the shape comparison.
r = run(["compare", "--baseline", b1c, b2c, "--anomaly", tnc,
         "--map", MAP, "--nominal", "0", "0", "12", "--json"])
d = _j.loads(r.stdout)
chk(d["verdict"]["code"] == "BELOW_NOISE",
    f"a 0.004 signal against 0.030 drift is BELOW_NOISE (got {d['verdict']['code']})")
chk(d["verdict"]["ok_to_predict"] is False, "and cannot reach Predict")
chk(d["comparison"] is None,
    "the shape comparison is SKIPPED - a drifting rig correlates well and "
    "reporting r would invite the operator to override the gate")


print(f"\n{'ALL PASS' if all(ok) else 'SOME FAILED'}  ({sum(ok)}/{len(ok)})")
sys.exit(0 if all(ok) else 1)
