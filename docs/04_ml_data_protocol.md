# ML Data Collection Protocol — 850 nm baseline

Written against the hardware state frozen on 2026-08-08. Read §2 before running
anything: the way `--calibrate` is normally used would silently destroy the
signal you are trying to measure.

---

## 1. Operational baseline, from a data perspective

### What the instrument delivers

| | |
|---|---|
| Sources | **8**, all 850 nm — D30, D26, D6, D2, D29, D25, D5, D3 |
| Detectors | 8 — D16, D12, D14, D10, D11, D15, D9, D13 |
| Pairs per frame | 64, of which **56 are valid** (ρ ≥ 15 mm) |
| Separation range | 15.7 – 51.3 mm → probing depth roughly 5–25 mm |
| Frame time | **1.85 s** (budget 5 s) |
| Noise floor, quiet channels | **0.11 counts = 17 µV** |
| Noise floor, worst channel (D11) | 1.51 counts |
| Usable dynamic range | 4 602× = **12.2 bits** |
| τ (no-bias state) | **22 µs**; `T_SETTLE_US = 8000` is 364 τ |
| ADC link | 0 dropouts — **only on battery power** |

### Known quirks the dataset inherits

**1. Single wavelength.** No spectral contrast. Localisation is purely
geometric. The requirements doc assumes 740 + 850; this is a documented
departure.

**2. Per-source drive varies 57×** (D30 at 14, D3 at 793). Raw counts are **not
comparable across sources**. See §2.

**3. Static light leak at D16 / D11.** They sit 426 and 468 counts above the
array floor, and carry 10× the noise of the quiet channels. This is what limits
you to 12.2 bits instead of 16.0. It is *static*, so it cancels in a
differential feature — but it permanently costs SNR on those two channels.

**4. Suspected surface path at D5 and D6.** Both show far less separation-
dependence than geometry predicts (D5: 2.42× separation range → only 3.04×
signal variation, where D3 gives 25.94× over a *narrower* range). Almost
certainly light bypassing the sponge around the board edge. Cancels in a
differential feature as long as nothing moves. **Must be blocked or explicitly
modelled in MCX**, or simulation and hardware will not agree.

**5. No TIA bias.** Deliberate. Gives +66 % headroom and τ = 22 µs. Consequence:
signals cannot go below zero, so any negative excursion clips.

**6. Mains sensitivity.** The 50 Hz ground loop returns the moment the charger
is plugged in. **Battery only, for every acquisition.**

---

## 2. Drive and normalisation — read this before acquiring

### ⚠️ Never run `--calibrate` mid-dataset

`--calibrate` binary-searches each source until its brightest detector sits at
60 % of rail. That target does not care *why* the light changed:

| condition | peak before cal | cal response | peak after |
|---|---|---|---|
| no tumour | 12 840 | ×1.00 | 12 840 |
| tumour, 20 % absorption | 10 272 | ×1.25 | **12 840** |
| tumour, 50 % absorption | 6 420 | ×2.00 | **12 840** |

Calibrate before every acquisition and every measurement lands at 12 840 counts
regardless of what is in the sponge. You would be regressing against a quantity
the instrument actively holds constant.

**Calibrate once, on the empty sponge. Freeze. Reload it for every run.**

```bash
# ONCE, empty sponge:
python host/data_logger.py --port COM14 --calibrate
#   -> writes config/drive_calibration.json

# EVERY run thereafter:
python host/data_logger.py --port COM14 --load-cal --frames N --tag <label>
```

`--load-cal` pushes each drive and verifies the Arduino echoed it back; it
aborts rather than acquiring against a partly-loaded table.

### Why "divide by drive" doesn't work

Measured linearity over the valid window is **7–18 %** per channel. Signal is not
proportional to drive, so dividing by it bakes a 7–18 % per-source error into
every feature.

### What cancels the gain exactly

With `m[s][d] = g[s] · T[s][d]`, where `g` is the unknown gain from drive and `T`
is the optical path you actually want:

**(a) Per-source normalisation**

```
n[s][d] = m[s][d] / Σ_d m[s][d]
        = g[s]·T[s][d] / (g[s]·Σ_d T[s][d])      →  g cancels exactly
```

No linearity assumption. Costs one degree of freedom per source (56 → 48
independent numbers).

**(b) Differential vs a frozen baseline — recommended**

```
ΔOD[s][d] = log10( b[s][d] / m[s][d] )
```

where `b` is the same source at the same frozen drive on the empty sponge. This
cancels `g[s]` and the static geometry exactly, and ΔOD is what MCX produces
natively, so simulated and measured features live in the same space. Keeps all
56 numbers.

> **Correction (2026-08-08).** An earlier version of this document said the
> D5/D6 surface path "largely cancels" in ΔOD. **That was wrong.** What cancels
> is a *multiplicative* term:
>
> ```
> m = g·T,  b = g·T0   →  ΔOD = log10(T0/T)          g gone, exactly
> ```
>
> A surface path is *additive* — light that reaches the detector without ever
> traversing the region the anomaly sits in:
>
> ```
> m = T + L,  b = T0 + L  →  ΔOD = log10((T0+L)/(T+L))
> ```
>
> `L` does not cancel. It **dilutes** the contrast. See §2b below for the
> measured cost on D5 and D6.

#### 2b. Measured cost of the D5/D6 surface path

Inferring `L` from the compressed structure ratios (against D2, which spans a
nearly identical separation range and gives 12.33×):

| src | observed ratio | implied leak fraction, far pair | ΔOD suppression, far pair |
|---|---|---|---|
| D5 | 2.70× | **85 %** | **6.7×** |
| D6 | 1.96× | **91 %** | **11.8×** |

So on D5/D6's long-separation pairs, roughly 9 photons in 10 never went near the
anomaly, and the measured ΔOD is 7–12× smaller than the true value.

**It costs contrast, not detectability.** With a ΔOD noise floor of 2.0 × 10⁻⁵,
a true ΔOD of 0.01 still arrives 43–76× above noise even after suppression. But
those 13 pairs carry a systematically weakened signal.

**Handling, in order of preference:**

1. Fix it optically (see the note on reflective tape below).
2. Fit and subtract `L` per source from a two-component model
   (diffuse + direct) before computing ΔOD.
3. Drop D5 and D6 entirely: 56 → **43 valid pairs (77 %)**, and the remaining
   six sources are clean.

Whichever you choose, **apply it identically to the MCX training data.** If you
drop D5/D6 from the real data, drop them from the simulation too.

**Use (b) as the primary feature. Keep (a) as a fallback** for any session where
the baseline is suspect.

> The leak and surface terms only cancel if the geometry is identical between
> baseline and measurement. **Do not move the PCB or re-seat the sponge mid-
> session.** If you must, re-take the baseline.

### Architecture note

A 3D U-Net consumes a 3D volume. You have **56 scalars**. Two coherent paths:

1. **56 → MLP or 1D-CNN → (x, y, z, r).** Matches the requirements doc. Start here.
2. **56 → back-projection onto a voxel grid → 3D U-Net → voxel map.** Only worth
   the complexity if you want a spatial *map* rather than four numbers.

Feeding 56 scalars straight into a 3D U-Net has no well-defined input. Worth
settling before you build the training pipeline.

---

## 3. Capture procedure

### Session setup (once per session)

1. Laptop on **battery**. Charger physically unplugged.
2. Box sealed, sponge seated, PCB clamped. **Nothing moves from here on.**
3. Power on and wait **10 minutes** for LED and TIA thermal settling.
4. `--link` → require 600/600 good. Anything less, stop and fix.
5. `--dark` → require worst-channel std < 2 counts, `#ZERO_REJECTS,0`.

### Calibration (once, first session only)

6. Empty sponge, no anomaly. `--calibrate`. Check every source reports `ok`.
   Archive `config/drive_calibration.json` — this file defines the whole dataset.

### Baseline (start of every session)

7. `--load-cal --frames 20 --tag baseline_start`
   20 frames averaged is your `b[s][d]`. Also gives the per-pair repeatability
   that sets your detection threshold.

### Measurement

8. For each anomaly configuration:
   `--load-cal --frames 10 --tag pos_x12_y08_z10_r05`
   Encode true position and radius in the tag — that is your label.
9. **Every ~30 minutes, re-take a baseline** (`--tag baseline_mid_N`). Drift
   between baselines tells you whether the session is still valid.

### Session close

10. `--load-cal --frames 20 --tag baseline_end`
    Compare against `baseline_start`. If ΔOD between them exceeds your smallest
    anomaly signal, the session drifted and the data is suspect.

### Filtering

Use `usable == 1` from the CSV — it already excludes ρ < 15 mm, railed readings,
and flat sources. Confirm `zero_dropped == 0` in the frame output; a frame with
discarded reads is not trustworthy.

---

## 4. What this dataset is for

You cannot physically place enough anomalies to train a network from real data
alone — 56 numbers per frame, and a handful of achievable positions. **MCX
provides the bulk of the training set; this real data is for validation and
domain adaptation.**

Which makes two things critical:

- **Every quirk in §1 must be reproduced in the MCX model**, especially the
  D5/D6 surface path and the exact optode geometry.
- **The same normalisation must be applied to simulated and measured data.**
  Simulate ΔOD against a simulated empty-sponge baseline, not raw fluence.

Still blocked on the supervisor's answers (`docs/02_mcx_supervisor_questions.md`)
for sponge dimensions, optical properties, and anomaly material — those set the
simulation parameters.
