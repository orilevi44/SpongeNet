# Acceptance checklist — post-rewire validation

Run in this order. Each step has a hard pass/fail. Do not proceed past a failure.

Conditions for all of it: sponge on the board, box sealed, **battery only**,
10 minutes of warm-up before the first click.

---

## Step 0 — the map, before anything else

You already caught this: the host was reading a stale `optode_map.json` and
reporting **113 valid pairs**. The correct number is **58 valid / 45 after the
D5+D6 exclusion**.

The header of every run prints it. **If the first line doesn't say 58/45, stop
and fix the file** — everything downstream inherits the wrong geometry, and
nothing else will complain.

Also confirm the boot banner shows `v2.2` and `#LEDMAP,verified,8,sources,850nm only`.

---

## Step 1 — Test Link ✅ (already passed)

600/600, zero all-zero reads. Nothing more needed.

---

## Step 2 — Dark Test

| check | pass | why |
|---|---|---|
| `#ZERO_REJECTS` | **0** | anything else and the link is dropping reads again |
| worst-channel std | **< 2 counts** | this is the noise floor of every feature |
| per-channel verdict | all `ok` | the script flags noise, not offset |
| within/between ratio | ~√n = 10 | much lower means drift, not white noise |
| excess above the common floor | **< 1 %** | this is the light-leak test |

### The dark floor itself is a diagnostic

You mentioned it's sitting around **1600 counts**. That is worth explaining
before proceeding, because it was **43 counts** on the last clean run.

The TIA offset belongs to the *amplifier channel*, not the photodiode, so
rewiring which detector feeds which TIA should not have changed it. Three
possibilities, and the dark output distinguishes them:

- **all 8 channels near-identical at ~1600** → a shared DC shift. Something
  changed on the bias/supply side when you re-secured the wiring. Not
  necessarily bad (it costs 7 % of headroom), but it should be understood.
- **strongly varying across channels, monotonic in x or y** → residual light.
  Chase it; it directly costs SNR on the affected channels.
- **one or two channels high, rest low** → a localised leak, as D16/D11 were.

Report the per-channel means either way.

---

## Step 3 — Calibrate (empty sponge)

| check | pass |
|---|---|
| every source status | `ok` |
| peak counts | **10 700 – 14 980** (50–70 % of the 21 400 rail; target 12 840) |
| `TOO BRIGHT even at minimum drive` | must not appear |
| `TOO DIM even at full drive` | must not appear |
| `drive_calibration.json` written | yes |

**Expect the drive spread to change.** It was 57× on the old footprint; the
detectors have moved, so the light each source delivers to its brightest
detector is different. A different spread is correct, not a fault.

`TOO BRIGHT at minimum` would mean a source floods even at duty 1 — that needs
physical attenuation, not software. `TOO DIM at full` means it can't reach 60 %,
so that source's pairs will be weak.

---

## Step 4 — Capture Baseline, frames = 1

| check | pass |
|---|---|
| railed readings | **0** |
| `zero_dropped` | **0** |
| usable pairs | **45** (58 if D5/D6 turn out clean) |

### Per-source structure — the D5/D6 verdict

Predicted max/min ratio from geometry alone, at μₐ = 0.003, μ′ₛ = 1.5:

| src | separations | predicted ratio |
|---|---|---|
| D3 | 16.8 – 45.1 mm | ~195× |
| D29 | 15.7 – 39.7 mm | ~105× |
| D25 | 15.7 – 39.7 mm | ~105× |
| D30 | 15.9 – 37.2 mm | ~65× |
| D26 | 15.9 – 37.2 mm | ~65× |
| D2 | 16.0 – 36.0 mm | ~52× |
| **D6** | 20.1 – 40.0 mm | ~40× |
| **D5** | 19.3 – 33.7 mm | ~16× |

These are order-of-magnitude, not exact — μ′ₛ is still a guess. What matters is
the **comparison**: on the old footprint D5 and D6 gave **3.0× and 2.5×** against
predictions of this order, which is what identified the surface leak.

- **D5/D6 now near their predictions** → the leak is gone. Drop the exclusion and
  you go from 45 to **58 pairs**, a 29 % larger feature vector.
- **still stuck around 2–3×** → the leak survived the rewire. Keep the exclusion.

Either way, update `_dataset_exclusions` in the JSON — the current entry is
explicitly marked stale.

---

## What actually limits the dataset

ΔOD noise is **not constant across pairs**:

```
sigma_dOD = sigma_counts / (signal_counts x ln10)
```

| signal | σ=0.2 counts | σ=0.5 | σ=2.0 |
|---|---|---|---|
| 12 840 | 6.8e-6 | 1.7e-5 | 6.8e-5 |
| 2 000 | 4.3e-5 | 1.1e-4 | 4.3e-4 |
| 500 | 1.7e-4 | 4.3e-4 | 1.7e-3 |
| 100 | 8.7e-4 | 2.2e-3 | 8.7e-3 |

A nail is a strong perturbation — expect ΔOD of 0.01–0.1 on the pairs its banana
crosses. Taking 0.005 as a conservative floor, the maximum tolerable noise is:

| weakest pair | max σ_counts for 3σ detection |
|---|---|
| 2 000 counts | 7.7 |
| 1 000 counts | 3.8 |
| 500 counts | 1.9 |
| 200 counts | 0.8 |

Your quiet channels ran at **0.11 counts**. Noise is not your constraint.

**The real question is whether every pair gets enough signal.** Watch for pairs
under ~200 counts in the frame — those are the ones that will limit you, and the
fix is drive level or integration time, not noise reduction.

---

## After all four pass

Send the outputs and we'll set the D5/D6 decision, then start the real session:
20-frame opening baseline, anomaly captures, 30-minute baseline refresh, closing
baseline. Protocol in `docs/04_ml_data_protocol.md`.
