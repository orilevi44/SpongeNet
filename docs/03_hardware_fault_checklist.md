# Hardware Fault Checklist — 2026-08-08

## STATUS

| # | Symptom | State |
|---|---|---|
| 1 | ADC all-zero reads | ✅ **RESOLVED** — 600/600 good. Was 50 Hz mains via the laptop charger's ground loop. Run on battery. |
| 2 | Readout not advancing (all 8 channels identical) | ✅ **RESOLVED** — DB15 must be tied to GND. Lifting it broke the channel stepping. |
| 3 | TIA DC pedestal vanished | ❌ **OPEN** — 8500 counts (1.297 V) → 44 counts (0.007 V) |
| 4 | All eight 740 nm LEDs dark | ❌ **OPEN** |
| 5 | Light leak at D16 / D11 | ❌ **OPEN** — still ~450–500 counts above the array floor |

**Do not undo either fix.** DB15 stays grounded; the laptop stays on battery
while measuring. Both were confirmed by direct before/after measurement.

---

## Before you change anything at the bench

The link is clean for the first time in several sessions. That makes this the
first opportunity to record a **trustworthy baseline** — and once you restore
the bias rail you can no longer measure the "without bias" case for comparison.

```bash
python host/data_logger.py --port COM14 --dark
python host/data_logger.py --port COM14 --drive 4096 --settle
python host/data_logger.py --port COM14 --calibrate --frames 1 --tag baseline_no_bias
```

Three things this pins down:

1. **The real noise floor.** Every `--dark` for several rounds was taken over a
   dropping link and explicitly marked untrustworthy. This one won't be.
2. **Whether τ changed.** The 869 µs figure was measured *with* the pedestal
   present. If that node reverse-biases the photodiodes, losing it raises
   junction capacitance and lengthens τ. `--drive 4096 --settle` keeps D10 and
   D13 below the rail, so it still gives a clean number.
3. **Whether `TIA_RAIL_COUNTS = 21400` is still correct.** That constant was
   measured with the bias present and is baked into every `railed` /
   `near_rail` / `usable` flag. If the rework moved the op-amp supply, every one
   of those flags is calibrated against a stale number. `g4096` on a near pair
   will show where it actually clamps.

---

## One thing to decide rather than assume

Losing the pedestal is not obviously a fault:

| | headroom |
|---|---|
| with pedestal | 12 900 counts |
| without | **21 356 counts** (+66 %) |

For dynamic range it is a *gain*. What it may cost depends on the circuit, which
can't be settled from the data alone: if that node reverse-biases the
photodiodes, you lose speed; negative excursions now clip at zero; and the
op-amp inputs may be sitting outside their linear region. The 719× structure in
the last frame says the gain path is healthy.

So worth answering deliberately: **restore the bias because the design needs it,
not reflexively because the number changed.**

---

## BASELINE CAPTURED 2026-08-08 (clean link, no bias, sponge in, sealed)

Reference numbers to compare against after the repair.

| | |
|---|---|
| noise floor, quiet channels | **0.11 counts = 17 µV** |
| noise floor, worst (D11, leak) | 1.51 counts |
| common dark floor | 43 counts |
| usable dynamic range | 4 602× = 12.2 bits (would be 16.0 bits without the leak) |
| τ | **22 µs** (D10 and D13 agree) |
| calibrated frame | 0 railed, 56 usable pairs, structure to 877× |

### ⚠️ τ changed by 40× when the bias vanished

| | τ | agreement |
|---|---|---|
| with bias | 869 µs | D10 said 869, D13 said 75 — inconsistent |
| without bias | **22 µs** | D10 and D13 both, agreeing |

Both runs had zero ADC rejects, so neither is obviously contaminated.

**This is the opposite of what I predicted.** Losing a photodiode reverse bias
*raises* junction capacitance and should *slow* the response. It got 40× faster.

That means the missing node is **not a passive DC bias — it is in the signal
path, setting the bandwidth.** A series resistor with a shunt capacitor to that
node would do exactly this: lose the node and you lose both the DC offset and
the filter, in one go.

Two consequences:

1. **Restoring it is clearly correct.** It's functional, not vestigial. The
   earlier "decide rather than assume" caveat is now settled.
2. **Re-measure `T_SETTLE_US` after the repair.** 8000 µs is safe either way
   (9.2 τ at 869 µs, 364 τ at 22 µs), but the true value should be re-derived.

---

## Probe list

### 1. The TIA bias reference

## The one number to hunt

**Find a node that used to sit at ~1.30 V and now reads ~0.006 V.**

That is the TIA bias reference. For a transimpedance stage with the photodiode
driving the summing node:

```
Vout = Vbias + I_photo × Rf
```

Lose `Vbias` and you keep the full signal but lose the pedestal — exactly what
the data shows. The gain is untouched, so the op-amp's main supply is still
present. Only the bias reference is gone.

---

## Why this is probably ONE fault, not two

A shared low-voltage rail feeding **both** the TIA bias network **and** the
AD7606's `VDRIVE` accounts for every observation at once:

- pedestal 1.30 V → 0.006 V — the bias node collapses
- all-zero SPI reads — `DOUTA` has no supply to drive the line
- identical dropout at 8/4/2/1 MHz — not a timing or signal-integrity problem
- 20 % → 50 % → 100 % over minutes — a contact getting progressively worse
- signal gain unaffected — the op-amp's main supply is a different rail

One loose jumper on that rail would do all of it. **Check that first**, before
pulling anything apart.

---

## Ruled out by the data

| Cause | Why it's excluded |
|---|---|
| Marginal signal integrity (clock too fast, wires too long) | Corrupts *bits* and scales with clock speed. You measured 100 % dropout identically at 8, 4, 2 and 1 MHz. |
| BUSY stuck high | `adcReadOnce()` would time out and print `#ERR,ADC timeout`. That never appeared. |
| PCA9685 fault | Still ACKs at 0x40, `MODE1 = 0x20`, all eight 850 nm LEDs still light. |
| Firmware | Same binary produced clean data an hour earlier. |

---

## Probe order, with expected values

Power on, run nothing, and measure. Compare against the known-good column.

| # | Node | Known good | Now | If wrong |
|---|---|---|---|---|
| 1 | **TIA bias reference** (op-amp non-inverting inputs) | **~1.30 V** | ? | This is symptom 2 directly. Trace it back to its source. |
| 2 | **AD7606 `VDRIVE`** | 3.3 V or 5 V, matching Mega logic | ? | Unpowered `VDRIVE` = `DOUTA` cannot drive = all-zero reads. |
| 3 | Whatever rail feeds **both** #1 and #2 | — | ? | If they share one, this is your single fault. |
| 4 | AD7606 `AVCC` / `DVCC` | 5 V | ? | |
| 5 | TIA op-amp V+ supply | ~3.3 V (sets the 21400-count clamp) | ? | If this dropped, the rail constant is now wrong too. |
| 6 | `REFCAPA` / `REFCAPB` | ~2.5 V with their caps fitted | ? | A bad reference gives *wrong* readings, not zeros — check anyway. |

Then continuity, Mega ↔ AD7606:

- pin 50 ↔ `DOUTA` (**MISO** — the direct path to all-zero reads)
- pin 53 ↔ `CS` (if never asserted, `DOUTA` stays tri-stated → reads 0)
- pin 52 ↔ `SCK`
- pin 4 ↔ `CONVST`, pin 5 ↔ `BUSY`, pin 7 ↔ `RESET`

---

## Before you touch a connector — run `--link`

```bash
python host/data_logger.py --port COM14 --link
```

The dropout pattern is oddly tight: zeros per 100-sample block were
45, 45, 47, 48, 45, 45, 45, 45, 49, 50, 45… — mode 45, standard deviation 1.64.
A purely mechanical intermittent contact scatters far more than that. Roughly
every other read failing, block after block, looks **systematic**.

`--link` classifies 600 reads and tells you which it is:

- **all-zero vs partial-zero.** Partial-zero means the transfer starts and then
  loses bits — the link exists but is marginal. All-or-nothing means a line that
  is fully absent when it fails.
- **run lengths.** Long unbroken runs of failures = mechanical, a contact opening
  and staying open. Short alternating singles = systematic timing, and reseating
  connectors will waste your afternoon.
- **zeros per channel.** If one detector channel dominates, the fault is on that
  channel rather than the shared bus.

Then `--monitor` while pressing each jumper in turn — the number reacts to the
culprit.

---

### 2. The 740 nm array

All eight dark, all eight 850 nm working. **Not a PCA9685 fault** — the odds of
8 random output failures landing exactly on the 8 channels wired to the 740 nm
parts are 1 in C(16,8) = 12 870. The chip has no idea what wavelength it drives.

Use `p<ch>` to hold a dead channel on, then measure:

| Probe | If | Then |
|---|---|---|
| PCA9685 output pin, channel commanded on | toggles | chip is fine — fault is downstream |
| | doesn't toggle | that output really is dead |
| Across one 740 nm LED, driven | full supply across it | open circuit: bad joint, reversed, or absent |
| | ~0 V | shorted, or not being driven |
| Available drive voltage vs the part's Vf | drive < Vf | **most likely cause** — 740 nm needs ~2.0–2.2 V, 850 nm only ~1.4–1.6 V, so a rail sized for the 850s starves the 740s |

Dead PCA channels: **1, 3, 4, 6, 9, 13, 14, 15**.

### 3. D5 and D6 — suspected direct surface path

An anomaly in the calibrated frame, worth 60 seconds while the board is open.

| src | valid separation range | sep ratio | signal ratio |
|---|---|---|---|
| D3 | 27.4 – 51.3 mm | 1.87× | **25.94×** |
| D2 | 16.0 – 43.5 mm | 2.72× | 12.33× |
| D5 | 16.4 – 39.7 mm | 2.42× | **3.04×** |
| D6 | 19.2 – 38.1 mm | 1.98× | **2.50×** |

D5 spans a *wider* separation range than D3 yet varies 8× *less*. That's
backwards for diffuse optics.

D5 and D6 sit closest to the detector band. A direct surface path — light
travelling along or around the board edge instead of through the sponge — adds a
large common term to all eight detectors and flattens the structure exactly this
way. Check the board edge near x = −23.75, y = +2.5 and +12.5 for a light path
that bypasses the medium.

This also matters for MCX: a surface short-circuit path has to be either blocked
physically or modelled explicitly, or the simulation won't match the hardware.

### 4. The D16 / D11 light leak

Those two channels sit ~450–500 counts above the array floor, and D16's noise
was 5.19 counts against D13's 0.135 — **38× worse**. It is the limiting factor
on dynamic range:

- with the leak: 1 336× = 10.4 bits
- if D16 matched the quiet channels: 52 840× = 15.7 bits

Best fit for the source: **x ≈ +16.5 mm, y ≈ +10.5 mm, essentially in the board
plane** — a few mm past D16/D11, entering edge-on rather than from above. Look
for light coupling in at that edge, or into the PCB substrate itself.

---

## Also worth raising with your supervisor

Until the 740 nm array is repaired this is a **single-wavelength system**. The
requirements doc assumes 740 + 850 for spectral contrast and the network was to
use the ratio between them. Geometric localisation of x, y, z, r still works at
850 nm alone, but it is a real departure from spec — better raised now, alongside
the MCX questionnaire, than at the demo.
