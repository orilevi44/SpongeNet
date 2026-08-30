# SpongeNet / BrainChip — Illumination & Sampling Strategy (Task 1)

**Status:** proposal for iterative hardware testing. Nothing here is final — each strategy is written so you can run it, report numbers back, and we refine.

**Naming rule:** every optode is referred to by its exact PCB silkscreen designator (D1…D32). No invented indices.

---

## 0. What the geometry already tells us (computed from the JSON)

Before choosing a strategy, some hard facts fell out of the coordinate file. These constrain everything downstream.

### 0.1 Optode layout summary

| Group | Designators | Location |
|---|---|---|
| Detectors (row A) | D16, D12, D14, D10 | y = +6.0 mm, x = +13.75 / +4.75 / −4.75 / −13.75 |
| Detectors (row B) | D11, D15, D9, D13 | y = +15.5 mm, same x values |
| 740 nm top | D32, D31 | y = +21.5 mm |
| 850 nm top | D30, D29 | y = +21.5 mm |
| 740 nm bottom | D27, D28 | y = −21.5 mm |
| 850 nm bottom | D26, D25 | y = −21.5 mm |
| 740 nm left | D8, D1, D7, D4 | x = −23.75 mm |
| 850 nm left | D6, D5, D2, D3 | x = −23.75 mm |

Full optode footprint: **37.5 mm (x) × 43.0 mm (y)**. All 8 active detectors sit in a narrow band **y = +6 to +15.5 mm**.

### 0.2 The ≥15 mm constraint — valid channel count

Of the 128 possible source–detector (S-D) pairs, **110 satisfy ρ ≥ 15 mm**. The 18 invalid (too-close) pairs are all between the top LED row (y = +21.5) and detector row B (y = +15.5), plus the left LED column and the leftmost detectors D10 / D13.

**Excluded pairs (ρ < 15 mm) — do not feed these to the network:**

| Source | Excluded detectors (ρ in mm) |
|---|---|
| D32 (740) | D11 (6.0), D15 (10.8) |
| D31 (740) | D15 (10.8), D9 (6.0), D13 (11.2) |
| D30 (850) | D11 (8.1), D15 (6.9), D9 (14.3) |
| D29 (850) | D9 (7.8), D13 (7.2) |
| D8 (740) | D10 (13.8), D13 (10.0) |
| D1 (740) | D10 (10.0), D13 (14.1) |
| D7 (740) | D10 (13.8) |
| D6 (850) | D10 (11.9), D13 (10.4) |
| D5 (850) | D10 (10.6) |

Note this is a **software filter, not a hardware one** — you still read all 8 ADC channels every time (the AD7606 samples all 8 simultaneously, so a "close" channel costs nothing extra). Acquire everything; mask at the feature-extraction stage. The close pairs are actually *useful* as a superficial/surface reference channel.

### 0.3 Separation distribution and probing depth

Rule of thumb: the banana's peak sensitivity depth ≈ ρ/2 (range ρ/3 to ρ/2).

| ρ range | # valid pairs | Approx. peak depth |
|---|---|---|
| 15–20 mm | 18 | 5–10 mm |
| 20–25 mm | 15 | 7–12 mm |
| 25–30 mm | 21 | 8–15 mm |
| 30–35 mm | 13 | 10–18 mm |
| 35–40 mm | 30 | 12–20 mm |
| 40–45 mm | 8 | 13–22 mm |
| 45–55 mm | 5 | 15–28 mm |

Good news: a genuinely multi-depth dataset, roughly 5–25 mm. **This directly sets a question for the supervisor: the sponge should be ~25–40 mm thick, and the tumor placed within ~5–20 mm of the PCB face.** Anything deeper than ~25 mm is invisible to this array.

### 0.4 ⚠️ Two problems you should know about now

**Problem 1 — asymmetric coverage.** LEDs exist at x = −23.75 (left column, 8 of them) but there is **no corresponding right column**. Sensitivity midpoints are centered at x ≈ −5.1 mm, not 0. Density map (10 mm bins, count of valid-pair midpoints):

```
y\x     -20   -10     0    +10
+10       5    15    12      2
  0      10    14     0      0
-10      12    20    16      4
```

The region **x > +5 mm** is barely sampled. A tumor placed on the right side of the sponge will be much harder to localize than one on the left. Two implications: (a) tell the supervisor this, or (b) plan to physically rotate the PCB 180° and take a second acquisition to synthesize the missing coverage. **Option (b) is cheap and I strongly recommend it** — it doubles your effective array and the MCX simulation can model it exactly.

**Problem 2 — dynamic range.** Estimated ratio between the strongest valid pair (ρ = 15.5 mm) and the weakest (ρ = 51.3 mm), using CW diffusion R(ρ) ∝ exp(−μ_eff·ρ)/ρ²:

| μ_a (/mm) | μ_s′ (/mm) | μ_eff (/mm) | Ratio 15.5 : 51.3 | Bits needed |
|---|---|---|---|---|
| 0.001 | 0.5 | 0.039 | 44 | 5.5 |
| 0.005 | 1.0 | 0.123 | 888 | 9.8 |
| 0.010 | 1.0 | 0.174 | 5 571 | 12.4 |
| 0.010 | 2.0 | 0.246 | 72 025 | 16.1 |
| 0.020 | 2.0 | 0.348 | 2.8 × 10⁶ | 21.4 |

The AD7606 gives 16 bits over ±5 V → **1 LSB = 152.6 µV**. If the sponge is white/uncolored (low μ_a) you fit comfortably. If it is dyed, dark, or wetted with an absorbing liquid, the far pairs (D27, D28, D26, D25, D3, D4 → all detectors) will sink into the noise floor. This is exactly why "what sponge?" is question #1 for the supervisor, and why Strategy C below (per-source drive scaling) exists.

---

## 1. Common building blocks (used by all strategies)

### 1.1 Drive the PCA9685 in full-ON / full-OFF, not PWM

For pure TDM, **do not** use fractional PWM duty for brightness. The PCA9685's PWM (24–1526 Hz) will beat against your ADC sampling and put a large ripple on every reading. Use the dedicated bits:

- **Full ON:** set bit 4 of `LEDn_ON_H` (register 0x07 + 4n).
- **Full OFF:** set bit 4 of `LEDn_OFF_H`.

Brightness control, if you need it, should come from the **series resistor / driver stage**, or from Strategy C's integration-time scaling — not from duty cycle. (If you later *do* want PWM dimming, set `PRE_SCALE` for ≥1 kHz and make the ADC integration window an exact integer number of PWM periods.)

Also: set the Wire bus to **400 kHz** (`Wire.setClock(400000)`), otherwise each LED switch costs ~600 µs instead of ~150 µs.

**Hardware check before any of this:** the PCA9685 sinks max 25 mA per channel and 400 mA per device. Confirm whether the LEDs are driven directly from the PCA9685 outputs or through transistors, and what the resulting forward current is. This is on the questionnaire.

### 1.2 Always measure dark, always subtract

Every strategy pairs each illuminated measurement with a **dark measurement taken immediately before or after, with all 16 LEDs off**. Subtracting removes, in one step:

- TIA input offset voltage and its thermal drift
- Photodiode dark current
- Steady-state ambient (room light DC component)
- AD7606 offset error

This is non-negotiable. `signal = V_lit − V_dark`.

### 1.3 Integrate over an integer number of mains periods

Fluorescent and LED room lighting flicker at 2× mains. In Israel mains is **50 Hz → 20.0 ms period**. If your averaging window is an exact multiple of 20 ms, the mains component integrates to ~zero. (If the lab has any 60 Hz equipment, 100 ms is the common multiple of both.)

Concretely: sample continuously at ~1 kHz for 20 ms → 20 samples → average. That single choice usually kills more ambient noise than any amount of shielding.

### 1.4 Timing budget — you have enormous headroom

The requirement is a full scan in < 5 s. Reality:

| Dwell per phase | Full 16-LED frame (light+dark) | Frame rate |
|---|---|---|
| 5 ms | 0.16 s | 6.25 Hz |
| 20 ms (1 mains period) | 0.64 s | 1.56 Hz |
| 40 ms | 1.28 s | 0.78 Hz |
| 80 ms | 2.56 s | 0.39 Hz |

Even at 80 ms/phase you are at half the budget. **Spend the headroom on averaging, not on speed.** Serial is not the bottleneck either: 256 B binary/frame = 22 ms at 115200; 896 B ASCII/frame = 78 ms.

### 1.5 Settling time is the unknown you must measure first

LED turn-on is fast (µs). The **TIA is not**. With a large feedback resistor (likely 1–10 MΩ for a VBPW34S at these light levels) plus feedback capacitance, τ can be 10 µs to several ms. The AD7606's on-chip anti-alias filter adds more.

**First experiment, before anything else:** turn on one LED (suggest **D32**, since it has the shortest valid path, 15.5 mm to D16) and sample ch0 continuously at max rate for 50 ms. Plot it. The time to reach 99.9 % of final value is your `T_SETTLE`. Everything below assumes you have measured this. My guess is 0.5–3 ms; if it's more than 5 ms, we need to talk about the TIA design.

---

## 2. Strategy A — Sequential TDM with paired dark frames (**recommended first test**)

The simplest thing that could possibly work. Baseline for everything else.

```
for each LED L in [D32, D30, D31, D29, D27, D26, D28, D25,
                   D8, D6, D1, D5, D7, D2, D4, D3]:
    all LEDs OFF
    wait T_SETTLE
    acquire N samples of all 8 ADC channels  -> V_dark[L][ch]   (mean)
    LED L full-ON
    wait T_SETTLE
    acquire N samples of all 8 ADC channels  -> V_lit[L][ch]    (mean)
    LED L full-OFF
    signal[L][ch] = V_lit - V_dark
```

**Parameters to start with:** `T_SETTLE = 3 ms`, `N = 20 samples over 20 ms`, → 16 × (3+20+3+20) ms ≈ **736 ms per frame**.

**Order matters.** The sequence above alternates wavelength and jumps between board regions (top → bottom → left) rather than walking neighbours in order. This spreads thermal load across the board instead of heating one corner, and decorrelates any slow drift from spatial position.

**What to report back to me:**

1. `T_SETTLE` measured (§1.5).
2. `V_dark` mean and std-dev per channel, in ADC counts — lights on in the room, and lights off.
3. `V_lit − V_dark` for the strongest pair (D32→D16) and the weakest (D3→D11, ρ = 51.3 mm), in counts. This tells us the true dynamic range and whether Problem 2 is real.
4. Does `V_lit` ever clip at ±32767? Which pairs?
5. Std-dev of `signal` over 100 consecutive frames → your per-channel SNR.

**Expected weakness:** no rejection of *time-varying* ambient (someone walking past, a laptop screen, a flickering lamp) between the dark and lit phases. That's what Strategy B fixes.

---

## 3. Strategy B — Chopped / differential TDM (fast dark-lit alternation)

Same as A, but instead of one dark and one lit block, you alternate rapidly M times and average the differences:

```
for each LED L:
    for k in 1..M:
        LED OFF; wait T_SETTLE; sample block -> d[k]
        LED ON ; wait T_SETTLE; sample block -> l[k]
    signal[L][ch] = mean_k( l[k] - d[k] )
```

With `M = 8` and a 2.5 ms block, the chop rate is ~100 Hz. Ambient drift slower than ~50 Hz is now common-mode-rejected, not just DC-subtracted. Frame time ≈ 16 × 8 × (2.5+3)×2 ms ≈ **1.4 s** — still fine.

**Use this if** Strategy A shows drift between the dark and lit phases (you'll see it as a slow ramp in the residual, or as frame-to-frame signal wander larger than the within-frame noise).

**Cost:** more I2C traffic (M× the LED switches per source). At 400 kHz that's ~150 µs × 8 = 1.2 ms per source, negligible.

---

## 4. Strategy C — Adaptive-gain TDM (solves the dynamic-range problem)

If §0.4 Problem 2 turns out to be real — far pairs buried in noise while near pairs clip — the fix is to give each source a different **integration length** (and optionally a different drive current), then normalise in software.

```
Calibration pass (once, on the actual phantom):
    run Strategy A with nominal settings
    for each LED L:
        find peak |signal[L][ch]| over the 8 channels
        choose N[L] so the peak lands at 50-70% of full scale
        (short integration for near sources, long for far sources)

Measurement pass:
    as Strategy A, but with per-source N[L]
    normalise: signal_norm[L][ch] = signal[L][ch] / N[L]
```

Because near pairs need short integration and far pairs need long, the total frame time stays roughly constant. Effective dynamic range gain is √N per unit of integration for white noise — going from N=20 to N=320 buys you 4× (2 bits) of SNR. Combined with drive-current scaling you can realistically cover 5–6 decades.

**Also worth checking:** the AD7606 has hardware oversampling pins **OS0/OS1/OS2** giving up to 64× with a built-in digital filter and no CPU cost. Your requirements doc lists only CONVST, BUSY and RESET as connected — **please check on the PCB whether OS0-2 are strapped to a fixed level or brought out**. If they're accessible, that's free noise reduction and Strategy C gets much simpler. Same for the **RANGE** pin (±5 V vs ±10 V) — ±5 V is the right choice here for the finer LSB.

**Important for the deep-learning side:** whatever per-source scaling you apply, it must be *recorded in the CSV* and applied identically in the MCX training data, or the network learns your gain table instead of the tumor.

---

## 5. Strategy D — Software lock-in (square-wave modulation + synchronous demodulation)

The strongest ambient rejection available without new hardware, and where I'd like us to end up if A/B prove insufficient.

Modulate one LED with a square wave at f_mod (e.g. 250 Hz via the PCA9685's PWM at 50 % duty), sample the ADC at 4·f_mod locked to it, and demodulate:

```
I = mean( samples * cos(2*pi*f_mod*t) )
Q = mean( samples * sin(2*pi*f_mod*t) )
amplitude = sqrt(I^2 + Q^2)
```

Everything not at f_mod — DC offset, 50/100 Hz mains, 1/f TIA drift, drifting dark current — is rejected. Typical improvement over simple dark-subtraction is 20–40 dB.

**Why I'm not proposing it first:** the Arduino Mega at 16 MHz has to maintain a jitter-free sample clock while running SPI, and the PCA9685's PWM phase is not synchronised to the Arduino's timers. It's doable (drive one LED's enable through a GPIO instead of the PCA9685 for the modulated channel, or use PCA9685 with a hardware sync) but it's a step-2 optimisation, not a step-1 baseline.

**A cheaper 80 % version:** keep Strategy B's chopping but do the demodulation properly — multiply the chop sequence by ±1 and average, which *is* a lock-in at the chop frequency. This costs nothing extra and is what I'd fold into the code if B looks promising.

---

## 6. Strategy E — Simultaneous multi-source spatial multiplexing (later, if speed ever matters)

Because the AD7606 samples all 8 detectors simultaneously, you can light **multiple well-separated LEDs at once** and still attribute the signal, provided each detector is dominated by exactly one of them. E.g. fire D32 (top-right, 740) and D4 (bottom-left, 740) together — their nearest shared detector is far enough that crosstalk is below noise.

Given you're at 0.7 s against a 5 s budget, **there's no reason to do this now.** I'm listing it so it's on the record as the escape hatch if you later need 10 Hz frame rates for a moving phantom. It also introduces a source-separation ambiguity that would have to be modelled in MCX, which is added risk for no current benefit.

---

## 7. Recommendation and the plan

**Run Strategy A first**, with the §1.5 settling-time experiment as step zero. Report the five numbers listed in §2. Based on what you see:

| Observation | Next move |
|---|---|
| Slow drift between dark and lit | → Strategy B |
| Near pairs clip / far pairs in noise | → Strategy C (+ check OS0-2 pins) |
| Large 50 Hz ripple survives averaging | → verify integration window is exactly 20 ms; then Strategy D |
| Everything clean | → stay on A, spend the time budget on more averaging, move to MCX |

Once you confirm Strategy A, I'll write `arduino_scanner.ino` and `data_logger.py` (Tasks 2 and 3).

---

## Appendix — full S-D separation matrix (mm)

`*` = valid (ρ ≥ 15 mm).

### 740 nm sources

| Source | D16 | D12 | D14 | D10 | D11 | D15 | D9 | D13 |
|---|---|---|---|---|---|---|---|---|
| D32 | 15.5* | 17.9* | 24.1* | 31.6* | 6.0 | 10.8 | 19.4* | 28.1* |
| D31 | 23.8* | 17.9* | 15.5* | 18.2* | 19.0* | 10.8 | 6.0 | 11.2 |
| D27 | 27.5* | 28.9* | 33.1* | 38.9* | 37.0* | 38.1* | 41.4* | 46.1* |
| D28 | 32.9* | 28.9* | 27.5* | 29.1* | 41.1* | 38.1* | 37.0* | 38.2* |
| D8 | 38.7* | 30.0* | 21.2* | 13.8 | 37.5* | 28.5* | 19.0* | 10.0 |
| D1 | 37.5* | 28.5* | 19.0* | 10.0 | 38.8* | 30.2* | 21.5* | 14.1 |
| D7 | 38.7* | 30.0* | 21.2* | 13.8 | 42.0* | 34.3* | 26.9* | 21.5* |
| D4 | 43.7* | 36.3* | 29.4* | 24.6* | 49.3* | 42.9* | 37.2* | 33.5* |

### 850 nm sources

| Source | D16 | D12 | D14 | D10 | D11 | D15 | D9 | D13 |
|---|---|---|---|---|---|---|---|---|
| D30 | 16.4* | 15.9* | 20.2* | 26.9* | 8.1 | 6.9 | 14.3 | 22.8* |
| D29 | 28.2* | 21.2* | 16.3* | 16.0* | 24.3* | 15.7* | 7.8 | 7.2 |
| D26 | 28.0* | 27.7* | 30.4* | 35.2* | 37.4* | 37.2* | 39.2* | 43.0* |
| D25 | 36.2* | 31.1* | 28.0* | 27.8* | 43.8* | 39.7* | 37.3* | 37.2* |
| D6 | 38.1* | 29.2* | 20.1* | 11.9 | 37.6* | 28.7* | 19.2* | 10.4 |
| D5 | 37.7* | 28.7* | 19.3* | 10.6 | 39.7* | 31.3* | 23.0* | 16.4* |
| D2 | 39.5* | 31.1* | 22.7* | 16.0* | 43.5* | 36.0* | 29.1* | 24.2* |
| D3 | 45.3* | 38.2* | 31.8* | 27.4* | 51.3* | 45.1* | 39.8* | 36.4* |

ADC channel map: D16→ch0, D12→ch1, D14→ch2, D10→ch3, D11→ch4, D15→ch5, D9→ch6, D13→ch7.
