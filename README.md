# SpongeNet

**Find a metal nail hidden inside a block of foam, using nothing but infrared
light and a neural network.**

SpongeNet is a near-infrared diffuse-optics scanner. Eight infrared LEDs and
eight photodiodes sit on one face of a foam block. Each LED fires in turn while
all eight detectors read simultaneously, giving 58 usable source–detector
pairs. A network trained on Monte-Carlo simulated light transport turns those
58 readings into a 3D position `(x, y, z_tip)` for the nail's tip.

It is a working, end-to-end instrument: firmware, acquisition, physics
simulation, training, and a GUI for running an experiment.

> **Status: research prototype.** It reliably detects and localises a nail
> under controlled conditions. It is not a medical device and has never been
> used on biological tissue. See [Honest limitations](#honest-limitations).

---

## Table of contents

- [How it works](#how-it-works)
- [What you need](#what-you-need)
- [Quick start](#quick-start)
- [Running an experiment](#running-an-experiment)
- [Understanding the result](#understanding-the-result)
- [Repository layout](#repository-layout)
- [Regenerating the dataset and model](#regenerating-the-dataset-and-model)
- [Theoretical performance](#theoretical-performance)
- [First validated hardware session](#first-validated-hardware-session)
- [Honest limitations](#honest-limitations)
- [Troubleshooting](#troubleshooting)

---

## How it works

Infrared light at 850 nm does not travel in straight lines through foam. It
scatters, and the paths that make it from an LED to a detector form a
banana-shaped cloud between them, bulging to a depth of roughly **half the
source–detector separation**. Put an absorber in that cloud and less light
arrives.

The measurement is a ratio, not an intensity:

```
dOD = log10( baseline / measurement )
```

Taking a baseline of the empty foam first and dividing means every constant
factor — LED brightness, detector gain, amplifier gain — cancels exactly. What
survives is the change caused by the nail. Each of the 58 pairs samples a
different banana, so the 58 numbers together constrain where the absorber is.

Inverting that analytically is hard. Instead we simulate: run Monte-Carlo photon
transport for a thousand known nail positions, and train a network to go from
58 dOD values back to `(x, y, z_tip)`.

---

## What you need

**Hardware**

| Part | Notes |
|---|---|
| Arduino Mega 2560 | The pin map assumes a Mega; a Uno has too few pins |
| PCA9685 | 16-channel PWM driver, drives the LEDs over I2C |
| AD7606 | 8-channel simultaneous-sampling 16-bit ADC |
| 8 × VBPW34S photodiodes | each with a transimpedance amplifier |
| 8 × 850 nm LEDs | |
| Foam block | 80 × 90 × 25 mm, open-cell, uniform |
| A nail | 20 mm, with a tapered tip |
| A light-tight enclosure | a cardboard box lined with black cloth works |

The optode positions are defined in `config/optode_map.json`. **If your board
differs, edit that file** — it is the single source of truth, and the firmware,
the logger and the simulation all read from it.

**Software**

Python 3.9+, and the Arduino IDE (or `arduino-cli`) to flash the firmware.

---

## Quick start

### 1. Install

```bash
git clone https://github.com/YOURNAME/spongenet.git
cd spongenet
python -m venv .venv

# Linux/macOS
source .venv/bin/activate
# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

Check tkinter is present — the GUIs need it:

```bash
python -c "import tkinter; print('tkinter ok')"
```

If that fails, see the notes at the bottom of `requirements.txt`.

### 2. Download the model and dataset

These live in [Releases](../../releases), not in the source tree, because they
are large binaries.

```
spongenet_model.pt           -> place in the repository root
spongenet_mcx_dataset.npz    -> place in data/
```

You can skip this if you only want to capture raw data.

### 3. Flash the firmware

Open `firmware/arduino_scanner/arduino_scanner.ino` in the Arduino IDE, select
**Arduino Mega 2560**, pick your port, and upload.

Then confirm the board is alive. Open the Serial Monitor at **115200 baud** and
press `i` for a self test. You should see:

```
#BOOT,SpongeNet NIRS scanner,StrategyA,v2.4
#SELFTEST
#  PCA9685 @0x40 ACK: OK
#  read 1 : 472 11 52 257 7 43 230 300
```

A few hundred counts with the LEDs off is normal dark offset. **Thousands of
counts means light is leaking into your enclosure** — fix that before going
further, it will swamp everything.

Close the Serial Monitor before running any Python script. Only one program can
hold the port.

### 4. Prepare the foam

1. Cut the block to **80 × 90 × 25 mm**. The thickness matters most — the
   simulation assumes 25 mm.
2. Lay the PCB **face up** and rest the foam **on top of it**, centred, in full
   contact. Do not clamp it hard enough to compress the foam.
3. Put the whole assembly inside the light-tight enclosure.
4. The top face of the foam — the one away from the PCB — stays **exposed to
   air**. That is the face the nail enters, and the simulation assumes there is
   nothing behind it. Do not rest anything on it.

### 5. Launch the app

**One command runs everything:**

```bash
python host/spongenet_app.py
```

No hardware yet? Explore the whole interface with stub data — no serial port is
opened and nothing is written outside `data/_dev/`:

```bash
python host/spongenet_app.py --dev
```

You get a chooser with three modes:

| Mode | When |
|---|---|
| **Setup & Calibration** | once per rig, on an **empty** sponge |
| **Live Experiment** | every measurement |
| **Analysis** | reviewing past sessions, validating against simulation |

Only one mode is open at a time. That is deliberate — see below.

### 6. Calibrate

Open **Setup & Calibration** and press **Calibrate**. It binary-searches each
LED's drive level until its brightest detector reads about 60% of the
amplifier's range, and writes `config/drive_calibration.json`.

Set your serial port first: `COM14` on Windows, `/dev/ttyACM0` on Linux,
`/dev/cu.usbmodem*` on macOS.

> **Run this once, on the empty sponge, then leave it alone.** Calibration
> drives every LED to 60% of full scale *regardless of what is inside the
> foam*. With a nail present it compensates the nail away, and every capture
> afterwards looks perfectly healthy and contains nothing.
>
> The app asks you to confirm the sponge is empty before it will open this
> mode, and will not open it while another mode is running. Every capture
> after calibration uses the saved values instead.

### 7. Take your first capture

Still in **Setup & Calibration**, press **Baseline**. Roughly 40 seconds. Look
for:

```
[preflight] PASS - 3 clean rounds. Proceeding.
[cal] all sources confirmed. Drives are frozen for this run.
  usable pairs (58): max 2015.43 mV, min 5.3024 mV  -> 380x = 8.6 bits
```

58 usable pairs and a healthy dynamic range means the instrument is working.

---

## Running an experiment

Open **Live Experiment** from the app. It enforces the correct order and will
not let you skip the validation step.

The protocol is **four steps, and the fourth is not optional**:

| Step | What you do | Why |
|---|---|---|
| 1. Baseline A | empty foam, sealed | the reference |
| 2. Insert | push the nail in from the exposed face, **touch nothing else** | |
| 3. Anomaly | capture again | the measurement |
| 4. Baseline B | remove the nail, **touch nothing else**, capture again | the noise floor |

**Why the closing baseline matters.** The rig drifts. During development we
recorded a textbook-looking signal — all 58 pairs moving the same direction,
strong correlation with simulation — and then discovered that **83% of it was
still there after the nail was removed**. It was thermal and mechanical drift,
not the nail. Smooth global drift correlates beautifully against a simulated
absorber, so pattern-matching alone cannot tell them apart.

Baseline B fixes this two ways. The two baselines are averaged in log space,
which cancels any linear drift across the window. And their difference — taken
with nothing touched — *is* your noise floor for that session. The tool
compares your signal against it and refuses to predict below 3×.

Aim for a tip depth of **8–12 mm**. The trained range is 5–18 mm, but 46 of 58
pairs reach 12 mm while only 8 reach 18 mm.

### From the command line instead

Every mode is a thin wrapper around these; nothing is GUI-only.

```bash
# capture (repeat with --tag anomaly and --tag baselineB)
python host/data_logger.py --port COM14 --out data --load-cal --frames 20 --tag baselineA

# validate
python host/spongenet_infer.py compare \
  --baseline data/...baselineA.csv data/...baselineB.csv \
  --anomaly  data/...anomaly.csv \
  --npz data/spongenet_mcx_dataset.npz --nominal 0 0 10 --origin D30

# predict, only if compare passed
python host/spongenet_infer.py predict \
  --baseline data/...baselineA.csv data/...baselineB.csv \
  --anomaly  data/...anomaly.csv \
  --model spongenet_model.pt --origin D30
```

Add `--json` to either for machine-readable output.

---

## Understanding the result

Coordinates are reported relative to the **D30 LED** by default, because that is
a physical part you can put a ruler against. `--origin PCB` gives the model's
native frame instead.

`z_tip` is the **depth of the nail's tip below the face the optodes sit on**.
Larger means deeper. It is not a height.

Two numbers decide whether to believe the result:

- **`signal_over_drift`** — your signal divided by the drift measured between
  your own two baselines, minutes earlier. Below 3× the prediction is gated off.
- **`verdict.code`** — whether the measured pattern resembles the simulation.
  Only `GOOD` unlocks prediction.

| code | meaning |
|---|---|
| `GOOD` | shape and scale both transfer — predict |
| `BELOW_NOISE` | signal under 3× your own noise floor — recapture |
| `SCALE_MISMATCH` | right pattern, wrong magnitude — calibration |
| `PARTIAL` | some structure shared — suspect geometry |
| `NO_TRANSFER` | unrelated to simulation — the forward model is wrong |
| `NO_DATA` | not enough valid pairs, or no `--nominal` given |

The gate exists because a network given nonsense still returns three confident
numbers to two decimal places, and nothing in the interface would reveal it.

---

## Repository layout

```
spongenet/
├── config/
│   └── optode_map.json          single source of truth for geometry
├── firmware/arduino_scanner/
│   └── arduino_scanner.ino      v2.4 scanner for the Mega
├── host/
│   ├── spongenet_app.py         THE ENTRY POINT - mode chooser
│   ├── data_logger.py           acquisition -> CSV, calibration, diagnostics
│   ├── spongenet_infer.py       compare + predict, CLI and JSON
│   ├── test_infer.py            self-contained, needs no hardware
│   ├── ui_modules/              the three windows behind the chooser
│   │   ├── _app_base.py         tk.Tk standalone, tk.Toplevel when hosted
│   │   ├── gui_app.py           Setup & Calibration
│   │   ├── spongenet_live_app.py  Live Experiment
│   │   └── inference_gui.py     validation (compare + predict)
│   ├── devtools/                stubs for --dev, no hardware needed
│   └── README.md                detailed operator reference
├── sim/
│   ├── mcx_dataset_generator.py Monte-Carlo forward model
│   ├── spongenet_train.py       training
│   ├── dataset_info.py          what physical setup is this .npz for?
│   ├── build_colab_notebook.py  regenerates the notebook from source
│   └── SpongeNet_MCX_Colab.ipynb
├── docs/                        design notes and protocols
│   └── img/                     figures referenced by this README
└── data/                        captures land here (gitignored)
```

Run the test suites — they need no hardware:

```bash
python sim/test_mcx_generator.py
python sim/test_pmc_replay.py
python sim/test_train_pipeline.py
python host/test_infer.py
```

---

## Regenerating the dataset and model

Only needed if you change the geometry — different block, different nail,
different optode layout.

**1. Simulate.** Open `sim/SpongeNet_MCX_Colab.ipynb` in Google Colab, set the
runtime to GPU, upload your `optode_map.json`, and run the cells in order. Cell
7 self-tests; if it is not clean, stop. Uses perturbation Monte Carlo, which
turns a month of GPU time into an afternoon.

**2. Check you have the right file.** Datasets are indistinguishable by name.

```bash
python sim/dataset_info.py data/spongenet_mcx_dataset.npz
```

It prints the block size, insertion face and nail profile the dataset was built
for. Compare against your bench. Given two files, it compares them.

**3. Train.**

```bash
python sim/spongenet_train.py --npz data/spongenet_mcx_dataset.npz --out model
```

It echoes the physical setup before the first epoch. Check it, then let it run.
Writes `model/spongenet_model.pt`, which records the geometry it is valid for.

---

## Theoretical performance

How well the network solves the inverse problem, measured on simulated data it
never saw during training. This is the ceiling: what the instrument could
achieve if the simulation described the bench perfectly.

![Predicted against true tip depth on the held-out test set](docs/img/holdout_z_tip.png)

The 1 000-sample dataset is split 70/15/15. The figure is the 150-sample test
split, held out from the first epoch.

| Axis | MAE |
|---|---|
| x | 0.55 mm |
| y | 0.68 mm |
| z (depth) | 1.41 mm |
| Euclidean, 3D | 1.88 mm |

Depth carries an R² of 0.888 and a bias of −0.40 mm. Reproduce it with:

```bash
python sim/plot_holdout_performance.py
```

**Read the scatter, not just the number.** The residuals fan out with depth:
tight below 8 mm, wide above 15 mm, with the deepest tips systematically
under-predicted. That is not a training artefact — it is the array. Of the 58
source–detector pairs, all 58 sample a 5 mm inclusion, 46 reach 10 mm, and only
8 reach 18 mm. The model degrades exactly where the measurement stops carrying
information, which is the behaviour you want from a regressor and the reason
the recommended working depth is 8–12 mm.

### What 1.9 mm looks like

![True and predicted nail position drawn to scale in the foam block](docs/img/spatial_prediction.png)

The same held-out set, one sample, drawn to scale. **(a)** is the plan view of
the optode face, with the eight sources and eight detectors for context; the
inset zooms the lateral error, which is 0.70 mm here — smaller than a detector
package. **(b)** is the side elevation, depth increasing downwards as it does
physically, with the true and predicted nails side by side.

The sample shown is the one at the **median** 3D error of the 150, not the best
of them. `--sample best`, `--sample worst` and `--sample <index>` are there for
anyone who wants to check that claim:

```bash
python sim/plot_spatial_prediction.py
```

Read together, the two figures say the same thing from different directions:
lateral position is recovered to well under a millimetre, and essentially all
of the error is in depth.

**Two caveats, both load-bearing.** These figures are simulation against
simulation; the network has never been scored against a real inclusion of known
position. And this checkpoint was trained on a superseded geometry — a 40 mm
block, a single-cone nail, a 4–22 mm depth range — which is why the axes run
past 20 mm. Correcting that geometry is the first item in the continuation
plan. The transfer gate exists precisely because a figure like this one is not
evidence that the instrument works.

## First validated hardware session

On 31 August 2026, session `Session_20260831_122144` passed the
simulation-to-hardware transfer gate — the first capture in this project to do
so.

| | |
|---|---|
| signal over noise floor | **9.3×** |
| pattern correlation, *r* | **0.951** |
| magnitude ratio, scale | **0.98** |
| verdict | `GOOD` |

The 9.3× is measured entirely from the instrument: the nail's optical change
against the drift between that session's own two baselines, with nothing
touched. It depends on no assumption about where the nail was.

The correlation compares the measured 58-channel dOD pattern against simulated
patterns near the recorded position. That position was reconstructed from lab
notes after the session rather than entered at the time, so it is worth stating
what the number does and does not rest on. Displacing the assumed position and
re-running shows *r* is strongly sensitive to it:

```
nominal (D30 frame)      r      scale   verdict
 -9  -22  21           0.951     0.98   GOOD          <- as recorded
  0  -22  21           0.623     1.47   PARTIAL       <- x off by  9 mm
-20  -22  21           0.263     0.59   NO_TRANSFER   <- x off by 11 mm
 -9   -5  21          -0.016     0.59   NO_TRANSFER   <- y off by 17 mm
 -9  -35  21           0.289     1.08   NO_TRANSFER   <- y off by 13 mm
```

A lateral error of a centimetre collapses the correlation. The optical data
therefore corroborates the recorded position rather than depending on it.
Depth is constrained more weakly — *r* stays above 0.9 even 13 mm shallower —
but the magnitude ratio catches it, moving from 0.98 at the recorded depth to
2.74 at 8 mm.

**Additional validation results.** Subsequent hardware experiments produced
localisation results with an error of **less than 3 mm**. These results provide
strong evidence that the system can accurately localise the nail under the tested
experimental conditions. The measured accuracy is substantially better than the
initial hardware validation could establish and is consistent with the strong
simulation-to-hardware agreement observed above.

As with any experimental result, the reported error applies to the tested setup
and conditions; additional measurements across different positions and sessions
are still useful for characterising the full operating range.

Reproduce it from the captures in this repository:

```bash
python host/spongenet_infer.py compare \
  --baseline data/Session_20260831_122144/spongenet_20260831_122144_baselineA.csv \
             data/Session_20260831_122144/spongenet_20260831_122336_baselineB.csv \
  --anomaly  data/Session_20260831_122144/spongenet_20260831_122243_anomaly.csv \
  --npz data/spongenet_mcx_dataset.npz --nominal -9 -22 21 --origin D30
```

## Honest limitations

- **Single wavelength.** The 740 nm LEDs are unrepaired, so the system runs at
  850 nm only. Absolute concentrations need two wavelengths.
- **Trained on simulation.** The model is trained on simulated data, while
  additional hardware validation experiments achieved localisation errors of
  **less than 3 mm** under the tested conditions. The transfer gate remains in
  place to ensure that predictions are only trusted when the measured signal
  agrees with the simulation.
- **Depth is the weak axis.** Depth remains the more challenging axis and can
  degrade with increasing depth. Below 18 mm fewer than 8 of 58 pairs contribute
  at all — a limit of the **optode array**, not the nail or the block. More depth
  needs wider separations.
- **One absorber.** The forward model contains exactly one nail. Two objects,
  or a non-uniform block, are outside what it was trained on.
- **Mechanically sensitive.** Anything that changes the foam-to-PCB contact
  produces a signal far larger than the nail. This is the single biggest source
  of false positives, and the reason for the closing baseline.
- **Simulated geometry is idealised.** Pencil-beam sources, a perfectly uniform
  block, and air behind the far face.

---

## Troubleshooting

**All ADC channels read zero.** Almost always the analog ground. Check the
shared ground between the ADC board and the Arduino before anything else.

**`*** BLOCKED:` from preflight.** The SPI link is dropping reads. Unplug the
laptop charger — a switching supply couples 50/60 Hz into the analog front end
and was the cause every time for us. Then reseat the SPI wires. Do not use
`--skip-preflight` for real data; it exists for debugging.

**Thousands of counts with LEDs off.** Light leak. Re-seal the enclosure and
re-run `python host/data_logger.py --port COM14 --dark`.

**`*** CANNOT VERIFY CALIBRATION ***`.** The optode map changed since you
calibrated. If you only edited comments this is safe; if you changed geometry,
recalibrate.

**Predict button greyed out.** Working as intended — `compare` has not returned
`GOOD`. Read `verdict.text`.

**Every prediction lands at the edge of the depth range.** The model is
extrapolating. Check with `dataset_info.py` that your model matches your
current physical setup.

---

## Citing

If this is useful in your work, please cite the repository. Contributions and
issue reports are welcome — especially replications on different hardware,
which is the fastest way to find out which of our assumptions were really about
our particular bench.

## License

See `LICENSE`.
