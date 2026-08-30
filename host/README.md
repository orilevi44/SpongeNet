# SpongeNet — host tools

Everything that runs on the PC lives here. The Arduino firmware is in
`../firmware/`, the simulation and training code in `../sim/`.

```
host/
  spongenet_app.py       <- start here: one entry point, routes to all three
  data_logger.py            instrument control (CLI)
  spongenet_infer.py        compare / predict (CLI)
  ui_modules/               the three GUI windows
    _app_base.py              tk.Tk standalone, tk.Toplevel when hosted
    gui_app.py                Engineer
    spongenet_live_app.py     Operator
    inference_gui.py          Analyst
  devtools/                 stub tools for --dev
```

Any window can still be launched directly from `ui_modules/` — running one
that way makes it a normal application root, exactly as before.

The GUIs split along three roles. Pick by what you are doing, not by which is
newest — none of them supersedes the others.

| Role | Tool | Use it for |
|---|---|---|
| **Operator** | `spongenet_live_app.py` | Day-to-day runs and demos. Three clicks, hardware to prediction. |
| **Analyst** | `inference_gui.py` | Working with data that already exists: loading captures, scoring, comparing runs. |
| **Engineer** | `gui_app.py` | Bench diagnostics and calibration. |
| — | `data_logger.py`, `spongenet_infer.py` (CLI) | Anything no GUI exposes. |

---

## 1. Operator — `spongenet_live_app.py`

```
python host/spongenet_app.py                 # unified entry point, then pick
python host/spongenet_app.py --dev           # stub tools, no hardware

python host/ui_modules/spongenet_live_app.py # or run this window directly
```

Three buttons, one active at a time:

**Baseline A** → **Anomaly** → **Baseline B** → blind prediction runs by itself.

* Creates `data/Session_YYYYMMDD_HHMMSS/` on step 1; every file lands there.
* Progress bar is driven by parsing real `frame N:` lines from the logger, so
  the ETA reflects the actual frame rate rather than a guessed countdown.
* Captures retry automatically (3 attempts) when the preflight check blocks.
* Writes `session_result.json` with the prediction, warnings, and a
  `validated` flag.

### Why this is a blind protocol

`predict` has **no `--nominal` parameter and never has**. The model sees only
the measured dOD vector, so the coordinates were always blind. `--nominal`
feeds `compare`, which needs a position in order to look up nearby simulated
cases.

That is a catch-22 for validation: `compare` needs the true answer, so running
it first makes a blind test impossible. This app predicts first, then lets you
supply ground truth afterwards in the **Analysis** panel, which runs `compare`
and reports the blind error (Δx, Δy, Δdepth, lateral, 3D).

### What the result labels mean

| Label | Meaning |
|---|---|
| **UNVALIDATED** | A prediction exists, but nothing has checked that the simulation the model was trained on describes this rig. |
| **VALIDATED** | A `compare` run on this same capture returned `GOOD`. |
| coordinates *withheld* | `TINY_SIGNAL` — median \|dOD\| is at the noise floor. The numbers would be meaningless. |
| red notes | `LOW_MARGIN` — signal under 3× the drift measured between your own two baselines. |

The model's simulated accuracy figures (±0.55 mm and friends) stay hidden
until a `compare` passes. They are simulation numbers that hold only if the
physics transferred, and a coordinate carrying an error bar reads as a
measurement whether or not it has earned that.

---

## 2. Analyst — `inference_gui.py`

```
python host/spongenet_app.py                 # then choose Analysis
python host/ui_modules/inference_gui.py      # or directly
python host/ui_modules/inference_gui.py --dev
```

The full workbench. Everything the live app does, plus what it deliberately
leaves out.

* **Load existing captures** from disk — replay any past session without
  hardware.
* **Live Test Mode** — the same guided three-step session, but with the
  estimate entered up front so `compare` runs before `predict`.
* **Pin results** — keep several predictions on one board and read the
  displacement between them.
* **Pair consistency checks** — warns when two captures were taken under
  different calibration tables, LED drive, optode map, or frame counts. dOD is
  a ratio between the two files; if they disagree, the ratio is not measuring
  the anomaly.
* Manual `Compare` / `Predict` when you want to read a verdict before deciding
  whether to predict at all.

### The displacement trick

Absolute position carries an unknown systematic component — origin
registration, model bias, optode map error. Those offsets are identical across
two runs, so they cancel exactly out of the **difference** between them. Pin
two predictions, read the displacement, and check it against a ruler. That
validates the system without depending on the frame being right.

---

## 3. Engineer — `gui_app.py`

```
python host/spongenet_app.py                 # then choose Setup & Calibration
python host/ui_modules/gui_app.py            # or directly
```

Thin wrapper over `data_logger.py` for bench work. **The only GUI that can run
`--calibrate`**, plus `--link` and `--dark`.

Calibration is deliberately absent from the other two apps: re-tuning the LED
drive to hit a target brightness compensates away the very signal being
measured. It belongs to a separate, deliberate act on an empty sponge — not to
a button next to Capture.

---

## Prerequisites

| Thing | Where | Notes |
|---|---|---|
| `spongenet_model.pt` | anywhere; path saved in settings | Trained in Colab, not in the repo |
| `spongenet_mcx_dataset.npz` | anywhere; path saved in settings | Needed for `compare` only, not `predict` |
| `config/drive_calibration.json` | repo | Created once by `--calibrate` on an empty sponge |
| `config/optode_map.json` | repo | Optode geometry; also drives the board drawing |
| `config/inference_gui.json` | repo | GUI settings, shared by all three apps |

`pyserial` is required. Tkinter ships with CPython on Windows.

---

## Coordinate frames — read this one

`spongenet_infer.py` reports **x and y measured from D30 by default**
(`--origin D30`). D30 sits at PCB `(+8.25, +21.5)` mm.

Every JSON carries both frames:

* `prediction` — in the display frame (D30 unless changed)
* `prediction_pcb_frame` — the model's native output
* `origin` — the offset used

The board outline is drawn in **PCB** coordinates, so anything plotted is
converted first. A frame mix-up is invisible: every point still lands
somewhere plausible, just uniformly displaced, and it looks exactly like a
systematic bias.

`z_tip` is **depth below the top surface**, 4–22 mm trained range. It is not a
height. Larger means deeper, and it is identical in both frames.

**When entering an estimate, type it in the frame the app says** — `--nominal`
is read in the display frame. A PCB-frame number typed into a D30-frame field
searches the wrong part of the volume.

---

## Bracketing — capture B → nail → B again

`--baseline` takes one or two files. Give two and the tool averages them in log
space, which cancels linear drift between them and yields a **measured noise
floor**: `signal_over_drift`. Below 3× a coordinate cannot be told apart from
the rig moving, and `compare` returns `BELOW_NOISE`.

This check runs **before** the shape check, deliberately — a drifting rig can
still score a convincing pattern match.

---

## Verdict codes

Gate on the code, never on the text.

| Code | Meaning | Predict |
|---|---|---|
| `GOOD` | shape and scale both transfer | **allowed** |
| `SCALE_MISMATCH` | pattern right, magnitude off — calibration | blocked |
| `PARTIAL` | some structure shared — suspect geometry | blocked |
| `NO_TRANSFER` | measured pattern unrelated to simulation | blocked |
| `BELOW_NOISE` | signal under 3× your own baseline drift | blocked |
| `NO_DATA` | too few valid pairs, or no `--nominal` given | blocked |

---

## What the GUIs deliberately do not offer

* **`--skip-preflight`.** A forced capture writes a CSV indistinguishable from
  a good one. The firmware already discards all-zero reads
  (`arduino_scanner.ino:541`) and averages the survivors — the preflight check
  is not preventing that filtering, it is reporting how hard the filter had to
  work. Dropped reads correlate with mains phase, so the survivors are a
  phase-biased sample, not merely fewer.
* **`--calibrate`** outside `gui_app.py` (see above).
* **CSV parsing.** No GUI opens a capture file. Pair ordering inside them is
  subtle and getting it wrong produces confident, wrong, entirely
  normal-looking answers. The GUIs read only the `*_meta.json` sidecars.
* **Constructed filenames.** Output paths are always parsed from the logger's
  final `-> path` line, never assembled.

---

## Dev mode

`--dev` on either the live app or `inference_gui.py` swaps the real tools for
stubs in `devtools/`. No serial port is opened and no real data is produced.

* Stub captures go to `<out>/_dev/` with a `DEV_` prefix and a
  `_DEV_SIMULATED_` header, so they can never be mistaken for real data.
* `inference_gui.py --dev` adds dropdowns to force any capture outcome
  (`normal`, `blocked`, `noisy`, `fail`, `nopath`), any verdict code, and any
  prediction case (`normal`, `shallow`, `tiny`, `nulls`, `error`).
* Dev sessions never overwrite `config/inference_gui.json`.

This is the right way to test GUI changes — on the bench you would be
debugging your software and your wiring at the same time.

---

## Troubleshooting

| Symptom | Try |
|---|---|
| `*** BLOCKED:` on every capture | `data_logger.py --noise` (FFT — confirms or refutes 50 Hz), `--stress` (dropout vs SPI clock), `--monitor` (live, while reseating). Battery power removes mains pickup. |
| Verdict `BELOW_NOISE` | The rig drifted as much as the anomaly changed. Re-capture faster; keep the enclosure shut between the three steps. |
| Verdict `NO_DATA` | Usually no `--nominal`. `compare` cannot judge without one. |
| Verdict `SCALE_MISMATCH` | Pattern is right — a calibration issue, not geometry. |
| Prediction lands off the board | A frame mix-up. Check whether the number is D30-frame or PCB-frame. |
| Coordinates withheld | `TINY_SIGNAL`. Either no anomaly, or it is outside the sensitive volume. |

CLI-only diagnostics, not exposed in any GUI: `--noise`, `--stress`,
`--monitor`, `--ramp`, `--settle`, `--list`, `--raw`, `--drive`,
`--continuous`.

---

## Demo day

The live app needs about two minutes of captures and three physical
interventions, on a rig that has been noise-sensitive.

Record a clean, validated session beforehand. If the live run stalls, open
`inference_gui.py`, load those three CSVs, and show the result from disk —
same prediction, same board, no dependence on the link behaving on the day.
