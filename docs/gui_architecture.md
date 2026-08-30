# GUI architecture

The interface contract for the SpongeNet operator GUI: which command-line tools
it invokes, the JSON they return, and the rules the interface must enforce.

This document specifies behaviour, not implementation. It applies to
`host/ui_modules/inference_gui.py` and `host/ui_modules/spongenet_live_app.py`,
and to any replacement interface.

## Scope

SpongeNet is a near-infrared optical scanner that locates a metal nail inserted
into a foam block. A PCB holds 8 infrared LEDs and 8 photodiodes. Firmware on an
Arduino Mega fires each LED in turn and reads all 8 detectors, giving 64
source-detector pairs, of which 58 are used. A trained neural network turns
those 58 readings into a 3D position `(x_mm, y_mm, z_tip_mm)`.

**The GUI contains no instrument logic.** All measurement, physics and model
code lives in the command-line tools. The interface runs them as subprocesses,
parses their JSON, enforces the workflow order, and renders the result.

In particular the GUI must not read capture CSVs directly. The source-detector
pair ordering inside them is subtle, and getting it wrong produces confident,
wrong, entirely normal-looking answers. Pair order is resolved once, inside
`spongenet_infer.py`, against the order stored with the dataset.

## The physical workflow

1. Operator places the empty foam block under the PCB, closes the light-tight
   enclosure.
2. **Capture Baseline** — a 20-frame scan of the undisturbed block.
3. Operator inserts the nail vertically through the exposed face of the foam —
   the face away from the PCB — without opening the enclosure or touching the
   PCB. The tip travels toward the optodes.
4. **Capture Anomaly** — a second 20-frame scan.
5. Operator removes the nail, again touching nothing on top.
6. **Capture Closing Baseline** — a third 20-frame scan.
7. **Compare** — checks the change against the simulation *and* against the
   drift measured between the two baselines.
8. **Predict** — only if step 7 passed. Shows the 3D coordinates.

Steps 7 and 8 are separate on purpose. See "The one rule" below.

### Why there are two baselines

On 2026-08-20 a capture pair produced a textbook-looking 0.046 dOD signal with
all 58 pairs moving the same direction. Removing the nail left 83% of it in
place: the rig had drifted, smoothly and globally, and smooth global drift is
exactly what correlates well against a simulated nail. Shape agreement alone
cannot tell a real anomaly from a drifting instrument.

The closing baseline fixes this. The two baselines are averaged in log space,
which cancels any linear drift across the window, and their difference — taken
with nothing touched — *is* the operator's noise floor for that session. The
gate below uses it.

The closing baseline is **strongly recommended but optional**. With one
baseline everything still runs; `signal_over_drift` is `null` and the
`BELOW_NOISE` check cannot fire. Make the third capture the default path in the
UI and let the operator skip it deliberately, not by accident.

## The commands to run

Working directory is the repository root. Python is whatever the user has;
take the interpreter path from a settings field, defaulting to `sys.executable`.

### Capture (used for both baseline and anomaly)

```
python host/data_logger.py --port {PORT} --out data --load-cal --frames 20 --tag {TAG}
```

- `{PORT}` — serial port, e.g. `COM14`. Must be a settings field.
- `{TAG}` — `baselineA`, `anomaly`, `baselineB`, matching the capture order.
  The tag becomes part of the output filename and is how a session folder is
  read back.
- **`--load-cal` is mandatory and must never be swapped for `--calibrate`.**
  `--calibrate` re-tunes the LED drive levels to hit a target brightness, which
  would compensate away the very signal being measured. Do not expose
  `--calibrate` in this GUI at all.
- Do **not** offer `--skip-preflight`. It bypasses a link-quality check that
  exists to stop corrupt data reaching the dataset.

This command prints progress lines and, on success, a final line:

```
[done] 20 frame(s), 1280 rows -> C:\...\data\spongenet_20260815_134056_base.csv
```

The path after `-> ` is the CSV consumed by later steps. The command exits
non-zero on failure. Its stdout should be streamed into a scrolling log pane:
a capture takes about 40 seconds and the operator needs to see it is alive.

**Expected failure.** The preflight check can block a capture, emitting output
containing `*** BLOCKED:` and exit code 1. This is the instrument refusing to
produce bad data, not a fault. The blocked message is shown prominently and
the operator may retry. No override is offered.

### Compare

```
python host/spongenet_infer.py compare --baseline {BASE_CSV} {BASE2_CSV} --anomaly {NAIL_CSV} --npz {DATASET_NPZ} --nominal {X} {Y} {Z} --origin D30 --json
```

- `--baseline` takes **one or two** paths. Pass both when the operator captured
  a closing baseline, in capture order (opening first). Same flag for `predict`.
- `{DATASET_NPZ}` — path to `spongenet_mcx_dataset.npz`, a settings field.
- `--nominal X Y Z` is **optional**. It is the operator's best estimate of where
  they put the nail, in millimetres. Provide three optional numeric inputs.
  Without it the tool can only confirm the data loads; it cannot judge whether
  the physics transfers, and `ok_to_predict` will be `false`.

### Predict

```
python host/spongenet_infer.py predict --baseline {BASE_CSV} {BASE2_CSV} --anomaly {NAIL_CSV} --model {MODEL_PT} --origin D30 --json
```

- `{MODEL_PT}` — path to `spongenet_model.pt`, a settings field.

## The one rule

**The Predict button stays disabled until a Compare run returns
`verdict.ok_to_predict == true`.**

This is not a nicety. The network was trained on simulated data. If the
simulation does not match the real instrument — wrong optical properties,
optodes not where the map says, the foam not uniform — the model will still
output three plausible-looking numbers with two decimal places, and nothing in
the interface would reveal that they are meaningless. `compare` is the only
thing standing between the operator and confident nonsense.

Re-enable Predict only after a passing Compare. Any new capture invalidates the
previous Compare result and must disable Predict again.

## JSON returned by `compare`

Exactly one JSON object on stdout, nothing else. Errors are JSON too, so a
caller never has to parse a traceback.

```json
{
  "command": "compare",
  "ok": true,
  "error": null,
  "measured": {
    "pair_order_source": "dataset",
    "n_pairs": 58,
    "n_frames_baseline": 20,
    "n_frames_anomaly": 20,
    "dod_median_abs": 0.00079,
    "dod_max_abs": 0.01264,
    "n_positive": 23,
    "nonpositive_pairs": [],
    "n_baselines": 2,
    "baseline_csv": "/abs/path/base.csv",
    "baseline_csvs": ["/abs/path/base.csv", "/abs/path/base2.csv"],
    "anomaly_csv": "/abs/path/nail.csv",
    "signal_over_drift": 4.2,
    "bracket_drift": {
      "median_abs_dod": 0.00061,
      "max_abs_dod": 0.0042,
      "uniform_offset_dod": -0.00013,
      "note": "..."
    }
  },
  "comparison": {
    "nominal": {"x_mm": -5.0, "y_mm": 0.0, "z_tip_mm": 12.0},
    "neighbours": [
      {
        "sim_label": {"x_mm": -5.2, "y_mm": 0.3, "z_tip_mm": 11.8},
        "label_distance_mm": 0.41,
        "r": 0.93,
        "scale": 1.07,
        "sign_agreement": 0.91,
        "residual_rms": 0.0031
      }
    ],
    "best": { "...same shape as one neighbour..." }
  },
  "verdict": {
    "code": "GOOD",
    "text": "GOOD. Shape and scale both transfer...",
    "ok_to_predict": true
  }
}
```

`comparison` is `null` when `--nominal` was not supplied.
Any numeric field may be `null` (a NaN that cannot be represented in JSON).
Handle that rather than assuming floats.

### Verdict codes — gate on the code, never on the text

| code | meaning | Predict |
|---|---|---|
| `GOOD` | shape and scale both transfer | **enabled** |
| `BELOW_NOISE` | signal under 3× the drift between the operator's own baselines | disabled |
| `SCALE_MISMATCH` | pattern correct, magnitude off — a calibration issue | disabled |
| `PARTIAL` | some structure shared, much not — suspect geometry | disabled |
| `NO_TRANSFER` | measured pattern unrelated to simulation | disabled |
| `NO_DATA` | not enough valid pairs, or no `--nominal` given | disabled |

`BELOW_NOISE` is checked **before** shape and outranks everything, including a
perfect `r`. When it fires, `comparison` is `null` — the shape numbers are
deliberately withheld, because an operator who sees `r = 0.95` next to a
"signal too small" message will reasonably conclude the gate is being fussy.
It is not. A correlation that was not returned is never displayed.

Colour `BELOW_NOISE` red. The remedy is in `verdict.text`: recapture, and if it
persists the anomaly is outside the sensitive volume.

Display `verdict.text` to the user; branch on `verdict.code`. Colour-code:
green for `GOOD`, amber for `SCALE_MISMATCH` and `PARTIAL`, red for
`NO_TRANSFER` and `NO_DATA`.

The two numbers worth surfacing from `comparison.best` are **`r`** (does the
pattern match — closer to 1 is better) and **`scale`** (does the magnitude
match — 1.0 is perfect). Label them "pattern match" and "magnitude ratio";
"correlation coefficient" means nothing to the operator.

From `measured`, surface **`signal_over_drift`** whenever it is not `null`.
Label it "signal vs noise floor" and show it as a multiple: `4.2×`. It is
the single most useful number in the payload for deciding whether a session
went well, and it is measured on the operator's own rig minutes earlier rather
than assumed. Below 3× it is red and the gate has already closed. When it is
`null`, say "not measured — capture a closing baseline" rather than hiding the
row, so the absence is visible.

`bracket_drift.uniform_offset_dod` is worth a tooltip: a large value means the
whole rig dimmed or brightened between the two baselines, which bracketing has
now removed. It is diagnostic, not a failure.

## JSON returned by `predict`

```json
{
  "command": "predict",
  "ok": true,
  "error": null,
  "prediction": {"x_mm": -13.12, "y_mm": -21.08, "z_tip_mm": 11.63,
                 "frame": "D30"},
  "prediction_pcb_frame": {"x_mm": -4.87, "y_mm": 0.42, "z_tip_mm": 11.63},
  "origin": {"name": "D30", "x_mm": 8.25, "y_mm": 21.5,
             "note": "x and y are measured from D30. z_tip is depth below the foam surface and is identical in both frames."},
  "measured": {
    "n_pairs": 58,
    "n_frames_baseline": 20,
    "n_frames_anomaly": 20,
    "dod_median_abs": 0.00602,
    "dod_max_abs": 0.31
  },
  "warnings": [],
  "accuracy_reference": {
    "x_mm": 0.55, "y_mm": 0.68, "z_tip_mm": 1.41, "euclidean_mm": 1.88,
    "basis": "simulated held-out test set, 2026-08-15",
    "caveat": "These are SIMULATION figures..."
  }
}
```

`warnings` is a list of strings, each prefixed with a code:

- `SHALLOW_TIP:` — the nail is near the surface, where it displaces far less
  material and lateral accuracy degrades. Show it beside the coordinates.
- `TINY_SIGNAL:` — the optical change is at the noise floor. Either no anomaly
  is present or it is outside the sensitive region. **When this appears, show
  the coordinates greyed out or not at all, with the warning in its place.**
  Numbers here are meaningless and must not look authoritative.
- `LOW_MARGIN:` — the signal is under 3× the drift measured between the
  operator's own two baselines. Same treatment as `TINY_SIGNAL`: the
  coordinates are provisional at best. This can only appear when two baselines
  were given.

## Coordinate frames — read this carefully

There are **two** frames, and mixing them produces errors that look exactly
like a systematic instrument bias.

- **PCB frame** — the model's native output. Origin at the PCB coordinate
  origin. This is what the simulation, the training labels and
  `prediction_pcb_frame` use.
- **D30 frame** — what the operator sees. Origin at the D30 LED, which is a
  physical part they can put a ruler against. `prediction` uses this, and
  `--nominal` is read in it.

The translation is `D30 = PCB − (8.25, 21.5)`. Depth is identical in both:
D30 sits on the surface, so `z_tip_mm` is never shifted.

**Always label displayed coordinates with `prediction.frame`.** If the operator
measures ground truth against D30 and compares it to a PCB-frame number, every
result is off by a constant that is easy to mistake for a real bias.

`--nominal` in `compare` is interpreted in the **same** frame, so the operator
types the numbers they measured. `compare` echoes both
`comparison.nominal` (their frame) and `comparison.nominal_pcb_frame`
(what was actually looked up) — show the first, keep the second for the log.

Passing `--origin PCB` disables the shift entirely, for debugging.

## Displaying the result

- `x_mm`, `y_mm` — lateral position, measured from D30 by default
- `z_tip_mm` — **depth of the nail's tip below the top surface**, 4 to 22.
  It is not a height. Larger means deeper. Frame-independent.

A simple two-panel view is more useful than 3D: a top-down x-y plot with the
predicted point over an outline of the optode positions, and a side elevation
showing depth. If 3D is used, keep the axes clearly labelled and give the
depth axis its own colour — the operator's mental model is "how deep did it
go", not a point in an abstract space.

Always show the accuracy figures next to the prediction, with the caveat
attached. `±0.55 mm` next to a number the operator can see is worth more than
any amount of documentation.

## State machine

```
IDLE
  -> Capture Baseline        -> BASELINE_OK (stores base_csv)
BASELINE_OK
  -> Capture Anomaly         -> ANOMALY_OK  (stores nail_csv)
  -> Capture Baseline        -> BASELINE_OK (replaces base_csv)
ANOMALY_OK
  -> Capture Closing Baseline-> BRACKETED   (stores base2_csv)
  -> Compare                 -> COMPARED    (one baseline; no noise floor)
  -> Capture Anomaly         -> ANOMALY_OK  (replaces it; clears verdict)
  -> Capture Baseline        -> BASELINE_OK (clears nail_csv AND verdict)
BRACKETED
  -> Compare                 -> COMPARED    (two baselines; noise floor known)
  -> Capture Closing Baseline-> BRACKETED   (replaces base2_csv)
  -> Capture Anomaly         -> ANOMALY_OK  (clears base2_csv AND verdict)
  -> Capture Baseline        -> BASELINE_OK (clears everything downstream)
COMPARED
  -> Predict                 (only if ok_to_predict) -> RESULT
  -> any Capture             -> clears verdict, returns to the matching state
```

Compare is reachable from both `ANOMALY_OK` and `BRACKETED`, so the operator is
never forced into the third capture — but `BRACKETED` is the path the UI should
make obvious. From `ANOMALY_OK`, label the Compare button something like
"Compare without a noise floor" so the tradeoff is visible at the point of
decision rather than buried in the result.

Disable buttons that are not valid in the current state rather than showing an
error when they are pressed.

## Practical notes

- Every subprocess call must run off the UI thread. Captures take ~40 s and
  will freeze the window otherwise.
- Show a live log pane. When something goes wrong on this rig, the log is how
  it gets diagnosed, and hiding it makes the tool useless to its own developers.
- Persist settings (serial port, dataset path, model path, python path) between
  sessions.
- Timestamped output filenames come from `data_logger.py`; never construct
  them yourself, always parse the `-> path` from its final line.
- If `ok` is `false`, show `error` verbatim. The messages are written for
  humans and say what to do.

## Out of scope

The following are deliberately absent, and adding them would defeat the
safeguards above:

- No `--calibrate` control.
- No `--skip-preflight` override.
- No manual editing of coordinates or of the pair list.
- No CSV parsing in the GUI.
- No way to reach Predict without a passing Compare.
- No coordinate arithmetic in the interface. The frame shift is done inside
  `spongenet_infer.py`; doing it again in the GUI double-shifts it.
