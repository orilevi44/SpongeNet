#!/usr/bin/env python3
"""
SpongeNet - Operator Inference GUI
==================================

A strictly-sequenced front-end for the SpongeNet scanner:

    Capture Baseline  ->  Capture Anomaly  ->  Compare  ->  Predict

This GUI contains NO instrument logic. It runs the tested command-line tools as
subprocesses, parses their JSON, enforces the workflow order, and renders the
result. It never reads a capture CSV itself - the source-detector pair ordering
inside those files is subtle and getting it wrong yields confident, wrong,
completely normal-looking answers.

THE ONE RULE
------------
Predict is disabled until a Compare run returns verdict.ok_to_predict == true,
and ANY new capture invalidates that verdict and disables Predict again. The
network was trained on simulation; `compare` is the only thing standing between
the operator and three plausible-looking numbers that mean nothing.

Deliberately absent (see the architecture brief):
  * no --calibrate control          (it would compensate away the signal)
  * no --skip-preflight override    (it exists to stop corrupt data)
  * no manual coordinate editing
  * no CSV parsing

Run:  python host/inference_gui.py
"""

import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk

import _app_base   # tk.Tk standalone, tk.Toplevel when hosted by spongenet_app
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

try:
    from serial.tools import list_ports  # type: ignore
except Exception:
    list_ports = None


# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------
def _find_host_dir(start):
    """Locate host/ by looking for a landmark, not by counting directories.

    This module has lived in host/ and now lives in host/ui_modules/. Deriving
    REPO_ROOT from __file__ by fixed depth breaks the moment the file moves,
    and it breaks SILENTLY: every path below still resolves to something, just
    one level up the wrong tree. Settings vanish, the optode map is not found,
    the board draws empty, and captures are written somewhere nobody looks.

    Anchoring on data_logger.py - which stays in host/ - survives any nesting.
    """
    d = start
    for _ in range(4):
        if os.path.exists(os.path.join(d, "data_logger.py")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return start


HOST_DIR = _find_host_dir(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(HOST_DIR)
CONFIG_DIR = os.path.join(REPO_ROOT, "config")
SETTINGS_PATH = os.path.join(CONFIG_DIR, "inference_gui.json")
OPTODE_MAP_PATH = os.path.join(CONFIG_DIR, "optode_map.json")

DATA_LOGGER = os.path.join(HOST_DIR, "data_logger.py")
INFER = os.path.join(HOST_DIR, "spongenet_infer.py")

# Development stubs. Reached only via the --dev launch flag; the operator build
# has no way to select them and no way to skip preflight.
DEVTOOLS_DIR = os.path.join(HOST_DIR, "devtools")
STUB_LOGGER = os.path.join(DEVTOOLS_DIR, "stub_data_logger.py")
STUB_INFER = os.path.join(DEVTOOLS_DIR, "stub_infer.py")

DEV_CAPTURE_MODES = ["normal", "blocked", "noisy", "fail", "nopath"]
DEV_VERDICTS = ["GOOD", "SCALE_MISMATCH", "PARTIAL", "NO_TRANSFER",
                "NO_DATA", "BELOW_NOISE", "ERROR"]
DEV_PREDICTS = ["normal", "shallow", "tiny", "nulls", "error"]

APP_TITLE = "SpongeNet - Scan and Locate"
FRAMES = 20
TAG_BASE = "base"
TAG_NAIL = "nail"

# Auto-retry for captures only.
#
# This does NOT weaken the preflight check: every attempt runs the full check,
# and only a capture that passes it is accepted. Retrying waits for a quiet
# window in the 50 Hz interference rather than lowering the bar - which is why
# it is safe where --skip-preflight is not.
#
# Compare and predict are never retried: they are deterministic given the same
# two CSVs, so a second run would fail identically.
DEFAULT_RETRIES = 10
RETRY_DELAY_S = 3          # a moment of settling beats hammering the same burst
MARGINAL_LINK_FRACTION = 0.4   # attempts above this share => warn about the rig

# Depth range of the trained model, mm below the top surface.
Z_MIN_MM, Z_MAX_MM = 4.0, 22.0

# Verdict colours. Gate on the code, never on the text.
VERDICT_COLOURS = {
    "GOOD":           ("#1b7f3b", "#e6f6ec"),
    "SCALE_MISMATCH": ("#8a6100", "#fdf3dd"),
    "PARTIAL":        ("#8a6100", "#fdf3dd"),
    "NO_TRANSFER":    ("#a32219", "#fdecea"),
    "NO_DATA":        ("#a32219", "#fdecea"),
    # Checked before shape: a drifting rig can still score r > 0.9.
    "BELOW_NOISE":    ("#a32219", "#fdecea"),
}

# spongenet_infer.py reports x,y measured from this optode by default, and
# reads --nominal in the same frame. The MODEL always works in PCB coordinates;
# this is presentation only. Everything plotted here is converted to the PCB
# frame first, because that is the frame the board outline is drawn in.
MIN_SOD = 3.0                  # spongenet_infer's signal-over-drift threshold
DEFAULT_ORIGIN = "D30"
ORIGIN_CHOICES = ["D30", "PCB"]
NEUTRAL = ("#333333", "#f0f0f0")

# States
IDLE, BASELINE_OK, ANOMALY_OK, COMPARED, RESULT = (
    "IDLE", "BASELINE_OK", "ANOMALY_OK", "COMPARED", "RESULT")

STATE_HELP = {
    IDLE:        "Place the empty foam block under the PCB and close the "
                 "enclosure, then capture the baseline.",
    BASELINE_OK: "Open the enclosure, lift the PCB, insert the nail vertically "
                 "into the top surface, replace the PCB and close up. Then "
                 "capture the anomaly.",
    ANOMALY_OK:  "Enter your best estimate of where you put the nail, then run "
                 "Compare. Without an estimate, Compare cannot judge the "
                 "physics and Predict stays locked.",
    COMPARED:    "Compare finished. Read the verdict below.",
    RESULT:      "Prediction complete. Any new capture starts a fresh cycle.",
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def fmt(value, nd=2, dash="--"):
    """Format a number that the JSON is allowed to hand back as null."""
    if value is None:
        return dash
    try:
        f = float(value)
    except (TypeError, ValueError):
        return dash
    if f != f:                      # NaN
        return dash
    return f"{f:.{nd}f}"


def load_optodes():
    """Source/detector x-y positions, for the top-down outline only.

    Purely cosmetic - nothing computed from this reaches the model.
    """
    dets, srcs = [], []
    try:
        with open(OPTODE_MAP_PATH, "r", encoding="utf-8") as fh:
            m = json.load(fh)
        for name, d in (m.get("detectors_VBPW34S") or {}).items():
            dets.append((float(d["x_mm"]), float(d["y_mm"]), name))
        # Only the 850 nm bank is lit; the 740 nm parts are flagged DARK.
        for name, d in (m.get("leds_850nm") or {}).items():
            srcs.append((float(d["x_mm"]), float(d["y_mm"]), name))
    except Exception:
        pass
    return dets, srcs


class Settings:
    """Persisted between sessions in config/inference_gui.json."""

    FIELDS = ("python", "port", "npz", "model", "nom_x", "nom_y", "nom_z",
              "retries", "origin")

    def __init__(self):
        self.python = sys.executable
        self.port = "COM14"
        self.npz = ""
        self.model = ""
        self.nom_x = self.nom_y = self.nom_z = ""
        self.retries = str(DEFAULT_RETRIES)
        self.origin = DEFAULT_ORIGIN

    def load(self):
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            for f in self.FIELDS:
                if f in data and isinstance(data[f], str):
                    setattr(self, f, data[f])
        except Exception:
            pass
        if not self.python:
            self.python = sys.executable
        return self

    def save(self):
        try:
            os.makedirs(CONFIG_DIR, exist_ok=True)
            with open(SETTINGS_PATH, "w", encoding="utf-8") as fh:
                json.dump({f: getattr(self, f) for f in self.FIELDS}, fh,
                          indent=2)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
class InferenceGUI(_app_base.base()):

    def __init__(self, dev=False):
        super().__init__()
        self.dev = bool(dev)
        self.title(APP_TITLE + ("   [DEV MODE - SIMULATED]" if self.dev else ""))
        self.geometry("1120x860" if self.dev else "1120x820")
        self.minsize(960, 700)

        # In dev mode every subprocess is a stub. The real tools are never
        # launched, so there is nothing to bypass and no hardware to protect.
        self.data_logger = STUB_LOGGER if self.dev else DATA_LOGGER
        self.infer = STUB_INFER if self.dev else INFER

        self.settings = Settings().load()
        self.detectors, self.sources = load_optodes()

        # ---- workflow state (the whole model lives in these five fields) ---
        self.state = IDLE
        self.base_csv = None
        self.nail_csv = None
        self.verdict = None          # dict from compare, or None
        self.compare_json = None
        self.predict_json = None

        # Provenance per slot: "captured" (this session) or "loaded" (from
        # disk). Shown in the UI because a pair assembled by hand deserves a
        # different level of trust from one this GUI just measured.
        self.base_src = None
        self.nail_src = None
        self.base_meta = None        # the *_meta.json sidecar, if present
        self.nail_meta = None

        # Optional second baseline, captured AFTER the anomaly. Bracketing
        # (B1 -> nail -> B2) lets the tool average the two in log space, which
        # cancels linear drift and yields a measured noise floor.
        self.base2_csv = None
        self.base2_src = None
        self.base2_meta = None

        # Live Test Mode: one timestamped folder per session, three guided
        # captures, then compare -> predict without further clicks.
        self.session_dir = None
        self.wizard_active = False
        self.auto_chain = False      # true while the automatic run is in flight

        # Pinned results: earlier predictions kept on the canvas so a sequence
        # of nail positions can be seen together. The DISPLACEMENT between two
        # runs is a stronger check than either absolute position, because any
        # fixed frame or registration offset cancels out of the difference.
        self.pins = []

        # ---- subprocess plumbing ------------------------------------------
        self.proc = None
        self.q = queue.Queue()
        self.busy = False

        # ---- capture auto-retry -------------------------------------------
        self.retrying = False        # waiting between attempts
        self.attempt = 0             # attempt number of the capture in flight
        self.retry_is_baseline = None
        self._retry_job = None       # pending after() id, so Stop can cancel
        self._cancelled = False      # Stop pressed - do not schedule more
        self.attempt_history = []    # attempts used per successful capture

        # ---- tk vars -------------------------------------------------------
        self.var_python = tk.StringVar(value=self.settings.python)
        self.var_port = tk.StringVar(value=self.settings.port)
        self.var_npz = tk.StringVar(value=self.settings.npz)
        self.var_model = tk.StringVar(value=self.settings.model)
        self.var_nx = tk.StringVar(value=self.settings.nom_x)
        self.var_ny = tk.StringVar(value=self.settings.nom_y)
        self.var_nz = tk.StringVar(value=self.settings.nom_z)
        self.var_status = tk.StringVar(value="Ready")
        self.var_session = tk.StringVar(value="no session - files go to data/")
        self.var_prompt = tk.StringVar(value="")
        self.var_step = tk.StringVar(value="")
        self.var_base = tk.StringVar(value="not captured")
        self.var_nail = tk.StringVar(value="not captured")
        self.var_retries = tk.StringVar(value=self.settings.retries)
        self.var_origin = tk.StringVar(value=self.settings.origin)
        self.var_base2 = tk.StringVar(value="not set")
        self.var_dev_capture = tk.StringVar(value=DEV_CAPTURE_MODES[0])
        self.var_dev_verdict = tk.StringVar(value=DEV_VERDICTS[0])
        self.var_dev_predict = tk.StringVar(value=DEV_PREDICTS[0])

        self._build_ui()
        self.refresh_ports()
        if self.dev:
            self._setup_dev_placeholders()
            self.log("[gui] DEV MODE: running stub tools from host/devtools/. "
                     "No hardware, no real data, results are fabricated.\n",
                     "warn")
        self._refresh_state()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(80, self._drain)

    # =====================================================================
    # UI
    # =====================================================================
    def _build_ui(self):
        if self.dev:
            self._build_dev_banner()

        outer = ttk.Frame(self)
        outer.pack(fill="both", expand=True, padx=10, pady=8)

        if self.dev:
            self._build_dev_panel(outer)
        self._build_settings(outer)
        self._build_wizard(outer)
        self._build_workflow(outer)

        nb = ttk.Notebook(outer)
        nb.pack(fill="both", expand=True, pady=(8, 0))
        self.tab_result = ttk.Frame(nb)
        self.tab_log = ttk.Frame(nb)
        nb.add(self.tab_result, text="  Result  ")
        nb.add(self.tab_log, text="  Log  ")
        self.nb = nb
        self._build_result(self.tab_result)
        self._build_log(self.tab_log)

        bar = ttk.Frame(self)
        bar.pack(fill="x", side="bottom")
        ttk.Separator(bar).pack(fill="x")
        ttk.Label(bar, textvariable=self.var_status,
                  font=("Segoe UI", 9)).pack(side="left", padx=12, pady=4)
        self.btn_stop = ttk.Button(bar, text="Stop", width=8,
                                   command=self.stop_run, state="disabled")
        self.btn_stop.pack(side="right", padx=8, pady=4)

    # ------------------------------------------------------------------ dev
    def _build_dev_banner(self):
        bar = tk.Frame(self, bg="#7a1fa2")
        bar.pack(fill="x", side="top")
        tk.Label(bar, bg="#7a1fa2", fg="white", font=("Segoe UI", 10, "bold"),
                 text="DEV MODE - simulated tools. No hardware is touched and "
                      "every number below is fabricated.").pack(pady=4)

    def _build_dev_panel(self, parent):
        f = ttk.LabelFrame(parent, text="Dev scenario (stub tools only)")
        f.pack(fill="x", pady=(0, 8))
        row = ttk.Frame(f)
        row.pack(fill="x", padx=6, pady=6)
        for label, var, values in (
                ("capture:", self.var_dev_capture, DEV_CAPTURE_MODES),
                ("compare verdict:", self.var_dev_verdict, DEV_VERDICTS),
                ("predict:", self.var_dev_predict, DEV_PREDICTS)):
            ttk.Label(row, text=label).pack(side="left", padx=(8, 3))
            ttk.Combobox(row, textvariable=var, values=values, width=15,
                         state="readonly").pack(side="left")
        ttk.Label(f, foreground="#7a1fa2",
                  text="Stub captures are written to data/_dev/ with a DEV_ "
                       "prefix so they can never be mistaken for real data.",
                  ).pack(anchor="w", padx=14, pady=(0, 6))

    def _dev_env(self):
        """Environment for a stub subprocess; None outside dev mode."""
        if not self.dev:
            return None
        env = os.environ.copy()
        env["SPONGENET_DEV_CAPTURE"] = self.var_dev_capture.get()
        env["SPONGENET_DEV_VERDICT"] = self.var_dev_verdict.get()
        env["SPONGENET_DEV_PREDICT"] = self.var_dev_predict.get()
        return env

    # ---------------------------------------------------------------- setup
    def _build_settings(self, parent):
        f = ttk.LabelFrame(parent, text="Setup")
        f.pack(fill="x")

        ttk.Label(f, text="Serial port:").grid(row=0, column=0, sticky="w",
                                               padx=6, pady=5)
        self.cmb_port = ttk.Combobox(f, textvariable=self.var_port, width=12)
        self.cmb_port.grid(row=0, column=1, sticky="w")
        ttk.Button(f, text="Refresh", width=8, command=self.refresh_ports
                   ).grid(row=0, column=2, padx=(4, 16))

        ttk.Label(f, text="Python:").grid(row=0, column=3, sticky="e", padx=4)
        ttk.Entry(f, textvariable=self.var_python).grid(
            row=0, column=4, sticky="ew", padx=(0, 6))

        ttk.Label(f, text="Coordinates from:").grid(row=0, column=9, sticky="e",
                                                    padx=(14, 3))
        ttk.Combobox(f, textvariable=self.var_origin, values=ORIGIN_CHOICES,
                     width=6, state="readonly").grid(row=0, column=10,
                                                     sticky="w", padx=(0, 8))

        ttk.Label(f, text="Auto-retry:").grid(row=0, column=6, sticky="e",
                                              padx=(14, 3))
        ttk.Spinbox(f, from_=1, to=50, width=4, textvariable=self.var_retries
                    ).grid(row=0, column=7, sticky="w")
        ttk.Label(f, text="attempts (1 = off)", foreground="#777"
                  ).grid(row=0, column=8, sticky="w", padx=(3, 8))

        self._path_row(f, 1, "Simulated dataset (.npz):", self.var_npz,
                       [("NumPy archive", "*.npz"), ("All files", "*.*")])
        self._path_row(f, 2, "Trained model (.pt):", self.var_model,
                       [("PyTorch model", "*.pt *.pth"), ("All files", "*.*")])
        f.columnconfigure(4, weight=1)

        for v in (self.var_npz, self.var_model, self.var_port, self.var_python):
            v.trace_add("write", lambda *_: self._refresh_state())

    def _path_row(self, parent, row, label, var, types):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w",
                                           padx=6, pady=(0, 5))
        ttk.Entry(parent, textvariable=var).grid(
            row=row, column=1, columnspan=4, sticky="ew", pady=(0, 5))

        def browse():
            p = filedialog.askopenfilename(title=label, filetypes=types)
            if p:
                var.set(os.path.normpath(p))

        ttk.Button(parent, text="Browse...", width=10, command=browse).grid(
            row=row, column=5, padx=6, pady=(0, 5))

    # --------------------------------------------------------------- wizard
    def _build_wizard(self, parent):
        f = ttk.LabelFrame(parent, text="Live Test Mode")
        f.pack(fill="x", pady=(8, 0))

        top = ttk.Frame(f)
        top.pack(fill="x", padx=6, pady=(8, 4))
        ttk.Button(top, text="Start New Session", width=18,
                   command=self.on_new_session).pack(side="left")
        ttk.Label(top, text="  folder:").pack(side="left")
        ttk.Label(top, textvariable=self.var_session, foreground="#444",
                  font=("Consolas", 8)).pack(side="left", padx=4)
        ttk.Button(top, text="Open folder", width=12,
                   command=self.on_open_session).pack(side="right", padx=4)

        steps = ttk.Frame(f)
        steps.pack(fill="x", padx=6, pady=2)
        self.btn_w1 = ttk.Button(steps, text="1.  Capture Baseline A",
                                 width=22, command=self.on_capture_baseline)
        self.btn_w2 = ttk.Button(steps, text="2.  Capture Anomaly",
                                 width=22, command=self.on_capture_anomaly)
        self.btn_w3 = ttk.Button(steps, text="3.  Capture Baseline B",
                                 width=22, command=self.on_capture_baseline2)
        for b in (self.btn_w1, self.btn_w2, self.btn_w3):
            b.pack(side="left", padx=4, pady=2)
        ttk.Label(steps, text="then compare + predict run automatically",
                  foreground="#777").pack(side="left", padx=10)

        self.lbl_prompt = tk.Label(f, textvariable=self.var_prompt,
                                   font=("Segoe UI", 11, "bold"), fg="#0b5aa8",
                                   anchor="w", justify="left", wraplength=1040)
        self.lbl_prompt.pack(fill="x", padx=8, pady=(4, 8))

    def _wizard_step(self):
        """Derived from the captures held, never tracked separately - so
        redoing a step from the manual row can't desynchronise the wizard."""
        if not self.base_csv:
            return 1
        if not self.nail_csv:
            return 2
        if not self.base2_csv:
            return 3
        return 4

    WIZARD_PROMPTS = {
        1: "STEP 1 - Put the empty foam block under the PCB and close the "
           "enclosure. Then click Capture Baseline A.",
        2: "STEP 2 - Open up, lift the PCB, insert the nail vertically into "
           "the top surface, replace the PCB and close the enclosure. Then "
           "click Capture Anomaly.",
        3: "STEP 3 - Open up, remove the nail WITHOUT moving anything else, "
           "replace the PCB and close the enclosure. Then click Capture "
           "Baseline B. Compare and predict then run on their own.",
        4: "All three captures are in. Compare and predict run automatically.",
    }

    def on_new_session(self):
        if self.busy or self.retrying:
            return
        # The estimate is required up front: compare returns a verdict only
        # when it gets --nominal, so without it the automatic chain would stop
        # at NO_DATA every time and never reach predict.
        nominal, err = self._nominal()
        if err or nominal is None:
            messagebox.showwarning(
                APP_TITLE,
                (err or "Enter your best estimate of where the nail will go "
                        "(x, y, depth) before starting a session.")
                + "\n\nCompare cannot judge the physics without it, so the "
                  "automatic run would stop before Predict.")
            return

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = os.path.join(REPO_ROOT, "data", f"Session_{stamp}")
        # Two sessions inside the same second must not collide - and must not
        # silently share a folder either, or one run's files land in another's.
        path, n = base, 2
        while os.path.exists(path):
            path = f"{base}_{n}"
            n += 1
        try:
            os.makedirs(path, exist_ok=False)
        except Exception as exc:
            messagebox.showerror(APP_TITLE, f"Could not create the session "
                                            f"folder:\n{path}\n\n{exc}")
            return

        self.session_dir = path
        self.wizard_active = True
        self.auto_chain = False
        self.on_reset()
        self.var_session.set(os.path.basename(path))
        self.log(f"\n[gui] === new session: {path} ===\n", "ok")
        self.log(f"[gui] estimate {nominal} in the "
                 f"{self._origin_offset()[0]} frame\n", "meta")
        self._refresh_state()

    def on_open_session(self):
        d = self.session_dir or os.path.join(REPO_ROOT, "data")
        if not os.path.isdir(d):
            return
        try:
            if os.name == "nt":
                os.startfile(d)                      # noqa: S606
            else:
                subprocess.Popen(["xdg-open", d])
        except Exception as exc:
            self.log(f"[gui] could not open {d}: {exc}\n", "warn")

    # ------------------------------------------------------------- workflow
    def _build_workflow(self, parent):
        f = ttk.LabelFrame(parent, text="Workflow")
        f.pack(fill="x", pady=(8, 0))

        row = ttk.Frame(f)
        row.pack(fill="x", padx=6, pady=(8, 4))

        self.btn_base = ttk.Button(row, text="1.  Capture Baseline",
                                   command=self.on_capture_baseline, width=22)
        self.btn_nail = ttk.Button(row, text="2.  Capture Anomaly",
                                   command=self.on_capture_anomaly, width=22)
        self.btn_base2 = ttk.Button(row, text="2b.  Baseline again",
                                    command=self.on_capture_baseline2, width=19)
        self.btn_cmp = ttk.Button(row, text="3.  Compare",
                                  command=self.on_compare, width=14)
        self.btn_pred = ttk.Button(row, text="4.  Predict",
                                   command=self.on_predict, width=14)
        for b in (self.btn_base, self.btn_nail, self.btn_base2,
                  self.btn_cmp, self.btn_pred):
            b.pack(side="left", padx=4)
        ttk.Button(row, text="Reset", width=8, command=self.on_reset
                   ).pack(side="right", padx=5)

        nom = ttk.Frame(f)
        nom.pack(fill="x", padx=6, pady=(0, 4))
        ttk.Label(nom, text="Where you think you put it (mm, optional but "
                            "Compare needs it):").pack(side="left")
        for lbl, var in (("x", self.var_nx), ("y", self.var_ny),
                         ("z depth", self.var_nz)):
            ttk.Label(nom, text=f"  {lbl}").pack(side="left")
            ttk.Entry(nom, textvariable=var, width=7).pack(side="left", padx=2)

        load = ttk.Frame(f)
        load.pack(fill="x", padx=6, pady=(0, 4))
        ttk.Label(load, text="Already have captures on disk?").pack(side="left")
        self.btn_load_base = ttk.Button(
            load, text="Load baseline CSV...", width=20,
            command=lambda: self.on_load_capture(True))
        self.btn_load_nail = ttk.Button(
            load, text="Load anomaly CSV...", width=20,
            command=lambda: self.on_load_capture(False))
        self.btn_load_base2 = ttk.Button(
            load, text="Load closing baseline...", width=21,
            command=lambda: self.on_load_capture(True, slot="base2"))
        self.btn_load_base.pack(side="left", padx=6)
        self.btn_load_nail.pack(side="left", padx=2)
        self.btn_load_base2.pack(side="left", padx=2)

        cap = ttk.Frame(f)
        cap.pack(fill="x", padx=6, pady=(0, 6))
        ttk.Label(cap, text="baseline:", foreground="#666").pack(side="left")
        ttk.Label(cap, textvariable=self.var_base, foreground="#444",
                  font=("Consolas", 8)).pack(side="left", padx=(2, 14))
        ttk.Label(cap, text="anomaly:", foreground="#666").pack(side="left")
        ttk.Label(cap, textvariable=self.var_nail, foreground="#444",
                  font=("Consolas", 8)).pack(side="left", padx=(2, 14))
        ttk.Label(cap, text="closing:", foreground="#666").pack(side="left")
        ttk.Label(cap, textvariable=self.var_base2, foreground="#444",
                  font=("Consolas", 8)).pack(side="left", padx=2)

        self.lbl_pair = tk.Label(f, text="", fg="#8a6100", anchor="w",
                                 justify="left", wraplength=1050,
                                 font=("Segoe UI", 9))
        self.lbl_pair.pack(fill="x", padx=6, pady=(0, 2))

        self.lbl_step = ttk.Label(f, textvariable=self.var_step,
                                  foreground="#0b5aa8", wraplength=1050,
                                  justify="left")
        self.lbl_step.pack(fill="x", padx=6, pady=(0, 8))

    # --------------------------------------------------------------- result
    def _build_result(self, parent):
        # verdict banner
        self.verdict_frame = tk.Frame(parent, bg=NEUTRAL[1], bd=1,
                                      relief="solid")
        self.verdict_frame.pack(fill="x", padx=8, pady=8)
        self.lbl_verdict = tk.Label(
            self.verdict_frame, text="No comparison run yet.", bg=NEUTRAL[1],
            fg=NEUTRAL[0], justify="left", anchor="w", wraplength=1030,
            font=("Segoe UI", 10, "bold"))
        self.lbl_verdict.pack(fill="x", padx=10, pady=(8, 2))
        self.lbl_metrics = tk.Label(
            self.verdict_frame, text="", bg=NEUTRAL[1], fg=NEUTRAL[0],
            justify="left", anchor="w", font=("Segoe UI", 9))
        self.lbl_metrics.pack(fill="x", padx=10, pady=(0, 8))

        # prediction numbers
        pf = ttk.LabelFrame(parent, text="Predicted nail position")
        pf.pack(fill="x", padx=8)
        self.lbl_coords = tk.Label(pf, text="--", font=("Consolas", 15, "bold"),
                                   fg="#111", anchor="w", justify="left")
        self.lbl_coords.pack(fill="x", padx=10, pady=(8, 0))
        self.lbl_accuracy = tk.Label(pf, text="", font=("Segoe UI", 9),
                                     fg="#555", anchor="w", justify="left",
                                     wraplength=1030)
        self.lbl_accuracy.pack(fill="x", padx=10, pady=(2, 2))
        self.lbl_warn = tk.Label(pf, text="", font=("Segoe UI", 9, "bold"),
                                 fg="#a32219", anchor="w", justify="left",
                                 wraplength=1030)
        self.lbl_warn.pack(fill="x", padx=10, pady=(0, 8))

        pins = ttk.Frame(parent)
        pins.pack(fill="x", padx=8, pady=(6, 0))
        self.btn_pin = ttk.Button(pins, text="Pin this result",
                                  command=self.on_pin_result, state="disabled")
        self.btn_pin.pack(side="left")
        self.btn_unpin = ttk.Button(pins, text="Clear pins",
                                    command=self.on_clear_pins, state="disabled")
        self.btn_unpin.pack(side="left", padx=6)
        self.lbl_disp = tk.Label(pins, text="", anchor="w", justify="left",
                                 fg="#1b4f8a", font=("Segoe UI", 9, "bold"))
        self.lbl_disp.pack(side="left", padx=12)

        # plots
        cf = ttk.LabelFrame(parent, text="Position")
        cf.pack(fill="both", expand=True, padx=8, pady=8)
        self.canvas = tk.Canvas(cf, bg="white", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=4, pady=4)
        self.canvas.bind("<Configure>", lambda _e: self._draw_plots())

    # ------------------------------------------------------------------ log
    def _build_log(self, parent):
        self.txt = tk.Text(parent, wrap="none", bg="#111418", fg="#e6e6e6",
                           insertbackground="#e6e6e6", font=("Consolas", 9))
        ys = ttk.Scrollbar(parent, orient="vertical", command=self.txt.yview)
        self.txt.configure(yscrollcommand=ys.set)
        self.txt.pack(side="left", fill="both", expand=True)
        ys.pack(side="right", fill="y")
        for tag, col in (("cmd", "#5fb0ff"), ("ok", "#5dd47f"),
                         ("err", "#ff7b72"), ("warn", "#e3c15a"),
                         ("meta", "#8a8f98")):
            self.txt.tag_config(tag, foreground=col)
        self.txt.configure(state="disabled")

        bar = ttk.Frame(parent)
        bar.pack(side="bottom", fill="x")
        ttk.Button(bar, text="Copy to Clipboard", command=self.copy_log
                   ).pack(side="left", padx=6, pady=4)
        ttk.Button(bar, text="Clear log", command=self.clear_log
                   ).pack(side="left", padx=6, pady=4)

    # =====================================================================
    # Log helpers
    # =====================================================================
    def log(self, text, tag=None):
        self.txt.configure(state="normal")
        self.txt.insert("end", text, tag or ())
        self.txt.see("end")
        self.txt.configure(state="disabled")

    def clear_log(self):
        self.txt.configure(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.configure(state="disabled")

    def copy_log(self):
        try:
            text = self.txt.get("sel.first", "sel.last")
        except tk.TclError:
            text = self.txt.get("1.0", "end-1c")
        if not text.strip():
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self.update()

    def refresh_ports(self):
        ports = []
        if list_ports is not None:
            try:
                ports = [p.device for p in list_ports.comports()]
            except Exception:
                ports = []
        self.cmb_port["values"] = ports or [self.var_port.get() or "COM14"]

    # =====================================================================
    # State machine
    # =====================================================================
    def _refresh_state(self):
        """Single source of truth for what is clickable. Invalid actions are
        disabled, never merely rejected on click."""
        have_npz = bool(self.var_npz.get().strip())
        have_model = bool(self.var_model.get().strip())
        # A pending retry counts as busy: the capture sequence is still live.
        free = not (self.busy or self.retrying)
        if hasattr(self, "btn_stop"):
            self.btn_stop.configure(state="normal" if not free else "disabled")

        ok_pred = bool(self.verdict and self.verdict.get("ok_to_predict"))

        self.btn_base.configure(state="normal" if free else "disabled")
        self.btn_nail.configure(
            state="normal" if (free and self.base_csv) else "disabled")
        self.btn_cmp.configure(
            state="normal" if (free and self.base_csv and self.nail_csv
                               and have_npz) else "disabled")
        self.btn_pred.configure(
            state="normal" if (free and ok_pred and have_model) else "disabled")

        hint = STATE_HELP.get(self.state, "")
        if self.state == ANOMALY_OK and not have_npz:
            hint = ("Set the simulated dataset (.npz) above before Compare can "
                    "run.")
        elif self.state == COMPARED and ok_pred and not have_model:
            hint = ("Compare passed, but the trained model (.pt) is not set "
                    "above - Predict cannot run without it.")
        self.var_step.set(hint)

        for b in (getattr(self, "btn_load_base", None),
                  getattr(self, "btn_load_nail", None),
                  getattr(self, "btn_load_base2", None)):
            if b is not None:
                b.configure(state="normal" if free else "disabled")

        # Wizard: only the step that is actually next is clickable.
        if hasattr(self, "btn_w1"):
            step = self._wizard_step()
            live = self.wizard_active and free
            self.btn_w1.configure(
                state="normal" if (live and step == 1) else "disabled")
            self.btn_w2.configure(
                state="normal" if (live and step == 2) else "disabled")
            self.btn_w3.configure(
                state="normal" if (live and step == 3) else "disabled")
            if not self.wizard_active:
                self.var_prompt.set(
                    "Click Start New Session to run a guided test. Enter your "
                    "position estimate first - compare needs it.")
            elif self.busy or self.retrying:
                self.var_prompt.set("Capturing - hold still and keep the "
                                    "enclosure closed.")
            else:
                self.var_prompt.set(self.WIZARD_PROMPTS.get(step, ""))

        if hasattr(self, "btn_pin"):
            self.btn_pin.configure(
                state="normal" if (free and self._plot_point()) else "disabled")
            self.btn_unpin.configure(
                state="normal" if (free and self.pins) else "disabled")

        # The closing baseline only makes sense once an anomaly exists.
        if hasattr(self, "btn_base2"):
            self.btn_base2.configure(
                state="normal" if (free and self.nail_csv) else "disabled")
        if hasattr(self, "var_base2"):
            self.var_base2.set(
                f"{os.path.basename(self.base2_csv)}  ({self.base2_src})"
                if self.base2_csv else "not set (single baseline)")

        if hasattr(self, "var_base"):
            def describe(path, src):
                if not path:
                    return "not set"
                return f"{os.path.basename(path)}  ({src or 'unknown'})"
            self.var_base.set(describe(self.base_csv, self.base_src))
            self.var_nail.set(describe(self.nail_csv, self.nail_src))

    def _invalidate_verdict(self, why):
        """Any new capture makes the previous Compare meaningless."""
        if self.verdict is not None:
            self.log(f"[gui] {why} - previous comparison discarded, "
                     f"Predict locked again.\n", "warn")
        self.verdict = None
        self.compare_json = None
        self.predict_json = None
        self._render_verdict(None)
        self._render_prediction(None)
        self._draw_plots()

    # =====================================================================
    # Loading captures from disk
    # =====================================================================
    @staticmethod
    def _read_sidecar(csv_path):
        """The *_meta.json written beside every capture.

        Metadata only - acquisition settings, never measurements. The CSV
        itself is still never opened by this GUI.
        """
        meta_path = csv_path[:-4] + "_meta.json" if csv_path.endswith(".csv") \
            else csv_path + "_meta.json"
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return None

    def on_load_capture(self, is_baseline, slot=None):
        if self.busy or self.retrying:
            return
        slot = slot or ("base" if is_baseline else "nail")
        what = {"base": "baseline", "nail": "anomaly",
                "base2": "closing baseline"}[slot]
        initial = os.path.join(REPO_ROOT, "data")
        path = filedialog.askopenfilename(
            title=f"Select the {what} capture CSV",
            initialdir=initial if os.path.isdir(initial) else REPO_ROOT,
            filetypes=[("Capture CSV", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        path = os.path.normpath(path)
        if not os.path.isfile(path):
            messagebox.showerror(APP_TITLE, f"File not found:\n{path}")
            return

        meta = self._read_sidecar(path)
        if slot == "base2":
            self.base2_csv, self.base2_src, self.base2_meta = path, "loaded", meta
        elif slot == "base":
            self.base_csv, self.base_src, self.base_meta = path, "loaded", meta
        else:
            self.nail_csv, self.nail_src, self.nail_meta = path, "loaded", meta

        # Same invariant as a live capture: the pair changed, so any previous
        # comparison no longer describes it and Predict re-locks.
        self._invalidate_verdict(f"{what} loaded from disk")

        if self.base_csv and self.nail_csv:
            self.state = ANOMALY_OK
        elif self.base_csv:
            self.state = BASELINE_OK
        else:
            self.state = IDLE

        self.log(f"[gui] loaded {what}: {path}\n", "ok")
        if meta:
            self.log(f"[gui]   {meta.get('frames', '?')} frames, "
                     f"tag '{meta.get('tag', '')}', "
                     f"created {meta.get('created', '?')}\n", "meta")
        else:
            self.log("[gui]   no *_meta.json sidecar beside this file - "
                     "acquisition settings unknown.\n", "warn")
        self._check_pair()
        self._refresh_state()

    def _check_pair(self):
        """Cross-check the two captures' metadata.

        dOD is a ratio between these two files. If they were taken under
        different acquisition settings the ratio is not measuring the anomaly,
        and nothing downstream would reveal it.
        """
        notes = []
        b, n = self.base_meta, self.nail_meta

        if self.base_csv and self.nail_csv and self.base_csv == self.nail_csv:
            notes.append("Baseline and anomaly are the SAME file - the "
                         "comparison is meaningless.")

        if b and n:
            for key, label in (("calibration", "calibration table"),
                               ("led_drive", "LED drive"),
                               ("optode_map", "optode map"),
                               ("min_valid_separation_mm", "pair selection")):
                if b.get(key) != n.get(key):
                    notes.append(
                        f"{label} differs between the two captures "
                        f"({b.get(key)!r} vs {n.get(key)!r}) - dOD is a ratio "
                        f"between them, so this invalidates it.")
            fb, fn = b.get("frames"), n.get("frames")
            if isinstance(fb, int) and isinstance(fn, int):
                if fb < FRAMES or fn < FRAMES:
                    notes.append(
                        f"{fb} and {fn} frames; this workflow assumes "
                        f"{FRAMES}. Fewer frames means more noise in dOD.")
        elif (self.base_csv and self.nail_csv) and not (b and n):
            notes.append("At least one capture has no metadata sidecar, so "
                         "the two cannot be checked for consistency.")

        mixed = ({self.base_src, self.nail_src} == {"captured", "loaded"})
        if mixed:
            notes.append("One capture is live and one is from disk - make "
                         "sure they are actually a matched pair.")

        for note in notes:
            self.log(f"[gui] CHECK: {note}\n", "warn")
        self.lbl_pair.configure(text=("  ".join(notes)) if notes else "")

    def on_reset(self):
        if self.busy:
            return
        self.state = IDLE
        self.base_csv = self.nail_csv = None
        self.base_src = self.nail_src = None
        self.base_meta = self.nail_meta = None
        self.base2_csv = self.base2_src = self.base2_meta = None
        self.lbl_pair.configure(text="")
        self._invalidate_verdict("reset")
        self.log("\n[gui] --- reset, starting a fresh cycle ---\n", "meta")
        self._refresh_state()

    # =====================================================================
    # Subprocess runner
    # =====================================================================
    def _run(self, cmd, label, kind, split_stderr, env=None):
        """kind: 'capture' | 'compare' | 'predict'."""
        if self.busy:
            return
        self.busy = True
        self.btn_stop.configure(state="normal")
        self.var_status.set(f"{label} running...")
        self._refresh_state()

        stamp = datetime.now().strftime("%H:%M:%S")
        self.log(f"\n[{stamp}] === {label} ===\n", "meta")
        self.log("> " + subprocess.list2cmdline(cmd) + "\n", "cmd")

        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        try:
            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                # JSON commands must keep stderr off stdout or the payload
                # gets corrupted by any stray warning.
                stderr=subprocess.PIPE if split_stderr else subprocess.STDOUT,
                cwd=REPO_ROOT, env=env,
                text=True, bufsize=1, encoding="utf-8", errors="replace",
                creationflags=flags)
        except Exception as exc:
            self.log(f"[gui] failed to launch: {exc}\n", "err")
            self.busy = False
            self.btn_stop.configure(state="disabled")
            self.var_status.set("Launch failed")
            self._refresh_state()
            return

        threading.Thread(target=self._reader, args=(self.proc, kind,
                                                    split_stderr),
                         daemon=True).start()

    def _reader(self, proc, kind, split_stderr):
        out_lines, err_lines = [], []

        def pump_err():
            try:
                for line in proc.stderr:
                    err_lines.append(line)
                    self.q.put(("line", (line, "err")))
            except Exception:
                pass

        if split_stderr:
            threading.Thread(target=pump_err, daemon=True).start()
        try:
            for line in proc.stdout:
                out_lines.append(line)
                # For --json commands the payload is machine-facing; still show
                # it, dimmed, so a failed run can be diagnosed from the log.
                self.q.put(("line", (line, "meta" if split_stderr else None)))
        except Exception as exc:
            self.q.put(("line", (f"[gui] read error: {exc}\n", "err")))
        code = proc.wait()
        self.q.put(("done", (kind, code, "".join(out_lines),
                             "".join(err_lines))))

    def _drain(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "line":
                    text, tag = payload
                    self.log(text, tag or self._classify(text))
                else:
                    self._finish(*payload)
        except queue.Empty:
            pass
        self.after(80, self._drain)

    @staticmethod
    def _classify(line):
        low = line.lower()
        if "*** blocked:" in low:
            return "err"
        if "zero_dropped" in low:
            return "ok" if re.search(r"zero_dropped\s*[:=]*=?\s*0\b", low) \
                else "err"
        if any(k in low for k in ("error", "traceback", "failed", "exception")):
            return "err"
        if any(k in low for k in ("warn", "timeout", "retry")):
            return "warn"
        return None

    def _finish(self, kind, code, stdout, stderr):
        self.proc = None
        self.busy = False
        self.btn_stop.configure(state="disabled")
        self.log(f"[exit {code}]\n", "ok" if code == 0 else "err")
        try:
            if kind == "capture_base":
                self._after_capture(stdout, code, is_baseline=True)
            elif kind == "capture_nail":
                self._after_capture(stdout, code, is_baseline=False)
            elif kind == "compare":
                self._after_compare(stdout, stderr, code)
            elif kind == "predict":
                self._after_predict(stdout, stderr, code)
        finally:
            self._refresh_state()

    def stop_run(self):
        """Stop cancels the whole retry sequence, not just the attempt running
        right now - otherwise the next attempt starts three seconds later."""
        self._cancelled = True
        if self.retrying:
            self.log("[gui] retry cancelled.\n", "warn")
            self._end_retry_sequence()
            self.var_status.set("Capture cancelled")
        if self.proc is None:
            return
        self.log("[gui] stopping...\n", "warn")
        try:
            self.proc.terminate()
        except Exception:
            pass

    # =====================================================================
    # Capture
    # =====================================================================
    def _capture_cmd(self, tag):
        port = self.var_port.get().strip()
        if not port:
            messagebox.showerror(APP_TITLE, "Set the serial port first.")
            return None
        py = self.var_python.get().strip() or sys.executable
        # --load-cal is mandatory. --calibrate would re-tune the LED drive to
        # hit a target brightness and compensate away the signal we measure.
        # --skip-preflight is deliberately absent: a forced capture writes a
        # file indistinguishable from a good one. Use --dev to test the GUI.
        # A session sends every file to its own timestamped folder. The
        # filename itself still comes from data_logger.py - only the directory
        # is ours.
        out = self.session_dir if self.session_dir else "data"
        return [py, "-u", self.data_logger, "--port", port, "--out", out,
                "--load-cal", "--frames", str(FRAMES), "--tag", tag]

    def _max_attempts(self):
        try:
            n = int(self.var_retries.get())
        except (ValueError, TypeError):
            return DEFAULT_RETRIES
        return max(1, min(n, 50))

    def on_capture_baseline(self):
        self._capture_slot = "base"
        self._start_capture(True, attempt=1)

    def on_capture_anomaly(self):
        self._capture_slot = "nail"
        self._start_capture(False, attempt=1)

    TAGS = {"base": "baselineA", "nail": "anomaly", "base2": "baselineB"}

    def on_capture_baseline2(self):
        """The closing baseline of a bracket: B1 -> nail -> B2."""
        self._capture_slot = "base2"
        self._start_capture(True, attempt=1)

    def _start_capture(self, is_baseline, attempt):
        """One capture attempt. Retries re-enter here with attempt+1."""
        if attempt == 1:
            self._cancelled = False
        slot = getattr(self, "_capture_slot", "base" if is_baseline else "nail")
        cmd = self._capture_cmd(self.TAGS.get(
            slot, TAG_BASE if is_baseline else TAG_NAIL))
        if not cmd:
            self._end_retry_sequence()
            return
        self._persist()
        self.retrying = False
        self.attempt = attempt
        self.retry_is_baseline = is_baseline
        n = self._max_attempts()
        what = "baseline" if is_baseline else "anomaly"
        label = f"Capture {what} (~40 s)"
        if n > 1:
            label += f"  [attempt {attempt}/{n}]"
        self._run(cmd, label, "capture_base" if is_baseline else "capture_nail",
                  False, env=self._dev_env())

    def _end_retry_sequence(self):
        """Leave the retry loop and hand control back to the operator."""
        self.retrying = False
        self.attempt = 0
        if self._retry_job is not None:
            try:
                self.after_cancel(self._retry_job)
            except Exception:
                pass
            self._retry_job = None
        self._refresh_state()

    def _schedule_retry(self, reason):
        """Wait a beat, then try again. Never blocks the UI thread."""
        n = self._max_attempts()
        self.retrying = True
        self._refresh_state()
        self.log(f"[gui] attempt {self.attempt}/{n} failed: {reason}\n", "warn")

        def tick(remaining):
            if not self.retrying:        # cancelled by Stop or by closing
                return
            if remaining <= 0:
                self._retry_job = None
                self._start_capture(self.retry_is_baseline, self.attempt + 1)
                return
            self.var_status.set(
                f"Attempt {self.attempt} of {n} failed - retrying in "
                f"{remaining} s...   ({reason})")
            self._retry_job = self.after(1000, lambda: tick(remaining - 1))

        tick(RETRY_DELAY_S)

    def _retry_or_fail(self, reason, popup):
        """Retry while attempts remain; only surface the popup at the end."""
        n = self._max_attempts()
        if self.attempt < n and not self._cancelled:
            self._schedule_retry(reason)
            return
        used = self.attempt
        self._end_retry_sequence()
        if self._cancelled:
            self.var_status.set("Capture cancelled")
            self.log("[gui] retry sequence cancelled.\n", "warn")
            return
        self.var_status.set(f"Capture failed after {used} attempt(s)")
        self.log(f"[gui] giving up after {used} attempt(s).\n", "err")
        messagebox.showerror(
            APP_TITLE,
            f"{popup}\n\nTried {used} time(s) and the link never came good. "
            "This is no longer an intermittent glitch - check the wiring, and "
            "run the rig on battery power to drop the 50 Hz pickup.")

    @staticmethod
    def _parse_blocked(text):
        for line in text.splitlines():
            if "*** BLOCKED:" in line:
                return line.strip()
        return None

    @staticmethod
    def _parse_out_path(text):
        """Take the path after '-> ' on the final [done] line. Never construct
        these names - the timestamp comes from data_logger.py."""
        path = None
        for line in text.splitlines():
            if "[done]" in line and "-> " in line:
                path = line.split("-> ", 1)[1].strip()
        return path

    def _after_capture(self, stdout, code, is_baseline):
        # Every attempt below has run the full preflight check. Retrying waits
        # for the interference to pass; it never accepts a capture the
        # instrument rejected.
        blocked = self._parse_blocked(stdout)
        if blocked:
            self.log(blocked + "\n", "err")
            self._retry_or_fail(
                blocked.replace("[preflight]", "").strip(),
                f"{blocked}\n\nThe instrument refused this capture because the "
                "link quality check failed.")
            return
        if code != 0:
            self._retry_or_fail(
                f"exit code {code}",
                f"Capture failed with exit code {code}.\n"
                "See the Log tab for details.")
            return

        path = self._parse_out_path(stdout)
        if not path:
            # Not a noise problem - retrying will not conjure the line up.
            self._end_retry_sequence()
            self.var_status.set("Capture finished but no output path found")
            messagebox.showerror(
                APP_TITLE,
                "The capture reported success but no '-> path' line was found, "
                "so I cannot tell which CSV was written. Check the Log tab.")
            return

        # data_logger.py normally prints an absolute path. Only join when it is
        # genuinely relative - and treat a drive-letter path as absolute even
        # if this interpreter disagrees, so a captured file is never silently
        # rewritten into a path that does not exist.
        if not (os.path.isabs(path) or re.match(r"^[A-Za-z]:[\\/]", path)):
            path = os.path.join(REPO_ROOT, path)
        if not os.path.exists(path):
            self.log(f"[gui] warning: reported file not found on disk: {path}\n",
                     "warn")

        slot = getattr(self, "_capture_slot", "base" if is_baseline else "nail")
        if slot == "base2":
            # Closing baseline of a bracket: the pair is unchanged, so this
            # does NOT reset the anomaly - but the measurement did change, so
            # the verdict still goes.
            self.base2_csv = path
            self.base2_src = "captured"
            self.base2_meta = self._read_sidecar(path)
            self._invalidate_verdict("closing baseline captured")
            self.state = ANOMALY_OK
            self.var_status.set("Closing baseline captured - bracket complete")
        elif is_baseline:
            # A new opening baseline invalidates the anomaly as well - they
            # must be a matched pair from the same setup.
            self.base_csv = path
            self.base_src, self.base_meta = "captured", self._read_sidecar(path)
            self.nail_csv = None
            self.nail_src = self.nail_meta = None
            self.base2_csv = self.base2_src = self.base2_meta = None
            self._invalidate_verdict("new baseline captured")
            self.state = BASELINE_OK
            self.var_status.set("Baseline captured")
        else:
            self.nail_csv = path
            self.nail_src, self.nail_meta = "captured", self._read_sidecar(path)
            # A bracket must run B1 -> nail -> B2 in that order, so a new
            # anomaly retires the old closing baseline.
            self.base2_csv = self.base2_src = self.base2_meta = None
            self._invalidate_verdict("new anomaly captured")
            self.state = ANOMALY_OK
            self.var_status.set("Anomaly captured")
        self.log(f"[gui] stored: {path}\n", "ok")
        self._check_pair()
        self._note_attempts_used()

        # Third capture of a session closes the bracket: run the inference
        # chain without further clicks.
        if self.wizard_active and slot == "base2" and self.base2_csv:
            self.auto_chain = True
            self.var_status.set("Bracket complete - running compare...")
            self.log("[gui] auto: running compare\n", "meta")
            self.after(400, self.on_compare)
        self._end_retry_sequence()

    def _note_attempts_used(self):
        """A capture that needed several tries still passed preflight and is
        valid - but the attempt count says the rig is marginal, and that is
        worth surfacing rather than hiding behind a smooth retry loop."""
        used, n = self.attempt, self._max_attempts()
        self.attempt_history.append(used)
        if used <= 1:
            return
        self.var_status.set(f"Captured on attempt {used} of {n}")
        self.log(f"[gui] succeeded on attempt {used} of {n}. The capture "
                 f"passed preflight and is valid.\n", "ok")
        if used >= max(2, n * MARGINAL_LINK_FRACTION):
            self.log(f"[gui] NOTE: {used} attempts needed. The link is "
                     f"marginal - running on battery power should cut the "
                     f"50 Hz pickup.\n", "warn")

    # =====================================================================
    # Compare
    # =====================================================================
    def _nominal(self):
        raw = [self.var_nx.get().strip(), self.var_ny.get().strip(),
               self.var_nz.get().strip()]
        if not any(raw):
            return None, None
        if not all(raw):
            return None, "Enter all three of x, y and depth, or leave all blank."
        try:
            vals = [float(v) for v in raw]
        except ValueError:
            return None, "The estimated position must be three numbers in mm."
        return vals, None

    def _baselines(self):
        """One baseline, or two when the anomaly was bracketed B1 -> N -> B2."""
        return [self.base_csv] + ([self.base2_csv] if self.base2_csv else [])

    def on_compare(self):
        nominal, err = self._nominal()
        if err:
            messagebox.showwarning(APP_TITLE, err)
            return
        if nominal is None:
            if not messagebox.askyesno(
                    APP_TITLE,
                    "No estimated position entered.\n\n"
                    "Without it, Compare can only confirm the data loads - it "
                    "cannot judge whether the simulation matches the real "
                    "instrument, the verdict will be NO_DATA, and Predict will "
                    "stay locked.\n\nRun anyway?"):
                return

        py = self.var_python.get().strip() or sys.executable
        cmd = [py, "-u", self.infer, "compare",
               "--baseline"] + self._baselines() + [
               "--anomaly", self.nail_csv,
               "--npz", self.var_npz.get().strip()]
        if nominal is not None:
            cmd += ["--nominal"] + [repr(v) for v in nominal]
        # Always explicit: --nominal is read in this frame, and relying on the
        # tool's default would silently change meaning if that default moved.
        cmd += ["--origin", self._origin_offset()[0], "--json"]
        self._persist()
        self._run(cmd, "Compare", "compare", True, env=self._dev_env())

    @staticmethod
    def _extract_json(text):
        text = (text or "").strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except Exception:
            pass
        i, j = text.find("{"), text.rfind("}")
        if i != -1 and j > i:
            try:
                return json.loads(text[i:j + 1])
            except Exception:
                return None
        return None

    def _after_compare(self, stdout, stderr, code):
        data = self._extract_json(stdout)
        if data is None:
            self.var_status.set("Compare produced no readable JSON")
            messagebox.showerror(
                APP_TITLE,
                f"Compare exited {code} without valid JSON output.\n\n"
                f"{(stderr or stdout or '').strip()[:600]}")
            return

        self.compare_json = data
        if not data.get("ok", False):
            # Errors are JSON too, and the message is written for humans.
            err = data.get("error") or "compare reported failure."
            self.verdict = data.get("verdict") or None
            self.predict_json = None          # stale coordinates must not linger
            self._render_prediction(None)
            self._draw_plots()
            self._render_verdict(self.verdict, error=err)
            self.var_status.set("Compare failed")
            messagebox.showerror(APP_TITLE, str(err))
            return

        self.verdict = data.get("verdict") or {}
        self.state = COMPARED
        self._render_verdict(self.verdict)
        self._render_prediction(None)
        self._draw_plots()
        code_ = (self.verdict or {}).get("code", "?")
        self.var_status.set(f"Compare: {code_}")
        self.nb.select(self.tab_result)

        if self.auto_chain:
            if self.verdict.get("ok_to_predict"):
                self.log("[gui] auto: compare GOOD, running predict\n", "meta")
                self.after(400, self.on_predict)
            else:
                # The chain stops here on purpose. A non-GOOD verdict means
                # the numbers predict would produce cannot be trusted, so it
                # is not run at all.
                self.auto_chain = False
                self.var_status.set(f"Stopped: compare returned {code_}")
                self.log(f"[gui] auto: STOPPED - verdict {code_}, predict not "
                         f"run.\n", "err")
                self._save_session_result()

    # =====================================================================
    # Predict
    # =====================================================================
    def on_predict(self):
        # Belt and braces: the button is already disabled unless this holds.
        if not (self.verdict and self.verdict.get("ok_to_predict")):
            return
        py = self.var_python.get().strip() or sys.executable
        cmd = [py, "-u", self.infer, "predict",
               "--baseline"] + self._baselines() + [
               "--anomaly", self.nail_csv,
               "--model", self.var_model.get().strip(),
               "--origin", self._origin_offset()[0],
               "--json"]
        self._persist()
        self._run(cmd, "Predict", "predict", True, env=self._dev_env())

    def _after_predict(self, stdout, stderr, code):
        data = self._extract_json(stdout)
        if data is None:
            self.var_status.set("Predict produced no readable JSON")
            messagebox.showerror(
                APP_TITLE,
                f"Predict exited {code} without valid JSON output.\n\n"
                f"{(stderr or stdout or '').strip()[:600]}")
            return
        if not data.get("ok", False):
            err = data.get("error") or "predict reported failure."
            # Clear the panel first: leaving the previous run's coordinates on
            # screen after a failure is exactly the kind of confident-looking
            # nonsense this GUI exists to prevent.
            self.predict_json = None
            self._render_prediction(None)
            self._draw_plots()
            self.var_status.set("Predict failed")
            messagebox.showerror(APP_TITLE, str(err))
            return

        self.predict_json = data
        self.state = RESULT
        self._render_prediction(data)
        self._draw_plots()
        self.var_status.set("Prediction complete")
        self.nb.select(self.tab_result)
        if self.auto_chain:
            self.auto_chain = False
        self._save_session_result()

    # =====================================================================
    # Rendering
    # =====================================================================
    def _render_verdict(self, verdict, error=None):
        if error:
            fg, bg = VERDICT_COLOURS["NO_TRANSFER"]
            self.lbl_verdict.configure(text=str(error))
            self.lbl_metrics.configure(text="")
        elif not verdict:
            fg, bg = NEUTRAL
            self.lbl_verdict.configure(text="No comparison run yet.")
            self.lbl_metrics.configure(text="")
        else:
            # Branch on the code; show the text.
            fg, bg = VERDICT_COLOURS.get(verdict.get("code"), NEUTRAL)
            self.lbl_verdict.configure(text=verdict.get("text", ""))
            self.lbl_metrics.configure(text=self._metrics_line())

        for w in (self.verdict_frame, self.lbl_verdict, self.lbl_metrics):
            w.configure(bg=bg)
        self.lbl_verdict.configure(fg=fg)
        self.lbl_metrics.configure(fg=fg)

    def _metrics_line(self):
        """Operator-facing wording: 'correlation coefficient' means nothing."""
        d = self.compare_json or {}
        comp = d.get("comparison") or {}
        best = comp.get("best") or {}
        meas = d.get("measured") or {}
        # Signal-over-drift is checked before shape, so surface it first: a
        # drifting rig can score a convincing pattern match.
        sod = meas.get("signal_over_drift")
        nb = meas.get("n_baselines")
        if sod is not None:
            drift = (f"signal vs your own drift {fmt(sod, 2)}x "
                     f"(needs 3.0x; from {nb} bracketing baselines)      ")
        elif nb in (None, 1):
            drift = ("single baseline - drift could not be measured, so the "
                     "noise-floor check is unavailable.      ")
        else:
            drift = ""

        if not best:
            return (drift + f"{meas.get('n_pairs', '--')} pairs measured. "
                    "No estimated position was given, so the physics could not "
                    "be checked.")
        return (drift +
                f"pattern match {fmt(best.get('r'))} (1.00 is perfect)      "
                f"magnitude ratio {fmt(best.get('scale'))} (1.00 is perfect)"
                f"      nearest simulated case "
                f"{fmt(best.get('label_distance_mm'))} mm away      "
                f"{meas.get('n_pairs', '--')} pairs")

    def _save_session_result(self):
        """Write the run to the session folder: full JSON plus a readable
        summary. Saved for a stopped run too - a session that failed its
        physics check is exactly the one worth being able to look back at."""
        if not self.session_dir or not os.path.isdir(self.session_dir):
            return
        nominal, _err = self._nominal()
        oname, ox, oy = self._origin_offset()
        pred = (self.predict_json or {}).get("prediction") or {}
        pred_pcb = (self.predict_json or {}).get("prediction_pcb_frame") or {}
        meas = (self.compare_json or {}).get("measured") or {}

        payload = {
            "session": os.path.basename(self.session_dir),
            "saved": datetime.now().isoformat(timespec="seconds"),
            "frame": {"origin": oname, "origin_x_mm": ox, "origin_y_mm": oy},
            "operator_estimate": (
                {"x_mm": nominal[0], "y_mm": nominal[1], "z_tip_mm": nominal[2],
                 "frame": oname} if nominal else None),
            "captures": {
                "baseline_a": self.base_csv,
                "anomaly": self.nail_csv,
                "baseline_b": self.base2_csv,
            },
            "verdict": self.verdict,
            "signal_over_drift": meas.get("signal_over_drift"),
            "n_baselines": meas.get("n_baselines"),
            "prediction": pred or None,
            "prediction_pcb_frame": pred_pcb or None,
            "warnings": (self.predict_json or {}).get("warnings") or [],
            "compare_json": self.compare_json,
            "predict_json": self.predict_json,
        }
        jpath = os.path.join(self.session_dir, "session_result.json")
        tpath = os.path.join(self.session_dir, "session_summary.txt")
        try:
            with open(jpath, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)

            v = self.verdict or {}
            lines = [
                f"SpongeNet session {payload['session']}",
                f"saved {payload['saved']}",
                "",
                f"verdict          {v.get('code', '?')}",
                f"                 {v.get('text', '')}",
                f"signal vs drift  {fmt(meas.get('signal_over_drift'))}x "
                f"(needs {MIN_SOD:.1f}x) from "
                f"{meas.get('n_baselines', '?')} baselines",
                "",
                f"baseline A       {os.path.basename(self.base_csv or '-')}",
                f"anomaly          {os.path.basename(self.nail_csv or '-')}",
                f"baseline B       {os.path.basename(self.base2_csv or '-')}",
                "",
            ]
            if nominal:
                lines.append(f"your estimate    x {nominal[0]:+.2f}  "
                             f"y {nominal[1]:+.2f}  depth {nominal[2]:.2f}  "
                             f"({oname} frame)")
            if pred:
                lines += [
                    f"PREDICTION       x {fmt(pred.get('x_mm'))}  "
                    f"y {fmt(pred.get('y_mm'))}  "
                    f"depth {fmt(pred.get('z_tip_mm'))}   ({oname} frame)",
                    f"  PCB frame      x {fmt(pred_pcb.get('x_mm'))}  "
                    f"y {fmt(pred_pcb.get('y_mm'))}",
                ]
            else:
                lines.append("PREDICTION       not run - compare did not pass")
            for w in payload["warnings"]:
                lines.append(f"WARNING          {w}")
            lines += ["", "Accuracy figures quoted by the model are SIMULATION "
                          "numbers and hold only if the verdict was GOOD."]
            with open(tpath, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
            self.log(f"[gui] saved {os.path.basename(jpath)} and "
                     f"{os.path.basename(tpath)} to the session folder\n", "ok")
        except Exception as exc:
            self.log(f"[gui] could not write session files: {exc}\n", "err")

    # =====================================================================
    # Pinned results
    # =====================================================================
    def on_pin_result(self):
        pt = self._plot_point()
        if pt is None:
            messagebox.showinfo(
                APP_TITLE,
                "There is nothing safe to pin. Either no prediction has run, "
                "or the signal was at the noise floor and the coordinates were "
                "withheld.")
            return
        label = str(len(self.pins) + 1)
        src = os.path.basename(self.nail_csv) if self.nail_csv else ""
        self.pins.append({"label": label, "pcb": pt, "anomaly": src})
        oname, ox, oy = self._origin_offset()
        self.log(f"[gui] pinned #{label}: PCB ({pt[0]:+.2f}, {pt[1]:+.2f}, "
                 f"depth {pt[2]:.2f})"
                 + (f"  = ({pt[0]-ox:+.2f}, {pt[1]-oy:+.2f}) from {oname}"
                    if oname != "PCB" else "") + "\n", "ok")
        self._update_displacement()
        self._draw_plots()
        self._refresh_state()

    def on_clear_pins(self):
        self.pins = []
        self.lbl_disp.configure(text="")
        self._draw_plots()
        self._refresh_state()

    def _update_displacement(self):
        """Distance between the last two pinned positions.

        Systematic frame errors - a mis-registered origin, a constant model
        bias - are identical in both runs and cancel here. So this number can
        be checked against a ruler even when absolute accuracy cannot.
        """
        if len(self.pins) < 2:
            self.lbl_disp.configure(text="")
            return
        a, b = self.pins[-2]["pcb"], self.pins[-1]["pcb"]
        dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        lateral = math.hypot(dx, dy)
        d3 = math.sqrt(dx * dx + dy * dy + dz * dz)
        self.lbl_disp.configure(
            text=(f"#{self.pins[-2]['label']} -> #{self.pins[-1]['label']}:  "
                  f"Δx {dx:+.2f}   Δy {dy:+.2f}   "
                  f"Δdepth {dz:+.2f} mm   |   "
                  f"moved {lateral:.2f} mm across the board, {d3:.2f} mm in 3D"))

    def _origin_offset(self):
        """(name, ox, oy) for the display frame currently selected.

        A frame mix-up is invisible: every point lands somewhere plausible,
        just uniformly displaced. So the canvas converts everything to the PCB
        frame - the one the board outline is drawn in - before plotting.
        """
        name = (self.var_origin.get() or DEFAULT_ORIGIN).strip()
        if name in ("", "PCB", "pcb", "none", "NONE"):
            return "PCB", 0.0, 0.0
        for xm, ym, nm in list(self.sources) + list(self.detectors):
            if nm == name:
                return name, xm, ym
        return "PCB", 0.0, 0.0          # unknown name: fail to the safe frame

    def _to_pcb(self, x, y):
        _n, ox, oy = self._origin_offset()
        return x + ox, y + oy

    def _tiny_signal(self, data):
        return any(str(w).upper().startswith("TINY_SIGNAL")
                   for w in (data.get("warnings") or []))

    def _render_prediction(self, data):
        if not data:
            self.lbl_coords.configure(text="--", fg="#111")
            self.lbl_accuracy.configure(text="")
            self.lbl_warn.configure(text="")
            return

        p = data.get("prediction") or {}
        acc = data.get("accuracy_reference") or {}
        warns = [str(w) for w in (data.get("warnings") or [])]
        tiny = self._tiny_signal(data)

        if tiny:
            # Numbers here are meaningless and must not look authoritative.
            self.lbl_coords.configure(
                text="coordinates withheld - signal at the noise floor",
                fg="#9a9a9a")
            self.lbl_accuracy.configure(text="")
        else:
            # Show BOTH frames, each labelled. A prediction quoted without its
            # frame is how a constant offset gets mistaken for a bias.
            origin = (data.get("origin") or {}).get("name") or "PCB"
            pcb = data.get("prediction_pcb_frame")
            line = (f"x {fmt(p.get('x_mm'))} mm     "
                    f"y {fmt(p.get('y_mm'))} mm     "
                    f"depth {fmt(p.get('z_tip_mm'))} mm below the surface")
            if origin != "PCB":
                line += f"      (measured from {origin})"
            if pcb:
                line += (f"\nPCB frame:  x {fmt(pcb.get('x_mm'))} mm     "
                         f"y {fmt(pcb.get('y_mm'))} mm")
            self.lbl_coords.configure(text=line, fg="#111")
            self.lbl_accuracy.configure(
                text=(f"typical error  ±{fmt(acc.get('x_mm'))} mm in x,  "
                      f"±{fmt(acc.get('y_mm'))} mm in y,  "
                      f"±{fmt(acc.get('z_tip_mm'))} mm in depth  "
                      f"({fmt(acc.get('euclidean_mm'))} mm overall).  "
                      f"{acc.get('basis', '')}.  {acc.get('caveat', '')}"))

        self.lbl_warn.configure(text="\n".join(warns) if warns else "")

    # =====================================================================
    # Two-panel plot: top-down x-y, and depth elevation
    # =====================================================================
    def _plot_point(self):
        """The point to draw, in PCB coordinates, or None if untrustworthy.

        IMPORTANT: `prediction` is expressed in the --origin frame (D30 by
        default), while the board outline is drawn in PCB coordinates. Plotting
        `prediction` directly puts the marker off the board by the D30 offset.
        `prediction_pcb_frame` is the model's native output and is what belongs
        on the canvas.
        """
        d = self.predict_json
        if not d or not d.get("ok"):
            return None
        if self._tiny_signal(d):
            return None
        p = d.get("prediction_pcb_frame")
        if not p:
            # Older schema: `prediction` was already the PCB frame.
            p = d.get("prediction") or {}
        try:
            return (float(p["x_mm"]), float(p["y_mm"]), float(p["z_tip_mm"]))
        except (KeyError, TypeError, ValueError):
            return None

    def _draw_plots(self):
        c = self.canvas
        c.delete("all")
        W, H = c.winfo_width(), c.winfo_height()
        if W < 80 or H < 80:
            return
        half = W / 2
        self._draw_topdown(0, 0, half, H)
        c.create_line(half, 8, half, H - 8, fill="#dddddd")
        self._draw_side(half, 0, half, H)

    def _xy_bounds(self):
        xs = [p[0] for p in self.detectors + self.sources] or [-23.75, 13.75]
        ys = [p[1] for p in self.detectors + self.sources] or [-21.5, 21.5]
        return min(xs) - 4, max(xs) + 4, min(ys) - 4, max(ys) + 4

    def _draw_topdown(self, ox, oy, w, h):
        c = self.canvas
        m = 34
        x0, x1, y0, y1 = self._xy_bounds()
        pw, ph = w - 2 * m, h - 2 * m
        if pw <= 10 or ph <= 10:
            return
        s = min(pw / (x1 - x0), ph / (y1 - y0))     # keep the board square
        cx, cy = ox + w / 2, oy + h / 2

        def to_px(xm, ym):
            return (cx + (xm - (x0 + x1) / 2) * s,
                    cy - (ym - (y0 + y1) / 2) * s)   # +y up

        c.create_text(ox + w / 2, oy + 14, text="Top view  (looking down)",
                      font=("Segoe UI", 9, "bold"), fill="#333")

        a = to_px(x0, y1)
        b = to_px(x1, y0)
        c.create_rectangle(a[0], a[1], b[0], b[1], outline="#c9c9c9",
                           dash=(3, 3))

        z = to_px(0, 0)
        c.create_line(a[0], z[1], b[0], z[1], fill="#eeeeee")
        c.create_line(z[0], a[1], z[0], b[1], fill="#eeeeee")

        oname, oxm, oym = self._origin_offset()
        for xm, ym, name in self.sources:            # lit 850 nm LEDs
            px, py = to_px(xm, ym)
            if name == oname:
                # The reference optode: everything the operator reads is
                # measured from here, so make it unmistakable.
                c.create_oval(px - 9, py - 9, px + 9, py + 9, outline="#7a1fa2",
                              width=2)
                c.create_line(px - 12, py, px + 12, py, fill="#7a1fa2")
                c.create_line(px, py - 12, px, py + 12, fill="#7a1fa2")
                c.create_text(px, py - 17, text=f"{name}  (0,0)",
                              font=("Segoe UI", 8, "bold"), fill="#7a1fa2")
            c.create_rectangle(px - 3, py - 3, px + 3, py + 3,
                               fill="#f0a500", outline="#a37200")
        for xm, ym, name in self.detectors:
            px, py = to_px(xm, ym)
            c.create_oval(px - 3, py - 3, px + 3, py + 3,
                          fill="#2f6fb0", outline="#1d456e")

        c.create_text(ox + 8, oy + h - 24, anchor="w", font=("Segoe UI", 8),
                      fill="#777",
                      text="■ source (850 nm)   ● detector")
        c.create_text(ox + 8, oy + h - 12, anchor="w", font=("Segoe UI", 8),
                      fill="#777", text="x across board / y along board (mm)")

        # estimate, if the operator gave one
        nom, err = self._nominal()
        if nom and not err:
            # Typed in the display frame; the board is drawn in PCB coords.
            nx, ny = self._to_pcb(nom[0], nom[1])
            px, py = to_px(nx, ny)
            c.create_oval(px - 6, py - 6, px + 6, py + 6, outline="#999999",
                          dash=(2, 2))
            c.create_text(px, py - 12, text="your estimate",
                          font=("Segoe UI", 7), fill="#999999")

        # Pinned positions, and the path between them.
        if self.pins:
            prev = None
            for pin in self.pins:
                qx, qy = to_px(pin["pcb"][0], pin["pcb"][1])
                if prev is not None:
                    c.create_line(prev[0], prev[1], qx, qy, fill="#1b4f8a",
                                  width=1, dash=(4, 3))
                c.create_oval(qx - 6, qy - 6, qx + 6, qy + 6, fill="#dbe7f5",
                              outline="#1b4f8a", width=2)
                c.create_text(qx, qy, text=pin["label"],
                              font=("Segoe UI", 8, "bold"), fill="#1b4f8a")
                prev = (qx, qy)

        pt = self._plot_point()
        if pt:
            px, py = to_px(pt[0], pt[1])
            c.create_line(px - 11, py, px + 11, py, fill="#c62828", width=2)
            c.create_line(px, py - 11, px, py + 11, fill="#c62828", width=2)
            c.create_oval(px - 4, py - 4, px + 4, py + 4, fill="#c62828",
                          outline="")
            # Label in the frame the operator is reading elsewhere.
            lx, ly = pt[0] - oxm, pt[1] - oym
            label = (f"({lx:+.1f}, {ly:+.1f}) from {oname}"
                     if oname != "PCB" else f"({pt[0]:+.1f}, {pt[1]:+.1f}) PCB")
            c.create_text(px + 8, py - 12, anchor="w", text=label,
                          font=("Segoe UI", 9, "bold"), fill="#c62828")
        else:
            c.create_text(ox + w / 2, oy + h / 2 + 4, text="",
                          font=("Segoe UI", 9))

    def _draw_side(self, ox, oy, w, h):
        c = self.canvas
        m = 40
        x0, x1, _, _ = self._xy_bounds()
        left, right = ox + m, ox + w - m
        top, bottom = oy + m, oy + h - m
        if right - left < 20 or bottom - top < 20:
            return

        # depth gets its own colour - the operator's question is "how deep"
        DEPTH = "#6a3d9a"
        zmax = Z_MAX_MM + 3

        def to_px(xm, zmm):
            return (left + (xm - x0) / (x1 - x0) * (right - left),
                    top + (zmm / zmax) * (bottom - top))

        c.create_text(ox + w / 2, oy + 14, text="Side view  (depth)",
                      font=("Segoe UI", 9, "bold"), fill="#333")

        # foam block + top surface
        c.create_rectangle(left, top, right, bottom, fill="#fbf7ef",
                           outline="#e0d8c8")
        c.create_line(left, top, right, top, fill="#333", width=2)
        c.create_text(right, top - 8, anchor="e", text="top surface (z = 0)",
                      font=("Segoe UI", 8), fill="#333")

        for zt in range(0, int(zmax) + 1, 5):
            _, py = to_px(x0, zt)
            c.create_line(left - 4, py, left, py, fill=DEPTH)
            c.create_text(left - 7, py, anchor="e", text=str(zt),
                          font=("Segoe UI", 8), fill=DEPTH)
        c.create_text(left - 7, top - 16, anchor="e", text="depth\n(mm)",
                      font=("Segoe UI", 8, "bold"), fill=DEPTH,
                      justify="right")

        # the band the model was trained on
        _, yA = to_px(x0, Z_MIN_MM)
        _, yB = to_px(x0, Z_MAX_MM)
        c.create_rectangle(left, yA, right, yB, outline="", fill="#f2ecfa")
        c.create_text(right - 4, yB - 8, anchor="e",
                      text=f"trained range {Z_MIN_MM:.0f}-{Z_MAX_MM:.0f} mm",
                      font=("Segoe UI", 8), fill=DEPTH)
        c.create_line(left, top, right, top, fill="#333", width=2)

        c.create_text(ox + w / 2, bottom + 16, text="x across board (mm)",
                      font=("Segoe UI", 8), fill="#777")

        for pin in self.pins:
            qx, qy = to_px(pin["pcb"][0], pin["pcb"][2])
            _, qy0 = to_px(pin["pcb"][0], 0)
            c.create_line(qx, qy0, qx, qy, fill="#1b4f8a", width=1, dash=(3, 3))
            c.create_oval(qx - 5, qy - 5, qx + 5, qy + 5, fill="#dbe7f5",
                          outline="#1b4f8a", width=2)
            c.create_text(qx, qy, text=pin["label"],
                          font=("Segoe UI", 7, "bold"), fill="#1b4f8a")

        pt = self._plot_point()
        if pt:
            px, py = to_px(pt[0], pt[2])
            _, py0 = to_px(pt[0], 0)
            c.create_line(px, py0, px, py, fill="#c62828", width=3)
            c.create_oval(px - 5, py - 5, px + 5, py + 5, fill="#c62828",
                          outline="")
            c.create_text(px + 9, py, anchor="w",
                          text=f"tip {pt[2]:.1f} mm deep",
                          font=("Segoe UI", 9, "bold"), fill="#c62828")
            if pt[2] < Z_MIN_MM or pt[2] > Z_MAX_MM:
                c.create_text(ox + w / 2, bottom - 6,
                              text="outside the trained depth range",
                              font=("Segoe UI", 8, "bold"), fill="#a32219")

    # =====================================================================
    def _setup_dev_placeholders(self):
        """Give dev mode a dataset/model path that exists.

        The stubs still check their inputs are on disk, so path plumbing is
        genuinely exercised - these just stand in for artefacts that live
        outside the repo.
        """
        os.makedirs(DEVTOOLS_DIR, exist_ok=True)
        for var, name in ((self.var_npz, "DEV_placeholder_dataset.npz"),
                          (self.var_model, "DEV_placeholder_model.pt")):
            path = os.path.join(DEVTOOLS_DIR, name)
            if not os.path.exists(path):
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write("_DEV_SIMULATED_ placeholder. Not a real "
                             "artefact. Used only by inference_gui.py --dev.\n")
            var.set(path)

    def _persist(self):
        if self.dev:
            return          # never let a stub session overwrite real settings
        s = self.settings
        s.python = self.var_python.get().strip()
        s.port = self.var_port.get().strip()
        s.npz = self.var_npz.get().strip()
        s.model = self.var_model.get().strip()
        s.nom_x, s.nom_y, s.nom_z = (self.var_nx.get().strip(),
                                     self.var_ny.get().strip(),
                                     self.var_nz.get().strip())
        s.retries = str(self._max_attempts())
        s.origin = self.var_origin.get().strip() or DEFAULT_ORIGIN
        s.save()

    def on_close(self):
        self._cancelled = True
        self.retrying = False        # stops any pending retry tick
        if (self.busy or self.retrying) and not messagebox.askyesno(
                APP_TITLE, "A run is still in progress. Stop it and quit?"):
            return
        if self.proc is not None:
            try:
                self.proc.kill()
            except Exception:
                pass
        self._persist()
        self.destroy()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    dev = "--dev" in argv
    if "--help" in argv or "-h" in argv:
        print(__doc__)
        print("Options:\n"
              "  --dev   drive stub tools instead of the real ones, for GUI\n"
              "          development without hardware. Writes only to\n"
              "          data/_dev/ and never touches a serial port.\n")
        return 0
    InferenceGUI(dev=dev).mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
