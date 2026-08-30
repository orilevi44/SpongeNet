#!/usr/bin/env python3
"""
SpongeNet Live - blind capture-to-prediction app
================================================

Three buttons, one answer:

    Baseline A  ->  Anomaly  ->  Baseline B  ->  (blind prediction)

WHY BLIND WORKS HERE
--------------------
`predict` takes no --nominal and never has. The model sees only the measured
dOD vector, so the coordinates were always blind. What --nominal feeds is
`compare`, which checks whether the SIMULATION the network was trained on
matches this rig - and it needs a position to look up neighbours near.

That created a catch-22: compare needs the true position, so running it first
makes a blind protocol impossible. This app inverts the order. Predict first,
record the answer, then optionally supply ground truth and let compare judge -
after the fact - whether that answer was ever meaningful.

WHAT REPLACES THE COMPARE GATE
------------------------------
Two checks need no ground truth and are applied here:

  TINY_SIGNAL  median |dOD| at the noise floor -> coordinates are withheld
  LOW_MARGIN   signal < 3x the drift measured between YOUR OWN two baselines
               -> coordinates shown, flagged, not to be acted on

And one thing is deliberately withheld until compare has passed: the model's
simulated accuracy figures. A coordinate carrying "+-0.55 mm" reads as
measured truth; those numbers hold only if the physics transferred, which is
exactly what has not been established yet. Until then the result is labelled
UNVALIDATED.

Run:  python host/spongenet_live_app.py          (add --dev for stub tools)
"""

import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk

import _app_base   # tk.Tk standalone, tk.Toplevel when hosted by spongenet_app
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

# Shared, already-tested pieces. inference_gui defines no window at import.
from inference_gui import (          # noqa: E402
    REPO_ROOT, DATA_LOGGER, INFER, STUB_LOGGER, STUB_INFER,
    FRAMES, MIN_SOD, DEFAULT_ORIGIN, VERDICT_COLOURS,
    Settings, load_optodes, fmt,
)

try:
    from serial.tools import list_ports          # type: ignore
except Exception:
    list_ports = None

APP_TITLE = "SpongeNet Live"
STEP_TAGS = ("baselineA", "anomaly", "baselineB")
SECONDS_PER_FRAME_GUESS = 2.0        # only until the first frame times itself
DEFAULT_RETRIES = 3
RETRY_DELAY_S = 3
Z_MIN_MM, Z_MAX_MM = 4.0, 22.0


class LiveApp(_app_base.base()):

    def __init__(self, dev=False):
        super().__init__()
        self.dev = bool(dev)
        self.title(APP_TITLE + ("   [DEV - SIMULATED]" if self.dev else ""))
        self.geometry("1040x860")
        self.minsize(900, 720)

        self.logger = STUB_LOGGER if self.dev else DATA_LOGGER
        self.infer = STUB_INFER if self.dev else INFER
        self.settings = Settings().load()
        self.detectors, self.sources = load_optodes()

        # --- run state ----------------------------------------------------
        self.session_dir = None
        self.captures = {}            # tag -> csv path
        self.predict_json = None
        self.compare_json = None
        self.proc = None
        self.q = queue.Queue()
        self.busy = False
        self.attempt = 0
        self.retrying = False
        self._retry_job = None
        self._cancelled = False
        self._pending_step = None

        # --- progress -----------------------------------------------------
        self.frames_done = 0
        self.t_start = None
        self.sec_per_frame = SECONDS_PER_FRAME_GUESS

        # --- tk vars ------------------------------------------------------
        self.var_port = tk.StringVar(value=self.settings.port)
        self.var_model = tk.StringVar(value=self.settings.model)
        self.var_npz = tk.StringVar(value=self.settings.npz)
        self.var_status = tk.StringVar(value="Ready")
        self.var_session = tk.StringVar(value="(a session starts on step 1)")
        self.var_progress = tk.DoubleVar(value=0.0)
        self.var_eta = tk.StringVar(value="")
        self.var_tx = tk.StringVar(value="")
        self.var_ty = tk.StringVar(value="")
        self.var_tz = tk.StringVar(value="")

        self._build_ui()
        if self.dev:
            self._dev_placeholders()
        self._refresh()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(80, self._drain)

    # ==================================================================
    # UI
    # ==================================================================
    def _build_ui(self):
        if self.dev:
            bar = tk.Frame(self, bg="#7a1fa2")
            bar.pack(fill="x")
            tk.Label(bar, bg="#7a1fa2", fg="white",
                     font=("Segoe UI", 10, "bold"),
                     text="DEV MODE - stub tools, no hardware, numbers are "
                          "fabricated.").pack(pady=3)

        setup = ttk.Frame(self)
        setup.pack(fill="x", padx=10, pady=(8, 0))
        ttk.Label(setup, text="Port").pack(side="left")
        self.cmb_port = ttk.Combobox(setup, textvariable=self.var_port, width=10)
        self.cmb_port.pack(side="left", padx=(4, 10))
        ttk.Label(setup, text="Model").pack(side="left")
        ttk.Entry(setup, textvariable=self.var_model).pack(
            side="left", fill="x", expand=True, padx=4)
        ttk.Button(setup, text="...", width=3,
                   command=lambda: self._browse(self.var_model, "Model",
                                                "*.pt *.pth")).pack(side="left")
        ttk.Label(setup, text="  Dataset").pack(side="left")
        ttk.Entry(setup, textvariable=self.var_npz, width=24).pack(side="left",
                                                                   padx=4)
        ttk.Button(setup, text="...", width=3,
                   command=lambda: self._browse(self.var_npz, "Dataset",
                                                "*.npz")).pack(side="left")
        self._refresh_ports()

        # ---------------- the three steps ----------------
        steps = ttk.LabelFrame(self, text="Capture")
        steps.pack(fill="x", padx=10, pady=8)

        row = ttk.Frame(steps)
        row.pack(fill="x", padx=8, pady=(10, 4))
        self.buttons = []
        for i, (label, hint) in enumerate((
                ("1.  Baseline A", "empty block, enclosure closed"),
                ("2.  Anomaly", "nail inserted"),
                ("3.  Baseline B", "nail removed, nothing else moved"))):
            col = ttk.Frame(row)
            col.pack(side="left", padx=6)
            b = ttk.Button(col, text=label, width=20,
                           command=lambda n=i: self.on_step(n))
            b.pack()
            ttk.Label(col, text=hint, foreground="#777",
                      font=("Segoe UI", 8)).pack()
            self.buttons.append(b)
        ttk.Button(row, text="Reset", width=8,
                   command=self.on_reset).pack(side="right", padx=6)

        prog = ttk.Frame(steps)
        prog.pack(fill="x", padx=8, pady=(6, 4))
        self.pbar = ttk.Progressbar(prog, maximum=FRAMES,
                                    variable=self.var_progress)
        self.pbar.pack(side="left", fill="x", expand=True)
        ttk.Label(prog, textvariable=self.var_eta, width=30,
                  font=("Consolas", 9)).pack(side="left", padx=8)
        self.btn_stop = ttk.Button(prog, text="Stop", width=7,
                                   command=self.on_stop, state="disabled")
        self.btn_stop.pack(side="left")

        ttk.Label(steps, textvariable=self.var_session, foreground="#666",
                  font=("Consolas", 8)).pack(anchor="w", padx=8, pady=(0, 8))

        # ---------------- result ----------------
        res = ttk.LabelFrame(self, text="Prediction")
        res.pack(fill="x", padx=10)
        self.lbl_flag = tk.Label(res, text="", anchor="w", justify="left",
                                 font=("Segoe UI", 9, "bold"), wraplength=980)
        self.lbl_flag.pack(fill="x", padx=10, pady=(8, 0))
        self.lbl_coords = tk.Label(res, text="-", anchor="w", justify="left",
                                   font=("Consolas", 15, "bold"), fg="#111")
        self.lbl_coords.pack(fill="x", padx=10, pady=2)
        self.lbl_notes = tk.Label(res, text="", anchor="w", justify="left",
                                  fg="#555", font=("Segoe UI", 9),
                                  wraplength=980)
        self.lbl_notes.pack(fill="x", padx=10, pady=(0, 8))

        # ---------------- board ----------------
        cf = ttk.LabelFrame(self, text="Board")
        cf.pack(fill="both", expand=True, padx=10, pady=8)
        self.canvas = tk.Canvas(cf, bg="white", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=4, pady=4)
        self.canvas.bind("<Configure>", lambda _e: self._draw())

        # ---------------- analysis ----------------
        an = ttk.LabelFrame(self, text="Analysis (optional - after the "
                                       "prediction, not before)")
        an.pack(fill="x", padx=10, pady=(0, 6))
        r = ttk.Frame(an)
        r.pack(fill="x", padx=8, pady=6)
        ttk.Label(r, text="True position, measured from "
                          f"{DEFAULT_ORIGIN}:").pack(side="left")
        for lab, var in (("x", self.var_tx), ("y", self.var_ty),
                         ("depth", self.var_tz)):
            ttk.Label(r, text=f"  {lab}").pack(side="left")
            ttk.Entry(r, textvariable=var, width=7).pack(side="left", padx=2)
        self.btn_an = ttk.Button(r, text="Score this prediction",
                                 command=self.on_analyse, state="disabled")
        self.btn_an.pack(side="left", padx=10)
        self.lbl_an = tk.Label(an, text="", anchor="w", justify="left",
                               font=("Segoe UI", 9), wraplength=980)
        self.lbl_an.pack(fill="x", padx=10, pady=(0, 8))

        # ---------------- log ----------------
        self.log_shown = tk.BooleanVar(value=False)
        logbar = ttk.Frame(self)
        logbar.pack(fill="x", padx=10)
        ttk.Button(logbar, text="Show / hide log", width=16,
                   command=self._toggle_log).pack(side="left", pady=2)
        ttk.Label(logbar, textvariable=self.var_status,
                  font=("Segoe UI", 9, "bold")).pack(side="right", padx=6)

        self.logframe = ttk.Frame(self)
        self.txt = tk.Text(self.logframe, height=10, wrap="none", bg="#111418",
                           fg="#e6e6e6", font=("Consolas", 9))
        ys = ttk.Scrollbar(self.logframe, orient="vertical",
                           command=self.txt.yview)
        self.txt.configure(yscrollcommand=ys.set)
        self.txt.pack(side="left", fill="both", expand=True)
        ys.pack(side="right", fill="y")
        for tag, col in (("ok", "#5dd47f"), ("err", "#ff7b72"),
                         ("warn", "#e3c15a"), ("meta", "#8a8f98"),
                         ("cmd", "#5fb0ff")):
            self.txt.tag_config(tag, foreground=col)
        self.txt.configure(state="disabled")

    def _toggle_log(self):
        if self.log_shown.get():
            self.logframe.pack_forget()
        else:
            self.logframe.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        self.log_shown.set(not self.log_shown.get())

    def _browse(self, var, title, pattern):
        p = filedialog.askopenfilename(
            title=title, filetypes=[(title, pattern), ("All files", "*.*")])
        if p:
            var.set(os.path.normpath(p))
            self._persist()

    def _refresh_ports(self):
        ports = []
        if list_ports is not None:
            try:
                ports = [p.device for p in list_ports.comports()]
            except Exception:
                ports = []
        self.cmb_port["values"] = ports or [self.var_port.get() or "COM14"]

    def log(self, text, tag=None):
        self.txt.configure(state="normal")
        self.txt.insert("end", text, tag or ())
        self.txt.see("end")
        self.txt.configure(state="disabled")

    # ==================================================================
    # State
    # ==================================================================
    def _step_index(self):
        for i, tag in enumerate(STEP_TAGS):
            if tag not in self.captures:
                return i
        return 3

    def _refresh(self):
        free = not (self.busy or self.retrying)
        step = self._step_index()
        for i, b in enumerate(self.buttons):
            b.configure(state="normal" if (free and i == step) else "disabled")
        self.btn_stop.configure(state="disabled" if free else "normal")
        self.btn_an.configure(
            state="normal" if (free and self.predict_json
                               and self.var_npz.get().strip()) else "disabled")
        self.var_session.set(
            f"session: {os.path.basename(self.session_dir)}"
            if self.session_dir else "(a session starts on step 1)")

    def on_reset(self):
        if self.busy or self.retrying:
            return
        self.session_dir = None
        self.captures = {}
        self.predict_json = self.compare_json = None
        self.lbl_flag.configure(text="", bg=self.cget("bg"))
        self.lbl_coords.configure(text="-", fg="#111")
        self.lbl_notes.configure(text="")
        self.lbl_an.configure(text="")
        self.var_progress.set(0)
        self.var_eta.set("")
        self.log("\n[gui] --- reset ---\n", "meta")
        self._draw()
        self._refresh()

    def _new_session(self):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = os.path.join(REPO_ROOT, "data", f"Session_{stamp}")
        path, n = base, 2
        while os.path.exists(path):
            path, n = f"{base}_{n}", n + 1
        os.makedirs(path)
        self.session_dir = path
        self.log(f"\n[gui] === session {os.path.basename(path)} ===\n", "ok")
        return path

    # ==================================================================
    # Capture
    # ==================================================================
    def on_step(self, index):
        if self.busy or self.retrying:
            return
        if index != self._step_index():
            return
        if not self.session_dir:
            try:
                self._new_session()
            except Exception as exc:
                messagebox.showerror(APP_TITLE, f"Could not create the "
                                                f"session folder:\n{exc}")
                return
        self._pending_step = index
        self._cancelled = False
        self._start_capture(index, attempt=1)

    def _start_capture(self, index, attempt):
        port = self.var_port.get().strip()
        if not port:
            messagebox.showerror(APP_TITLE, "Set the serial port first.")
            return
        self._persist()
        self.attempt = attempt
        self.retrying = False
        self.frames_done = 0
        self.t_start = time.time()
        self.var_progress.set(0)
        tag = STEP_TAGS[index]
        # --quiet swaps the per-frame grid for one parseable line per frame,
        # which is what drives the progress bar. Dropout warnings still print.
        cmd = [self._python(), "-u",
               self.logger, "--port", port, "--out", self.session_dir,
               "--load-cal", "--quiet", "--frames", str(FRAMES), "--tag", tag]
        label = f"{tag} ({FRAMES} frames)"
        if attempt > 1:
            label += f"  [attempt {attempt}/{DEFAULT_RETRIES}]"
        self._run(cmd, label, "capture", False)

    def _run(self, cmd, label, kind, split_stderr):
        self.busy = True
        self._refresh()
        self.var_status.set(f"{label}...")
        self.log(f"\n[{datetime.now():%H:%M:%S}] === {label} ===\n", "meta")
        self.log("> " + subprocess.list2cmdline(cmd) + "\n", "cmd")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        env = None
        if self.dev:
            env = os.environ.copy()
            env.setdefault("SPONGENET_DEV_CAPTURE", "normal")
            env.setdefault("SPONGENET_DEV_PREDICT", "normal")
            env.setdefault("SPONGENET_DEV_VERDICT", "GOOD")
        try:
            self.proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE if split_stderr else subprocess.STDOUT,
                cwd=REPO_ROOT, env=env, text=True, bufsize=1,
                encoding="utf-8", errors="replace", creationflags=flags)
        except Exception as exc:
            self.log(f"[gui] launch failed: {exc}\n", "err")
            self.busy = False
            self._refresh()
            return
        threading.Thread(target=self._reader,
                         args=(self.proc, kind, split_stderr),
                         daemon=True).start()

    def _reader(self, proc, kind, split_stderr):
        out, err = [], []
        if split_stderr:
            def pump_err():
                try:
                    for line in proc.stderr:
                        err.append(line)
                        self.q.put(("line", (line, "err")))
                except Exception:
                    pass
            threading.Thread(target=pump_err, daemon=True).start()
        try:
            for line in proc.stdout:
                out.append(line)
                self.q.put(("line", (line, "meta" if split_stderr else None)))
        except Exception as exc:
            self.q.put(("line", (f"[gui] read error: {exc}\n", "err")))
        self.q.put(("done", (kind, proc.wait(), "".join(out), "".join(err))))

    FRAME_RE = re.compile(r"^frame\s+(\d+)\s*:")

    def _drain(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "line":
                    text, tag = payload
                    self._progress_from(text)
                    self.log(text, tag or self._classify(text))
                else:
                    self._finish(*payload)
        except queue.Empty:
            pass
        self.after(80, self._drain)

    def _progress_from(self, line):
        mt = self.FRAME_RE.match(line.strip())
        if not mt:
            if "[preflight]" in line:
                self.var_eta.set("checking link...")
            return
        self.frames_done = int(mt.group(1))
        self.var_progress.set(self.frames_done)
        if self.t_start and self.frames_done:
            elapsed = time.time() - self.t_start
            self.sec_per_frame = elapsed / self.frames_done
            left = max(0.0, (FRAMES - self.frames_done) * self.sec_per_frame)
            self.var_eta.set(f"frame {self.frames_done}/{FRAMES}  "
                             f"~{left:4.0f}s left")

    @staticmethod
    def _classify(line):
        low = line.lower()
        if "*** blocked:" in low or "error" in low or "traceback" in low:
            return "err"
        if "zero_dropped" in low:
            return "ok" if re.search(r"zero_dropped\s*==?\s*0\b", low) else "err"
        if "warn" in low or "[!!]" in low:
            return "warn"
        return None

    def _finish(self, kind, code, stdout, stderr):
        self.proc = None
        self.busy = False
        self.log(f"[exit {code}]\n", "ok" if code == 0 else "err")
        try:
            if kind == "capture":
                self._after_capture(stdout, code)
            elif kind == "predict":
                self._after_predict(stdout, stderr, code)
            elif kind == "compare":
                self._after_compare(stdout, stderr, code)
        finally:
            self._refresh()

    def on_stop(self):
        self._cancelled = True
        if self.retrying:
            self.retrying = False
            if self._retry_job:
                try:
                    self.after_cancel(self._retry_job)
                except Exception:
                    pass
                self._retry_job = None
            self.var_status.set("Cancelled")
            self._refresh()
        if self.proc is not None:
            try:
                self.proc.terminate()
            except Exception:
                pass

    def _after_capture(self, stdout, code):
        blocked = next((l.strip() for l in stdout.splitlines()
                        if "*** BLOCKED:" in l), None)
        path = None
        for line in stdout.splitlines():
            if "[done]" in line and "-> " in line:
                path = line.split("-> ", 1)[1].strip()

        if blocked or code != 0 or not path:
            reason = blocked or (f"exit code {code}" if code
                                 else "no output path reported")
            if blocked:
                self.log(blocked + "\n", "err")
            if not blocked and not path and code == 0:
                # Not noise - retrying cannot make the line appear.
                self.var_status.set("Capture gave no output path")
                messagebox.showerror(APP_TITLE, "The capture reported success "
                                                "but printed no '-> path'. "
                                                "See the log.")
                return
            if self.attempt < DEFAULT_RETRIES and not self._cancelled:
                self.retrying = True
                self._refresh()
                self.log(f"[gui] attempt {self.attempt}/{DEFAULT_RETRIES} "
                         f"failed: {reason}\n", "warn")

                def tick(rem):
                    if not self.retrying:
                        return
                    if rem <= 0:
                        self._retry_job = None
                        self.retrying = False
                        self._start_capture(self._pending_step,
                                            self.attempt + 1)
                        return
                    self.var_status.set(f"Attempt {self.attempt} failed - "
                                        f"retrying in {rem}s")
                    self._retry_job = self.after(1000, lambda: tick(rem - 1))
                tick(RETRY_DELAY_S)
                return
            self.retrying = False
            self.var_status.set("Capture failed")
            messagebox.showerror(
                APP_TITLE,
                f"{reason}\n\nTried {self.attempt} time(s). Check the link, "
                "and run the rig on battery to cut the 50 Hz pickup.")
            return

        if not os.path.isabs(path) and not re.match(r"^[A-Za-z]:[\\/]", path):
            path = os.path.join(REPO_ROOT, path)
        tag = STEP_TAGS[self._pending_step]
        self.captures[tag] = path
        self.var_progress.set(FRAMES)
        self.var_eta.set("done")
        self.log(f"[gui] {tag}: {os.path.basename(path)}\n", "ok")
        if self.attempt > 1:
            self.log(f"[gui] took {self.attempt} attempts - the link is "
                     f"marginal.\n", "warn")
        self.var_status.set(f"{tag} captured")

        if len(self.captures) == 3:
            self.var_status.set("Running blind prediction...")
            self.after(400, self._predict)

    # ==================================================================
    # Blind prediction
    # ==================================================================
    def _predict(self):
        model = self.var_model.get().strip()
        if not model:
            messagebox.showerror(APP_TITLE, "Set the model (.pt) first.")
            return
        # No --nominal exists for predict: this is blind by construction.
        cmd = [self._python(), "-u", self.infer, "predict",
               "--baseline", self.captures["baselineA"],
               self.captures["baselineB"],
               "--anomaly", self.captures["anomaly"],
               "--model", model,
               "--origin", DEFAULT_ORIGIN, "--json"]
        self._run(cmd, "Blind prediction", "predict", True)

    @staticmethod
    def _extract_json(text):
        text = (text or "").strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except Exception:
            i, j = text.find("{"), text.rfind("}")
            if i != -1 and j > i:
                try:
                    return json.loads(text[i:j + 1])
                except Exception:
                    return None
        return None

    def _after_predict(self, stdout, stderr, code):
        data = self._extract_json(stdout)
        if data is None:
            self.var_status.set("Predict produced no readable JSON")
            messagebox.showerror(APP_TITLE, (stderr or stdout or "")[:600])
            return
        if not data.get("ok"):
            self.predict_json = None
            self._render(None)
            messagebox.showerror(APP_TITLE, str(data.get("error")))
            return
        self.predict_json = data
        self._render(data)
        self._draw()
        self.var_status.set("Blind prediction complete - UNVALIDATED")
        self._save()

    def _warn_codes(self, data):
        return [str(w) for w in (data.get("warnings") or [])]

    def _has(self, data, code):
        return any(w.upper().startswith(code) for w in self._warn_codes(data))

    def _point(self):
        """PCB-frame point to plot, or None when it must not be shown."""
        d = self.predict_json
        if not d or not d.get("ok") or self._has(d, "TINY_SIGNAL"):
            return None
        p = d.get("prediction_pcb_frame") or d.get("prediction") or {}
        try:
            return float(p["x_mm"]), float(p["y_mm"]), float(p["z_tip_mm"])
        except (KeyError, TypeError, ValueError):
            return None

    def _render(self, data):
        if not data:
            self.lbl_flag.configure(text="", bg=self.cget("bg"))
            self.lbl_coords.configure(text="-", fg="#111")
            self.lbl_notes.configure(text="")
            return

        warns = self._warn_codes(data)
        meas = data.get("measured") or {}
        sod = meas.get("signal_over_drift")
        p = data.get("prediction") or {}
        pcb = data.get("prediction_pcb_frame") or {}
        origin = (data.get("origin") or {}).get("name") or DEFAULT_ORIGIN

        if self._has(data, "TINY_SIGNAL"):
            self.lbl_flag.configure(
                text="SIGNAL AT THE NOISE FLOOR - no coordinates shown.",
                fg="#a32219", bg="#fdecea")
            self.lbl_coords.configure(text="withheld", fg="#9a9a9a")
        else:
            validated = bool(self.compare_json
                             and (self.compare_json.get("verdict") or {})
                             .get("ok_to_predict"))
            if validated:
                self.lbl_flag.configure(
                    text="VALIDATED - compare returned GOOD for this capture.",
                    fg="#1b7f3b", bg="#e6f6ec")
            else:
                self.lbl_flag.configure(
                    text="UNVALIDATED - blind prediction. Nothing has yet "
                         "checked that the simulation the model was trained "
                         "on describes this rig. Score it below to find out.",
                    fg="#8a6100", bg="#fdf3dd")
            self.lbl_coords.configure(
                text=(f"x {fmt(p.get('x_mm'))}   y {fmt(p.get('y_mm'))}   "
                      f"depth {fmt(p.get('z_tip_mm'))} mm    (from {origin})"
                      + (f"\nPCB frame:  x {fmt(pcb.get('x_mm'))}   "
                         f"y {fmt(pcb.get('y_mm'))}" if pcb else "")),
                fg="#111")

        notes = []
        if sod is not None:
            notes.append(f"signal vs your own drift {fmt(sod)}x "
                         f"(needs {MIN_SOD:.1f}x)")
        elif meas.get("n_baselines") in (None, 1):
            notes.append("only one baseline - drift could not be measured")
        notes += warns
        # Accuracy figures are deliberately absent until compare passes: they
        # are simulation numbers and hold only if the physics transferred.
        if not (self.compare_json and (self.compare_json.get("verdict") or {})
                .get("ok_to_predict")):
            notes.append("Simulated accuracy figures are withheld until a "
                         "compare run passes.")
        else:
            acc = data.get("accuracy_reference") or {}
            notes.append(f"simulated accuracy +-{fmt(acc.get('x_mm'))} x, "
                         f"+-{fmt(acc.get('y_mm'))} y, "
                         f"+-{fmt(acc.get('z_tip_mm'))} depth. "
                         f"{acc.get('caveat', '')}")
        self.lbl_notes.configure(
            text="\n".join(notes),
            fg="#a32219" if self._has(data, "LOW_MARGIN") else "#555")

    # ==================================================================
    # Analysis - after the fact, never before
    # ==================================================================
    def on_analyse(self):
        raw = [self.var_tx.get().strip(), self.var_ty.get().strip(),
               self.var_tz.get().strip()]
        if not all(raw):
            messagebox.showwarning(APP_TITLE, "Enter the true x, y and depth.")
            return
        try:
            truth = [float(v) for v in raw]
        except ValueError:
            messagebox.showwarning(APP_TITLE, "Those must be three numbers.")
            return
        npz = self.var_npz.get().strip()
        if not npz:
            messagebox.showwarning(APP_TITLE, "Set the dataset (.npz) to run "
                                              "compare.")
            return
        cmd = [self._python(), "-u", self.infer, "compare",
               "--baseline", self.captures["baselineA"],
               self.captures["baselineB"],
               "--anomaly", self.captures["anomaly"],
               "--npz", npz,
               "--nominal", repr(truth[0]), repr(truth[1]), repr(truth[2]),
               "--origin", DEFAULT_ORIGIN, "--json"]
        self._run(cmd, "Compare (scoring)", "compare", True)

    def _after_compare(self, stdout, stderr, code):
        data = self._extract_json(stdout)
        if data is None:
            messagebox.showerror(APP_TITLE, (stderr or stdout or "")[:600])
            return
        self.compare_json = data
        v = data.get("verdict") or {}
        fg, bg = VERDICT_COLOURS.get(v.get("code"), ("#333", "#f0f0f0"))

        lines = [f"{v.get('code', '?')}  -  {v.get('text', '')}"]
        best = ((data.get("comparison") or {}).get("best")) or {}
        if best:
            lines.append(f"pattern match {fmt(best.get('r'))}   "
                         f"magnitude ratio {fmt(best.get('scale'))}")

        # Error metrics: pure arithmetic on two coordinate triples.
        err = None
        p = (self.predict_json or {}).get("prediction") or {}
        try:
            truth = [float(self.var_tx.get()), float(self.var_ty.get()),
                     float(self.var_tz.get())]
            dx = float(p["x_mm"]) - truth[0]
            dy = float(p["y_mm"]) - truth[1]
            dz = float(p["z_tip_mm"]) - truth[2]
            err = {"dx_mm": dx, "dy_mm": dy, "dz_mm": dz,
                   "lateral_mm": math.hypot(dx, dy),
                   "euclidean_mm": math.sqrt(dx * dx + dy * dy + dz * dz)}
            lines.append(
                f"blind error:  dx {dx:+.2f}   dy {dy:+.2f}   "
                f"ddepth {dz:+.2f}   |   lateral {err['lateral_mm']:.2f} mm, "
                f"{err['euclidean_mm']:.2f} mm in 3D")
            if not v.get("ok_to_predict"):
                lines.append("Note: the verdict did not pass, so this error "
                             "figure describes a prediction that was not "
                             "trustworthy to begin with.")
        except (KeyError, TypeError, ValueError):
            pass

        self.lbl_an.configure(text="\n".join(lines), fg=fg, bg=bg)
        self._render(self.predict_json)     # may flip UNVALIDATED -> VALIDATED
        self.var_status.set(f"Scored: {v.get('code', '?')}")
        self._save(err)

    # ==================================================================
    def _save(self, err=None):
        if not self.session_dir:
            return
        payload = {
            "session": os.path.basename(self.session_dir),
            "saved": datetime.now().isoformat(timespec="seconds"),
            "protocol": "blind - predict ran with no operator estimate",
            "frame": DEFAULT_ORIGIN,
            "captures": dict(self.captures),
            "prediction": (self.predict_json or {}).get("prediction"),
            "prediction_pcb_frame": (self.predict_json or {})
                                    .get("prediction_pcb_frame"),
            "warnings": (self.predict_json or {}).get("warnings") or [],
            "signal_over_drift": ((self.predict_json or {}).get("measured")
                                  or {}).get("signal_over_drift"),
            "validated": bool(self.compare_json
                              and (self.compare_json.get("verdict") or {})
                              .get("ok_to_predict")),
            "verdict": (self.compare_json or {}).get("verdict"),
            "blind_error": err,
            "predict_json": self.predict_json,
            "compare_json": self.compare_json,
        }
        try:
            with open(os.path.join(self.session_dir, "session_result.json"),
                      "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            self.log("[gui] session_result.json written\n", "ok")
        except Exception as exc:
            self.log(f"[gui] could not save: {exc}\n", "err")

    def _dev_placeholders(self):
        """Dev mode must run without the real artefacts - but the stubs still
        check their inputs exist, so path plumbing is genuinely exercised."""
        devdir = os.path.join(os.path.dirname(STUB_INFER))
        for var, name in ((self.var_model, "DEV_placeholder_model.pt"),
                          (self.var_npz, "DEV_placeholder_dataset.npz")):
            cur = var.get().strip()
            if cur and os.path.exists(cur):
                continue
            path = os.path.join(devdir, name)
            if not os.path.exists(path):
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write("_DEV_SIMULATED_ placeholder, not a real "
                             "artefact.\n")
            var.set(path)

    def _python(self):
        return (self.settings.python or "").strip() or sys.executable

    def _persist(self):
        s = self.settings
        s.port = self.var_port.get().strip()
        s.model = self.var_model.get().strip()
        s.npz = self.var_npz.get().strip()
        if not self.dev:
            s.save()

    # ==================================================================
    # Board drawing: top view, plus a depth strip on the right
    # ==================================================================
    def _bounds(self):
        pts = self.detectors + self.sources
        xs = [p[0] for p in pts] or [-23.75, 13.75]
        ys = [p[1] for p in pts] or [-21.5, 21.5]
        return min(xs) - 4, max(xs) + 4, min(ys) - 4, max(ys) + 4

    def _origin_xy(self):
        for xm, ym, nm in list(self.sources) + list(self.detectors):
            if nm == DEFAULT_ORIGIN:
                return xm, ym
        return 0.0, 0.0

    def _draw(self):
        c = self.canvas
        c.delete("all")
        W, H = c.winfo_width(), c.winfo_height()
        if W < 80 or H < 80:
            return
        strip = 150
        self._draw_top(0, 0, W - strip, H)
        c.create_line(W - strip, 8, W - strip, H - 8, fill="#dddddd")
        self._draw_depth(W - strip, 0, strip, H)

    def _draw_top(self, ox, oy, w, h):
        c = self.canvas
        m = 34
        x0, x1, y0, y1 = self._bounds()
        s = min((w - 2 * m) / (x1 - x0), (h - 2 * m) / (y1 - y0))
        cx, cy = ox + w / 2, oy + h / 2

        def px(xm, ym):
            return (cx + (xm - (x0 + x1) / 2) * s,
                    cy - (ym - (y0 + y1) / 2) * s)

        a, b = px(x0, y1), px(x1, y0)
        c.create_rectangle(a[0], a[1], b[0], b[1], outline="#c9c9c9",
                           dash=(3, 3))
        for xm, ym, nm in self.detectors:
            qx, qy = px(xm, ym)
            c.create_oval(qx - 3, qy - 3, qx + 3, qy + 3, fill="#2f6fb0",
                          outline="#1d456e")
        oxm, oym = self._origin_xy()
        for xm, ym, nm in self.sources:
            qx, qy = px(xm, ym)
            c.create_rectangle(qx - 3, qy - 3, qx + 3, qy + 3, fill="#f0a500",
                               outline="#a37200")
            if nm == DEFAULT_ORIGIN:
                c.create_oval(qx - 9, qy - 9, qx + 9, qy + 9,
                              outline="#7a1fa2", width=2)
                c.create_text(qx, qy - 16, text=f"{nm} (0,0)",
                              font=("Segoe UI", 8, "bold"), fill="#7a1fa2")

        pt = self._point()
        if pt:
            qx, qy = px(pt[0], pt[1])
            col = "#c62828"
            c.create_line(qx - 12, qy, qx + 12, qy, fill=col, width=2)
            c.create_line(qx, qy - 12, qx, qy + 12, fill=col, width=2)
            c.create_oval(qx - 4, qy - 4, qx + 4, qy + 4, fill=col, outline="")
            c.create_text(qx + 9, qy - 13, anchor="w",
                          text=f"({pt[0]-oxm:+.1f}, {pt[1]-oym:+.1f}) "
                               f"from {DEFAULT_ORIGIN}",
                          font=("Segoe UI", 9, "bold"), fill=col)
        # true position, once it has been entered
        try:
            tx, ty = float(self.var_tx.get()), float(self.var_ty.get())
            qx, qy = px(tx + oxm, ty + oym)
            c.create_oval(qx - 7, qy - 7, qx + 7, qy + 7, outline="#1b7f3b",
                          width=2)
            c.create_text(qx, qy + 15, text="true", font=("Segoe UI", 8),
                          fill="#1b7f3b")
        except (ValueError, TypeError):
            pass
        c.create_text(ox + 8, oy + h - 10, anchor="w", font=("Segoe UI", 8),
                      fill="#777",
                      text="square = source   circle = detector")

    def _draw_depth(self, ox, oy, w, h):
        c = self.canvas
        top, bottom = oy + 40, oy + h - 40
        left, right = ox + 42, ox + w - 22
        DEPTH = "#6a3d9a"
        zmax = Z_MAX_MM + 3
        c.create_text(ox + w / 2, oy + 18, text="depth", fill=DEPTH,
                      font=("Segoe UI", 9, "bold"))
        c.create_rectangle(left, top, right, bottom, fill="#fbf7ef",
                           outline="#e0d8c8")
        c.create_line(left, top, right, top, fill="#333", width=2)

        def py(z):
            return top + (z / zmax) * (bottom - top)

        c.create_rectangle(left, py(Z_MIN_MM), right, py(Z_MAX_MM),
                           outline="", fill="#f2ecfa")
        for zt in range(0, int(zmax) + 1, 5):
            c.create_text(left - 6, py(zt), anchor="e", text=str(zt),
                          font=("Segoe UI", 8), fill=DEPTH)
        pt = self._point()
        if pt:
            y = py(max(0.0, min(pt[2], zmax)))
            c.create_line(left, y, right, y, fill="#c62828", width=3)
            c.create_text((left + right) / 2, y - 10,
                          text=f"{pt[2]:.1f} mm", fill="#c62828",
                          font=("Segoe UI", 9, "bold"))

    def on_close(self):
        self._cancelled = True
        self.retrying = False
        if self.proc is not None:
            try:
                self.proc.kill()
            except Exception:
                pass
        self._persist()
        self.destroy()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--help" in argv or "-h" in argv:
        print(__doc__)
        return 0
    LiveApp(dev="--dev" in argv).mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
