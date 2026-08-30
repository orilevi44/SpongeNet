#!/usr/bin/env python3
"""
SpongeNet Data Collection GUI
=============================

A standalone Tkinter front-end for `data_logger.py`. It builds the exact
command line you would have typed in PowerShell, runs it as a subprocess, and
streams stdout/stderr live into the log pane.

Run with:
    python gui_app.py

Dependencies:
    Tkinter  - ships with CPython on Windows.
    pyserial - optional. If installed, the COM port dropdown is auto-populated.
               Without it the dropdown is still editable free text.

The GUI never imports data_logger.py, so nothing about your acquisition code
has to change.
"""

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk

import _app_base   # tk.Tk standalone, tk.Toplevel when hosted by spongenet_app
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

try:
    from serial.tools import list_ports  # type: ignore
except Exception:  # pyserial not installed
    list_ports = None


APP_TITLE = "SpongeNet - Data Collection"
DEFAULT_PORT = "COM14"
DEFAULT_SCRIPT = "data_logger.py"
DEFAULT_PORT_FLAG = "--port"
DEFAULT_BASELINE_FRAMES = 20
DEFAULT_ANOMALY_FRAMES = 10


def _find_host_dir(start):
    """host/ located by landmark, not by counting directories up from here.

    This file now lives in host/ui_modules/, so "data_logger.py sits next to
    me" is no longer true. Anchoring on the landmark keeps the default correct
    wherever this module is placed.
    """
    d = start
    for _ in range(4):
        if os.path.exists(os.path.join(d, DEFAULT_SCRIPT)):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return start


HOST_DIR = _find_host_dir(os.path.dirname(os.path.abspath(__file__)))


def default_out_dir(script_path):
    """Best guess at the repo's data/ folder.

    data_logger.py's --out default is 'data', resolved against the *current
    working directory*. Since the GUI launches the child process itself, we
    always pass an absolute --out so captures land next to your existing CSVs
    no matter where the GUI was started from.

    Layout assumed:  <repo>/host/data_logger.py  ->  <repo>/data
    """
    script_dir = os.path.dirname(os.path.abspath(script_path))
    root = script_dir
    if os.path.basename(script_dir).lower() in ("host", "scripts", "python",
                                                "src", "ui_modules"):
        root = os.path.dirname(script_dir)
    return os.path.join(root, "data")


class DataLoggerGUI(_app_base.base()):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("900x680")
        self.minsize(760, 560)

        # --- runtime state -------------------------------------------------
        self.proc = None                  # subprocess.Popen while a run is live
        self.out_queue = queue.Queue()    # reader thread -> UI thread
        self.action_buttons = []          # buttons disabled during a run
        self.calibrated_this_session = False

        # --- tk variables --------------------------------------------------
        script_guess = os.path.join(HOST_DIR, DEFAULT_SCRIPT)
        self.var_port = tk.StringVar(value=DEFAULT_PORT)
        self.var_script = tk.StringVar(value=script_guess)
        self.var_out = tk.StringVar(value=default_out_dir(script_guess))
        self.var_port_flag = tk.StringVar(value=DEFAULT_PORT_FLAG)
        self.var_tag = tk.StringVar(value="")
        self.var_baseline_frames = tk.StringVar(value=str(DEFAULT_BASELINE_FRAMES))
        self.var_anomaly_frames = tk.StringVar(value=str(DEFAULT_ANOMALY_FRAMES))
        self.var_status = tk.StringVar(value="Idle")

        self._build_ui()
        self.refresh_ports()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(80, self._drain_queue)

    # ======================================================================
    # UI construction
    # ======================================================================
    def _build_ui(self):
        pad = dict(padx=8, pady=4)

        # ---------------- Connection ----------------
        conn = ttk.LabelFrame(self, text="1. Connection")
        conn.pack(fill="x", **pad)

        ttk.Label(conn, text="COM port:").grid(row=0, column=0, sticky="w", padx=6, pady=6)
        self.cmb_port = ttk.Combobox(conn, textvariable=self.var_port, width=14)
        self.cmb_port.grid(row=0, column=1, sticky="w", pady=6)
        ttk.Button(conn, text="Refresh", width=9,
                   command=self.refresh_ports).grid(row=0, column=2, padx=6)

        ttk.Label(conn, text="Port flag:").grid(row=0, column=3, sticky="e", padx=(18, 4))
        ttk.Entry(conn, textvariable=self.var_port_flag, width=10).grid(row=0, column=4, sticky="w")

        ttk.Label(conn, text="data_logger.py:").grid(row=1, column=0, sticky="w", padx=6, pady=(0, 8))
        ttk.Entry(conn, textvariable=self.var_script).grid(
            row=1, column=1, columnspan=4, sticky="ew", pady=(0, 8))
        ttk.Button(conn, text="Browse...", width=9,
                   command=self.browse_script).grid(row=1, column=5, padx=6, pady=(0, 8))

        ttk.Label(conn, text="Output dir (--out):").grid(row=2, column=0, sticky="w",
                                                         padx=6, pady=(0, 8))
        ttk.Entry(conn, textvariable=self.var_out).grid(
            row=2, column=1, columnspan=4, sticky="ew", pady=(0, 8))
        ttk.Button(conn, text="Browse...", width=9,
                   command=self.browse_out).grid(row=2, column=5, padx=6, pady=(0, 8))
        conn.columnconfigure(4, weight=1)

        # ---------------- Setup ----------------
        setup = ttk.LabelFrame(self, text="2. Setup / Sanity checks")
        setup.pack(fill="x", **pad)

        self._action_button(setup, "Test Link  (--link)",
                            lambda: self.run_logger(["--link"], "Link test")
                            ).pack(side="left", padx=6, pady=8)
        self._action_button(setup, "Dark Test  (--dark)",
                            lambda: self.run_logger(["--dark"], "Dark test")
                            ).pack(side="left", padx=6, pady=8)
        self.btn_calibrate = self._action_button(
            setup, "Calibrate (Empty Sponge)", self.on_calibrate)
        self.btn_calibrate.pack(side="left", padx=6, pady=8)

        # ---------------- Collection ----------------
        coll = ttk.LabelFrame(self, text="3. Data collection")
        coll.pack(fill="x", **pad)

        # Baseline row
        self._action_button(coll, "Capture Baseline", self.on_baseline
                            ).grid(row=0, column=0, sticky="w", padx=6, pady=8)
        ttk.Label(coll, text="frames:").grid(row=0, column=1, sticky="e")
        ttk.Spinbox(coll, from_=1, to=9999, width=6,
                    textvariable=self.var_baseline_frames).grid(row=0, column=2, sticky="w", padx=4)
        ttk.Label(coll, text="tag: baseline",
                  foreground="#555").grid(row=0, column=3, sticky="w", padx=12)

        # Anomaly row
        self._action_button(coll, "Capture Anomaly", self.on_anomaly
                            ).grid(row=1, column=0, sticky="w", padx=6, pady=(0, 10))
        ttk.Label(coll, text="frames:").grid(row=1, column=1, sticky="e")
        ttk.Spinbox(coll, from_=1, to=9999, width=6,
                    textvariable=self.var_anomaly_frames).grid(row=1, column=2, sticky="w", padx=4)
        ttk.Label(coll, text="tag:").grid(row=1, column=3, sticky="e", padx=(12, 2))
        ent_tag = ttk.Entry(coll, textvariable=self.var_tag)
        ent_tag.grid(row=1, column=4, sticky="ew", padx=(0, 6))
        ent_tag.bind("<Return>", lambda _e: self.on_anomaly())
        ttk.Label(coll, text="e.g. nail_x10_y0_z15",
                  foreground="#777").grid(row=2, column=4, sticky="w", pady=(0, 8))
        coll.columnconfigure(4, weight=1)

        # ---------------- Command preview + control ----------------
        ctrl = ttk.Frame(self)
        ctrl.pack(fill="x", **pad)
        self.btn_stop = ttk.Button(ctrl, text="Stop run", command=self.stop_run,
                                   state="disabled")
        self.btn_stop.pack(side="left", padx=6)
        ttk.Button(ctrl, text="Copy to Clipboard",
                   command=self.copy_log).pack(side="left", padx=6)
        ttk.Button(ctrl, text="Clear log", command=self.clear_log).pack(side="left", padx=6)
        ttk.Label(ctrl, textvariable=self.var_status,
                  font=("Segoe UI", 9, "bold")).pack(side="right", padx=10)

        # ---------------- Log ----------------
        logf = ttk.LabelFrame(self, text="Console output")
        logf.pack(fill="both", expand=True, **pad)

        self.txt = tk.Text(logf, wrap="none", height=18, bg="#111418",
                           fg="#e6e6e6", insertbackground="#e6e6e6",
                           font=("Consolas", 10))
        yscroll = ttk.Scrollbar(logf, orient="vertical", command=self.txt.yview)
        xscroll = ttk.Scrollbar(logf, orient="horizontal", command=self.txt.xview)
        self.txt.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.txt.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        logf.rowconfigure(0, weight=1)
        logf.columnconfigure(0, weight=1)

        self.txt.tag_config("cmd", foreground="#5fb0ff")
        self.txt.tag_config("ok", foreground="#5dd47f")
        self.txt.tag_config("err", foreground="#ff7b72")
        self.txt.tag_config("warn", foreground="#e3c15a")
        self.txt.tag_config("meta", foreground="#8a8f98")
        self.txt.configure(state="disabled")

    def _action_button(self, parent, text, command):
        b = ttk.Button(parent, text=text, command=command)
        self.action_buttons.append(b)
        return b

    # ======================================================================
    # Small helpers
    # ======================================================================
    def refresh_ports(self):
        ports = []
        if list_ports is not None:
            try:
                ports = [p.device for p in list_ports.comports()]
            except Exception as exc:
                self.log(f"[gui] port scan failed: {exc}\n", "warn")
        if not ports:
            ports = [DEFAULT_PORT]
            if list_ports is None:
                self.log("[gui] pyserial not found - type the port manually "
                         "(pip install pyserial to enable auto-detect)\n", "meta")
        self.cmb_port["values"] = ports
        if self.var_port.get() not in ports:
            self.var_port.set(ports[0])

    def browse_script(self):
        path = filedialog.askopenfilename(
            title="Select data_logger.py",
            filetypes=[("Python files", "*.py"), ("All files", "*.*")])
        if path:
            self.var_script.set(path)
            self.var_out.set(default_out_dir(path))

    def browse_out(self):
        path = filedialog.askdirectory(title="Select output directory")
        if path:
            self.var_out.set(os.path.normpath(path))

    def clear_log(self):
        self.txt.configure(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.configure(state="disabled")

    def copy_log(self):
        """Copy the whole log pane to the system clipboard.

        If the user has made a selection, copy just that instead - matches
        what people expect from a normal text pane.
        """
        try:
            text = self.txt.get("sel.first", "sel.last")
            what = "selection"
        except tk.TclError:            # nothing selected -> take everything
            text = self.txt.get("1.0", "end-1c")
            what = "log"

        if not text.strip():
            self._flash_status("Nothing to copy")
            return

        self.clipboard_clear()
        self.clipboard_append(text)
        self.update()                  # flush to the OS clipboard before we
                                       # hand control back to the event loop
        lines = len(text.rstrip("\n").splitlines())
        self._flash_status(f"Copied {lines} lines ({len(text)} chars)")

    def _flash_status(self, message, ms=2500):
        """Show a transient message, then fall back to the real state."""
        self.var_status.set(message)
        self.after(ms, lambda: self.var_status.set(
            "Running..." if self.proc is not None else "Idle"))

    def log(self, text, tag=None):
        self.txt.configure(state="normal")
        self.txt.insert("end", text, tag or ())
        self.txt.see("end")
        self.txt.configure(state="disabled")

    @staticmethod
    def _classify(line):
        """Pick a colour tag for a line of logger output."""
        low = line.lower()
        if "zero_dropped" in low:
            # highlight the health metric we actually care about
            return "ok" if ("zero_dropped == 0" in low
                            or "zero_dropped=0" in low
                            or "zero_dropped: 0" in low) else "err"
        if any(k in low for k in ("error", "traceback", "failed", "exception")):
            return "err"
        if any(k in low for k in ("warn", "timeout", "retry")):
            return "warn"
        return None

    def _set_running(self, running):
        state = "disabled" if running else "normal"
        for b in self.action_buttons:
            b.configure(state=state)
        self.btn_stop.configure(state="normal" if running else "disabled")
        self.var_status.set("Running..." if running else "Idle")

    # ======================================================================
    # Command execution
    # ======================================================================
    def _build_command(self, args):
        script = self.var_script.get().strip()
        if not script:
            messagebox.showerror(APP_TITLE, "Set the path to data_logger.py first.")
            return None
        if not os.path.isfile(script):
            messagebox.showerror(APP_TITLE, f"Script not found:\n{script}")
            return None
        port = self.var_port.get().strip()
        if not port:
            messagebox.showerror(APP_TITLE, "Select or type a COM port.")
            return None
        flag = self.var_port_flag.get().strip() or DEFAULT_PORT_FLAG
        # -u keeps the child's stdout unbuffered so the log streams live
        cmd = [sys.executable, "-u", script, flag, port]
        out = self.var_out.get().strip()
        if out:
            # absolute --out so the cwd of the GUI can never redirect captures
            cmd += ["--out", os.path.abspath(out)]
        return cmd + list(args)

    def run_logger(self, args, label):
        if self.proc is not None:
            messagebox.showinfo(APP_TITLE, "A run is already in progress.")
            return
        cmd = self._build_command(args)
        if cmd is None:
            return

        stamp = datetime.now().strftime("%H:%M:%S")
        self.log(f"\n[{stamp}] === {label} ===\n", "meta")
        self.log("> " + subprocess.list2cmdline(cmd) + "\n", "cmd")
        self._set_running(True)

        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        try:
            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=os.path.dirname(os.path.abspath(cmd[2])) or None,
                text=True,
                bufsize=1,
                encoding="utf-8",
                errors="replace",
                creationflags=creationflags,
            )
        except Exception as exc:
            self.log(f"[gui] failed to launch: {exc}\n", "err")
            self._set_running(False)
            self.proc = None
            return

        threading.Thread(target=self._reader, args=(self.proc, label),
                         daemon=True).start()

    def _reader(self, proc, label):
        """Runs off the UI thread: pump child stdout into the queue."""
        try:
            for line in proc.stdout:
                self.out_queue.put(("line", line))
        except Exception as exc:
            self.out_queue.put(("line", f"[gui] read error: {exc}\n"))
        finally:
            code = proc.wait()
            self.out_queue.put(("done", (label, code)))

    def _drain_queue(self):
        """Runs on the UI thread every 80 ms."""
        try:
            while True:
                kind, payload = self.out_queue.get_nowait()
                if kind == "line":
                    self.log(payload, self._classify(payload))
                else:
                    label, code = payload
                    tag = "ok" if code == 0 else "err"
                    self.log(f"[{label}] finished with exit code {code}\n\n", tag)
                    self.proc = None
                    self._set_running(False)
                    if code == 0 and label == "Calibration":
                        self.calibrated_this_session = True
                        self.btn_calibrate.configure(text="Calibrate (done ✓)")
        except queue.Empty:
            pass
        self.after(80, self._drain_queue)

    def stop_run(self):
        if self.proc is None:
            return
        self.log("[gui] terminating run...\n", "warn")
        try:
            self.proc.terminate()
        except Exception as exc:
            self.log(f"[gui] terminate failed: {exc}\n", "err")

    # ======================================================================
    # Button handlers
    # ======================================================================
    def on_calibrate(self):
        if self.calibrated_this_session:
            if not messagebox.askyesno(
                    APP_TITLE,
                    "You already calibrated in this session.\n\n"
                    "Re-running --calibrate will overwrite the existing "
                    "calibration file. Continue?"):
                return
        self.run_logger(["--calibrate"], "Calibration")

    def _frames(self, var, default):
        try:
            n = int(var.get())
            return n if n > 0 else default
        except ValueError:
            return default

    def on_baseline(self):
        n = self._frames(self.var_baseline_frames, DEFAULT_BASELINE_FRAMES)
        self.run_logger(["--load-cal", "--frames", str(n), "--tag", "baseline"],
                        "Baseline capture")

    def on_anomaly(self):
        tag = self.var_tag.get().strip()
        if not tag:
            messagebox.showwarning(
                APP_TITLE,
                "Enter an anomaly name/position first, e.g. nail_x10_y0_z15.")
            return
        if any(c in tag for c in ' \t/\\:*?"<>|'):
            messagebox.showwarning(
                APP_TITLE,
                "Tag contains spaces or characters that are unsafe in filenames.\n"
                "Use underscores, e.g. nail_x10_y0_z15.")
            return
        n = self._frames(self.var_anomaly_frames, DEFAULT_ANOMALY_FRAMES)
        self.run_logger(["--load-cal", "--frames", str(n), "--tag", tag],
                        f"Anomaly capture [{tag}]")

    # ======================================================================
    def on_close(self):
        if self.proc is not None:
            if not messagebox.askyesno(APP_TITLE,
                                       "A run is still in progress. Kill it and quit?"):
                return
            try:
                self.proc.kill()
            except Exception:
                pass
        self.destroy()


if __name__ == "__main__":
    DataLoggerGUI().mainloop()
