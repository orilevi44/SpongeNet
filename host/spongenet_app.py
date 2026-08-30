#!/usr/bin/env python3
"""
SpongeNet - unified application
===============================

The single entry point:

    python host/spongenet_app.py            (add --dev for stub tools)

A mode chooser, then one of three tools. This file contains NO instrument
logic and NO acquisition logic. It does not even build a command line. It
hosts the three existing, tested applications:

    Setup & Calibration   ->  gui_app.DataLoggerGUI
    Live Experiment       ->  spongenet_live_app.LiveApp
    Analysis              ->  a session browser, plus inference_gui.InferenceGUI

Those three were not rewritten. Consolidating three working GUIs by retyping
3400 lines of UI would risk every behaviour they encode - the preflight
BLOCKED handling, the retry logic, the verdict gating - to change nothing a
user can see. Instead each one now inherits from _app_base.base(), which is
tk.Tk when the file is run directly and tk.Toplevel when this shell has
already made a root. Running any of them on its own still works.

WHY CALIBRATION IS STILL A SEPARATE MODE
----------------------------------------
`--calibrate` re-tunes every LED until its brightest detector reads ~60% of
the amplifier range - REGARDLESS of what is inside the sponge. Run it with a
nail in place and it obediently compensates the nail away, and the capture
that follows looks perfectly healthy and contains nothing.

Tabs would put that one click away from a live experiment. So the modes are
mutually exclusive: one is open at a time, and entering Setup & Calibration
requires confirming the sponge is empty. That is the same interlock as having
separate programs, without the separate commands.
"""
import argparse
import glob
import json
import os
import sys
import tkinter as tk
from tkinter import messagebox, ttk

HOST_DIR = os.path.dirname(os.path.abspath(__file__))
UI_MODULES_DIR = os.path.join(HOST_DIR, "ui_modules")

# The three GUI windows and their shared base class live in ui_modules/, so
# host/ shows only the things a user runs. They import each other by plain
# name, so that directory goes on sys.path and nothing inside them had to
# change. host/ stays on the path too - spongenet_infer and data_logger are
# still addressed from there.
for _p in (HOST_DIR, UI_MODULES_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if not os.path.isdir(UI_MODULES_DIR):
    raise SystemExit(
        f"Cannot find {UI_MODULES_DIR}.\n"
        "spongenet_app.py expects the GUI modules in host/ui_modules/ "
        "(_app_base.py, gui_app.py, spongenet_live_app.py, inference_gui.py).")

import _app_base                                        # noqa: E402

APP_TITLE = "SpongeNet"

# Colours reused from the operator GUI so the two look like one product.
INK = "#1b1b1b"
MUTED = "#5a5a5a"
LINE = "#d8d8d8"
ACCENT = "#1b5fa8"
WARN_BG = "#fdf3dd"
WARN_FG = "#8a6100"


MIN_SOD_FALLBACK = 3.0          # matches spongenet_infer.MIN_SIGNAL_OVER_DRIFT


def summarise_session(d):
    """One finished session -> the row the Analysis table shows.

    Pure function of the parsed session_result.json, deliberately: the table
    is how an operator decides whether an old result meant anything, and that
    judgement should be testable without opening a window.

    The flags matter more than the coordinates. A session with no closing
    baseline has no measured noise floor, so its prediction cannot be
    distinguished from the rig drifting - and that is not visible from the
    numbers themselves.
    """
    pred = d.get("prediction") or {}
    sod = d.get("signal_over_drift")
    validated = bool(d.get("validated"))

    flags = []
    if sod is None:
        flags.append("no noise floor measured")
    elif isinstance(sod, (int, float)) and sod < MIN_SOD_FALLBACK:
        flags.append(f"signal below {MIN_SOD_FALLBACK:g}x noise floor")
    if not validated:
        flags.append("compare never ran")
    for w in (d.get("warnings") or []):
        flags.append(str(w).split(":")[0])

    trustworthy = (validated
                   and isinstance(sod, (int, float))
                   and sod >= MIN_SOD_FALLBACK
                   and not (d.get("warnings") or []))

    return {
        "session": d.get("session", "?"),
        "saved": (d.get("saved") or "")[:19].replace("T", " "),
        "z_tip_mm": pred.get("z_tip_mm"),
        "signal_over_drift": sod if isinstance(sod, (int, float)) else None,
        "verdict": d.get("verdict") or ("not validated" if not validated
                                        else "-"),
        "flags": flags,
        "trustworthy": trustworthy,
    }


class ModeCard(ttk.Frame):
    """One big clickable choice on the landing screen."""

    def __init__(self, parent, title, subtitle, body, command, accent=ACCENT):
        super().__init__(parent, padding=(18, 14), style="Card.TFrame")
        self.command = command
        self.columnconfigure(0, weight=1)

        head = tk.Label(self, text=title, font=("Segoe UI", 14, "bold"),
                        fg=accent, bg="#ffffff", anchor="w")
        head.grid(row=0, column=0, sticky="ew")
        sub = tk.Label(self, text=subtitle, font=("Segoe UI", 9, "bold"),
                       fg=MUTED, bg="#ffffff", anchor="w")
        sub.grid(row=1, column=0, sticky="ew", pady=(1, 6))
        txt = tk.Label(self, text=body, font=("Segoe UI", 9), fg=INK,
                       bg="#ffffff", anchor="w", justify="left",
                       wraplength=560)
        txt.grid(row=2, column=0, sticky="ew")

        btn = ttk.Button(self, text=f"Open {title}  →", command=command)
        btn.grid(row=3, column=0, sticky="w", pady=(12, 0))

        for w in (self, head, sub, txt):
            w.bind("<Button-1>", lambda _e: self.command())
            w.configure(cursor="hand2")


class SpongeNetApp(tk.Tk):
    def __init__(self, dev=False):
        super().__init__()
        self.dev = dev
        self.child = None
        self.title(APP_TITLE + ("   [DEV MODE - SIMULATED]" if dev else ""))
        self.geometry("720x620")
        self.minsize(660, 560)
        self.configure(bg="#ffffff")

        # ttk themes and styles belong to the Tcl INTERPRETER, not to a window.
        # A Toplevel therefore does not lose the root's styling - it inherits
        # all of it, including anything set here. Two consequences:
        #
        #   1. theme_use() on this root retheme d every child window too.
        #      Forcing "clam" replaced the native Windows theme ("vista") in
        #      all three GUIs, which is the flat grey 90s look. Standalone they
        #      had been picking up the platform default. So: prefer the native
        #      theme and fall back to clam only where there isn't one.
        #
        #   2. Configuring a BUILT-IN style name like "TFrame" repaints every
        #      ttk.Frame in the process, including inside the child windows.
        #      Menu styling must therefore go on named styles only.
        style = ttk.Style(self)
        available = style.theme_names()
        for candidate in ("vista", "aqua", "xpnative", "winnative", "clam"):
            if candidate in available:
                try:
                    style.theme_use(candidate)
                except tk.TclError:
                    continue
                break
        style.configure("Card.TFrame", background="#ffffff",
                        relief="solid", borderwidth=1)
        style.configure("Menu.TFrame", background="#ffffff")

        self._build()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    # ------------------------------------------------------------------
    def _build(self):
        wrap = ttk.Frame(self, padding=(22, 18), style="Menu.TFrame")
        wrap.pack(fill="both", expand=True)
        wrap.columnconfigure(0, weight=1)

        tk.Label(wrap, text="SpongeNet", font=("Segoe UI", 22, "bold"),
                 fg=INK, bg="#ffffff", anchor="w").grid(row=0, column=0,
                                                        sticky="ew")
        tk.Label(wrap,
                 text="Near-infrared scanner - locate a nail inside a foam "
                      "block.",
                 font=("Segoe UI", 10), fg=MUTED, bg="#ffffff",
                 anchor="w").grid(row=1, column=0, sticky="ew", pady=(0, 4))

        if self.dev:
            tk.Label(wrap,
                     text="DEV MODE - stub tools, no serial port is opened "
                          "and no real data is produced.",
                     font=("Segoe UI", 9, "bold"), fg=WARN_FG, bg=WARN_BG,
                     anchor="w", padx=8, pady=4).grid(row=2, column=0,
                                                      sticky="ew", pady=(6, 0))

        ttk.Separator(wrap).grid(row=3, column=0, sticky="ew", pady=14)

        cards = ttk.Frame(wrap, style="Menu.TFrame")
        cards.grid(row=4, column=0, sticky="nsew")
        cards.columnconfigure(0, weight=1)
        wrap.rowconfigure(4, weight=1)

        ModeCard(
            cards, "Setup & Calibration", "RUN THIS FIRST, ON AN EMPTY SPONGE",
            "Tunes each LED's drive level so its brightest detector sits near "
            "60% of the amplifier range, and writes config/"
            "drive_calibration.json. Also has the dark test and link "
            "diagnostics.\n\n"
            "Run once per rig. Never with a nail in the sponge.",
            self.open_calibration,
        ).grid(row=0, column=0, sticky="ew", pady=(0, 12))

        ModeCard(
            cards, "Live Experiment", "THE NORMAL WORKFLOW",
            "Baseline A  →  insert the nail  →  Anomaly  →  "
            "remove it  →  Baseline B, then a blind prediction.\n\n"
            "The two baselines bracket the anomaly: averaged in log space they "
            "cancel drift, and their difference is your noise floor for that "
            "session.",
            self.open_live,
        ).grid(row=1, column=0, sticky="ew", pady=(0, 12))

        ModeCard(
            cards, "Analysis", "PAST SESSIONS, AND VALIDATION",
            "Browse previous sessions and what they concluded. Opens the full "
            "compare/predict tool for re-running a capture against the "
            "simulation.",
            self.open_analysis,
        ).grid(row=2, column=0, sticky="ew")

        self.var_status = tk.StringVar(value="Choose a mode.")
        bar = ttk.Frame(wrap, style="Menu.TFrame")
        bar.grid(row=5, column=0, sticky="ew", pady=(14, 0))
        bar.columnconfigure(0, weight=1)
        tk.Label(bar, textvariable=self.var_status, font=("Segoe UI", 9),
                 fg=MUTED, bg="#ffffff", anchor="w").grid(row=0, column=0,
                                                          sticky="ew")
        ttk.Button(bar, text="Quit", command=self.on_close).grid(row=0,
                                                                 column=1)

    # ------------------------------------------------------------------
    # Hosting
    # ------------------------------------------------------------------
    def _host(self, factory, label):
        """Open one child window, and only one."""
        if self.child is not None and self.child.winfo_exists():
            self.child.deiconify()
            self.child.lift()
            self.child.focus_force()
            messagebox.showinfo(
                APP_TITLE,
                f"{label} cannot open while another mode is still open.\n\n"
                f"Close the open window first. Modes are exclusive on purpose: "
                f"it is what stops a calibration from being started in the "
                f"middle of an experiment.")
            return
        try:
            child = factory()
        except Exception as exc:                        # pragma: no cover
            messagebox.showerror(APP_TITLE,
                                 f"Could not open {label}:\n\n{exc}")
            self.var_status.set(f"{label} failed to open.")
            return

        self.child = child
        self.withdraw()
        self.var_status.set(f"{label} is open.")
        child.bind("<Destroy>", lambda e, c=child: self._child_gone(e, c))

    def _child_gone(self, event, child):
        # <Destroy> fires for every descendant widget; only the window counts.
        if event.widget is not child:
            return
        self.child = None
        self.var_status.set("Choose a mode.")
        try:
            self.deiconify()
            self.lift()
        except tk.TclError:
            pass

    # ------------------------------------------------------------------
    # Modes
    # ------------------------------------------------------------------
    def open_calibration(self):
        ok = messagebox.askokcancel(
            "Setup & Calibration",
            "Calibration drives every LED until its brightest detector reads "
            "about 60% of the amplifier range - whatever is inside the "
            "sponge.\n\n"
            "If a nail is present, calibration will compensate it away, and "
            "the captures that follow will look healthy and contain nothing.\n\n"
            "Is the sponge EMPTY and the enclosure closed?",
            icon="warning", default="cancel")
        if not ok:
            self.var_status.set("Calibration cancelled - sponge not confirmed "
                                "empty.")
            return
        import gui_app
        self._host(lambda: gui_app.DataLoggerGUI(), "Setup & Calibration")

    def open_live(self):
        import spongenet_live_app
        self._host(lambda: spongenet_live_app.LiveApp(dev=self.dev),
                   "Live Experiment")

    def open_analysis(self):
        self._host(lambda: AnalysisWindow(self, dev=self.dev), "Analysis")

    # ------------------------------------------------------------------
    def on_close(self):
        if self.child is not None and self.child.winfo_exists():
            if not messagebox.askyesno(
                    APP_TITLE,
                    "A mode is still open. Close everything and quit?"):
                return
            try:
                self.child.destroy()
            except tk.TclError:
                pass
        self.destroy()


class AnalysisWindow(tk.Toplevel):
    """Browse finished sessions, and hand off to the full validation tool.

    Reads only session_result.json, which spongenet_live_app writes at the end
    of a run. It deliberately does not parse capture CSVs: the pair ordering
    inside them is subtle and getting it wrong produces confident, wrong,
    entirely normal-looking numbers. Anything needing the CSVs is delegated to
    spongenet_infer.py through the inference GUI.
    """

    def __init__(self, parent, dev=False):
        super().__init__(parent)
        self.parent = parent
        self.dev = dev
        self.title("SpongeNet - Analysis")
        self.geometry("980x640")
        self.minsize(820, 560)
        self.rows = []
        self._build()
        self.reload()

    def _build(self):
        wrap = ttk.Frame(self, padding=12, style="Menu.TFrame")
        wrap.pack(fill="both", expand=True)
        wrap.columnconfigure(0, weight=1)
        wrap.rowconfigure(1, weight=1)

        top = ttk.Frame(wrap, style="Menu.TFrame")
        top.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        top.columnconfigure(0, weight=1)
        tk.Label(top, text="Past sessions", font=("Segoe UI", 13, "bold"),
                 anchor="w").grid(row=0, column=0, sticky="ew")
        ttk.Button(top, text="Reload", command=self.reload).grid(row=0,
                                                                 column=1,
                                                                 padx=4)
        ttk.Button(top, text="Open validation tool →",
                   command=self.open_inference).grid(row=0, column=2)

        cols = ("session", "when", "z_tip", "sod", "verdict", "flags")
        self.tree = ttk.Treeview(wrap, columns=cols, show="headings",
                                 selectmode="browse")
        for c, w, t in (("session", 210, "Session"),
                        ("when", 140, "Saved"),
                        ("z_tip", 90, "z_tip mm"),
                        ("sod", 110, "signal/drift"),
                        ("verdict", 130, "Verdict"),
                        ("flags", 240, "Notes")):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="w")
        self.tree.grid(row=1, column=0, sticky="nsew")
        sb = ttk.Scrollbar(wrap, orient="vertical", command=self.tree.yview)
        sb.grid(row=1, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.bind("<<TreeviewSelect>>", lambda _e: self._show())

        self.detail = tk.Text(wrap, height=11, wrap="word",
                              font=("Consolas", 9))
        self.detail.grid(row=2, column=0, columnspan=2, sticky="ew",
                         pady=(8, 0))
        self.detail.configure(state="disabled")

    # ------------------------------------------------------------------
    def reload(self):
        from inference_gui import REPO_ROOT
        self.tree.delete(*self.tree.get_children())
        self.rows = []
        pattern = os.path.join(REPO_ROOT, "data", "Session_*",
                               "session_result.json")
        for path in sorted(glob.glob(pattern), reverse=True):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    d = json.load(fh)
            except Exception as exc:
                self.rows.append({"session": os.path.basename(
                    os.path.dirname(path)), "error": str(exc), "path": path})
                self.tree.insert("", "end", values=(
                    os.path.basename(os.path.dirname(path)), "-", "-", "-",
                    "unreadable", str(exc)[:60]))
                continue

            row = summarise_session(d)
            self.rows.append(dict(d, path=path))
            z, sod = row["z_tip_mm"], row["signal_over_drift"]
            self.tree.insert("", "end", values=(
                row["session"],
                row["saved"],
                f"{z:.2f}" if z is not None else "-",
                f"{sod:.2f}x" if sod is not None else "-",
                row["verdict"],
                ", ".join(row["flags"]) or "-",
            ))
        if not self.rows:
            self._write("No finished sessions found under data/.\n\n"
                        "Run a Live Experiment first - a session is written "
                        "when the blind prediction completes.")

    def _show(self):
        sel = self.tree.selection()
        if not sel:
            return
        i = self.tree.index(sel[0])
        if i >= len(self.rows):
            return
        d = self.rows[i]
        pred = d.get("prediction") or {}
        pcb = d.get("prediction_pcb_frame") or {}
        sod = d.get("signal_over_drift")

        lines = [f"{d.get('session', '?')}",
                 f"  saved     {d.get('saved', '-')}",
                 f"  protocol  {d.get('protocol', '-')}",
                 ""]
        if pred:
            lines += [f"  PREDICTION  (frame {pred.get('frame', '?')})",
                      f"    x      {pred.get('x_mm', float('nan')):+8.2f} mm",
                      f"    y      {pred.get('y_mm', float('nan')):+8.2f} mm",
                      f"    z_tip  {pred.get('z_tip_mm', float('nan')):8.2f} mm "
                      f"below the optode face"]
            if pcb:
                lines.append(f"    (PCB frame: x {pcb.get('x_mm', 0):+.2f}, "
                             f"y {pcb.get('y_mm', 0):+.2f})")
            lines.append("")

        if isinstance(sod, (int, float)):
            verdict_line = ("ABOVE the noise floor" if sod >= 3.0
                            else "BELOW the noise floor - not evidence of "
                                 "anything")
            lines.append(f"  signal / drift  {sod:.2f}x   ({verdict_line})")
        else:
            lines.append("  signal / drift  not measured - no closing "
                         "baseline in this session")

        if not d.get("validated"):
            lines += ["",
                      "  UNVALIDATED. compare never ran against the "
                      "simulation for this",
                      "  session, so these coordinates carry no accuracy "
                      "figure. Open the",
                      "  validation tool and run compare with a nominal "
                      "position to judge",
                      "  whether the physics transferred."]
        for w in (d.get("warnings") or []):
            lines += ["", f"  WARNING {w}"]

        caps = d.get("captures") or {}
        if caps:
            lines += ["", "  captures:"]
            for k, v in caps.items():
                lines.append(f"    {k:10s} {os.path.basename(str(v))}")
        self._write("\n".join(lines))

    def _write(self, text):
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("1.0", text)
        self.detail.configure(state="disabled")

    def open_inference(self):
        import inference_gui
        try:
            win = inference_gui.InferenceGUI(dev=self.dev)
        except Exception as exc:                        # pragma: no cover
            messagebox.showerror("Analysis",
                                 f"Could not open the validation tool:\n{exc}")
            return
        win.lift()
        win.focus_force()


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="SpongeNet - unified application (single entry point).")
    ap.add_argument("--dev", action="store_true",
                    help="drive stub tools instead of the real ones, for "
                         "interface work without hardware. Never opens a "
                         "serial port and writes only to data/_dev/.")
    a = ap.parse_args(argv)

    # MUST happen before the app modules are imported: their window class is
    # bound at import time. _app_base raises if this order is broken.
    _app_base.use_hosted_windows()

    SpongeNetApp(dev=a.dev).mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
