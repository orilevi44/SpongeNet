#!/usr/bin/env python3
"""
cleanup_workspace.py - tidy the SpongeNet project for handover.

SAFETY MODEL
------------
* Nothing is deleted. Everything is MOVED into archive/<category>/, keeping
  its path relative to the project root.
* archive/MANIFEST.json records every move, so --restore puts it all back.
* Dry run by DEFAULT. Nothing happens until you pass --apply.
* Anything without an explicit rule is left exactly where it is. The script
  never guesses.

WHAT IT WILL NOT TOUCH, EVER
----------------------------
* Any data/Session_* folder containing a real capture (a .csv not prefixed
  DEV_). Those are irreplaceable hardware runs.
* Any loose capture on or after --cutoff (default 2026-08-17).
* Any model (.pt) or dataset (.npz), anywhere. There is more than one of each
  in this project and they differ - see the CONFLICTS report. Choosing between
  them is a decision about which results are canonical, not a cleanup task.
* Source, config, firmware, docs.

Usage
-----
    python cleanup_workspace.py                 # dry run, shows the plan
    python cleanup_workspace.py --apply         # actually move
    python cleanup_workspace.py --restore       # undo, using the manifest
    python cleanup_workspace.py --cutoff 2026-08-20 --apply
    python cleanup_workspace.py --apply --purge-caches   # also delete __pycache__
"""

import argparse
import json
import os
import re
import shutil
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
ARCHIVE = os.path.join(ROOT, "archive")
MANIFEST = os.path.join(ARCHIVE, "MANIFEST.json")

# Captures at or after this date are kept in place: this is the stable-rig
# work, the data behind the final results.
DEFAULT_CUTOFF = "2026-08-17"

# Bench diagnostics - useful history, not part of the demo pipeline.
DIAGNOSTIC_CSVS = {
    "dark_noise.csv", "dark_noise_spectrum.csv", "drive_calibration.csv",
    "drive_ramp_led0.csv", "settling_response.csv", "spi_stress.csv",
}

# Loose files at the project root or in host/ that are historical notes.
NOTE_FILES = ["host/gui_patch_notes.md"]

# Never move these, whatever else matches.
PROTECTED_SUFFIXES = (".pt", ".pth", ".npz")
PROTECTED_DIRS = ("config", "firmware", "docs", "sim", "model")

CAPTURE_DATE_RE = re.compile(r"spongenet_(\d{8})_\d{6}")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def rel(path):
    return os.path.relpath(path, ROOT).replace("\\", "/")


def capture_date(name):
    m = CAPTURE_DATE_RE.search(name)
    return m.group(1) if m else None


def session_has_real_data(d):
    """True if the folder holds a capture that came off the instrument.

    Dev-mode stubs are written as DEV_*.csv inside a _dev/ subfolder, so a
    session with any other .csv contains real hardware data.
    """
    for dirpath, _dirs, files in os.walk(d):
        for f in files:
            if f.endswith(".csv") and not f.startswith("DEV_"):
                return True
    return False


def sidecars(csv_path):
    """The *_meta.json that belongs with a capture - moves with it."""
    meta = csv_path[:-4] + "_meta.json"
    return [meta] if os.path.exists(meta) else []


# ---------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------
def build_plan(cutoff):
    """Return {category: [abs paths]} plus a list of conflicts to report."""
    plan = {
        "diagnostics": [],
        "old_captures": [],
        "quarantine_forced": [],
        "dev_sessions": [],
        "notes": [],
    }
    conflicts, caches = [], []
    data = os.path.join(ROOT, "data")

    # --- loose files in data/ ------------------------------------------
    if os.path.isdir(data):
        for name in sorted(os.listdir(data)):
            p = os.path.join(data, name)
            if os.path.isdir(p) or name.endswith(PROTECTED_SUFFIXES):
                continue
            if name in DIAGNOSTIC_CSVS:
                plan["diagnostics"].append(p)
                plan["diagnostics"] += sidecars(p)
                continue
            if not name.endswith(".csv"):
                continue
            if "FORCE" in name.upper():
                # Taken with --skip-preflight: real, but not trustworthy and
                # must never reach a training set. Archived separately so the
                # label survives.
                plan["quarantine_forced"].append(p)
                plan["quarantine_forced"] += sidecars(p)
                continue
            d = capture_date(name)
            if d and d < cutoff.replace("-", ""):
                plan["old_captures"].append(p)
                plan["old_captures"] += sidecars(p)

    # --- session folders ------------------------------------------------
    if os.path.isdir(data):
        for name in sorted(os.listdir(data)):
            p = os.path.join(data, name)
            if not (os.path.isdir(p) and name.startswith("Session_")):
                continue
            if session_has_real_data(p):
                continue                       # never touched
            plan["dev_sessions"].append(p)

    # --- notes ------------------------------------------------------------
    for r in NOTE_FILES:
        p = os.path.join(ROOT, r)
        if os.path.exists(p):
            plan["notes"].append(p)

    # --- report-only: duplicate artefacts -------------------------------
    for pattern, label in ((".pt", "model"), (".npz", "dataset")):
        found = []
        for dirpath, dirs, files in os.walk(ROOT):
            if ("archive" in dirpath or "__pycache__" in dirpath
                    or "devtools" in dirpath):
                continue                       # dev placeholders are not real
            for f in files:
                if f.endswith(pattern):
                    fp = os.path.join(dirpath, f)
                    found.append((rel(fp), os.path.getsize(fp),
                                  datetime.fromtimestamp(os.path.getmtime(fp))
                                  .strftime("%Y-%m-%d %H:%M")))
        if len(found) > 1:
            conflicts.append((label, found))

    # --- report-only: caches --------------------------------------------
    for dirpath, dirs, _files in os.walk(ROOT):
        for d in list(dirs):
            if d in ("__pycache__", ".pytest_cache"):
                caches.append(os.path.join(dirpath, d))

    return plan, conflicts, caches


# ---------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------
def do_move(plan, apply_):
    moved = []
    for category, paths in plan.items():
        for src in paths:
            dst = os.path.join(ARCHIVE, category, rel(src))
            if apply_:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.move(src, dst)
            moved.append({"category": category, "from": rel(src),
                          "to": rel(dst)})
    return moved


def write_manifest(moved):
    os.makedirs(ARCHIVE, exist_ok=True)
    existing = []
    if os.path.exists(MANIFEST):
        try:
            with open(MANIFEST, encoding="utf-8") as fh:
                existing = json.load(fh).get("moves", [])
        except Exception:
            existing = []
    with open(MANIFEST, "w", encoding="utf-8") as fh:
        json.dump({"project": os.path.basename(ROOT),
                   "updated": datetime.now().isoformat(timespec="seconds"),
                   "moves": existing + moved}, fh, indent=2)


def restore(apply_):
    if not os.path.exists(MANIFEST):
        print("No archive/MANIFEST.json - nothing to restore.")
        return 1
    with open(MANIFEST, encoding="utf-8") as fh:
        moves = json.load(fh).get("moves", [])
    print(f"{'RESTORING' if apply_ else 'WOULD RESTORE'} {len(moves)} item(s)")
    for mv in reversed(moves):
        src = os.path.join(ROOT, mv["to"])
        dst = os.path.join(ROOT, mv["from"])
        if not os.path.exists(src):
            print(f"  missing, skipped: {mv['to']}")
            continue
        print(f"  {mv['to']}  ->  {mv['from']}")
        if apply_:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(src, dst)
    if apply_:
        os.remove(MANIFEST)
        print("Manifest cleared.")
    return 0


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true",
                    help="actually move files (default is a dry run)")
    ap.add_argument("--restore", action="store_true",
                    help="undo a previous run using archive/MANIFEST.json")
    ap.add_argument("--cutoff", default=DEFAULT_CUTOFF,
                    help=f"captures on/after this date stay put "
                         f"(default {DEFAULT_CUTOFF})")
    ap.add_argument("--purge-caches", action="store_true",
                    help="delete __pycache__ and .pytest_cache outright")
    a = ap.parse_args()

    if a.restore:
        return restore(a.apply)

    try:
        datetime.strptime(a.cutoff, "%Y-%m-%d")
    except ValueError:
        print(f"--cutoff must look like 2026-08-17, got {a.cutoff!r}")
        return 2

    plan, conflicts, caches = build_plan(a.cutoff)
    total = sum(len(v) for v in plan.values())

    print("=" * 72)
    print(f"SpongeNet cleanup - {'APPLYING' if a.apply else 'DRY RUN'}"
          f"   (captures on/after {a.cutoff} are kept in place)")
    print("=" * 72)

    for category, paths in plan.items():
        if not paths:
            continue
        print(f"\n[{category}]  {len(paths)} item(s) -> archive/{category}/")
        for p in paths[:6]:
            print(f"    {rel(p)}")
        if len(paths) > 6:
            print(f"    ... and {len(paths) - 6} more")

    kept = [d for d in sorted(os.listdir(os.path.join(ROOT, "data")))
            if d.startswith("Session_")
            and os.path.isdir(os.path.join(ROOT, "data", d))
            and session_has_real_data(os.path.join(ROOT, "data", d))]
    print(f"\n[PROTECTED] {len(kept)} session folder(s) hold real captures "
          f"and are never touched:")
    for d in kept[:5]:
        print(f"    data/{d}")
    if len(kept) > 5:
        print(f"    ... and {len(kept) - 5} more")

    if conflicts:
        print("\n" + "!" * 72)
        print("CONFLICTS - resolve these yourself, the script will not choose:")
        for label, found in conflicts:
            print(f"\n  more than one {label}:")
            for r, size, when in found:
                print(f"    {when}   {size:>9,} B   {r}")
        print("\n  These differ. Whichever one your config points at is the "
              "one\n  that produced your results. Decide which is canonical "
              "before\n  handing over - do not let the ambiguity ship.")
        print("!" * 72)

    if caches:
        print(f"\n[caches] {len(caches)} __pycache__/.pytest_cache "
              f"{'will be DELETED' if a.purge_caches else 'found (use --purge-caches)'}")

    if not a.apply:
        print(f"\nDry run only. {total} item(s) would move. "
              f"Re-run with --apply to do it.")
        return 0

    moved = do_move(plan, True)
    write_manifest(moved)
    if a.purge_caches:
        for c in caches:
            shutil.rmtree(c, ignore_errors=True)
    print(f"\nMoved {len(moved)} item(s) into archive/.")
    print("Manifest: archive/MANIFEST.json  (python cleanup_workspace.py "
          "--restore --apply to undo)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
