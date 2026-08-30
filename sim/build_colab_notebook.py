#!/usr/bin/env python3
"""Rebuild SpongeNet_MCX_Colab.ipynb from the files in this directory.

WHY THIS EXISTS
---------------
The notebook carries the generator and its tests as embedded string literals,
because Colab has to write them to Drive before it can import them. That means
there are two copies of ~1500 lines of physics, and nothing stopping them from
drifting apart.

They did drift. The notebook was still shipping a 40 mm block, a single-cone
nail and a 22 mm depth range after all three had been corrected in the repo. A
notebook that silently generates a dataset from superseded geometry is worse
than no notebook, because the output looks completely normal.

So the embedded copies are GENERATED, never edited. Edit
mcx_dataset_generator.py and test_mcx_generator.py, run this, commit both.

    python3 sim/build_colab_notebook.py

It refuses to write if the sources do not import or their tests do not pass,
so the notebook can never contain a broken generator.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "SpongeNet_MCX_Colab.ipynb")
MODULE = os.path.join(HERE, "mcx_dataset_generator.py")
TESTS = [os.path.join(HERE, "test_mcx_generator.py"),
         os.path.join(HERE, "test_pmc_replay.py")]


def read(path):
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def guard_raw_string(src, name):
    """The source is embedded as r'''...'''. Anything containing that
    delimiter would end the literal early and produce a syntactically valid
    but silently truncated module."""
    if "'''" in src:
        raise SystemExit(
            f"{name} contains a triple-quote sequence and cannot be embedded "
            f"in an r'''...''' literal. Change the quoting in that file.")
    if src.rstrip().endswith("\\"):
        raise SystemExit(f"{name} ends with a backslash; that would escape "
                         f"the closing delimiter of the raw string.")


def cell(kind, text):
    lines = text.splitlines(keepends=True)
    c = {"cell_type": kind, "metadata": {}, "source": lines}
    if kind == "code":
        c["outputs"] = []
        c["execution_count"] = None
    return c


def geometry_banner():
    """Read the configuration out of the module without importing pmcx."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_g", MODULE)
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    lo, hi = g.reachable_z_tip_range()
    problems = g.validate_nail_geometry()
    return {
        "sponge": (g.SPONGE_X_MM, g.SPONGE_Y_MM, g.SPONGE_Z_MM),
        "voxel": g.VOXEL_MM,
        "entry": g.NAIL_ENTRY,
        "nail_len": g.NAIL_LEN_MM,
        "taper": g.NAIL_TAPER_LEN_MM,
        "shaft": g.NAIL_SHAFT_LEN_MM,
        "head": g.NAIL_HEAD_LEN_MM,
        "dias": (g.NAIL_TIP_DIA_MM, g.NAIL_DIA_MM, g.NAIL_HEAD_DIA_MM),
        "z_range": (lo, hi),
        "n_samples": g.N_SAMPLES,
        "n_photons": g.N_PHOTONS,
        "n_baselines": g.N_BASELINES,
        "problems": problems,
    }


# Cells that cannot run outside Colab. Everything else is executed for real by
# the check below. Keep this list as short as possible - each entry is a cell
# nobody verifies until the user runs it.
SKIP_PREFIXES = (
    "from google.colab import drive",   # needs Colab
    "!",                                # shell escapes: nvidia-smi, pip
)


def check_late_bound_paths(module_path):
    """Refuse to ship a module whose path constants are frozen into defaults.

    `def load_geometry(path=OPTODE_MAP)` captures OPTODE_MAP once, at import.
    The notebook then does `gen.OPTODE_MAP = MAP_PATH` and reasonably expects
    that to take effect. It does not. The function keeps opening the original
    relative filename.

    This is worse than an ordinary NameError because one of the two victims,
    load_detector_gains, catches its own failure and falls back to uniform
    gains. The run completes, the dataset looks right, and the per-pair noise
    weighting is silently wrong.

    The dry-run cannot catch it: it happens inside main(), which needs a GPU.
    So it is checked statically instead.
    """
    import ast
    tree = ast.parse(read(module_path))

    consts = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) \
                and isinstance(n.value.value, str):
            for t in n.targets:
                if isinstance(t, ast.Name) and t.id.isupper():
                    v = n.value.value
                    if v.endswith((".json", ".npz", ".npy", ".csv")) \
                            or "PATH" in t.id or "DIR" in t.id:
                        consts[t.id] = v

    offenders = []
    for n in ast.walk(tree):
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        a = n.args
        positional = list(a.posonlyargs) + list(a.args)
        pairs = list(zip(positional[len(positional) - len(a.defaults):],
                         a.defaults))
        pairs += [(k, d) for k, d in zip(a.kwonlyargs, a.kw_defaults)
                  if d is not None]
        for arg, default in pairs:
            if isinstance(default, ast.Name) and default.id in consts:
                offenders.append((n.lineno, n.name, arg.arg, default.id))

    if offenders:
        lines = "\n".join(
            f"    line {ln}: {fn}({arg}={const})" for ln, fn, arg, const in offenders)
        raise SystemExit(
            f"\n{len(offenders)} function(s) freeze a module-level path into a "
            f"default argument:\n{lines}\n\n"
            f"  Defaults are evaluated at import, so reassigning the module "
            f"constant later has no effect.\n"
            f"  Use `def f(path=None)` and `path = CONST if path is None else "
            f"path` inside the body.")
    print(f"  path constants: {sorted(consts)} - none frozen into defaults")


def dry_run(nb_path):
    """Execute the notebook's cells in order, in ONE namespace seeded only
    with ROOT.

    Seeding anything else is how a NameError ships. The first version of this
    check injected MODULE_PATH by hand, so the cell that used it appeared to
    work while the notebook itself could not define it. If a name is needed, a
    cell has to create it.

    Stops before the first cell that calls MCX, since there is no GPU here.
    """
    import contextlib
    import io
    import shutil
    import tempfile

    nb = json.load(open(nb_path, "r", encoding="utf-8"))
    root = tempfile.mkdtemp()
    try:
        for d in ("config", "data", "sim"):
            os.makedirs(os.path.join(root, d), exist_ok=True)
        shutil.copy(os.path.join(HERE, "..", "config", "optode_map.json"),
                    os.path.join(root, "config", "optode_map.json"))

        ns = {"__name__": "__main__", "ROOT": root}
        ran = skipped = 0
        for i, c in enumerate(nb["cells"]):
            if c["cell_type"] != "code":
                continue
            src = "".join(c["source"])
            s = src.strip()
            if not s:
                continue
            if s.startswith(SKIP_PREFIXES):
                skipped += 1
                continue
            if "gen.main(" in src or "run_dataset" in src or "smoke" in s[:80]:
                print(f"  cell {i:2d}: stopping - needs MCX/GPU")
                break
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    exec(compile(src, f"<cell {i}>", "exec"), ns)
            except Exception as e:
                print(buf.getvalue()[-1500:])
                raise SystemExit(
                    f"\ncell {i} FAILED on a clean kernel: "
                    f"{type(e).__name__}: {e}\n"
                    f"This is exactly what the user would hit. Fix the cell, "
                    f"do not work around it here.")
            ran += 1
            print(f"  cell {i:2d}: ok")
        print(f"  {ran} cells executed, {skipped} skipped (Colab-only)")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main():
    for path in [MODULE] + TESTS:
        if not os.path.exists(path):
            raise SystemExit(f"missing {path}")

    print("checking for import-time-frozen paths...")
    check_late_bound_paths(MODULE)

    print("running the test suites before embedding anything...")
    for t in TESTS:
        r = subprocess.run([sys.executable, t], capture_output=True, text=True)
        tail = (r.stdout or "").strip().splitlines()[-1:] or [""]
        print(f"  {os.path.basename(t):28s} {tail[0]}")
        if r.returncode != 0:
            raise SystemExit(
                f"{os.path.basename(t)} FAILED - refusing to build a notebook "
                f"around a generator that does not pass its own tests.")

    g = geometry_banner()
    if g["problems"]:
        for p in g["problems"]:
            print(f"  *** NAIL GEOMETRY: {p}")
        raise SystemExit("refusing to build: the nail geometry is inconsistent.")

    module_src = read(MODULE)
    test_src = read(TESTS[0])
    pmc_src = read(TESTS[1])
    for src, nm in ((module_src, "the generator"), (test_src, "the tests"),
                    (pmc_src, "the pMC tests")):
        guard_raw_string(src, nm)

    nb = json.load(open(NB, "r", encoding="utf-8"))
    cells = nb["cells"]

    # --- cell 0: the banner, regenerated so it cannot lie about the geometry
    sx, sy, sz = g["sponge"]
    dt, ds, dh = g["dias"]
    lo, hi = g["z_range"]
    cells[0] = cell("markdown", f"""# SpongeNet / BrainChip - MCX training-set generator

**This notebook is generated.** Do not edit the code cells that contain
`MODULE_SRC` or `TEST_SRC` - they are overwritten by
`sim/build_colab_notebook.py`. Edit the files in `sim/` and rebuild.

## What this run will produce

| | |
|---|---|
| sponge | {sx:.0f} x {sy:.0f} x {sz:.0f} mm, optodes on the `z = 0` face |
| voxel | {g['voxel']} mm |
| nail | {g['nail_len']:.0f} mm = {g['taper']:.0f} mm taper ({dt:.0f}->{ds:.0f} mm) + {g['shaft']:.0f} mm shaft ({ds:.0f} mm) + {g['head']:.0f} mm head ({dh:.0f} mm) |
| insertion | from the **{g['entry']}** face, tip pointing toward the optodes |
| labels | `(x, y, z_tip)`, with `z_tip` {lo:.0f}-{hi:.0f} mm below the optode face |
| samples | {g['n_samples']} |
| photons | {g['n_photons']:.0e} per source |
| baselines | {g['n_baselines']} pMC baselines along the mu_eff curve |

`z_tip` is the depth of the nail's TIP below the face the optodes sit on. It
means the same thing whichever face the nail entered, which is what lets the
same number travel all the way to the GUI.

## Order of cells

Run them top to bottom. Cell 7 is a self-test and a two-sample smoke run - if
that is not clean, stop, because cell 8 is the expensive one and it is
resumable but not free.
""")

    # --- locate and replace the embedded-source cells by content, not index
    def find(pred):
        for i, c in enumerate(cells):
            if pred("".join(c["source"])):
                return i
        raise SystemExit("could not locate a cell to replace; notebook layout "
                         "has changed more than this script understands.")

    # The paths cell owns every filename the later cells use. MODULE_PATH used
    # to be missing from it, and the cell that writes the generator referred to
    # it anyway - a NameError on a fresh kernel. It survived review because the
    # build-time check injected MODULE_PATH into the namespace by hand instead
    # of letting the notebook define it. Now the paths live in exactly one cell
    # and the check seeds nothing.
    i_paths = find(lambda s: s.startswith("import os, json, hashlib"))
    cells[i_paths] = cell("code", '''import os, json, hashlib

CONFIG_DIR = os.path.join(ROOT, "config")
DATA_DIR   = os.path.join(ROOT, "data")
SIM_DIR    = os.path.join(ROOT, "sim")
for d in (CONFIG_DIR, DATA_DIR, SIM_DIR):
    os.makedirs(d, exist_ok=True)

MAP_PATH    = os.path.join(CONFIG_DIR, "optode_map.json")
OUT_NPZ     = os.path.join(DATA_DIR, "spongenet_mcx_dataset.npz")
CKPT_NPZ    = os.path.join(DATA_DIR, "spongenet_mcx_checkpoint.npz")
MODULE_PATH = os.path.join(SIM_DIR, "mcx_dataset_generator.py")

if not os.path.exists(MAP_PATH):
    raise FileNotFoundError(
        f"optode_map.json not found at {MAP_PATH}.\\n"
        "Upload it from the repo's config/ folder before going further. "
        "Without it the geometry, the exclusions and the detector gains are "
        "all unknown, and every label in the dataset would be wrong.")

with open(MAP_PATH, "rb") as fh:
    raw = fh.read()
_m = json.loads(raw)
print("map sha256      :", hashlib.sha256(raw).hexdigest()[:16])
print("detectors       :", list(_m["detectors_VBPW34S"]))
print("850 nm sources  :", list(_m["leds_850nm"]))
print("min separation  :", _m["acquisition"]["min_valid_separation_mm"], "mm")
print("mu_eff measured :",
      _m.get("_optical_properties_measured", {}).get("mu_eff_per_mm", "MISSING"))
print("excluded now    :",
      _m.get("_dataset_exclusions", {}).get("excluded_sources", []),
      "(carried as a MASK - all valid pairs are still generated)")
print("detector gains  :",
      "present" if _m.get("_detector_response")
      else "MISSING - noise weighting will be uniform")
print()
print("module   ->", MODULE_PATH)
print("output   ->", OUT_NPZ)
print("checkpt  ->", CKPT_NPZ)
''')

    i_mod = find(lambda s: s.startswith("MODULE_SRC"))
    cells[i_mod] = cell("code", "MODULE_SRC = r'''\n" + module_src +
                        "'''\n"
                        "\nopen(MODULE_PATH, 'w', encoding='utf-8')"
                        ".write(MODULE_SRC)\n"
                        "print(f'wrote {len(MODULE_SRC):,} chars -> "
                        "{MODULE_PATH}')\n")

    # The tests are written AND RUN here. Writing them without running them
    # would turn the one cell that can catch a bad generator into a cell that
    # merely copies files, which is how this cell got neutered once already.
    i_tst = find(lambda s: s.startswith("TEST_SRC"))
    cells[i_tst] = cell("code",
                        "TEST_SRC = r'''\n" + test_src + "'''\n"
                        "PMC_SRC = r'''\n" + pmc_src + "'''\n"
                        "\nimport subprocess, sys\n"
                        "_failed = []\n"
                        "for nm, src in (('test_mcx_generator.py', TEST_SRC),\n"
                        "                ('test_pmc_replay.py', PMC_SRC)):\n"
                        "    p = os.path.join(SIM_DIR, nm)\n"
                        "    open(p, 'w', encoding='utf-8').write(src)\n"
                        "    env = dict(os.environ,\n"
                        "               SPONGENET_MODULE=MODULE_PATH,\n"
                        "               SPONGENET_MAP=MAP_PATH)\n"
                        "    r = subprocess.run([sys.executable, p],\n"
                        "                       capture_output=True, text=True,\n"
                        "                       env=env, cwd=SIM_DIR)\n"
                        "    print(r.stdout[-3000:] or r.stderr[-3000:])\n"
                        "    if r.returncode != 0:\n"
                        "        _failed.append(nm)\n"
                        "\n"
                        "assert not _failed, (\n"
                        "    f'{_failed} FAILED. Do not run cell 8 - a generator that does '\n"
                        "    f'not pass its own tests will still produce a dataset, and the '\n"
                        "    f'dataset will look completely normal.')\n"
                        "print('\\nboth suites pass.')\n")

    # --- a geometry confirmation cell, immediately before the expensive run
    banner = ("# Read the configuration back out of the module that was actually\n"
              "# written to Drive, and print it. If any line here is not what you\n"
              "# measured on the bench, STOP - the run below takes hours and the\n"
              "# output of a wrong geometry looks entirely normal.\n"
              "lo, hi = gen.reachable_z_tip_range()\n"
              "problems = gen.validate_nail_geometry()\n"
              "print(f'sponge   {gen.SPONGE_X_MM:.0f} x {gen.SPONGE_Y_MM:.0f} x "
              "{gen.SPONGE_Z_MM:.0f} mm')\n"
              "print(f'voxel    {gen.VOXEL_MM} mm')\n"
              "print(f'nail     {gen.NAIL_LEN_MM:.0f} mm  taper {gen.NAIL_TAPER_LEN_MM:.0f} "
              "({gen.NAIL_TIP_DIA_MM:.0f}->{gen.NAIL_DIA_MM:.0f} mm), '\n"
              "      f'shaft {gen.NAIL_SHAFT_LEN_MM:.0f} ({gen.NAIL_DIA_MM:.0f} mm), '\n"
              "      f'head {gen.NAIL_HEAD_LEN_MM:.0f} ({gen.NAIL_HEAD_DIA_MM:.0f} mm)')\n"
              "print(f'entry    {gen.NAIL_ENTRY} face')\n"
              "print(f'z_tip    {lo:.0f}-{hi:.0f} mm below the optode face')\n"
              "print(f'samples  {gen.N_SAMPLES},  {gen.N_PHOTONS:.0e} photons/source')\n"
              "assert not problems, problems\n"
              "print('\\ngeometry consistent.')\n")
    # Cell 6's summary named r_tip/r_head/taper, which described the old cone.
    # Regenerate it so it reports the sections the nail actually has.
    i_load = find(lambda s: s.startswith("import sys, importlib"))
    cells[i_load] = cell("code", """import sys, importlib
if SIM_DIR not in sys.path:
    sys.path.insert(0, SIM_DIR)

import mcx_dataset_generator as gen
importlib.reload(gen)

# Redirect the module's file constants at the Drive layout.
gen.OPTODE_MAP = MAP_PATH
gen.OUT_NPZ    = OUT_NPZ
gen.CKPT_NPZ   = CKPT_NPZ

lo, hi = gen.reachable_z_tip_range()
print(f"sponge      : {gen.SPONGE_X_MM:.0f} x {gen.SPONGE_Y_MM:.0f} x "
      f"{gen.SPONGE_Z_MM:.0f} mm, optodes on the z=0 face")
print(f"nail        : {gen.NAIL_LEN_MM:.0f} mm total  (MEASURED)")
print(f"              taper {gen.NAIL_TAPER_LEN_MM:.0f} mm, "
      f"{gen.NAIL_TIP_DIA_MM:.0f} -> {gen.NAIL_DIA_MM:.0f} mm dia")
print(f"              shaft {gen.NAIL_SHAFT_LEN_MM:.0f} mm, "
      f"{gen.NAIL_DIA_MM:.0f} mm dia")
print(f"              head  {gen.NAIL_HEAD_LEN_MM:.0f} mm, "
      f"{gen.NAIL_HEAD_DIA_MM:.0f} mm dia")
print(f"entry face  : {gen.NAIL_ENTRY}  (tip points toward the optodes)")
print(f"depth range : z_tip {lo:.0f} - {hi:.0f} mm below the optode face")
print(f"voxel       : {gen.VOXEL_MM} mm")
print(f"photons/src : {gen.N_PHOTONS:.0e}")
print(f"samples     : {gen.N_SAMPLES}")

geo = gen.load_geometry(MAP_PATH)
print("features    :", len(geo["kept"]), "pairs",
      f"({min(p['sep_mm'] for p in geo['kept']):.1f}-"
      f"{max(p['sep_mm'] for p in geo['kept']):.1f} mm)")

_p = gen.validate_nail_geometry()
print("geometry    :", _p if _p else "consistent")
""")

    i_full = find(lambda s: s.startswith("import time"))
    if not "".join(cells[i_full - 1]["source"]).startswith("# Read the config"):
        cells.insert(i_full, cell("code", banner))
    else:
        cells[i_full - 1] = cell("code", banner)

    nb["cells"] = cells
    with open(NB, "w", encoding="utf-8") as fh:
        json.dump(nb, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    print(f"\nwrote {NB}")
    print(f"  {len(cells)} cells, "
          f"{sum(len(''.join(c['source'])) for c in cells):,} chars")

    print("\ndry-running the notebook on a clean kernel...")
    dry_run(NB)
    print("\nnotebook builds and runs.")


if __name__ == "__main__":
    main()
