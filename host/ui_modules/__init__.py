"""SpongeNet UI modules — the three GUI windows and their shared base class.

    _app_base.py            tk.Tk or tk.Toplevel, decided at import time
    gui_app.py              Engineer  — bench diagnostics and calibration
    spongenet_live_app.py   Operator  — blind capture-to-prediction
    inference_gui.py        Analyst   — loading, scoring, comparing runs

Entry point is ../spongenet_app.py. These are kept here so host/ shows only
the things a user runs.

WHY THIS FILE PUTS ITSELF ON sys.path
-------------------------------------
The modules import each other by plain name (`import _app_base`,
`from inference_gui import ...`). Those imports work when a module is run
directly, because Python puts the script's own directory on sys.path — and
running any of these files directly is still supported.

Adding this directory to sys.path here makes the same plain-name imports
resolve when the package is imported instead, so both styles work and none of
the ~3,400 lines inside had to change to accommodate the move.
"""

import os
import sys

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)
