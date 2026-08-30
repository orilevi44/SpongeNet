#!/usr/bin/env python3
"""One window class, two lives: standalone root, or hosted child.

WHY THIS EXISTS
---------------
SpongeNet grew three Tkinter apps, each a `tk.Tk` subclass and therefore each
its own application root. That is correct when you run one of them directly,
and impossible when you want all three behind a single entry point: a process
can only have one Tk root, and a second one produces two event loops and a
window that never repaints.

Rather than rewrite three tested GUIs into frames - which would mean touching
~3400 lines of working code to change nothing a user can see - each app now
inherits from AppBase. AppBase is `tk.Tk` normally, and `tk.Toplevel` when
spongenet_app.py has already made a root.

Both classes support the entire surface the apps actually use: title(),
geometry(), minsize(), protocol("WM_DELETE_WINDOW", ...), after(), destroy().
So nothing else in those files changes, and running any of them directly still
works exactly as before.

THE ORDER MATTERS
-----------------
`class LiveApp(AppBase)` binds the base class when the module is IMPORTED. So
the host must call use_hosted_windows() BEFORE importing the app modules. Get
that backwards and the app is a second root again - silently, with a window
that draws once and then freezes. host_window() enforces it rather than
trusting the caller to remember.
"""
import tkinter as tk

_HOSTED = False
_LOCKED = False


def use_hosted_windows():
    """Make subsequently-imported apps children rather than roots.

    Must be called before importing gui_app / spongenet_live_app /
    inference_gui, and a Tk root must already exist.
    """
    global _HOSTED
    if _LOCKED:
        raise RuntimeError(
            "use_hosted_windows() was called after an app module had already "
            "been imported. The base class is bound at import time, so this "
            "call would have no effect and the app would open as a second Tk "
            "root. Move the call above the imports.")
    _HOSTED = True


def base():
    """The class app windows should inherit from, right now."""
    global _LOCKED
    _LOCKED = True
    return tk.Toplevel if _HOSTED else tk.Tk


def is_hosted():
    return _HOSTED
