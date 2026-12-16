"""Formic Nest -- local engine of the Formic models: Formic V2 Flash (Qwen4-35B-A3B), Formic V1 (Qwen3.8-27B) and Formic
V1.5 (Inkling 2 Mini). The command line is formic/app.py, the model store formic/store.py, model loading and switching
formic/host.py."""
import os as _os
import sys as _sys
__version__ = "0.5.1"
# macOS: not available in this beta -- the Mac (Metal) version is written but not validated on a Mac yet. Every entry point
# stops with this message: the command line (formic.app.main) and the native library (formic.native.lib), through which
# every model runs. FORMIC_ALLOW_MACOS=1 lifts it, for the validation runs of the Mac version only.
MACOS_MESSAGE = ("Formic Nest is in beta and runs on NVIDIA GPUs only for now (Windows and Linux). The Mac version is coming "
                 "very soon; until then the engine cannot be used on macOS.")


def macos_blocked():
    """True on macOS (the Mac version is not available yet), unless FORMIC_ALLOW_MACOS=1."""
    return _sys.platform == "darwin" and _os.environ.get("FORMIC_ALLOW_MACOS", "") != "1"
# Formic V1 (F1 package): directory used by the V1 developer tools (python -m formic.cli, tools/) when --model is not given
DEFAULT_PKG = _os.environ.get("FORMIC_PKG") or ""
