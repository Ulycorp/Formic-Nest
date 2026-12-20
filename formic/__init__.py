"""Formic Nest -- local engine of the Formic models: Formic V2 Flash (Qwen4-35B-A3B), Formic V1 (Qwen3.8-27B) and Formic
V1.5 (Inkling 2 Mini). The command line is formic/app.py, the model store formic/store.py, model loading and switching
formic/host.py."""
import os as _os
import sys as _sys
__version__ = "0.5.3"
# Formic V1 (F1 package): directory used by the V1 developer tools (python -m formic.cli, tools/) when --model is not given
DEFAULT_PKG = _os.environ.get("FORMIC_PKG") or ""
