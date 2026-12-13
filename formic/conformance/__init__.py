"""Conformance suite of the engine core (W11; built chantier by chantier since W0).

    python -m formic.conformance --model inkling --backend cuda --pkg <pkg> --cache <cache> [--only W0,W2] [--out results/conf.json]
    python -m formic.conformance --model f1 --backend cuda --layers 4           (F1, TEST-ONLY truncated graph on a 4 GB GPU)

Every check compares two exact paths and must find them identical (bit for bit / token for token), as registered in addendum E of
docs/CRITERES_INKLING.md and addendum I of docs/CRITERES_NUMERIQUES_R0V3.md. The suite is what a port (Metal, phase B) must pass."""
from .suite import CHECKS, run

__all__ = ["CHECKS", "run"]
