"""Every Python package of the repository is declared in pyproject.toml: one that is missing works from a clone but not from a wheel."""
import os, tomllib

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def test_every_package_is_declared():
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        declared = set(tomllib.load(f)["tool"]["setuptools"]["packages"])
    found = {os.path.relpath(d, ROOT).replace(os.sep, ".") for d, _, names in os.walk(os.path.join(ROOT, "formic"))
             if "__pycache__" not in d and any(n.endswith(".py") for n in names)}
    assert found - declared == set()
