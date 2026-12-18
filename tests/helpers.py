"""Loads solutions by path, since folders like ``01-machine-learning`` can't be imported."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent


def load_solution(challenge: str) -> ModuleType:
    """Import ``<challenge>/solution.py``, e.g. ``load_solution("01-machine-learning/softmax")``."""
    name = "solution_" + challenge.replace("/", "_").replace("-", "_")
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / challenge / "solution.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses look their module up here
        spec.loader.exec_module(module)
    return sys.modules[name]
