"""Independent copies of experiment modules.

Some steps load a module a second time, under another name, so that they can change that copy's settings (its output
directory, its coordinate space, its pools) without touching the copy other steps use.  ``fresh_copy`` does this for a
module of this package: it executes the module's source again into a new module object.  The copy shares nothing with
the module that ``import`` returns, except the modules that both of them import.
"""
from __future__ import annotations

import importlib.util
import sys


def fresh_copy(module: str, name: str | None = None, register: bool = False, reuse: bool = False):
    """A new instance of the package module ``module`` (for example ``'experiments.self_coupling.core'``).

    name      the instance's ``__name__`` (default: ``module``)
    register  place the instance in ``sys.modules`` under ``name`` before its code runs (needed when its functions are
              pickled by module name, or when later code looks it up by that name)
    reuse     return the instance already registered under ``name`` instead of making a new one
    """
    name = name or module
    if reuse and name in sys.modules:
        return sys.modules[name]
    origin = importlib.util.find_spec(module).origin
    spec = importlib.util.spec_from_file_location(name, origin)
    copy = importlib.util.module_from_spec(spec)
    if register:
        sys.modules[name] = copy
    spec.loader.exec_module(copy)
    return copy
