"""Every module in the package imports. cognitive_scaffold did not in 0.5.0."""

import importlib
import pkgutil

import plato_torch


def test_every_submodule_imports():
    names = [m.name for m in pkgutil.walk_packages(plato_torch.__path__, "plato_torch.")]
    assert "plato_torch.cognitive_scaffold" in names
    for name in names:
        importlib.import_module(name)
