"""Zero core dependencies: core modules import stdlib only at runtime.

Optional enhancements (real PyTorch in reinforce/evolve/distill/
instinct_net, the [torch] backend bridge) must stay behind
try/except ImportError guards or lazy function-level imports, so the
package installs and runs with zero dependencies. Importing
plato_torch must never import torch.
"""
import ast
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "plato_torch"
# Legacy source-layout fallbacks, always inside try/except ImportError.
LEGACY = {"room_base", "room_sentiment", "room_presets", "contract",
          "presets"}


def _unguarded_external_imports(path):
    """External imports that would execute unconditionally at import
    time: module/class level, not inside try/except, not lazy inside a
    function."""
    tree = ast.parse(path.read_text())
    offenders = set()

    def visit(node, guarded, in_function):
        if isinstance(node, ast.Try):
            for child in node.body:
                visit(child, True, in_function)
            for handler in node.handlers:
                for child in handler.body:
                    visit(child, guarded, in_function)
            for child in node.orelse + node.finalbody:
                visit(child, guarded, in_function)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            in_function = True
        if isinstance(node, ast.Import) and not guarded and not in_function:
            offenders.update(a.name.split(".")[0] for a in node.names)
        if (isinstance(node, ast.ImportFrom) and node.level == 0
                and node.module and not guarded and not in_function):
            offenders.add(node.module.split(".")[0])
        for child in ast.iter_child_nodes(node):
            visit(child, guarded, in_function)

    visit(tree, guarded=False, in_function=False)
    return {name for name in offenders
            if name not in sys.stdlib_module_names
            and name != "plato_torch" and name not in LEGACY}


def test_core_modules_stdlib_only():
    offenders = {}
    for path in sorted(SRC.rglob("*.py")):
        external = _unguarded_external_imports(path)
        if external:
            offenders[str(path.relative_to(SRC))] = sorted(external)
    assert not offenders, f"unguarded external imports in core: {offenders}"


def test_torch_backend_import_is_lazy():
    tree = ast.parse((SRC / "backends" / "torch_backend.py").read_text())
    top_level = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level.add(node.module.split(".")[0])
    assert "torch" not in top_level


def test_importing_package_does_not_import_torch():
    code = (f"import sys; sys.path.insert(0, {str(SRC.parent)!r}); import plato_torch; "
            "from plato_torch.backends import get_backend; "
            "assert get_backend('statistical').available(); "
            "print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code],
                         check=False, capture_output=True, text=True,
                         timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"
