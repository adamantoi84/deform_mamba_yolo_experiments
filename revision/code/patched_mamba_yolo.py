"""Build a temporary, patched copy of Mamba-YOLO on the CPU, for the checks and counts that need the model code.

The clone (github.com/HZAI-ZJNU/Mamba-YOLO, commit 51f7be9) is copied, not modified. The compiled selective-scan kernel
is replaced by a stub that returns zeros: use this only where the values of the selective scan do not matter.
"""
import atexit
import importlib.util
import shutil
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_patch():
    """The patch module (code/paper2_patch.py) that every notebook of the revision embeds."""
    spec = importlib.util.spec_from_file_location("paper2_patch", HERE / "paper2_patch.py")
    pp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pp)
    return pp


def prepare(clone):
    """Copy and patch the clone, put it first on sys.path. Returns (patch module, path of the copy)."""
    import torch

    pp = load_patch()
    tmp = Path(tempfile.mkdtemp())
    atexit.register(shutil.rmtree, tmp, True)
    repo = tmp / "repo"
    shutil.copytree(clone, repo, ignore=shutil.ignore_patterns(".git"))
    pp.patch_paper2(repo, (HERE.parents[1] / "code/deform_ss2d.py").read_text(encoding="utf-8"), tmp / "no_data")
    stub = types.ModuleType("selective_scan_cuda_core")
    stub.fwd = lambda u, *_: (torch.zeros_like(u), None)
    sys.modules["selective_scan_cuda_core"] = stub
    sys.path.insert(0, str(repo))
    return pp, repo
