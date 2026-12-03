"""Duong dan va sys.path dung chung cho Linux va Windows (FoundationPose / WiLoR cua giai doan 1).

Du lieu nhan thuc: $PALM_DATA/palm_sim (mac dinh <repo>/data/palm_sim); repo ngoai (FoundationPose, WiLoR, ...):
$PALM_REPOS (mac dinh <palm_sim>/repos); FoundationPose: $PALM_FP (mac dinh <repos>/FoundationPose).
Windows: mycpp (C++) duoc thay bang palm/sim/win/mycpp.py, ban sao FoundationPose da va bang win/patch_fp_win.py.
"""
import os
import sys
import tempfile
from pathlib import Path

WIN = os.name == "nt"
_SIM = Path(os.environ.get("PALM_DATA", Path(__file__).resolve().parents[2] / "data")) / "palm_sim"


def default_repos():
    return Path(os.environ["PALM_REPOS"]) if os.environ.get("PALM_REPOS") else _SIM / "repos"


def default_fp():
    return Path(os.environ["PALM_FP"]) if os.environ.get("PALM_FP") else default_repos() / "FoundationPose"


def default_data():
    return _SIM


def default_py(role):
    """Python cua tien trinh con: role 'obj' (FoundationPose) hoac 'hand' (WiLoR); dat PALM_PY_OBJ / PALM_PY_HAND."""
    return os.environ.get("PALM_PY_OBJ" if role == "obj" else "PALM_PY_HAND", sys.executable)


def setup_fp(fp=None):
    """Dua FoundationPose (va tren Windows: shim mycpp) len sys.path, chdir vao do. Tra ve Path cua repo."""
    fp = Path(fp or default_fp()).expanduser()
    if WIN:
        win = str(Path(__file__).with_name("win"))
        if win not in sys.path:
            sys.path.insert(0, win)
    sys.path.insert(0, str(fp))
    os.chdir(fp)
    return fp


def fp_debug_dir():
    return str(Path(tempfile.gettempdir()) / "fp_dbg")
