"""Va ban sao FoundationPose de chay tren Windows (chay lai nhieu lan van an toan - co dau PALM_WIN_PATCH).

1. Utils.py: cac import pytorch3d.renderer/structures (can extension C++ _C cua pytorch3d, khong dung tren duong
   model-based) duoc boc trong try/except. pytorch3d.transforms (Python thuan) van import binh thuong.
2. estimater.py: luoi tam '/tmp/<uuid>.obj' -> tempfile.gettempdir() (tren Windows '/tmp' la C:\\tmp, khong ton tai).
Dung: python patch_fp_win.py <thu muc FoundationPose>
"""
import sys
from pathlib import Path

TAG = "# PALM_WIN_PATCH"


def patch_utils(p):
    s = p.read_text(encoding="utf-8")
    if TAG in s:
        return "Utils.py: da va"
    lines = s.split("\n")
    idx = [i for i, l in enumerate(lines)
           if l.startswith("from pytorch3d.renderer") or l.startswith("from pytorch3d.structures")]
    assert idx and idx == list(range(idx[0], idx[-1] + 1)), f"khong tim thay khoi import pytorch3d lien tuc: {idx}"
    block = ["try:  " + TAG + " (pytorch3d.renderer can _C; khong dung o duong model-based)"]
    block += ["  " + lines[i] for i in idx]
    block += ["except Exception:", "  pass"]
    lines[idx[0]:idx[-1] + 1] = block
    p.write_text("\n".join(lines), encoding="utf-8")
    return f"Utils.py: boc {len(idx)} dong import pytorch3d.renderer"


def patch_estimater(p):
    s = p.read_text(encoding="utf-8")
    if TAG in s:
        return "estimater.py: da va"
    old = "self.mesh_path = f'/tmp/{uuid.uuid4()}.obj'"
    assert s.count(old) == 1, "khong tim thay dong mesh_path /tmp"
    s = s.replace(old, "self.mesh_path = os.path.join(tempfile.gettempdir(), f'{uuid.uuid4()}.obj')  " + TAG)
    s = s.replace("import yaml\n", "import yaml\nimport tempfile  " + TAG + "\n", 1)
    p.write_text(s, encoding="utf-8")
    return "estimater.py: /tmp -> tempfile.gettempdir()"


if __name__ == "__main__":
    fp = Path(sys.argv[1])
    print(patch_utils(fp / "Utils.py"))
    print(patch_estimater(fp / "estimater.py"))
