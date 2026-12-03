"""Chuyen du lieu 3D AffordanceNet (partial view, pkl cua tac gia) -> npz gon de huan luyen lai DGCNN (baseline #8).

AN TOAN: pkl la du lieu tai ve (khong tin cay) -> mo bang Unpickler HAN CHE, chi cho phep cac lop dung de dung lai mang
numpy va kieu co ban (khong goi duoc ham tuy y). Gap lop khac -> dung lai bao loi.
Dau ra <out>/partial_<split>.npz: xyz (M, 2048, 3) float32 (CHUA chuan hoa, nhu pkl), lab (M, 2048, 18) float16 (nhan lien
tuc 0..1 theo thu tu AFF), shape_id (M,), cls (M,) chuoi, view (M,) so. Ghi .tmp roi doi ten (chay lai = bo qua file da co).
Dung (venv aff): python -I convert_affnet.py --src <thu muc pkl> --out <thu muc npz> [--split val]
"""
from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path

import numpy as np

AFF = ['grasp', 'contain', 'lift', 'openable', 'layable', 'sittable', 'support', 'wrap_grasp', 'pourable', 'move',
       'displaY', 'pushable', 'pull', 'listen', 'wear', 'press', 'cut', 'stab']
ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
           ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
           ("numpy._core.multiarray", "scalar"), ("collections", "OrderedDict"), ("builtins", "set"),
           ("builtins", "frozenset"), ("builtins", "tuple"), ("builtins", "list"), ("builtins", "dict")}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"lop khong cho phep trong pkl: {module}.{name}")


def convert(src: Path, out: Path, split: str):
    f = out / f"partial_{split}.npz"
    if f.exists():
        print("da co", f)
        return
    with open(src / f"partial_{split}_data.pkl", "rb") as fp:
        data = SafeUnpickler(fp).load()
    print(f"{split}: {len(data)} vat", flush=True)
    assert list(data[0]["affordance"]) == AFF, data[0]["affordance"]
    xyz, lab, sid, cls, view = [], [], [], [], []
    for info in data:
        assert list(info["affordance"]) == AFF
        for v, d in info["partial"].items():
            c = np.asarray(d["coordinate"], np.float32)
            xyz.append(c)
            lab.append(np.stack([np.asarray(d["label"][a], np.float32).reshape(-1) for a in AFF], 1).astype(np.float16))
            sid.append(str(info["shape_id"]))
            cls.append(str(info["semantic class"]))
            view.append(int(v) if str(v).isdigit() else -1)
    del data
    tmp = out / f"partial_{split}.tmp.npz"
    np.savez(tmp, xyz=np.stack(xyz), lab=np.stack(lab), shape_id=np.array(sid), cls=np.array(cls), view=np.array(view))
    os.replace(tmp, f)
    print(f"XONG {f}: {len(xyz)} mau, {len(set(cls))} lop vat", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", nargs="+", default=["val", "train"])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in a.split:
        convert(Path(a.src), out, s)


if __name__ == "__main__":
    main()
