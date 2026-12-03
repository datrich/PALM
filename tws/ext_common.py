"""Phan chung cho baseline NGOAI (chay trong moi truong rieng cua tung repo; chi can numpy / scipy + tws.gripper_bridge).

  iter_items(dir)       : doc cac goi mau test do tws.export_items xuat (cung mau, cung bam voi mo hinh cua ta)
  eval_poses(...)       : danh sach tu the grasp cua baseline (theo THU TU UU TIEN cua chinh no) -> voi moi gripper lay
                          tu the dau tien hop le theo kinematic cua ta (gripper_bridge.close), cham kha thi TWS / N* /
                          D_h y het cau noi -> cot br_<cach>_<gripper>_{found,feas,nstar,dh,width,drift,rank}
  Runner                : ghi tung doan vao <out>.partial.jsonl (flush + fsync), chay lai bo qua doan da xong, cuoi
                          cung ghi <out>.csv
Tu the = (c, u, a): c tam kep (giua hai ma, o do sau mieng dem), u truc kep (don vi), a huong tiep can (don vi, vuong
goc u). Tat ca trong he G cua mau (goc = khoi tam uoc luong, z huong len).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from tws import contact_physics as PH
from tws import gripper_bridge as GB


def iter_items(d):
    for f in sorted(Path(d).glob("[0-9]*.npz")):
        z = np.load(f, allow_pickle=False)
        for j in range(len(z["names"])):
            yield dict(name=str(z["names"][j]), hash=int(z["hashes"][j]), pts=z["pts"][j].astype(np.float64),
                       nrm=z["nrm"][j].astype(np.float64), y=z["y"][j].astype(np.float64),
                       tws=z["tws"][j][:int(z["n_tws"][j])].astype(np.float64), L=float(z["L"][j]),
                       dataset=str(z["dataset"][j]), task=str(z["task"][j]), object=str(z["object"][j]))


def eval_poses(it: dict, poses: list, method: str, grippers=None, keep_pose: bool = False) -> dict:
    """poses: [(c, u, a), ...] theo thu tu uu tien cua baseline. rank = vi tri (0 = de xuat so 1) cua tu the duoc dung.
    keep_pose: them br_<cach>_<gripper>_pose = GB.pose_of(grasp) cho mo phong."""
    pts, y = it["pts"], it["y"]
    z_sup = float(pts[:, 2].min())
    gt_pts = pts[(y >= PH.THR).any(1)]
    tree = cKDTree(gt_pts) if len(gt_pts) else None
    out = dict(file=it["name"], dataset=it["dataset"], task=it["task"], object=it["object"],
               br_gt_valid=float(y[:, 0].max() >= PH.THR and y[:, 1].max() >= PH.THR), **{f"n_{method}": len(poses)})
    for gname, g in (grippers or GB.GRIPPERS).items():
        k = f"br_{method}_{gname}"
        res, rank = None, -1
        for r, (c, u, a) in enumerate(poses):
            u = np.asarray(u, float) / np.linalg.norm(u)
            a = np.asarray(a, float) - (np.asarray(a, float) @ u) * u
            if np.linalg.norm(a) < 1e-6:
                continue
            gr = GB.close(pts, np.asarray(c, float), u, a / np.linalg.norm(a), g, z_sup)
            if gr is not None:
                res, rank = gr, r
                break
        if res is None:
            out.update({f"{k}_found": 0.0, f"{k}_feas": 0.0, f"{k}_nstar": np.nan, f"{k}_dh": np.nan,
                        f"{k}_width": np.nan, f"{k}_drift": np.nan, f"{k}_rank": np.nan})
            continue
        fe, ns = GB.score(res, it["tws"], it["L"])
        dh = float(tree.query(np.r_[res["Pp"], res["Pm"]])[0].mean() * 1000) if tree is not None else np.nan
        out.update({f"{k}_found": 1.0, f"{k}_feas": fe, f"{k}_nstar": ns if np.isfinite(ns) else np.nan,
                    f"{k}_dh": dh, f"{k}_width": res["width"], f"{k}_drift": 0.0, f"{k}_rank": float(rank)})
        if keep_pose:
            out[f"{k}_pose"] = GB.pose_of(res)
    return out


class Runner:
    """Ghi ket qua tung doan co checkpoint: out = duong dan khong duoi (vd .../eval_ext_cgn)."""

    def __init__(self, out):
        self.out = Path(out)
        self.part = self.out.with_suffix(".partial.jsonl")
        self.done = set()
        if self.part.exists():
            self.done = {json.loads(x)["file"] for x in self.part.read_text(encoding="utf8").splitlines() if x.strip()}
        self.fp = open(self.part, "a", encoding="utf8")

    def todo(self, name: str) -> bool:
        return name not in self.done

    def write(self, row: dict):
        self.fp.write(json.dumps(row, default=float) + "\n")
        self.fp.flush()
        os.fsync(self.fp.fileno())
        self.done.add(row["file"])

    def finish(self):
        """Ghi <out>.csv bang module csv chuan (moi truong baseline co the khong co pandas); nan ghi la 'nan'."""
        import csv
        self.fp.close()
        rows = [json.loads(x) for x in self.part.read_text(encoding="utf8").splitlines() if x.strip()]
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        tmp = self.out.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, self.out.with_suffix(".csv"))
        self.part.unlink()
        return len(rows)
