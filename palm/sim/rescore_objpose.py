"""Cham lai ket qua pose vat (palm.sim.eval_objpose, npz co fused + gt) voi bo do doi xung day du hon, khong chay lai tracking.

Doi xung hinh hoc gan dung: lech be mat trung binh <= min(4 mm, 2.5 % duong kinh), phan vi 95 <= min(5 mm, 3 % duong
kinh) VA trung binh <= 10 % quang dich chuyen cua phep xoay;
truc ung vien = 3 truc chinh (thu moi goc 10 do -> lien tuc neu du) + 300 huong Fibonacci tren nua cau (thu goc 60, 72,
90, 120, 180 va boi so) -> bat duoc vat dang khoi lap phuong / lang tru ma truc chinh khong xac dinh.
Ghi them vao npz cua lan chay: eR_sym2, et_sym2 (theo khung). Tom tat in ra va ghi rescore.json.
Dung (env fp tren server): python -m palm.sim.rescore_objpose --data ~/palm_ws/data --run A_gt_d435
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from palm.sim.eval_objpose import SYM_TOL_MM, load_mesh

SYM_REL, SYM_RATIO2 = 0.025, 0.10     # chat hon eval_objpose: lech <= min(4 mm, 2.5 % duong kinh) va <= 10 % quang dich
SYM_P95_MM, SYM_P95_REL = 5.0, 0.03   # va phan vi 95 cua lech <= min(5 mm, 3 % duong kinh) (kieu MSSD cua BOP: quai coc
#                                       pha doi xung du chiem it be mat)


def fib_dirs(n=300):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - i / n)                    # nua cau tren
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def sym_set(mesh: trimesh.Trimesh) -> np.ndarray:
    pts = trimesh.sample.sample_surface_even(mesh, 1500, seed=0)[0]
    ref = cKDTree(trimesh.sample.sample_surface_even(mesh, 20000, seed=1)[0])
    c = pts.mean(0)
    X = pts - c

    diam = float(np.linalg.norm(X, axis=1).max() * 2 * 1000)
    tol = min(SYM_TOL_MM, SYM_REL * diam)

    tol95 = min(SYM_P95_MM, SYM_P95_REL * diam)

    def ok(R):
        dv = ref.query(X @ R.T + c)[0] * 1000
        disp = np.linalg.norm(X @ R.T - X, axis=1).mean() * 1000
        return dv.mean() <= tol and np.percentile(dv, 95) <= tol95 and dv.mean() <= SYM_RATIO2 * disp

    Rs = []
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    for ax in Vt:                                                    # lien tuc quanh truc chinh
        good = [g for g in range(10, 360, 10) if ok(Rotation.from_rotvec(ax * np.radians(g)).as_matrix())]
        if len(good) >= 34:
            Rs += [Rotation.from_rotvec(ax * np.radians(g)).as_matrix() for g in range(2, 360, 2)]
    for ax in fib_dirs():                                            # roi rac quanh moi huong
        for base in (180, 120, 90, 72, 60):
            R1 = Rotation.from_rotvec(ax * np.radians(base)).as_matrix()
            if ok(R1):
                Rs += [Rotation.from_rotvec(ax * np.radians(base * k)).as_matrix() for k in range(1, 360 // base)]
    if not Rs:
        return np.zeros((0, 4, 4))
    # bo trung (goc giua 2 phep xoay < 3 do)
    Q = Rotation.from_matrix(np.stack(Rs)).as_quat()
    keep = []
    for q in Q:
        if all(abs(np.dot(q, k)) < np.cos(np.radians(1.5)) for k in keep):
            keep.append(q)
    out = []
    for q in keep:
        S = np.eye(4)
        S[:3, :3] = Rotation.from_quat(q).as_matrix()
        S[:3, 3] = c - S[:3, :3] @ c
        out.append(S)
    return np.stack(out)


def sym_err(Tp, Tg, S):
    """min theo {I} u S cua (e_R, e_t) - chon phan tu nho nhat theo e_R + e_t/10."""
    allS = np.concatenate([np.eye(4)[None], S]) if len(S) else np.eye(4)[None]
    Rg = Tg[:3, :3] @ allS[:, :3, :3]
    tg = (Tg[:3, :3] @ allS[:, :3, 3].T).T + Tg[:3, 3]
    c = (np.einsum("ij,sij->s", Tp[:3, :3], Rg) - 1) / 2
    eR = np.degrees(np.arccos(np.clip(c, -1, 1)))
    et = np.linalg.norm(tg - Tp[:3, 3], axis=1) * 1000
    k = int(np.argmin(eR + et / 10))
    return eR[k], et[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--pass", dest="pas", default="")
    a = ap.parse_args()
    data = Path(a.data).expanduser()
    run = data / "eval_obj" / a.run
    pas = a.pas or a.run.split("_")[0]
    cache = {}
    rows = []
    for p in sorted(run.glob("*.npz")):
        clip = p.stem
        info = json.loads((data / "render" / pas / clip / "cams.json").read_text())
        key = info["meta"]["mesh"]
        if key not in cache:
            cache[key] = sym_set(load_mesh(data, info["meta"]))
        S = cache[key]
        z = dict(np.load(p))
        n = len(z["gt"])
        eR2, et2 = np.full(n, np.nan), np.full(n, np.nan)
        for f in range(n):
            if np.isfinite(z["fused"][f]).all():
                eR2[f], et2[f] = sym_err(z["fused"][f], z["gt"][f], S)
        z["eR_sym2"], z["et_sym2"] = eR2, et2
        np.savez_compressed(p, **z)
        ev = z["inrig"]
        ok = ev & np.isfinite(et2)
        fail = ev & (~np.isfinite(et2) | (np.nan_to_num(et2, nan=1e9) > 20) | (np.nan_to_num(eR2, nan=1e9) > 15))
        rows.append(dict(clip=clip, n_sym=len(S), n_eval=int(ev.sum()),
                         eR=float(np.median(eR2[ok])) if ok.any() else None, et=float(np.median(et2[ok])) if ok.any() else None,
                         fail=float(fail[ev].mean()) if ev.any() else None))
    (run / "rescore.json").write_text(json.dumps(dict(n_sym={k: len(v) for k, v in cache.items()}, clips=rows), indent=1))
    print(json.dumps({k: len(v) for k, v in cache.items()}))
    print(f"{len(rows)} doan cham lai")


if __name__ == "__main__":
    main()
