"""Xuat GT cua tung doan (palm.sim.select_clips) de render trong Isaac va cham diem: chay tren the CPU server (env tg).

Dung lai bo doc GT cu (contactsim.datasets, chi doc). Moi doan -> <out>/clips/<clip>.npz:
  obj_T (n,4,4)   vat -> the gioi (HOT3D: pose vat; ARCTIC: pose phan bottom = khung vat)
  art (n,)        goc khop ARCTIC (rad), HOT3D = 0
  <side>_verts (n,778,3) f32, <side>_ok (n,), <side>_j21 (n,21,3) f32   side = left/right; j21 thu tu OpenPose
  faces_left, faces_right, frames (chi so khung trong chuoi), fps, meta (json: kiem tra dung yen, goc khop, ...)
ARCTIC: luoi co texture mesh_tex.obj (mm) duoc xoay phan top theo goc khop TRUNG BINH cua doan -> <out>/meshes/<clip>.obj
(+ material); chi giu doan ma sai so do coi vat la cung (max |goc - trung binh| x ban kinh lon nhat cua top quanh truc
khop) <= ART_MAX_MM. HOT3D: dung glb goc.
Dau doan: lui f0 ve cua so PRE_CHECK khung gan nhat (trong SEARCH khung truoc khi cam) ma vat dung yen
(<= STATIC_MM, STATIC_DEG so voi khung dau cua so); khong tim thay -> giu f0 va ghi pre_static = false.
Moi doan xong ghi file ngay (ghi tam .part roi doi ten) -> chay lai se bo qua doan da co.
Dung: python -m palm.sim.export_clips --clips clips_dev.json --out ~/palm_ws/data
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from contactsim import datasets as D  # noqa: E402

# 16 khop MANO (smplx: 0 co tay, 1-3 tro, 4-6 giua, 7-9 ut, 10-12 ap ut, 13-15 cai) + 5 dau ngon (dinh smplx)
TIPS = [744, 320, 443, 554, 671]                     # cai, tro, giua, ap ut, ut
MANO_TO_OPENPOSE = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
ART_MAX_MM = 2.0
# Truc len cua the gioi HOT3D theo thiet bi (kiem 29/11/2026 bang quy dao kinh so voi vat, 64 chuoi): Aria +z, Quest 3 +y.
# Bo doc contactsim coi moi chuoi la z len -> xoay chuoi Quest ve z len (cu +y -> moi +z). ARCTIC da z len (camera deo dau).
R_YUP_TO_ZUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
WORLD_TAG = "z_up_v2"
PRE_CHECK = 25                                       # khung dau dung de kiem tra vat dung yen
SEARCH, STATIC_MM, STATIC_DEG = 90, 2.0, 1.0


def j_regressor(side: str):
    layer = D.mano_layer(D.MANO_DIR, side, False)
    return np.asarray(layer.J_regressor, np.float64)


def joints21(h, Jreg) -> np.ndarray:
    """Khop dat tu the CHINH XAC: p_j = T_seg_j [J_rest_j; 1] (T_seg = bien doi tuong doi LBS + offset), + dau ngon."""
    Jr = Jreg @ h.v_rest                                                    # (16,3) tu the nghi da cong shape
    J = np.einsum("nkij,kj->nki", h.T_seg[:, :, :3, :3], Jr) + h.T_seg[:, :, :3, 3]
    J = np.concatenate([J, h.verts[:, TIPS]], 1)
    return J[:, MANO_TO_OPENPOSE].astype(np.float32)


def rel_motion(T: np.ndarray):
    d = np.linalg.norm(T[:, :3, 3] - T[0, :3, 3], axis=1) * 1000
    a = np.degrees(np.linalg.norm(Rotation.from_matrix(T[0, :3, :3].T @ T[:, :3, :3]).as_rotvec(), axis=1))
    return d, a


_TOP = {}


def arctic_top_mask(obj: str) -> np.ndarray:
    """Dinh nao cua mesh_tex.obj thuoc phan top: dinh gan nhat tren top.obj hay bottom.obj (cung khung, mm)."""
    if obj not in _TOP:
        d = D.DATA / "arctic/meta/object_vtemplates" / obj
        vt = load_obj_v(d / "mesh_tex.obj")
        dt, _ = cKDTree(load_obj_v(d / "top.obj")).query(vt)
        db, _ = cKDTree(load_obj_v(d / "bottom.obj")).query(vt)
        _TOP[obj] = dt < db
    return _TOP[obj]


def load_obj_v(p: Path) -> np.ndarray:
    return np.array([list(map(float, ln.split()[1:4])) for ln in open(p) if ln.startswith("v ")])


def arctic_mesh(obj: str, angle: float, dst: Path):
    """mesh_tex.obj voi phan top xoay R_z(-angle) (nhu arctic_load), doi mm -> m; chep material."""
    src = D.DATA / "arctic/meta/object_vtemplates" / obj
    top = arctic_top_mask(obj)
    R = Rotation.from_rotvec([0.0, 0.0, -angle]).as_matrix()
    out, k = [], 0
    for ln in open(src / "mesh_tex.obj"):
        if ln.startswith("v "):
            v = np.array(list(map(float, ln.split()[1:4])))
            if top[k]:
                v = R @ v
            k += 1
            out.append("v %.6f %.6f %.6f\n" % tuple(v / 1000.0))
        elif ln.startswith("mtllib"):
            out.append(f"mtllib {dst.stem}.mtl\n")
        else:
            out.append(ln)
    tmp = dst.with_suffix(".obj.part")
    tmp.write_text("".join(out))
    os.replace(tmp, dst)
    mtl = (src / "material.mtl").read_text().replace("material.jpg", f"{obj}_material.jpg")
    dst.with_suffix(".mtl").write_text(mtl)
    if not (dst.parent / f"{obj}_material.jpg").exists():
        shutil.copy(src / "material.jpg", dst.parent / f"{obj}_material.jpg")


def static_start(T: np.ndarray, start: int) -> int | None:
    """f0 lon nhat <= start - PRE_CHECK sao cho [f0, f0 + PRE_CHECK) dung yen; tim trong SEARCH khung truoc start."""
    for f0 in range(start - PRE_CHECK, max(-1, start - SEARCH - 1), -1):
        d, a = rel_motion(T[f0:f0 + PRE_CHECK])
        if d.max() <= STATIC_MM and a.max() <= STATIC_DEG:
            return f0
    return None


def export(c: dict, seq, out: Path, Jreg: dict) -> dict:
    meta = dict(c)
    if c["dataset"] == "hot3d":
        Tfull = [p for p in seq.parts if p.mesh_key == c["mesh_key"]]
        Tfull = Tfull[0].T if Tfull else None
    else:
        Tfull = [p for p in seq.parts if p.name == "bottom"][0].T
    s0 = static_start(Tfull, c["grasp_start"]) if Tfull is not None else None
    f0 = s0 if s0 is not None else c["f0"]
    f1 = min(c["f1"] + (c["f0"] - f0 if s0 is not None and f0 < c["f0"] else 0), seq.n)
    f1 = min(f1, f0 + 300)
    meta.update(f0=int(f0), f1=int(f1), pre_static=s0 is not None)
    sl = slice(f0, f1)
    if c["dataset"] == "hot3d":
        if Tfull is None:
            raise ValueError(f"khong thay vat {c['mesh_key']} trong chuoi")
        T = Tfull[sl]
        art = np.zeros(len(T))
        meta["mesh"] = str(D.mesh_file(c["mesh_key"])[0].name)
        oks = {s: seq.extra["hand_ok"][s][sl] for s in D.SIDES}
    else:
        T = Tfull[sl]
        art = seq.extra["articulation"][sl]
        obj = c["seq"].split("__")[1].split("_")[0]
        vt = load_obj_v(D.DATA / "arctic/meta/object_vtemplates" / obj / "mesh_tex.obj")[arctic_top_mask(obj)]
        r_max = float(np.linalg.norm(vt[:, :2], axis=1).max()) / 1000.0            # m, ban kinh quanh truc z
        err_mm = r_max * float(np.abs(art - art.mean()).max()) * 1000.0
        meta.update(art_range_deg=float(np.degrees(art.max() - art.min())), art_err_mm=err_mm,
                    art_mean_rad=float(art.mean()), mesh=f"{c['clip']}.obj")
        if err_mm > ART_MAX_MM:
            raise ValueError(f"coi la vat cung sai toi {err_mm:.1f} mm > {ART_MAX_MM} (goc khop doi "
                             f"{meta['art_range_deg']:.1f} do)")
        arctic_mesh(obj, float(art.mean()), out / "meshes" / meta["mesh"])
        oks = {s: np.ones(f1 - f0, bool) for s in D.SIDES}
    d, a = rel_motion(T[:PRE_CHECK])
    meta.update(pre_static_mm=float(d.max()), pre_static_deg=float(a.max()), n=int(f1 - f0))
    Rw = np.eye(3)
    if c["dataset"] == "hot3d":
        dev = (D.HOT3D / "sequences" / c["seq"] / "device.txt").read_text().strip().lower()
        if dev != seq.extra.get("device"):
            raise ValueError(f"device.txt = {dev} nhung bo doc suy ra {seq.extra.get('device')}")
        meta["device"] = dev
        if dev == "quest":
            Rw = R_YUP_TO_ZUP
    meta.update(world=WORLD_TAG, world_rot=Rw.tolist())
    T = T.copy()
    T[:, :3, :3] = Rw @ T[:, :3, :3]
    T[:, :3, 3] = T[:, :3, 3] @ Rw.T
    arrs = dict(obj_T=T.astype(np.float64), art=art.astype(np.float64), frames=np.arange(f0, f1), fps=np.float64(seq.fps))
    for s in D.SIDES:
        h = seq.hands[s]
        arrs[f"{s}_verts"] = (h.verts[sl] @ Rw.T).astype(np.float32)
        arrs[f"{s}_ok"] = np.asarray(oks[s], bool)
        J = joints21(type("H", (), dict(v_rest=h.v_rest, T_seg=h.T_seg[sl], verts=h.verts[sl])), Jreg[s])
        arrs[f"{s}_j21"] = (J.astype(np.float64) @ Rw.T).astype(np.float32)
        arrs[f"faces_{s}"] = h.faces.astype(np.int32)
    arrs["meta"] = np.array(json.dumps(meta))
    tmp = out / "clips" / f"{c['clip']}.part.npz"
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, out / "clips" / f"{c['clip']}.npz")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", default=str(Path.home() / "palm_ws/data"))
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    (out / "clips").mkdir(parents=True, exist_ok=True)
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    clips = json.loads(Path(a.clips).read_text())
    Jreg = {s: j_regressor(s) for s in D.SIDES}
    log = out / "export_log.jsonl"
    cur, seq, t0 = None, None, time.time()
    for i, c in enumerate(sorted(clips, key=lambda c: (c["dataset"], c["seq"]))):
        if (out / "clips" / f"{c['clip']}.npz").exists():
            continue
        try:
            if (c["dataset"], c["seq"]) != cur:
                name = c["seq"] if c["dataset"] == "hot3d" else c["seq"].replace("__", "/")
                seq = D.LOADERS[c["dataset"]][1](name)
                cur = (c["dataset"], c["seq"])
            m = export(c, seq, out, Jreg)
            rec = dict(clip=c["clip"], ok=True, n=m["n"], static=m["pre_static"], pre_mm=round(m["pre_static_mm"], 2),
                       pre_deg=round(m["pre_static_deg"], 2), art_mm=round(m.get("art_err_mm", 0.0), 2))
        except Exception as e:                                             # noqa: BLE001
            rec = dict(clip=c["clip"], ok=False, err=f"{type(e).__name__}: {e}")
        with open(log, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{i + 1}/{len(clips)} {time.time() - t0:.0f}s] {rec}", flush=True)
    print("XONG", flush=True)


if __name__ == "__main__":
    main()
