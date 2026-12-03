"""Dat canh HOT3D/ARCTIC len BAN RIG CO DINH bang XOAY quanh truc dung + TINH TIEN (thay rig_select chi tinh tien).

Ban (he rig, giu nguyen nhu rig that): hinh hop TABLE_SIZES[0] = 100 x 60 cm, tam work_center, mat tren table_z, day 4 cm.
Moi doan: do goc yaw (buoc YAW_STEP) x vi tri tam vat khung 0 tren ban (luoi GRID); moi cach dat:
  - day vat khung 0 phai nam tron tren ban (le EDGE)
  - mat ban dat o MUC BAN THAT (table_level: do cao nhieu vat HOT3D cung nam nhat); vat dich cao hon -> tam do / be
  - KHUNG VI PHAM (cat doan tai khung vi pham dau tien): > HAND_PEN diem tay + cang tay cua mot tay (lun > PEN_EPS_HAND),
    hoac > OBJ_PEN diem vat (lun > PEN_EPS), nam TRONG lop mat ban (xy trong ban, z trong [table_z - TABLE_H, ...])
  - vung nhin: nhu rig_select (>= 2 camera thay tron vat; cat khi >= GAP khung lien tiep khong dat)
  - giu = min(vung nhin, khung vi pham dau tien); doan dat neu giu >= MIN_LEN va >= bat dau tuong tac + AFTER_GS
Chon cach dat giu dai nhat (bang nhau: nhieu khung >= 3 camera, roi gan work_center). Neu ban 100 x 60 chi dat < 90 % so
voi ban nho hon thi thu ban nho hon (TABLE_SIZES). Sau do tam do (support_geom.patches) cho cac lan vat nam yen khong co tay
cham ma khong nam tren ban.
Ra: <data>/clips_rig2.json (doan dat: rig_S 4x4 he canh -> he rig, table, patches, n_rig, split, thong ke) va
    <data>/rig_place_all.json. Dung: python -m palm.sim.rig_place --data ../recordings/task_grasp_data/palm_sim [--workers 8]
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from palm.sim.place_distractors import forearm
from palm.sim.rig_select import AFTER_GS, MIN_LEN, mesh_points, prefix_len, project

TABLE_SIZES = [(1.00, 0.60), (0.80, 0.50), (0.60, 0.40), (0.45, 0.30)]
TABLE_H, PEN_EPS, PEN_EPS_HAND, HAND_PEN, OBJ_PEN, EDGE = 0.04, 0.005, 0.015, 0.03, 0.02, 0.02
LEVEL_R, LEVEL_TOL, LEVEL_MAX_DROP = 0.8, 0.01, 0.10   # muc ban that: do cao nhieu vat HOT3D nam nhat (ban kinh LEVEL_R),
#                                                        chi nhan neu thap hon day vat dich <= LEVEL_MAX_DROP
YAW_STEP, GRID, TOP_VIS = 30, 0.05, 40


def Rz(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1.0]])


def make_S(yaw, p_xy, c0, z_shift):
    S = np.eye(4)
    S[:3, :3] = Rz(yaw)
    S[:3, 3] = [p_xy[0] - (Rz(yaw) @ c0)[0], p_xy[1] - (Rz(yaw) @ c0)[1], z_shift]
    return S


def table_level(data: Path, clip: str, z_sup: float, c0) -> tuple[float, str]:
    """Muc ban that (he canh) o khung 0: do cao day co nhieu vat (moi vat HOT3D trong chuoi, cach vat dich < LEVEL_R)
    nam nhat (+- LEVEL_TOL; bang nhau lay thap hon). Vat dich cach muc do <= LEVEL_TOL hoac thap hon -> dung day vat dich."""
    sp = data / "scene_objs" / f"{clip}.npz"
    if not sp.exists():
        return z_sup, "vat dich"
    s = np.load(sp)
    lv = []
    for u, T in zip(s["uids"], s["T"][:, 0].astype(float)):
        g = data / "assets" / "hot3d" / f"{int(u)}.glb"
        if not g.exists() or not np.isfinite(T).all():
            continue
        V = _verts(g) @ T[:3, :3].T + T[:3, 3]
        if np.linalg.norm(V[:, :2].mean(0) - c0[:2]) < LEVEL_R:
            lv.append(float(V[:, 2].min()))
    if not lv:
        return z_sup, "vat dich"
    lv = np.array(lv)
    cnt = np.array([np.sum(np.abs(lv - h) <= LEVEL_TOL) for h in lv])
    best = lv[cnt == cnt.max()].min()
    if z_sup <= best + LEVEL_TOL or z_sup - best > LEVEL_MAX_DROP:
        return z_sup, "vat dich"
    return float(best), f"muc {int(cnt.max())} vat"


_VC = {}


def _verts(p: Path) -> np.ndarray:
    if p not in _VC:
        import trimesh
        _VC[p] = np.asarray(trimesh.load(p, force="mesh", process=False).vertices, float)[::3]
    return _VC[p]


def place_clip(args):
    data, R, c, dev = args
    data = Path(data)
    p = data / "clips" / f"{c['clip']}.npz"
    if not p.exists():
        return dict(clip=c["clip"], ok=False, why="khong xuat duoc"), None
    z = np.load(p)
    meta = json.loads(str(z["meta"]))
    O = z["obj_T"].astype(np.float64)
    n = len(O)
    Vv, S400 = mesh_points(data, meta)
    V0 = Vv @ O[0, :3, :3].T + O[0, :3, 3]
    c0, z_sup = V0.mean(0), float(V0[:, 2].min())
    tz, wc = R["table_z"], np.array(R["work_center"], float)
    level, lvl_src = table_level(data, c["clip"], z_sup, c0)
    dz = tz - level
    foot = V0[V0[:, 2] < z_sup + 0.01][:, :2]                                      # day vat khung 0
    Sv = S400[::2]
    Pobj = np.einsum("nij,kj->nki", O[:, :3, :3], Sv) + O[:, None, :3, 3]         # (n,200,3) he canh
    fr = z["frames"]
    gs = int(np.searchsorted(fr, int(meta.get("grasp_start", fr[0]))))
    mv_ = np.nonzero(np.linalg.norm(O[:, :3, 3] - O[0, :3, 3], axis=1) > 0.01)[0]
    gs = min(gs, int(mv_[0])) if len(mv_) else gs
    # diem trong LOP MAT BAN (chi phu thuoc z, khong phu thuoc cach dat)
    lo, hi = tz - TABLE_H - dz, tz - PEN_EPS - dz                                 # khoang z he canh (vat)
    hi_h = tz - PEN_EPS_HAND - dz                                                   # tay: cho lun toi 1,5 cm (GT tay ty ban)
    slab = []                                                                       # (khung, nhom, x, y); nhom 0 = vat
    for f in range(n):
        q = Pobj[f]
        m = (q[:, 2] > lo) & (q[:, 2] < hi)
        slab += [(f, 0, x, y) for x, y in q[m, :2]]
    nh = {}
    for gi, s in ((1, "left"), (2, "right")):
        ok = z[f"{s}_ok"].astype(bool)
        for f in np.flatnonzero(ok):
            q = np.concatenate([z[f"{s}_verts"][f][::6].astype(np.float64), forearm(z[f"{s}_j21"][f].astype(np.float64))])
            nh[gi] = len(q)
            m = (q[:, 2] > lo) & (q[:, 2] < hi_h)
            slab += [(f, gi, x, y) for x, y in q[m, :2]]
    slab = np.array(slab, float).reshape(-1, 4)
    K = np.array(R["K"], float)
    W, H = int(R["W"]), int(R["H"])
    Tcw = [np.linalg.inv(np.array(cc["T_world_cam"], float)) for cc in R["cams"]]
    lim = {0: OBJ_PEN * Pobj.shape[1], 1: HAND_PEN * nh.get(1, 1), 2: HAND_PEN * nh.get(2, 1)}
    best_all = []
    for sx, sy in TABLE_SIZES:
        hx, hy = sx / 2, sy / 2
        xs = np.arange(wc[0] - hx, wc[0] + hx + 1e-9, GRID)
        ys = np.arange(wc[1] - hy, wc[1] + hy + 1e-9, GRID)
        PX = np.array([(x, y) for x in xs for y in ys])                            # (P,2) vi tri tam vat khung 0
        cands = []
        for yaw in range(0, 360, YAW_STEP):
            R2 = Rz(yaw)[:2, :2]
            fo = (foot - c0[:2]) @ R2.T                                             # (k,2) quanh tam
            okf = np.all((np.abs(fo[None, :, 0] + PX[:, None, 0] - wc[0]) <= hx - EDGE) &
                         (np.abs(fo[None, :, 1] + PX[:, None, 1] - wc[1]) <= hy - EDGE), axis=1)
            if not okf.any():
                continue
            Pk = PX[okf]
            first = np.full(len(Pk), n)
            if len(slab):
                q = (slab[:, 2:] - c0[:2]) @ R2.T                                    # (M,2)
                ins = (np.abs(q[:, None, 0] + Pk[None, :, 0] - wc[0]) <= hx) & (np.abs(q[:, None, 1] + Pk[None, :, 1] - wc[1]) <= hy)
                fi = slab[:, 0].astype(int)
                gi = slab[:, 1].astype(int)
                for g in (0, 1, 2):
                    sel = gi == g
                    if not sel.any():
                        continue
                    cnt = np.zeros((n, len(Pk)))
                    np.add.at(cnt, fi[sel], ins[sel].astype(float))
                    bad = cnt > lim[g]
                    has = bad.any(0)
                    first = np.where(has, np.minimum(first, bad.argmax(0)), first)
            for k in range(len(Pk)):
                cands.append((int(first[k]), yaw, Pk[k]))
        if not cands:
            continue
        cands.sort(key=lambda x: (-x[0], np.linalg.norm(x[2] - wc)))
        seen, pick = set(), []
        for fv, yaw, pxy in cands:                                                  # da dang goc, uu tien cat muon
            key = (yaw, round(pxy[0], 2), round(pxy[1], 2))
            if key in seen:
                continue
            seen.add(key)
            pick.append((fv, yaw, pxy))
            if len(pick) >= TOP_VIS:
                break
        for fv, yaw, pxy in pick:
            S = make_S(yaw, pxy, c0, dz)
            P = Pobj @ S[:3, :3].T + S[:3, 3]
            full = np.stack([project(P, T_, K, W, H).all(1) for T_ in Tcw], 1)
            nfull = full.sum(1)
            Lv = prefix_len(nfull >= 2)
            L = min(Lv, fv)
            best_all.append(dict(size=(sx, sy), yaw=yaw, pxy=pxy, S=S, L=int(L), Lvis=int(Lv), first_bad=int(fv),
                                 full3=float((nfull[:L] >= 3).mean()) if L else 0.0, full2=float((nfull[:L] >= 2).mean()) if L else 0.0,
                                 full4=float((nfull[:L] >= 4).mean()) if L else 0.0))
    row = dict(clip=c["clip"], split="dev" if c["clip"] in dev else "test", dataset=meta["dataset"], obj=meta.get("obj_name"),
               device=meta.get("device", meta["dataset"]), n=int(n), gs=gs, level_src=lvl_src,
               obj_above_table_cm=round((z_sup - level) * 100, 1))
    if not best_all:
        row.update(ok=False, why="vat khong dat vua ban nao")
        return row, None
    Lmax = max(b["L"] for b in best_all)
    for sx_sy in TABLE_SIZES:                                                       # ban lon nhat dat >= 90 % tot nhat
        bs = [b for b in best_all if b["size"] == sx_sy]
        if bs and max(b["L"] for b in bs) >= 0.9 * Lmax:
            best = max(bs, key=lambda b: (b["L"], b["full3"], -np.linalg.norm(b["pxy"] - wc)))
            break
    L = best["L"]
    ok = L >= MIN_LEN and L >= gs + AFTER_GS
    cut = "khong cat" if L >= n else ("vi pham" if best["first_bad"] < best["Lvis"] else "roi vung nhin")
    row.update(ok=bool(ok), n_keep=int(L), table=list(best["size"]), yaw=best["yaw"], pxy=[round(float(v), 3) for v in best["pxy"]],
               cut=cut, first_bad=best["first_bad"], Lvis=best["Lvis"], full2=round(best["full2"], 3), full3=round(best["full3"], 3),
               full4=round(best["full4"], 3))
    if not ok:
        return row, None
    entry = dict(c, rig_S=np.round(best["S"], 6).tolist(), rig_yaw=best["yaw"], rig_xy=row["pxy"], n_rig=int(L),
                 split=row["split"], table_size=list(best["size"]), table_level_scene=level,
                 rig2_stats={k: row[k] for k in ("cut", "full2", "full3", "full4", "level_src", "obj_above_table_cm")})
    return row, entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--clips", default="clips_full.json")
    ap.add_argument("--dev", default="clips_dev.json")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    data = Path(a.data).resolve()
    R = json.loads((data / "rig_pi4.json").read_text())
    allc = json.loads((data / a.clips).read_text())
    dev = {c["clip"] for c in json.loads((data / a.dev).read_text())}
    jobs = [(str(data), R, c, dev) for c in allc]
    rows, keep = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (row, entry) in enumerate(ex.map(place_clip, jobs, chunksize=2)):
            rows.append(row)
            if entry:
                keep.append(entry)
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(jobs)} | dat {len(keep)}", flush=True)
    from palm.sim.support_geom import patches_for
    for e in keep:
        e["table"] = dict(center=[R["work_center"][0], R["work_center"][1], R["table_z"] - TABLE_H / 2],
                          size=[e["table_size"][0], e["table_size"][1], TABLE_H], yaw=0.0)
        e["patches"] = patches_for(data, R, e)
    (data / "rig_place_all.json").write_text(json.dumps(rows, indent=1, default=float))
    (data / "clips_rig2.json").write_text(json.dumps(keep, indent=1))
    ok = [r for r in rows if r.get("ok")]
    for sp in ("dev", "test"):
        k_ = [r for r in ok if r["split"] == sp]
        print(sp, f"giu {len(k_)}/{sum(r.get('split') == sp for r in rows)}", "khung", sum(r["n_keep"] for r in k_),
              "| cat:", {x: sum(r["cut"] == x for r in k_) for x in ("khong cat", "vi pham", "roi vung nhin")})
    from collections import Counter
    print("co ban:", Counter(tuple(r["table"]) for r in ok), "| thiet bi:", Counter(r["device"] for r in ok),
          "| tam do:", sum(len(e["patches"]) for e in keep), "o", sum(bool(e["patches"]) for e in keep), "doan")
    bad = [r for r in rows if not r.get("ok")]
    print("loai:", len(bad), Counter(r.get("why", "ngan") for r in bad))


if __name__ == "__main__":
    main()
