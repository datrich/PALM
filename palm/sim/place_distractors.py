"""Dat vat gay nhieu (tinh) len ban cho cac doan rig (palm.sim.rig_select), tinh truoc khi render (khong can Isaac).

Moi doan: chon N vat HOT3D khac vat dich (seed theo ten doan): uu tien 1 vat CUNG LOAI neu co (coc trang <-> coc hoa van,
chai, lon, hop giay...) de thu phan "vat tay se cham"; con lai ngau nhien, bo vat qua to (duong cheo > MAX_DIAG) va
keyboard. Tu the: tu the nam on dinh co xac suat cao nhat (trimesh.poses.compute_stable_poses) + quay ngau nhien quanh z.
Vi tri: ngau nhien trong dia R_PLACE quanh work_center cua rig, tren mat ban (table_z), nhan neu
  - moi diem vat nhieu cach moi diem vat dich (moi khung cua doan), tay GT va cang tay (moi khung, ca hai tay) >= CLEAR
  - cach cac vat nhieu da dat >= CLEAR_D, va >= 2 camera thay >= 80 % diem cua no (vat nhieu phai lot vao anh)
Pose luu trong HE RIG (render_isaac doi sang he canh). GT vat dich / tay khong doi. Doan cua rig_place (rig_S, table,
patches): vi tri ngau nhien tren mat ban huu han, vat nhieu nam tron tren ban, khong chong len tam do.
Ra: <data>/clips_rig_full_d3.json (= clips_rig_full.json + truong distractors).
Dung: python -m palm.sim.place_distractors --data ../recordings/task_grasp_data/palm_sim
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from palm.sim import fp_env
from palm.sim.rig_select import mesh_points, project

CAT = {"mug_white": "mug", "mug_patterned": "mug", "bottle_bbq": "bottle", "bottle_mustard": "bottle",
       "bottle_ranch": "bottle", "can_parmesan": "can", "can_soup": "can", "can_tomato_sauce": "can",
       "carton_milk": "carton", "carton_oj": "carton", "holder_black": "holder", "holder_gray": "holder",
       "food_vegetables": "food_box", "food_waffles": "food_box", "whiteboard_eraser": "whiteboard",
       "whiteboard_marker": "whiteboard", "spatula_red": "utensil", "spoon_wooden": "utensil",
       "potato_masher": "utensil", "dino_toy": "toy", "puzzle_toy": "toy", "birdhouse_toy": "toy"}
EXCLUDE = {"keyboard"}
MAX_DIAG, R_PLACE, CLEAR, CLEAR_D, TRIES = 0.30, 0.30, 0.03, 0.02, 400
ARM_LEN, ARM_SEG, ARM_RING = 0.32, 24, 5                       # = render_isaac.forearm


def forearm(j21):
    w, mid, idx, pky = j21[0], j21[9], j21[5], j21[17]
    d = w - mid
    d /= np.linalg.norm(d) + 1e-9
    x = idx - pky
    x -= d * np.dot(x, d)
    x /= np.linalg.norm(x) + 1e-9
    y = np.cross(d, x)
    half_w = max(0.022, 0.45 * np.linalg.norm(idx - pky))
    th = np.linspace(0, 2 * np.pi, ARM_SEG, endpoint=False)
    out = []
    for t in np.linspace(0, 1, ARM_RING):
        c = w + d * (-0.015 + t * ARM_LEN)
        a, b = half_w * (1 + 0.35 * t), 0.7 * half_w * (1 + 0.45 * t)
        out.append(c + np.outer(np.cos(th) * a, x) + np.outer(np.sin(th) * b, y))
    return np.concatenate(out)


def stable(mesh_path: Path, cache: dict):
    if mesh_path not in cache:
        m = trimesh.load(mesh_path, force="mesh", process=False)
        Ts, pr = trimesh.poses.compute_stable_poses(m, n_samples=1)
        T = Ts[int(np.argmax(pr))]
        S = trimesh.sample.sample_surface(m, 300, seed=0)[0] @ T[:3, :3].T + T[:3, 3]
        V = np.asarray(m.vertices) @ T[:3, :3].T + T[:3, 3]
        dz = -V[:, 2].min()                                   # mat day dung z = 0
        T = T.copy()
        T[2, 3] += dz
        S[:, 2] += dz
        cache[mesh_path] = (T, S, float(np.linalg.norm(np.ptp(V, 0))))
    return cache[mesh_path]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(fp_env.default_data()))
    ap.add_argument("--clips", default="clips_rig_full.json")
    ap.add_argument("--out", default="clips_rig_full_d3.json")
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    data = Path(a.data).resolve()
    R = json.loads((data / "rig_pi4.json").read_text())
    K = np.array(R["K"], float)
    W, H = int(R["W"]), int(R["H"])
    Tcw = [np.linalg.inv(np.array(c["T_world_cam"], float)) for c in R["cams"]]
    wc = np.array(R["work_center"], float)
    inst = json.loads((data / "assets" / "hot3d_instance.json").read_text())
    names = {k: v["instance_name"] for k, v in inst.items() if (data / "assets" / "hot3d" / f"{k}.glb").exists()}
    cache = {}
    pool = []
    for k, nm in sorted(names.items()):
        if nm in EXCLUDE:
            continue
        _, _, diag = stable(data / "assets" / "hot3d" / f"{k}.glb", cache)
        if diag <= MAX_DIAG:
            pool.append(k)
    print("kho vat nhieu:", len(pool), "/", len(names))
    clips = json.loads((data / a.clips).read_text())
    out, stats = [], dict(n3=0, sib=0, short=0)
    for c in clips:
        z = np.load(data / "clips" / f"{c['clip']}.npz")
        meta = json.loads(str(z["meta"]))
        n = int(c.get("n_rig") or len(z["obj_T"]))
        O = z["obj_T"][:n].astype(np.float64)
        Vv, S = mesh_points(data, meta)
        V0 = Vv @ O[0, :3, :3].T + O[0, :3, 3]
        c0, z_sup = V0.mean(0), float(V0[:, 2].min())
        if c.get("rig_S") is not None:                   # palm.sim.rig_place: xoay quanh z + tinh tien
            Sm = np.array(c["rig_S"], float)
        else:                                             # rig_select: chi tinh tien
            off = np.array(c["rig_offset"], float)
            Sm = np.eye(4)
            Sm[:3, 3] = [off[0] - c0[0], off[1] - c0[1], R["table_z"] - z_sup]
        obs = [(np.einsum("nij,kj->nki", O[:, :3, :3], S) + O[:, None, :3, 3]).reshape(-1, 3)]
        for s in ("left", "right"):
            ok = z[f"{s}_ok"][:n].astype(bool)
            if ok.any():
                obs.append(z[f"{s}_verts"][:n][ok][:, ::3].reshape(-1, 3))
                obs.append(np.concatenate([forearm(j.astype(np.float64)) for j in z[f"{s}_j21"][:n][ok]]))
        pts = np.concatenate(obs) @ Sm[:3, :3].T + Sm[:3, 3]
        for pb in c.get("patches", []):                   # tam do / be: khong dat vat nhieu chong len
            g = np.stack(np.meshgrid(*[np.linspace(-0.5, 0.5, 6)] * 3), -1).reshape(-1, 3)
            pts = np.r_[pts, g * np.array(pb["size"]) + np.array(pb["center"])]
        tree = cKDTree(pts)
        tb = c.get("table")
        tid = meta["mesh"].split(".")[0] if meta["dataset"] == "hot3d" else None
        tname = meta.get("obj_name")
        rng = np.random.default_rng(int(hashlib.md5(("distr" + c["clip"]).encode()).hexdigest()[:8], 16))
        cand = [k for k in pool if k != tid and names[k] != tname]
        sib = [k for k in cand if CAT.get(names[k]) and CAT.get(names[k]) == CAT.get(tname)]
        order = []
        if sib:
            order.append(sib[int(rng.integers(len(sib)))])
        rest = [k for k in cand if k not in order]
        order += [rest[i] for i in rng.permutation(len(rest))]
        placed, placed_pts = [], []
        for k in order:
            if len(placed) >= a.n:
                break
            Ts, Sd, diag = stable(data / "assets" / "hot3d" / f"{k}.glb", cache)
            for _ in range(TRIES):
                yaw = rng.uniform(0, 2 * np.pi)
                Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
                if tb:                                    # ban huu han (rig_place): vi tri ngau nhien tren mat ban
                    hx, hy = tb["size"][0] / 2, tb["size"][1] / 2
                    p = np.array([tb["center"][0] + rng.uniform(-hx, hx), tb["center"][1] + rng.uniform(-hy, hy), R["table_z"]])
                else:
                    r, th = R_PLACE * np.sqrt(rng.random()), rng.uniform(0, 2 * np.pi)
                    p = np.array([wc[0] + r * np.cos(th), wc[1] + r * np.sin(th), R["table_z"]])
                P = Sd @ Rz.T + p
                if tb and not (np.all(np.abs(P[:, 0] - tb["center"][0]) <= tb["size"][0] / 2 - 0.01)
                               and np.all(np.abs(P[:, 1] - tb["center"][1]) <= tb["size"][1] / 2 - 0.01)):
                    continue                              # vat nhieu phai nam tron tren ban
                if tree.query(P)[0].min() < CLEAR:
                    continue
                if placed_pts and min(cKDTree(q).query(P)[0].min() for q in placed_pts) < CLEAR_D:
                    continue
                if sum(project(P, T_, K, W, H).mean() >= 0.8 for T_ in Tcw) < 2:
                    continue
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = Rz, p
                T = T @ Ts
                placed.append(dict(id=k, name=names[k], cat=CAT.get(names[k]), same_cat=bool(sib) and k == order[0],
                                   T_rig=np.round(T, 6).tolist(), diag=round(diag, 3)))
                placed_pts.append(P)
                break
        stats["n3"] += len(placed) == a.n
        stats["sib"] += any(d["same_cat"] for d in placed)
        stats["short"] += len(placed) < a.n
        out.append(dict(c, distractors=placed))
    (data / a.out).write_text(json.dumps(out, indent=1))
    print(f"{len(out)} doan: du {a.n} vat {stats['n3']}, co vat cung loai {stats['sib']}, thieu {stats['short']}")
    print("vi du:", out[0]["clip"], [(d["name"], d["same_cat"]) for d in out[0]["distractors"]])


if __name__ == "__main__":
    main()
