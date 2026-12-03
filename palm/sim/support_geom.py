"""Mat do huu han cho canh rig (thay mat phang vo han cua render_isaac cu), tinh tu GT, he RIG (p_rig = S p_canh):
  S      : 4x4 he canh -> he rig. Doan cua palm.sim.rig_place co truong rig_S (xoay quanh z + tinh tien); doan cu
           (rig_select) chi tinh tien: t = (rig_offset - tam vat khung 0, table_z - diem thap nhat khung 0)
  ban    : hop table (truong table cua doan, mac dinh TABLE_X x TABLE_Y tai work_center), mat tren o table_z
  tam do : moi lan vat NAM YEN (toc do tam < REST_V trong >= REST_MIN khung) ma KHONG co tay cham (dinh tay cach mat vat
           > TOUCH_M trong >= FREE_MIN khung lien tiep cua lan do) va KHONG nam tren ban (day vat lech mat ban > ON_TOL hoac
           ngoai mep ban) -> hop mong ngay duoi vat: mat tren = diem thap nhat cua vat, rong = hop bao xy cua day vat + LE
Thong ke kiem: ti le khung-tay co > 10 % dinh nam TRONG ban / tam do (tay xuyen mat do = canh sai), vat xuyen ban.
Dung (PC): python -m palm.sim.support_geom --data <palm_sim> [--clips clips_rig2.json] -> <data>/support/<clip>.json"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

TABLE_X, TABLE_Y, TABLE_H, TABLE_YAW = 1.00, 0.60, 0.04, 0.0
REST_V, REST_MIN, FREE_MIN = 0.02, 10, 5          # m/s, khung, khung
TOUCH_M, ON_TOL, LE, PATCH_H = 0.01, 0.01, 0.03, 0.02
FLOOR_DROP = 0.75                                 # m: san duoi mat ban (ban cao 75 cm)


def mesh_vertices(data: Path, meta: dict) -> np.ndarray:
    p = data / "assets" / "hot3d" / meta["mesh"] if meta["dataset"] == "hot3d" else data / "meshes" / meta["mesh"]
    return np.asarray(trimesh.load(p, force="mesh", process=False).vertices, float)


def scene_to_rig(entry: dict, O: np.ndarray, Vv: np.ndarray, rig: dict) -> np.ndarray:
    if entry.get("rig_S") is not None:
        return np.array(entry["rig_S"], float)
    off = entry.get("rig_offset") or rig["work_center"]
    V0 = Vv @ O[0, :3, :3].T + O[0, :3, 3]
    c0 = V0.mean(0)
    S = np.eye(4)
    S[:3, 3] = [off[0] - c0[0], off[1] - c0[1], rig["table_z"] - float(V0[:, 2].min())]
    return S


def table_box(rig: dict, entry: dict | None = None) -> dict:
    if entry and entry.get("table"):
        return entry["table"]
    sx, sy = (entry or {}).get("table_size", (TABLE_X, TABLE_Y))
    wc = rig["work_center"]
    return dict(center=[wc[0], wc[1], rig["table_z"] - TABLE_H / 2], size=[sx, sy, TABLE_H], yaw=TABLE_YAW)


def in_box(P: np.ndarray, box: dict, tol=0.0) -> np.ndarray:
    c = np.asarray(box["center"], float); s = np.asarray(box["size"], float) / 2 + tol
    ca, sa = np.cos(-box.get("yaw", 0.0)), np.sin(-box.get("yaw", 0.0))
    d = P - c
    x = ca * d[..., 0] - sa * d[..., 1]; y = sa * d[..., 0] + ca * d[..., 1]
    return (np.abs(x) <= s[0]) & (np.abs(y) <= s[1]) & (np.abs(d[..., 2]) <= s[2])


def on_table_xy(P: np.ndarray, box: dict) -> np.ndarray:
    top = dict(box, center=[box["center"][0], box["center"][1], 0.0], size=[box["size"][0], box["size"][1], 1e9])
    return in_box(np.c_[P[..., :2], np.zeros(P.shape[:-1])], top)


def xf(P: np.ndarray, S: np.ndarray) -> np.ndarray:
    return P @ S[:3, :3].T + S[:3, 3]


def compute(z, Vv: np.ndarray, rig: dict, entry: dict, n: int | None = None) -> dict:
    O = z["obj_T"]
    n = n or int(entry.get("n_rig", len(O)))
    O = O[:n]
    S = scene_to_rig(entry, O, Vv, rig)
    box = table_box(rig, entry)
    P = xf(np.einsum("nij,kj->nki", O[:, :3, :3], Vv) + O[:, None, :3, 3], S)      # (n,V,3) he rig
    ctr = P.mean(1)
    v = np.r_[0.0, np.linalg.norm(np.diff(ctr, axis=0), axis=1) * float(z["fps"])]
    hands = {s: (xf(z[f"{s}_verts"][:n].astype(float), S), z[f"{s}_ok"][:n].astype(bool)) for s in ("left", "right")}
    sub = Vv[:: max(1, len(Vv) // 1500)]
    touch = np.zeros(n, bool)
    for f in range(n):
        tr = cKDTree(xf(sub @ O[f, :3, :3].T + O[f, :3, 3], S))
        for s, (Hv, ok) in hands.items():
            if ok[f] and tr.query(Hv[f, ::4])[0].min() < TOUCH_M:
                touch[f] = True
    runs, run = [], []
    for f in range(n + 1):
        if f < n and v[f] < REST_V:
            run.append(f)
        else:
            if len(run) >= REST_MIN:
                runs.append(run)
            run = []
    patches = []
    for r in runs:
        best = max((len(list(g)) for k, g in itertools.groupby(~touch[r]) if k), default=0)
        if best < FREE_MIN:
            continue                                             # luon co tay cham: co the dang cam, khong dat tam do
        f = r[len(r) // 2]
        Q = P[f]
        h = float(Q[:, 2].min())
        foot = Q[Q[:, 2] < h + 0.01]
        if abs(h - rig["table_z"]) <= ON_TOL and on_table_xy(foot.mean(0, keepdims=True), box)[0]:
            continue
        lo, hi = foot[:, :2].min(0) - LE, foot[:, :2].max(0) + LE
        cxy = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2])
        base = rig["table_z"] if (h > rig["table_z"] and on_table_xy(np.r_[cxy, 0.0][None], box)[0]) else rig["table_z"] - FLOOR_DROP
        hz = max(PATCH_H, h - base)                       # be dung tren ban (vat cao hon ban) / cot xuong san (ngoai ban)
        patches.append(dict(center=[float(cxy[0]), float(cxy[1]), h - hz / 2],
                            size=[float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hz)], yaw=0.0,
                            frames=[int(r[0]), int(r[-1])], height_rel_table=round(h - rig["table_z"], 3),
                            kind="be tren ban" if base == rig["table_z"] else "cot tu san"))
    pen_t = pen_p = nh = 0
    for s, (Hv, ok) in hands.items():
        for f in np.flatnonzero(ok):
            nh += 1
            pen_t += in_box(Hv[f], box).mean() > 0.1
            pen_p += any(in_box(Hv[f], pb).mean() > 0.1 for pb in patches)
    obj_pen = float(np.mean([(in_box(P[f], box, -0.005)).mean() > 0.02 for f in range(n)]))
    return dict(S=S.tolist(), t=S[:3, 3].tolist(), table=box, patches=patches, n=n, rest_runs=len(runs),
                hand_in_table=round(pen_t / max(nh, 1), 4), hand_in_patch=round(pen_p / max(nh, 1), 4),
                obj_in_table=round(obj_pen, 4), touch_frac=round(float(touch.mean()), 3))


def patches_for(data: Path, rig: dict, entry: dict) -> list:
    z = np.load(data / "clips" / f"{entry['clip']}.npz")
    return compute(z, mesh_vertices(data, json.loads(str(z["meta"]))), rig, entry)["patches"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--clips", default="clips_rig2.json")
    ap.add_argument("--out", default="support")
    a = ap.parse_args()
    data = Path(a.data).expanduser().resolve()
    rig = json.loads((data / "rig_pi4.json").read_text())
    out = data / a.out
    out.mkdir(exist_ok=True)
    rows = []
    for c in json.loads((data / a.clips).read_text()):
        z = np.load(data / "clips" / f"{c['clip']}.npz")
        meta = json.loads(str(z["meta"]))
        r = compute(z, mesh_vertices(data, meta), rig, c)
        r.update(clip=c["clip"], device=meta.get("device", meta["dataset"]), world=meta.get("world"))
        (out / f"{c['clip']}.json").write_text(json.dumps(r))
        rows.append(r)
    print(f"{len(rows)} doan | co tam do: {sum(bool(r['patches']) for r in rows)} ({sum(len(r['patches']) for r in rows)} tam) | "
          f"khung-tay xuyen ban > 10 % dinh: trung binh {np.mean([r['hand_in_table'] for r in rows]) * 100:.2f} % "
          f"(doan > 5 %: {sum(r['hand_in_table'] > 0.05 for r in rows)}) | xuyen tam do: {np.mean([r['hand_in_patch'] for r in rows]) * 100:.2f} % | "
          f"vat xuyen ban: {np.mean([r['obj_in_table'] for r in rows]) * 100:.2f} % khung")
    (out / "_summary.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
