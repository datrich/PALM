"""Kiem tra hinh hoc cua anh render: chieu nguoc diem do sau thuoc mask vat (K, T_world_cam) -> he vat (obj_T GT)
-> khoang cach toi mat luoi. Dung quy uoc K / camera / pose / don vi thi khoang cach ~ luong tu do sau (< 1 mm).
Dung (venv tws): python -m palm.sim.qa_render --data <palm_sim> --pass A [--frames 0,15,29]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree


def load_mesh(data: Path, info: dict) -> trimesh.Trimesh:
    m = info["meta"]
    p = data / "assets" / "hot3d" / m["mesh"] if m["dataset"] == "hot3d" else data / "meshes" / m["mesh"]
    return trimesh.load(p, force="mesh", process=False)


def backproject(depth_mm: np.ndarray, mask: np.ndarray, K: np.ndarray) -> np.ndarray:
    v, u = np.nonzero(mask & (depth_mm > 0))
    z = depth_mm[v, u] / 1000.0
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], 1)


def check_clip(data: Path, d: Path, frames) -> dict:
    info = json.loads((d / "cams.json").read_text())
    z = np.load(data / "clips" / f"{info['clip']}.npz")
    O = z["obj_T"]
    mesh = load_mesh(data, info)
    tree = cKDTree(trimesh.sample.sample_surface_even(mesh, 300000, seed=0)[0])   # cach ~0.3 mm
    K = np.array(info["K"])
    res = []
    for f in frames:
        if f >= info["n"]:
            continue
        Tow = np.linalg.inv(O[f])
        for k, cam in enumerate(info["cams"]):
            dep = np.array(Image.open(d / f"cam{k}" / "depth" / f"{f:05d}.png"))
            msk = np.array(Image.open(d / f"cam{k}" / "mask" / f"{f:05d}.png")) == 1
            # bo vien mask (diem tron nen/vat o bien)
            er = msk & np.roll(msk, 1, 0) & np.roll(msk, -1, 0) & np.roll(msk, 1, 1) & np.roll(msk, -1, 1)
            P = backproject(dep, er, K)
            if len(P) < 20:
                continue
            Tw = np.array(cam["T_world_cam"])
            Pw = P @ Tw[:3, :3].T + Tw[:3, 3]
            Po = Pw @ Tow[:3, :3].T + Tow[:3, 3]
            idx = np.random.default_rng(0).choice(len(Po), min(1500, len(Po)), replace=False)
            dist, _ = tree.query(Po[idx])
            res.append(dict(f=f, cam=k, n=len(P), med_mm=float(np.median(dist) * 1000), p95_mm=float(np.percentile(dist, 95) * 1000)))
    med = [r["med_mm"] for r in res]
    p95 = [r["p95_mm"] for r in res]
    return dict(clip=info["clip"], checks=len(res), med_mm=float(np.median(med)) if med else None,
                worst_med_mm=float(max(med)) if med else None, worst_p95_mm=float(max(p95)) if p95 else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--pass", dest="pas", default="A")
    ap.add_argument("--frames", default="0,15,29")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    data = Path(a.data)
    frames = [int(x) for x in a.frames.split(",")]
    dirs = sorted(p.parent for p in (data / "render" / a.pas).glob("*/DONE"))
    if a.limit:
        dirs = dirs[:a.limit]
    out = []
    for d in dirs:
        r = check_clip(data, d, frames)
        out.append(r)
        print(json.dumps(r), flush=True)
    bad = [r for r in out if r["worst_med_mm"] is None or r["worst_med_mm"] > 1.0]
    print(f"{len(out)} doan, {len(bad)} doan co trung vi > 1 mm")


if __name__ == "__main__":
    main()
