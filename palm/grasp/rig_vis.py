"""Tang cuong KIEU RIG (muc B, docs/05 muc 15.3): mat na diem nhin thay cua moi doan khi vat dat tren BAN RIG THAT va
nhin bang 4 camera CO DINH cua rig (palm_sim/rig_pi4.json: tu the cam1/3/5/7, K 615 px, 640 x 480) thay cho camera ao
nham vao vat (0,45-0,80 m, goc nang 25-65 do) cua tws.inputs. Dung lai tws.inputs.visible (z-buffer dia surfel), khong
sua ma tws.
Moi doan: NP vi tri dat (hat giong theo ten doan): yaw ~ U(0, 360), tam xy = work_center + N(0, 0,10 m) (cat ban kinh
0,25 m; do tu 145 clip rig: sd 0,098 / 0,094 m), day vat nam tren mat ban (vat nam yen) hoac nang 5-30 cm (vat dang
cam luc t0). He G -> he rig: W = [Rz(yaw), p]; camera trong he G: X_G = inv(T_world_cam) W.
Ra <palm_grasp>/vis_rig/<dataset>/<file>.npz: vis (NP*4, ceil(N/8)) packbits, cam_X (NP*4, 4, 4) float32, yaw, xy.
Dung (PC, venv tws, trong task_grasp_data): python -m palm.grasp.rig_vis --workers 12
"""
from __future__ import annotations

import argparse
import json
import os
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from tws import build as B  # noqa: E402
from tws import contact_data as D  # noqa: E402
from tws import inputs as I  # noqa: E402

OUT = B.ROOT.parent / "palm_grasp" / "vis_rig"
RIG = B.ROOT.parent / "palm_sim" / "rig_pi4.json"
NP, XY_SD, XY_R = 6, 0.10, 0.25


def rig():
    R = json.loads(RIG.read_text())
    K = np.array(R["K"], np.float64)
    Xw = np.stack([np.linalg.inv(np.array(c["T_world_cam"], np.float64)) for c in R["cams"]])
    return R, K, (int(R["W"]), int(R["H"])), Xw


def placements(name: str, resting: bool, low_z: float, R: dict):
    rng = np.random.default_rng([zlib.crc32(name.encode()), 5])
    wc = np.array(R["work_center"][:2], np.float64)
    out = []
    for _ in range(NP):
        yaw = rng.uniform(0, 2 * np.pi)
        d = rng.normal(0, XY_SD, 2)
        r = np.linalg.norm(d)
        if r > XY_R:
            d *= XY_R / r
        z = R["table_z"] - low_z + (0.0 if resting else rng.uniform(0.05, 0.30))
        c, s = np.cos(yaw), np.sin(yaw)
        W = np.eye(4)
        W[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        W[:3, 3] = [wc[0] + d[0], wc[1] + d[1], z]
        out.append((yaw, wc + d, W))
    return out


def one(path: str) -> int:
    p = Path(path)
    dst = OUT / p.parent.name / f"{p.stem}.npz"
    if dst.exists():
        return 0
    R, K, wh, Xw = rig()
    d = I.load(path)
    P, N = d["pts"].astype(np.float64), d["nrm"].astype(np.float64)
    sp = I.spacing_of(d["pts"])
    m = d["meta"]
    vis, cams, yaws, xys = [], [], [], []
    for yaw, xy, W in placements(p.stem, bool(m["resting"]), float(m["low_z"]), R):
        for X in Xw:
            XG = X @ W
            vis.append(I.visible(P, N, XG, K, wh, sp))
            cams.append(XG)
        yaws.append(yaw)
        xys.append(xy)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, vis=np.packbits(np.array(vis), axis=1), cam_X=np.array(cams, np.float32),
                        yaw=np.array(yaws, np.float32), xy=np.array(xys, np.float32))
    os.replace(tmp, dst)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    paths = D.episodes(("hot3d", "taco", "arctic"))["path"].tolist()
    if a.limit:
        paths = paths[:a.limit]
    n = 0
    with ProcessPoolExecutor(a.workers) as ex:
        fut = [ex.submit(one, p) for p in paths]
        for k, f in enumerate(as_completed(fut)):
            n += f.result()
            if (k + 1) % 500 == 0:
                print(f"  {k + 1}/{len(paths)}, moi {n}", flush=True)
    print("XONG", n, "/", len(paths), flush=True)


if __name__ == "__main__":
    main()
