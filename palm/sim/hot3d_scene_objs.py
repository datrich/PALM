"""Pose MOI vat HOT3D trong chuoi (dynamic_objects.csv, ke ca vat khong duoc di chuyen) tai cac khung cua tung doan da
xuat -> <data>/scene_objs/<clip>.npz: uids (k,), T (k, n, 4, 4) he doan (DA xoay ve z len nhu export_clips), target (uid
cua vat dich). Dung de uoc luong mat ban that (cac vat nam yen) va vat do vat dich (bat, dia, gia). Nho (~vai chuc KB).
Chay tren the CPU server (env tg): python -m palm.sim.hot3d_scene_objs --data ~/palm_ws/data"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from contactsim import datasets as D  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "palm_ws/data"))
    a = ap.parse_args()
    data = Path(a.data).expanduser()
    out = data / "scene_objs"
    out.mkdir(exist_ok=True)
    cache = {}
    clips = sorted((data / "clips").glob("hot3d__*.npz"))
    for i, p in enumerate(clips):
        dst = out / f"{p.stem}.npz"
        if dst.exists():
            continue
        z = np.load(p)
        meta = json.loads(str(z["meta"]))
        seq = meta["seq"]
        if seq not in cache:
            sd = D.HOT3D / "sequences" / seq
            ts, _ = D.hot3d_timestamps(seq)
            rows = np.genfromtxt(sd / "ground_truth/dynamic_objects.csv", delimiter=",", skip_header=1, dtype=float)
            uid = rows[:, 0].astype(np.int64)
            per = {}
            for u in np.unique(uid):
                r = rows[uid == u]
                o = np.argsort(r[:, 1])
                per[int(u)] = (r[o, 1].astype(np.int64), r[o])
            cache[seq] = (np.asarray(ts, np.int64), per)
        ts, per = cache[seq]
        tsc = ts[z["frames"].astype(int)]
        Rw = np.array(meta.get("world_rot", np.eye(3).tolist()), float)
        uids, Ts = [], []
        for u, (tu, r) in per.items():
            j = np.clip(np.searchsorted(tu, tsc), 0, len(tu) - 1)
            ok = np.abs(tu[j] - tsc) < 50e6
            T = np.tile(np.eye(4), (len(tsc), 1, 1))
            T[:, :3, :3] = Rw @ Rotation.from_quat(r[j][:, [6, 7, 8, 5]]).as_matrix()
            T[:, :3, 3] = r[j][:, 2:5] @ Rw.T
            T[~ok] = np.nan
            uids.append(u)
            Ts.append(T)
        np.savez_compressed(dst, uids=np.array(uids, np.int64), T=np.array(Ts, np.float32),
                            target=np.int64(int(meta["mesh_key"].split("/")[-1]) if "mesh_key" in meta else -1))
        print(i + 1, len(clips), p.stem, len(uids), flush=True)
    print("XONG", flush=True)


if __name__ == "__main__":
    main()
