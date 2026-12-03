"""Bo dem chuyen dong cho mo hinh M (docs/05 muc 4.2): moi doan -> o cac khung dang cam (t cua file quan trong):
a_c - g, omega, alpha trong HE PHAN GOC cua vat (tws.wrench.rigid_kinematics, SG nhu TWS) + A (3,3) he vat -> G luc t0.
Tu do dac trung luong 3D tung diem tinh trong ContactSet sau khi doi he (m_data.py), khong can GT khoi tam.
Dung (PC, venv tws): python -m palm.grasp.motion_cache --imp gt_t0 --workers 16
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from palm.grasp import gt_source as S  # noqa: E402
from palm.grasp.eval_analytic import IMP  # noqa: E402
from tws import build as B  # noqa: E402
from tws import inputs as I  # noqa: E402
from tws import wrench as W  # noqa: E402

OUT = B.ROOT.parent / "palm_grasp" / "motion"


def one_seq(ds: str, key: str, rows: list, imp: str) -> int:
    z = np.load(B.DATA / ds / f"{key}.npz")
    meta = json.loads(str(z["meta"]))
    up = np.asarray(meta["up"], np.float64)
    g = -W.G * up
    PT = z["part_T"].astype(np.float64)
    M = B.meshes()
    n = 0
    cache = {}
    for r in rows:
        dst = OUT / ds / f"{r['file']}.npz"
        if dst.exists():
            continue
        obj = meta["objects"][int(r["obj"])]
        base = int(obj["base"])
        if base not in cache:
            com = M[meta["parts"][base]["mesh_key"]]["com"].astype(np.float64)
            cache[base] = W.rigid_kinematics(PT[:, base], com, float(meta["fps"]))
        p, a, R, om, al = cache[base]
        t = np.load(IMP / imp / ds / f"{r['file']}.npz")["t"].astype(int)
        Rt = R[t]
        tb = lambda v: np.einsum("nji,nj->ni", Rt, v)          # noqa: E731  the gioi -> he vat
        A = I.body_to_G(up, PT[int(r["t0"]), base, :3, :3])
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, t=t.astype(np.int32), acc_g=tb(a[t] - g).astype(np.float32), omega=tb(om[t]).astype(np.float32),
                            alpha=tb(al[t]).astype(np.float32), A=A.astype(np.float32))
        os.replace(tmp, dst)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imp", default="gt_t0")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    ep = S.episodes()
    jobs = [(ds, key, g[["file", "obj", "t0"]].to_dict("records")) for (ds, key), g in ep.groupby(["dataset", "key"])]
    done = 0
    with ProcessPoolExecutor(a.workers) as ex:
        fut = [ex.submit(one_seq, ds, key, rows, a.imp) for ds, key, rows in jobs]
        for k, f in enumerate(as_completed(fut)):
            done += f.result()
            if (k + 1) % 200 == 0:
                print(f"  {k + 1}/{len(jobs)} chuoi, {done} doan", flush=True)
    print("XONG", done, flush=True)


if __name__ == "__main__":
    main()
