"""Phuong an D tren GT (docs/05 muc 4.1): truong diem cham quan trong cho cac doan mot tay.

Moi doan -> <out>/<name>/<ds>/<file>.npz (ghi .tmp roi doi ten; chay lai cung lenh thi bo qua doan da co).
Moi phan (--shard i/n) them dong vao <out>/<name>/summary.s{i}of{n}.jsonl. Chia phan theo CHUOI de dung lai cache.

Dung (the CPU server, trong ~/taskgrasp_ws/train/task_grasp_data):
  OMP_NUM_THREADS=1 python -m palm.grasp.run_importance --name gt_v1 --shard 0/10
  python -m palm.grasp.run_importance --name smoke --limit 20 --part val --fold 1
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from palm.grasp import gt_source as S  # noqa: E402
from palm.grasp import physics as P  # noqa: E402
from tws import build as B  # noqa: E402

OUT = B.ROOT.parent / "palm_grasp" / "imp_gt"
VERSION = "imp_v1"


def pick(ep, args):
    if args.datasets:
        ep = ep[ep["dataset"].isin(args.datasets.split(","))]
    if args.part != "all":
        ep = ep[S.part_mask(ep, args.fold, args.part)]
    if args.only:
        ep = ep[ep["file"].isin(args.only.split(","))]
    i, n = map(int, args.shard.split("/"))
    ep = ep[[zlib.crc32(f"{d}/{k}".encode()) % n == i for d, k in zip(ep["dataset"], ep["key"])]]
    ep = ep.sort_values(["dataset", "key", "obj", "hand", "t0"])
    if args.limit:
        ep = ep.groupby("dataset", group_keys=False).head(max(1, args.limit // ep["dataset"].nunique()))
    return ep


def run_one(seq, row, prm: dict, touch_mm: float) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    sg = S.segment(seq, row, touch_mm)
    r = P.importance(sg["frames"], sg["L"], surf=sg["surf_b"], **prm)
    cen = r["centers"]
    A = sg["A"]
    cen_G = cen.copy()
    cen_G["mu"] = (cen["mu"].astype(np.float64) @ A.T).astype(np.float32)
    cen_G["n"] = (cen["n"].astype(np.float64) @ A.T).astype(np.float32)
    H = P.heat(sg["pts_G"], sg["nrm_G"], cen_G)
    dt = time.perf_counter() - t0
    nc = np.array([len(f["p"]) for f in sg["frames"]])
    meta = dict(version=VERSION, dataset=row.dataset, key=row.key, file=row.file, obj=int(row.obj), hand=int(row.hand),
                object=row.object, group=row.group, fold=int(row.fold), t0=int(row.t0), t_end=int(row.t_end),
                n_held=len(sg["t_held"]), n_held_csv=int(row.n_held), L=sg["L"], up=sg["up"], fps=sg["fps"],
                keys=sg["keys"], params=prm, touch_mm=touch_mm, sec=round(dt, 3))
    arr = dict(meta=json.dumps(meta, ensure_ascii=False), centers_b=cen, centers_G=cen_G, heat=H.astype(np.float16),
               t=r["t"].astype(np.int32), feas=r["feas"], resid=r["resid"].astype(np.float32),
               fmax=np.where(np.isfinite(r["fmax"]), r["fmax"], -1).astype(np.float32), S=r["S"].astype(np.float16),
               n_contacts=nc.astype(np.int16))
    k = cen["keep"]
    summ = dict(file=row.file, dataset=row.dataset, fold=int(row.fold), n_held=len(sg["t_held"]),
                held_match=bool(len(sg["t_held"]) == int(row.n_held)), contacts_med=float(np.median(nc)) if len(nc) else 0,
                frames_no_contact=int((nc == 0).sum()), feas_frac=float(r["feas"].mean()) if len(r["feas"]) else 0.0,
                K=int(len(cen)), K_keep=int(k.sum()), n_ess=int(cen["essential"].sum()),
                I_top=float(cen["I"][0]) if len(cen) else 0.0, finger_top=int(cen["finger"][0]) if len(cen) else -1,
                heat_frac=float((H > 0.05).mean()), sec=round(dt, 3))
    return arr, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--part", default="all", choices=["all", "train", "val", "test"])
    ap.add_argument("--datasets", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--eps", type=float, default=P.EPS)
    ap.add_argument("--patch", type=int, default=1)
    ap.add_argument("--r", type=float, default=P.R_CLUST)
    ap.add_argument("--smin", type=float, default=P.SIG_MIN)
    ap.add_argument("--smax", type=float, default=P.SIG_MAX)
    ap.add_argument("--gamma", type=float, default=P.GAMMA)
    ap.add_argument("--imin", type=float, default=P.I_MIN)
    ap.add_argument("--loo", type=int, default=1)
    ap.add_argument("--touch", type=float, default=0.0, help="nguong khe diem cham (mm); 0 = TOUCH_MM 1.67 mm")
    args = ap.parse_args()
    prm = dict(eps=args.eps, patch=bool(args.patch), r=args.r, smin=args.smin, smax=args.smax, gamma=args.gamma,
               i_min=args.imin, leave_one_out=bool(args.loo))
    touch = args.touch if args.touch > 0 else S.W.TOUCH_MM
    root = Path(args.out) / args.name
    root.mkdir(parents=True, exist_ok=True)
    pj = root / "params.json"
    allp = dict(prm, touch_mm=touch, version=VERSION)
    if pj.exists():
        old = json.loads(pj.read_text())
        if old != allp:
            raise SystemExit(f"tham so khac lan chay truoc trong {root}: {old} != {allp}")
    else:
        pj.write_text(json.dumps(allp, indent=1))
    ep = pick(S.episodes(), args)
    i, n = args.shard.split("/")
    summ_f = root / f"summary.s{i}of{n}.jsonl"
    print(f"{len(ep)} doan -> {root}", flush=True)
    seq, cur, t_all, done = None, None, time.time(), 0
    with open(summ_f, "a", encoding="utf8") as fs:
        for row in ep.itertuples(index=False):
            dst = root / row.dataset / f"{row.file}.npz"
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                if cur != (row.dataset, row.key):
                    seq, cur = S.Sequence(row.dataset, row.key), (row.dataset, row.key)
                arr, summ = run_one(seq, row, prm, touch)
                tmp = dst.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **arr)
                os.replace(tmp, dst)
            except Exception as e:  # noqa: BLE001
                summ = dict(file=row.file, dataset=row.dataset, error=f"{type(e).__name__}: {e}")
            fs.write(json.dumps(summ) + "\n")
            fs.flush()
            done += 1
            print(f"[{done}/{len(ep)} {time.time() - t_all:.0f}s] {json.dumps(summ)}", flush=True)
    print("XONG", flush=True)


if __name__ == "__main__":
    main()
