"""Bo dem TAY cho M + tay (docs/05 muc 15): moi doan -> o cac khung dang cam (t cua file quan trong, nhu motion_cache):
  - diem cham theo VUNG TAY (splat GT: moi (khung, ngon / long ban tay, phan vat) mot tam c, sigma, conf), khe <= TOUCH_MM
    (4 mm = dinh nghia GT cua giai doan 2, de cung dinh dang voi pipe_* khi chay nhan thuc), trong HE VAT (goc = khoi tam
    phan goc, nhu motion_cache): ct (chi so khung), cp (3), cf (vung 0-5: cai, tro, giua, ap ut, ut, long), cs, cc;
  - 21 khop tay dang cam trong he vat moi khung (Th, 21, 3) (tap diem, khong can thu tu khop);
  - A (3,3) he vat -> G luc t0 (nhu motion_cache).
Dung (PC, venv tws): python -m palm.grasp.hand_cache --workers 16
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from palm.grasp import gt_source as S  # noqa: E402
from palm.grasp.eval_analytic import IMP  # noqa: E402
from tws import build as B  # noqa: E402
from tws import inputs as I  # noqa: E402
from tws import wrench as W  # noqa: E402

OUT = B.ROOT.parent / "palm_grasp" / "handc"
TOUCH_MM = 4.0


def one_seq(ds: str, key: str, rows: list, imp: str) -> int:
    """He vat = he cua gt_source.contacts / nhan quan trong: goc = khoi tam CA VAT (object_state, gom cac phan; ARCTIC
    co 2 phan), huong = phan goc. (motion_cache dung khoi tam phan goc: lech voi vat nhieu phan, ghi o docs/05 muc 15.)"""
    seq = S.Sequence(ds, key)
    meta = seq.meta
    up = np.asarray(meta["up"], np.float64)
    J = seq.z["joints"].astype(np.float64)
    sp = seq.sp
    cmin = W.conf_at(TOUCH_MM) * (1 - 1e-5)
    n = 0
    for r in rows:
        dst = OUT / ds / f"{r['file']}.npz"
        if dst.exists():
            continue
        oi = int(r["obj"])
        obj = meta["objects"][oi]
        base, hand = int(obj["base"]), int(r["hand"])
        st = seq.state(oi)
        T = st["T"]
        t = np.load(IMP / imp / ds / f"{r['file']}.npz")["t"].astype(int)
        Rb = T[t, base, :3, :3]                                        # (Th,3,3)
        cw = st["com"][t].astype(np.float64)                           # khoi tam vat (the gioi)
        sel = np.isin(sp["t"], t) & (sp["side"] == hand) & np.isin(sp["part"], obj["parts"]) & (sp["conf"] >= cmin)
        c = sp[sel]
        k = np.searchsorted(t, c["t"])
        A = T[c["t"], c["part"]]
        pw = np.einsum("nij,nj->ni", A[:, :3, :3], c["c"].astype(np.float64)) + A[:, :3, 3]
        cp = np.einsum("nji,nj->ni", Rb[k], pw - cw[k])                # the gioi -> he vat
        jb = np.einsum("nji,nkj->nki", Rb, J[t, hand] - cw[:, None])  # (Th,21,3)
        Ag = I.body_to_G(up, T[int(r["t0"]), base, :3, :3])
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, t=t.astype(np.int32), ct=k.astype(np.int32), cp=cp.astype(np.float32),
                            cf=c["finger"].astype(np.int8), cs=c["sigma"].astype(np.float32), cc=c["conf"].astype(np.float32),
                            joints=jb.astype(np.float32), A=Ag.astype(np.float32))
        os.replace(tmp, dst)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imp", default="gt_t0")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--only", default="", help="chay thu: mot chuoi ds/key")
    a = ap.parse_args()
    ep = S.episodes()
    jobs = [(ds, key, g[["file", "obj", "hand", "t0"]].to_dict("records")) for (ds, key), g in ep.groupby(["dataset", "key"])]
    if a.only:
        jobs = [j for j in jobs if f"{j[0]}/{j[1]}" == a.only]
        print(f"chay thu {len(jobs)} chuoi", flush=True)
        print("XONG", one_seq(*jobs[0], a.imp), flush=True)
        return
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
