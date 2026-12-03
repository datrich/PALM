"""Xuat mau test cua mot luot tham chieu (cung DataCfg / seed / fold -> DUNG nhung mau ma mo hinh cua ta duoc cham) ra
cac goi npz thuan numpy, de baseline ngoai (moi truong rieng, khong import tws.contact_data / torch) doc duoc.

Moi goi <out>/<so>.npz (SHARD doan): names, hashes (bam diem dau vao = train_contact.item_hash, de kiem dung mau),
pts / nrm / y (n, N, 3), tws (n, MAX_TWS, 6) = cac mau TWS bien ma moi do do vat ly dung (extreme_samples, mac dinh),
n_tws (n,), L (n,), dataset / task / object (n,) chuoi. Goi da co thi bo qua (checkpoint).
Dung: python -m tws.export_items --run m1_A3v3g05_f1_s0 --out <thu muc>
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from tws import contact_data as D
from tws import contact_physics as PH
from tws import train_contact as T

SHARD = 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="luot tham chieu trong contact_runs (lay config.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cfg, paths = T.load_run(T.RUNS / a.run, None)
    paths = paths[:a.limit] if a.limit else paths
    ds = D.ContactSet(paths, cfg.data_cfg(), cfg.seed, train=False, extras=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.json").write_text(json.dumps(dict(run=a.run, n=len(ds), fold=cfg.fold, seed=cfg.seed,
                                                    data=cfg.data, shard=SHARD)), encoding="utf8")
    for s0 in range(0, len(ds), SHARD):
        f = out / f"{s0 // SHARD:04d}.npz"
        if f.exists():
            continue
        rec = {k: [] for k in ("names", "hashes", "pts", "nrm", "y", "tws", "n_tws", "L", "dataset", "task", "object")}
        for i in range(s0, min(s0 + SHARD, len(ds))):
            it, meta = ds[i], ds.meta_of(i)
            tw = it["tws_full"][PH.extreme_samples(it["tws_full"], PH.MAX_TWS)]
            pad = np.zeros((PH.MAX_TWS, 6))
            pad[:len(tw)] = tw
            rec["names"].append(Path(paths[i]).stem)
            rec["hashes"].append(T.item_hash(it))
            rec["pts"].append(it["pts"].astype(np.float32))
            rec["nrm"].append(it["feat"][:, :3].astype(np.float32))
            rec["y"].append(it["y"].astype(np.float32))
            rec["tws"].append(pad)
            rec["n_tws"].append(len(tw))
            rec["L"].append(float(it["L"]))
            for k in ("dataset", "task", "object"):
                rec[k].append(str(meta.get(k, "")))
        tmp = out / f"{s0 // SHARD:04d}.tmp.npz"
        np.savez_compressed(tmp, **{k: np.array(v) for k, v in rec.items()})
        os.replace(tmp, f)
        print(f"  {min(s0 + SHARD, len(ds))}/{len(ds)}", flush=True)
    (out / "DONE").write_text("ok", encoding="utf8")


if __name__ == "__main__":
    main()
