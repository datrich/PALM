"""Danh gia giai tich (docs/05 muc 7.2): oracle (vung cham GT cua nguoi -> cau noi hien tai) so voi oracle + loc GWS
(truong quan trong D-GT -> G0 + do chong, bien the C0 / C1), tren CUNG cac item (point cloud ba view ma M1 thay).

Item dung lai tws.contact_data.ContactSet (train=False, extras) voi config cua mot luot M1 tham chieu -> dung cac mau,
cung he; tam quan trong (he G) dua sang he item bang phep doi goc / xoay ContactSet da dung (sim_export.rebuild).
Ket qua tung item -> <out>/<name>/rows.jsonl (chay lai = tiep tuc). Khong co rang buoc co tay (nhu Bang 5 bao cao).

Dung (PC, venv tws, trong task_grasp_data):
  python -m palm.grasp.eval_analytic --fold 1 --part val --imp gt_t0 --name val_f1_t0 --workers 20
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from palm.grasp import select as SL  # noqa: E402
from tws import build as B  # noqa: E402
from tws import contact_data as D  # noqa: E402
from tws import contact_physics as PH  # noqa: E402
from tws import gripper_bridge as GB  # noqa: E402
from tws import sim_export as SE  # noqa: E402
from tws import train_contact as T  # noqa: E402

IMP = B.ROOT.parent / "palm_grasp" / "imp_gt"
OUT = B.ROOT.parent / "palm_grasp" / "analytic"
REF_RUN = {0: "contact_runs_lab/m1_A3v3g05_f0_s2", 1: "contact_runs_3060/m1_A3v3g05_f1_s0",
           2: "contact_runs_3060/m1_A3v3g05_f2_s0", 3: "contact_runs_3060/m1_A3v3g05_f3_s0",
           4: "contact_runs_3060/m1_A3v3g05_f4_s0"}
_W: dict = {}


def _init(run_dir: str, fold: int, part: str, imp: str, pred: str = ""):
    cfg, paths = T.load_run(Path(run_dir), None)
    if part != "test":
        ep = D.episodes(cfg.datasets)
        paths = D.select(ep, D.load_splits(), fold, part)["path"].tolist()
    _W.update(ds=D.ContactSet(paths, cfg.data_cfg(), cfg.seed, train=False, extras=True), paths=paths, imp=imp,
              pred=None)
    if pred:                                     # truong du doan (M hoac M1): ten -> (file, chi so)
        idx = {}
        for f in sorted((Path(pred) / f"pred_{part}").glob("[0-9]*.npz")):
            z = np.load(f)
            for j, n in enumerate(z["names"]):
                idx[str(n)] = (f, j, int(z["hashes"][j]) & 0xFFFFFFFF)
        _W["pred"] = idx


def oracle(pts, nrm, y, tws, L, g, gi, seed):
    """Nhanh 'gt' cua gripper_bridge.bridge (cung dong ngau nhien), khong co co tay."""
    if not (y[:, 0].max() >= PH.THR and y[:, 1].max() >= PH.THR):
        return None
    rng = np.random.default_rng([seed, gi, GB.METHODS.index("gt")])
    Ra, Rb = GB.region(y[:, 0]), GB.region(y[:, 1])
    res, _ = GB.search(pts, nrm, GB.seed_lines(pts, nrm, Ra, Rb, rng), g, tws, L, float(pts[:, 2].min()),
                       pts[np.union1d(Ra, Rb)])
    if res is not None:
        res = dict(res, overlap=np.nan, cover=np.nan, wang=np.nan, step=np.nan)
    return res


def one(i: int) -> dict:
    t0 = time.perf_counter()
    it, rec = SE.rebuild(_W["ds"], i)
    name = Path(_W["paths"][i]).stem
    dsn = Path(_W["paths"][i]).parent.name
    f = IMP / _W["imp"] / dsn / f"{name}.npz"
    pts = it["pts"].astype(np.float64)
    nrm = it["feat"][:, :3].astype(np.float64)
    y = it["y"].astype(np.float64)
    tws = it["tws_full"][PH.extreme_samples(it["tws_full"], PH.MAX_TWS)]
    L = float(it["L"])
    row = dict(file=name, dataset=dsn, i=i)
    if _W["pred"] is not None:                    # truong du doan -> tam (cung dinh dang), khong tinh lai oracle
        from palm.grasp.m_data import centers_from_heat
        pf, j, h = _W["pred"][name]
        assert T.item_hash(it) == h, f"{name}: bam diem khac luc du doan"
        pr = np.load(pf)["preds"][j].astype(np.float64)
        pr = pr.mean(0) if pr.ndim == 3 else pr
        cen = centers_from_heat(pts, nrm, pr)
        seed = zlib.crc32(name.encode())
        row["n_ctr"] = len(cen)
        row["gt_valid"] = float(y[:, 0].max() >= PH.THR and y[:, 1].max() >= PH.THR)
        for gn, g in GB.GRIPPERS.items():
            r = SL.select(pts, nrm, cen, tws, L, g) if len(cen) else {"C0": None, "C1": None, "_n": 0}
            for v in ("C0", "C1"):
                for k, x in SL.summarize(r[v], y, pts).items():
                    row[f"gws{v}_{gn}_{k}"] = x
        row["sec"] = round(time.perf_counter() - t0, 2)
        return row
    if not f.exists():
        return dict(row, error="khong co file quan trong")
    z = np.load(f)
    cen = SL.to_frame(SL.kept(z["centers_G"]), rec)
    gt = pts[(y >= PH.THR).any(1)]
    if len(cen) and len(gt):
        d = cKDTree(gt).query(cen["mu"].astype(float))[0]
        row.update(n_ctr=len(cen), ctr_near_gt=float((d <= 0.01).mean()), ctr1_gt_mm=float(d[0] * 1000))
    else:
        row.update(n_ctr=len(cen), ctr_near_gt=np.nan, ctr1_gt_mm=np.nan)
    row["gt_valid"] = float(y[:, 0].max() >= PH.THR and y[:, 1].max() >= PH.THR)
    seed = zlib.crc32(name.encode())
    for gi, (gn, g) in enumerate(GB.GRIPPERS.items()):
        r = SL.select(pts, nrm, cen, tws, L, g) if len(cen) else {"C0": None, "C1": None, "_n": 0}
        row[f"{gn}_ncand"] = r["_n"]
        for v in ("C0", "C1"):
            for k, x in SL.summarize(r[v], y, pts).items():
                row[f"gws{v}_{gn}_{k}"] = x
        for k, x in SL.summarize(oracle(pts, nrm, y, tws, L, g, gi, seed), y, pts).items():
            row[f"gt_{gn}_{k}"] = x
    row["sec"] = round(time.perf_counter() - t0, 2)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--part", default="val", choices=["val", "test"])
    ap.add_argument("--imp", default="gt_t0")
    ap.add_argument("--name", required=True)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pred", default="", help="thu muc luot co pred_<part>/ (M hoac M1): dung truong du doan")
    a = ap.parse_args()
    run_dir = B.ROOT / REF_RUN[a.fold]
    out = OUT / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a) | dict(run_dir=str(run_dir)), indent=1))
    rows_f = out / "rows.jsonl"
    done = set()
    if rows_f.exists():
        done = {json.loads(ln)["i"] for ln in rows_f.read_text(encoding="utf8").splitlines() if ln.strip()}
    _init(str(run_dir), a.fold, a.part, a.imp, a.pred)
    n = len(_W["ds"])
    todo = [i for i in range(n if not a.limit else min(n, a.limit)) if i not in done]
    print(f"{n} item, con {len(todo)} -> {out}", flush=True)
    t_all = time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(str(run_dir), a.fold, a.part, a.imp, a.pred)) as ex, \
            open(rows_f, "a", encoding="utf8") as fo:
        fut = {ex.submit(one, i): i for i in todo}
        for k, fu in enumerate(as_completed(fut)):
            try:
                r = fu.result()
            except Exception as e:  # noqa: BLE001
                r = dict(i=fut[fu], error=f"{type(e).__name__}: {e}"[:300])
            fo.write(json.dumps(r, default=float) + "\n")
            fo.flush()
            if (k + 1) % 50 == 0 or k + 1 == len(todo):
                print(f"  {k + 1}/{len(todo)} {time.time() - t_all:.0f}s", flush=True)
    print("XONG", flush=True)


if __name__ == "__main__":
    main()
