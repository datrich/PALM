"""Muc 4 cua danh gia bo sung (docs/05 muc 15.9): metric ban do affordance da cong bo cho TRUONG diem cham, test fold 0-2.
Dinh nghia lay dung theo code cong khai cua hai bai (doc 03/12/2026):
  IAGNet (ICCV 2023, evalization.py + utils/eval.py): moi mau 1 ban do;
    SIM = sum min(p / sum p, g / sum g) (g mem); MAE = sum |p - g| / 2048 (g mem);
    AUC = roc_auc_score(g >= 0.5, p) (bo mau khong co diem duong); aIoU = trung binh IoU((p >= t), (g >= 0.5)) voi
    t in linspace(0, 1, 20); trung binh (nanmean) tren mau.
  3D AffordanceNet (2021, utils/eval.py): AP = average_precision_score(g >= 0.5, p) theo tung mau; MSE = trung
    binh (p - g)^2 gop moi diem moi mau (g mem); AUC / aIoU nhu tren.
Ban do = max qua 3 kenh (ngon cai / ngon khac / long ban tay) cho ca du doan lan GT; du doan cat ve [0, 1].
GT chinh = vung cham tay nguoi (y cua ContactSet, nhu baseline duoc danh gia). GT phu = truong quan trong D-GT (nhan cua
M, label3 qua ImpSet, kiem bam diem). Them nguong nhi phan 0.2 (nguong vung cua pipeline) de xem do nhay.
Hieu ghep cap M + tay - cach khac tren cung doan, CI 95 % bootstrap theo VAT.
  python -m palm.grasp.eval_aff_metrics --pack <quality/pack> --out <quality/aff> --workers 12
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from palm.grasp import gt_source as S  # noqa: E402
from palm.grasp import m_data as MD  # noqa: E402
from palm.grasp import train_m as TM  # noqa: E402
from tws import build as B  # noqa: E402
from tws import train_contact as T  # noqa: E402
from tws.sim_report import boot  # noqa: E402

RUNS = {"mh": {f: f"palm:mh_A3f_l2r10_f{f}_s0" for f in (0, 1, 2)},
        "openad": {0: "contact_runs/openad_A3v3_f0", 1: "contact_runs/openad_A3v3_f1_s0", 2: "contact_runs/openad_A3v3_f2"},
        "affnet": {0: "contact_runs/affnet_e10_A3v3_f0", 1: "contact_runs/affnet_e10_A3v3_f1_s0",
                   2: "contact_runs/affnet_e10_A3v3_f2"},
        "affnetl": {0: "contact_runs/affnetl_A3v3_f0_s1", 1: "contact_runs_lab/affnetl_A3v3_f1_s0",
                    2: "contact_runs/affnetl_A3v3_f2_s0"},
        "vrb": {1: "contact_runs/vrb_A3v3_f1_s0"}}
IOU_T = np.linspace(0, 1, 20)
_W: dict = {}


def _curve(t: np.ndarray, p: np.ndarray):
    """Nhu sklearn _binary_clf_curve: nguong giam dan, gop diem cung gia tri -> (tps, fps) tich luy tai moi nguong."""
    o = np.argsort(-p, kind="mergesort")
    p, t = p[o], t[o].astype(np.float64)
    last = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    tps = np.cumsum(t)[last]
    return tps, (last + 1) - tps


def roc_auc_score(t: np.ndarray, p: np.ndarray) -> float:
    """= sklearn.metrics.roc_auc_score (hinh thang tren duong ROC, gop gia tri trung)."""
    tps, fps = _curve(t, p)
    tpr, fpr = np.r_[0, tps] / tps[-1], np.r_[0, fps] / fps[-1]
    return float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))


def average_precision_score(t: np.ndarray, p: np.ndarray) -> float:
    """= sklearn.metrics.average_precision_score: sum_n (R_n - R_{n-1}) P_n."""
    tps, fps = _curve(t, p)
    prec, rec = tps / (tps + fps), tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def run_dir(s: str) -> Path:
    return TM.RUNS / s[5:] if s.startswith("palm:") else B.ROOT / s


def preds_of(run: Path) -> dict:
    out = {}
    for f in sorted((run / "pred_test").glob("[0-9]*.npz")):
        z = np.load(f)
        for j, n in enumerate(z["names"]):
            p = np.asarray(z["preds"][j], np.float32)
            p = p.mean(0) if p.ndim == 3 else p
            out[str(n)] = (int(z["hashes"][j]) & 0xFFFFFFFF, np.clip(p.max(1), 0, 1))
    return out


def _init_imp(f: int, seed: int):
    run = TM.RUNS / RUNS["mh"][f][5:]
    cfg, paths = T.load_run(run, None)
    ma = json.loads((run / "m_args.json").read_text())
    _W.update(ds=MD.ImpSet(paths, cfg.data_cfg(), seed, train=False, imp=ma["imp"], flow=False, hand=False),
              paths=paths)


def _imp_item(i: int):
    it = _W["ds"][i]
    return Path(_W["paths"][i]).stem, T.item_hash(it) & 0xFFFFFFFF, np.asarray(it["y"], np.float32).max(1)


def imp_labels(f: int, seed: int, workers: int) -> dict:
    _init_imp(f, seed)
    with ProcessPoolExecutor(workers, initializer=_init_imp, initargs=(f, seed)) as ex:
        return {n: (h, y) for n, h, y in ex.map(_imp_item, range(len(_W["paths"])), chunksize=16)}


def metrics(p: np.ndarray, g: np.ndarray, thr: float) -> dict:
    p, g = p.astype(np.float64), g.astype(np.float64)
    out = dict(sim=float(np.minimum(p / (p.sum() + 1e-12), g / (g.sum() + 1e-12)).sum()),
               mae=float(np.abs(p - g).sum() / len(p)), mse=float(((p - g) ** 2).mean()))
    t = g >= thr
    if t.sum() == 0 or t.all():
        return dict(out, auc=np.nan, ap=np.nan, aiou=np.nan)
    iou = [float((pm & t).sum() / (pm | t).sum()) for pm in (p[None] >= IOU_T[:, None])]
    return dict(out, auc=float(roc_auc_score(t, p)), ap=float(average_precision_score(t, p)), aiou=float(np.mean(iou)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_f = out / "rows.csv"
    if rows_f.exists():
        v = pd.read_csv(rows_f)
        print(f"doc lai {rows_f} ({len(v)} dong)")
    else:
        rows = []
        for f in (0, 1, 2):
            groups = {}                                  # bam -> (ten -> (y tiep xuc, y quan trong))
            for gdir in sorted(Path(a.pack).glob(f"*_f{f}")):
                m = json.loads((gdir / "meta.json").read_text(encoding="utf8"))
                y = np.load(gdir / "y.npy", mmap_mode="r")
                groups[gdir.name] = {n: (h, j, y) for j, (n, h) in enumerate(zip(m["names"], m["hashes"]))}
            seeds = {"ref": 2 if f == 0 else 0, "affnetl": 1 if f == 0 else 0}
            imp = {}
            for gname in groups:
                sd = seeds["affnetl"] if gname.startswith("affnetl") else seeds["ref"]
                imp[gname] = imp_labels(f, sd, a.workers)
                bad = sum(imp[gname][n][0] != h for n, (h, _, _) in groups[gname].items())
                print(f"f{f} {gname}: nhan quan trong seed {sd}, bam lech {bad}/{len(groups[gname])}", flush=True)
                assert bad == 0
            for meth, runs in RUNS.items():
                if f not in runs:
                    continue
                pr = preds_of(run_dir(runs[f]))
                n_ok = 0
                for n, (h, p) in pr.items():
                    gname = next((g for g in groups if n in groups[g] and groups[g][n][0] == h), None)
                    if gname is None:
                        continue
                    _, j, Y = groups[gname][n]
                    yc = np.clip(np.asarray(Y[j], np.float32).max(1), 0, 1)
                    yi = np.clip(imp[gname][n][1], 0, 1)
                    r = dict(fold=f, file=n, method=meth)
                    for gt, g in (("c", yc), ("i", yi)):
                        for thr in (0.5, 0.2):
                            for k, x in metrics(p, g, thr).items():
                                r[f"{gt}{int(thr * 10)}_{k}"] = x
                    rows.append(r)
                    n_ok += 1
                print(f"f{f} {meth}: {n_ok}/{len(pr)} doan khop bam", flush=True)
        v = pd.DataFrame(rows)
        v.to_csv(rows_f, index=False)
    grp = S.episodes().set_index("file")["group"]
    cols = [c for c in v.columns if c[:1] in "ci" and "_" in c]
    summ = {}
    for gt in ("c5", "i5", "c2", "i2"):
        print(f"\n== GT {'vung cham tay nguoi' if gt[0] == 'c' else 'truong quan trong D-GT'}, nhi phan >= 0.{gt[1]}")
        ref = v[v.method == "mh"].set_index("file")
        for meth in RUNS:
            x = v[v.method == meth].set_index("file")
            if not len(x):
                continue
            line = f"  {meth:8s} n {len(x):5d}"
            for k in ("auc", "aiou", "sim", "mae", "ap", "mse"):
                c = f"{gt}_{k}"
                val = float(np.nanmean(x[c]))
                summ.setdefault(gt, {}).setdefault(meth, {})[k] = dict(mean=val, n=int(x[c].notna().sum()))
                line += f"  {k} {val:.3f}"
                if meth != "mh":
                    com = ref.index.intersection(x.index)
                    d = (ref.loc[com, c] - x.loc[com, c]).astype(float)
                    d = d[d.notna()]
                    if len(d) > 1:
                        lo, hi = boot(d.to_numpy(), grp.reindex(d.index).fillna("?").to_numpy())
                        sig = lo > 0 or hi < 0
                        summ[gt][meth][k].update(diff=float(d.mean()), lo=float(lo), hi=float(hi), sig=bool(sig),
                                                 n_pair=int(len(d)))
                        line += f" ({d.mean():+.3f}{'*' if sig else ''})"
            print(line)
    (out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf8")
    print("\n(...) = M + tay - cach nay tren cung doan; * = CI 95 % theo vat khong chua 0. MAE, MSE: thap hon la tot hon.")


if __name__ == "__main__":
    main()
