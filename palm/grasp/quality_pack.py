"""Muc 2 cua danh gia bo sung (docs/05 muc 15.9): GOI item TEST fold 0-2 de cham chat luong giai tich (eps Ferrari-Canny,
he so TWS kieu Li & Sastry, quet he so ma sat) tren may khac (the CPU server, chi can numpy / scipy + tws.gripper_bridge).

Moi nhom -> <out>/<nhom>/ cac file .npy (mmap duoc) + meta.json:
  ref_f{f}      : item cua luot M1 tham chieu fold f (REF_RUN, cung mau voi phan giai tich TEST_f{f}_*): pts, nrm, y,
                  tws (16 mau bien nhu cau noi), L; tu the da chon cua cach cua ta (rows.jsonl) + found/feas/nstar/dh da
                  luu (de kiem dung lai); truong cua baseline (OpenAD, 3D AffordanceNet ban goc, AffNet tren nhan cua ta)
                  khi bam diem khop item tham chieu, kem eval_bridge.csv (de kiem dung lai tu the).
  <b>_f{f}      : baseline co bam diem KHAC item tham chieu (vi du affnetl fold 0 = seed 1): item rieng cua luot do.
Chay (PC, venv tws, trong task_grasp_data):
  python -m palm.grasp.quality_pack --out <recordings>/palm_grasp/quality/pack --workers 12
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from palm.grasp.eval_analytic import OUT as AN, REF_RUN  # noqa: E402
from tws import build as B  # noqa: E402
from tws import contact_data as D  # noqa: E402
from tws import contact_physics as PH  # noqa: E402
from tws import gripper_bridge as GB  # noqa: E402
from tws import train_contact as T  # noqa: E402

GR = tuple(GB.GRIPPERS)
BASE = {"openad": {0: "contact_runs/openad_A3v3_f0", 1: "contact_runs/openad_A3v3_f1_s0", 2: "contact_runs/openad_A3v3_f2"},
        "affnet": {0: "contact_runs/affnet_e10_A3v3_f0", 1: "contact_runs/affnet_e10_A3v3_f1_s0",
                   2: "contact_runs/affnet_e10_A3v3_f2"},
        "affnetl": {0: "contact_runs/affnetl_A3v3_f0_s1", 1: "contact_runs_lab/affnetl_A3v3_f1_s0",
                    2: "contact_runs/affnetl_A3v3_f2_s0"}}
OURS = {"mhC1": ("TEST_f{f}_mh", "gwsC1"), "mhC0": ("TEST_f{f}_mh", "gwsC0"), "dgtC0": ("TEST_f{f}_t0", "gwsC0")}
_W: dict = {}


def _init(run_dir: str):
    cfg, paths = T.load_run(Path(run_dir), None)
    _W.update(ds=D.ContactSet(paths, cfg.data_cfg(), cfg.seed, train=False, extras=True), paths=paths)


def _item(i: int) -> dict:
    it = _W["ds"][i]
    tw = it["tws_full"]
    t16 = np.asarray(tw[PH.extreme_samples(tw, PH.MAX_TWS)], np.float64)
    p = Path(_W["paths"][i])
    return dict(name=p.stem, dataset=p.parent.name, hash=T.item_hash(it) & 0xFFFFFFFF,
                pts=np.asarray(it["pts"], np.float32), nrm=np.asarray(it["feat"][:, :3], np.float32),
                y=np.asarray(it["y"], np.float32), tws=t16, L=float(it["L"]))


def build_items(run_dir: Path, workers: int, only: set | None = None) -> list[dict]:
    _init(str(run_dir))
    idx = [i for i, p in enumerate(_W["paths"]) if only is None or Path(p).stem in only]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(str(run_dir),)) as ex:
        return list(ex.map(_item, idx, chunksize=16))


def read_rows(p: Path) -> pd.DataFrame:
    """rows.jsonl -> bang theo ten doan; bo dong hong (ghi chong), giu dong cuoi moi doan (cac dong trung giong het)."""
    rows = {}
    for ln in open(p, encoding="utf8"):
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if "error" not in r or r.get("error") is None:
            rows[r["file"]] = r
    return pd.DataFrame(list(rows.values())).set_index("file")


def preds_of(run: Path) -> dict:
    out = {}
    for f in sorted((run / "pred_test").glob("[0-9]*.npz")):
        z = np.load(f)
        for j, n in enumerate(z["names"]):
            out[str(n)] = (int(z["hashes"][j]) & 0xFFFFFFFF, np.asarray(z["preds"][j], np.float16))
    return out


def save_group(d: Path, items: list[dict], extra: dict, meta: dict):
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "pts.npy", np.stack([x["pts"] for x in items]))
    np.save(d / "nrm.npy", np.stack([x["nrm"] for x in items]))
    np.save(d / "y.npy", np.stack([x["y"] for x in items]))
    k = max(len(x["tws"]) for x in items)
    tw = np.full((len(items), k, 6), np.nan)
    for j, x in enumerate(items):
        tw[j, :len(x["tws"])] = x["tws"]
    np.save(d / "tws.npy", tw)
    np.save(d / "ntws.npy", np.array([len(x["tws"]) for x in items]))
    np.save(d / "L.npy", np.array([x["L"] for x in items]))
    for kname, arr in extra.items():
        np.save(d / f"{kname}.npy", arr)
    meta = dict(meta, names=[x["name"] for x in items], datasets=[x["dataset"] for x in items],
                hashes=[x["hash"] for x in items])
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf8")


def bridge_ref(run: Path, names: list[str]) -> dict:
    """eval_bridge.csv (cau noi cu, cach 'pred') -> mang (n, 3 gripper, 4: found, feas, nstar, dh), NaN neu khong co."""
    out = np.full((len(names), len(GR), 4), np.nan)
    p = run / "eval_bridge.csv"
    if not p.exists():
        return out
    e = pd.read_csv(p).drop_duplicates("file", keep="last").set_index("file")
    for j, n in enumerate(names):
        if n in e.index:
            for gi, g in enumerate(GR):
                out[j, gi] = [e.at[n, f"br_pred_{g}_{x}"] for x in ("found", "feas", "nstar", "dh")]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    out = Path(a.out)
    for f in a.folds:
        d = out / f"ref_f{f}"
        if (d / "meta.json").exists():
            print(f"bo qua {d} (da co)", flush=True)
            continue
        items = build_items(B.ROOT / REF_RUN[f], a.workers)
        names = [x["name"] for x in items]
        pos = {n: j for j, n in enumerate(names)}
        extra, meta = {}, dict(fold=f, run=REF_RUN[f], kind="ref", ours=list(OURS), bases=[])
        for m, (dname, key) in OURS.items():
            r = read_rows(AN / dname.format(f=f) / "rows.jsonl")
            pose = np.full((len(names), len(GR), 10), np.nan)
            ref = np.full((len(names), len(GR), 4), np.nan)
            for n, row in r.iterrows():
                if n not in pos:
                    continue
                for gi, g in enumerate(GR):
                    ref[pos[n], gi] = [row.get(f"{key}_{g}_{x}", np.nan) for x in ("found", "feas", "nstar", "dh")]
                    pz = row.get(f"{key}_{g}_pose")
                    if isinstance(pz, list) and len(pz) == 10:
                        pose[pos[n], gi] = pz
            extra[f"pose_{m}"], extra[f"ref_{m}"] = pose, ref
            print(f"f{f} {m}: {len(r)} dong, co tu the {np.isfinite(pose[..., 0]).mean():.3f}", flush=True)
        for b, runs in BASE.items():
            run = B.ROOT / runs[f]
            pr = preds_of(run)
            ok = np.array([n in pr and pr[n][0] == x["hash"] for n, x in zip(names, items)])
            fld = np.zeros((len(names), items[0]["pts"].shape[0], 2), np.float16)
            for j, n in enumerate(names):
                if ok[j]:
                    p = pr[n][1]
                    p = p[0] if p.ndim == 3 else p
                    fld[j] = p[:, :2]
            extra[f"field_{b}"], extra[f"has_{b}"] = fld, ok
            extra[f"br_{b}"] = bridge_ref(run, names)
            meta["bases"].append(b)
            miss = sorted(set(pr) - {n for n, o in zip(names, ok) if o})
            print(f"f{f} {b}: khop bam {ok.mean():.3f}, {len(miss)} doan bam khac", flush=True)
            if miss:                                            # item rieng cua luot baseline
                bi = build_items(run, a.workers, set(miss))
                bf = np.zeros((len(bi), bi[0]["pts"].shape[0], 2), np.float16)
                good = []
                for j, x in enumerate(bi):
                    h, p = pr[x["name"]]
                    p = p[0] if p.ndim == 3 else p
                    bf[j] = p[:, :2]
                    good.append(h == x["hash"])
                assert all(good), f"{b} f{f}: bam item rieng khong khop pred_test"
                bn = [x["name"] for x in bi]
                save_group(out / f"{b}_f{f}", bi, {f"field_{b}": bf, f"has_{b}": np.ones(len(bi), bool),
                                                   f"br_{b}": bridge_ref(run, bn)},
                           dict(fold=f, run=runs[f], kind="base", ours=[], bases=[b]))
                print(f"  -> {out / f'{b}_f{f}'}: {len(bi)} item", flush=True)
        save_group(d, items, extra, meta)
        print(f"XONG {d}: {len(items)} item", flush=True)
    print("XONG GOI", flush=True)


if __name__ == "__main__":
    main()
