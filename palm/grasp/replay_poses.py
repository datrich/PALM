"""Tu the kep cho canh phat lai Isaac (docs/05 muc 7.3): cach moi (truong quan trong + G0 + do chong, bien the C0 / C1)
CO rang buoc co tay (nhu cau hinh chinh predw2), va oracle gtw2 (vung GT + gripper_bridge.bridge_wrist2) cho canh moi.

Co tay = khung co tay giai phau cua tay cam luc t_g, dua ve he vat luc t0 (nhu tws.replay_wrist). Item dung lai bang
ContactSet (kiem bang bam diem voi items/<ten>.npz). Ghi <sim>/poses_wrist_gws_<tag>.json (sim_replay tu nap
poses_wrist*.json); KHONG sua file tu the cu. Cach: gwsC0w_<tag>, gwsC1w_<tag> (+ gtw2 neu canh chua co).
Dung (PC, venv tws): python -m palm.grasp.replay_poses --sim <sim dir> --fold 1 --part test --imp gt_t0 --tag t0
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

import numpy as np  # noqa: E402

from palm.grasp import select as SL  # noqa: E402
from palm.grasp.eval_analytic import IMP  # noqa: E402
from palm.grasp.replay_scenes import contact_set  # noqa: E402
from tws import contact_physics as PH  # noqa: E402
from tws import gripper_bridge as GB  # noqa: E402
from tws import sim_export as SE  # noqa: E402

_W: dict = {}
KEYS = ("found", "feas", "nstar", "dh", "overlap", "cover", "wang", "step", "anchor", "pose")
# kich thuoc pad DO TRONG ISAAC (bao cao Bang 3) thay cho mo hinh giai tich (--cal; ap dung cho MOI cach, ke ca oracle)
PAD_CAL = {"2f85": (0.022, 0.038), "hande": (0.020, 0.018), "2f140": (0.022, 0.065)}


def _init(fold, part, imp, cal=False, pred="", files=None, m1=""):
    ds_, paths = contact_set(fold, part, files)
    _W.update(ds=ds_, paths=paths, pos={Path(p).stem: i for i, p in enumerate(paths)}, imp=imp, pred=None, m1=None)
    if m1:                                       # du doan M1 (pred_<part> cua luot tham chieu): ten -> (file, chi so, bam)
        sub = "pred_val" if part == "val" else "pred_test"
        _W["m1"] = {str(n): (f, j, int(np.load(f)["hashes"][j]) & 0xFFFFFFFF)
                    for f in sorted((Path(m1) / sub).glob("[0-9]*.npz")) for j, n in enumerate(np.load(f)["names"])}
    if cal:
        for g, (w, ln) in PAD_CAL.items():
            GB.GRIPPERS[g]["pad_w"], GB.GRIPPERS[g]["pad_l"] = w, ln
    if pred:
        idx = {}
        for f in sorted((Path(pred) / f"pred_{part}").glob("[0-9]*.npz")):
            z = np.load(f)
            for j, n in enumerate(z["names"]):
                idx[str(n)] = (f, j, int(z["hashes"][j]) & 0xFFFFFFFF)
        _W["pred"] = idx


def clean(r: dict) -> dict:
    return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items()}


def one(name: str, sim: str, tag: str, need_gt: bool) -> dict:
    sim = Path(sim)
    i = _W["pos"][name]
    it, rec = SE.rebuild(_W["ds"], i)
    zi = np.load(sim / "items" / f"{name}.npz")
    assert np.allclose(zi["pts"], it["pts"], atol=1e-6), f"{name}: item khac luc xuat canh"
    tr = np.load(sim / "traj" / f"{name}.npz", allow_pickle=False)
    ig = int(tr["i_g"])
    Dg = tr["obj_T"][ig].astype(np.float64) @ np.linalg.inv(tr["obj_T"][0].astype(np.float64))
    pw = (np.linalg.inv(Dg) @ tr["wrist_T"][ig].astype(np.float64))[:3, 3]
    pts, nrm, y = it["pts"].astype(np.float64), it["feat"][:, :3].astype(np.float64), it["y"].astype(np.float64)
    tws = it["tws_full"][PH.extreme_samples(it["tws_full"], PH.MAX_TWS)]
    L = float(it["L"])
    dsn = Path(_W["paths"][i]).parent.name
    if _W["pred"] is not None:                   # truong du doan (M / M1) -> tam
        from palm.grasp.m_data import centers_from_heat
        from tws import train_contact as T
        pf, j, h = _W["pred"][name]
        assert T.item_hash(it) == h, f"{name}: bam diem khac luc du doan"
        pr = np.load(pf)["preds"][j].astype(np.float64)
        cen = centers_from_heat(pts, nrm, pr.mean(0) if pr.ndim == 3 else pr)
    else:
        cen = SL.to_frame(SL.kept(np.load(IMP / _W["imp"] / dsn / f"{name}.npz")["centers_G"]), rec)
    P = {f"gwsC0w_{tag}": {}, f"gwsC1w_{tag}": {}}
    for g, gg in GB.GRIPPERS.items():
        r = SL.select(pts, nrm, cen, tws, L, gg, wrist=pw) if len(cen) else {"C0": None, "C1": None}
        for v in ("C0", "C1"):
            s = SL.summarize(r[v], y, pts)
            P[f"gwsC{v[1]}w_{tag}"][g] = clean({k: s.get(k) for k in KEYS})
    if need_gt:
        b = GB.bridge_wrist2(pts, nrm, y, y, it["tws_full"], L, pw, seed=zlib.crc32(name.encode()), methods=("gt",),
                             side=True, tag="w2")
        P[need_gt] = {g: clean({k: b.get(f"br_gtw2_{g}_{k}") for k in ("found", "feas", "nstar", "dh", "wang", "pose")})
                      for g in GB.GRIPPERS}
    if _W.get("m1") is not None:                 # baseline predw2 = truong M1 + cau noi v2 (y nhu tws.replay_wrist --v2)
        from tws import train_contact as T
        pf, j, h = _W["m1"][name]
        assert T.item_hash(it) == h, f"{name}: bam diem khac luc du doan M1"
        p1 = np.load(pf)["preds"][j].astype(np.float64)
        b = GB.bridge_wrist2(pts, nrm, p1, y, it["tws_full"], L, pw, seed=zlib.crc32(name.encode()),
                             methods=("pred",), side=True, tag="w2")
        P["predw2"] = {g: clean({k: b.get(f"br_predw2_{g}_{k}") for k in ("found", "feas", "nstar", "dh", "wang", "pose")})
                       for g in GB.GRIPPERS}
    return dict(name=name, poses=P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--part", default="test", choices=["test", "val", "nontest", "files"])
    ap.add_argument("--imp", default="gt_t0")
    ap.add_argument("--tag", default="t0")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--cal", action="store_true", help="kich thuoc pad do trong Isaac cho MOI cach (them oracle gtw2c)")
    ap.add_argument("--pred", default="", help="thu muc co pred_<part>/ (M / M1): truong du doan thay cho D-GT")
    ap.add_argument("--no-gt", action="store_true", help="khong tinh oracle (vd. khi da co o tag khac)")
    ap.add_argument("--m1", default="", help="luot M1 tham chieu (co pred_test/): them baseline predw2")
    a = ap.parse_args()
    sim = Path(a.sim)
    names = (sim / "names.txt").read_text(encoding="utf8").split()
    have_gt = (sim / "poses_wrist_v2.json").exists()                 # replay50: gtw2 da co, khong tinh lai
    need_gt = "" if a.no_gt else ("gtw2c" if a.cal else ("" if have_gt else "gtw2"))
    pf = sim / f"poses_wrist_gws_{a.tag}.json"
    out = json.loads(pf.read_text(encoding="utf8")) if pf.exists() else {}
    todo = [n for n in names if n not in out]
    print(f"{len(names)} canh, con {len(todo)}; oracle: {need_gt or 'khong tinh'}", flush=True)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.fold, a.part, a.imp, a.cal, a.pred, names if a.part == "files" else None, a.m1)) as ex:
        fut = {ex.submit(one, n, str(sim), a.tag, need_gt): n for n in todo}
        for k, f in enumerate(as_completed(fut)):
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                print(f"  LOI {fut[f]}: {e!r}"[:300], flush=True)
                continue
            out[r["name"]] = r["poses"]
            tmp = pf.with_suffix(".tmp")
            tmp.write_text(json.dumps(out), encoding="utf8")
            for k_ in range(20):                         # Windows: file dich dang bi doc -> thu lai
                try:
                    os.replace(tmp, pf)
                    break
                except PermissionError:
                    time.sleep(0.5)
            fnd = {m: sum(int(r["poses"][m][g]["found"] or 0) for g in GB.GRIPPERS) for m in r["poses"]}
            print(f"  {k + 1}/{len(todo)} {r['name']}: {fnd}", flush=True)
    print("XONG", len(out), "/", len(names), flush=True)


if __name__ == "__main__":
    main()
