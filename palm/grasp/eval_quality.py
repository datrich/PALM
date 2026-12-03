"""Muc 2 cua danh gia bo sung (docs/05 muc 15.9): chat luong giai tich cua tu the kep da chon, theo cac metric da cong bo,
tren goi item cua quality_pack (chay duoc tren the CPU server: numpy / scipy + tws.gripper_bridge, CPU).

Voi moi item x gripper x cach (cua ta: tu the da luu -> dong lai bang GB.close; baseline: chay lai DUNG nhanh 'pred' cua
GB.bridge, cung hat giong) -> diem cham hai ma Pp, Pm, truc kep ex; voi moi he so ma sat mu trong MUS (non 8 canh):
  feas, nstar : nhu cau noi (GB.jaw_required: luc phap tuyen toi da MOI MA, don vi trong luong vat) -> thanh cong(mu)
                = co tu the va feas >= 0.999 (quet mu nhu GraspNet-1Billion, 2020)
  q_tws       : he so TWS kieu Li & Sastry (1988) / Borst et al. (ICRA 2004) voi GWS chuan L1 (tong luc phap tuyen = 1
                trong luong vat): he so co lon nhat k de k * (moi mau TWS) nam trong GWS = 1 / max_t F_L1(w_t);
                0 neu co mau khong tao duoc
  eps         : Ferrari-Canny Q1 (ICRA 1992): khoang cach tu goc toi bien bao loi cac wrench canh non (moi canh luc phap
                tuyen 1, mo men / L); 0 neu khong khep luc (goc khong nam trong bao loi)
Kiem dung lai o mu = 0.5: feas / nstar / dh phai trung voi so da luu (rows.jsonl, eval_bridge.csv).
Ket qua tung item -> <out> (jsonl; flush + fsync; chay lai bo qua item da xong, bo dong cuoi bi cat).
  python -m palm.grasp.eval_quality --pack <pack> --out <out.jsonl> --workers 12 [--limit 20]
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
from scipy.optimize import linprog  # noqa: E402
from scipy.spatial import ConvexHull, cKDTree  # noqa: E402

from tws import contact_physics as PH  # noqa: E402
from tws import gripper_bridge as GB  # noqa: E402
from tws import wrench as W  # noqa: E402

MUS = (0.2, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2)
GR = tuple(GB.GRIPPERS)
_G: dict = {}


def prims(p: np.ndarray, n: np.ndarray, L: float, mu: float) -> np.ndarray:
    """Nhu tws.wrench.primitives nhung mu la tham so (canh non: luc phap tuyen 1, huong vao vat)."""
    nin = -n / np.linalg.norm(n, axis=1, keepdims=True)
    a = np.where(np.abs(nin[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    t1 = np.cross(nin, a)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(nin, t1)
    th = 2 * np.pi * np.arange(W.N_EDGES) / W.N_EDGES
    f = nin[:, None] + mu * (np.cos(th)[None, :, None] * t1[:, None] + np.sin(th)[None, :, None] * t2[:, None])
    return np.concatenate([f, np.cross(p[:, None], f) / L], -1)


def quality(Pp, Pm, ex, tws: np.ndarray, L: float, mu: float) -> dict:
    Wp = prims(Pp, np.tile(ex, (len(Pp), 1)), L, mu)
    Wm = prims(Pm, np.tile(-ex, (len(Pm), 1)), L, mu)
    K = Wp.shape[1]
    Wa = np.concatenate([Wp, Wm]).reshape(-1, 6)
    n = len(Wa)
    A_ub = np.zeros((2, n + 1))
    A_ub[0, :len(Pp) * K] = 1.0
    A_ub[1, len(Pp) * K:n] = 1.0
    A_ub[:, -1] = -1.0
    jaw, tot = [], []
    for w in tws:
        r = linprog(np.r_[np.zeros(n), 1.0], A_ub=A_ub, b_ub=np.zeros(2), A_eq=np.c_[Wa.T, np.zeros(6)], b_eq=w,
                    bounds=[(0, None)] * (n + 1), method="highs")
        jaw.append(float(r.x[-1]) if r.status == 0 else np.inf)
        r2 = linprog(np.ones(n), A_eq=Wa.T, b_eq=w, bounds=[(0, None)] * n, method="highs")
        tot.append(float(r2.fun) if r2.status == 0 else np.inf)
    jaw, tot = np.array(jaw), np.array(tot)
    ok = np.isfinite(jaw)
    try:
        off = ConvexHull(Wa).equations[:, -1]
        eps = float(-off.max()) if (off < 0).all() else 0.0
    except Exception:                                   # noqa: BLE001  bao loi suy bien (it chieu) -> khong khep luc
        eps = 0.0
    return dict(feas=float(ok.mean()), nstar=float(jaw.max() / GB.G) if ok.all() else np.inf,
                q_tws=float(GB.G / tot.max()) if np.isfinite(tot).all() else 0.0, eps=eps)


def _init(pack: str):
    _G.clear()
    for d in sorted(Path(pack).iterdir()):
        if (d / "meta.json").exists():
            m = json.loads((d / "meta.json").read_text(encoding="utf8"))
            arr = {f.stem: np.load(f, mmap_mode="r") for f in d.glob("*.npy")}
            _G[d.name] = (m, arr)


def jobs(pack: str) -> list:
    _init(pack)
    return [(g, j) for g, (m, _) in _G.items() for j in range(len(m["names"]))]


def _metrics(gr, tws, L, gt_tree) -> dict:
    out = {}
    dh = float(gt_tree.query(np.r_[gr["Pp"], gr["Pm"]])[0].mean() * 1000) if gt_tree is not None else np.nan
    out["dh"] = dh
    for mu in MUS:
        q = quality(gr["Pp"], gr["Pm"], gr["ex"], tws, L, mu)
        for k, v in q.items():
            out[f"{k}@{mu}"] = v
    return out


def one(key) -> dict:
    g, j = key
    m, A = _G[g]
    name = m["names"][j]
    pts = np.asarray(A["pts"][j], np.float64)
    nrm = np.asarray(A["nrm"][j], np.float64)
    y = np.asarray(A["y"][j], np.float64)
    tws = np.asarray(A["tws"][j][:int(A["ntws"][j])], np.float64)
    L = float(A["L"][j])
    z_sup = float(pts[:, 2].min())
    gt = pts[(y >= PH.THR).any(1)]
    tree = cKDTree(gt) if len(gt) else None
    row = dict(group=g, fold=m["fold"], file=name, dataset=m["datasets"][j], hash=m["hashes"][j])
    t0 = time.perf_counter()
    cache = {}
    for gi, (gname, gp) in enumerate(GB.GRIPPERS.items()):
        for meth in m["ours"]:                                   # tu the da luu -> dong lai
            pose = np.asarray(A[f"pose_{meth}"][j, gi], np.float64)
            ref = np.asarray(A[f"ref_{meth}"][j, gi], np.float64)
            k = f"{meth}_{gname}"
            if not np.isfinite(pose).all():
                row[f"{k}_found"] = 0.0
                continue
            ck = (gname, tuple(np.round(pose, 9)))
            if ck not in cache:
                gr = GB.close(pts, pose[:3], pose[3:6], pose[6:9], gp, z_sup)
                cache[ck] = None if gr is None else _metrics(gr, tws, L, tree)
            r = cache[ck]
            if r is None:
                row[f"{k}_found"] = np.nan                       # khong dong lai duoc: loi kiem
                continue
            row[f"{k}_found"] = 1.0
            row.update({f"{k}_{x}": v for x, v in r.items()})
            row[f"{k}_ref"] = [float(x) for x in ref]
        for b in m["bases"]:                                     # chay lai nhanh 'pred' cua GB.bridge
            if not bool(A[f"has_{b}"][j]):
                continue
            k = f"{b}_{gname}"
            fld = np.asarray(A[f"field_{b}"][j], np.float32).astype(np.float64)
            rng = np.random.default_rng([zlib.crc32(name.encode()), gi, GB.METHODS.index("pred")])
            Ra, Rb = GB.region(fld[:, 0]), GB.region(fld[:, 1])
            res, _ = GB.search(pts, nrm, GB.seed_lines(pts, nrm, Ra, Rb, rng), gp, tws, L, z_sup,
                               pts[np.union1d(Ra, Rb)])
            row[f"{k}_ref"] = [float(x) for x in np.asarray(A[f"br_{b}"][j, gi], np.float64)]
            if res is None:
                row[f"{k}_found"] = 0.0
                continue
            row[f"{k}_found"] = 1.0
            row[f"{k}_feas0"], row[f"{k}_nstar0"] = float(res["feas"]), float(res["nstar"])
            row.update({f"{k}_{x}": v for x, v in _metrics(res, tws, L, tree).items()})
    row["sec"] = round(time.perf_counter() - t0, 2)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="chi N item dau moi nhom (do toc do / kiem)")
    a = ap.parse_args()
    out = Path(a.out)
    done = set()
    if out.exists():
        for ln in out.read_text(encoding="utf8").splitlines():
            try:
                r = json.loads(ln)
                done.add((r["group"], r["file"]))
            except (json.JSONDecodeError, KeyError):
                pass
    todo = jobs(a.pack)
    if a.limit:
        todo = [k for k in todo if k[1] < a.limit]
    todo = [k for k in todo if (k[0], _G[k[0]][0]["names"][k[1]]) not in done]
    print(f"{len(todo)} item can cham ({len(done)} da xong) -> {out}", flush=True)
    t_all = time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.pack,)) as ex, open(out, "a", encoding="utf8") as fo:
        fut = {ex.submit(one, k): k for k in todo}
        for i, fu in enumerate(as_completed(fut)):
            try:
                r = fu.result()
            except Exception as e:  # noqa: BLE001
                g, j = fut[fu]
                r = dict(group=g, file=_G[g][0]["names"][j], error=f"{type(e).__name__}: {e}"[:300])
            fo.write(json.dumps(r, default=float) + "\n")
            fo.flush()
            os.fsync(fo.fileno())
            if (i + 1) % 100 == 0 or i + 1 == len(todo):
                el = time.time() - t_all
                print(f"  {i + 1}/{len(todo)} {el:.0f}s, con ~{el / (i + 1) * (len(todo) - i - 1) / 60:.0f} phut", flush=True)
    print("XONG", flush=True)


if __name__ == "__main__":
    main()
