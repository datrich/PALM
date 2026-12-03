"""TWS quan sat + GWS tung khung cho moi (chuoi, vat) tu du lieu xuat (export_tws.py), chay tren PC.

Khung dung = vat duoc cam (it nhat mot tay co >= 2 phan tay cham chac, conf >= 0.5, gom ngon cai hoac long ban tay,
nhu one_hand.py) VA duoc nhac khoi mat do (diem thap nhat cao hon mat do >= LIFT_M; mat do = diem thap nhat cua moi
vat trong chuoi): vat con ty ban thi ban do trong luc, m (a - g) khong con la luc cua tay. Bo SG_WIN // 2 khung dau /
cuoi (dao ham Savitzky - Golay). Moi vat:
  - mau TWS: w_hat moi khung dung (30 Hz), he phan goc quanh khoi tam (wrench.task_wrench);
  - GWS moi khung danh gia (10 Hz): luc can thiet s (luc phap tuyen ngon tay / kg) cho cac bien the VARIANTS (cach dat
    trong so x diem cham la diem / vung ban kinh sigma), huong toi han u* (bien the full + vung);
  - tap TWS: ham tua tren huong co dinh + ellipsoid lech tam bao 95% mau.

    python -m tws.build --workers 16      (chay trong task_grasp_data/)
-> recordings/task_grasp_data/tws/obs/<dataset>/<key>__<vat>.npz, obs/objects.csv
   --subset 1tay: chi khung trong khoang cam mot tay (one_hand.py) -> obs_1tay/
   --sweep: tinh them do kha thi GWS (bien the full + diem / vung) theo cac cau hinh diem cham SWEEP (noi nguong khe,
            bo diem lun sau) tren CUNG cac khung danh gia -> s_sweep trong npz, cot *_<ten> trong objects.csv.
            Chon khung (cam) van theo conf >= 0.5 nhu one_hand.py, nen mau TWS khong doi giua cac nguong.
   --support local: mat do cuc bo = lan nam yen gan nhat cua vat (rest_support). Mac dinh global (diem thap nhat ca
            chuoi) SAI voi HOT3D: canh co nhieu mat do nen vat dang ty ban van bi tinh la da nhac.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")      # Windows: nhieu tien trinh x luong OpenBLAS -> het bo nho
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402

from tws import wrench as W  # noqa: E402

# data root: PALM_DATA (default <repo>/data); layout data/tws, data/palm_grasp, data/palm_sim
DATA_ROOT = Path(os.environ.get("PALM_DATA", Path(__file__).resolve().parents[1] / "data"))
ROOT = DATA_ROOT / "tws"
DATA, OBS = ROOT / "data", ROOT / "obs"
SUBSETS = {"all": "", "1tay": "_1tay"}      # 1tay: chi khung trong khoang cam mot tay (one_hand.py, events.csv)
EVAL_HZ, N_COND = 10.0, 2048
# cau hinh diem cham thu them (--sweep): ten -> (nguong khe d mm, bo Gaussian lun >= max_pen m hoac None)
SWEEP = {"d3": (3.0, None), "d4": (4.0, None), "pen5": (W.TOUCH_MM, 0.005)}
SWEEP_VARIANTS = (("full", "point"), ("full", "patch"))   # do kha thi khong phu thuoc trong so c_i
_MESH = _EVENTS = None


def obs_dir(subset: str = "all") -> Path:
    return ROOT / f"obs{SUBSETS[subset]}"


def one_hand_mask(ds: str, key: str, meta: dict, obj: dict, n: int) -> np.ndarray:
    """Khung nam trong mot khoang cam mot tay cua vat nay (events.csv cua one_hand.py: mot tay cam >= 1 s, tay kia khong
    cham vat). Vat khop theo mesh (TACO, HOT3D) hoac ten (ARCTIC, gop top + bottom)."""
    global _EVENTS
    if _EVENTS is None:
        _EVENTS = pd.read_csv(DATA / "one_hand_events.csv").groupby(["dataset", "key"])
    m = np.zeros(n, bool)
    try:
        e = _EVENTS.get_group((ds, key))
    except KeyError:
        return m
    ident = f"arctic/{obj['name']}" if ds == "arctic" else meta["parts"][obj["parts"][0]]["mesh_key"]
    for a, b in e[e["object"] == ident][["start", "end"]].itertuples(index=False):
        m[int(a):int(b)] = True
    return m


def meshes() -> dict:
    global _MESH
    if _MESH is None:
        z = np.load(DATA / "meshes.npz")
        a = {f: z[f] for f in ("pts", "nrm", "com", "inertia", "volume", "radius")}   # npz giai nen moi lan truy cap
        _MESH = {k: {f: v[i] for f, v in a.items()} for i, k in enumerate(z["keys"])}
    return _MESH


def held_mask(sp: np.ndarray, parts: list, n: int) -> np.ndarray:
    F = np.zeros((n, 2, 6), bool)
    s = sp[np.isin(sp["part"], parts) & (sp["conf"] >= W.FIRM)]
    F[s["t"], s["side"], s["finger"]] = True
    return ((F.sum(-1) >= 2) & (F[..., 0] | F[..., 5])).any(1)


def object_geometry(meta: dict, T0: np.ndarray, obj: dict):
    """Khoi luong tuong doi, khoi tam / quan tinh tung phan, ban kinh L va point cloud dieu kien (he phan goc, quanh
    khoi tam chung o khung 0)."""
    M = meshes()
    ks = [meta["parts"][k]["mesh_key"] for k in obj["parts"]]
    vol = np.array([M[k]["volume"] for k in ks])
    fr = vol / vol.sum()
    Tb = np.linalg.inv(T0[obj["base"]])
    P, N = [], []
    for j, k in zip(obj["parts"], ks):
        A = Tb @ T0[j]
        P.append(M[k]["pts"] @ A[:3, :3].T + A[:3, 3])
        N.append(M[k]["nrm"] @ A[:3, :3].T)
    com_b = sum(f * ((Tb @ T0[j])[:3, :3] @ M[k]["com"] + (Tb @ T0[j])[:3, 3]) for f, j, k in zip(fr, obj["parts"], ks))
    P = np.concatenate(P) - com_b
    N = np.concatenate(N)
    idx = np.random.default_rng(0).choice(len(P), N_COND, replace=False)
    return ks, fr, float(np.linalg.norm(P, axis=1).max()), P[idx].astype(np.float32), N[idx].astype(np.float32)


def lowest(T: np.ndarray, meta: dict) -> np.ndarray:
    """Diem thap nhat (theo huong len) cua moi phan moi khung (n, P); min toan bo = mat do."""
    M, up, n = meshes(), np.array(meta["up"], np.float64), len(T)
    return np.stack([(np.einsum("nij,vj->nvi", T[:, k, :3, :3], M[p["mesh_key"]]["pts"][::8].astype(np.float64))
                      + T[:, k, None, :3, 3]).reshape(n, -1, 3) @ up for k, p in enumerate(meta["parts"])], 1).min(-1)


REST_V, REST_S = 0.02, 0.3      # nam yen: khoi tam cham hon 2 cm/s, khong bi cam, lien tuc >= 0.3 s
SUPPORTS = ("global", "local")


def rest_support(low_o: np.ndarray, grasp: np.ndarray, com: np.ndarray, fps: float):
    """Mat do CUC BO cua mot vat moi khung (do cao theo huong len): do cao diem thap nhat cua vat (trung vi) o lan nam yen
    gan nhat theo thoi gian (truoc hoac sau khung do). Nam yen = khong bi cam va khoi tam gan dung yen, lien tuc
    >= REST_S. Can cho HOT3D: mot canh co nhieu mat do (san, ban, ke cach nhau 0.2 - 0.5 m) nen diem thap nhat ca chuoi
    khong phai mat ban. Khong co lan nam yen nao: dung diem thap nhat cua chinh vat.
    -> s (n,) do cao mat do, rest (n,) bool khung nam yen."""
    n = len(low_o)
    v = np.linalg.norm(savgol_filter(com, W.SG_WIN, W.SG_ORD, deriv=1, delta=1.0 / fps, axis=0), axis=1) \
        if n > W.SG_WIN else np.zeros(n)
    rest = np.zeros(n, bool)
    hs = np.full(n, np.nan)
    idx = np.flatnonzero(~grasp & (v < REST_V))
    if len(idx):
        br = np.flatnonzero(np.diff(idx) > 1)
        for a, b in zip(np.r_[idx[0], idx[br + 1]], np.r_[idx[br], idx[-1]] + 1):
            if b - a >= REST_S * fps:
                rest[a:b] = True
                hs[a:b] = np.median(low_o[a:b])
    if not rest.any():
        return np.full(n, low_o.min()), rest
    t = np.arange(n)
    pi = np.maximum.accumulate(np.where(rest, t, -1))                      # khung nam yen gan nhat <= t
    ni = np.minimum.accumulate(np.where(rest, t, n)[::-1])[::-1]           # khung nam yen gan nhat >= t
    use_prev = (pi >= 0) & ((ni >= n) | (t - pi <= ni - t))
    return np.where(use_prev, hs[np.clip(pi, 0, n - 1)], hs[np.clip(ni, 0, n - 1)]), rest


def object_state(z, meta: dict, obj: dict, subset: str = "all", support: str = "global"):
    """Moi khung cua mot vat: cam / nhac khoi mat do / khong cham vat khac, w_hat, khoi tam; kem hinh hoc vat.
    subset '1tay': chi tinh la cam o khung nam trong khoang cam mot tay cua vat.
    support 'global': mat do = diem thap nhat cua moi vat ca chuoi (cach cu, sai voi HOT3D nhieu mat do);
            'local' : mat do cuc bo rest_support (lan nam yen gan nhat cua chinh vat)."""
    T, sp, n, fps = z["part_T"].astype(np.float64), z["splats"], meta["frames"], float(meta["fps"])
    low = lowest(T, meta)
    low_o = low[:, obj["parts"]].min(1)
    grasp = held_mask(sp, obj["parts"], n)
    if subset == "1tay":
        grasp &= one_hand_mask(meta["dataset"], meta["key"], meta, obj, n)
    ks, fr, L, pc, pn = object_geometry(meta, T[0], obj)
    M = meshes()
    w, com = W.task_wrench(T[:, obj["parts"]], [M[k]["com"] for k in ks], [M[k]["inertia"] for k in ks], list(fr),
                           obj["parts"].index(obj["base"]), np.array(meta["up"]), fps, L)
    if support == "local":
        s, rest = rest_support(low_o, held_mask(sp, obj["parts"], n), com, fps)
    else:
        s, rest = np.full(n, low.min()), np.zeros(n, bool)
    lifted = low_o > s + W.LIFT_M
    free = ~z["ext_contact"][:, obj["parts"]].any(1) if "ext_contact" in z.files else np.ones(n, bool)
    held = grasp & lifted & free
    held[: W.SG_WIN // 2] = held[-(W.SG_WIN // 2):] = False
    return dict(T=T, grasp=grasp, lifted=lifted, free=free, held=held, w=w, com=com, ks=ks, fr=fr, L=L, pc=pc, pn=pn,
                low=low_o, support=s, rest=rest, low_all=float(low.min()))


def contacts_at(z, st: dict, obj: dict, t: int, touch_mm: float = W.TOUCH_MM, max_pen: float | None = None):
    """Diem cham chac cua tay tren vat o khung t (khe d <= touch_mm; max_pen: bo Gaussian lun >= max_pen m), he phan goc
    quanh khoi tam: p, n (don vi), ngon, sigma, ben tay."""
    sp, T = z["splats"], st["T"]
    cmin = W.FIRM if touch_mm == W.TOUCH_MM else W.conf_at(touch_mm) * (1 - 1e-5)   # conf luu float32
    sel = (sp["t"] == t) & np.isin(sp["part"], obj["parts"]) & (sp["conf"] >= cmin)
    if max_pen is not None:
        sel &= sp["pen"] < max_pen
    c = sp[sel]
    if not len(c):
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, int), np.zeros(0), np.zeros(0, int)
    A, Rb = T[t, c["part"]], T[t, obj["base"], :3, :3]
    p = (np.einsum("nij,nj->ni", A[:, :3, :3], c["c"]) + A[:, :3, 3] - st["com"][t]) @ Rb
    nn = np.einsum("nij,nj->ni", A[:, :3, :3], c["n"]) @ Rb
    return p, nn / np.linalg.norm(nn, axis=1, keepdims=True), c["finger"].astype(int), c["sigma"].astype(np.float64), \
        c["side"].astype(int)


def evaluate(p, nn, finger, sigma, L, w, dual_variant=("full", "patch"), variants=W.VARIANTS):
    """Luc can thiet s cho moi bien the trong variants (+ huong toi han cua bien the dual_variant)."""
    s, u = np.full(len(variants), np.inf), None
    for vi, (sch, kind) in enumerate(variants):
        cw = W.weights(nn, finger, sch)
        pp, np_, cc = (p, nn, cw) if kind == "point" else W.patch(p, nn, sigma, cw)
        if (sch, kind) == dual_variant:
            s[vi], u = W.required(W.primitives(pp, np_, L), cc, w, dual=True)
        else:
            s[vi] = W.required(W.primitives(pp, np_, L), cc, w)
    return s, u


def process(args):
    ds, f, subset, sweep, support = args
    out = obs_dir(subset)
    try:
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        n, fps = meta["frames"], float(meta["fps"])
        if n < 3 * W.SG_WIN:
            return []
        U = W.directions()
        rows = []
        for oi, obj in enumerate(meta["objects"]):
            st = object_state(z, meta, obj, subset, support)
            grasp, lifted, free, held, w, L = st["grasp"], st["lifted"], st["free"], st["held"], st["w"], st["L"]
            if held.sum() < fps:                               # cam va nhac < 1 s: bo
                continue
            ks, fr, pc, pn = st["ks"], st["fr"], st["pc"], st["pn"]
            th = np.flatnonzero(held)
            stride = max(1, int(round(fps / EVAL_HZ)))
            te = th[::stride]
            S = np.full((len(te), len(W.VARIANTS)), np.inf)
            Ustar = np.zeros((len(te), 6), np.float32)
            nf = np.zeros((len(te), 2), np.int16)
            cfg = list(SWEEP.items()) if sweep else []
            Ssw = np.full((len(te), len(cfg), len(SWEEP_VARIANTS)), np.inf)
            nfs = np.zeros((len(te), len(cfg), 2), np.int16)
            for j, t in enumerate(te):
                for ci, (_, (dmm, pmax)) in enumerate(cfg):
                    p, nn, finger, sigma, _ = contacts_at(z, st, obj, t, dmm, pmax)
                    if len(p):
                        nfs[j, ci] = (finger < 5).sum(), (finger == 5).sum()
                        Ssw[j, ci] = evaluate(p, nn, finger, sigma, L, w[t], None, SWEEP_VARIANTS)[0]
                p, nn, finger, sigma, _ = contacts_at(z, st, obj, t)
                if not len(p):
                    continue
                nf[j] = (finger < 5).sum(), (finger == 5).sum()
                S[j], u = evaluate(p, nn, finger, sigma, L, w[t])
                if u is not None:
                    Ustar[j] = u
            X = w[th]
            mu, Sig, k = W.ellipsoid(X)
            name = f"{meta['key']}__{oi}"
            (out / ds).mkdir(parents=True, exist_ok=True)
            extra = dict(s_sweep=Ssw.astype(np.float32), n_contacts_sweep=nfs,
                         sweep=json.dumps({k: v for k, v in cfg})) if cfg else {}
            np.savez_compressed(out / ds / f"{name}.npz", samples=X.astype(np.float32), t_held=th.astype(np.int32),
                                t_eval=te.astype(np.int32), s=S.astype(np.float32), u_star=Ustar, n_contacts=nf, **extra,
                                h=W.hull_support(U, X).astype(np.float32), mu=mu, cov=Sig, k=k, L=L, pc=pc, pn=pn,
                                meta=json.dumps(dict(meta, object=obj, object_index=oi, mesh_keys=ks, fracs=fr.tolist()),
                                                ensure_ascii=False))
            moving = np.linalg.norm(X[:, :3] - X[:, :3].mean(0), axis=1)
            tag = ["_".join(v) for v in W.VARIANTS]
            fin = [S[np.isfinite(S[:, i]), i] for i in range(len(tag))]
            swc = {}
            for ci, (cn, _) in enumerate(cfg):
                for vi, v in enumerate(SWEEP_VARIANTS):
                    f_ = Ssw[np.isfinite(Ssw[:, ci, vi]), ci, vi]
                    swc[f"infeasible_{'_'.join(v)}_{cn}"] = round(float(1 - len(f_) / max(len(te), 1)), 3)
                    swc[f"s_{'_'.join(v)}_p50_{cn}"] = float(np.median(f_)) if len(f_) else np.nan
                swc[f"contacts_finger_{cn}"] = float(nfs[:, ci, 0].mean())
                swc[f"contacts_palm_{cn}"] = float(nfs[:, ci, 1].mean())
            rows.append(dict(dataset=ds, key=meta["key"], obj=oi, file=name, object=obj["name"], role=obj["role"],
                             task=meta["task"], mesh="+".join(ks), frames=n, grasp=int(grasp.sum()), held=len(th),
                             held_s=round(len(th) / fps, 2),
                             supported_frac=round(float((grasp & ~lifted).sum() / max(grasp.sum(), 1)), 3),
                             ext_contact_frac=round(float((grasp & lifted & ~free).sum() / max(grasp.sum(), 1)), 3),
                             L_cm=round(L * 100, 1), n_eval=len(te),
                             **{f"infeasible_{g}": round(float(1 - len(f_) / max(len(te), 1)), 3) for g, f_ in zip(tag, fin)},
                             **{f"s_{g}_p50": float(np.median(f_)) if len(f_) else np.nan for g, f_ in zip(tag, fin)},
                             **{f"s_{g}_p95": float(np.percentile(f_, 95)) if len(f_) else np.nan for g, f_ in zip(tag, fin)},
                             contacts_finger=float(nf[:, 0].mean()), contacts_palm=float(nf[:, 1].mean()),
                             force_p50=float(np.median(np.linalg.norm(X[:, :3], axis=1))),
                             dyn_p95=float(np.percentile(moving, 95)),
                             torque_p95=float(np.percentile(np.linalg.norm(X[:, 3:], axis=1), 95)), **swc))
        return rows
    except Exception as e:  # noqa: BLE001
        return [dict(dataset=ds, file=Path(f).stem, error=f"{type(e).__name__}: {e}")]


def process_job(args):
    """process + ten chuoi (de ghi checkpoint)."""
    return [args[0], Path(args[1]).stem], process(args)


def _jsonable(o):
    return o.item() if hasattr(o, "item") else str(o)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--datasets", nargs="+", default=["taco", "arctic", "hot3d"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--subset", choices=list(SUBSETS), default="all")
    ap.add_argument("--retry-errors", action="store_true", help="chi chay lai cac chuoi bao loi trong objects.csv")
    ap.add_argument("--sweep", action="store_true", help=f"them do kha thi theo cau hinh diem cham {list(SWEEP)}")
    ap.add_argument("--fresh", action="store_true", help="bo checkpoint objects.partial.jsonl, chay lai tu dau")
    ap.add_argument("--support", choices=SUPPORTS, default="global",
                    help="mat do: global = diem thap nhat ca chuoi (cu); local = lan nam yen gan nhat (dung cho HOT3D)")
    args = ap.parse_args()
    jobs = [(ds, f) for ds in args.datasets if (DATA / ds).exists()
            for f in sorted((DATA / ds).glob("*.npz"))[: args.limit or None]]
    retry = None
    if args.retry_errors:
        prev = pd.read_csv(obs_dir(args.subset) / "objects.csv")
        retry = prev[prev["error"].notna()] if "error" in prev else prev.iloc[:0]
        bad = set(zip(retry["dataset"], retry["file"]))
        jobs = [(ds, f) for ds, f in jobs if (ds, f.stem) in bad]
    out = obs_dir(args.subset)
    out.mkdir(parents=True, exist_ok=True)
    # checkpoint: moi chuoi xong -> cac dong ket qua + dau {"_job": [ds, ten]} vao objects.partial.jsonl (flush + fsync).
    # Bi ngat (mat dien, GPU / RAM loi, phien ket thuc): chay lai DUNG lenh cu se bo qua cac chuoi da xong.
    part = out / "objects.partial.jsonl"
    cfg = dict(datasets=args.datasets, subset=args.subset, sweep=args.sweep, limit=args.limit, retry=args.retry_errors,
               support=args.support)
    rows, done = [], set()
    if part.exists() and not args.fresh:
        lines = [json.loads(x) for x in part.read_text(encoding="utf8").splitlines() if x.strip()]
        if lines and lines[0].get("_config") == cfg:
            for x in lines[1:]:
                if "_job" in x:
                    done.add(tuple(x["_job"]))
                else:
                    rows.append(x)
            print(f"tiep tuc tu checkpoint: {len(done)} chuoi da xong", flush=True)
    if not done:
        rows = []
        part.write_text(json.dumps({"_config": cfg}) + "\n", encoding="utf8")
    todo = [(ds, f) for ds, f in jobs if (ds, f.stem) not in done]
    print(f"{len(jobs)} chuoi, con {len(todo)}", flush=True)
    t0 = time.time()
    with open(part, "a", encoding="utf8") as fp, Pool(args.workers) as pool:
        for i, (job, r) in enumerate(pool.imap_unordered(process_job, [(ds, f, args.subset, args.sweep, args.support)
                                                                        for ds, f in todo], chunksize=2)):
            rows += r
            for x in r:
                fp.write(json.dumps(x, default=_jsonable) + "\n")
            fp.write(json.dumps({"_job": job}) + "\n")
            fp.flush()
            os.fsync(fp.fileno())
            if (i + 1) % 200 == 0 or i + 1 == len(todo):
                print(f"  {i + 1}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    old = out / "objects.csv"
    if retry is not None:                                      # bo dong loi cu, giu phan con lai
        df = pd.concat([prev[prev["error"].isna()] if "error" in prev else prev, df], ignore_index=True)
    elif old.exists():                                         # giu ket qua dataset khac da tinh truoc
        prev = pd.read_csv(old)
        df = pd.concat([prev[~prev["dataset"].isin(args.datasets)], df], ignore_index=True)
    df.to_csv(old, index=False)
    part.unlink(missing_ok=True)                               # da ghi ket qua cuoi -> bo checkpoint
    err = df["error"].notna().sum() if "error" in df else 0
    print(f"XONG {len(df)} vat, loi {err}", flush=True)
