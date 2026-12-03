"""Phat hien khoang MOT TAY (ban 2): mot tay (trai hoac phai) cam / tuong tac voi mot vat, tay kia khong tuong tac voi
vat do, du lau. Khong chi dua vao va cham mesh: mesh tay MANO va mesh vat lech tay / vat that vai mm, nen co luc video
that dang cam ma mesh khong cham.

Bon tin hieu cho moi (khung, tay, vat), tu du lieu xuat (export_tws.py, can key hand_dist):
  a     cham mesh: >= 2 phan tay (5 ngon, long ban tay) cham chac, co ngon cai hoac long ban tay. Hai nguong khe:
        a167 (conf >= 0.5, d <= 1.67 mm, nhu build.held_mask) va a4 (d <= 4 mm).
  near  khoang cach nho nhat tu 778 dinh MANO toi mat vat <= NEAR_M (hand_dist).
  coup  gan dong hoc: vat dang chuyen dong va pose cua vat TRONG HE CO TAY gan nhu dung yen (vat di theo tay nhu mot
        khoi cung), da so trong cua so COUP_WIN_S.
  supp  do trong luc: vat da nhac khoi mat do cuc bo (build.rest_support), khong cham vat khac, va chi co tay nay o gan.
Quy tac:
  tay A cam vat      = a167 | (near & coup) | supp
  tay B tuong tac    = a4 | dist <= FAR_M | (coup & dist <= COUP_NEAR_M)
  khoang 1 tay       = khung lien tuc co (A cam & B khong tuong tac); lap khe <= GAP_S neu trong khe B khong tuong
                       tac; giu khoang >= MIN_S. Ca tay trai lan tay phai.
Moi khoang ghi them so khung theo tung tin hieu, dac biet n_meshless = khung "cam" ma mesh khong cham ca o 4 mm (do
dung muc lech mesh - tay that). Ma tran dong thuan: dem khung (tay o gan vat < 5 cm) theo to hop bit cac tin hieu.

    python -m tws.one_hand_v2 --workers 14     (chay trong task_grasp_data/)
-> recordings/task_grasp_data/tws/one_hand_v2/{events.csv, agreement.csv, compare_old.csv, summary.json}
Checkpoint: moi chuoi xong ghi vao one_hand_v2/events.partial.jsonl; chay lai dung lenh thi tiep tuc (--fresh lam lai).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from tws import build as B  # noqa: E402
from tws import wrench as W  # noqa: E402

OUT = B.ROOT / "one_hand_v2"
NEAR_M, FAR_M, COUP_NEAR_M, CTX_M = 0.015, 0.020, 0.05, 0.05
MOVE_V, MOVE_W = 0.03, np.deg2rad(20.0)          # vat dang chuyen dong (the gioi)
REL_FRAC, REL_V0, REL_W0 = 0.5, 0.01, np.deg2rad(10.0)   # tuong doi co tay: <= REL_FRAC * toc do vat + nguong nho
DIFF_S, COUP_WIN_S = 0.1, 0.3                    # sai phan trung tam +-0.1 s; cua so da so 0.3 s
GAP_S, MIN_S = 0.2, 0.5
SIDES = ("left", "right")
BITS = dict(a167=1, a4=2, near=4, coup=8, supp=16)


# ------------------------------------------------------------------ ham thuan tren mang (co test)
def contact_grasp(sp: np.ndarray, parts: list, n: int, side: int, conf_min: float) -> np.ndarray:
    """Cham mesh cua mot tay: >= 2 phan tay cham (conf >= conf_min), gom ngon cai (0) hoac long ban tay (5)."""
    F = np.zeros((n, 6), bool)
    s = sp[np.isin(sp["part"], parts) & (sp["side"] == side) & (sp["conf"] >= conf_min) & (sp["finger"] <= 5)]
    F[s["t"], s["finger"]] = True
    return (F.sum(1) >= 2) & (F[:, 0] | F[:, 5])


def speeds(T: np.ndarray, fps: float, half: int | None = None):
    """Toc do dai (m/s) va goc (rad/s) cua chuoi pose (n,4,4) bang sai phan trung tam +-half khung."""
    n = len(T)
    h = half or max(1, int(round(DIFF_S * fps)))
    a, b = np.clip(np.arange(n) - h, 0, n - 1), np.clip(np.arange(n) + h, 0, n - 1)
    dt = np.maximum(b - a, 1) / fps
    v = np.linalg.norm(T[b, :3, 3] - T[a, :3, 3], axis=1) / dt
    R = np.einsum("nji,njk->nik", T[a, :3, :3], T[b, :3, :3])
    w = Rotation.from_matrix(R).magnitude() / dt
    return v, w


def majority(mask: np.ndarray, win: int) -> np.ndarray:
    """Da so trong cua so truot do dai win (le), bien xu ly bang cua so ngan lai."""
    if win <= 1:
        return mask.copy()
    c = np.r_[0, np.cumsum(mask.astype(np.int64))]
    n, h = len(mask), win // 2
    a, b = np.clip(np.arange(n) - h, 0, n), np.clip(np.arange(n) + h + 1, 0, n)
    return (c[b] - c[a]) * 2 > (b - a)


def coupled(T_obj: np.ndarray, T_wrist: np.ndarray, fps: float) -> np.ndarray:
    """Vat dang chuyen dong va pose vat trong he co tay gan nhu dung yen (da so trong COUP_WIN_S)."""
    vo, wo = speeds(T_obj, fps)
    rel = np.einsum("nij,njk->nik", np.linalg.inv(T_wrist), T_obj)
    vr, wr = speeds(rel, fps)
    moving = (vo > MOVE_V) | (wo > MOVE_W)
    rigid = (vr <= REL_FRAC * vo + REL_V0) & (wr <= REL_FRAC * wo + REL_W0)
    return majority(moving & rigid, max(1, int(round(COUP_WIN_S * fps)) | 1))


def fill_gaps(mask: np.ndarray, max_gap: int, block: np.ndarray | None = None) -> np.ndarray:
    """Lap khe False dai <= max_gap nam giua hai doan True; khong lap neu trong khe co block."""
    m = mask.copy()
    idx = np.flatnonzero(mask)
    if len(idx) < 2:
        return m
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1 and (block is None or not block[a + 1:b].any()):
            m[a + 1:b] = True
    return m


def segments(mask: np.ndarray, min_len: int) -> list:
    """Cac doan True lien tuc [a, b) dai >= min_len."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return [(int(a), int(b)) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a >= min_len]


def one_hand_mask(grasp_a: np.ndarray, interact_b: np.ndarray, fps: float) -> tuple[np.ndarray, list]:
    """Khung 1 tay cua tay A va cac khoang [a, b)."""
    m = fill_gaps(grasp_a & ~interact_b, int(round(GAP_S * fps)), block=interact_b)
    return m, segments(m, int(np.ceil(MIN_S * fps)))


# ------------------------------------------------------------------ moi chuoi
def object_com(T: np.ndarray, meta: dict, obj: dict) -> np.ndarray:
    """Khoi tam (the gioi) theo khung, vat dac deu, gop theo the tich cac phan."""
    M = B.meshes()
    ks = [meta["parts"][k]["mesh_key"] for k in obj["parts"]]
    vol = np.array([M[k]["volume"] for k in ks])
    fr = vol / vol.sum()
    return sum(f * (np.einsum("nij,j->ni", T[:, k, :3, :3], M[mk]["com"]) + T[:, k, :3, 3])
               for f, k, mk in zip(fr, obj["parts"], ks))


def ident_of(ds: str, meta: dict, obj: dict) -> str:
    return f"arctic/{obj['name']}" if ds == "arctic" else meta["parts"][obj["parts"][0]]["mesh_key"]


def process(args):
    ds, f = args
    try:
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        if "hand_dist" not in z.files:
            raise KeyError("thieu hand_dist: chay lai export_tws.py tren server")
        n, fps = meta["frames"], float(meta["fps"])
        T = z["part_T"].astype(np.float64)
        sp, hd = z["splats"], z["hand_dist"].astype(np.float32)
        Wt = z["wrist_T"].astype(np.float64)
        ext = z["ext_contact"] if "ext_contact" in z.files else np.zeros(T.shape[:2], bool)
        low = B.lowest(T, meta)
        c4 = W.conf_at(4.0) * (1 - 1e-5)
        rows, pat = [], {}
        for oi, obj in enumerate(meta["objects"]):
            P = obj["parts"]
            dist = hd[:, :, P].min(2)                                       # (n, 2)
            a167 = np.stack([contact_grasp(sp, P, n, s, W.FIRM) for s in (0, 1)], 1)
            a4 = np.stack([contact_grasp(sp, P, n, s, c4) for s in (0, 1)], 1)
            near = dist <= NEAR_M
            coup = np.stack([coupled(T[:, obj["base"]], Wt[:, s], fps) for s in (0, 1)], 1)
            low_o = low[:, P].min(1)
            com = object_com(T, meta, obj)
            sup, _ = B.rest_support(low_o, (a167 | (near & coup)).any(1), com, fps)
            lifted_free = (low_o > sup + W.LIFT_M) & ~ext[:, P].any(1)
            supp = np.stack([lifted_free & near[:, s] & ~near[:, 1 - s] for s in (0, 1)], 1)
            grasp = a167 | (near & coup) | supp
            inter = a4 | (dist <= FAR_M) | (coup & (dist <= COUP_NEAR_M))
            ctx = dist < CTX_M                                              # ma tran dong thuan: tay o gan vat
            code = (a167 * BITS["a167"] + a4 * BITS["a4"] + near * BITS["near"] + coup * BITS["coup"]
                    + supp * BITS["supp"])[ctx]
            for c, k in zip(*np.unique(code, return_counts=True)):
                pat[int(c)] = pat.get(int(c), 0) + int(k)
            for s in (0, 1):
                m, segs = one_hand_mask(grasp[:, s], inter[:, 1 - s], fps)
                for a, b in segs:
                    g = slice(a, b)
                    Tb = T[g, obj["base"]]
                    mv_cm = float(np.linalg.norm(Tb[:, :3, 3] - Tb[0, :3, 3], axis=1).max() * 100)
                    rot = float(np.rad2deg(Rotation.from_matrix(np.einsum("ji,njk->nik", Tb[0, :3, :3],
                                                                           Tb[:, :3, :3])).magnitude().max()))
                    gs = grasp[g, s]
                    rows.append(dict(
                        dataset=ds, key=meta["key"], obj=oi, object=ident_of(ds, meta, obj), name=obj["name"],
                        role=obj.get("role", ""), task=meta["task"], hand=SIDES[s], start=a, end=b,
                        duration_s=round((b - a) / fps, 3), n=b - a, n_grasp=int(gs.sum()),
                        n_a167=int(a167[g, s].sum()), n_a4=int(a4[g, s].sum()),
                        n_meshless=int((gs & ~a4[g, s]).sum()),
                        n_near_coup=int((near[g, s] & coup[g, s] & ~a167[g, s]).sum()),
                        n_supp_only=int((supp[g, s] & ~a167[g, s] & ~(near[g, s] & coup[g, s])).sum()),
                        n_lifted_free=int(lifted_free[g].sum()), move_cm=round(mv_cm, 1), rot_deg=round(rot, 1),
                        moved=bool(mv_cm >= 2 or rot >= 10), other_min_mm=round(float(dist[g, 1 - s].min()) * 1000, 1)))
        return [ds, Path(f).stem], rows, pat, None
    except Exception as e:  # noqa: BLE001
        return [ds, Path(f).stem], [], {}, f"{ds}/{Path(f).stem}: {type(e).__name__}: {e}"


# ------------------------------------------------------------------ so voi ban cu
def compare_old(ev: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """Moi khoang (moi / cu): ti le khung duoc ban kia phu, theo (dataset, key, object, hand)."""
    def cover(src, ref):
        g = {k: v for k, v in ref.groupby(["dataset", "key", "object", "hand"])}
        out = []
        for r in src.itertuples(index=False):
            m = np.zeros(r.end - r.start, bool)
            for q in g.get((r.dataset, r.key, r.object, r.hand), ref.iloc[:0]).itertuples(index=False):
                lo, hi = max(r.start, q.start), min(r.end, q.end)
                if hi > lo:
                    m[lo - r.start:hi - r.start] = True
            out.append(m.mean() if len(m) else 0.0)
        return np.array(out)
    a = ev.assign(src="moi", cover=cover(ev, old))
    b = old.assign(src="cu", cover=cover(old, ev))
    cols = ["src", "dataset", "key", "object", "hand", "start", "end", "cover"]
    return pd.concat([a[cols], b[cols]], ignore_index=True)


def _jsonable(o):
    return o.item() if hasattr(o, "item") else str(o)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--datasets", nargs="+", default=["taco", "arctic", "hot3d"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fresh", action="store_true", help="bo checkpoint, chay lai tu dau")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_limit" if args.limit else ""
    jobs = [(ds, f) for ds in args.datasets for f in sorted((B.DATA / ds).glob("*.npz"))[: args.limit or None]]
    part = OUT / f"events{tag}.partial.jsonl"
    cfg = dict(datasets=args.datasets, limit=args.limit, near=NEAR_M, far=FAR_M, move=[MOVE_V, MOVE_W],
               rel=[REL_FRAC, REL_V0, REL_W0], gap=GAP_S, min=MIN_S)
    rows, pats, errs, done = [], {}, [], set()
    if part.exists() and not args.fresh:
        lines = [json.loads(x) for x in part.read_text(encoding="utf8").splitlines() if x.strip()]
        if lines and lines[0].get("_config") == cfg:
            for x in lines[1:]:
                done.add(tuple(x["job"]))
                rows += x["rows"]
                for c, k in x["pat"].items():
                    pats.setdefault(x["job"][0], {}).setdefault(int(c), 0)
                    pats[x["job"][0]][int(c)] += k
                if x["err"]:
                    errs.append(x["err"])
            print(f"tiep tuc tu checkpoint: {len(done)} chuoi da xong", flush=True)
    if not done:
        part.write_text(json.dumps({"_config": cfg}) + "\n", encoding="utf8")
    todo = [(ds, f) for ds, f in jobs if (ds, f.stem) not in done]
    print(f"{len(jobs)} chuoi, con {len(todo)}", flush=True)
    t0 = time.time()
    with open(part, "a", encoding="utf8") as fp, Pool(args.workers) as pool:
        for i, (job, r, pat, err) in enumerate(pool.imap_unordered(process, todo, chunksize=2)):
            rows += r
            for c, k in pat.items():
                pats.setdefault(job[0], {}).setdefault(c, 0)
                pats[job[0]][c] += k
            if err:
                errs.append(err)
            fp.write(json.dumps(dict(job=job, rows=r, pat=pat, err=err), default=_jsonable) + "\n")
            fp.flush()
            os.fsync(fp.fileno())
            if (i + 1) % 200 == 0 or i + 1 == len(todo):
                print(f"  {i + 1}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
    ev = pd.DataFrame(rows)
    ev.to_csv(OUT / f"events{tag}.csv", index=False)
    agr = pd.DataFrame([dict(dataset=ds, code=c, frames=k, **{b: bool(c & v) for b, v in BITS.items()})
                        for ds, d in pats.items() for c, k in d.items()]).sort_values(["dataset", "frames"],
                                                                                      ascending=[True, False])
    agr.to_csv(OUT / f"agreement{tag}.csv", index=False)
    old = pd.read_csv(B.DATA / "one_hand_events.csv")
    old = old[old["dataset"].isin(args.datasets) & old["key"].isin(set(ev["key"]) if len(ev) else set())]
    cmp_ = compare_old(ev, old) if len(ev) else pd.DataFrame()
    cmp_.to_csv(OUT / f"compare_old{tag}.csv", index=False)
    part.unlink(missing_ok=True)
    print(f"XONG {len(ev)} khoang, loi {len(errs)}", *errs[:5], sep="\n", flush=True)
