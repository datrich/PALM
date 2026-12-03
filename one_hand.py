"""Loc vat cam duoc bang MOT tay tu diem cham hinh hoc (geo.npz) cua cac task da chay (TACO, ARCTIC, HOT3D), phan loai.

Moi khung, moi tay, moi vat (ARCTIC: gop top + bottom thanh mot vat):
  cham = co Gaussian hinh hoc chac (conf >= 0.5) cua tay do tren vat;
  cam  = >= 2 phan tay (5 ngon + long ban tay) cung cham, trong do co ngon cai hoac long ban tay.
Khoang 1 tay: tay A cam vat va tay B KHONG cham vat do; lap lo hong <= GAP_S, dai >= MIN_S. Moi khoang ghi them:
  kieu cam (power / precision / khac, theo ti le khung tung phan tay cham), vat duoc di chuyen (>= 2 cm hoac 10 do:
  thao tac) hay chi giu yen, tay kia luc do cam vat khac (task 2 tay, vd co bat: mot tay cam ban chai, tay kia cam bat)
  hay ranh.
Theo vat (gop moi chuoi): so chuoi xuat hien, duoc cam >= MIN_S, co khoang 1 tay, phai cam bang 2 tay (hai tay cung cam
lien tuc >= MIN_S) -> lop:
  "1 tay"     : >= 50% chuoi duoc cam co khoang 1 tay va < 30% chuoi phai cam 2 tay;
  "2 tay"     : >= 50% chuoi duoc cam phai cam 2 tay va < 30% chuoi co khoang 1 tay;
  "ca hai"    : vat duoc cam con lai;   "khong cam": khong chuoi nao cam du lau.
V2D bo qua: chinh la chuyen dong TACO tren tay robot.

    python one_hand.py --workers 10   # -> ~/taskgrasp_ws/reports/one_hand/{events,objects,seq_objects}.csv, summary.json,
                                      #    vat_mot_tay.md (bang theo loai vat)
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from contactsim.datasets import ROOT  # noqa: E402
from contactsim.hands import PARTS, SIDES  # noqa: E402

CONTACTS, OUT = ROOT / "contacts", ROOT / "reports/one_hand"
DATASETS = ("taco", "arctic", "hot3d")
FIRM, MIN_S, GAP_S = 0.5, 1.0, 0.2
MOVE_M, MOVE_DEG = 0.02, 10.0
ONE_MIN, BOTH_MAX = 0.5, 0.3


def intervals(flag: np.ndarray, fps: float, min_s: float = MIN_S) -> list[tuple[int, int]]:
    """Khoang True lien tuc (lap lo hong <= GAP_S), dai >= min_s -> [(a, b))."""
    f = flag.copy()
    idx = np.flatnonzero(f)
    gap = int(round(GAP_S * fps))
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= gap + 1:
            f[a:b] = True
    d = np.diff(np.r_[0, f.astype(np.int8), 0])
    return [(a, b) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a >= min_s * fps]


def grasp_kind(frac: np.ndarray) -> str:
    """frac: ti le khung moi phan tay (thumb..pinky, palm) cham trong khoang."""
    if frac[5] >= 0.3 or (frac[0] >= 0.5 and (frac[1:5] >= 0.5).sum() >= 3):
        return "power"
    if frac[0] >= 0.5 and (frac[1] >= 0.5 or frac[2] >= 0.5):
        return "precision"
    return "khac"


def objects_of(ds: str, meta: dict) -> list[dict]:
    if ds == "arctic":
        nm = Path(meta["name"]).name.split("_")[0]
        return [dict(key=f"arctic/{nm}", name=nm, role="", parts=[0, 1])]
    if ds == "taco":
        verb, tool, target = meta["name"].split("/")[0].strip("()").split(", ")
        cat = {"tool": tool, "target": target}
        return [dict(key=p["mesh_key"], name=f"{cat[p['name']]} ({p['mesh_key'].split('/')[1]})", role=p["name"],
                     parts=[k], verb=verb) for k, p in enumerate(meta["parts"])]
    return [dict(key=p["mesh_key"], name=p["name"], role="", parts=[k]) for k, p in enumerate(meta["parts"])]


def seq_stats(args):
    ds, key = args
    d = CONTACTS / ds / key
    try:
        meta = json.load(open(d / "meta.json"))
        sp = np.load(d / "geo.npz")["splats"]
        PT = np.load(d / "contacts.npz")["part_T"].astype(np.float64)
        N, fps = meta["frames"], float(meta["fps"])
        objs = objects_of(ds, meta)
        p2o = np.zeros(len(meta["parts"]), int)
        for o, ob in enumerate(objs):
            p2o[ob["parts"]] = o
        hs = sp[(sp["side"] >= 0) & (sp["conf"] >= FIRM)]
        F = np.zeros((N, 2, len(objs), 6), bool)
        F[hs["t"], hs["side"], p2o[hs["part"]], hs["finger"]] = True
        touch = F.any(-1)
        grasp = (F.sum(-1) >= 2) & (F[..., 0] | F[..., 5])                 # (N, 2, O)
        busy = np.zeros(N, bool)
        for a, b in intervals(grasp[:, 0].any(1) & grasp[:, 1].any(1), fps):
            busy[a:b] = True
        events, rows = [], []
        for o, ob in enumerate(objs):
            T = PT[:, ob["parts"][0]]
            both = intervals(grasp[:, 0, o] & grasp[:, 1, o], fps)
            n_one = 0
            for s, side in enumerate(SIDES):
                for a, b in intervals(grasp[:, s, o] & ~touch[:, 1 - s, o], fps):
                    n_one += 1
                    frac = F[a:b, s, o].mean(0)
                    rot = np.degrees(np.linalg.norm(Rotation.from_matrix(
                        T[a, :3, :3].T @ T[a:b, :3, :3]).as_rotvec(), axis=1)).max()
                    move = np.linalg.norm(T[a:b, :3, 3] - T[a, :3, 3], axis=1).max()
                    other = [objs[o2]["name"] for o2 in range(len(objs))
                             if o2 != o and grasp[a:b, 1 - s, o2].mean() >= 0.5]
                    events.append(dict(dataset=ds, seq=meta["name"], key=key, object=ob["key"], name=ob["name"],
                                       role=ob["role"], verb=ob.get("verb", ""), hand=side, start=int(a), end=int(b),
                                       duration_s=round((b - a) / fps, 2), grasp=grasp_kind(frac),
                                       moved=bool(move >= MOVE_M or rot >= MOVE_DEG), move_cm=round(move * 100, 1),
                                       rot_deg=round(float(rot), 1), other_hand="cam vat khac" if other else "ranh",
                                       other_object=", ".join(other), task_2_tay=bool(busy[a:b].mean() >= 0.5),
                                       **{f"frac_{p}": round(float(x), 2) for p, x in zip(PARTS, frac)}))
            held = grasp[:, :, o].any(1)
            rows.append(dict(dataset=ds, seq=meta["name"], object=ob["key"], name=ob["name"], role=ob["role"],
                             grasped=bool(len(intervals(held, fps)) > 0), one_hand=n_one > 0, both_hands=len(both) > 0,
                             held_s=round(held.sum() / fps, 2), both_s=round(sum(b - a for a, b in both) / fps, 2)))
        return dict(events=events, rows=rows)
    except Exception as e:  # noqa: BLE001
        return dict(events=[], rows=[], error=f"{ds}/{key}: {type(e).__name__}: {e}")


def classify(rows: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (ds, obj), g in rows.groupby(["dataset", "object"]):
        e = ev[(ev["dataset"] == ds) & (ev["object"] == obj)] if len(ev) else ev
        ng = int(g["grasped"].sum())
        one = g["one_hand"].sum() / max(ng, 1)
        both = g["both_hands"].sum() / max(ng, 1)
        cls = ("khong cam" if ng == 0 else "1 tay" if one >= ONE_MIN and both < BOTH_MAX else
               "2 tay" if both >= ONE_MIN and one < BOTH_MAX else "ca hai")
        hands = Counter(e["hand"]) if len(e) else Counter()
        kinds = Counter(e["grasp"]) if len(e) else Counter()
        out.append(dict(dataset=ds, object=obj, name=Counter(g["name"]).most_common(1)[0][0],
                        role=Counter(g["role"]).most_common(1)[0][0], lop=cls, n_seq=len(g), n_cam=ng,
                        n_1tay=int(g["one_hand"].sum()), n_2tay=int(g["both_hands"].sum()), ti_le_1tay=round(one, 2),
                        ti_le_2tay=round(both, 2), n_khoang=len(e), trai=hands.get("left", 0),
                        phai=hands.get("right", 0), power=kinds.get("power", 0), precision=kinds.get("precision", 0),
                        khac=kinds.get("khac", 0),
                        thao_tac=round(float(e["moved"].mean()), 2) if len(e) else None,
                        tay_kia_cam_vat_khac=round(float((e["other_hand"] == "cam vat khac").mean()), 2) if len(e) else None,
                        trong_task_2_tay=round(float(e["task_2_tay"].mean()), 2) if len(e) else None,
                        khoang_s_p50=round(float(e["duration_s"].median()), 2) if len(e) else None))
    return pd.DataFrame(out).sort_values(["dataset", "lop", "n_1tay"], ascending=[True, True, False])


def report(obj: pd.DataFrame, ev: pd.DataFrame) -> str:
    """Bang markdown: so vat moi lop theo dataset, va bang theo loai vat (TACO gop cac mesh cung loai)."""
    L = ["# Vật cầm được bằng một tay\n",
         f"Sinh bởi `one_hand.py` từ điểm chạm hình học (`geo.npz`). Cầm = ≥ 2 phần tay chạm chắc (conf ≥ {FIRM}) trong "
         f"đó có ngón cái hoặc lòng bàn tay. Khoảng một tay = một tay cầm, tay kia không chạm vật, liên tục ≥ {MIN_S:g} s "
         f"(lấp lỗ ≤ {GAP_S:g} s). Lớp theo tỉ lệ chuỗi được cầm: **1 tay** nếu ≥ {ONE_MIN:.0%} chuỗi có khoảng một tay và "
         f"< {BOTH_MAX:.0%} chuỗi phải cầm hai tay; **2 tay** ngược lại; **cả hai** còn lại; **không cầm** nếu chưa chuỗi "
         "nào cầm đủ lâu. V2D bỏ qua (là chuyển động TACO trên tay robot).\n"]
    L.append("| Dataset | Vật | 1 tay | cả hai | 2 tay | không cầm | Khoảng một tay | trong task 2 tay, tay kia cầm vật khác |")
    L.append("|---|---|---|---|---|---|---|---|")
    for ds, g in obj.groupby("dataset"):
        c = g["lop"].value_counts()
        e = ev[ev["dataset"] == ds]
        busy = int(((e["other_hand"] == "cam vat khac") & e["task_2_tay"]).sum())
        L.append(f"| {ds} | {len(g)} | {c.get('1 tay', 0)} | {c.get('ca hai', 0)} | {c.get('2 tay', 0)} | "
                 f"{c.get('khong cam', 0)} | {len(e)} | {busy} ({busy / max(len(e), 1):.0%}) |")
    for ds, g in obj.groupby("dataset"):
        e = ev[ev["dataset"] == ds].copy()
        g = g.copy()
        g["loai"] = g["name"].str.replace(r" \(\w+\)$", "", regex=True) if ds == "taco" else g["name"]
        e["loai"] = e["name"].str.replace(r" \(\w+\)$", "", regex=True) if ds == "taco" else e["name"]
        L.append(f"\n## {ds.upper()}\n")
        L.append("| Loại vật | Vai trò | Số mesh | 1 tay / cả hai / 2 tay / không cầm | Chuỗi có khoảng 1 tay | Khoảng | "
                 "Tay phải | Power / precision | Vật được di chuyển | Tay kia cầm vật khác |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for (loai, role), h in g.groupby(["loai", "role"], dropna=False):
            x = e[(e["loai"] == loai) & ((e["role"] == role) if ds == "taco" else True)]
            c = h["lop"].value_counts()
            n = max(len(x), 1)
            L.append(f"| {loai} | {role if isinstance(role, str) else ''} | {len(h)} | "
                     f"{c.get('1 tay', 0)} / {c.get('ca hai', 0)} / {c.get('2 tay', 0)} / {c.get('khong cam', 0)} | "
                     f"{int(h['n_1tay'].sum())}/{int(h['n_cam'].sum())} | {len(x)} | {(x['hand'] == 'right').sum() / n:.0%} | "
                     f"{(x['grasp'] == 'power').sum() / n:.0%} / {(x['grasp'] == 'precision').sum() / n:.0%} | "
                     f"{x['moved'].mean() if len(x) else 0:.0%} | {(x['other_hand'] == 'cam vat khac').sum() / n:.0%} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    args = ap.parse_args()
    jobs = [(ds, p.name) for ds in args.datasets if (CONTACTS / ds).exists()
            for p in sorted((CONTACTS / ds).iterdir()) if (p / "geo.npz").exists() and (p / "meta.json").exists()]
    print(f"{len(jobs)} chuoi", flush=True)
    events, rows, errs = [], [], []
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(seq_stats, jobs, chunksize=8):
            events += r["events"]
            rows += r["rows"]
            if "error" in r:
                errs.append(r["error"])
    OUT.mkdir(parents=True, exist_ok=True)
    ev, rw = pd.DataFrame(events), pd.DataFrame(rows)
    obj = classify(rw, ev)
    ev.to_csv(OUT / "events.csv", index=False)
    rw.to_csv(OUT / "seq_objects.csv", index=False)
    obj.to_csv(OUT / "objects.csv", index=False)
    summ = dict(params=dict(firm_conf=FIRM, min_s=MIN_S, gap_s=GAP_S, move_m=MOVE_M, move_deg=MOVE_DEG,
                            one_min=ONE_MIN, both_max=BOTH_MAX),
                errors=errs, n_seq=len(jobs), n_events=len(ev),
                by_dataset={ds: dict(objects=obj[obj["dataset"] == ds]["lop"].value_counts().to_dict(),
                                     events=int((ev["dataset"] == ds).sum()) if len(ev) else 0,
                                     events_task_2_tay=int(ev[(ev["dataset"] == ds)]["task_2_tay"].sum()) if len(ev) else 0)
                            for ds in args.datasets})
    json.dump(summ, open(OUT / "summary.json", "w"), indent=1, ensure_ascii=False)
    (OUT / "vat_mot_tay.md").write_text(report(obj, ev), encoding="utf-8")
    print(json.dumps(summ["by_dataset"], ensure_ascii=False), "| loi:", len(errs), flush=True)
