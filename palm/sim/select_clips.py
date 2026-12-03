"""Chon cac doan (clip) de kiem chung pose 6DoF trong sim, tu cac don vi "giu" cua trang review.

Nguon (chi doc):
  recordings/task_grasp_data/tws/review_tasks/decisions.csv   quyet dinh giu/bo cua nguoi dung
  recordings/task_grasp_data/tws/one_hand_v2/events.csv       khoang cam 1 tay (khung GT: start, end)
Moi don vi giu (HOT3D: <chuoi>__<chi so vat>; ARCTIC: <task>) -> 1 doan quanh khoang cam co vat di chuyen nhieu nhat:
  khung [start - PRE, end + POST], toi da MAX_LEN khung. PRE khung dau: vat dung yen, chua bi che (kiem lai o export).
Tap dev = toi da DEV_PER_OBJ doan moi vat (HOT3D) + moi doan ARCTIC; tap full = tat ca.
Dung: python -m palm.sim.select_clips  ->  recordings/task_grasp_data/palm_sim/clips_{full,dev}.json
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
TWS = REPO / "recordings" / "task_grasp_data" / "tws"
OUT = Path(os.environ.get("PALM_DATA", REPO / "data")) / "palm_sim"
PRE, POST, MAX_LEN, MIN_DUR = 30, 15, 240, 0.5
DEV_PER_OBJ, SEED = 3, 0


def kept() -> pd.DataFrame:
    d = pd.read_csv(TWS / "review_tasks" / "decisions.csv")
    return d[(d.decision == "giu") & d.dataset.isin(["hot3d", "arctic"])]


def pick(ev: pd.DataFrame) -> pd.Series | None:
    """Khoang cam co vat di chuyen; uu tien co nhac len, roi chuyen dong lon (cm + do/10)."""
    ev = ev[(ev.moved == True) & (ev.duration_s >= MIN_DUR)]          # noqa: E712
    if ev.empty:
        return None
    score = (ev.n_lifted_free > 0) * 100 + ev.move_cm + ev.rot_deg / 10.0
    return ev.loc[score.idxmax()]


def main():
    ev_all = pd.read_csv(TWS / "one_hand_v2" / "events.csv")
    clips, skipped = [], []
    for r in kept().itertuples():
        if r.dataset == "hot3d":
            seq, oi = r.key.rsplit("__", 1)
            ev = ev_all[(ev_all.dataset == "hot3d") & (ev_all.key == seq) & (ev_all.obj == int(oi))]
        else:
            seq, oi = r.key, None
            ev = ev_all[(ev_all.dataset == "arctic") & (ev_all.key == seq)]
        e = pick(ev)
        if e is None:
            skipped.append(r.key)
            continue
        f0 = max(0, int(e.start) - PRE)
        f1 = min(int(e.end) + POST, f0 + MAX_LEN)
        clips.append(dict(clip=f"{r.dataset}__{r.key}", dataset=r.dataset, seq=seq, unit=r.key, obj_idx=int(e.obj),
                          obj_name=str(e["name"]), mesh_key=str(e.object), hand=str(e.hand), f0=f0, f1=f1,
                          grasp_start=int(e.start), grasp_end=int(e.end), move_cm=float(e.move_cm),
                          rot_deg=float(e.rot_deg), lifted=bool(e.n_lifted_free > 0)))
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    dev = []
    df = pd.DataFrame(clips)
    for mk, g in df.groupby("mesh_key", sort=True):
        idx = g.index.to_numpy()
        if g.dataset.iloc[0] == "hot3d" and len(idx) > DEV_PER_OBJ:
            idx = np.sort(rng.choice(idx, DEV_PER_OBJ, replace=False))
        dev += [clips[i] for i in idx]
    for name, lst in (("full", clips), ("dev", dev)):
        (OUT / f"clips_{name}.json").write_text(json.dumps(lst, indent=1, ensure_ascii=False), encoding="utf8")
    n_fr = lambda L: sum(c["f1"] - c["f0"] for c in L)                  # noqa: E731
    print(f"full: {len(clips)} doan, {n_fr(clips)} khung | dev: {len(dev)} doan, {n_fr(dev)} khung, "
          f"{df.mesh_key.nunique()} vat | bo qua (khong co khoang di chuyen): {len(skipped)}")
    print(df.groupby("dataset").size().to_dict(), "dev:", pd.DataFrame(dev).groupby("dataset").size().to_dict())


if __name__ == "__main__":
    main()
