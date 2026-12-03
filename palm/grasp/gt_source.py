"""Nguon GT cho phuong an D (docs/05 muc 3.4, 4.1): mot doan mot tay cua inputs_1tay/episodes.csv -> cac khung dang
cam, wrench nhiem vu tung khung, diem cham chac cua tay dang cam, be mat vat (he phan goc quanh khoi tam va he G).

Dung lai tws.build.object_state (wrench tung khung, da xu ly truc len theo meta["up"]) va quy uoc cua
tws.build.contacts_at; khung dang cam giong tws.inputs.episode (hand = 0 / 1): nhac khoi mat do, khong cham vat khac,
trong [t0, t_end), bo SG_WIN // 2 khung hai dau chuoi.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tws import build as B
from tws import inputs as I
from tws import wrench as W
from tws.contact_data import group_of

EP_CSV = I.SUBSET_OUT["1tay"] / "episodes.csv"
SPLIT_FILE = I.SUBSET_OUT["1tay"] / "splits_1tay.json"


def episodes() -> pd.DataFrame:
    ep = pd.read_csv(EP_CSV)
    if "error" in ep:
        ep = ep[ep["error"].isna()]
    ep = ep.copy()
    ep["group"] = [group_of(r) for _, r in ep.iterrows()]
    sp = json.loads(Path(SPLIT_FILE).read_text(encoding="utf8"))
    ep["fold"] = ep["group"].map(sp["fold"]).astype(int)
    for f, gs in sp["val"].items():                                 # mot vat co the nam trong val cua nhieu fold
        ep[f"val{f}"] = ep["group"].isin(set(gs)) & (ep["fold"] != int(f))
    return ep.reset_index(drop=True)


def part_mask(ep: pd.DataFrame, fold: int, part: str) -> pd.Series:
    """Giong tws.contact_data.select: test = vat thuoc fold; val = vat trong danh sach val cua fold; train = con lai."""
    if part == "test":
        return ep["fold"] == fold
    if part == "val":
        return ep[f"val{fold}"]
    if part == "train":
        return (ep["fold"] != fold) & ~ep[f"val{fold}"]
    if part == "nontest":                                       # train + val: chi dung cho phuong an KHONG hoc (D)
        return ep["fold"] != fold
    return pd.Series(True, index=ep.index)


class Sequence:
    """Mot chuoi (data/<ds>/<key>.npz) + cache object_state theo vat."""

    def __init__(self, ds: str, key: str):
        self.z = np.load(B.DATA / ds / f"{key}.npz")
        self.meta = json.loads(str(self.z["meta"]))
        self.sp = self.z["splats"]
        self._st: dict = {}

    def state(self, oi: int) -> dict:
        if oi not in self._st:
            self._st[oi] = B.object_state(self.z, self.meta, self.meta["objects"][oi], support="local")
        return self._st[oi]


def held_frames(st: dict, a: int, b: int) -> np.ndarray:
    use = np.zeros(len(st["T"]), bool)
    use[a:b] = st["lifted"][a:b] & st["free"][a:b]
    use[: W.SG_WIN // 2] = use[len(use) - W.SG_WIN // 2:] = False
    return np.flatnonzero(use)


def contacts(seq: Sequence, st: dict, obj: dict, t: int, hand: int, touch_mm: float = W.TOUCH_MM):
    """Nhu tws.build.contacts_at (khe <= touch_mm; mac dinh TOUCH_MM = 1.67 mm <=> conf >= FIRM) nhung chi tay `hand`,
    kem conf / pen / phan vat. conf = exp(-(khe / 2 mm)^2) con dung lam trong so khi phan bo luc (diem xa chiu it)."""
    sp, T = seq.sp, st["T"]
    cmin = W.FIRM if touch_mm == W.TOUCH_MM else W.conf_at(touch_mm) * (1 - 1e-5)
    sel = (sp["t"] == t) & np.isin(sp["part"], obj["parts"]) & (sp["conf"] >= cmin) & (sp["side"] == hand)
    c = sp[sel]
    if not len(c):
        z3 = np.zeros((0, 3))
        return dict(p=z3, n=z3, finger=np.zeros(0, int), conf=np.zeros(0), sigma=np.zeros(0), pen=np.zeros(0),
                    part=np.zeros(0, int))
    A, Rb = T[t, c["part"]], T[t, obj["base"], :3, :3]
    p = (np.einsum("nij,nj->ni", A[:, :3, :3], c["c"]) + A[:, :3, 3] - st["com"][t]) @ Rb
    nn = np.einsum("nij,nj->ni", A[:, :3, :3], c["n"]) @ Rb
    return dict(p=p, n=nn / np.linalg.norm(nn, axis=1, keepdims=True), finger=c["finger"].astype(int),
                conf=c["conf"].astype(np.float64), sigma=c["sigma"].astype(np.float64), pen=c["pen"].astype(np.float64),
                part=c["part"].astype(int))


def segment(seq: Sequence, row, touch_mm: float = W.TOUCH_MM) -> dict:
    """-> dict: frames (list cho physics.importance), L, surf_b (pts, nrm he phan goc quanh khoi tam), pts_G / nrm_G
    (thu tu = cac phan vat, 8192 diem / phan, trung chi so voi nhan y cua inputs_1tay), A (3,3) he vat -> G, meta."""
    oi, hand, a, b = int(row.obj), int(row.hand), int(row.t0), int(row.t_end)
    obj = seq.meta["objects"][oi]
    st = seq.state(oi)
    th = held_frames(st, a, b)
    L = float(st["L"])
    frames = []
    for t in th:
        c = contacts(seq, st, obj, int(t), hand, touch_mm)
        frames.append(dict(t=int(t), w=st["w"][t].astype(np.float64), **c))
    up = np.asarray(seq.meta["up"], np.float64)
    T = st["T"]
    XG = I.world_to_G(up, st["com"][a])
    TG = XG @ T[a, obj["parts"]]
    A = I.body_to_G(up, T[a, obj["base"], :3, :3])
    M = B.meshes()
    keys = [seq.meta["parts"][j]["mesh_key"] for j in obj["parts"]]
    PG = np.concatenate([M[k]["pts"].astype(np.float64) @ X[:3, :3].T + X[:3, 3] for k, X in zip(keys, TG)])
    NG = np.concatenate([M[k]["nrm"].astype(np.float64) @ X[:3, :3].T for k, X in zip(keys, TG)])
    return dict(frames=frames, L=L, A=A, pts_G=PG, nrm_G=NG, surf_b=(PG @ A, NG @ A), t_held=th, keys=keys,
                up=up.tolist(), fps=float(seq.meta["fps"]))
