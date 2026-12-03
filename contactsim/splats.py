"""Diem cham MuJoCo -> Gaussian tren be mat mesh vat (vung cham thay vi diem).

Moi nhom (khung t, tay, khau, phan vat) ma MuJoCo bao co tiep xuc -> 1 Gaussian:
  c_sim  = trung binh co trong so conf cac diem cham MuJoCo, chieu len be mat that (mau be mat cung huong phap
           tuyen, tranh roi sang mat kia cua vat mong nhu luoi dao);
  c      = tinh lai tren be mat that: cac dinh MANO cua chinh khau do co khoang cach co dau < margin (cham / lun)
           chieu xuong mesh vat, trung binh co trong so. Bao loi khau va khoi CoACD chi la hinh xap xi, khi GT lun
           sau (> 1 cm) phap tuyen EPA cua MuJoCo co the bi lat; neu khau khong co dinh nao cham thi c = c_sim;
  sigma  = sqrt(spread^2 + (a/2)^2), spread = do trai cua cac diem chieu, a = sqrt(R_khau * do lun) (ban kinh
           vung cham Hertz hinh hoc: dau ngon mem lun xuong thanh mot vung); kep [3, 10] mm (long ban tay 20 mm);
  conf   = 1 neu lun, exp(-(khe/2mm)^2) neu con khe (GT co sai so ~mm, khe 4 mm ~ 0);
  pen    = do lun lon nhat cua dinh MANO (pen_sim = do lun EPA giua cac khoi loi, thuong lon hon);
  f      = K_SOFT * pen (N): luc ao kieu lo xo, CHI la proxy o giai doan kinematic (chua co khoi luong).
Dung cu - vat dich (TACO): Gaussian tren ca hai vat, kenh "object".
Truong tren dinh mesh hien thi: sum_i w_i exp(-|x-c_i|^2 / 2 sigma_i^2), chi dinh co phap tuyen cung phia (n.n_i > GATE)
(khoang cach Euclid + loc phap tuyen, xap xi geodesic).
"""
from __future__ import annotations

import numpy as np

from .assets import Asset
from .datasets import Seq
from .hands import JOINT_PART, PARTS, SIDES

SIGMA_MIN, SIGMA_MAX, SIGMA_MAX_PALM = 0.003, 0.010, 0.020
R_FINGER, R_PALM = 0.008, 0.030
TAU_GAP, K_SOFT, PEN_CLIP, GATE = 0.002, 1000.0, 0.010, 0.1
CHANNELS = ["all", "left", "right"] + PARTS + ["object"]
SPLAT_DTYPE = np.dtype([("t", "i4"), ("side", "i1"), ("seg", "i1"), ("finger", "i1"), ("part", "i1"),
                        ("c", "f4", 3), ("n", "f4", 3), ("sigma", "f4"), ("conf", "f4"), ("pen", "f4"),
                        ("f", "f4"), ("npts", "i2"), ("c_sim", "f4", 3), ("pen_sim", "f4"), ("nverts", "i2")])
TOUCH_M = 0.004                    # dinh MANO cach be mat < 4 mm = dang cham (bang margin tay trong sim)
OBJ_FINGER = len(PARTS)            # finger = 6 -> tiep xuc vat-vat


def conf_of(dist: np.ndarray) -> np.ndarray:
    return np.where(dist <= 0, 1.0, np.exp(-(np.maximum(dist, 0) / TAU_GAP) ** 2))


def _group(keys: list[np.ndarray]):
    order = np.lexsort(keys[::-1])
    k = np.stack([a[order] for a in keys], 1)
    starts = np.flatnonzero(np.r_[True, (k[1:] != k[:-1]).any(1)])
    return order, starts


def project_oriented(a: Asset, p: np.ndarray, n: np.ndarray, k: int = 8):
    """Diem be mat gan nhat co phap tuyen cung huong n (fallback: gan nhat)."""
    d, i = a.surf_tree.query(p, k=k)
    ok = np.einsum("gkj,gj->gk", a.surf_n[i], n) > 0
    pick = np.where(ok.any(1), np.argmax(ok, 1), 0)          # query tra theo khoang cach tang dan
    j = i[np.arange(len(p)), pick]
    return a.surf_p[j], a.surf_n[j]


def make_splats(c: np.ndarray, seq: Seq, assets: dict[str, Asset], seg_finger: np.ndarray = JOINT_PART) -> np.ndarray:
    """seg_finger: khau -> ngon (MANO: JOINT_PART; robot: Scene.seg_finger). Tay robot khong co luoi MANO nen giu
    tam / do lun cua sim (hinh va cham robot chinh la hinh that cua robot)."""
    out = []
    P = np.stack([p.T for p in seq.parts], 1)                 # (N, parts, 4, 4)
    for kind in ("hand", "object"):
        sel = c[c["side"] >= 0] if kind == "hand" else c[c["side"] < 0]
        if not len(sel):
            continue
        if kind == "object":                                  # nhan doi: moi phia mot Gaussian
            b = sel.copy()
            b["part"], b["part2"], b["n"] = sel["part2"], sel["part"], -sel["n"]
            sel = np.concatenate([sel, b])
        order, st = _group([sel["t"], sel["side"], sel["seg"], sel["part"]])
        s = sel[order]
        w = conf_of(s["dist"]) + 1e-6
        sw = np.add.reduceat(w, st)
        gid = np.repeat(np.arange(len(st)), np.diff(np.r_[st, len(s)]))
        cen = np.add.reduceat(s["p"] * w[:, None], st) / sw[:, None]
        nrm = np.add.reduceat(s["n"] * w[:, None], st)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        spread = np.sqrt(np.add.reduceat(w * ((s["p"] - cen[gid]) ** 2).sum(1), st) / sw)
        g = np.zeros(len(st), SPLAT_DTYPE)
        for f in ("t", "side", "seg", "part"):
            g[f] = s[f][st]
        g["finger"] = np.where(g["seg"] >= 0, seg_finger[np.maximum(g["seg"], 0)], OBJ_FINGER)
        g["conf"] = np.maximum.reduceat(w, st)
        g["pen_sim"] = np.maximum(0.0, -np.minimum.reduceat(s["dist"], st))
        g["npts"] = np.diff(np.r_[st, len(s)])
        T = P[g["t"], g["part"]]
        R = T[:, :3, :3]
        cl = np.einsum("gji,gj->gi", R, cen - T[:, :3, 3])     # R^T (c - t)
        nl = np.einsum("gji,gj->gi", R, nrm)
        for k, p in enumerate(seq.parts):
            m = g["part"] == k
            if m.any():
                g["c_sim"][m], g["n"][m] = project_oriented(assets[p.mesh_key], cl[m], nl[m])
        g["c"], g["pen"] = g["c_sim"], np.minimum(g["pen_sim"], PEN_CLIP)
        if kind == "hand" and seq.hands:
            spread = refine_on_mesh(g, spread, seq, assets, P)
        palm = g["finger"] == PARTS.index("palm")
        a = np.sqrt(np.where(palm, R_PALM, R_FINGER) * np.maximum(g["pen"], 5e-4)) if kind == "hand" else 0.0
        g["sigma"] = np.clip(np.sqrt(spread ** 2 + (a / 2) ** 2), SIGMA_MIN, np.where(palm, SIGMA_MAX_PALM, SIGMA_MAX))
        g["f"] = K_SOFT * g["pen"]
        out.append(g)
    return np.concatenate(out) if out else np.zeros(0, SPLAT_DTYPE)


def refine_on_mesh(g: np.ndarray, spread: np.ndarray, seq: Seq, assets: dict[str, Asset], P: np.ndarray, k_sign=8):
    """Tinh lai c, n, pen, nverts cua Gaussian tay tu dinh MANO cua khau dang cham be mat that; tra ve spread moi.
    Khoang cach co dau: diem mau gan nhat, dau tu tong hinh chieu len k_sign phap tuyen lan can; lun sau hon nua be
    day mong nhat cua vat coi la ben ngoai (dau sai o vat mong / mesh khong kin)."""
    spread = spread.copy()
    segv = {(s, j): np.flatnonzero(seq.hands[side].seg == j) for s, side in enumerate(SIDES) for j in range(16)}
    for k, p in enumerate(seq.parts):
        ids = np.flatnonzero(g["part"] == k)
        if not len(ids):
            continue
        a = assets[p.mesh_key]
        pts = [seq.hands[SIDES[g["side"][i]]].verts[g["t"][i], segv[(g["side"][i], g["seg"][i])]] for i in ids]
        gid = np.repeat(ids, [len(x) for x in pts])
        pts = np.concatenate(pts).astype(np.float64)
        T = P[g["t"][gid], k]
        q = np.einsum("gji,gj->gi", T[:, :3, :3], pts - T[:, :3, 3])
        d, ii = a.surf_tree.query(q, k=k_sign)
        proj = np.einsum("gkj,gkj->g", q[:, None] - a.surf_p[ii], a.surf_n[ii])
        sd = np.where(proj >= 0, d[:, 0], -d[:, 0])
        sd = np.where(sd < -0.5 * min(a.meta["extents_m"]), -sd, sd)
        ok = (sd < TOUCH_M) & (sd > -PEN_CLIP)
        w = np.where(ok, conf_of(sd), 0.0)
        ps, ns = a.surf_p[ii[:, 0]], a.surf_n[ii[:, 0]]
        sw = np.bincount(gid, w, len(g))
        cen = np.stack([np.bincount(gid, w * ps[:, j], len(g)) for j in range(3)], 1) / np.maximum(sw, 1e-12)[:, None]
        nrm = np.stack([np.bincount(gid, w * ns[:, j], len(g)) for j in range(3)], 1)
        var = np.bincount(gid, w * ((ps - cen[gid]) ** 2).sum(1), len(g)) / np.maximum(sw, 1e-12)
        pen = np.zeros(len(g))
        np.maximum.at(pen, gid, np.where(ok, -sd, 0.0))
        nv = np.bincount(gid, ok, len(g))
        r = ids[sw[ids] >= 0.5]                    # it nhat ~1 dinh cham chac
        nr = nrm[r] / (np.linalg.norm(nrm[r], axis=1, keepdims=True) + 1e-12)
        g["c"][r], g["n"][r] = project_oriented(a, cen[r], nr)    # trung binh tren mat cong nam lot vao trong
        g["pen"][r] = np.minimum(np.maximum(pen[r], 0.0), PEN_CLIP)
        g["nverts"][r] = nv[r]
        spread[r] = np.sqrt(var[r])
    return spread


def field(a: Asset, sp: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Truong Gaussian tren dinh mesh hien thi cua vat a, tu cac splat sp (cung mot phan) voi trong so w."""
    V, Nv = a.disp_v, a.disp_n
    out = np.zeros(len(V), np.float64)
    if not len(sp):
        return out
    idx = a.disp_tree.query_ball_point(sp["c"], 3 * sp["sigma"])
    for ii, c, n, s, wi in zip(idx, sp["c"], sp["n"], sp["sigma"], w):
        if not ii or wi <= 0:
            continue
        ii = np.asarray(ii)
        g = np.exp(-((V[ii] - c) ** 2).sum(1) / (2 * s * s)) * wi
        out[ii] += g * (Nv[ii] @ n > GATE)
    return out


def channel_mask(sp: np.ndarray, ch: str) -> np.ndarray:
    if ch == "all":
        return sp["side"] >= 0
    if ch in ("left", "right"):
        return sp["side"] == ("left", "right").index(ch)
    return sp["finger"] == (PARTS + ["object"]).index(ch)


def accumulate(sp: np.ndarray, seq: Seq, assets: dict[str, Asset], weight: str = "conf") -> dict[int, np.ndarray]:
    """Ban do cong don theo thoi gian (trung binh tren so khung) cho moi phan vat: (kenh, dinh)."""
    res = {}
    for k, p in enumerate(seq.parts):
        a = assets[p.mesh_key]
        s = sp[sp["part"] == k]
        res[k] = np.stack([field(a, s[channel_mask(s, ch)], s[channel_mask(s, ch)][weight]) / seq.n
                           for ch in CHANNELS]).astype(np.float32)
    return res
