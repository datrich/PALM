"""Mask DU DOAN (khong dung GT) cho pipeline pose vat model-free:
  - vat: palm.sim.target_id (Grounded-SAM 2 + chon vat tay cham, lan truyen SAM 2 video) -> <data>/<src>/<clip>.npz
  - tay: luoi MANO da khop (palm.sim.fit_mano, the gioi) + cang tay xap xi tu 21 khop du doan (cung hinh dang voi
    cang tay render, palm.sim.place_distractors.forearm) -> chieu vao tung camera, to tam giac, gian 3 px.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from palm.sim.place_distractors import ARM_RING, ARM_SEG, forearm


class ObjMasks:
    def __init__(self, data: Path, src: str, clip: str):
        z = np.load(data / src / f"{clip}.npz")
        shp = tuple(int(x) for x in z["shape"])
        self.m = np.unpackbits(z["masks"], axis=-1, count=shp[-1]).astype(bool).reshape(shp)

    def __call__(self, f, k):
        return self.m[f, k] if f < len(self.m) else np.zeros(self.m.shape[2:], bool)


class HandMasks:
    """spec = '<thu muc fit>:<bien the>' (vd fit_mano/rigd_v1/fit:pc)."""

    def __init__(self, data: Path, spec: str, clip: str, info: dict):
        d, var = spec.split(":")
        fit = np.load(data / d / f"{clip}__{var}.npz")
        obs = np.load(data / Path(d).parent / "obs" / f"{clip}.npz")
        z = np.load(data / "clips" / f"{clip}.npz")
        self.F = {0: z["faces_left"].astype(np.int64), 1: z["faces_right"].astype(np.int64)}
        self.idx = {int(f): i for i, f in enumerate(obs["frames"])}
        self.V, self.J = fit["V"], fit["J"]
        self.K = np.array(info["K"], float)
        self.Tcw = [np.linalg.inv(np.array(c["T_world_cam"], float)) for c in info["cams"]]
        self.W, self.H = int(info["W"]), int(info["H"])
        self.ker = np.ones((7, 7), np.uint8)

    def _proj(self, P, k):
        pc = P @ self.Tcw[k][:3, :3].T + self.Tcw[k][:3, 3]
        ok = pc[:, 2] > 0.05
        uv = (pc @ self.K.T)[:, :2] / np.maximum(pc[:, 2:3], 1e-6)
        return uv, ok

    def __call__(self, f, k):
        m = np.zeros((self.H, self.W), np.uint8)
        i = self.idx.get(int(f))
        if i is None:
            return m.astype(bool)
        for si in range(2):
            V = self.V[i, si]
            if not np.isfinite(V).all():
                continue
            uv, ok = self._proj(V.astype(np.float64), k)
            tri = self.F[si][ok[self.F[si]].all(1)]
            if len(tri):
                pts = np.round(uv[tri]).astype(np.int32)
                cv2.fillPoly(m, list(pts), 1)
            A = forearm(self.J[i, si].astype(np.float64)).reshape(ARM_RING, ARM_SEG, 3)
            for r in range(ARM_RING - 1):                       # tung doan cang tay: bao loi 2 vong lien tiep
                seg = np.concatenate([A[r], A[r + 1]])
                uv2, ok2 = self._proj(seg, k)
                if ok2.all():
                    hull = cv2.convexHull(np.round(uv2).astype(np.int32))
                    cv2.fillConvexPoly(m, hull, 1)
        return cv2.dilate(m, self.ker).astype(bool)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else float("nan")


def check(data: Path, pas: str, clip: str, spec: str, step=10):
    """IoU mask tay du doan so voi mask GT (tay + cang tay) - de kiem tra."""
    from PIL import Image
    d = data / "render" / pas / clip
    info = json.loads((d / "cams.json").read_text())
    hm = HandMasks(data, spec, clip, info)
    out = []
    for f in range(0, int(info["n"]), step):
        for k in range(len(info["cams"])):
            g = np.isin(np.array(Image.open(d / f"cam{k}" / "mask" / f"{f:05d}.png")), (2, 3, 5, 6))
            if g.sum() > 300:
                out.append(iou(hm(f, k), g))
    return out
