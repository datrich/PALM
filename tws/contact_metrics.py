"""Do do truong cham (ke_hoach_huan_luyen.md muc 5), tinh tren tung doan roi gop.

  bce, mae           : sai so tung diem (3 kenh) so voi nhan mem y.
  f1_05, f1_20       : F1 vung cham (y >= nguong) gop 3 kenh; f1_20_k: theo kenh k (0 cai, 1 ngon khac, 2 long).
  ap                 : average precision cua diem "cham" (y >= 0.2, kenh lon nhat) theo diem so du doan.
  cen_k_mm           : sai so tam vung (trong tam co trong so truong) kenh k = 0 / 1, mm; NaN khi GT hoac du doan rong.
Mo hinh sinh (K mau): *_best = tot nhat trong K theo f1_20, *_mean = trung binh K; div = 1 - F1 trung binh giua cac cap mau.
"""
from __future__ import annotations

import numpy as np

THR = (0.05, 0.2)


def f1(p: np.ndarray, g: np.ndarray) -> float:
    tp = float((p & g).sum())
    d = float(p.sum() + g.sum())
    return 1.0 if d == 0 else 2 * tp / d


def average_precision(score: np.ndarray, pos: np.ndarray) -> float:
    if not pos.any():
        return np.nan
    o = np.argsort(-score, kind="stable")
    tp = np.cumsum(pos[o])
    prec = tp / np.arange(1, len(o) + 1)
    return float((prec * pos[o]).sum() / pos.sum())


def centroid_err(pts: np.ndarray, p: np.ndarray, g: np.ndarray, min_mass: float = 1.0) -> float:
    if g.sum() < min_mass or p.sum() < 1e-3:
        return np.nan
    return float(np.linalg.norm((pts * p[:, None]).sum(0) / p.sum() - (pts * g[:, None]).sum(0) / g.sum()) * 1000)


def field_metrics(pts: np.ndarray, pred: np.ndarray, y: np.ndarray) -> dict:
    """pts (N,3) m, pred / y (N,3) trong [0, 1]."""
    eps = 1e-6
    pc = np.clip(pred, eps, 1 - eps)
    out = dict(bce=float(-(y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean()), mae=float(np.abs(pred - y).mean()))
    for t in THR:
        out[f"f1_{int(t * 100):02d}"] = f1(pred >= t, y >= t)
    for k in range(3):
        out[f"f1_20_{k}"] = f1(pred[:, k] >= 0.2, y[:, k] >= 0.2)
    out["ap"] = average_precision(pred.max(1), y.max(1) >= 0.2)
    for k in (0, 1):
        out[f"cen_{k}_mm"] = centroid_err(pts, pred[:, k], y[:, k])
    return out


def sample_metrics(pts: np.ndarray, preds: np.ndarray, y: np.ndarray) -> dict:
    """preds (K, N, 3). K = 1: nhu field_metrics. K > 1: tot nhat / trung binh theo f1_20 + do da dang."""
    rows = [field_metrics(pts, p, y) for p in preds]
    if len(rows) == 1:
        return rows[0]
    best = int(np.argmax([r["f1_20"] for r in rows]))
    out = {f"{k}_best": v for k, v in rows[best].items()}
    out.update({f"{k}_mean": float(np.nanmean([r[k] for r in rows])) if np.isfinite([r[k] for r in rows]).any()
                else np.nan for k in rows[0]})
    b = preds >= 0.2
    pair = [f1(b[i], b[j]) for i in range(len(b)) for j in range(i + 1, len(b))]
    out["div"] = float(1 - np.mean(pair))
    return out
