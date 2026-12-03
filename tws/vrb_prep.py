"""Chuan bi dau vao cho baseline VRB (Bahl et al., 2023) - buoc A (venv tws): anh RGB THAT + phep chieu diem cua mau.

VRB du doan diem cham tren ANH (khong dung dam may diem). Cho moi mau test TACO (chi TACO co video ego tren PC; HOT3D /
ARCTIC khong co anh RGB -> VRB chi duoc cham tren tap con TACO): lay khung video ego tai t_pre (= t0 - PRE_S, dung khung
ma camera ego cua dau vao mo hinh ta nhin, truoc luc cham), doi kich thuoc 1008 x 756 nhu demo.py cua VRB, chieu cac diem
cua mau (he mau sau phep doi goc / xoay cua ContactSet: X = cam_X[ego] . A^-1), diem nhin thay = inputs.visible (cung ham
tao dau vao cua ta), khung vat = bao cac diem nhin thay + le 20 px nhu inference.py, roi lam vuong bang cach NOI canh ngan (ho CAT canh dai
voi he so ngau nhien -> vat dai mat hai dau; doi de giu tron vat, co loi cho VRB), cat trong anh.
Dau ra <out>/<so>.npz: names, hashes, jpg (bytes noi lien, uint8) + jpg_off, uv (n, N, 2) float32 (pixel anh 1008x756),
vis (n, N) bool, box (n, 4) int32 = (cot1, hang1, cot2, hang2), t_pre (n,). Goi da co thi bo qua (checkpoint).
Dung (PC, venv tws): python -m tws.vrb_prep --run ref_m1_A3v3g05_f1_s0 --out <thu muc> [--names <names.txt>]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from tws import contact_data as D
from tws import inputs as I
from tws import sim_export as SE
from tws import train_contact as T

W_IMG, H_IMG, OFFSET, SHARD = 1008, 756, 20, 64


def item_camera(path: str, rec: dict):
    z = np.load(path)
    m = json.loads(str(z["meta"]))
    assert m["views"][0] == "ego", m["views"]
    c, s = np.cos(rec["ang"]), np.sin(rec["ang"])
    Rz, Tr = np.eye(4), np.eye(4)
    Rz[:2, :2] = [[c, -s], [s, c]]
    Tr[:3, 3] = -rec["shift"]
    X = z["cam_X"][0].astype(np.float64) @ np.linalg.inv(Rz @ Tr)
    return m, X, z["cam_K"][0].astype(np.float64), tuple(int(v) for v in z["cam_wh"][0])


def vrb_box(uv: np.ndarray):
    """Khung cat nhu inference.py (box LangSAM -> bao diem nhin thay), cat trong anh."""
    c1, r1 = np.floor(uv.min(0)).astype(int) - OFFSET
    c2, r2 = np.ceil(uv.max(0)).astype(int) + OFFSET
    w, h = c2 - c1, r2 - r1
    if w > h:                                       # NOI canh ngan cho vuong (goc: cat canh dai -> vat dai nhu choi /
        d = w - h                                   # dao mat hai dau, ca tay cam) -> giu tron vat, co loi cho VRB
        r1, r2 = r1 - d // 2, r2 + (d - d // 2)
    else:
        d = h - w
        c1, c2 = c1 - d // 2, c2 + (d - d // 2)
    return [max(0, c1), max(0, r1), min(W_IMG, c2), min(H_IMG, r2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", default="", help="chi cac doan trong file nay (vd sim/replay50/names.txt)")
    ap.add_argument("--debug", default="", help="ghi anh kiem tra chieu diem cho N doan dau vao thu muc nay")
    ap.add_argument("--n-debug", type=int, default=6)
    a = ap.parse_args()
    cfg, paths = T.load_run(T.RUNS / a.run, None)
    want = set(Path(a.names).read_text(encoding="utf8").split()) if a.names else None
    ds = D.ContactSet(paths, cfg.data_cfg(), cfg.seed, train=False, extras=True)
    sel = []
    for i, p in enumerate(paths):
        if want is not None and Path(p).stem not in want:
            continue
        if json.loads(str(np.load(p)["meta"]))["dataset"] == "taco":
            sel.append(i)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(sel)} doan TACO", flush=True)
    vid_dir = T.RUNS.parent / "data" / "ego_video"
    nd, missing = 0, []
    for s0 in range(0, len(sel), SHARD):
        f = out / f"{s0 // SHARD:04d}.npz"
        if f.exists() and not a.debug:
            continue
        rec = {k: [] for k in ("names", "hashes", "jpg", "uv", "vis", "box", "t_pre")}
        for i in sel[s0:s0 + SHARD]:
            it, r = SE.rebuild(ds, i)
            m, X, K, wh = item_camera(paths[i], r)
            cap = cv2.VideoCapture(str(vid_dir / f"{m['key']}.mp4"))
            if not cap.isOpened() or cap.get(3) <= 0:               # chuoi chua co video ego tren PC -> bo, ghi lai
                missing.append(Path(paths[i]).stem)
                continue
            wh = (int(cap.get(3)), int(cap.get(4)))     # cam_wh luu (2 cx, 2 cy) ~ 1935x1054; K tinh theo pixel video that
            assert abs(K[0, 2] * 2 - wh[0]) < 40 and abs(K[1, 2] * 2 - wh[1]) < 40, f"{m['key']}: video {wh} vs K"
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(m["t_pre"]))
            ok, fr = cap.read()
            cap.release()
            assert ok, f"{m['key']}: khong doc duoc khung {m['t_pre']}"
            img = cv2.resize(fr, (W_IMG, H_IMG), interpolation=cv2.INTER_AREA)
            pts, nrm = it["pts"].astype(np.float64), it["feat"][:, :3].astype(np.float64)
            vis = I.visible(pts, nrm, X, K, wh, float(m["spacing"]))
            c = pts @ X[:3, :3].T + X[:3, 3]
            uv = np.c_[K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2], K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]]
            uv *= [W_IMG / wh[0], H_IMG / wh[1]]
            box = vrb_box(uv[vis] if vis.sum() >= 3 else uv)
            name = Path(paths[i]).stem
            if a.debug and nd < a.n_debug:
                dbg = img.copy()
                for (u, v), ok_, yy in zip(uv.astype(int), vis, it["y"].max(1)):
                    col = (0, 0, 255) if yy >= 0.5 else (0, 255, 0) if ok_ else (120, 120, 120)
                    cv2.circle(dbg, (int(u), int(v)), 2, col, -1)
                cv2.rectangle(dbg, tuple(box[:2]), tuple(box[2:]), (255, 255, 0), 2)
                Path(a.debug).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(Path(a.debug) / f"{name}.jpg"), dbg)
                nd += 1
            rec["names"].append(name)
            rec["hashes"].append(T.item_hash(it))
            rec["jpg"].append(np.frombuffer(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], np.uint8))
            rec["uv"].append(uv.astype(np.float32))
            rec["vis"].append(vis)
            rec["box"].append(box)
            rec["t_pre"].append(int(m["t_pre"]))
        if a.debug:
            print("da ghi anh kiem tra ->", a.debug)
            return
        off = np.cumsum([0] + [len(j) for j in rec["jpg"]])
        tmp = out / f"{s0 // SHARD:04d}.tmp.npz"
        np.savez(tmp, names=np.array(rec["names"]), hashes=np.array(rec["hashes"], np.int64),
                 jpg=np.concatenate(rec["jpg"]), jpg_off=off, uv=np.stack(rec["uv"]), vis=np.stack(rec["vis"]),
                 box=np.array(rec["box"], np.int32), t_pre=np.array(rec["t_pre"], np.int32))
        os.replace(tmp, f)
        print(f"  {min(s0 + SHARD, len(sel))}/{len(sel)}", flush=True)
    miss_f = out / "missing_video.txt"
    if missing:                                     # chi doan thieu video cua cac goi vua ghi (goi cu da co thi bo qua)
        old = set(miss_f.read_text(encoding="utf8").split()) if miss_f.exists() else set()
        miss_f.write_text(chr(10).join(sorted(old | set(missing))), encoding="utf8")
    print(f"thieu video: {len(missing)} doan (lan chay nay)", flush=True)
    (out / "DONE").write_text(json.dumps(dict(run=a.run, n=len(sel))), encoding="utf8")


if __name__ == "__main__":
    main()
