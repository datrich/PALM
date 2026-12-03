"""Chon doan va vi tri dat canh cho rig 4 D435 CO DINH (palm.sim.rig_pi4), truoc khi render.

Canh chi duoc TINH TIEN (GT giu nguyen): mat do dat o table_z cua rig, vat khung 0 dat tai mot diem tren ban.
Hai cach dat, chon cach dau tien dat:
  init : tam vat khung 0 tai work_center cua rig (nguoi dat vat vao giua vung lam viec)
  traj : tam hop xy cua quy dao vat tai work_center (ca thao tac nam giua vung lam viec)
Kiem tra bang hinh hoc (khong render): moi khung, chieu 400 diem mat vat (GT) vao 4 camera; camera "thay tron" vat neu
moi diem nam trong anh (le 2 px) va truoc camera. Doan dai: CAT tai luc vat roi vung nhin (lan dau co >= GAP khung lien tiep < 2 camera thay tron); giu neu phan con lai
dai >= MIN_LEN khung va chua luc bat dau tuong tac (som hon giua bat dau cam va luc vat dich > 1 cm) + >= AFTER_GS khung (HOT3D: nguoi mang vat di quanh phong, nang cao
40-100 cm -> ngoai vung ban cua rig that). Cach dat (init / traj tren ca doan / traj tren phan dau) chon theo phan giu
dai nhat (bang nhau -> init).
Ghi them: ti le khung tay GT (cua tay cam) hien >= 50 % dinh trong >= 2 camera, ti le khung vat thap hon mat ban > 1 cm.
Ra: <data>/clips_rig_full.json = cac doan DAT (truong cu + rig_offset, placement, split dev/test, thong ke) va
    <data>/rig_select_all.json (moi doan, de bao cao).
Dung: python -m palm.sim.rig_select --data ../recordings/task_grasp_data/palm_sim
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from palm.sim import fp_env

MARGIN = 2.0
GAP, MIN_LEN, AFTER_GS = 5, 60, 30


def prefix_len(ok, gap=GAP):
    """So khung dau giu duoc: cat tai dau chuoi >= gap khung lien tiep khong dat."""
    run = 0
    for i, v in enumerate(ok):
        run = 0 if v else run + 1
        if run >= gap:
            return i - gap + 1
    n = len(ok)
    while n > 0 and not ok[n - 1]:
        n -= 1
    return n


def project(P, Tcw, K, W, H):
    pc = P @ Tcw[:3, :3].T + Tcw[:3, 3]
    z = pc[..., 2]
    uv = (pc @ K.T)[..., :2] / np.maximum(z[..., None], 1e-6)
    ins = (z > 0.1) & (uv[..., 0] >= MARGIN) & (uv[..., 0] < W - 1 - MARGIN) & (uv[..., 1] >= MARGIN) & (uv[..., 1] < H - 1 - MARGIN)
    return ins


def mesh_points(data: Path, meta: dict, n=400):
    p = data / "assets" / "hot3d" / meta["mesh"] if meta["dataset"] == "hot3d" else data / "meshes" / meta["mesh"] \
        if "mesh" in meta else data / "meshes" / f"{meta['clip']}.obj"
    m = trimesh.load(p, force="mesh", process=False)
    S = trimesh.sample.sample_surface(m, n, seed=0)[0]
    return np.asarray(m.vertices, float), S


def evaluate(O, Vv, S, hands, R, mode, upto=None):
    K = np.array(R["K"], float)
    W, H = int(R["W"]), int(R["H"])
    wc = np.array(R["work_center"], float)
    Tcw = [np.linalg.inv(np.array(c["T_world_cam"], float)) for c in R["cams"]]
    V0 = Vv @ O[0, :3, :3].T + O[0, :3, 3]
    c0 = V0.mean(0)                                         # = tam vat khung 0 cua render_isaac (world_points)
    z_sup = float(V0[:, 2].min())
    ctr = O[:, :3, 3]
    if mode == "init":
        off = wc.copy()
    else:
        cc = ctr[:upto] if upto else ctr
        mid = (cc[:, :2].min(0) + cc[:, :2].max(0)) / 2
        off = wc + (c0[:2] - (mid + (c0[:2] - ctr[0, :2])))  # dua tam hop quy dao (theo tam vat) ve work_center
    t = np.array([off[0] - c0[0], off[1] - c0[1], R["table_z"] - z_sup])
    P = np.einsum("nij,kj->nki", O[:, :3, :3], S) + O[:, None, :3, 3] + t            # (n,400,3) he rig
    full = np.stack([project(P, T_, K, W, H).all(1) for T_ in Tcw], 1)               # (n,4)
    nfull = full.sum(1)
    below = (P[:, :, 2].min(1) < R["table_z"] - 0.01)
    hv = None
    if hands is not None:
        Hh = hands + t
        hv = np.stack([project(Hh, T_, K, W, H).mean(1) >= 0.5 for T_ in Tcw], 1).sum(1)   # (n,)
    L = prefix_len(nfull >= 2)
    return dict(mode=mode if not upto else f"{mode}{upto}", n_keep=int(L), rig_offset=[round(float(off[0]), 4), round(float(off[1]), 4)],
                full2=round(float((nfull[:L] >= 2).mean()), 3) if L else 0.0, full3=round(float((nfull[:L] >= 3).mean()), 3) if L else 0.0,
                full4=round(float((nfull[:L] >= 4).mean()), 3) if L else 0.0,
                hand2=round(float((hv[:L] >= 2).mean()), 3) if hv is not None and L else None,
                below=round(float(below[:L].mean()), 3) if L else None, full2_whole=round(float((nfull >= 2).mean()), 3), span_xy_cm=round(float(np.ptp(ctr[:, :2], 0).max() * 100), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(fp_env.default_data()))
    ap.add_argument("--rig", default="")
    ap.add_argument("--clips", default="")
    ap.add_argument("--dev", default="")
    a = ap.parse_args()
    data = Path(a.data).resolve()
    R = json.loads(Path(a.rig or data / "rig_pi4.json").read_text())
    allc = json.loads(Path(a.clips or data / "clips_full.json").read_text())
    dev = {c["clip"] for c in json.loads(Path(a.dev or data / "clips_dev.json").read_text())}
    rows, keep = [], []
    for c in allc:
        p = data / "clips" / f"{c['clip']}.npz"
        if not p.exists():
            rows.append(dict(clip=c["clip"], ok=False, why="khong xuat duoc (export)"))
            continue
        z = np.load(p)
        meta = json.loads(str(z["meta"]))
        O = z["obj_T"].astype(np.float64)
        Vv, S = mesh_points(data, meta)
        side = meta.get("hand", "right")
        hands = z[f"{side}_verts"][:, ::8].astype(np.float64) if f"{side}_verts" in z else None
        fr = z["frames"]
        gs = int(np.searchsorted(fr, int(meta.get("grasp_start", fr[0]))))
        mv_ = np.nonzero(np.linalg.norm(O[:, :3, 3] - O[0, :3, 3], axis=1) > 0.01)[0]   # vat bat dau dich (tay nao cung duoc)
        gs = min(gs, int(mv_[0])) if len(mv_) else gs
        n = len(O)
        tried = [evaluate(O, Vv, S, hands, R, "init"), evaluate(O, Vv, S, hands, R, "traj"),
                 evaluate(O, Vv, S, hands, R, "traj", upto=min(n, gs + 90))]
        best = max(tried, key=lambda r: (r["n_keep"], r["mode"] == "init"))
        L = best["n_keep"]
        ok = L >= MIN_LEN and L >= gs + AFTER_GS
        row = dict(clip=c["clip"], ok=ok, split="dev" if c["clip"] in dev else "test", dataset=meta["dataset"],
                   obj=meta.get("obj_name"), n=int(n), gs=gs, truncated=bool(L < n), **best,
                   tried={r["mode"]: r["n_keep"] for r in tried})
        rows.append(row)
        if ok:
            keep.append(dict(c, rig_offset=best["rig_offset"], placement=best["mode"], split=row["split"], n_rig=int(L),
                             rig_stats={k: best[k] for k in ("full2", "full3", "full4", "hand2", "below", "span_xy_cm")}))
    (data / "rig_select_all.json").write_text(json.dumps(rows, indent=1))
    (data / "clips_rig_full.json").write_text(json.dumps(keep, indent=1))
    ok = [r for r in rows if r.get("ok")]
    for sp in ("dev", "test"):
        tot = [r for r in rows if r.get("split") == sp]
        k_ = [r for r in ok if r["split"] == sp]
        print(sp, f"giu {len(k_)}/{len(tot)}", "nguyen doan", sum(not r["truncated"] for r in k_), "cat",
              sum(r["truncated"] for r in k_), "khung", sum(r["n_keep"] for r in k_), "/", sum(r["n"] for r in tot))
    print("khong xuat:", sum(1 for r in rows if "why" in r), "| hot3d", sum(r["dataset"] == "hot3d" for r in ok),
          "arctic", sum(r["dataset"] == "arctic" for r in ok), "| cach dat", {m: sum(r["mode"] == m for r in ok) for m in {r["mode"] for r in ok}})
    bad = [r for r in rows if "n_keep" in r and not r["ok"]]
    print("loai:", len(bad), "vi du", [(r["clip"], r["obj"], r["n_keep"], r["gs"]) for r in bad[:8]])

if __name__ == "__main__":
    main()
