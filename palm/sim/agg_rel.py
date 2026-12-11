"""Cham pose vat SO VOI VI TRI BAN DAU (muc tieu giai doan 1): chuyen dong uoc luong D_p(t) = T_p(t) T_p(f0)^-1 so voi
chuyen dong GT D_g(t) = G(t) G(f0)^-1 (he the gioi, f0 = khung dau co ket qua, thuong = 0 khi vat dung yen).
Diem mat vat o khung f0 (X0 = G(f0) S, S = 2000 diem tren luoi GT) duoc dich bang D_p va D_g:
  ADD-rel  = trung binh |D_p X0 - D_g X0|          ADD-S-rel = trung binh khoang cach toi diem gan nhat (vat doi xung)
  dc-rel   = |D_p c0 - D_g c0| (tam vat)           dR-rel = goc giua R_p(t) R_p(f0)^T va R_g(t) R_g(f0)^T
Do lech goc luoi (luoi dung lai) triet tieu; khong co don bay theo khoang cach toi goc the gioi.
Khung cham = khung "trong rig" cua eval_objpose (>= 2 camera thay vat theo mask GT, trong vung lam viec); khung mat dau
tinh la hong. Bao rieng khung vat DANG DI CHUYEN (GT dich > 1 cm hoac quay > 5 do so voi f0).
Dung: python -m palm.sim.agg_rel --data <palm_sim> --runs A_rigd_recon,B_rigd_recon [--clips clips_rig_full_d3.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from palm.sim import fp_env


def rot_deg(Ra, Rb):
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(Ra @ Rb.T).as_rotvec())))


def sym_geo(mesh, tol=0.005, seed=0):
    """Doi xung hinh hoc (chi dung de CHAM, quy uoc ADD(-S) cua LINEMOD): thu quay 30..330 do quanh 3 truc chinh qua tam;
    la doi xung neu khoang cach diem gan nhat trung binh (tru muc nhieu lay mau giua 2 bo mau doc lap) < tol * duong kinh."""
    S = trimesh.sample.sample_surface(mesh, 20000, seed=seed)[0]
    S2 = trimesh.sample.sample_surface(mesh, 5000, seed=seed + 1)[0]
    c0 = S.mean(0)
    X, X2 = S - c0, S2 - c0
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    diam = float(np.linalg.norm(S.max(0) - S.min(0)))
    tree = cKDTree(X)
    d0 = tree.query(X2)[0].mean()
    syms = []
    for ai in range(3):
        for deg in range(30, 360, 30):
            R = Rotation.from_rotvec(np.radians(deg) * Vt[ai]).as_matrix()
            if (tree.query(X2 @ R.T)[0].mean() - d0) / diam < tol:
                syms.append([ai, deg])
    return dict(sym=bool(syms), rots=syms, diam=round(diam, 4))


def clip_rel(z, S, sym=False):
    F, G, ev = z["fused"], z["gt"], z["inrig"]
    valid = np.isfinite(F).all((1, 2))
    n = len(G)
    out = {k: np.full(n, np.nan) for k in ("add", "adds", "addx", "dc", "dR", "mov_t", "mov_R")}
    if not valid.any():
        return out, ev, valid, None
    f0 = int(np.flatnonzero(valid)[0])
    X0 = S @ G[f0][:3, :3].T + G[f0][:3, 3]
    c0 = X0.mean(0)
    Fi = np.linalg.inv(F[f0])
    Gi = np.linalg.inv(G[f0])
    tree = None
    for f in range(n):
        Dg = G[f] @ Gi
        out["mov_t"][f] = np.linalg.norm(Dg[:3, :3] @ c0 + Dg[:3, 3] - c0) * 1000
        out["mov_R"][f] = rot_deg(Dg[:3, :3], np.eye(3))
        if not valid[f]:
            continue
        Dp = F[f] @ Fi
        Xp = X0 @ Dp[:3, :3].T + Dp[:3, 3]
        Xg = X0 @ Dg[:3, :3].T + Dg[:3, 3]
        out["add"][f] = np.linalg.norm(Xp - Xg, axis=1).mean() * 1000
        tree = cKDTree(Xg)
        out["adds"][f] = tree.query(Xp)[0].mean() * 1000
        out["addx"][f] = out["adds"][f] if sym else out["add"][f]
        out["dc"][f] = np.linalg.norm((Dp[:3, :3] @ c0 + Dp[:3, 3]) - (Dg[:3, :3] @ c0 + Dg[:3, 3])) * 1000
        out["dR"][f] = rot_deg(Dp[:3, :3], Dg[:3, :3])
    return out, ev, valid, f0


def summarize(rows, key_sel):
    add = np.concatenate([r["add"][key_sel(r)] for r in rows]) if rows else np.array([])
    adds = np.concatenate([r["adds"][key_sel(r)] for r in rows]) if rows else np.array([])
    dc = np.concatenate([r["dc"][key_sel(r)] for r in rows]) if rows else np.array([])
    dR = np.concatenate([r["dR"][key_sel(r)] for r in rows]) if rows else np.array([])
    addx = np.concatenate([r["addx"][key_sel(r)] for r in rows]) if rows else np.array([])
    lost = np.isnan(add)
    q = lambda x, p: round(float(np.nanpercentile(x, p)), 2) if np.isfinite(x).any() else None   # noqa: E731
    addf = np.where(lost, np.inf, add)
    addxf = np.where(lost, np.inf, addx)
    return dict(n=int(len(add)), lost=round(float(lost.mean()) * 100, 2) if len(add) else None,
                addx_med=q(addx, 50), addx_p95=q(addx, 95),
                addx_le5=round(float((addxf <= 5).mean()) * 100, 1) if len(add) else None,
                addx_le10=round(float((addxf <= 10).mean()) * 100, 1) if len(add) else None,
                fail20x=round(float((addxf > 20).mean()) * 100, 2) if len(add) else None,
                add_med=q(add, 50), add_p95=q(np.where(lost, np.nan, add), 95), adds_med=q(adds, 50), adds_p95=q(adds, 95),
                dc_med=q(dc, 50), dc_p95=q(dc, 95), dR_med=q(dR, 50), dR_p95=q(dR, 95),
                add_le5=round(float((addf <= 5).mean()) * 100, 1) if len(add) else None,
                add_le10=round(float((addf <= 10).mean()) * 100, 1) if len(add) else None,
                fail20=round(float((addf > 20).mean()) * 100, 2) if len(add) else None)


def boot_clip(rows, key_sel, stat="add", B=2000, seed=0):
    """KTC 95 % cua trung vi (bootstrap theo doan)."""
    per = [r[stat][key_sel(r)] for r in rows]
    per = [np.where(np.isnan(x), np.inf, x) for x in per if len(x)]
    if not per:
        return None
    rng = np.random.default_rng(seed)
    meds = [np.median(np.concatenate([per[i] for i in rng.integers(0, len(per), len(per))])) for _ in range(B)]
    return [round(float(np.percentile(meds, 2.5)), 2), round(float(np.percentile(meds, 97.5)), 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(fp_env.default_data()))
    ap.add_argument("--runs", required=True)
    ap.add_argument("--clips", default="", help="json co truong split (dev/test) de bao rieng")
    ap.add_argument("--target_id", default="", help="summary.partial.jsonl cua palm.sim.target_id: bao rieng doan nhan dung")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    data = Path(a.data).resolve()
    split, objn = {}, {}
    if a.clips:
        cl = json.loads((data / a.clips).read_text())
        split = {c["clip"]: c.get("split", "all") for c in cl}
        objn = {c["clip"]: c.get("obj_name") for c in cl}
    tid = {}
    if a.target_id:
        for ln in (data / a.target_id).read_text().splitlines():
            if ln.strip() and '"clip"' in ln:
                r = json.loads(ln)
                tid[r["clip"]] = bool(r.get("correct"))
    from palm.sim.eval_objpose import load_mesh
    cacheS = {}
    symf = data / "eval_obj" / "sym_geo.json"
    symc = json.loads(symf.read_text()) if symf.exists() else {}
    res = {}
    for run in a.runs.split(","):
        rows = []
        for p in sorted((data / "eval_obj" / run).glob("*.npz")):
            clip = p.stem
            if split and clip not in split:
                continue
            pas = json.loads((data / "eval_obj" / run / "summary.partial.jsonl").read_text().splitlines()[0])["cfg"]["pas"]
            info = json.loads((data / "render" / pas / clip / "cams.json").read_text())
            key = info["meta"].get("mesh", clip)
            if key not in cacheS:
                mesh = load_mesh(data, info["meta"])
                cacheS[key] = trimesh.sample.sample_surface(mesh, 2000, seed=0)[0]
                if str(key) not in symc:
                    symc[str(key)] = sym_geo(mesh)
                    symf.write_text(json.dumps(symc, indent=1))
            sym = symc[str(key)]["sym"]
            z = np.load(p)
            m, ev, valid, f0 = clip_rel(z, cacheS[key], sym)
            rows.append(dict(clip=clip, split=split.get(clip, "all"), ev=ev, f0=f0, ok_id=tid.get(clip), sym=sym,
                             obj=objn.get(clip) or str(key), **m))
        out = {}
        groups = {"all": rows}
        for sp in sorted({r["split"] for r in rows}):
            groups[sp] = [r for r in rows if r["split"] == sp]
        groups["doi_xung"] = [r for r in rows if r["sym"]]
        groups["khong_doi_xung"] = [r for r in rows if not r["sym"]]
        if tid:
            groups["nhan_dung"] = [r for r in rows if r["ok_id"]]
            groups["nhan_sai"] = [r for r in rows if r["ok_id"] is False]
        sel_all = lambda r: r["ev"]                                                   # noqa: E731
        sel_mov = lambda r: r["ev"] & ((r["mov_t"] > 10) | (r["mov_R"] > 5))          # noqa: E731
        for g, rs in groups.items():
            out[g] = dict(n_clips=len(rs), all=summarize(rs, sel_all), moving=summarize(rs, sel_mov),
                          ci_add_moving=boot_clip(rs, sel_mov), ci_addx_moving=boot_clip(rs, sel_mov, "addx"))
        per = []
        for r in rows:
            x = np.where(np.isnan(r["add"][r["ev"]]), np.inf, r["add"][r["ev"]])
            xx = np.where(np.isnan(r["addx"][r["ev"]]), np.inf, r["addx"][r["ev"]])
            per.append(dict(clip=r["clip"], obj=r["obj"], split=r["split"], sym=r["sym"], ok_id=r["ok_id"], n=int(len(x)),
                            add_med=round(float(np.median(x)), 2) if len(x) else None,
                            addx_med=round(float(np.median(xx)), 2) if len(xx) else None,
                            fail20=round(float((x > 20).mean()) * 100, 1) if len(x) else None,
                            fail20x=round(float((xx > 20).mean()) * 100, 1) if len(xx) else None))
        out["per_clip"] = per
        res[run] = out
        for g, x in out.items():
            if g == "per_clip":
                continue
            print(run, g, x["n_clips"], "| tat ca", json.dumps(x["all"]), "| dang di chuyen", json.dumps(x["moving"]),
                  "KTC", x["ci_add_moving"], "KTC(-S)", x["ci_addx_moving"], flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
