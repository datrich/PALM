"""Do chinh xac QUAN HE TAY - VAT luc cham (dau vao cua giai doan du doan tiep xuc), tu ket qua giai doan 1:
  tay du doan  = fit_mano/<fit>/fit/<clip>__pc.npz (21 khop, he the gioi canh)
  vat du doan  = chuyen dong tuong doi D_p(t) = F(t) F(f0)^-1 cua eval_objpose (luoi dung lai) ap len diem mat vat GT o
                 khung f0 (giong agg_rel: bo sai lech goc luoi, chi cham chuyen dong)
Khung cham (GT): mot tay co dau ngon cach mat vat GT < CONTACT_M. Moi dau ngon (5) cua tay do:
  d = khoang cach dau ngon -> mat vat; sai so |d_du_doan - d_GT|; nhan cham (d < CONTACT_M) -> precision / recall / F1.
Ba to hop: tay du doan + vat GT (loi tay), tay GT + vat du doan (loi vat), tay du doan + vat du doan (pipeline).
Dung: python -m palm.sim.eval_contact --data <palm_sim> --obj_run B_rig2_recon_pred --fit fit_mano/rig2_v1 \
      --clips clips_rig2_d3.json --target_id target_id/B_rig2/summary.partial.jsonl --out <json>"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from palm.sim.eval_objpose import load_mesh

TIPS = [4, 8, 12, 16, 20]
CONTACT_M = 0.01


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--obj_run", required=True)
    ap.add_argument("--fit", default="fit_mano/rig2_v1")
    ap.add_argument("--clips", required=True)
    ap.add_argument("--target_id", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    D = Path(a.data).resolve()
    cl = {c["clip"]: c for c in json.loads((D / a.clips).read_text())}
    tid = {}
    if a.target_id:
        for ln in (D / a.target_id).read_text().splitlines():
            if '"clip"' in ln:
                r = json.loads(ln)
                tid[r["clip"]] = bool(r.get("correct"))
    combos = {"tay_du_doan+vat_GT": ("p", "g"), "tay_GT+vat_du_doan": ("g", "p"), "pipeline": ("p", "p")}
    acc = {k: dict(err=[], tp=0, fp=0, fn=0, split=[], ok_id=[]) for k in combos}
    nfr = 0
    for name, c in cl.items():
        zo = D / "eval_obj" / a.obj_run / f"{name}.npz"
        zf = D / a.fit / "fit" / f"{name}__pc.npz"
        if not (zo.exists() and zf.exists()):
            continue
        E = np.load(zo)
        F, G, ev = E["fused"], E["gt"], E["inrig"]
        valid = np.isfinite(F).all((1, 2))
        if not valid.any():
            continue
        f0 = int(np.flatnonzero(valid)[0])
        z = np.load(D / "clips" / f"{name}.npz")
        meta = json.loads(str(z["meta"]))
        S = trimesh.sample.sample_surface(load_mesh(D, meta), 3000, seed=0)[0]
        X0 = S @ G[f0][:3, :3].T + G[f0][:3, 3]
        PJ = np.load(zf)["J"]
        Fi, Gi = np.linalg.inv(F[f0]), np.linalg.inv(G[f0])
        n = min(len(F), len(PJ))
        for f in range(n):
            if not (ev[f] and valid[f]):
                continue
            Dg, Dp = G[f] @ Gi, F[f] @ Fi
            Xg = X0 @ Dg[:3, :3].T + Dg[:3, 3]
            Xp = X0 @ Dp[:3, :3].T + Dp[:3, 3]
            tg, tp_ = cKDTree(Xg), cKDTree(Xp)
            for si, s in enumerate(("left", "right")):
                if not z[f"{s}_ok"][f] or not np.isfinite(PJ[f, si]).all():
                    continue
                Hg = z[f"{s}_j21"][f][TIPS].astype(float)
                dg = tg.query(Hg)[0]
                if dg.min() >= CONTACT_M:
                    continue
                nfr += 1
                Hp = PJ[f, si][TIPS]
                for k, (hh, oo) in combos.items():
                    H = Hp if hh == "p" else Hg
                    d = (tp_ if oo == "p" else tg).query(H)[0]
                    acc[k]["err"] += list(np.abs(d - dg))
                    gl, pl = dg < CONTACT_M, d < CONTACT_M
                    acc[k]["tp"] += int((gl & pl).sum()); acc[k]["fp"] += int((~gl & pl).sum()); acc[k]["fn"] += int((gl & ~pl).sum())
                    acc[k]["split"] += [c["split"]] * 5
                    acc[k]["ok_id"] += [tid.get(name, True)] * 5
    out = {"n_khung_tay_cham": nfr}
    for k, v in acc.items():
        e = np.array(v["err"]) * 1000
        sp, ok = np.array(v["split"]), np.array(v["ok_id"])
        P = v["tp"] / max(v["tp"] + v["fp"], 1); Rr = v["tp"] / max(v["tp"] + v["fn"], 1)
        out[k] = dict(err_med_mm=round(float(np.median(e)), 2), err_p90_mm=round(float(np.percentile(e, 90)), 2),
                      le5mm=round(float((e <= 5).mean()) * 100, 1), le10mm=round(float((e <= 10).mean()) * 100, 1),
                      precision=round(P * 100, 1), recall=round(Rr * 100, 1), f1=round(2 * P * Rr / max(P + Rr, 1e-9) * 100, 1),
                      by_split={s: dict(err_med_mm=round(float(np.median(e[sp == s])), 2), le10mm=round(float((e[sp == s] <= 10).mean()) * 100, 1))
                                for s in ("dev", "test") if (sp == s).any()},
                      nhan_dung=dict(err_med_mm=round(float(np.median(e[ok])), 2), le10mm=round(float((e[ok] <= 10).mean()) * 100, 1)) if ok.any() else None)
        print(a.obj_run, k, json.dumps(out[k], ensure_ascii=False), flush=True)
    print("khung-tay dang cham (GT):", nfr)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
