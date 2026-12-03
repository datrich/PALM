"""Chon ~50 canh cho danh gia gripper BAM THEO DEMO (nguoi dung yeu cau 18/11/2026).

Nguon: doan MOT TAY da loc (inputs_1tay/episodes.csv) thuoc tap TEST fold 1 co GT du hai kenh (ext_results/
eval_ext_cgn_f1.csv, br_gt_valid = 1), BO 30 mau thi diem cu (sim/f1/names.txt). Moi doan = mot phien (mot tay, mot vat);
nhiem vu hai tay -> hai doan rieng (vat dich bo, theo nguoi dung).
Dieu kien (tinh tu data/<ds>/<key>.npz: part_T, wrist_T; khoi tam phan goc tu data/meshes.npz):
  - resting = vat nam yen tren mat do luc t0;
  - PHA MANG = doan lien tuc vat cao hon vi tri dau >= 2 cm (khong cham ban), dinh >= 3 cm, dai >= 1 s; lay pha DAU TIEN
    dat dieu kien (nguoi hay nhac thu, dat xuong roi nhac lai: gripper bam co tay se ep vat vao ban o luc dat xuong);
    t_g = luc vat bat dau roi ban (lui tu dau pha toi khi cao < 3 mm) - 0.1 s; t_end = het pha (hoac 8 s); t_lift giu de
    tham khao (lan dau vat lech > 5 mm / 3 do);
  - "san retarget" (floor) = lech giua mang cung theo co tay W(t) W(t_g)^-1 O(t_g) va GT: CHI GHI de tham khao. Do 18/11:
    vat xoay trong tay nguoi so voi co tay ~30 do ngay giay dau (trung vi ca doan 34-42 mm / 30-40 do) -> khong loc theo
    no; tieu chi dat cua danh gia = GIU vat (khong truot so voi gripper), khong phai bam GT.
Ti le dataset theo tap lon 5577 mau (HOT3D 3480 / TACO 1916 / ARCTIC 181) -> 31 / 17 / 2; xoay vong qua cac VAT (mesh)
de da dang, hat giong 0.
Dau ra: <out>/names.txt, <out>/select.csv (t0, t_g, t_end, t_lift, do nhac, san retarget, ...).
Dung (PC): python -m tws.replay_select --out <recordings>/tws/sim/replay50
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tws import build as B

QUOTA = {"hot3d": 31, "taco": 17, "arctic": 2}
LIFT_POS, LIFT_DEG, LIFT_MIN, PRE_S, MAX_S, MIN_S = 0.005, 3.0, 0.03, 0.1, 8.0, 1.0
DOWN_M = 0.02


def rot_deg(R) -> np.ndarray:
    tr = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(tr))


def scene_stats(z, meta, ep, coms) -> dict | None:
    o = meta["objects"][int(ep.obj)]
    base = int(o["base"])
    key = meta["parts"][base]["mesh_key"]
    T = z["part_T"][:, base].astype(np.float64)
    Wt = z["wrist_T"][:, int(ep.hand)].astype(np.float64)
    fps = float(meta["fps"])
    t0, te = int(ep.t0), int(ep.t_end)
    cl = coms[key]
    c = T[:, :3, :3] @ cl + T[:, :3, 3]
    dpos = np.linalg.norm(c[t0:te] - c[t0], axis=1)
    drot = rot_deg(np.einsum("ji,njk->nik", T[t0, :3, :3], T[t0:te, :3, :3]))
    mv = np.flatnonzero((dpos > LIFT_POS) | (drot > LIFT_DEG))
    if not len(mv):
        return None
    t_lift = t0 + int(mv[0])
    h = c[t0:te, 2] - c[t0, 2]
    up = h >= DOWN_M
    seg, k = None, 0
    while k < len(up):                                       # cac pha lien tuc vat cao >= 2 cm
        if not up[k]:
            k += 1
            continue
        e = k
        while e < len(up) and up[e]:
            e += 1
        if h[k:e].max() >= LIFT_MIN and (e - k) >= MIN_S * fps:
            seg = (k, e)
            break
        k = e
    if seg is None:
        return None
    a0 = seg[0]
    while a0 > 0 and h[a0 - 1] > 0.003:                      # lui toi luc vat bat dau roi ban
        a0 -= 1
    tg = t0 + max(0, a0 - int(round(PRE_S * fps)))
    te = min(t0 + seg[1], tg + int(round(MAX_S * fps)))
    lift = float(h[tg - t0:te - t0].max())
    # mang vat cung theo co tay tu t_g
    Rel = Wt[tg:te] @ np.linalg.inv(Wt[tg])
    Orig = Rel @ T[tg]
    cr = Orig[:, :3, :3] @ cl + Orig[:, :3, 3]
    fpos = float(np.linalg.norm(cr - c[tg:te], axis=1).max() * 1e3)
    frot = float(rot_deg(np.einsum("nji,njk->nik", Orig[:, :3, :3], T[tg:te, :3, :3])).max())
    return dict(key=ep.key, hand=int(ep.hand), base=base, mesh_key=key, fps=fps, t0=t0, t_lift=t_lift, t_g=tg, t_end=te,
                dur_s=round((te - tg) / fps, 2), lift_cm=round(lift * 100, 1), floor_mm=round(fpos, 1),
                floor_deg=round(frot, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    R = B.ROOT
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(R / "ext_results" / "eval_ext_cgn_f1.csv", usecols=["file", "br_gt_valid"])
    test = set(test.loc[test.br_gt_valid == 1, "file"])
    old = set((R / "sim" / "f1" / "names.txt").read_text(encoding="utf8").split())
    ep = pd.read_csv(R / "inputs_1tay" / "episodes.csv")
    ep = ep[ep.file.isin(test) & ~ep.file.isin(old) & (ep.resting == True)]          # noqa: E712
    M = np.load(R / "data" / "meshes.npz", allow_pickle=False)
    coms = dict(zip(M["keys"].tolist(), M["com"].astype(np.float64)))
    rows = []
    for (ds, key), g in ep.groupby(["dataset", "key"]):
        z = np.load(R / "data" / ds / f"{key}.npz", allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        for e in g.itertuples():
            s = scene_stats(z, meta, e, coms)
            if s is None:
                continue
            rows.append(dict(file=e.file, dataset=ds, object=e.object, task=e.task, mesh=e.mesh, **s))
    v = pd.DataFrame(rows)
    ok = v[v.lift_cm >= LIFT_MIN * 100]
    print(f"ung vien: {len(ep)} doan test 1 tay nam yen (bo 30 cu) -> {len(v)} co chuyen dong -> {len(ok)} dat dieu kien;"
          f" theo dataset {ok.dataset.value_counts().to_dict()}")
    rng = np.random.default_rng(a.seed)
    pick = []
    for ds, n in QUOTA.items():
        d = ok[ok.dataset == ds]
        grp = np.where(d.dataset == "arctic", "arctic/" + d.object.astype(str), d.mesh.astype(str))
        groups = list(dict.fromkeys(grp))
        rng.shuffle(groups)
        pools = {gname: list(rng.permutation(d.file[grp == gname].to_numpy())) for gname in groups}
        got = []
        while len(got) < n and any(pools.values()):
            for gname in groups:
                if pools[gname] and len(got) < n:
                    got.append(pools[gname].pop())
        pick += got
        print(f"  {ds}: {len(got)}/{n} canh, {len({grp[list(d.file).index(f)] for f in got})} vat")
    sel = ok.set_index("file").loc[pick].reset_index()
    sel.to_csv(out / "select.csv", index=False)
    (out / "names.txt").write_text("\n".join(pick) + "\n", encoding="utf8")
    print(sel[["dur_s", "lift_cm", "floor_mm", "floor_deg"]].describe().round(1).to_string())
    print("ghi", out / "names.txt")


if __name__ == "__main__":
    main()
