"""Canh phat lai Isaac moi (docs/05 muc 13 quy tac 1, muc 7.4): Isaac-val tu cac doan VALIDATION cua mot fold, cung cach
chon va cung dinh dang voi tws.replay_select / tws.replay_export, nhung DO CAO THEO TRUC LEN THAT (meta["up"]; lỗi z cu
cua replay_select o docs/05 muc 10) va khong can contactsim / du doan M1 (khong ghi luoi MANO; sim_replay khong dung).

  select : doan 1 tay nam yen + pha mang >= 1 s (truc len that) + item co vung GT ngon cai va ngon khac -> <out>/select.csv
           quota theo dataset (mac dinh nhu replay50: HOT3D 31 / TACO 17 / ARCTIC 2), xoay vong theo vat, hat giong 0.
  export : items/<ten>.npz (khoi loi, com, quan tinh, m 0.5 kg, TWS, pts), traj/<ten>.npz (vat, co tay, khop; he mau),
           poses.json (cach 'gt' = cau noi tren vung GT, khong co tay), export.csv, names.txt, DONE.
Dung (PC, venv tws, trong task_grasp_data):
  python -m palm.grasp.replay_scenes select --fold 1 --part val --out <palm_grasp/sim/val50>
  python -m palm.grasp.replay_scenes export --fold 1 --part val --out <palm_grasp/sim/val50>
"""
from __future__ import annotations

import argparse
import json
import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from palm.grasp import gt_source as S
from palm.grasp.eval_analytic import REF_RUN, oracle
from tws import build as B
from tws import contact_data as D
from tws import contact_physics as PH
from tws import gripper_bridge as GB
from tws import replay_select as RS
from tws import sim_export as SE
from tws import train_contact as T

QUOTA = {"hot3d": 31, "taco": 17, "arctic": 2}


def scene_stats_up(z, meta, ep, coms) -> dict | None:
    """tws.replay_select.scene_stats nhung do cao = (c - c0) . up (khong phai truc z cua the gioi)."""
    up = np.asarray(meta["up"], np.float64)
    o = meta["objects"][int(ep.obj)]
    base = int(o["base"])
    key = meta["parts"][base]["mesh_key"]
    T_ = z["part_T"][:, base].astype(np.float64)
    fps = float(meta["fps"])
    t0, te = int(ep.t0), int(ep.t_end)
    c = T_[:, :3, :3] @ coms[key] + T_[:, :3, 3]
    dpos = np.linalg.norm(c[t0:te] - c[t0], axis=1)
    drot = RS.rot_deg(np.einsum("ji,njk->nik", T_[t0, :3, :3], T_[t0:te, :3, :3]))
    mv = np.flatnonzero((dpos > RS.LIFT_POS) | (drot > RS.LIFT_DEG))
    if not len(mv):
        return None
    h = (c[t0:te] - c[t0]) @ up
    upm = h >= RS.DOWN_M
    seg, k = None, 0
    while k < len(upm):
        if not upm[k]:
            k += 1
            continue
        e = k
        while e < len(upm) and upm[e]:
            e += 1
        if h[k:e].max() >= RS.LIFT_MIN and (e - k) >= RS.MIN_S * fps:
            seg = (k, e)
            break
        k = e
    if seg is None:
        return None
    a0 = seg[0]
    while a0 > 0 and h[a0 - 1] > 0.003:
        a0 -= 1
    tg = t0 + max(0, a0 - int(round(RS.PRE_S * fps)))
    te = min(t0 + seg[1], tg + int(round(RS.MAX_S * fps)))
    return dict(key=ep.key, hand=int(ep.hand), base=base, mesh_key=key, fps=fps, t0=t0, t_lift=t0 + int(mv[0]), t_g=tg,
                t_end=te, dur_s=round((te - tg) / fps, 2), lift_cm=round(float(h[tg - t0:te - t0].max()) * 100, 1))


def contact_set(fold: int, part: str, files: list | None = None):
    """files: danh sach ten doan bat ky (item chi phu thuoc ten doan + cau hinh du lieu, khong phu thuoc fold)."""
    cfg, paths = T.load_run(B.ROOT / REF_RUN[fold], None)
    if files is not None:
        ep = D.episodes(cfg.datasets)
        paths = ep[ep["file"].isin(set(files))]["path"].tolist()
    elif part == "nontest":
        ep = D.episodes(cfg.datasets)
        paths = ep[ep["group"].map(D.load_splits()["fold"]) != fold]["path"].tolist()
    elif part != "test":
        paths = D.select(D.episodes(cfg.datasets), D.load_splits(), fold, part)["path"].tolist()
    return D.ContactSet(paths, cfg.data_cfg(), cfg.seed, train=False, extras=True), paths


def cmd_select(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ep = S.episodes()
    ep = ep[S.part_mask(ep, a.fold, a.part) & (ep.resting == True)]          # noqa: E712
    M = np.load(B.DATA / "meshes.npz", allow_pickle=False)
    coms = dict(zip(M["keys"].tolist(), M["com"].astype(np.float64)))
    ds_, paths = contact_set(a.fold, a.part)
    pos = {Path(p).stem: i for i, p in enumerate(paths)}
    rows = []
    for (dsn, key), g in ep.groupby(["dataset", "key"]):
        z = np.load(B.DATA / dsn / f"{key}.npz", allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        for e in g.itertuples():
            s = scene_stats_up(z, meta, e, coms)
            if s is None:
                continue
            it = ds_[pos[e.file]]
            y = it["y"].astype(np.float64)
            if not (y[:, 0].max() >= PH.THR and y[:, 1].max() >= PH.THR):
                continue
            rows.append(dict(file=e.file, dataset=dsn, object=e.object, task=e.task, mesh=e.mesh, up=str(meta["up"]), **s))
    v = pd.DataFrame(rows)
    print(f"ung vien {len(ep)} doan nam yen -> {len(v)} co pha mang + vung GT; theo dataset {v.dataset.value_counts().to_dict()}")
    rng = np.random.default_rng(a.seed)
    pick = []
    for dsn, n in QUOTA.items():
        d = v[v.dataset == dsn]
        grp = np.where(d.dataset == "arctic", "arctic/" + d.object.astype(str), d.mesh.astype(str))
        groups = list(dict.fromkeys(grp))
        rng.shuffle(groups)
        pools = {gn: list(rng.permutation(d.file[grp == gn].to_numpy())) for gn in groups}
        got = []
        while len(got) < n and any(pools.values()):
            for gn in groups:
                if pools[gn] and len(got) < n:
                    got.append(pools[gn].pop())
        pick += got
        print(f"  {dsn}: {len(got)}/{n} canh, {len(set(grp[[list(d.file).index(f) for f in got]]))} vat")
    sel = v.set_index("file").loc[pick].reset_index()
    sel.to_csv(out / "select.csv", index=False)
    print(sel[["dur_s", "lift_cm"]].describe().round(1).to_string())


def export_one(ds_, paths, pos, row: dict, out: Path) -> dict:
    name = row["file"]
    i = pos[name]
    it, rec = SE.rebuild(ds_, i)
    keys, Xs, com = SE.item_transforms(paths[i], rec)
    zi = np.load(paths[i])
    m = json.loads(str(zi["meta"]))
    hulls, disp_v, disp_f, surf, nv = [], [], [], [], 0
    for key, X in zip(keys, Xs):
        za = np.load(SE.ASSETS / f"{key}.npz")
        tf = lambda P: P.astype(np.float64) @ X[:3, :3].T + X[:3, 3]          # noqa: E731
        off = za["hull_off"]
        hulls += [tf(za["hull_v"][s:e]) for s, e in zip(off[:-1], off[1:])]
        disp_v.append(tf(za["disp_v"]))
        disp_f.append(za["disp_f"].astype(np.int64) + nv)
        nv += len(za["disp_v"])
        surf.append(tf(za["surf_p"]))
    surf = np.concatenate(surf)
    err = cKDTree(surf).query(it["pts"].astype(np.float64))[0] * 1e3
    tws = it["tws_full"][PH.extreme_samples(it["tws_full"], PH.MAX_TWS)]
    hv = np.concatenate(hulls)
    tmp = out / "items" / f"{name}.tmp.npz"
    np.savez_compressed(tmp, hull_v=hv.astype(np.float32), hull_off=np.cumsum([0] + [len(x) for x in hulls]),
                        disp_v=np.concatenate(disp_v).astype(np.float32), disp_f=np.concatenate(disp_f).astype(np.int32),
                        com=com, inertia=SE.mass_props(hulls, com, SE.MASS), mass=SE.MASS, tws=tws, L=float(it["L"]),
                        z_table=float(hv[:, 2].min()), pts=it["pts"].astype(np.float32), meta=json.dumps(ds_.meta_of(i)))
    os.replace(tmp, out / "items" / f"{name}.npz")
    zs = np.load(B.DATA / m["dataset"] / f"{m['key']}.npz", allow_pickle=False)
    PT = zs["part_T"].astype(np.float64)
    t0 = int(row["t0"])
    assert t0 == int(m["t0"]), f"{name}: t0 lech"
    XG = zi["T_G"][0].astype(np.float64) @ np.linalg.inv(PT[t0, m["parts"][0]])
    c_, s_ = np.cos(rec["ang"]), np.sin(rec["ang"])
    A = np.eye(4)
    A[:2, :2] = [[c_, -s_], [s_, c_]]
    Tr = np.eye(4)
    Tr[:3, 3] = -rec["shift"]
    Bm = A @ Tr @ XG
    for k, X in zip(m["parts"], Xs):
        assert np.allclose(Bm @ PT[t0, k], X, atol=2e-4), f"{name}: he mau lech o phan {k}"
    fr = np.arange(t0, int(row["t_end"]))
    hand, base = int(row["hand"]), int(row["base"])
    tfp = lambda P: P @ Bm[:3, :3].T + Bm[:3, 3]             # noqa: E731
    Wr = np.einsum("ij,njk->nik", Bm, zs["wrist_T"][fr, hand].astype(np.float64))
    J = tfp(zs["joints"][fr, hand].astype(np.float64))
    obj_T = np.einsum("ij,njk->nik", Bm, PT[fr, base])
    i_g = int(row["t_g"]) - t0
    np.savez_compressed(out / "traj" / f"{name}.tmp.npz", fps=float(row["fps"]), frames=fr, i_g=i_g, B=Bm, obj_T=obj_T,
                        wrist_T=Wr, joints=J.astype(np.float32), mano_v=np.zeros((0, 778, 3), np.float32),
                        mano_f=np.zeros((0, 3), np.int32), hand=hand)
    os.replace(out / "traj" / f"{name}.tmp.npz", out / "traj" / f"{name}.npz")
    pts, nrm, y = it["pts"].astype(np.float64), it["feat"][:, :3].astype(np.float64), it["y"].astype(np.float64)
    seed = zlib.crc32(name.encode())
    P = {"gt": {}}
    for gi, (g, gg) in enumerate(GB.GRIPPERS.items()):
        r = oracle(pts, nrm, y, tws, float(it["L"]), gg, gi, seed)
        P["gt"][g] = None if r is None else dict(found=1.0, feas=r["feas"], nstar=None if not np.isfinite(r["nstar"])
                                                 else r["nstar"], dh=None, pose=GB.pose_of(r))
        if r is None:
            P["gt"][g] = dict(found=0.0, feas=0.0, nstar=None, dh=None, pose=None)
    P["_row"] = dict(file=name, dataset=m["dataset"], task=m["task"], object=m["object"], n_frames=len(fr), i_g=i_g,
                     align_med_mm=round(float(np.median(err)), 2), align_p90_mm=round(float(np.percentile(err, 90)), 2),
                     n_hull=len(hulls), z_table=round(float(hv[:, 2].min()), 4), item_hash=T.item_hash(it))
    return P


def cmd_select_clips(a):
    """Canh tu clip nhan thuc (docs/05 muc 7.4): doan mot tay khop clip (perc_source), nam yen, pha mang (truc len that)
    NAM TRONG cua so clip (co du lieu nhan thuc), item co vung GT. Khong quota: lay het."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ep = S.episodes().set_index("file", drop=False)
    M = np.load(B.DATA / "meshes.npz", allow_pickle=False)
    coms = dict(zip(M["keys"].tolist(), M["com"].astype(np.float64)))
    rows, cand = [], []
    for f in sorted(Path(a.perc).glob("*.npz")):
        z = np.load(f)
        e = str(z["episode"])
        if not e or e not in ep.index or not bool(ep.loc[e, "resting"]):
            continue
        m = json.loads(str(z["meta"]))
        fr = np.load(B.ROOT.parent / "palm_sim" / "clips" / f"{m['clip']}.npz")["frames"]
        cand.append((m["clip"], e, int(fr[0]), int(fr[-1]) + 1))
    files = [c[1] for c in cand]
    ds_, paths = contact_set(a.fold, a.part, files)
    pos = {Path(p).stem: i for i, p in enumerate(paths)}
    for clip, e, c0, c1 in cand:
        r = ep.loc[e]
        z = np.load(B.DATA / r.dataset / f"{r.key}.npz", allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        rr = r.copy()
        rr["t_end"] = min(int(r.t_end), c1)
        s = scene_stats_up(z, meta, rr, coms)
        if s is None or s["t_g"] < c0 + 5:                 # pha mang phai nam trong cua so clip (con du khung lam muot)
            continue
        y = ds_[pos[e]]["y"].astype(np.float64)
        if not (y[:, 0].max() >= PH.THR and y[:, 1].max() >= PH.THR):
            continue
        rows.append(dict(file=e, clip=clip, dataset=r.dataset, object=r.object, task=r.task, mesh=r.mesh,
                         up=str(meta["up"]), **s))
    v = pd.DataFrame(rows).drop_duplicates("file")
    v.to_csv(out / "select.csv", index=False)
    print(f"{len(cand)} clip co doan khop + nam yen -> {len(v)} canh; {v.dataset.value_counts().to_dict()}, "
          f"{v.mesh.nunique()} vat")
    print(v[["dur_s", "lift_cm"]].describe().round(1).to_string())


def cmd_export(a):
    out = Path(a.out)
    for d in ("items", "traj"):
        (out / d).mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(out / "select.csv")
    ds_, paths = contact_set(a.fold, a.part, sel["file"].tolist() if a.part == "files" else None)
    pos = {Path(p).stem: i for i, p in enumerate(paths)}
    pf = out / "poses.json"
    poses = json.loads(pf.read_text(encoding="utf8")) if pf.exists() else {}
    for k, r in enumerate(sel.to_dict("records")):
        if r["file"] in poses and (out / "items" / f"{r['file']}.npz").exists():
            continue
        poses[r["file"]] = export_one(ds_, paths, pos, r, out)
        tmp = pf.with_suffix(".tmp")
        tmp.write_text(json.dumps(poses), encoding="utf8")
        os.replace(tmp, pf)
        rr = poses[r["file"]]["_row"]
        print(f"  {k + 1}/{len(sel)} {r['file']}: {rr['n_frames']} khung, khop {rr['align_med_mm']} mm", flush=True)
    rows = [poses[n]["_row"] for n in sel.file if n in poses]
    pd.DataFrame(rows).to_csv(out / "export.csv", index=False)
    (out / "names.txt").write_text("\n".join(r["file"] for r in rows) + "\n", encoding="utf8")
    SE.ensure_faces(out)
    if len(rows) == len(sel):
        (out / "DONE").write_text(json.dumps(dict(fold=a.fold, part=a.part, n=len(rows), mass=SE.MASS)), encoding="utf8")
    print("XONG", len(rows), "/", len(sel), out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "export", "select_clips"])
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--part", default="val", choices=["val", "test", "nontest", "files"])
    ap.add_argument("--perc", default="", help="select_clips: thu muc perc_source")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"select": cmd_select, "export": cmd_export, "select_clips": cmd_select_clips}[a.cmd](a)


if __name__ == "__main__":
    main()
