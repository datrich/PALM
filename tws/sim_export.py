"""Xuat canh mo phong vat ly (Isaac Sim) cho mot tap con mau test: vat that (khoi loi CoACD + mesh hien thi) dat DUNG
he toa do cua mau (cung he voi dam may diem ma mo hinh / baseline thay), TWS cuc tri, khoi luong, va TU THE grasp ma
moi cach da chon (cau noi chay lai voi keep_pose; ket qua phai trung eval_bridge.csv).

He cua mau = Rz(goc) . (G - c_uoc): ContactSet (train=False) doi goc G ve khoi tam uoc luong roi xoay quanh z mot goc
co dinh theo ten doan; ta ghi lai hai phep nay khi dung lai mau -> moi phan mesh: X = Rz . T(-c) . T_G[phan].
Khoi tam that = goc cua G (TWS tinh quanh do) -> trong he mau: Rz . (-c). Quan tinh: hop cac khoi loi (mat do deu).

Dau ra <out>/: items/<ten>.npz (hull_v, hull_off, disp_v, disp_f, com, inertia, tws (16, 6) = [F/m ; tau/(m L)],
L, z_table), poses.json {ten: {cach: {gripper: {pose, found, feas, nstar, dh}}}}, names.txt, select.csv, DONE.
Dung (3060, conda tg): python -m tws.sim_export --run m1_A3v3g05_f1_s0 --cgen cgen_A3v3_f1_s0 --n-per 10
"""
from __future__ import annotations

import argparse
import json
import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

from tws import contact_data as D
from tws import contact_physics as PH
from tws import gripper_bridge as GB
from tws import train_contact as T

ASSETS = Path(os.environ.get("PALM_DATASETS", Path.home() / "taskgrasp_ws")) / "contacts" / "assets"   # CoACD parts
MASS = 0.5
OUT = T.RUNS.parent / "sim"


def select(run: Path, n_per: int, seed: int = 0) -> list[str]:
    """n_per doan / bo du lieu (GT du hai kenh), xoay vong qua cac VAT (khoa chia fold) de da dang."""
    v = pd.read_csv(run / "eval_bridge.csv", usecols=["file", "dataset", "br_gt_valid"])
    v = v[v.br_gt_valid == 1]
    ep = pd.read_csv(T.RUNS.parent / "inputs_1tay" / "episodes.csv", usecols=["dataset", "file", "object", "mesh"])
    grp = dict(zip(ep.file, np.where(ep.dataset == "arctic", "arctic/" + ep.object.astype(str), ep["mesh"].astype(str))))
    v["group"] = v.file.map(grp)
    rng = np.random.default_rng(seed)
    out = []
    for ds in sorted(v.dataset.unique()):
        d = v[v.dataset == ds]
        groups = list(d.group.unique())
        rng.shuffle(groups)
        pools = {g: list(rng.permutation(d.loc[d.group == g, "file"].to_numpy())) for g in groups}
        pick = []
        while len(pick) < n_per and any(pools.values()):
            for g in groups:
                if pools[g] and len(pick) < n_per:
                    pick.append(pools[g].pop())
        out += pick
    return out


def rebuild(ds, i: int):
    """ds[i] + ghi lai phep doi goc / goc xoay ContactSet da dung."""
    rec = dict(shift=np.zeros(3), ang=0.0)
    I = D.I
    s0, r0 = I.shift_origin, I.rotate_z

    def shift(d, delta):
        rec["shift"] = np.asarray(delta, np.float64)
        return s0(d, delta)

    def rot(d, ang):
        rec["ang"] = float(ang)
        return r0(d, ang)

    I.shift_origin, I.rotate_z = shift, rot
    try:
        it = ds[i]
    finally:
        I.shift_origin, I.rotate_z = s0, r0
    return it, rec


def item_transforms(path: str, rec: dict) -> tuple[list, list, np.ndarray]:
    z = np.load(path)
    m = json.loads(str(z["meta"]))
    c, s = np.cos(rec["ang"]), np.sin(rec["ang"])
    Rz = np.eye(4)
    Rz[:2, :2] = [[c, -s], [s, c]]
    Tr = np.eye(4)
    Tr[:3, 3] = -rec["shift"]
    A = Rz @ Tr
    return m["mesh_keys"], [A @ X.astype(np.float64) for X in z["T_G"]], A[:3, 3].copy()   # com = A . 0


def mass_props(hulls: list, com: np.ndarray, mass: float) -> np.ndarray:
    """Ten-xo quan tinh (quanh com, he mau) cua hop cac khoi loi, mat do deu, tong khoi luong = mass."""
    Itot, vol = np.zeros((3, 3)), 0.0
    for h in hulls:
        m = trimesh.convex.convex_hull(h)
        if m.volume <= 0:
            continue
        d = m.center_mass - com
        Itot += m.moment_inertia + m.volume * (d @ d * np.eye(3) - np.outer(d, d))
        vol += m.volume
    return Itot * mass / vol


def ensure_faces(out: Path):
    """Them mat tam giac cho tung khoi loi (USD Mesh can topo; PhysX nau lai bao loi tu dinh): hull_v / hull_off
    thay bang dinh cua bao loi, them hull_f (chi so trong khoi) / hull_foff. Goi bo qua neu da co."""
    for f in sorted((out / "items").glob("*.npz")):
        z = dict(np.load(f, allow_pickle=False))
        if "hull_f" in z:
            continue
        off = z["hull_off"]
        hs = [trimesh.convex.convex_hull(z["hull_v"][s:e].astype(np.float64)) for s, e in zip(off[:-1], off[1:])]
        z.update(hull_v=np.concatenate([h.vertices for h in hs]).astype(np.float32),
                 hull_off=np.cumsum([0] + [len(h.vertices) for h in hs]),
                 hull_f=np.concatenate([h.faces for h in hs]).astype(np.int32),
                 hull_foff=np.cumsum([0] + [len(h.faces) for h in hs]))
        tmp = f.with_name(f.stem + ".tmp.npz")
        np.savez_compressed(tmp, **z)
        os.replace(tmp, f)


def pred_index(run: Path) -> dict:
    out = {}
    for f in sorted((run / "pred_test").glob("[0-9]*.npz")):
        z = np.load(f)
        for j, n in enumerate(z["names"]):
            out[str(n)] = (f, j)
    return out


def load_pred(idx: dict, name: str):
    f, j = idx[name]
    z = np.load(f)
    return z["preds"][j].astype(np.float64), int(z["hashes"][j]) & 0xFFFFFFFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="m1_A3v3g05_f1_s0")
    ap.add_argument("--cgen", default="cgen_A3v3_f1_s0")
    ap.add_argument("--n-per", type=int, default=10)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run, crun = T.RUNS / a.run, T.RUNS / a.cgen
    out = Path(a.out) if a.out else OUT / f"f{json.loads((run / 'config.json').read_text())['cfg']['fold']}"
    (out / "items").mkdir(parents=True, exist_ok=True)
    cfg, paths = T.load_run(run, None)
    ds = D.ContactSet(paths, cfg.data_cfg(), cfg.seed, train=False, extras=True)
    pos = {Path(p).stem: i for i, p in enumerate(paths)}
    names = select(run, a.n_per)
    (out / "names.txt").write_text("\n".join(names) + "\n", encoding="utf8")
    ref = pd.read_csv(run / "eval_bridge.csv").set_index("file")
    cref = pd.read_csv(crun / "eval_bridge.csv").set_index("file")
    pi, ci = pred_index(run), pred_index(crun)
    pf = out / "poses.json"
    poses = json.loads(pf.read_text(encoding="utf8")) if pf.exists() else {}
    rows = []
    for k, name in enumerate(names):
        if name in poses and "_row" in poses[name] and (out / "items" / f"{name}.npz").exists():
            rows.append(poses[name]["_row"])                  # da xuat (chay lai = tiep tuc)
            continue
        i = pos[name]
        it, rec = rebuild(ds, i)
        h = T.item_hash(it)
        p1, h1 = load_pred(pi, name)
        p2, h2 = load_pred(ci, name)
        assert h == h1 == h2, f"{name}: bam diem khac luc du doan"
        keys, Xs, com = item_transforms(paths[i], rec)
        hulls, disp_v, disp_f, surf = [], [], [], []
        nv = 0
        for key, X in zip(keys, Xs):
            z = np.load(ASSETS / f"{key}.npz")
            tf = lambda P: P.astype(np.float64) @ X[:3, :3].T + X[:3, 3]          # noqa: E731
            off = z["hull_off"]
            hulls += [tf(z["hull_v"][s:e]) for s, e in zip(off[:-1], off[1:])]
            disp_v.append(tf(z["disp_v"]))
            disp_f.append(z["disp_f"].astype(np.int64) + nv)
            nv += len(z["disp_v"])
            surf.append(tf(z["surf_p"]))
        surf = np.concatenate(surf)
        # kiem dat dung he: diem mo hinh thay (co nhieu D435) -> be mat vat that
        err = cKDTree(surf).query(it["pts"].astype(np.float64))[0] * 1e3
        tws = it["tws_full"][PH.extreme_samples(it["tws_full"], PH.MAX_TWS)]
        hv = np.concatenate(hulls)
        np.savez_compressed(out / "items" / f"{name}.npz", hull_v=hv.astype(np.float32),
                            hull_off=np.cumsum([0] + [len(x) for x in hulls]), disp_v=np.concatenate(disp_v).astype(np.float32),
                            disp_f=np.concatenate(disp_f).astype(np.int32), com=com, inertia=mass_props(hulls, com, MASS),
                            mass=MASS, tws=tws, L=float(it["L"]), z_table=float(hv[:, 2].min()),
                            pts=it["pts"].astype(np.float32), meta=json.dumps(ds.meta_of(i)))
        # tu the: cau noi cua ta (+ gt / geo / itup / direct) va ContactGen + cau noi; hat giong nhu physics_test
        seed = zlib.crc32(name.encode())
        args = (it["pts"].astype(np.float64), it["feat"][:, :3].astype(np.float64))
        rest = (it["y"].astype(np.float64), it["tws_full"], it["L"], seed)
        b1 = GB.bridge(*args, p1, *rest, keep_pose=True)
        b2 = GB.bridge(*args, p2, *rest, keep_pose=True)
        P = {}
        mism = 0
        for meth, src, b, rf in [(m, m, b1, ref) for m in GB.METHODS] + [("cgen", "pred", b2, cref)]:
            P[meth] = {}
            for g in GB.GRIPPERS:
                kk = f"br_{src}_{g}"
                r = dict(found=b[f"{kk}_found"], feas=b[f"{kk}_feas"], nstar=b[f"{kk}_nstar"], dh=b[f"{kk}_dh"],
                         pose=b.get(f"{kk}_pose"))
                old = rf.loc[name]
                same = (r["found"] == old[f"{kk}_found"] and abs(r["feas"] - old[f"{kk}_feas"]) < 1e-9
                        and (np.isnan(r["nstar"]) and np.isnan(old[f"{kk}_nstar"])
                             or abs(r["nstar"] - old[f"{kk}_nstar"]) < 1e-6 * max(1.0, abs(r["nstar"]))))
                mism += int(not same)
                P[meth][g] = {kx: (None if isinstance(vx, float) and np.isnan(vx) else vx) for kx, vx in r.items()}
        m = ds.meta_of(i)
        rows.append(dict(file=name, dataset=m["dataset"], task=m["task"], object=m["object"],
                         align_med_mm=round(float(np.median(err)), 2), align_p90_mm=round(float(np.percentile(err, 90)), 2),
                         n_hull=len(hulls), z_table=round(float(hv[:, 2].min()), 4), lech_eval_bridge=mism))
        P["_row"] = rows[-1]
        poses[name] = P
        tmp = pf.with_suffix(".tmp")
        tmp.write_text(json.dumps(poses), encoding="utf8")
        os.replace(tmp, pf)
        print(f"  {k + 1}/{len(names)} {name}: khop {rows[-1]['align_med_mm']} mm (p90 {rows[-1]['align_p90_mm']}), "
              f"{len(hulls)} khoi loi, lech so voi eval_bridge {mism}/18", flush=True)
    pd.DataFrame(rows).to_csv(out / "select.csv", index=False)
    ensure_faces(out)
    (out / "DONE").write_text(json.dumps(dict(run=a.run, cgen=a.cgen, n=len(names), mass=MASS)), encoding="utf8")
    print("XONG", out)


if __name__ == "__main__":
    main()
