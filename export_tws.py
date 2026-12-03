"""Xuat du lieu rut gon cho thuc nghiem GWS / TWS tren PC (thu muc tws/): pose vat, diem cham hinh hoc cua tay, point
cloud + tinh chat khoi luong cua tung mesh, khung xuong / co tay, huong len cua the gioi.

    python export_tws.py --datasets taco arctic hot3d --workers 10      # -> ~/taskgrasp_ws/pc_export/

meshes.npz : keys (M,), pts / nrm (M, N_PTS, 3) he phan, com (M,3), inertia (M,3,3) quanh khoi tam / don vi khoi luong
             (vat dac deu), volume (M,) m^3, radius (M,) = khoang cach xa nhat tu khoi tam toi be mat (m).
             Khoi tam / quan tinh / the tich lay tu cac khoi loi CoACD (dung duoc ca voi mesh ho), bo qua phan chong.
<dataset>/<key>.npz : meta (json), part_T (n,P,4,4), splats tay (geo.npz, side >= 0), ext_contact (n,P) phan dang cham
             chac vat khac (vd dao - thot), oo_splats: Gaussian vat - vat (side -1, finger 6, tam / phap tuyen trong he
             cua phan duoc cham, moi conf; tu 15/11/2026, cho vung tac dong cua tws/inputs.py),
             joints (n,2,21,3) | robot khong xuat, wrist_T (n,2,4,4), cam_K / cam_X
             (camera ego the gioi -> camera, TACO / ARCTIC),
             hand_dist (n,2,P) float16 (tu 15/11/2026): khoang cach nho nhat tu 778 dinh MANO cua moi tay (0 trai,
             1 phai) toi mat phan vat (8192 diem mau cua pcd.npz, nen du toi da ~nua khoang cach diem), tran DIST_CAP.
             Dung cho tin hieu "tay o gan vat" cua tws/one_hand_v2.py, khong phu thuoc va cham mesh.
Checkpoint: moi chuoi xong ghi vao pc_export/export.partial.jsonl; chay lai dung lenh thi bo qua chuoi da xong
(--fresh de lam lai). File npz ghi qua file tam roi doi ten, nen khong co file do dang.
ego_video/<key>.mp4 : lien ket toi video ego TACO (tar -h de chep ve PC), xem --videos. meta.objects: danh sach vat, moi vat = cac phan + phan goc (ARCTIC: top + bottom,
             goc bottom); meta.up: huong len cua the gioi (TACO, ARCTIC, HOT3D Aria: +z; HOT3D Quest: +y, do tu du lieu).
"""
from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from contactsim import pcd as PC  # noqa: E402
from contactsim.assets import Asset  # noqa: E402
from contactsim.datasets import DATA, ROOT  # noqa: E402

CONTACTS, OUT = ROOT / "contacts", ROOT / "pc_export"
SPLAT = np.dtype([("t", "i4"), ("side", "i1"), ("seg", "i1"), ("finger", "i1"), ("part", "i1"), ("c", "f4", 3),
                  ("n", "f4", 3), ("conf", "f4"), ("sigma", "f4"), ("pen", "f4")])


DIST_CAP = 0.1                              # m: khoang cach tay - vat lon hon thi ghi DIST_CAP


def hand_part_dist(hands: list, part_T: np.ndarray, pts: list) -> np.ndarray:
    """(n, 2, P) khoang cach nho nhat tu dinh MANO moi tay (V (n,778,3) the gioi hoac None) toi diem mau mat phan vat
    (he phan). Loc truoc bang hinh cau bao: khung xa hon DIST_CAP thi bo qua."""
    n, P = part_T.shape[:2]
    out = np.full((n, 2, P), DIST_CAP, np.float32)
    for k in range(P):
        S = np.asarray(pts[k], np.float64)
        tree, c0 = cKDTree(S), S.mean(0)
        r0 = np.linalg.norm(S - c0, axis=1).max()
        R, t = part_T[:, k, :3, :3].astype(np.float64), part_T[:, k, :3, 3].astype(np.float64)
        cw = np.einsum("nij,j->ni", R, c0) + t
        for s, V in enumerate(hands):
            if V is None:
                continue
            V = V.astype(np.float64)
            ch = V.mean(1)
            rh = np.linalg.norm(V - ch[:, None], axis=2).max(1)
            near = np.flatnonzero(np.linalg.norm(ch - cw, axis=1) - rh - r0 < DIST_CAP)
            if not len(near):
                continue
            Vp = np.einsum("nji,nvj->nvi", R[near], V[near] - t[near, None])
            d, _ = tree.query(Vp.reshape(-1, 3), distance_upper_bound=DIST_CAP)
            out[near, s, k] = np.minimum(d.reshape(len(near), -1).min(1), DIST_CAP)
    return out


def up_of(ds: str, name: str) -> list[float]:
    if ds == "hot3d" and (DATA / "hot3d/sequences" / name / "device.txt").read_text().strip() == "quest":
        return [0.0, 1.0, 0.0]
    return [0.0, 0.0, 1.0]


def mass_props(key: str) -> dict:
    """Vat dac deu: the tich, khoi tam, quan tinh / don vi khoi luong tu hop cac khoi loi CoACD."""
    a = Asset(key)
    vol, mom1, J = 0.0, np.zeros(3), np.zeros((3, 3))
    for h in a.hulls:
        m = trimesh.convex.convex_hull(h)
        v = abs(m.volume)
        if v < 1e-12:
            continue
        c = m.center_mass
        Ic = m.moment_inertia * (v / max(m.mass, 1e-12))            # trimesh: mat do 1 -> quan tinh voi khoi luong = v
        vol += v
        mom1 += v * c
        J += Ic + v * (np.dot(c, c) * np.eye(3) - np.outer(c, c))   # dich ve goc he phan
    com = mom1 / vol
    I = J - vol * (np.dot(com, com) * np.eye(3) - np.outer(com, com))
    pts, nrm = PC.cloud(key)
    return dict(pts=pts, nrm=nrm, com=com, inertia=I / vol, volume=vol,
                radius=float(np.linalg.norm(pts - com, axis=1).max()))


def objects_of(ds: str, meta: dict) -> list[dict]:
    if ds == "arctic":
        return [dict(name=Path(meta["name"]).name.split("_")[0], parts=[0, 1], base=1, role="")]
    if ds == "taco":
        verb, tool, target = meta["name"].split("/")[0].strip("()").split(", ")
        cat = {"tool": tool, "target": target}
        return [dict(name=cat[p["name"]], parts=[k], base=k, role=p["name"]) for k, p in enumerate(meta["parts"])]
    return [dict(name=p["name"], parts=[k], base=k, role="") for k, p in enumerate(meta["parts"])]


def task_of(ds: str, meta: dict) -> str:
    if ds == "taco":
        return meta["name"].split("/")[0].strip("()").split(", ")[0]
    if ds == "arctic":
        return "arctic_" + Path(meta["name"]).name.split("_")[1]
    return "hot3d"


def export(args):
    ds, key = args
    d = CONTACTS / ds / key
    try:
        meta = json.load(open(d / "meta.json"))
        g = np.load(d / "geo.npz")["splats"]
        sp = g[g["side"] >= 0]
        s = np.zeros(len(sp), SPLAT)
        for f in SPLAT.names:
            s[f] = sp[f]
        ext = np.zeros((meta["frames"], len(meta["parts"])), bool)     # phan dang cham vat khac (cham chac)
        oo = g[(g["side"] < 0) & (g["conf"] >= 0.5)]
        ext[oo["t"], oo["part"]] = True
        oa = g[g["side"] < 0]                                         # moi Gaussian vat - vat (vung tac dong)
        o = np.zeros(len(oa), SPLAT)
        for f in SPLAT.names:
            o[f] = oa[f]
        cz = np.load(d / "contacts.npz")
        arr = dict(part_T=cz["part_T"], splats=s, ext_contact=ext, oo_splats=o)
        if (d / "pcd.npz").exists():
            z = np.load(d / "pcd.npz")
            if "hand_left" in cz.files or "hand_right" in cz.files:     # MANO (robot V2D khong co)
                hands = [cz[f"hand_{sd}"] if f"hand_{sd}" in cz.files else None for sd in ("left", "right")]
                pts = [z[f"pts_{k}"] for k in range(arr["part_T"].shape[1])]
                arr["hand_dist"] = hand_part_dist(hands, arr["part_T"], pts).astype(np.float16)
            arr["wrist_T"] = z["wrist_T"]
            if "joints" in z.files:
                arr["joints"] = z["joints"].astype(np.float16)
            if "cam_X" in z.files:                              # camera ego (the gioi -> camera) cho anh ego tren PC
                arr["cam_K"], arr["cam_X"] = z["cam_K"], z["cam_X"]
        m = dict(dataset=ds, key=key, name=meta["name"], fps=meta["fps"], frames=meta["frames"],
                 parts=[dict(name=p["name"], mesh_key=p["mesh_key"]) for p in meta["parts"]],
                 objects=objects_of(ds, meta), task=task_of(ds, meta), up=up_of(ds, meta["name"]))
        (OUT / ds).mkdir(parents=True, exist_ok=True)
        tmp = OUT / ds / f"{key}.tmp.npz"
        np.savez_compressed(tmp, meta=json.dumps(m, ensure_ascii=False), **arr)
        os.replace(tmp, OUT / ds / f"{key}.npz")
        return [ds, key], [p["mesh_key"] for p in meta["parts"]], None
    except Exception as e:  # noqa: BLE001
        return [ds, key], [], f"{ds}/{key}: {type(e).__name__}: {e}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["taco", "arctic", "hot3d"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--videos", action="store_true", help="tao ego_video/<key>.mp4 lien ket toi video ego TACO")
    ap.add_argument("--fresh", action="store_true", help="bo checkpoint export.partial.jsonl, lam lai tu dau")
    args = ap.parse_args()
    if args.videos:
        from contactsim.datasets import seq_key
        (OUT / "ego_video").mkdir(parents=True, exist_ok=True)
        n = 0
        for v in (DATA / "taco/Egocentric_RGB_Videos").glob("*/*/color.mp4"):
            link = OUT / "ego_video" / f"{seq_key(f'{v.parent.parent.name}/{v.parent.name}')}.mp4"
            if not link.exists():
                link.symlink_to(v)
            n += 1
        print(f"{n} video ego", flush=True)
    jobs = [(ds, p.name) for ds in args.datasets for p in sorted((CONTACTS / ds).iterdir())
            if (p / "geo.npz").exists() and (p / "meta.json").exists()]
    OUT.mkdir(parents=True, exist_ok=True)
    part = OUT / "export.partial.jsonl"
    cfg = dict(datasets=args.datasets, version="oo_splats+hand_dist")
    keys, errs, done = set(), [], set()
    if part.exists() and not args.fresh:
        lines = [json.loads(x) for x in part.read_text().splitlines() if x.strip()]
        if lines and lines[0].get("_config") == cfg:
            for x in lines[1:]:
                done.add(tuple(x["job"]))
                keys |= set(x["meshes"])
                if x["err"]:
                    errs.append(x["err"])
            print(f"tiep tuc tu checkpoint: {len(done)} chuoi da xong", flush=True)
    if not done:
        part.write_text(json.dumps({"_config": cfg}) + "\n")
    todo_jobs = [j for j in jobs if tuple(j) not in done]
    print(f"{len(jobs)} chuoi, con {len(todo_jobs)}", flush=True)
    with open(part, "a") as fp, Pool(args.workers) as pool:
        for i, (job, ks, e) in enumerate(pool.imap_unordered(export, todo_jobs, chunksize=4)):
            keys |= set(ks)
            if e:
                errs.append(e)
            fp.write(json.dumps(dict(job=job, meshes=ks, err=e)) + "\n")
            fp.flush()
            os.fsync(fp.fileno())
            if (i + 1) % 200 == 0 or i + 1 == len(todo_jobs):
                print(f"  {i + 1}/{len(todo_jobs)}", flush=True)
        old = dict(np.load(OUT / "meshes.npz", allow_pickle=False)) if (OUT / "meshes.npz").exists() else {}
        have = set(old.get("keys", np.array([], str)).tolist())
        todo = sorted(keys - have)
        props = pool.map(mass_props, todo)
    rows = {k: {f: old[f][i] for f in old if f != "keys"} for i, k in enumerate(old.get("keys", []))}
    rows.update(dict(zip(todo, props)))
    ks = sorted(rows)
    np.savez_compressed(OUT / "meshes.tmp.npz", keys=np.array(ks), **{f: np.stack([rows[k][f] for k in ks]) for f in
                                                                      ("pts", "nrm", "com", "inertia", "volume", "radius")})
    os.replace(OUT / "meshes.tmp.npz", OUT / "meshes.npz")
    part.unlink(missing_ok=True)
    print(f"{len(jobs) - len(errs)} chuoi, {len(ks)} mesh ({len(todo)} moi), loi {len(errs)}", *errs[:5], sep="\n")
    print("XONG", flush=True)
