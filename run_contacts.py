"""Pipeline diem cham tay-vat tu GT: tai san vat (CoACD) -> MuJoCo kinematic -> Gaussian tren mesh vat -> luu.

    python run_contacts.py --dataset taco --workers 10            # --match cut --limit 5 --force
    python run_contacts.py --dataset arctic --workers 10

Ket qua ~/taskgrasp_ws/contacts/<dataset>/<key>/:
  contacts.npz : contacts (diem MuJoCo), splats (Gaussian), hand_<side> (N,778,3 f16), hand_faces, part_T (N,P,4,4),
                 acc_conf_<k>, acc_f_<k> (kenh x dinh mesh hien thi phan k), ego_K / ego_X (TACO)
  meta.json    : thong tin chuoi, tham so, chi so kiem tra chat luong, thoi gian
<dataset>/summary.csv : mot dong / chuoi.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from contactsim import splats as S  # noqa: E402
from contactsim.assets import Asset, build  # noqa: E402
from contactsim.datasets import DATA, LOADERS, ROOT, seq_key  # noqa: E402
from contactsim.hands import PARTS, SIDES  # noqa: E402
from contactsim.sim import HAND_MARGIN, OBJ_MARGIN, Scene  # noqa: E402

OUT = ROOT / "contacts"
HELD_CONF = 0.5


def mesh_keys(dataset: str, name: str) -> list[str]:
    if dataset == "taco":
        return [f"taco/{f.stem.split('_')[1]}" for f in (DATA / "taco/Object_Poses" / name).glob("*.npy")]
    if dataset == "v2d":
        return [p.mesh_key for p in LOADERS["v2d"][1](name).parts]
    if dataset == "hot3d":
        meta = json.load(open(DATA / "hot3d/sequences" / name / "ground_truth/metadata.json"))
        return [f"hot3d/{u}" for u in meta["object_uids"]]
    obj = Path(name).name.split("_")[0]
    return [f"arctic/{obj}_top", f"arctic/{obj}_bottom"]


def _build(key):
    try:
        t = time.time()
        build(key)
        return key, round(time.time() - t, 1), None
    except Exception as e:  # noqa: BLE001
        return key, 0, repr(e)


def qa(seq, c, sp, assets) -> dict:
    q = dict(rigid_err_mm_p95={s: round(float(np.percentile(seq.hands[s].rigid_err, 95)) * 1e3, 2)
                               for s in SIDES} if seq.hands else None)
    hs = sp[sp["side"] >= 0]
    for s, side in enumerate(SIDES):
        for k, p in enumerate(seq.parts):
            x = hs[(hs["side"] == s) & (hs["part"] == k) & (hs["conf"] >= HELD_CONF)]
            q[f"contact_frac_{side}_{p.name}"] = {f: round(len(np.unique(x["t"][x["finger"] == i])) / seq.n, 3)
                                                  for i, f in enumerate(PARTS)}
    hc = c[c["side"] >= 0]
    q["pen_mm_p95"] = round(float(-np.percentile(hc["dist"], 5)) * 1e3, 2) if len(hc) else 0.0
    q["pen_mm_max"] = round(float(-hc["dist"].min()) * 1e3, 2) if len(hc) else 0.0
    oc = c[(c["side"] < 0) & (c["dist"] < OBJ_MARGIN)]
    q["object_object_touch_frac"] = round(len(np.unique(oc["t"])) / seq.n, 3)
    q["splats_per_frame"] = round(len(hs) / seq.n, 2)
    q["assets"] = {p.name: assets[p.mesh_key].meta for p in seq.parts}
    return q


def process(args):
    dataset, name, force, backend = args
    _, load = LOADERS[dataset]
    try:
        import torch
        torch.set_num_threads(1)
        out = OUT / dataset / seq_key(name)
        if (out / "meta.json").exists() and not force:
            return json.load(open(out / "meta.json"))
        t0 = time.time()
        seq = load(name)
        assets = {p.mesh_key: Asset(p.mesh_key) for p in seq.parts}
        t1 = time.time()
        scene = Scene(seq, assets)
        t2 = time.time()
        c = scene.replay_warp() if backend == "warp" else scene.replay()
        t3 = time.time()
        sp = S.make_splats(c, seq, assets, scene.seg_finger)
        acc_c = S.accumulate(sp, seq, assets, "conf")
        acc_f = S.accumulate(sp, seq, assets, "f")
        t4 = time.time()
        out.mkdir(parents=True, exist_ok=True)
        arr = dict(contacts=c, splats=sp, part_T=np.stack([p.T for p in seq.parts], 1).astype(np.float32))
        if seq.hands:
            arr["hand_faces"] = seq.hands["right"].faces.astype(np.int32)
            for s in SIDES:
                arr[f"hand_{s}"] = seq.hands[s].verts.astype(np.float16)
                arr[f"hand_seg_{s}"] = seq.hands[s].seg.astype(np.int8)
        if seq.robot:                                     # tay robot: mesh hinh theo body + pose body moi khung
            T, side, meshes = scene.robot_visual()
            arr.update(robot_body_T=T, robot_body_side=side.astype(np.int8),
                       robot_mesh_body=np.array([b for b, _, _ in meshes], np.int16),
                       robot_mesh_nv=np.array([len(v) for _, v, _ in meshes]),
                       robot_mesh_nf=np.array([len(f) for _, _, f in meshes]),
                       robot_mesh_v=np.concatenate([v for _, v, _ in meshes]).astype(np.float32),
                       robot_mesh_f=np.concatenate([f for _, _, f in meshes]).astype(np.int32))
        for k in acc_c:
            arr[f"acc_conf_{k}"], arr[f"acc_f_{k}"] = acc_c[k].astype(np.float16), acc_f[k].astype(np.float16)
        if seq.ego:
            arr["ego_K"], arr["ego_X"] = seq.ego["K"], seq.ego["X"].astype(np.float32)
        np.savez_compressed(out / "contacts.npz", **arr)
        meta = dict(dataset=dataset, name=name, key=seq.key, fps=seq.fps, frames=seq.n,
                    parts=[dict(name=p.name, mesh_key=p.mesh_key) for p in seq.parts], channels=S.CHANNELS,
                    hand="robot" if seq.robot else "mano", seg_names=list(scene.seg_names), extra={
                        k: v for k, v in seq.extra.items() if isinstance(v, str)},
                    ego_video=seq.ego["video"] if seq.ego else None,
                    params=dict(mode="kinematic", backend=backend, hand_margin_m=HAND_MARGIN, obj_margin_m=OBJ_MARGIN,
                                sigma_min_m=S.SIGMA_MIN, sigma_max_m=S.SIGMA_MAX, sigma_max_palm_m=S.SIGMA_MAX_PALM,
                                tau_gap_m=S.TAU_GAP, k_soft_N_per_m=S.K_SOFT, gate=S.GATE),
                    qa=qa(seq, c, sp, assets), n_contacts=len(c), n_splats=len(sp),
                    seconds=dict(load=round(t1 - t0, 2), build=round(t2 - t1, 2), sim=round(t3 - t2, 2),
                                 splat=round(t4 - t3, 2)))
        json.dump(meta, open(out / "meta.json", "w"), indent=1, ensure_ascii=False)
        return meta
    except Exception:  # noqa: BLE001
        return dict(dataset=dataset, name=name, error=traceback.format_exc())


def summary_row(m: dict) -> dict:
    if "error" in m:
        return dict(name=m["name"], error=m["error"].strip().splitlines()[-1])
    q = m["qa"]
    r = dict(name=m["name"], frames=m["frames"], splats=m["n_splats"], splats_per_frame=q["splats_per_frame"],
             pen_mm_p95=q["pen_mm_p95"], pen_mm_max=q["pen_mm_max"], obj_obj_touch=q["object_object_touch_frac"],
             rigid_err_mm_R=(q["rigid_err_mm_p95"] or {}).get("right"), sim_s=m["seconds"]["sim"])
    for side in SIDES:
        p0 = m["parts"][0]["name"]
        r[f"{side}_{p0}_any"] = max(q[f"contact_frac_{side}_{p0}"].values())
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(LOADERS), required=True)
    ap.add_argument("--match", default="", help="chi chay chuoi co chua chuoi nay")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--backend", choices=["cpu", "warp"], default="cpu",
                    help="warp = MuJoCo Warp tren GPU (kinematic: CPU da du nhanh, GPU loi ~2x)")
    ap.add_argument("--assets-only", action="store_true", help="TACO: dung truoc tai san moi vat trong Object_Poses")
    args = ap.parse_args()
    lister, _ = LOADERS[args.dataset]
    names = [n for n in lister() if args.match in n]
    if args.limit:
        names = names[:args.limit]
    keys = sorted({k for n in names for k in mesh_keys(args.dataset, n)})
    if args.assets_only:
        names = []
        keys = sorted({f"taco/{f.stem.split('_')[1]}" for f in (DATA / "taco/Object_Poses").glob("*/*/*.npy")})
    print(f"{len(names)} chuoi, {len(keys)} mesh vat", flush=True)
    with Pool(args.workers) as pool:
        for k, sec, err in pool.imap_unordered(_build, keys):
            print(f"  tai san {k}: {'LOI ' + err if err else f'{sec} s'}", flush=True)
        rows = []
        t = time.time()
        for i, m in enumerate(pool.imap_unordered(process, [(args.dataset, n, args.force, args.backend) for n in names])):
            rows.append(summary_row(m))
            print(f"[{i + 1}/{len(names)}] {m['name']}: " + ("LOI " + rows[-1]["error"] if "error" in m else
                  f"{m['frames']} khung, {m['n_splats']} gaussian, sim {m['seconds']['sim']} s"), flush=True)
    (OUT / args.dataset).mkdir(parents=True, exist_ok=True)
    cols = sorted({k for r in rows for k in r}, key=lambda k: (k != "name", k))
    with open(OUT / args.dataset / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    print(f"XONG {len(rows)} chuoi trong {time.time() - t:.0f} s", flush=True)
