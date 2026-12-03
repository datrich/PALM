"""Baseline #4: GCNGrasp (Murali et al., CoRL 2020 - TaskGrasp), MA + TRONG SO CHINH THUC, khong huan luyen lai.

GCNGrasp cham tung grasp ung vien theo (nhiem vu, lop vat) qua do thi tri thuc. Duong di du lieu cua ho:
regularize_pc_point_count -> tru trung binh -> diem dieu khien gripper get_gripper_control_points -> pc_normalize -> co
latent 0/1 -> extract_subgraph + canh nguoc. DO THI DUNG Y NHU collate_fn LUC TRAIN (GCNLoader.py): moi grasp mot ban sao
do thi (offset), CANH HAI CHIEU lop vat <-> nut grasp, latent 1 o nut nhiem vu / lop vat / nut grasp.
LUU Y: gcngrasp/infer.py cua ho THIEU canh lop vat <-> nut grasp (nut grasp co lap) -> logit am rat lon, xac suat ~0 cho
moi grasp ke ca tren sample_data cua ho (da kiem 16/11/2026); them canh nhu luc train thi xac suat phan hoa hop ly
(sample_data: spatula/scoop 0.74-0.95, pan/saute 0.19-0.90).
  - Checkpoint: tach theo VAT (split_mode o, idx 0) = kich ban "vat chua thay" (vat cua ta deu moi voi ho).
  - Ung vien: DUNG tap ung vien kinematic cua cau noi cho planner hinh hoc / iTuP (gripper_bridge.candidates voi cung
    hat giong) -> ba cach chi khac tieu chi chon. Tu the cua ta (c, u, a) -> grasp 4x4 cua ho: truc x = huong tiep
    can (cuong o x am), truc y = truc kep (ngon o y = +-0.07), goc = giua hai ngon -> R = [a, u, a x u], t = c.
  - Nhiem vu / lop vat cua ta -> nut do thi qua bang anh xa (tws/ext_gcngrasp_map.json); doan khong anh xa duoc thi
    ghi gcn_mapped = 0 va bo qua (bao ti le phu).
Dau ra: cot br_gcn_<gripper>_* nhu cau noi (+ gcn_prob, gcn_mapped). Dung:
  CUDA_VISIBLE_DEVICES=1 python -m tws.ext_gcngrasp --items <goi mau> --out <.../eval_ext_gcn>
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from tws import ext_common as X
from tws import gripper_bridge as GB

REPO = Path(os.environ.get("TG_REPO", Path.home() / "ros2_ws/taskgrasp_train/baselines/repos/TaskGrasp"))
MAP = Path(__file__).with_name("ext_gcngrasp_map.json")


def load_model_compat(cfg, device="cuda"):
    """Nhu infer.load_model cua ho, them doi ten khoa PyG 1.5 (ban ho dung) -> PyG 2.5: GCNConv 'convs.i.weight'
    (vao, ra) -> 'convs.i.lin.weight' (ra, vao) = chuyen vi; BatchNorm 'batch_norms.i.*' -> 'batch_norms.i.module.*'.
    Phep tinh giong het; nap strict=True de chac khop du moi tham so."""
    import pickle
    import re
    import torch
    from models.gcn import GCNGrasp
    with open(os.path.join(cfg.base_dir, "knowledge_graph", cfg.graph_data_path, "graph_data.pkl"), "rb") as fh:
        graph, _ = pickle.load(fh)
    model = GCNGrasp(cfg)
    model.build_graph_embedding(graph)
    w = torch.load(cfg.weight_file, map_location="cpu")["state_dict"]
    for k in ("class_embedding.weight", "task_embedding.weight"):      # nhu ban goc (tuong thich nguoc)
        w.pop(k, None)
    target, new, renamed = model.state_dict(), {}, 0
    for k, v in w.items():
        m1 = re.match(r"(gcn\.convs\.\d+)\.weight$", k)
        m2 = re.match(r"(gcn\.batch_norms\.\d+)\.(.+)$", k)
        if k in target:
            new[k] = v
        elif m1 and f"{m1.group(1)}.lin.weight" in target:
            new[f"{m1.group(1)}.lin.weight"], renamed = v.t().contiguous(), renamed + 1
        elif m2 and f"{m2.group(1)}.module.{m2.group(2)}" in target:
            new[f"{m2.group(1)}.module.{m2.group(2)}"], renamed = v, renamed + 1
        else:
            new[k] = v
    model.load_state_dict(new, strict=True)
    print(f"nap trong so GCNGrasp: {len(new)} tensor, doi ten {renamed} (PyG 1.5 -> 2.5)", flush=True)
    return model.to(device).eval(), graph


def score_batch(model, cfg, grasps, pc_obj, pc_mean, e, V, task_gid, cls_gid, pc_normalize, ctrl, chunk=8):
    """Xac suat "hop nhiem vu" cho cac grasp 4x4 (he G), dung y nhu collate_fn luc train (lo `chunk` grasp)."""
    import torch
    out = []
    for s in range(0, len(grasps), chunk):
        gs, pcs = grasps[s:s + chunk], []
        for g in gs:
            g = g.copy()
            g[:3, 3] -= pc_mean
            gpc = (g @ ctrl.T).T[:, :3]
            x = np.concatenate([pc_obj, gpc], 0)
            lat = np.concatenate([np.zeros(len(pc_obj)), np.ones(len(gpc))])[:, None]
            x, _ = pc_normalize(x, g, pc_scaling=cfg.pc_scaling)
            pcs.append(np.concatenate([x, lat], 1))
        Bn = len(gs)
        E = np.concatenate([e + b * V for b in range(Bn)], 1)
        ge = np.array([[cls_gid + b * V, V * Bn + b] for b in range(Bn)]).T
        E = np.concatenate([E, ge, ge[::-1]], 1)
        latent = np.zeros(V * Bn)
        for b in range(Bn):
            latent[task_gid + b * V] = latent[cls_gid + b * V] = 1
        latent = np.concatenate([latent, np.ones(Bn)])
        with torch.no_grad():
            lg = model(torch.tensor(np.stack(pcs)).float().cuda(), torch.tensor(np.tile(np.arange(V), Bn)).cuda(),
                       torch.tensor(latent)[:, None].float().cuda(), torch.tensor(E).long().cuda())
        out.append(torch.sigmoid(lg.reshape(-1)).cpu().numpy())
    return np.concatenate(out).tolist()


def to_their_grasp(gr: dict) -> np.ndarray:
    """Ket qua gripper_bridge.close -> grasp 4x4 theo quy uoc TaskGrasp (x = tiep can, y = truc kep, z = x cross y)."""
    a, u = gr["ez"], gr["ex"]
    T = np.eye(4)
    T[:3, :3] = np.stack([a, u, np.cross(a, u)], 1)
    T[:3, 3] = gr["center"]
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cfg", default="cfg/eval/gcngrasp/gcngrasp_split_mode_o_split_idx_0_.yml")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--names", default=None, help="tep ten doan (moi dong mot ten): chi chay cac doan nay")
    ap.add_argument("--keep-pose", action="store_true", help="luu tu the grasp da chon (mo phong)")
    a = ap.parse_args()
    names = set(Path(a.names).read_text(encoding="utf8").split()) if a.names else None
    sys.path[:0] = [str(REPO), str(REPO / "gcngrasp")]
    import torch
    from networkx import convert_node_labels_to_integers
    from config import get_cfg_defaults
    from data.GCNLoader import extract_subgraph
    from data.SGNLoader import pc_normalize
    from geometry_utils import regularize_pc_point_count
    from visualize import get_gripper_control_points
    cfg = get_cfg_defaults()
    cfg.merge_from_file(str(REPO / a.cfg))
    cfg.base_dir = str(REPO / "data")
    exp = REPO / "checkpoints" / cfg.weight_file
    w = os.listdir(exp / "weights")
    assert len(w) == 1
    cfg.weight_file = str(exp / "weights" / w[0])
    cfg.freeze()
    model, graph = load_model_compat(cfg)
    graph_idx = convert_node_labels_to_integers(graph)
    name2idx = {e: i for i, e in enumerate(list(graph.nodes))}
    V = len(list(graph_idx))
    mp = json.loads(MAP.read_text(encoding="utf8"))
    ctrl = get_gripper_control_points()
    run = X.Runner(a.out)
    n = 0
    for it in X.iter_items(a.items):
        if names is not None and it["name"] not in names:
            continue
        if a.limit and n >= a.limit:
            break
        n += 1
        if not run.todo(it["name"]):
            continue
        task = mp["task"].get(f'{it["dataset"]}/{it["task"]}') or mp["task"].get(it["dataset"])
        cls = mp["object"].get(f'{it["dataset"]}/{it["object"]}')
        tkey = f'{it["dataset"]}/{it["task"]}' if f'{it["dataset"]}/{it["task"]}' in mp["task"] else it["dataset"]
        approx = tkey in mp["approx"] or f'{it["dataset"]}/{it["object"]}' in mp["approx"]
        row = dict(file=it["name"], dataset=it["dataset"], task=it["task"], object=it["object"],
                   gcn_task=task or "", gcn_class=cls or "", gcn_mapped=float(bool(task and cls)),
                   gcn_approx=float(approx))
        y = it["y"]
        row["br_gt_valid"] = float(y[:, 0].max() >= 0.2 and y[:, 1].max() >= 0.2)
        if not row["gcn_mapped"] or task not in name2idx or cls not in name2idx:
            row["gcn_mapped"] = 0.0
            run.write(row)
            continue
        task_gid, cls_gid = name2idx[task], name2idx[cls]
        G_s = extract_subgraph(graph_idx, cls_gid, task_gid)
        e = np.array(list(G_s.edges)).T
        if cfg.include_reverse_relations:
            e = np.concatenate([e, e[::-1]], axis=1)
        seed = zlib.crc32(it["name"].encode())
        np.random.seed(seed)                                  # regularize_pc_point_count lay mau ngau nhien
        pc_in = regularize_pc_point_count(it["pts"].copy(), cfg.num_points, use_farthest_point=False)
        pc_mean = pc_in[:, :3].mean(axis=0)
        pc_obj = pc_in[:, :3] - pc_mean
        z_sup = float(it["pts"][:, 2].min())
        all_idx = np.arange(len(it["pts"]))
        for gi, (gname, g) in enumerate(GB.GRIPPERS.items()):
            rg = np.random.default_rng([seed, gi, GB.METHODS.index("geo")])   # = ung vien cua geo / itup
            cands = GB.candidates(it["pts"], GB.seed_lines(it["pts"], it["nrm"], all_idx, all_idx, rg), g, z_sup)
            k = f"br_gcn_{gname}"
            if not cands:
                row.update({f"{k}_found": 0.0, f"{k}_feas": 0.0, f"{k}_nstar": np.nan, f"{k}_dh": np.nan,
                            f"{k}_width": np.nan, f"{k}_drift": np.nan})
                continue
            probs = score_batch(model, cfg, [to_their_grasp(gr) for gr in cands], pc_obj, pc_mean, e, V, task_gid,
                                cls_gid, pc_normalize, ctrl)
            best = cands[int(np.argmax(probs))]
            fe, ns = GB.score(best, it["tws"], it["L"])
            gt = it["pts"][(y >= 0.2).any(1)]
            dh = float(cKDTree(gt).query(np.r_[best["Pp"], best["Pm"]])[0].mean() * 1000) if len(gt) else np.nan
            row.update({f"{k}_found": 1.0, f"{k}_feas": fe, f"{k}_nstar": ns if np.isfinite(ns) else np.nan,
                        f"{k}_dh": dh, f"{k}_width": best["width"], f"{k}_drift": 0.0,
                        f"{k}_prob": max(probs), f"{k}_n": len(cands)})
            if a.keep_pose:
                row[f"{k}_pose"] = GB.pose_of(best)
        run.write(row)
        if n % 50 == 0:
            print(f"  {n} doan", flush=True)
    print("XONG", run.finish(), "doan", flush=True)


if __name__ == "__main__":
    main()
