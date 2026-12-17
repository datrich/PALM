"""Bước 4 (conda cgn): chọn tư thế gắp cho cách `ditto` theo bài DITTO (Sec. III-C; code DITTO công khai không có phần này).

  * Contact-GraspNet gốc (NVlabs, TensorFlow; checkpoint mặc định scene_test_2048_bs3_hor_sigma_001, forward_passes 1,
    z_range [0,2; 1,8]) trên đám mây điểm từ depth của camera live, segmap = mask vật đã warp của DITTO
    (warp_object_mask_onto_live_frame), local_regions + filter_grasps -> chỉ giữ grasp có điểm tiếp xúc trên vật.
  * Đổi grasp (frame gốc tay Panda: x = trục kẹp, z = hướng tiếp cận, điểm kẹp = gốc + 0,1034 m theo z) sang TCP
    UR5e + 2F-85 (z = tiếp cận, y = trục kẹp): T_tcp = T_robot_cam · G · [Rz(90°), (0, 0, 0,1034)].
  * Lọc theo IK (bài báo: "reachability and the potentially resulting full robot trajectory"): IK UR5e tới T_g, rồi bám
    tư thế lùi trước gắp và cả quỹ đạo mang T_ee(t) = T_obj(t) T_obj(t_start)^-1 T_g; lỗi vị trí < 1 cm, hướng < 3°,
    thân gripper không xuyên bàn, cổ tay không xuống dưới bàn.
  * Chọn grasp gần vị trí tay demo đã warp nhất trong các grasp qua lọc (bài báo: affordance theo tay).
  $CGN_PYTHON scripts/4_cgn_grasp.py --env hocap [--tasks ...] [--runs 3]
Ra: work/<env>/<task>/ditto/grasp_ditto_run<k>.json (+ grasp_status.json)"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
from dittopalm import envs as E  # noqa: E402
from dittopalm import robot as ROBOT  # noqa: E402
from dittopalm import ur5e as U  # noqa: E402

ROBOT.apply(U)
ap = argparse.ArgumentParser()
ap.add_argument("--env", required=True, choices=list(E.ENVS))
ap.add_argument("--tasks", nargs="*", default=None)
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--ckpt", default="checkpoints/scene_test_2048_bs3_hor_sigma_001")
ap.add_argument("--max_check", type=int, default=150, help="số grasp gần tay nhất được kiểm IK")
args = ap.parse_args()
tasks = args.tasks or E.tasks_of(args.env)

CG = Path(os.environ.get("DITTO_DEPS", Path.home() / "ditto_deps")) / "contact_graspnet"
for p in ["", "contact_graspnet", "pointnet2", "pointnet2/utils", "pointnet2/tf_ops/sampling", "pointnet2/tf_ops/grouping",
          "pointnet2/tf_ops/3d_interpolation"]:
    sys.path.insert(0, str(CG / p))
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")      # data.py import scene_renderer (pyrender) dù suy luận không dùng
import yaml  # noqa: E402

_yaml_load = yaml.load
yaml.load = lambda s, Loader=yaml.FullLoader: _yaml_load(s, Loader=Loader)   # config_utils gọi yaml.load(f) kiểu PyYAML < 6
import tensorflow.compat.v1 as tf  # noqa: E402

tf.disable_eager_execution()
for g in tf.config.experimental.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)
import config_utils  # noqa: E402
from contact_grasp_estimator import GraspEstimator  # noqa: E402

os.chdir(CG)
global_config = config_utils.load_config(args.ckpt, batch_size=1, arg_configs=[])
est = GraspEstimator(global_config)
est.build_network()
saver = tf.train.Saver(save_relative_paths=True)
cfg = tf.ConfigProto(); cfg.gpu_options.allow_growth = True; cfg.allow_soft_placement = True
sess = tf.Session(config=cfg)
est.load_weights(sess, saver, args.ckpt, mode="test")

C = np.eye(4); C[:3, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]); C[2, 3] = 0.1034
PRE_D = (0.08, 0.05, 0.03, 0.0)                     # như dd_palm_ws (tws/sim_replay)
W_OPEN = 0.085 - 0.02
PTS = np.array([[sx * 0.012, sy * (W_OPEN / 2 + 0.01), sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-0.035, 0.03)]
               + [[sx * 0.045, sy * 0.05, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-0.13, -0.03)])


def low_z(T):
    return float((T[:3, 3] + PTS @ T[:3, :3].T)[:, 2].min())


def feasible(Tg, carry):
    """-> (ok, lý do, pre_d). Bám IK UR5e: T_pre -> T_g -> các tư thế mang."""
    if low_z(Tg) < -0.002:
        return False, "gripper_xuyen_ban_luc_gap", None
    ez = Tg[:3, 2]
    pre_d = next((d for d in PRE_D if low_z(np.r_[np.c_[Tg[:3, :3], Tg[:3, 3] - d * ez], [[0, 0, 0, 1]]]) > -0.002), 0.0)
    Tpre = Tg.copy(); Tpre[:3, 3] -= pre_d * ez
    q, ep, er = U.solve_ik_multi(Tpre)
    if ep > 0.01 or er > 0.05:
        return False, "ik_khong_toi_tu_the_lui", pre_d
    for T in [Tg] + list(carry):
        if low_z(T) < -0.01:
            return False, "quy_dao_mang_xuyen_ban", pre_d
        for _ in range(30):
            q, e = U.ik_step(q, T, max_step=0.15)
            if np.linalg.norm(e[:3]) < 5e-4 and np.linalg.norm(e[3:]) < 5e-3:
                break
        e = U.pose_error(T, U.fk(q))
        if np.linalg.norm(e[:3]) > 0.01 or np.linalg.norm(e[3:]) > np.radians(3):
            return False, "ik_khong_bam_quy_dao", pre_d
        if (U.joint_points(q)[2:6, 2] < 0.045).any():         # bán kính link cổ tay UR5e ~4,5 cm
            return False, "co_tay_duoi_ban", pre_d
    return True, "", pre_d


for task in tasks:
    dd = E.ditto_dir(args.env, task)
    ws = json.loads((dd / "warp_status.json").read_text()) if (dd / "warp_status.json").exists() else {}
    live = dd / "live"
    status = {}
    for k in range(1, args.runs + 1):
        t0 = time.time()
        out = dict(ok=False, run=k)
        w = ws.get(f"run{k}", {"ok": False, "fail": "chua_chay_buoc_3"})
        try:
            if not w.get("ok"):
                out.update(fail="ditto_warp_failed", warp_fail=w.get("fail"), error=w.get("error", ""))
                raise StopIteration
            np.random.seed(k)
            cam = json.loads((live / "cam.json").read_text())
            K = np.array(cam["K"], float); Trl = np.array(cam["T_robot_cam"], float)
            depth = np.nan_to_num(np.load(live / "depth.npy").astype(np.float64), nan=0.0)
            Wp = np.load(dd / f"warp_run{k}.npz")
            seg = Wp["mask_live"].astype(np.uint8)
            if seg.sum() < 50:
                out.update(fail="mask_live_rong", error="mask vật warp sang ảnh live rỗng")
                raise StopIteration
            pc_full, pc_segments, _ = est.extract_point_clouds(depth, K, segmap=seg, z_range=[0.2, 1.8])
            pred, scores, contacts, openings = est.predict_scene_grasps(sess, pc_full, pc_segments=pc_segments, local_regions=True,
                                                                      filter_grasps=True, forward_passes=1)
            G = np.asarray(pred.get(1, np.zeros((0, 4, 4))))
            out["n_grasps_cgn"] = int(len(G))
            if len(G) == 0:
                out.update(fail="cgn_no_grasp", error="Contact-GraspNet không ra grasp nào trên mask vật")
                raise StopIteration
            sc = np.asarray(scores[1]); op = np.asarray(openings[1]) if 1 in openings else np.full(len(G), 0.08)
            Tg_all = np.array([Trl @ g @ C for g in G])
            hand = Wp["hand_robot"]
            dist = np.linalg.norm(Tg_all[:, :3, 3] - hand, axis=1)
            Tobj = Wp["traj_robot"]
            reasons = {}
            pick = None
            for n_chk, i in enumerate(np.argsort(dist)[: args.max_check]):
                carry = [Tobj[j] @ np.linalg.inv(Tobj[0]) @ Tg_all[i] for j in range(1, len(Tobj))]
                ok, why, pre_d = feasible(Tg_all[i], carry)
                if ok:
                    pick = (i, pre_d, n_chk + 1); break
                reasons[why] = reasons.get(why, 0) + 1
            out["n_infeasible"] = reasons
            if pick is None:
                out.update(fail="cgn_no_feasible", error=f"không grasp nào qua lọc IK ({sum(reasons.values())} đã kiểm: {reasons})")
                raise StopIteration
            i, pre_d, n_chk = pick
            out.update(ok=True, T_g=Tg_all[i].tolist(), width_m=float(op[i]), score=float(sc[i]), hand_dist_cm=float(dist[i] * 100),
                       hand_dist_min_cm=float(dist.min() * 100), rank_by_hand=int(n_chk), pre_d_m=float(pre_d), anchor_frame=int(Wp["frames"][0]))
        except StopIteration:
            pass
        except Exception as e:  # noqa: BLE001
            out.update(fail="exception", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-1500:])
        out["sec"] = round(time.time() - t0, 1)
        (dd / f"grasp_ditto_run{k}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
        status[f"run{k}"] = {kk: v for kk, v in out.items() if kk != "T_g"}
        print(f"[4] {args.env}/{task} run{k}: " + (f"OK grasp #{out['rank_by_hand']} gần tay ({out['hand_dist_cm']:.1f} cm), "
                                                  f"{out['n_grasps_cgn']} grasp CGN" if out["ok"] else f"HỎNG {out.get('fail')}: {out.get('error', '')}")
              + f" | {out['sec']} s", flush=True)
    (dd / "grasp_status.json").write_text(json.dumps(status, indent=1, ensure_ascii=False))
