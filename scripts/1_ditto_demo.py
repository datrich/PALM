"""Bước 1 (conda ditto): DITTO gốc, giai đoạn 1 (trích quỹ đạo vật từ demo, offline) trên 1 camera demo của mỗi task.

  * Camera: camera demo RIÊNG của DITTO, trục quang lệch 20° so với camera live (scripts/2b_render_demo_cam.py,
    work/<env>/<task>/ditto_cam/, envs.demo_cam). Ảnh / depth của camera đó được
    chép sang bố cục bản ghi DITTO ở work/<env>/<task>/ditto/demo/ (rgb png, depth npy mét, NaN = không có depth,
    intrinsics.yaml). images.np.npz chỉ chứa mảng 1x1 để SimpleLoader đếm số khung (ảnh thật đọc từ rgb/ và depth/).
  * Như scripts gốc của DITTO, chạy lần lượt cho từng bản ghi:
      process_with_hands23.py : Hands23 trên mọi khung -> hands23/{left,right}_hand/{masks,preds}
      auto_annotate_timesteps : hands23_helpers.extract_start_stop -> t_start, t_stop (time_steps.yaml; không chỉnh tay)
      refine_with_sam.py      : SAM vit_h tự động ở khung 0, chọn mask trùng mask vật Hands23 ở t_start nhiều nhất (IoU >= 0,25)
                                -> sam_refined/object_seg_000.png (không có chú thích vật chứa -> không có mask đích)
      (redetect_with_cnos.py không chạy: mask CNOS chỉ được dùng ở khung ghi tay trong cnos_over_hands23, ở đây không có)
    rồi Trajectory.from_hands23(loader, 11) -> trajectory_3D (RAFT + depth + RANSAC 5 mm, frame camera), hand_position_3D.
  * Hỏng thì ghi lý do và đi tiếp (Hands23 bắt hụt tay trên ảnh sim = lỗi của DITTO, không có phương án dự phòng):
      hands23_no_grasp  không có 2 khung liền với tư thế cầm hợp lệ (t_start / t_stop = -1)
      hands23_no_object Hands23 không ra mask vật cho tay ở t_start
  * RANSAC của một bước theo dõi thất bại: như DITTO gốc, bước đó dùng ma trận đơn vị (coi vật đứng yên) rồi chạy tiếp;
    số bước hỏng ghi vào demo_status.json["ransac_failed_steps"] để báo cáo.
  * GT (pose vật demo) CHỈ để kiểm, ghi vào demo_status.json["checks_gt"].

  $DITTO_PYTHON scripts/1_ditto_demo.py --env hocap [--tasks t1 t2 ...] [--overwrite]
Ra: work/<env>/<task>/ditto/{demo/, demo_traj.npz, demo_status.json, demo_overlay.jpg}"""
import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import yaml

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
from dittopalm import envs as E  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--env", required=True, choices=list(E.ENVS))
ap.add_argument("--tasks", nargs="*", default=None)
ap.add_argument("--overwrite", action="store_true", help="xoá bản ghi demo cũ (kể cả kết quả Hands23) rồi làm lại")
args = ap.parse_args()
tasks = args.tasks or E.tasks_of(args.env)

# ------------------------------------------------------------------ DITTO gốc (nạp RAFT, CNOS, LoFTR khi import)
import torch  # noqa: E402
from flow_control.servoing import fitting_ransac  # noqa: E402

RANSAC_FAIL = []
_run = fitting_ransac.Ransac.run


def _run_logged(self, *a, **k):          # DITTO bắt ValueError rồi trả I: ghi lại để báo lỗi rõ
    try:
        return _run(self, *a, **k)
    except ValueError:
        RANSAC_FAIL.append(1)
        raise


fitting_ransac.Ransac.run = _run_logged
from DITTO import hands23_helpers  # noqa: E402
from DITTO.data import Hands23Dataset  # noqa: E402
from DITTO.mask_refinement import calculate_bi_overlap, get_largest_cc, get_refined_mask_idx  # noqa: E402
from DITTO.trajectory import Trajectory  # noqa: E402
from DITTO.vis_helpers import overlay_mask_edge  # noqa: E402
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry  # noqa: E402

from dittopalm.hands23 import deal_output, get_hands23  # noqa: E402

DEV = "cuda"
predictor = get_hands23()
SAM_CKPT = Path.home() / "DITTO/data/sam_checkpoints/sam_vit_h_4b8939.pth"
sam = sam_model_registry["vit_h"](checkpoint=str(SAM_CKPT))
mask_generator = SamAutomaticMaskGenerator(sam)


def write_record(env, task, rec):
    """Chép camera demo sang bố cục bản ghi DITTO. -> (thông tin camera, số khung)."""
    cam = E.demo_cam(env, task)
    src = cam["src"]
    n = len(sorted((src / "rgb").glob("*.jpg")))
    (rec / "rgb").mkdir(parents=True, exist_ok=True); (rec / "depth").mkdir(exist_ok=True)
    for f in range(n):
        cv2.imwrite(str(rec / "rgb" / f"{f:05d}.png"), cv2.imread(str(src / "rgb" / f"{f:05d}.jpg")))
        d = cv2.imread(str(src / "depth" / f"{f:05d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        d[d <= 0] = np.nan
        np.save(rec / "depth" / f"{f:05d}.npy", d)
    K = np.array(cam["K"], float)
    (rec / "intrinsics.yaml").write_text(yaml.dump(dict(f_x=float(K[0, 0]), f_y=float(K[1, 1]), c_x=float(K[0, 2]), c_y=float(K[1, 2]))))
    (rec / "config.yaml").write_text(f"# camera D435 (sim) {cam['name']} của {env}/{task}, không phải ZED2; 640x480, 30 Hz\n")
    np.savez(rec / "images.np.npz", rgbs_left=np.zeros((n, 1, 1, 3), np.uint8))
    return cam, n


def run_hands23(rec, n):
    """= scripts/process_with_hands23.py (không lưu ảnh vis)."""
    from DITTO.data import SimpleLoader
    loader = SimpleLoader(rec)
    vis_dir = rec / "hands23"
    if vis_dir.exists():
        shutil.rmtree(vis_dir)
    for side in ("left_hand", "right_hand"):
        (vis_dir / side / "preds").mkdir(parents=True, exist_ok=True)
    n_hand = 0
    for idx in range(n):
        rgb_img = loader.get_rgb(idx)
        hand_lists = deal_output(im=rgb_img[..., ::-1].copy(), predictor=predictor)
        idx_str = f"{idx:05}"
        for hand in hand_lists:
            hand_dir = vis_dir / ("left_hand" if hand.hand_side == "left_hand" else "right_hand")
            hand.save_masks(hand_dir, rgb_img, idx_str)
            with open(hand_dir / "preds" / f"{idx_str}.yaml", "w") as f:
                yaml.dump(hand.get_json(), f)
        n_hand += len(hand_lists) > 0
    return n_hand


def refine_with_sam(rec, t_start):
    """= refine_with_sam.process_run cho vật (không có chú thích vật chứa)."""
    ds = Hands23Dataset(rec)
    out = rec / "sam_refined"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rgb0 = ds.get_rgb(0)
    sam.to(device=DEV)
    sam_masks = mask_generator.generate(rgb0)
    sam.to("cpu"); torch.cuda.empty_cache()
    h23 = ds.get_object_mask(t_start, refined=False, refined_cnos=False)[..., 0]
    idx = get_refined_mask_idx(h23, sam_masks, overlap_calculator=calculate_bi_overlap, threshold=0.25)
    if idx is not None:
        m0 = get_largest_cc(sam_masks[idx]["segmentation"])
        iou = float(calculate_bi_overlap(h23, sam_masks[idx]["segmentation"]))
    else:
        m0, iou = h23, None
    cv2.imwrite(str(out / "object_seg_000.png"), (m0 * 255).astype(np.uint8))
    return dict(sam_iou_with_hands23=iou, sam_used=idx is not None, n_sam_masks=len(sam_masks), mask0_px=int(m0.sum()))


def gt_checks(env, task, frames, traj_robot):
    """CHỈ để kiểm: dời của vật DITTO (frame đế robot) so với dời thật của vật chính (pose GT 15 Hz)."""
    meta = E.load_meta(env, task)
    mi = next(i for i, o in enumerate(meta["objects"]) if o.get("main"))
    O = np.load(E.data_dir(env, task) / "traj_0" / "processed_3d" / "demo_obj_pose.npy")[mi]
    g = np.array([O[min(len(O) - 1, int(round(f / 2)))] for f in frames])
    dg = g[:, :3, 3] - g[0, :3, 3]
    dd = traj_robot[:, :3, 3] - traj_robot[0, :3, 3]
    err = np.linalg.norm(dg - dd, axis=1) * 100
    ang = [E.rot_deg(traj_robot[i, :3, :3] @ traj_robot[0, :3, :3].T, g[i, :3, :3] @ g[0, :3, :3].T) for i in range(len(frames))]
    c0 = np.linalg.norm(traj_robot[0, :3, 3] - g[0, :3, 3]) * 100
    return dict(disp_err_cm_mean=float(err.mean()), disp_err_cm_max=float(err.max()), rot_err_deg_max=float(np.max(ang)),
                gt_disp_cm_max=float(np.linalg.norm(dg, axis=1).max() * 100), start_center_vs_gt_origin_cm=float(c0))


def overlay(rec, traj, path):
    rows = []
    ims = [overlay_mask_edge(traj.rgb_start, traj.object_mask_start)] + \
          [overlay_mask_edge(traj.rgb_imgs[i], traj.object_masks[i][..., 0]) for i in range(traj.n_frames)]
    ims = [cv2.resize((np.clip(im, 0, 1) * 255).astype(np.uint8), (320, 240)) for im in ims]   # overlay_mask_edge trả float 0..1
    for i, im in enumerate(ims):
        cv2.putText(im, "start (khung 0)" if i == 0 else f"khung {traj.frames[i - 1]}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    ims += [np.zeros_like(ims[0])] * ((-len(ims)) % 4)
    for r in range(0, len(ims), 4):
        rows.append(np.concatenate(ims[r:r + 4], 1))
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))


for task in tasks:
    t0 = time.time()
    dd = E.ditto_dir(args.env, task)
    rec = dd / "demo"
    st = dict(env=args.env, task=task, ok=False)
    try:
        if args.overwrite and rec.exists():
            shutil.rmtree(rec)
        cam, n = write_record(args.env, task, rec)
        st.update(cam=cam["name"], cam_info=cam["info"], cam_K=cam["K"], cam_T_robot_cam=cam["T_robot_cam"],
                  n_frames=n)
        st["n_frames_with_hand"] = run_hands23(rec, n)
        ts = hands23_helpers.extract_start_stop(rec / "hands23", n)
        (rec / "time_steps.yaml").write_text(yaml.dump(ts))
        st.update(t_start=ts["t_start"], t_stop=ts["t_stop"])
        if ts["t_start"] < 0 or ts["t_stop"] < 0 or ts["t_stop"] <= ts["t_start"]:
            st["fail"] = "hands23_no_grasp"
            raise RuntimeError(f"Hands23: không có đoạn cầm hợp lệ (t_start {ts['t_start']}, t_stop {ts['t_stop']})")
        ds = Hands23Dataset(rec)
        if not ds.get_object_mask(ts["t_start"], refined=False)[..., 0].any():
            st["fail"] = "hands23_no_object"
            raise RuntimeError(f"Hands23: không có mask vật cho tay ở t_start = {ts['t_start']}")
        st["sam"] = refine_with_sam(rec, ts["t_start"])
        ds = Hands23Dataset(rec)
        traj = Trajectory.from_hands23(ds, n_frames=E.N_FRAMES)
        st["frames"] = [int(f) for f in traj.frames]
        st["mask_px"] = [int(m.sum()) for m in traj.object_masks]
        RANSAC_FAIL.clear()
        T3 = traj.trajectory_3D
        st["ransac_failed_steps"] = len(RANSAC_FAIL)     # DITTO gốc: bước hỏng -> ma trận đơn vị, chạy tiếp (không dừng)
        hand = traj.hand_position_3D
        Trc = np.array(cam["T_robot_cam"], float)
        Tr = np.array([Trc @ T for T in T3])
        np.savez(dd / "demo_traj.npz", frames=traj.frames, traj_cam=T3, traj_robot=Tr, T_robot_cam=Trc,
                 hand_cam=hand, hand_robot=(Trc @ np.r_[hand, 1])[:3], relative=traj.relative_trajectory_3D,
                 lifted=traj.lifted_2D_trajectory, cam=cam["name"], t_start=ts["t_start"], t_stop=ts["t_stop"])
        st["checks_gt"] = gt_checks(args.env, task, traj.frames, Tr)
        overlay(rec, traj, dd / "demo_overlay.jpg")
        st["ok"] = True
    except Exception as e:  # noqa: BLE001
        st.setdefault("fail", "exception")
        st["error"] = f"{type(e).__name__}: {e}"
        if st["fail"] == "exception":
            st["traceback"] = traceback.format_exc()[-2000:]
    st["sec"] = round(time.time() - t0, 1)
    (dd / "demo_status.json").write_text(json.dumps(st, indent=1, ensure_ascii=False))
    print(f"[1] {args.env}/{task}: " + ("OK" if st["ok"] else f"HỎNG {st['fail']}: {st.get('error', '')}")
          + (f" | RANSAC hỏng {st['ransac_failed_steps']}/{E.N_FRAMES - 1} bước (dùng I như DITTO gốc)" if st.get("ransac_failed_steps") else "")
          + f" | {st.get('cam')} t {st.get('t_start')}..{st.get('t_stop')} | {st['sec']} s"
          + (f" | kiểm GT: lệch dời TB {st['checks_gt']['disp_err_cm_mean']:.1f} cm" if "checks_gt" in st else ""), flush=True)
