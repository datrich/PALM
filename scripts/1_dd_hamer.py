"""DD bước 1: keypoint tay 3D từ ảnh 4 D435 (rig PALM) của video demo, theo collect/hamer/preprocess.py của DemoDiffusion.

  * Khung: quay 30 Hz, DemoDiffusion lấy MỖI 2 KHUNG (khung 0, 2, 4, ... = 15 Hz, đúng DROID_CONTROL_FREQUENCY của bản gốc).
  * 2D mỗi ảnh (như run_hamer_reconstruction gốc): detectron2 ViTDet-H (người, điểm > 0,5) -> ViTPose (keypoint tay,
    điểm > 0,5, > 3 điểm -> hộp tay) -> HaMeR (rescale_factor 2,0) -> 21 keypoint 2D.
    [SỬA BẮT BUỘC] ảnh sim chỉ có bàn tay + cẳng tay, không có người: detectron2 thường không thấy người -> thử tiếp hộp tay
    khung trước của cùng camera phóng to 4 lần (<= 1 s trước), rồi cả khung hình (như scripts/1_hamer_keypoints.py cũ).
    Bên tay lấy từ meta.hand. Tay trái: HaMeR lật crop (như code gốc, multiplier = 2·right − 1) và keypoint được lật lại
    về đúng vị trí trong ảnh (người dùng chốt: giữ nguyên vị trí; trục x đổi dấu ở bước 2).
  * 3D: triangulate_with_ransac GỐC (src/ddpalm/dd_orig.py nạp nguyên văn; 100 vòng, 25 px) với 4 camera, hiệu chuẩn
    dd/calib/cam<i>_{intrinsics,extrinsics}.npy (định dạng gốc). Hàm gốc đọc keypoint theo thứ tự `y, x = kp` -> keypoint
    HaMeR (u, v) được đưa vào dạng (v, u) (đã kiểm: dựng lại điểm 3D chính xác 1e-16 m trên rig giả).
    Keypoint không có >= 2 camera inlier: hàm gốc trả 0 -> ở đây đánh dấu thiếu và lấy giá trị khung gần nhất trước đó
    (đầu đoạn: khung sau gần nhất) để EMA của bước 2 không kéo về gốc toạ độ.
Ra work/<env>/<task>/dd/traj_0/processed_3d/{righthand_3d_keypoints.npy (T,21,3) frame đế robot, hamer_kp2d.npz}
   + work/<env>/<task>/hamer_overlay.mp4 (xanh lá = HaMeR 2D, đỏ = điểm 3D chiếu lại, xanh dương = GT CHỈ để xem).

  $HAMER_PYTHON scripts/1_dd_hamer.py --env arena --tasks arena_04_lift_object ...      (GPU ~12 GB, tắt Pi-0)
"""
import argparse
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
from ddpalm import dd_orig  # noqa: E402
from ddpalm import envs as E  # noqa: E402

DD = Path(os.environ.get("DEMODIFFUSION_DIR", Path.home() / "demodiffusion"))
ap = argparse.ArgumentParser()
ap.add_argument("--env", required=True, choices=list(E.ENVS))
ap.add_argument("--tasks", nargs="+", required=True)
ap.add_argument("--hamer_dir", default=str(DD / "demodiffusion/collect/hamer"))
ap.add_argument("--no_video", action="store_true")
args = ap.parse_args()

os.chdir(args.hamer_dir)              # HaMeR đọc checkpoint ở ./_DATA
sys.path.insert(0, args.hamer_dir)    # vitpose_model.py
sys.path.insert(0, os.path.join(args.hamer_dir, "third-party", "ViTPose"))
import torch  # noqa: E402
from detectron2.config import LazyConfig  # noqa: E402
import hamer  # noqa: E402
from hamer.models import DEFAULT_CHECKPOINT, load_hamer  # noqa: E402
from hamer.utils import recursive_to  # noqa: E402
from hamer.utils.utils_detectron2 import DefaultPredictor_Lazy  # noqa: E402
from hamer.datasets.vitdet_dataset import ViTDetDataset  # noqa: E402
from vitpose_model import ViTPoseModel  # noqa: E402

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
         (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
STRIDE = 2                            # 30 Hz -> 15 Hz

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, model_cfg = load_hamer(DEFAULT_CHECKPOINT)
model = model.to(device).eval()
cfg = LazyConfig.load(str(Path(hamer.__file__).parent / "configs" / "cascade_mask_rcnn_vitdet_h_75ep.py"))
cfg.train.init_checkpoint = ("https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/"
                             "f328730692/model_final_f05665.pkl")
for i in range(3):
    cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.25
detector = DefaultPredictor_Lazy(cfg)
cpm = ViTPoseModel(device)


def hand_in(img_bgr, boxes, scores):
    """ViTPose trong các hộp người -> keypoint bàn tay tin cậy nhất (21,3) hoặc None (> 3 điểm có độ tin > 0,5 như gốc).
    Slot trái/phải của ViTPose hay nhầm khi không thấy cả người, nên lấy slot tin cậy hơn; bên tay lấy từ meta."""
    poses = cpm.predict_pose(img_bgr[:, :, ::-1], [np.concatenate([boxes, scores[:, None]], 1)])
    best = None
    for p in poses:
        for keyp in (p["keypoints"][-42:-21], p["keypoints"][-21:]):
            valid = keyp[:, 2] > 0.5
            if valid.sum() > 3 and (best is None or keyp[:, 2].mean() > best[:, 2].mean()):
                best = keyp
    return best


def detect(img_bgr, is_right, prev_box=None):
    """-> (kp2d (21,2) px (u, v), vitpose_conf (21,), info) hoặc (None, None, info)."""
    h, w = img_bgr.shape[:2]
    inst = detector(img_bgr)["instances"]
    keep = (inst.pred_classes == 0) & (inst.scores > 0.5)
    boxes = inst.pred_boxes.tensor[keep].cpu().numpy()
    scores = inst.scores[keep].cpu().numpy()
    tries = []
    if len(boxes):
        tries.append(("detectron2", boxes, scores))
    if prev_box is not None:
        c, s = (prev_box[:2] + prev_box[2:]) / 2, max(np.ptp(prev_box.reshape(2, 2), 0).max() * 4, 320)
        b = np.clip(np.r_[c - s / 2, c + s / 2], 0, [w, h, w, h])
        tries.append(("track", b[None], np.array([1.0])))
    tries.append(("full_frame", np.array([[0, 0, w, h]], float), np.array([1.0])))
    best, person = None, "none"
    for person, boxes, scores in tries:
        best = hand_in(img_bgr, boxes, scores)
        if best is not None:
            break
    if best is None:
        return None, None, dict(person="none")
    v = best[:, 2] > 0.5
    box = np.array([[best[v, 0].min(), best[v, 1].min(), best[v, 0].max(), best[v, 1].max()]])
    ds = ViTDetDataset(model_cfg, img_bgr, box, np.array([float(is_right)]), rescale_factor=2.0)
    batch = recursive_to(next(iter(torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False))), device)
    with torch.no_grad():
        out = model(batch)
    kp = out["pred_keypoints_2d"][0].cpu().numpy().copy()
    kp[:, 0] *= 2 * float(is_right) - 1          # HaMeR lật crop tay trái -> lật lại, giữ đúng vị trí trong ảnh
    kp2d = kp * batch["box_size"][0].item() + batch["box_center"][0].cpu().numpy()
    return kp2d, best[:, 2], dict(person=person, hand_box=box[0])


def project(P, X):
    x = (P[:, :3] @ X.T + P[:, 3:]).T
    return x[:, :2] / x[:, 2:]


def draw(img, pts, color, r=3):
    if pts is None or not np.isfinite(pts).any():
        return
    for a, b in BONES:
        if np.isfinite(pts[[a, b]]).all():
            cv2.line(img, tuple(int(v) for v in pts[a]), tuple(int(v) for v in pts[b]), color, 1, cv2.LINE_AA)
    for p in pts:
        if np.isfinite(p).all():
            cv2.circle(img, (int(p[0]), int(p[1])), r, color, -1, cv2.LINE_AA)


def fill(kp3, ok):
    """Keypoint thiếu -> giá trị gần nhất trước đó (đầu đoạn: sau đó), từng keypoint."""
    out = kp3.copy()
    for j in range(kp3.shape[1]):
        idx = np.flatnonzero(ok[:, j])
        if not len(idx):
            continue
        for t in np.flatnonzero(~ok[:, j]):
            before = idx[idx < t]
            out[t, j] = kp3[before[-1] if len(before) else idx[0], j]
    return out


for task in args.tasks:
    wdir = E.work_dir(args.env, task)
    rdir = E.rig_dir(args.env, task)
    tdir = E.dd_dir(args.env, task)
    meta = json.loads((wdir / "meta.json").read_text())
    info = E.cams_json(args.env, task)
    V = len(info["cams"])
    calib = wdir / "dd" / "calib"
    dd_orig.write_calib(calib, info)
    ns = dd_orig.load(calib, left_hand=meta["hand"] == "left")
    K = np.array(info["K"])
    P = [K @ np.linalg.inv(np.array(c["T_world_cam"]))[:3] for c in info["cams"]]
    is_right = meta["hand"] == "right"
    frames = list(range(0, int(info["n"]), STRIDE))
    T = len(frames)
    kp2d = np.full((V, T, 21, 2), np.nan); conf = np.zeros((V, T, 21)); person = np.empty((V, T), object)
    last_box = [None] * V; last_t = [-99] * V
    for t, f in enumerate(frames):
        for c in range(V):
            prev = last_box[c] if t - last_t[c] <= 15 else None      # chỉ bám theo hộp của <= 1 s trước
            k, s, inf = detect(cv2.imread(str(rdir / f"cam{c}" / "rgb" / f"{f:05d}.jpg")), is_right, prev)
            person[c, t] = inf["person"]
            if k is not None:
                kp2d[c, t], conf[c, t] = k, s
                last_box[c], last_t[c] = inf["hand_box"], t
        if t % 20 == 0:
            print(f"[1] {task} {t}/{T} | thấy tay: " + " ".join(f"cam{c + 1}={np.isfinite(kp2d[c, :t + 1, 0, 0]).mean():.0%}"
                                                           for c in range(V)), flush=True)
    intr = ns["load_intrinsics"](str(calib), [1, 2, 3, 4][:V])
    extr = ns["load_transforms"](str(calib), [1, 2, 3, 4][:V])
    kp3 = np.zeros((T, 21, 3)); n_in = np.zeros((T, 21), int)
    for t in range(T):
        if not np.isfinite(kp2d[:, t, 0, 0]).any():   # không camera nào thấy tay: hàm gốc lỗi SVD mảng rỗng -> bỏ khung, lấy khung gần nhất (fill)
            continue
        kp3[t], n_in[t] = ns["triangulate_with_ransac"]([kp2d[c, t][:, ::-1] for c in range(V)], intr, extr)
    ok = n_in >= 2
    kp3f = fill(kp3, ok)
    np.save(tdir / "processed_3d" / "righthand_3d_keypoints.npy", kp3f)
    np.savez_compressed(tdir / "processed_3d" / "hamer_kp2d.npz", kp2d=kp2d, vitpose_conf=conf, inliers=n_in, ok=ok,
                        frames_30hz=np.array(frames), person_box=person.astype(str), hand=meta["hand"])
    gt = np.load(E.data_dir(args.env, task) / "traj_0/processed_3d/gt_righthand_3d_keypoints.npy")   # GT: chỉ để báo sai số
    m = min(len(gt), T)
    err = np.where(ok[:m, :, None], np.linalg.norm(kp3[:m] - gt[:m], axis=-1)[..., None], np.nan)[..., 0]
    rep = dict(n_frames_15hz=T, hand_seen=[float(np.isfinite(kp2d[c, :, 0, 0]).mean()) for c in range(V)],
               kp3d_valid=float(ok.mean()), err_gt_mean_mm=float(np.nanmean(err) * 1000), err_gt_p95_mm=float(np.nanpercentile(err, 95) * 1000),
               wrist_err_mean_mm=float(np.nanmean(err[:, 0]) * 1000),
               person_box={k: float(np.mean(person == k)) for k in ("detectron2", "track", "full_frame", "none")})
    meta.setdefault("checks_model", {})["dd_hamer"] = rep
    (wdir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[1] {task}: {T} khung 15 Hz | tay thấy ở " + ", ".join(f"cam{c + 1} {rep['hand_seen'][c]:.0%}" for c in range(V))
          + f" | keypoint 3D hợp lệ {ok.mean():.0%} | lệch GT trung bình {rep['err_gt_mean_mm']:.0f} mm (p95 "
          f"{rep['err_gt_p95_mm']:.0f}), cổ tay {rep['wrist_err_mean_mm']:.0f} mm | hộp người {rep['person_box']}", flush=True)
    if args.no_video:
        continue
    vdir = wdir / "hamer_frames"
    shutil.rmtree(vdir, ignore_errors=True); vdir.mkdir(parents=True)
    for t, f in enumerate(frames):
        panels = []
        for c in range(V):
            img = cv2.imread(str(rdir / f"cam{c}" / "rgb" / f"{f:05d}.jpg"))
            if t < len(gt):
                draw(img, project(P[c], gt[t]), (255, 120, 0), 2)
            draw(img, kp2d[c, t], (0, 220, 0), 4)
            if ok[t].any():
                draw(img, np.where(ok[t][:, None], project(P[c], kp3[t]), np.nan), (0, 0, 255), 3)
            cv2.putText(img, f"cam{c + 1} D435  HaMeR {'ok' if np.isfinite(kp2d[c, t, 0, 0]) else 'miss'}"
                        + (f"  t={t / 15:.1f}s  3D ok {ok[t].sum()}/21" if c == 0 else ""), (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            panels.append(img)
        cv2.imwrite(str(vdir / f"{t:05d}.jpg"), np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:4])]))
    mp4 = wdir / "hamer_overlay.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "15", "-i", str(vdir / "%05d.jpg"), "-c:v", "libvpx-vp9",
                    "-crf", "36", "-b:v", "0", "-row-mt", "1", "-cpu-used", "5", "-pix_fmt", "yuv420p", str(mp4)], check=True)
    shutil.rmtree(vdir)
    print(f"[1] video -> {mp4}", flush=True)
