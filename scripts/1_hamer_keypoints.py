"""Bước 1 của mô hình: keypoint tay 3D QUAN SÁT từ ảnh 3 D435 của video demo (dữ liệu môi trường), không dùng GT.
(Chép từ ~/hocap_ws_sim/scripts/13_hamer_keypoints.py qua ~/arena_ws_sim/scripts/05; chỉ đổi đường dẫn: đọc ảnh ở
<data>/<task>/traj_0/cams, ghi ở work/<env>/<task>/.)

Làm như collect/hamer/preprocess.py của DemoDiffusion: mỗi ảnh -> detectron2 (người) -> ViTPose (keypoint tay, lấy hộp
bao) -> HaMeR -> 21 keypoint 2D (thứ tự OpenPose); rồi triangulation RANSAC qua 3 camera (ngưỡng chiếu lại 25 px).
Khác bản gốc: tay trong sim chỉ có bàn tay + cẳng tay (không có người), nên nếu detectron2 không thấy người thì dùng cả
khung hình làm hộp người cho ViTPose; bên tay (trái/phải) lấy từ meta.json (tay người dùng trong clip), không đoán.

Chạy trong env có HaMeR (conda manimo-latest), checkpoint ở <hamer_dir>/_DATA (fetch_demo_data.sh):
  $HAMER_PYTHON scripts/1_hamer_keypoints.py --env arena --tasks arena_01_pick_and_place_maple_table ...
-> work/<env>/<task>/traj_0/processed_3d/obs_righthand_3d_keypoints.npz  (kp (T,21,3) frame đế robot, ok (T,21), ...)
-> work/<env>/<task>/hamer_overlay.mp4  overlay: xanh lá = HaMeR 2D, đỏ = chiếu lại điểm 3D triangulate,
   xanh dương = chiếu GT (chỉ để xem sai số; GT không được dùng ở đâu khác)
"""
import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / 'src'))
from ddpalm import envs as E  # noqa: E402
DD = Path(os.environ.get('DEMODIFFUSION_DIR', Path.home() / 'demodiffusion'))
ap = argparse.ArgumentParser()
ap.add_argument('--env', required=True, choices=list(E.ENVS))
ap.add_argument('--tasks', nargs='+', required=True)
ap.add_argument('--hamer_dir', default=str(DD / 'demodiffusion/collect/hamer'))
ap.add_argument('--reproj', type=float, default=25.0, help='ngưỡng inlier RANSAC (px), như preprocess.py gốc')
ap.add_argument('--no_video', action='store_true')
args = ap.parse_args()

os.chdir(args.hamer_dir)              # HaMeR đọc checkpoint ở ./_DATA
sys.path.insert(0, args.hamer_dir)    # vitpose_model.py
# mmpose bản fork của ViTPose (có backbone 'ViT'); mmpose 0.29 cài từ pip không có, nên ưu tiên bản trong third-party
sys.path.insert(0, os.path.join(args.hamer_dir, 'third-party', 'ViTPose'))
import torch  # noqa: E402
from detectron2.config import LazyConfig  # noqa: E402
import hamer  # noqa: E402
from hamer.models import DEFAULT_CHECKPOINT, load_hamer  # noqa: E402
from hamer.utils import recursive_to  # noqa: E402
from hamer.utils.utils_detectron2 import DefaultPredictor_Lazy  # noqa: E402
from hamer.datasets.vitdet_dataset import ViTDetDataset  # noqa: E402
from vitpose_model import ViTPoseModel  # noqa: E402

CAMS = ('cam1', 'cam2', 'cam3')
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
         (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model, model_cfg = load_hamer(DEFAULT_CHECKPOINT)
model = model.to(device).eval()
cfg = LazyConfig.load(str(Path(hamer.__file__).parent / 'configs' / 'cascade_mask_rcnn_vitdet_h_75ep.py'))
cfg.train.init_checkpoint = ('https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/'
                             'f328730692/model_final_f05665.pkl')
for i in range(3):
    cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.25
detector = DefaultPredictor_Lazy(cfg)
cpm = ViTPoseModel(device)


def hand_in(img_bgr, boxes, scores):
    """ViTPose trong các hộp người -> keypoint bàn tay tin cậy nhất (21,3) hoặc None.
    Slot trái/phải của ViTPose hay nhầm khi không thấy cả người, nên lấy slot tin cậy hơn; bên tay lấy từ meta."""
    poses = cpm.predict_pose(img_bgr[:, :, ::-1], [np.concatenate([boxes, scores[:, None]], 1)])
    best = None
    for p in poses:
        for keyp in (p['keypoints'][-42:-21], p['keypoints'][-21:]):
            valid = keyp[:, 2] > 0.5
            if valid.sum() > 3 and (best is None or keyp[:, 2].mean() > best[:, 2].mean()):
                best = keyp
    return best


def detect(img_bgr, is_right, prev_box=None):
    """-> (kp2d (21,2) px, vitpose_conf (21,), info) hoặc (None, None, info). info['hand_box'] = hộp tay tìm được.
    Hộp người theo thứ tự: detectron2 -> (không thấy người: chỉ có bàn tay + cẳng tay) hộp tay frame trước của cùng
    camera, phóng to 4 lần (bám theo, chỉ dựa trên quan sát) -> cả khung hình."""
    h, w = img_bgr.shape[:2]
    inst = detector(img_bgr)['instances']
    keep = (inst.pred_classes == 0) & (inst.scores > 0.5)
    boxes = inst.pred_boxes.tensor[keep].cpu().numpy()
    scores = inst.scores[keep].cpu().numpy()
    tries = []
    if len(boxes):
        tries.append(('detectron2', boxes, scores))
    if prev_box is not None:
        c, s = (prev_box[:2] + prev_box[2:]) / 2, max(np.ptp(prev_box.reshape(2, 2), 0).max() * 4, 320)
        b = np.clip(np.r_[c - s / 2, c + s / 2], 0, [w, h, w, h])
        tries.append(('track', b[None], np.array([1.0])))
    tries.append(('full_frame', np.array([[0, 0, w, h]], float), np.array([1.0])))
    best, person = None, 'none'
    for person, boxes, scores in tries:
        best = hand_in(img_bgr, boxes, scores)
        if best is not None:
            break
    if best is None:
        return None, None, dict(person='none')
    v = best[:, 2] > 0.5
    box = np.array([[best[v, 0].min(), best[v, 1].min(), best[v, 0].max(), best[v, 1].max()]])
    ds = ViTDetDataset(model_cfg, img_bgr, box, np.array([float(is_right)]), rescale_factor=2.0)
    batch = recursive_to(next(iter(torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False))), device)
    with torch.no_grad():
        out = model(batch)
    kp = out['pred_keypoints_2d'][0].cpu().numpy().copy()
    kp[:, 0] *= 2 * float(is_right) - 1          # HaMeR lật ảnh tay trái
    kp2d = kp * batch['box_size'][0].item() + batch['box_center'][0].cpu().numpy()
    return kp2d, best[:, 2], dict(person=person, hand_box=box[0])


def projections(calib):
    P = []
    for n in CAMS:
        K = np.array(calib[n]['K']); T = np.array(calib[n]['T_robot_cam'])
        P.append(K @ np.linalg.inv(T)[:3])
    return P


def project(P, X):
    x = (P[:, :3] @ X.T + P[:, 3:]).T
    return x[:, :2] / x[:, 2:]


def dlt(P, obs):
    A = []
    for c, (u, v) in obs:
        A += [u * P[c][2] - P[c][0], v * P[c][2] - P[c][1]]
    X = np.linalg.svd(np.array(A))[2][-1]
    return X[:3] / X[3]


def triangulate(P, kp2d, thr):
    """kp2d (C,21,2) NaN = không thấy. RANSAC kiểu preprocess.py (3 camera: duyệt hết cặp thay vì lấy mẫu ngẫu nhiên)."""
    X = np.full((21, 3), np.nan); n_in = np.zeros(21, int)
    for j in range(21):
        obs = [(c, kp2d[c, j]) for c in range(len(P)) if np.isfinite(kp2d[c, j]).all()]
        best = []
        for pair in itertools.combinations(obs, 2):
            cand = dlt(P, pair)
            inl = [o for o in obs if (P[o[0]] @ np.r_[cand, 1])[2] > 0
                   and np.linalg.norm(project(P[o[0]], cand[None])[0] - o[1]) < thr]
            if len(inl) > len(best):
                best = inl
        if len(best) >= 2:
            X[j] = dlt(P, best); n_in[j] = len(best)
    return X, n_in


def draw(img, pts, color, r=3):
    if pts is None or not np.isfinite(pts).any():
        return
    for a, b in BONES:
        if np.isfinite(pts[[a, b]]).all():
            cv2.line(img, tuple(int(v) for v in pts[a]), tuple(int(v) for v in pts[b]), color, 1, cv2.LINE_AA)
    for p in pts:
        if np.isfinite(p).all():
            cv2.circle(img, (int(p[0]), int(p[1])), r, color, -1, cv2.LINE_AA)


for task in args.tasks:
    ddir, wdir = E.data_dir(args.env, task), E.work_dir(args.env, task)
    meta = json.loads((wdir / 'meta.json').read_text())
    cdir = ddir / 'traj_0/cams'
    pdir = wdir / 'traj_0/processed_3d'
    calib = json.loads((cdir / 'calib.json').read_text())
    P = projections(calib)
    is_right = meta['hand'] == 'right'
    frames = sorted(p.name for p in (cdir / 'cam1').glob('*.jpg'))
    T = len(frames)
    kp2d = np.full((3, T, 21, 2), np.nan); conf = np.zeros((3, T, 21)); person = np.empty((3, T), object)
    last_box = [None] * 3; last_t = [-99] * 3
    for t, f in enumerate(frames):
        for c, n in enumerate(CAMS):
            prev = last_box[c] if t - last_t[c] <= 15 else None      # chỉ bám theo hộp của <= 1 s trước
            k, s, info = detect(cv2.imread(str(cdir / n / f)), is_right, prev)
            person[c, t] = info['person']
            if k is not None:
                kp2d[c, t], conf[c, t] = k, s
                last_box[c], last_t[c] = info['hand_box'], t
        if t % 20 == 0:
            print(f'[1] {task} {t}/{T} | thấy tay: ' + ' '.join(f'{n}={np.isfinite(kp2d[c, :t + 1, 0, 0]).mean():.0%}'
                                                           for c, n in enumerate(CAMS)), flush=True)
    kp3 = np.full((T, 21, 3), np.nan); n_in = np.zeros((T, 21), int)
    for t in range(T):
        kp3[t], n_in[t] = triangulate(P, kp2d[:, t], args.reproj)
    ok = n_in >= 2
    np.savez_compressed(pdir / 'obs_righthand_3d_keypoints.npz', kp=np.nan_to_num(kp3), ok=ok, inliers=n_in, kp2d=kp2d,
                        vitpose_conf=conf, person_box=person.astype(str), cams=np.array(CAMS), hand=meta['hand'])
    gt = np.load(ddir / 'traj_0/processed_3d/gt_righthand_3d_keypoints.npy')   # GT: chỉ để báo sai số
    err = np.linalg.norm(kp3 - gt, axis=-1)
    print(f'[1] {task}: {T} frame, tay thấy ở ' + ', '.join(f'{n} {np.isfinite(kp2d[c, :, 0, 0]).mean():.0%}' for c, n in enumerate(CAMS))
          + f' | keypoint 3D hợp lệ {ok.mean():.0%} | lệch GT trung bình {np.nanmean(err) * 1000:.0f} mm '
          f'(p95 {np.nanpercentile(err, 95) * 1000:.0f}) | hộp người: ' +
          ', '.join(f'{k} {np.mean(person == k):.0%}' for k in ('detectron2', 'track', 'full_frame', 'none')), flush=True)
    if args.no_video:
        continue
    vdir = wdir / 'hamer_frames'
    shutil.rmtree(vdir, ignore_errors=True); vdir.mkdir(parents=True)
    for t, f in enumerate(frames):
        panels = []
        for c, n in enumerate(CAMS):
            img = cv2.imread(str(cdir / n / f))
            draw(img, project(P[c], gt[t]), (255, 120, 0), 2)
            draw(img, kp2d[c, t], (0, 220, 0), 4)
            if ok[t].any():
                draw(img, np.where(ok[t][:, None], project(P[c], np.nan_to_num(kp3[t])), np.nan), (0, 0, 255), 3)
            img = cv2.resize(img, (640, 360))
            cv2.putText(img, f'{n} D435  HaMeR {"ok" if np.isfinite(kp2d[c, t, 0, 0]) else "miss"}', (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            panels.append(img)
        info = np.zeros((360, 640, 3), np.uint8)
        lines = [task, f'frame {t}/{T}  ({t / 15:.1f}s)', f'hand: {meta["hand"]}',
                 f'3D keypoints valid: {ok[t].sum()}/21', f'err vs GT: {np.nanmean(err[t]) * 1000:.0f} mm' if ok[t].any() else 'err vs GT: -',
                 f'wrist err: {err[t, 0] * 1000:.0f} mm' if ok[t, 0] else 'wrist err: -', '',
                 'green = HaMeR 2D', 'red   = triangulated 3D, reprojected', 'blue  = GT (display only)']
        for i, s in enumerate(lines):
            cv2.putText(info, s, (16, 34 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(vdir / f'{t:05d}.png'), np.vstack([np.hstack(panels[:2]), np.hstack([panels[2], info])]))
    mp4 = wdir / 'hamer_overlay.mp4'
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '15', '-i', str(vdir / '%05d.png'), '-c:v', 'libvpx-vp9',
                    '-crf', '34', '-b:v', '0', '-row-mt', '1', '-cpu-used', '4', '-pix_fmt', 'yuv420p', str(mp4)], check=True)
    shutil.rmtree(vdir)
    print(f'[1] video -> {mp4}', flush=True)
