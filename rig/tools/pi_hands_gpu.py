"""MediaPipe Hand + Pose tren GPU cho 8 camera mot luc (ONNX Runtime CUDA), thay CamDetector (CPU) cua pi_hands.

MediaPipe ban Windows khong co GPU, nen dung chinh cac model .tflite trong hand_landmarker.task /
pose_landmarker_full.task, da chuyen sang ONNX co chieu batch dong (tools/mp_to_onnx.py -> models/mediapipe/onnx/),
va viet lai phan xu ly truoc/sau cua do thi MediaPipe:
- palm detector 192x192 / pose detector 224x224: anh letterbox (giu ty le, vien den), anchor SSD co dinh, giai ma hop +
  diem moc, NMS co trong so (giong TensorsToDetections + NonMaxSuppression cua MediaPipe);
- vung cat xoay: ban tay tu diem 0 -> 2 cua palm (x2.6, dich -0.5), than nguoi tu diem 0 -> 1 cua pose detector (x1.25);
- theo doi: khung sau cat theo landmark cua khung truoc (ban tay x2.0 dich -0.1; pose theo diem phu 33 -> 34), chi
  chay detector khi mat dau (pose) hoac de tim ban tay moi (palm, re tren GPU nen chay moi khung).
Moi buoc model chay 1 lan cho ca 8 camera (lo); nhanh ban tay va nhanh pose chay song song o 2 thread. Model nhan anh
uint8 RGB, tu doi sang float tren GPU (mien gia tri tung model trong tools/mp_to_onnx.py).
"""

from __future__ import annotations

import math
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

PALM_SIZE, HAND_SIZE, POSE_DET_SIZE, POSE_SIZE = 192, 224, 224, 256
HAND_MIN_SCORE = 0.5       # palm detector
HAND_PRESENCE = 0.5        # landmark: con ban tay trong vung cat
POSE_MIN_SCORE = 0.5
POSE_PRESENCE = 0.5
POSE_RETRY = 5             # camera khong thay nguoi: chi chay pose detector 1 lan / so khung nay
MAX_HANDS = 2              # moi camera
HAND_ROI_IDS = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]   # landmark dung tinh vung cat khung sau (nhu MediaPipe)


def ssd_anchors(size: int, strides: list[int], per_loc: list[int]) -> np.ndarray:
    """Tam anchor (chuan hoa) cua SSD MediaPipe voi fixed_anchor_size: moi o luoi lap lai `per_loc` lan."""
    out = []
    for s, n in zip(strides, per_loc):
        g = size // s
        ys, xs = np.mgrid[0:g, 0:g]
        c = np.stack([(xs.ravel() + 0.5) / g, (ys.ravel() + 0.5) / g], 1)
        out.append(np.repeat(c, n, axis=0))
    return np.vstack(out)


PALM_ANCHORS = ssd_anchors(PALM_SIZE, [8, 16], [2, 6])            # 2016
POSE_ANCHORS = ssd_anchors(POSE_DET_SIZE, [8, 16, 32], [2, 2, 6])  # 2254


def run_padded(sess, outputs, x: np.ndarray) -> list[np.ndarray]:
    """Chay model voi lo dem len 1/2/4/8/16/... anh: so vung cat thay doi moi khung, ma moi kich thuoc lo moi lam
    cuDNN chon lai thuat toan (cham vai chuc ms). Tra ve ket qua cua dung len(x) anh."""
    n = len(x)
    m = 1 << (n - 1).bit_length()
    if m != n:
        x = np.concatenate([x, np.zeros((m - n, *x.shape[1:]), x.dtype)])
    return [o[:n] for o in sess.run(outputs, {"image": x})]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, np.float64), -100, 100)))


def norm_angle(a: float) -> float:
    return a - 2 * math.pi * math.floor((a + math.pi) / (2 * math.pi))


def rotation(p0, p1) -> float:
    """Goc xoay vung cat de doan p0 -> p1 huong len tren (MediaPipe: target 90 do, toa do anh y huong xuong)."""
    return norm_angle(math.pi / 2 - math.atan2(-(p1[1] - p0[1]), p1[0] - p0[0]))


def transform_rect(cx, cy, w, h, r, scale, shift_y=0.0):
    """RectTransformationCalculator (px): dich theo truc y cua vung da xoay, vuong theo canh dai, nhan scale."""
    cx, cy = cx - h * shift_y * math.sin(r), cy + h * shift_y * math.cos(r)
    return cx, cy, max(w, h) * scale, r


def crop(img: np.ndarray, roi, size: int) -> np.ndarray:
    """Vung vuong xoay (cx, cy, canh, goc) cua anh -> anh size x size."""
    cx, cy, s, r = roi
    c, sn = math.cos(r), math.sin(r)
    R = np.array([[c, -sn], [sn, c]])
    src = np.float32([[0, 0], [size, 0], [0, size]])
    dst = np.float32([np.array([cx, cy]) + R @ (np.array(p) * s) for p in ((-.5, -.5), (.5, -.5), (-.5, .5))])
    M = cv2.getAffineTransform(src, dst)  # vung cat -> anh
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT)


def uncrop(pts: np.ndarray, roi, size: int) -> np.ndarray:
    """Diem trong vung cat (px theo size) -> diem anh."""
    cx, cy, s, r = roi
    c, sn = math.cos(r), math.sin(r)
    u = (pts[:, :2] / size - 0.5) * s
    return np.stack([cx + c * u[:, 0] - sn * u[:, 1], cy + sn * u[:, 0] + c * u[:, 1]], 1)


def letterbox(img: np.ndarray, size: int):
    """Anh -> size x size giu ty le (vien den o giua). Tra ve (anh, scale, tx, ty): px_anh = (px_vao - t) / scale."""
    h, w = img.shape[:2]
    k = size / max(w, h)
    tx, ty = (size - w * k) / 2, (size - h * k) / 2
    M = np.float32([[k, 0, tx], [0, k, ty]])
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT), k, tx, ty


def decode(raw: np.ndarray, score: np.ndarray, anchors: np.ndarray, size: int, n_kp: int, thr: float) -> np.ndarray:
    """1 anh: (A, C) hoi quy + (A, 1) diem -> (K, 4 + 2 n_kp + 1) [cx, cy, w, h, kp..., diem] px trong anh vao."""
    s = sigmoid(score[:, 0])
    keep = s > thr
    if not keep.any():
        return np.zeros((0, 5 + 2 * n_kp))
    r, a, s = raw[keep], anchors[keep] * size, s[keep]
    out = np.empty((len(r), 5 + 2 * n_kp))
    out[:, 0:2] = r[:, 0:2] + a
    out[:, 2:4] = r[:, 2:4]
    for k in range(n_kp):
        out[:, 4 + 2 * k:6 + 2 * k] = r[:, 4 + 2 * k:6 + 2 * k] + a
    out[:, -1] = s
    return out


def weighted_nms(d: np.ndarray, iou_thr: float = 0.3) -> np.ndarray:
    """NMS co trong so cua MediaPipe: cac hop trung (IoU > nguong) gop thanh trung binh theo diem."""
    if len(d) == 0:
        return d
    d = d[np.argsort(-d[:, -1])]
    x0, y0 = d[:, 0] - d[:, 2] / 2, d[:, 1] - d[:, 3] / 2
    x1, y1 = d[:, 0] + d[:, 2] / 2, d[:, 1] + d[:, 3] / 2
    area = d[:, 2] * d[:, 3]
    left = np.ones(len(d), bool)
    out = []
    for i in range(len(d)):
        if not left[i]:
            continue
        iw = np.clip(np.minimum(x1[i], x1) - np.maximum(x0[i], x0), 0, None)
        ih = np.clip(np.minimum(y1[i], y1) - np.maximum(y0[i], y0), 0, None)
        inter = iw * ih
        grp = left & (inter / (area[i] + area - inter + 1e-9) > iou_thr)
        w = d[grp, -1:]
        m = (d[grp, :-1] * w).sum(0) / w.sum()
        out.append(np.append(m, d[i, -1]))
        left &= ~grp
    return np.array(out)


def roi_iou(a, b) -> float:
    """IoU cua 2 vung (cx, cy, canh, goc) xap xi bang hop vuong khong xoay."""
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[2] / 2, a[0] + a[2] / 2, a[1] + a[2] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[2] / 2, b[0] + b[2] / 2, b[1] + b[2] / 2
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / (a[2] ** 2 + b[2] ** 2 - inter + 1e-9)


def hand_roi_from_landmarks(lm: np.ndarray):
    """HandLandmarksToRectCalculator + RectTransformation(scale 2.0, shift_y -0.1)."""
    p0 = lm[0]
    p1 = ((lm[6] + lm[14]) / 2 + lm[10]) / 2
    r = rotation(p0, p1)
    pts = lm[HAND_ROI_IDS, :2]
    c0 = (pts.min(0) + pts.max(0)) / 2
    cs, sn = math.cos(-r), math.sin(-r)
    q = (pts - c0) @ np.array([[cs, sn], [-sn, cs]])          # xoay -r
    lo, hi = q.min(0), q.max(0)
    pc = (lo + hi) / 2
    c = c0 + np.array([math.cos(r) * pc[0] - math.sin(r) * pc[1], math.sin(r) * pc[0] + math.cos(r) * pc[1]])
    w, h = hi - lo
    return transform_rect(c[0], c[1], w, h, r, 2.0, -0.1)


def pose_roi(p0, p1):
    """AlignmentPointsRects (tam p0, ban kinh |p1 - p0|, huong p0 -> p1) + RectTransformation(scale 1.25)."""
    d = float(np.linalg.norm(np.asarray(p1) - np.asarray(p0)))
    return transform_rect(p0[0], p0[1], 2 * d, 2 * d, rotation(p0, p1), 1.25)


class GpuDetector:
    """detect({camera: anh BGR}, {camera: (W, H) da calibrate}) -> {camera: {"hands": [...], "arms": {...}}} giong
    CamDetector cua pi_hands. Giu trang thai theo doi theo camera giua cac lan goi."""

    def __init__(self, onnx_dir: Path, device: str = "cuda"):
        import onnxruntime as ort

        if device == "cuda":
            try:
                ort.preload_dlls()  # CUDA/cuDNN tu cac goi pip nvidia-*
            except Exception:
                pass
            # TF32 lam landmark lech ~0.2; HEURISTIC: khong do het thuat toan cuDNN moi khi gap kich thuoc lo moi
            providers = [("CUDAExecutionProvider", {"use_tf32": 0, "cudnn_conv_algo_search": "HEURISTIC"}),
                         "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        def sess(name):
            return ort.InferenceSession(str(Path(onnx_dir) / f"{name}.onnx"), providers=providers)

        self.palm, self.hand = sess("hand_detector"), sess("hand_landmarks_detector")
        self.pose_det, self.pose = sess("pose_detector"), sess("pose_landmarks_detector")
        self.provider = self.hand.get_providers()[0]
        self.tracks: dict[str, dict] = {}   # camera -> {"hands": [roi], "pose": roi | None, "pose_wait": so khung}
        self.pool = ThreadPoolExecutor(8)
        self.branch = ThreadPoolExecutor(2)
        self.timing: dict[str, float] = {}

    @staticmethod
    def prepare(bgr: np.ndarray) -> dict:
        """1 camera, 1 lan trong thread pool: RGB + anh letterbox cho palm detector va pose detector."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return {"rgb": rgb, "palm": letterbox(rgb, PALM_SIZE), "posed": letterbox(rgb, POSE_DET_SIZE)}

    # ---------- nhanh ban tay
    def _hands(self, names, prep):
        import time

        t0 = time.perf_counter()
        imgs = {n: prep[n]["rgb"] for n in names}
        # camera da theo doi du MAX_HANDS ban tay: khong can palm detector (nhu MediaPipe)
        find = [n for n in names if len(self.tracks.get(n, {}).get("hands", [])) < MAX_HANDS]
        dets = {}
        if find:
            raw, score = run_padded(self.palm, None, np.stack([prep[n]["palm"][0] for n in find]))
            for i, n in enumerate(find):
                dets[n] = weighted_nms(decode(raw[i], score[i], PALM_ANCHORS, PALM_SIZE, 7, HAND_MIN_SCORE))
        rois = []  # (camera, roi)
        for n in names:
            _, k, tx, ty = prep[n]["palm"]
            cand = [(r, True, 1.0) for r in self.tracks.get(n, {}).get("hands", [])]
            for det in dets.get(n, []):
                cx, cy, w, h = (det[0] - tx) / k, (det[1] - ty) / k, det[2] / k, det[3] / k
                kp = (det[4:18].reshape(7, 2) - [tx, ty]) / k
                r = transform_rect(cx, cy, w, h, rotation(kp[0], kp[2]), 2.6, -0.5)
                if all(roi_iou(r, c[0]) < 0.5 for c in cand):
                    cand.append((r, False, det[-1]))
            rois += [(n, r) for r, _, _ in cand[:MAX_HANDS]]
        t1 = time.perf_counter()
        out = {n: [] for n in names}
        new_tracks = {n: [] for n in names}
        if rois:
            crops = list(self.pool.map(lambda nr: crop(imgs[nr[0]], nr[1], HAND_SIZE), rois))
            lm, presence, hand = run_padded(self.hand, ["Identity", "Identity_1", "Identity_2"], np.stack(crops))
            for j, (n, r) in enumerate(rois):
                if presence[j, 0] < HAND_PRESENCE:
                    continue
                px = uncrop(lm[j].reshape(21, 3), r, HAND_SIZE)
                roi = hand_roi_from_landmarks(px)
                if any(roi_iou(roi, t) > 0.5 for t in new_tracks[n]):  # 2 vung cat ra cung 1 ban tay
                    continue
                new_tracks[n].append(roi)
                right = float(hand[j, 0])
                out[n].append({"px": px, "side": "Right" if right > 0.5 else "Left",
                               "score": max(right, 1 - right), "presence": float(presence[j, 0])})
        for n in names:
            self.tracks.setdefault(n, {})["hands"] = new_tracks[n]
        self.timing["hand_det_ms"] = (t1 - t0) * 1000
        self.timing["hand_lm_ms"] = (time.perf_counter() - t1) * 1000
        return out

    # ---------- nhanh pose (chi lay co tay / khuyu tay)
    def _poses(self, names, prep):
        import time

        t0 = time.perf_counter()
        imgs = {n: prep[n]["rgb"] for n in names}
        tr = {n: self.tracks.setdefault(n, {}) for n in names}
        lost = [n for n in names if tr[n].get("pose") is None]
        need = []
        for n in lost:  # khong thay nguoi: thu lai detector moi POSE_RETRY khung
            tr[n]["pose_wait"] = tr[n].get("pose_wait", 0) - 1
            if tr[n]["pose_wait"] <= 0:
                need.append(n)
                tr[n]["pose_wait"] = POSE_RETRY
        rois = {n: tr[n]["pose"] for n in names if n not in lost}
        if need:
            raw, score = run_padded(self.pose_det, None, np.stack([prep[n]["posed"][0] for n in need]))
            for i, n in enumerate(need):
                _, k, tx, ty = prep[n]["posed"]
                d = weighted_nms(decode(raw[i], score[i], POSE_ANCHORS, POSE_DET_SIZE, 4, POSE_MIN_SCORE))
                if len(d):
                    kp = (d[0, 4:12].reshape(4, 2) - [tx, ty]) / k
                    rois[n] = pose_roi(kp[0], kp[1])
        t1 = time.perf_counter()
        out = {n: {} for n in names}
        order = [n for n in names if n in rois]
        if order:
            crops = list(self.pool.map(lambda n: crop(imgs[n], rois[n], POSE_SIZE), order))
            lm, presence = run_padded(self.pose, ["Identity", "Identity_1"], np.stack(crops))
            for j, n in enumerate(order):
                if presence[j, 0] < POSE_PRESENCE:  # model da ra xac suat (visibility thi la logit)
                    self.tracks.setdefault(n, {})["pose"] = None
                    continue
                L = lm[j].reshape(39, 5)
                px = uncrop(L, rois[n], POSE_SIZE)
                vis = sigmoid(L[:, 3])
                self.tracks.setdefault(n, {})["pose"] = pose_roi(px[33], px[34])
                h, w = imgs[n].shape[:2]
                for key, (iw, ie) in {"L": (15, 13), "R": (16, 14)}.items():
                    out[n][key] = {"wrist": px[iw], "vw": float(vis[iw]), "elbow": px[ie], "ve": float(vis[ie]),
                                   "inside": 0 <= px[ie, 0] <= w and 0 <= px[ie, 1] <= h}
        for n in names:
            if n not in order:
                tr[n]["pose"] = None
        self.timing["pose_det_ms"] = (t1 - t0) * 1000
        self.timing["pose_lm_ms"] = (time.perf_counter() - t1) * 1000
        return out

    def detect(self, imgs: dict, sizes: dict, pose: bool = True) -> dict:
        """imgs: {camera: anh BGR (co the da thu nho) hoac ket qua prepare/decode_jpegs}; sizes: {camera: (W, H) anh
        da calibrate} -> toa do px theo sizes."""
        names = list(imgs)
        raw = [n for n in names if isinstance(imgs[n], np.ndarray)]
        prep = dict(imgs)
        prep.update(zip(raw, self.pool.map(lambda n: self.prepare(imgs[n]), raw)))
        jh = self.branch.submit(self._hands, names, prep)
        jp = self.branch.submit(self._poses, names, prep) if pose else None
        hands = jh.result()
        arms = jp.result() if jp else {n: {} for n in names}
        out = {}
        for n in names:
            h, w = prep[n]["rgb"].shape[:2]
            W, H = sizes.get(n) or (w, h)
            sx, sy = W / w, H / h
            for hd in hands[n]:
                hd["px"] = hd["px"] * [sx, sy]
            for a in arms[n].values():
                a["wrist"], a["elbow"] = a["wrist"] * [sx, sy], a["elbow"] * [sx, sy]
            out[n] = {"hands": hands[n], "arms": arms[n]}
        return out

    def decode_jpegs(self, jpegs: dict) -> dict:
        """{camera: JPEG} -> {camera: prepare(anh o 1/2)}: giai ma + chuan bi dau vao detector trong 1 tac vu / camera
        (song song, OpenCV nha GIL)."""
        import time

        def one(n):
            im = cv2.imdecode(np.frombuffer(jpegs[n], np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
            return None if im is None else self.prepare(im)

        t0 = time.perf_counter()
        names = list(jpegs)
        out = {n: p for n, p in zip(names, self.pool.map(one, names)) if p is not None}
        self.timing["decode_ms"] = (time.perf_counter() - t0) * 1000
        return out

    def describe_timing(self) -> str:
        t = self.timing
        return (f"giai ma {t.get('decode_ms', 0):.0f} | palm {t.get('hand_det_ms', 0):.0f} + tay {t.get('hand_lm_ms', 0):.0f}"
                f" | pose det {t.get('pose_det_ms', 0):.0f} + lm {t.get('pose_lm_ms', 0):.0f} ms")
