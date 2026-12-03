"""Khung xuong tay 3D (khuyu tay -> dau ngon) tu 8 camera Pi, trong he world cua extrinsic (cameras.yaml).

Pipeline (thread rieng, chay khi bat che do tay trong pi-cams, phim H):
1. Bo anh dong bo: moc t = timestamp cam bien moi nhat ma MOI camera con song deu da co; moi camera lay khung co
   timestamp gan t nhat, lech qua SYNC_TOL_S thi bo camera do khoi bo anh (dong ho Pi lech / mat khung). Cac camera da
   dong bo PTP + libcamera rpi.sync nen lech ~0.05 ms: moi diem 2D trong 1 bo anh la cung mot thoi diem.
2. MediaPipe HandLandmarker (21 diem/ban tay + trai/phai) va PoseLandmarker (chi lay co tay + khuyu tay):
   - GPU (mac dinh khi co CUDA): cung cac model, chuyen sang ONNX, ca 8 camera chay trong 1 lo (tools/pi_hands_gpu.py);
   - CPU: MediaPipe Tasks, moi camera 1 bo landmarker o che do VIDEO, 8 camera song song.
3. Ghep cung mot ban tay giua cac camera: triangulate thu tung cap phat hien (2 camera khac nhau), dem cac camera khac
   co phat hien chieu lai khop (trung vi sai so < INLIER_PX) -> cap nhieu camera khop nhat thang -> lap cho tay thu 2.
4. Triangulate DLT tren moi camera khop; voi tung diem, camera lech > POINT_PX (hoac > 2 lan trung vi) bi bo roi giai lai.
5. Trai/phai: bau cua cac camera (nhan MediaPipe x do tin cay) + quan tinh tu khung truoc (theo vi tri co tay).
   Nhan cua HandLandmarker phan biet theo hinh dang ban tay; da kiem tra tren anh KHONG lat (mediapipe 1.2.0): nhan dung
   tay that, nen khong dao (tai lieu MediaPipe noi anh phai lat guong - khong dung voi ban nay). Nhan trai/phai cua
   Pose thi theo vi tri trong anh (gia dinh nguoi quay mat ve camera) -> khong dung de chon tay.
6. Khuyu tay: tren moi camera, canh tay Pose co co tay gan hinh chieu co tay 3D nhat (va khuyu tay nhin thay ro) cho
   1 quan sat khuyu tay; triangulate (chon cap camera nhieu quan sat khop nhat), bo neu canh tay dai bat thuong.
7. Loc One Euro theo thoi gian (de hien thi muot); `raw` giu ket qua chua loc.

Toa do: he world cua cameras.yaml (tools/pi_extrinsics.py: tam cube o lan chup dau, z len neu nap cube o tren), m.
Diem 0..20 = MediaPipe hand landmarks (0 co tay, 4 dau ngon cai, 8 tro, 12 giua, 16 ap ut, 20 ut), 21 = khuyu tay.
"""

from __future__ import annotations

import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import yaml

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "mediapipe"
MODEL_URLS = {
    "hand_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "pose_landmarker_full.task":
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
}
SYNC_TOL_S = 0.004     # khung lech moc chung hon muc nay (s) khong vao bo anh (chu ky khung 33 ms)
PAIR_PX = 15.0         # trung vi sai so chieu lai cua 1 cap phat hien de thanh ung vien ban tay
INLIER_PX = 25.0       # trung vi sai so de 1 camera khac duoc tinh la thay cung ban tay
POINT_PX = 20.0        # 1 diem tren 1 camera lech hon (va > 2 lan trung vi) thi bo camera do cho diem do
ELBOW_PX = 40.0        # Pose kem chinh xac hon ban tay
FOREARM_M = (0.15, 0.40)   # do dai co tay - khuyu tay hop ly
PALM_M = (0.04, 0.16)      # co tay - goc ngon giua (diem 9) hop ly
MIN_VIEWS = 2
CUBE_RMS_PX = 2.0      # pose cube cua 1 camera kem hon (tag khong khop 1 cube) khong dung de ve cube 3D
SIDES = ("Right", "Left")
SIDE_VI = {"Right": "phai", "Left": "trai"}
HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
ELBOW = 21
BONES = HAND_BONES + [(0, ELBOW)]
POSE_ARMS = {"L": (15, 13), "R": (16, 14)}  # (co tay, khuyu tay) cua PoseLandmarker; nhan theo vi tri trong anh


def ensure_models() -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in MODEL_URLS.items():
        path = MODEL_DIR / name
        if not path.exists():
            print(f"Tai model MediaPipe {name} ...", flush=True)
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(path)
    return MODEL_DIR


def latest_cameras(root: Path) -> Path | None:
    found = sorted(root.glob("2*_*/cameras.yaml"))
    return found[-1] if found else None


# ------------------------------------------------------------------ hinh hoc

class Cam:
    def __init__(self, name: str, K, dist, T, size):
        self.name = name
        self.K = np.asarray(K, float).reshape(3, 3)
        self.dist = np.asarray(dist, float).ravel()
        T = np.asarray(T, float)
        self.R, self.t = T[:3, :3], T[:3, 3]
        self.P = T[:3, :4]                 # chieu diem world -> toa do chuan hoa (da khu meo)
        self.size = tuple(int(v) for v in size)
        self.center = -self.R.T @ self.t
        self.rvec = cv2.Rodrigues(self.R)[0]

    def normalize(self, px: np.ndarray) -> np.ndarray:
        """Diem anh (co meo, px theo image_size) -> toa do chuan hoa da khu meo (N, 2)."""
        return cv2.undistortPoints(np.asarray(px, np.float64).reshape(-1, 1, 2), self.K, self.dist).reshape(-1, 2)

    def project(self, X: np.ndarray) -> np.ndarray:
        """Diem world (N, 3) -> diem anh co meo (N, 2) px."""
        return cv2.projectPoints(np.asarray(X, np.float64).reshape(-1, 1, 3), self.rvec, self.t, self.K,
                                 self.dist)[0].reshape(-1, 2)

    def project_visible(self, X: np.ndarray) -> np.ndarray:
        """Nhu project, nhung diem NaN / sau camera / ngoai anh qua 25 % -> NaN (ngoai vung calibrate, mo hinh meo
        da thuc cho toa do vo nghia)."""
        out = np.full((len(X), 2), np.nan)
        ok = np.isfinite(X).all(1)
        Xc = X[ok] @ self.R.T + self.t
        u = self.K[:2, :2] @ (Xc[:, :2] / np.maximum(Xc[:, 2:], 1e-9)).T + self.K[:2, 2:]
        w, h = self.size
        inside = (Xc[:, 2] > 0.05) & (u[0] > -0.25 * w) & (u[0] < 1.25 * w) & (u[1] > -0.25 * h) & (u[1] < 1.25 * h)
        idx = np.flatnonzero(ok)[inside]
        if len(idx):
            out[idx] = self.project(X[idx])
        return out

    def error_px(self, X: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Sai so chieu lai (px, xap xi = sai so chuan hoa x fx) cua diem world X (N, 3) voi quan sat x (N, 2)
        chuan hoa; diem sau camera -> inf."""
        Xc = X @ self.R.T + self.t
        z = Xc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            e = np.linalg.norm(Xc[:, :2] / z[:, None] - x, axis=1) * self.K[0, 0]
        return np.where(z > 1e-3, e, np.inf)


class Rig:
    """Camera da calibrate tu cameras.yaml (schema palm.mocap.cameras.v1), khoa = ten ROS (pi1/cam0, ...)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.mtime = self.path.stat().st_mtime
        data = yaml.safe_load(self.path.read_text())
        self.cams = {}
        self.std_mm = {}
        for c in data["cameras"].values():
            if c.get("K") is None or c.get("T_cam_world") is None:
                continue
            self.cams[c["ros_camera"]] = Cam(c["ros_camera"], c["K"], c["dist"], c["T_cam_world"], c["image_size"])
            self.std_mm[c["ros_camera"]] = c.get("std_position_mm")
        self.snapshots = (data.get("report") or {}).get("snapshots", 0)
        self.cube_edge = float((data.get("cube") or {}).get("edge_m", 0.06))
        self.table_z = -self.cube_edge / 2  # world = tam cube luc chup extrinsic, cube dat tren ban

    def describe(self) -> str:
        std = [v for v in self.std_mm.values() if v is not None]
        return (f"{self.path.parent.name}: {len(self.cams)} camera, {self.snapshots} lan chup cube"
                + (f", std vi tri toi da {max(std):.0f} mm" if std else ""))


def triangulate(Ps: np.ndarray, xs: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """DLT cho N diem tren V camera. Ps (V, 3, 4), xs (V, N, 2) chuan hoa, w (V, N) trong so 0/1 (0 = bo camera do
    cho diem do). -> (N, 3). Co the them 1 chieu lo o dau moi mang: Ps (B, V, 3, 4), xs (B, V, N, 2) -> (B, N, 3)."""
    if Ps.ndim == 3:
        return triangulate(Ps[None], xs[None], None if w is None else w[None])[0]
    B, V, N = xs.shape[:3]
    xt = xs.transpose(0, 2, 1, 3)                        # (B, N, V, 2)
    A = np.empty((B, N, 2 * V, 4))
    A[:, :, 0::2] = xt[..., 0, None] * Ps[:, None, :, 2] - Ps[:, None, :, 0]
    A[:, :, 1::2] = xt[..., 1, None] * Ps[:, None, :, 2] - Ps[:, None, :, 1]
    if w is not None:
        A *= np.repeat(w.transpose(0, 2, 1), 2, axis=2)[..., None]
    # Diem huu han (w = 1): A[:, :3] X = -A[:, 3] -> phuong trinh chuan 3x3. Nhanh hon SVD 4x4 nhieu lan khi giai
    # hang nghin diem (moi cap ung vien x 21 diem); ket qua nhu SVD voi diem truoc camera.
    M, b = A[..., :3], -A[..., 3]
    MtM = np.einsum("...ki,...kj->...ij", M, M) + 1e-12 * np.eye(3)
    return np.linalg.solve(MtM, np.einsum("...ki,...k->...i", M, b)[..., None])[..., 0]


def errors(cams: list[Cam], X: np.ndarray, xs: np.ndarray) -> np.ndarray:
    return np.stack([c.error_px(X, x) for c, x in zip(cams, xs)])  # (V, N)


def fit_points(cams: list[Cam], xs: np.ndarray, point_px: float = POINT_PX):
    """Triangulate + bo camera lech tung diem. -> X (N, 3), w (V, N) camera dung cho moi diem, err (V, N) px."""
    Ps = np.stack([c.P for c in cams])
    X = triangulate(Ps, xs)
    err = errors(cams, X, xs)
    if len(cams) > 2:
        w = (err <= np.maximum(point_px, 2 * np.median(err, axis=0))).astype(float)
        ok = w.sum(0) >= 2
        w[:, ~ok] = 1.0
        X = triangulate(Ps, xs, w)
        err = errors(cams, X, xs)
    else:
        w = np.ones_like(err)
    return X, w, err


class OneEuro:
    """Loc One Euro tung toa do (bo qua NaN; diem mat > 0.5 s thi bat dau lai)."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 10.0, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(dt, cutoff):
        return 1.0 / (1.0 + 1.0 / (2 * np.pi * cutoff * dt))

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, float)
        if self.x is None or t - self.t > 0.5 or t <= self.t:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = t - self.t
        fresh = ~np.isfinite(self.x) & np.isfinite(x)   # diem vua xuat hien lai
        self.x[fresh], self.dx[fresh] = x[fresh], 0.0
        ok = np.isfinite(x) & ~fresh
        dx = np.zeros_like(x)
        dx[ok] = (x[ok] - self.x[ok]) / dt
        a_d = self._alpha(dt, self.d_cutoff)
        self.dx[ok] = a_d * dx[ok] + (1 - a_d) * self.dx[ok]
        a = self._alpha(dt, self.min_cutoff + self.beta * np.abs(self.dx[ok]))
        self.x[ok] = a * x[ok] + (1 - a) * self.x[ok]
        self.x[~np.isfinite(x)] = np.nan
        self.t = t
        return self.x.copy()


# ------------------------------------------------------------------ MediaPipe tren 1 camera

class CamDetector:
    """HandLandmarker + PoseLandmarker o che do VIDEO cho 1 camera (chi goi tu 1 thread moi luc)."""

    def __init__(self, model_dir: Path, pose: bool = True):
        from mediapipe.tasks.python import BaseOptions, vision

        self.hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_dir / "hand_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO, num_hands=2, min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5, min_tracking_confidence=0.5))
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_dir / "pose_landmarker_full.task")),
            running_mode=vision.RunningMode.VIDEO, num_poses=1)) if pose else None
        self.last_ms = -1

    def __call__(self, jpeg: bytes, stamp: float, size: tuple[int, int] | None, pose: bool = True) -> dict | None:
        import mediapipe as mp

        # Giai ma o 1/2 (640x480 tu 1280x960): ban tay o 0.5-1 m van rong > 100 px, MediaPipe cat ban tay ve 224 px.
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
        if bgr is None:
            return None
        W, H = size or (bgr.shape[1] * 2, bgr.shape[0] * 2)  # toa do chuan hoa x kich thuoc anh da calibrate (cung FOV)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        ms = max(int(round(stamp * 1000)), self.last_ms + 1)  # VIDEO: timestamp phai tang dan
        self.last_ms = ms
        hr = self.hand.detect_for_video(img, ms)
        hands = []
        for lms, hd in zip(hr.hand_landmarks, hr.handedness):
            px = np.array([[p.x * W, p.y * H] for p in lms])
            hands.append({"px": px, "side": hd[0].category_name, "score": float(hd[0].score)})
        arms = {}
        if pose and self.pose is not None:
            pr = self.pose.detect_for_video(img, ms)
            if pr.pose_landmarks:
                lm = pr.pose_landmarks[0]
                for k, (iw, ie) in POSE_ARMS.items():
                    arms[k] = {"wrist": np.array([lm[iw].x * W, lm[iw].y * H]), "vw": float(lm[iw].visibility),
                               "elbow": np.array([lm[ie].x * W, lm[ie].y * H]), "ve": float(lm[ie].visibility),
                               "inside": 0 <= lm[ie].x <= 1 and 0 <= lm[ie].y <= 1}
        return {"hands": hands, "arms": arms}


def make_gpu_detector(model_dir: Path):
    """GpuDetector tren CUDA tu models/mediapipe/onnx (tools/mp_to_onnx.py). Thieu model hoac khong co CUDA -> loi
    (de dung MediaPipe CPU: ONNX tren CPU cham hon MediaPipe CPU)."""
    from pi_hands_gpu import GpuDetector

    onnx_dir = Path(model_dir) / "onnx"
    missing = [n for n in ("hand_detector", "hand_landmarks_detector", "pose_detector", "pose_landmarks_detector")
               if not (onnx_dir / f"{n}.onnx").exists()]
    if missing:
        raise FileNotFoundError(f"thieu {onnx_dir}/{missing[0]}.onnx: chay tools/mp_to_onnx.py (xem README)")
    det = GpuDetector(onnx_dir)
    if det.provider != "CUDAExecutionProvider":
        raise RuntimeError(f"ONNX Runtime khong co CUDA (provider {det.provider})")
    return det


# ------------------------------------------------------------------ ghep nhieu camera

def associate(rig: Rig, dets: dict) -> list[dict]:
    """Phat hien 2D cua tung camera -> toi da 2 ban tay 3D. Moi ban tay: X (21, 3), views {cam: chi so phat hien},
    err (trung vi px), vote (> 0 = phai)."""
    names = [n for n in dets if n in rig.cams and dets[n] is not None and dets[n]["hands"]]
    cams = [rig.cams[n] for n in names]
    ci, idx, xs, side, score = [], [], [], [], []   # moi phat hien: camera, chi so trong camera, toa do chuan hoa, ...
    for c, n in enumerate(names):
        for i, h in enumerate(dets[n]["hands"]):
            ci.append(c)
            idx.append(i)
            xs.append(cams[c].normalize(h["px"]))
            side.append(h["side"])
            score.append(h["score"])
    M = len(ci)
    if M < 2:
        return []
    ci, x = np.array(ci), np.stack(xs)                     # (M,), (M, 21, 2)
    Ps = np.stack([c.P for c in cams])
    fx = np.array([c.K[0, 0] for c in cams])[ci]

    def med_err(X):
        """X (B, 21, 3) -> (B, M) trung vi sai so chieu lai (px) cua moi ung vien voi moi phat hien."""
        Xc = (np.einsum("cij,bnj->bcni", Ps[:, :, :3], X) + Ps[None, :, None, :, 3])[:, ci]   # (B, M, 21, 3)
        z = Xc[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.linalg.norm(Xc[..., :2] / z[..., None] - x[None], axis=-1) * fx[None, :, None]
        return np.median(np.where(z > 1e-3, d, np.inf), axis=2)

    def pick(row, free):
        """{phat hien: sai so}: moi camera phat hien khop nhat (< INLIER_PX) trong cac phat hien chua dung."""
        out, seen = {}, set()
        for k in np.argsort(row):
            if row[k] >= INLIER_PX:
                break
            if free[k] and ci[k] not in seen:
                seen.add(ci[k])
                out[int(k)] = float(row[k])
        return out

    hands, free = [], np.ones(M, bool)
    for _ in range(2):
        pairs = np.array([(a, b) for a, b in combinations(np.flatnonzero(free), 2) if ci[a] != ci[b]])
        if not len(pairs):
            break
        a, b = pairs.T
        Xp = triangulate(Ps[np.stack([ci[a], ci[b]], 1)], np.stack([x[a], x[b]], 1))   # moi cap 1 lan giai
        med = med_err(Xp)
        r = np.arange(len(pairs))
        palm = np.linalg.norm(Xp[:, 9] - Xp[:, 0], axis=1)
        ok = (med[r, a] < PAIR_PX) & (med[r, b] < PAIR_PX) & (palm > PALM_M[0]) & (palm < PALM_M[1])
        best = None
        for p in np.flatnonzero(ok):
            inl = pick(med[p], free)
            s = (len(inl), -np.mean(list(inl.values())))
            if len(inl) >= MIN_VIEWS and (best is None or s > best[0]):
                best = (s, inl)
        if best is None:
            break
        inl = best[1]
        for _ in range(3):  # giai lai voi moi camera khop -> tim lai camera khop
            ks = sorted(inl)
            X, w, err = fit_points([cams[ci[k]] for k in ks], x[ks])
            new = pick(med_err(X[None])[0], free)
            if set(new) == set(inl) or len(new) < MIN_VIEWS:
                break
            inl = new
        ks = sorted(inl)
        X, w, err = fit_points([cams[ci[k]] for k in ks], x[ks])
        free[ks] = False
        vote = sum(score[k] * (1 if side[k] == "Right" else -1) for k in ks)
        hands.append({"X": X, "views": {names[ci[k]]: idx[k] for k in ks}, "vote": vote,
                      "err": float(np.median(err[w > 0])), "points_views": w.sum(0)})
    return hands


def assign_sides(hands: list[dict], prev: dict) -> None:
    """Gan 'side' cho moi ban tay: bau MediaPipe + quan tinh (ban tay khung truoc gan co tay nhat, < 10 cm)."""
    for h in hands:
        h["score"] = h["vote"]
        for side, Xp in prev.items():
            if np.isfinite(Xp[0]).all() and np.linalg.norm(Xp[0] - h["X"][0]) < 0.10:
                h["score"] += (1.5 if side == "Right" else -1.5)
    if len(hands) == 2:
        a, b = hands
        a["side"], b["side"] = ("Right", "Left") if a["score"] >= b["score"] else ("Left", "Right")
    elif hands:
        hands[0]["side"] = "Right" if hands[0]["score"] >= 0 else "Left"


def find_elbows(rig: Rig, dets: dict, hands: list[dict]) -> None:
    """Them h['elbow'] (3,) hoac None, h['elbow_views'] cho moi ban tay: canh tay Pose co co tay gan hinh chieu co tay 3D."""
    obs = {id(h): [] for h in hands}
    for name, d in dets.items():
        cam = rig.cams.get(name)
        if cam is None or d is None or not d["arms"] or not hands:
            continue
        pairs = []
        for h in hands:
            wp = cam.project_visible(h["X"][:1])[0]
            # nguong theo co ban tay tren anh: co tay Pose thuong lech co tay MediaPipe vai chuc px
            scale = np.linalg.norm(cam.project_visible(h["X"][9:10])[0] - wp)
            for k, arm in d["arms"].items():
                dist = np.linalg.norm(arm["wrist"] - wp)
                if arm["vw"] > 0.3 and dist < max(40.0, 1.5 * scale):
                    pairs.append((dist, id(h), k))
        taken_h, taken_a = set(), set()
        for dist, hid, k in sorted(pairs):  # moi ban tay 1 canh tay, moi canh tay 1 ban tay
            if hid in taken_h or k in taken_a:
                continue
            taken_h.add(hid)
            taken_a.add(k)
            arm = d["arms"][k]
            if arm["ve"] > 0.5 and arm["inside"]:
                obs[hid].append((cam, cam.normalize(arm["elbow"])[0]))
    for h in hands:
        h["elbow"], h["elbow_views"] = None, 0
        o = obs[id(h)]
        if len(o) < 2:
            continue
        best = None
        for i, j in combinations(range(len(o)), 2):
            X = triangulate(np.stack([o[i][0].P, o[j][0].P]), np.stack([[o[i][1]], [o[j][1]]]))
            inl = [k for k, (c, x) in enumerate(o) if c.error_px(X, x[None])[0] < ELBOW_PX]
            if len(inl) >= 2 and (best is None or len(inl) > len(best)):
                best = inl
        if best is None:
            continue
        cams = [o[k][0] for k in best]
        E = triangulate(np.stack([c.P for c in cams]), np.stack([[o[k][1]] for k in best]))[0]
        if FOREARM_M[0] < np.linalg.norm(E - h["X"][0]) < FOREARM_M[1]:
            h["elbow"], h["elbow_views"] = E, len(best)


# ------------------------------------------------------------------ tracker

class HandTracker:
    """Chay pipeline trong thread rieng khi active; ket qua moi nhat o `result` (doc tu thread giao dien)."""

    def __init__(self, feeds: dict, cams_root: Path, cams_path: Path | None = None, side: str = "both", cube=None,
                 device: str = "auto"):
        self.feeds = feeds
        self.device = device      # "auto" (GPU neu co CUDA + model ONNX, khong thi CPU) / "gpu" / "cpu"
        self.gpu = None           # GpuDetector (pi_hands_gpu) khi chay GPU
        self.backend = ""
        self.cube = cube          # CubeTracker (pi_cube) de ve cube trong cua so 3D, hoac None
        self.show_cube = cube is not None
        self.cams_root, self.cams_path = cams_root, cams_path
        self.rig: Rig | None = None
        self.side = side          # "right" / "left" / "both": tay hien thi
        self.elbow = False        # chay Pose de lay khuyu tay (mac dinh tat: chi ban tay, Pose ton ~10-60 ms GPU)
        log = os.environ.get("PI_HANDS_LOG")
        self.log_dir = Path(log) if log else None
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        self._log_t = self._dump_t = 0.0
        self._dumps = 0
        self.active = False
        self.status = ""
        self.result: dict | None = None
        self.lock = threading.Lock()
        self.thread = None
        self.detectors: dict = {}
        self.pool = ThreadPoolExecutor(max(1, len(feeds)))
        self.filters = {s: OneEuro(min_cutoff=1.5, beta=20.0) for s in SIDES}  # beta lon: it tre khi tay di nhanh
        self.prev: dict = {}
        self.rate = 0.0
        self._last_t = 0.0
        self._rig_check = 0.0
        self.model_dir = None
        self.load_rig()

    def describe(self) -> str:
        return self.rig.describe() if self.rig else "CHUA CO extrinsic (cameras.yaml): chay che do Extrinsic (E) truoc"

    def load_rig(self) -> None:
        """Nap cameras.yaml chi dinh, hoac moi nhat trong cams_root (nap lai khi extrinsic vua giai ra file moi)."""
        path = self.cams_path or latest_cameras(self.cams_root)
        if path is None:
            self.rig = None
            return
        if self.rig is None or Path(path) != self.rig.path or Path(path).stat().st_mtime != self.rig.mtime:
            self.rig = Rig(Path(path))
            print(f"Tay 3D: extrinsic {self.rig.describe()}", flush=True)

    def set_active(self, on: bool) -> None:
        self.active = on
        self.set_cube(self.show_cube)
        if on and (self.thread is None or not self.thread.is_alive()):
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def set_cube(self, on: bool) -> None:
        """Hien cube trong cua so 3D: bat do cube AprilTag nen (tools/pi_cube.py) khi che do tay dang chay."""
        self.show_cube = on
        if self.cube is not None:
            self.cube.background = on and self.active

    def cube_world(self) -> dict | None:
        """Pose cube hien tai trong world: trung binh T_world_cube = T_cam_world^-1 T_cam_cube cua moi camera dang
        thay cube (RMS <= CUBE_RMS_PX). {T, n, spread_mm} hoac None. Do nen moi camera ~1 lan/1.2 s: cac camera lech gio
        nhau toi ~1.2 s (cube dung yen thi khong sao)."""
        if self.cube is None or self.rig is None:
            return None
        Ts = []
        for name, cam in self.rig.cams.items():
            r = self.cube.view(name, max_age=2.5)  # do nen: moi camera ~1 lan/1.2 s
            cb = r and r["cube"]
            if cb and cb["rms"] <= CUBE_RMS_PX:
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = cam.R.T @ cb["R"], cam.R.T @ (cb["t"] - cam.t)
                Ts.append(T)
        if not Ts:
            return None
        U, _, Vt = np.linalg.svd(np.sum([T[:3, :3] for T in Ts], axis=0))
        T = np.eye(4)
        T[:3, :3] = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        T[:3, 3] = np.median([T_[:3, 3] for T_ in Ts], axis=0)
        spread = max(np.linalg.norm(T_[:3, 3] - T[:3, 3]) for T_ in Ts) * 1000
        return {"T": T, "n": len(Ts), "spread_mm": float(spread)}

    def visible_sides(self) -> tuple[str, ...]:
        return {"right": ("Right",), "left": ("Left",)}.get(self.side, SIDES)

    # ---------- bo anh dong bo
    def synced_set(self) -> tuple[float, dict] | None:
        """(moc t, {camera: (stamp, received, jpeg)}) cua bo anh moi nhat chua xu ly, hoac None."""
        now = time.time()
        frames = {}
        for name, f in self.feeds.items():
            if name in self.rig.cams:
                fr = f.recent_frames()
                if fr and now - fr[-1][1] < 0.5:  # camera con phat anh
                    frames[name] = fr
        if len(frames) < MIN_VIEWS:
            return None
        t = min(fr[-1][0] for fr in frames.values())
        if t <= self._last_t + 1e-3:
            return None
        out = {}
        for name, fr in frames.items():
            best = min(fr, key=lambda x: abs(x[0] - t))
            if abs(best[0] - t) < SYNC_TOL_S:
                out[name] = best
        return t, out

    # ---------- vong lap
    def _loop(self):
        try:
            self.model_dir = ensure_models()
            if self.gpu is None and self.device in ("auto", "gpu"):
                try:
                    self.gpu = make_gpu_detector(self.model_dir)
                    self.backend = "GPU"
                except Exception as e:
                    if self.device == "gpu":
                        raise
                    print(f"Tay 3D: khong dung GPU ({e}) -> MediaPipe CPU", flush=True)
            if self.gpu is None:
                import mediapipe  # noqa: F401  (bao loi som neu thieu)

                self.backend = "CPU"
            print(f"Tay 3D: MediaPipe tren {self.backend}" + (f" ({self.gpu.provider})" if self.gpu else ""), flush=True)
        except Exception as e:  # khong co mang / mediapipe / GPU
            self.status = f"Khong nap duoc MediaPipe: {e}"
            self.active = False
            return
        # Day chuyen 2 tang: thread nay nhan dien bo anh k+1 trong luc thread `fuser` ghep 3D bo anh k
        # (toi da 1 bo cho ghep, de do tre khong don lai).
        fuser = ThreadPoolExecutor(1)
        pending = None
        self._times = []
        while self.active:
            if time.time() - self._rig_check > 2.0:
                self._rig_check = time.time()
                self.load_rig()
            if self.rig is None:
                self.status = self.describe()
                time.sleep(0.5)
                continue
            got = self.synced_set()
            if got is None:
                time.sleep(0.003)
                continue
            t, frames = got
            self._last_t = t
            try:
                det = self.detect(t, frames)
            except Exception as e:  # khong de thread chet vi 1 bo anh loi
                import traceback

                traceback.print_exc()
                self.status = f"Loi nhan dien: {e}"
                continue
            if pending is not None:
                pending.result()
            pending = fuser.submit(self._fuse_publish, det)
        fuser.shutdown(wait=True)

    def _fuse_publish(self, det: dict) -> None:
        try:
            res = self.fuse(det)
        except Exception as e:
            import traceback

            traceback.print_exc()
            self.status = f"Loi ghep: {e}"
            return
        self._times.append(time.perf_counter())
        self._times = [x for x in self._times if self._times[-1] - x < 2.0]
        n = len(self._times)
        self.rate = (n - 1) / (self._times[-1] - self._times[0]) if n > 1 else 0.0
        res["rate"] = self.rate
        with self.lock:
            self.result = res
        self.status = ""
        if self.log_dir is not None:
            self._log(det, res)

    def _log(self, det: dict, res: dict) -> None:
        """Chan doan (bien moi truong PI_HANDS_LOG=<thu muc>): 2 dong/s so tay 2D tung camera + ket qua 3D vao
        hands.log; bo anh co tay 2D ma khong ra tay 3D nao -> luu JPEG (toi da 1 bo/2 s, 30 bo) de phat lai."""
        now = time.time()
        n2d = {n: len(d["hands"]) for n, d in det["dets"].items() if d and d["hands"]}
        if now - self._log_t >= 0.5:
            self._log_t = now
            hands = " ".join(f"{s}: {len(h['views'])} cam {h['err']:.1f} px" for s, h in res["hands"].items())
            with open(self.log_dir / "hands.log", "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%H:%M:%S')} 2D {n2d or '-'} | 3D {hands or '-'}\n")
        if n2d and not res["hands"] and now - self._dump_t >= 2.0 and self._dumps < 30:
            self._dump_t, self._dumps = now, self._dumps + 1
            out = self.log_dir / time.strftime("%H%M%S")
            out.mkdir(parents=True, exist_ok=True)
            for n, fr in det["frames"].items():
                (out / f"{n.replace('/', '_')}.jpg").write_bytes(fr[2])

    def _detector(self, name: str) -> CamDetector:
        if name not in self.detectors:
            self.detectors[name] = CamDetector(self.model_dir)
        return self.detectors[name]

    def process(self, t: float, frames: dict) -> dict:
        """Nhan dien + ghep 1 bo anh (khong day chuyen; dung khi thu offline)."""
        return self.fuse(self.detect(t, frames))

    def detect(self, t: float, frames: dict) -> dict:
        """MediaPipe tren moi camera cua bo anh -> {t, frames, dets, detect_ms}."""
        t0 = time.perf_counter()
        if self.gpu is not None:  # ca 8 camera trong 1 lo tren GPU
            imgs = self.gpu.decode_jpegs({n: fr[2] for n, fr in frames.items()})
            dets = self.gpu.detect(imgs, {n: self.rig.cams[n].size for n in imgs}, self.elbow)
        else:  # moi camera 1 bo MediaPipe CPU, song song
            jobs = {name: self.pool.submit(lambda n=name, fr=fr: self._detector(n)(fr[2], fr[0], self.rig.cams[n].size,
                                                                                      self.elbow))
                    for name, fr in frames.items()}
            dets = {name: j.result() for name, j in jobs.items()}
        return {"t": t, "frames": frames, "dets": dets, "detect_ms": (time.perf_counter() - t0) * 1000}

    def fuse(self, det: dict) -> dict:
        """Ghep cac phat hien 2D cua 1 bo anh thanh khung xuong 3D (+ loc, chieu lai de ve)."""
        t, frames, dets = det["t"], det["frames"], det["dets"]
        t1 = time.perf_counter()
        hands = associate(self.rig, dets)
        assign_sides(hands, self.prev)
        if self.elbow:
            find_elbows(self.rig, dets, hands)
        out_hands = {}
        for h in hands:
            raw = np.vstack([h["X"], h["elbow"] if h.get("elbow") is not None else np.full(3, np.nan)])
            out_hands[h["side"]] = {"raw": raw, "X": self.filters[h["side"]](raw, t), "views": h["views"],
                                    "err": h["err"], "elbow_views": h.get("elbow_views", 0),
                                    "points_views": h["points_views"]}
        self.prev = {s: v["raw"] for s, v in out_hands.items()}
        proj = {}
        for name in frames:
            cam = self.rig.cams[name]
            proj[name] = {s: cam.project_visible(v["X"]) for s, v in out_hands.items()}
        stamps = [fr[0] for fr in frames.values()]
        received = max(fr[1] for fr in frames.values())  # gio PC; t = gio cam bien (dong ho Pi, co the lech PC)
        return {"t": t, "received": received, "cams": sorted(frames), "spread_ms": (max(stamps) - min(stamps)) * 1000,
                "latency_ms": (time.time() - received) * 1000,
                "detect_ms": det["detect_ms"], "fuse_ms": (time.perf_counter() - t1) * 1000,
                "dets": dets, "hands": out_hands, "proj": proj, "missing": sorted(set(self.rig.cams) - set(frames))}

    def get(self) -> dict | None:
        with self.lock:
            return self.result

    def summary(self) -> str:
        r = self.get()
        if self.status:
            return self.status
        if r is None:
            return f"Dang khoi dong MediaPipe ... ({self.describe()})"
        text = (f"{len(r['cams'])} cam cung timestamp (lech {r['spread_ms']:.2f} ms)  {r['rate']:.0f} bo/s  "
                f"MediaPipe {self.backend} {r['detect_ms']:.0f} ms  ghep {r['fuse_ms']:.0f} ms  "
                f"tre {r['latency_ms']:.0f} ms" + (f" ({self.gpu.describe_timing()})" if self.gpu else ""))
        if r["missing"]:
            text += f"  | thieu {','.join(r['missing'])}"
        for s in self.visible_sides():
            h = r["hands"].get(s)
            if h is None:
                text += f"  | tay {SIDE_VI[s]}: khong thay"
            else:
                text += (f"  | tay {SIDE_VI[s]}: {len(h['views'])} cam, {h['err']:.1f} px, "
                         + (f"khuyu {h['elbow_views']} cam" if h["elbow_views"] else "khong thay khuyu"))
        return text


# ------------------------------------------------------------------ cua so 3D

def make_view(tracker: HandTracker):
    """Cua so 3D (pyqtgraph OpenGL): luoi mat ban, truc world, camera (hinh chop), khung xuong tay."""
    import pyqtgraph.opengl as gl
    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QVector3D
    from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

    pi_colors = [(1.0, 0.39, 0.39, 1), (1.0, 0.7, 0.24, 1), (0.35, 0.86, 0.35, 1), (0.31, 0.67, 1.0, 1)]
    hand_colors = {"Right": ((1.0, 0.55, 0.15, 1), (1.0, 0.85, 0.3, 1)), "Left": ((0.2, 0.8, 1.0, 1), (0.6, 1.0, 0.9, 1))}

    class HandView(QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Tay 3D - he world (cam: phai, xanh: trai, mm)")
            self.resize(900, 760)
            self.setStyleSheet("background:#111; color:#ddd;")
            v = QVBoxLayout(self)
            v.setContentsMargins(4, 4, 4, 4)
            bar = QHBoxLayout()
            self.side_box = QComboBox()
            for label, key in (("Ca hai tay", "both"), ("Tay phai", "right"), ("Tay trai", "left")):
                self.side_box.addItem(label, key)
            self.side_box.setCurrentIndex(self.side_box.findData(tracker.side))
            self.side_box.currentIndexChanged.connect(lambda *_: setattr(tracker, "side", self.side_box.currentData()))
            self.info = QLabel()
            self.info.setStyleSheet("font: 9pt Consolas; color:#cdc;")
            self.info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)  # chu dai khong noi rong cua so
            self.cube_box = QCheckBox("Cube")
            self.cube_box.setChecked(tracker.show_cube)
            self.cube_box.setEnabled(tracker.cube is not None)
            self.cube_box.toggled.connect(tracker.set_cube)
            bar.addWidget(QLabel("Hien thi"))
            bar.addWidget(self.side_box)
            bar.addWidget(self.cube_box)
            bar.addWidget(self.info, 1)
            v.addLayout(bar)
            self.view = gl.GLViewWidget()
            self.view.setBackgroundColor((18, 18, 18))
            v.addWidget(self.view, 1)
            self.static = []
            self.rig = None
            self.items = {}
            for s in SIDES:
                bones = gl.GLLinePlotItem(mode="lines", width=3, antialias=True, color=hand_colors[s][0])
                forearm = gl.GLLinePlotItem(mode="lines", width=6, antialias=True, color=hand_colors[s][0])
                joints = gl.GLScatterPlotItem(size=9, color=hand_colors[s][1], pxMode=True)
                elbow = gl.GLScatterPlotItem(size=16, color=hand_colors[s][0], pxMode=True)
                label = gl.GLTextItem(color=hand_colors[s][1])
                for it in (bones, forearm, joints, elbow, label):
                    it.setVisible(False)
                    self.view.addItem(it)
                self.items[s] = (bones, forearm, joints, elbow, label)
            self.cube_items = []      # ve trong he cube, dat pose bang setTransform
            self.cube_label = None
            self.cube_last = None     # pose cube do duoc lan cuoi (world)
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.refresh)
            self.timer.start(16)  # ~60 Hz: khong cong them toi 33 ms tre hien thi

        def build_static(self):
            """Mat ban (luoi 5 cm), truc world 10 cm, camera = hinh chop 8 cm theo goc nhin + ten."""
            for it in self.static:
                self.view.removeItem(it)
            self.static = []
            rig = self.rig = tracker.rig
            if rig is None:
                return
            grid = gl.GLGridItem(color=(70, 70, 70, 255))
            grid.setSize(2.0, 2.0)
            grid.setSpacing(0.05, 0.05)
            grid.translate(0, 0, rig.table_z)
            axes = gl.GLAxisItem()
            axes.setSize(0.1, 0.1, 0.1)
            self.static += [grid, axes]
            centers = []
            for name, cam in sorted(rig.cams.items()):
                col = pi_colors[(int(name.split("/")[0][2:]) - 1) % 4]
                w, h = cam.size
                rays = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float) @ np.linalg.inv(cam.K).T
                corners = cam.center + (rays * 0.08) @ cam.R  # R^T * ray
                seg = []
                for i in range(4):
                    seg += [cam.center, corners[i], corners[i], corners[(i + 1) % 4]]
                self.static.append(gl.GLLinePlotItem(pos=np.array(seg), mode="lines", color=col, width=2, antialias=True))
                txt = gl.GLTextItem(pos=cam.center + np.array([0, 0, 0.02]), text=name, color=col)
                self.static.append(txt)
                centers.append(cam.center)
            for it in self.static:
                self.view.addItem(it)
            self.build_cube(rig)
            span = max(0.6, float(np.ptp(np.array(centers)[:, :2], axis=0).max())) if centers else 1.0
            self.view.setCameraPosition(pos=QVector3D(0, 0, float(rig.table_z) + 0.1), distance=span * 1.3,
                                        elevation=35, azimuth=-60)

        def build_cube(self, rig):
            """Cube trong he cube: mat trong mo, canh, tag (o den) va truc 3 cm. Bo cuc tag theo config cube cua
            pi_cube neu co, neu khong chi ve hop theo canh trong cameras.yaml."""
            for it in self.cube_items + ([self.cube_label] if self.cube_label else []):
                self.view.removeItem(it)
            cube = tracker.cube.cube if tracker.cube is not None else None
            e2 = (cube.edge if cube else rig.cube_edge) / 2
            verts, faces = [], []
            for a in range(3):  # 6 mat, moi mat 2 tam giac
                b, c = [k for k in range(3) if k != a]
                for s in (-1, 1):
                    q = []
                    for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                        p = np.zeros(3)
                        p[a], p[b], p[c] = s * e2, u * e2, v * e2
                        q.append(p)
                    n = len(verts)
                    verts += q
                    faces += [[n, n + 1, n + 2], [n, n + 2, n + 3]]
            body = gl.GLMeshItem(meshdata=gl.MeshData(vertexes=np.array(verts), faces=np.array(faces)), smooth=False,
                                 color=(0.92, 0.92, 0.88, 0.35), glOptions="translucent")
            box = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * e2
            edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(box[i] != box[j]) == 1]
            outline = gl.GLLinePlotItem(pos=np.array([box[k] for ij in edges for k in ij]), mode="lines",
                                        color=(0.95, 0.95, 0.95, 1), width=2, antialias=True)
            self.cube_items = [body, outline]
            if cube:
                tv, tf, segs = [], [], []
                for i, cs in cube.corners3d.items():
                    q = cs + cube.R[i][:, 2] * 0.0008  # nhich ra ngoai mat 0.8 mm (khong de len mat cube)
                    n = len(tv)
                    tv += list(q)
                    tf += [[n, n + 1, n + 2], [n, n + 2, n + 3]]
                    segs += [q[0], q[1]]  # mep tren cua tag (corner 0-1, giong viewer 2D)
                self.cube_items.append(gl.GLMeshItem(meshdata=gl.MeshData(vertexes=np.array(tv), faces=np.array(tf)),
                                                     smooth=False, color=(0.08, 0.08, 0.08, 0.9), glOptions="translucent"))
                self.cube_items.append(gl.GLLinePlotItem(pos=np.array(segs), mode="lines", color=(1, 1, 1, 1), width=3))
            ax = np.array([[0, 0, 0], [0.03, 0, 0], [0, 0, 0], [0, 0.03, 0], [0, 0, 0], [0, 0, 0.03]], float)
            self.cube_items.append(gl.GLLinePlotItem(pos=ax, mode="lines", width=3, color=np.array(
                [[1, .25, .25, 1]] * 2 + [[.25, 1, .25, 1]] * 2 + [[.3, .55, 1, 1]] * 2)))
            self.cube_label = gl.GLTextItem(color=(0.95, 0.95, 0.8, 1))
            for it in self.cube_items + [self.cube_label]:
                self.view.addItem(it)
            self.cube_last = None

        def update_cube(self):
            """Pose cube do duoc (trung binh cac camera) -> dat cho cac item cube; chua thay thi ve mo o pose cu /
            o goc world (= cube luc chup extrinsic)."""
            import pyqtgraph as pg

            on = tracker.show_cube or tracker.cube is None
            for it in self.cube_items + [self.cube_label]:
                it.setVisible(on)
            if not on:
                return ""
            cw = tracker.cube_world() if tracker.active else None
            if cw is not None:
                self.cube_last = cw["T"]
                T, alpha = cw["T"], 1.0
                x, y, z = T[:3, 3] * 1000
                text = f"cube {x:+.0f} {y:+.0f} {z:+.0f} mm ({cw['n']} cam, lech {cw['spread_mm']:.0f} mm)"
            elif self.cube_last is not None:
                T, alpha, text = self.cube_last, 0.4, "cube: mat dau (vi tri cu)"
            else:
                T, alpha, text = np.eye(4), 0.4, "cube: chua thay (ve o vi tri luc chup extrinsic)"
            tr = pg.Transform3D(*T.ravel())
            for it in self.cube_items:
                it.setTransform(tr)
            self.cube_items[0].setColor((0.92, 0.92, 0.88, 0.35 * alpha))
            self.cube_label.setData(pos=T[:3, 3] + np.array([0, 0, 0.06]), text=text.split(" (")[0],
                                    color=(0.95, 0.95, 0.8, alpha))
            return text

        def refresh(self):
            if not self.isVisible():
                return
            if tracker.rig is not self.rig:
                self.build_static()
            r = tracker.get()
            cube_text = self.update_cube() if self.cube_items else ""
            text = tracker.summary() + (f"  | {cube_text}" if cube_text else "")
            self.info.setText(text)
            self.info.setToolTip(text.replace("  | ", "\n"))
            show = tracker.visible_sides() if tracker.active else ()
            for s in SIDES:
                bones, forearm, joints, elbow, label = self.items[s]
                h = r["hands"].get(s) if r and s in show and time.time() - r["received"] < 5 else None
                if h is None:
                    for it in (bones, forearm, joints, elbow, label):
                        it.setVisible(False)
                    continue
                X = h["X"]
                seg = np.array([X[i] for bone in HAND_BONES for i in bone])
                bones.setData(pos=seg)
                bones.setVisible(True)
                joints.setData(pos=X[:21])
                joints.setVisible(True)
                has_elbow = np.isfinite(X[ELBOW]).all()
                if has_elbow:
                    forearm.setData(pos=np.array([X[0], X[ELBOW]]))
                    elbow.setData(pos=X[ELBOW:ELBOW + 1])
                forearm.setVisible(bool(has_elbow))
                elbow.setVisible(bool(has_elbow))
                x, y, z = X[0] * 1000
                label.setData(pos=X[0] + np.array([0, 0, 0.03]),
                              text=f"{SIDE_VI[s]} {x:+.0f} {y:+.0f} {z:+.0f}")
                label.setVisible(True)

    return HandView()
