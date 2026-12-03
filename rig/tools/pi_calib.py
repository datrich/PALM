"""Calibrate noi (intrinsics) 8 camera Pi bang bang ChArUco, chay ngay trong cua so pi_cams.py.

Phim C (hoac nut "Calib") bat che do calib. Moi camera duoc do bang ~8 lan/s: goc tim thay ve len anh
(xanh = bang dung yen, vang = dang di chuyen), o luoi 8x6 da co goc trong cac anh da chup duoc to xanh
(do phu). "Tu chup" luu 1 anh khi bang dung yen, du goc va khac vi tri/goc nghieng cac anh da co.
Calib tung Pi: o "Pi" (phim 1..4) chon Pi, cua so chi hien to 2 camera cua Pi do va chi 2 camera do duoc do
bang / chup / calibrate ("Tat ca" = ca 8 camera nhu cu).
Space = chup ngay cac camera dang thay bang (cung so thu tu -> giu bang yen thi dung duoc cho calib ngoai).
Enter = calibrate (camera dang chon neu thuoc Pi dang calib, neu khong ca 2 camera cua Pi), U = xem anh khu meo.

Ket qua trong recordings/pi_calib/<thoi gian>/:
    cam1..cam8/<so>.jpg        anh da chup, ten camera theo rig.yaml cua palm_mocap (piP/camK -> cam(2P-1+K))
    board.yaml                 thong so bang
    intrinsics.yaml            K, dist, RMS, do phu, ... (schema palm.mocap.intrinsics.v1 cua palm_mocap)
    camera_info/piP_camK.yaml  dinh dang camera_calibration_parsers cua ROS
Chay lai offline: mocap_calib intrinsics --session <thu muc> --targets targets_a4.yaml --out intrinsics.yaml
"""

from __future__ import annotations

import datetime as dt
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

GRID = (8, 6)          # o luoi do do phu (x, y)
TARGET_VIEWS = 30      # so anh nen co moi camera
MIN_VIEWS = 8          # it nhat de calibrate
MIN_CORNERS = 8        # so goc toi thieu cua 1 anh
DETECT_PERIOD = 0.12   # s giua 2 lan do bang tren cung camera
NOVEL_FRAC = 0.05      # anh moi phai lech >= 5 % chieu rong anh so voi moi anh da chup
# Bang A4 mac dinh; config/pi_cams.yaml muc `charuco:` ghi de (nho nhap so do bang thuoc cap sau khi in)
DEFAULT_BOARD = {"squares": [7, 5], "square_m": 0.034, "marker_m": 0.026, "dictionary": "DICT_4X4_50",
                 "legacy_pattern": False}


def palm_name(cam: str) -> str:
    """'pi2/cam1' -> 'cam4' (ten camera trong rig.yaml cua palm_mocap)."""
    pi, k = cam.split("/")
    return f"cam{2 * (int(pi[2:]) - 1) + int(k[3:]) + 1}"


def mean_shift(a, b) -> float:
    """Do lech trung binh (px) giua 2 lan do tren cac goc chung; inf neu chung < 4 goc."""
    _, ia, ib = np.intersect1d(a[0], b[0], return_indices=True)
    if len(ia) < 4:
        return float("inf")
    return float(np.linalg.norm(a[1][ia] - b[1][ib], axis=1).mean())


def grid_counts(points: np.ndarray, size) -> np.ndarray:
    w, h = size
    counts = np.zeros(GRID[::-1], int)
    cx = np.clip((points[:, 0] / w * GRID[0]).astype(int), 0, GRID[0] - 1)
    cy = np.clip((points[:, 1] / h * GRID[1]).astype(int), 0, GRID[1] - 1)
    np.add.at(counts, (cy, cx), 1)
    return counts


class Board:
    def __init__(self, spec: dict | None = None):
        self.spec = {**DEFAULT_BOARD, **(spec or {})}
        s = self.spec
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, s["dictionary"]))
        self.board = cv2.aruco.CharucoBoard(tuple(s["squares"]), float(s["square_m"]), float(s["marker_m"]), d)
        if s.get("legacy_pattern"):
            self.board.setLegacyPattern(True)
        self.corners3d = np.asarray(self.board.getChessboardCorners(), float).reshape(-1, 3)
        self._local = threading.local()  # moi thread mot CharucoDetector

    def describe(self) -> str:
        s = self.spec
        return (f"ChArUco {s['squares'][0]}x{s['squares'][1]}  {s['square_m'] * 1000:.0f}/{s['marker_m'] * 1000:.0f} mm  "
                f"{s['dictionary']}")

    def detect(self, gray: np.ndarray):
        """(ids, goc Nx2) hoac None."""
        det = getattr(self._local, "det", None)
        if det is None:
            params = cv2.aruco.CharucoParameters()
            params.tryRefineMarkers = True
            det = self._local.det = cv2.aruco.CharucoDetector(self.board, params)
        corners, ids, _, _ = det.detectBoard(gray)
        if ids is None or len(ids) < 4:
            return None
        return ids.ravel().astype(int), corners.reshape(-1, 2).astype(float)


def calibrate(views: dict, corners3d: np.ndarray, size, fix_k3: bool = True) -> dict:
    """K, dist tu {so anh: (ids, goc)}. Anh co RMS > max(3 x trung vi, 1 px) bi loai roi calibrate lai
    (anh nhoe / do sai keo lech ca ket qua), toi da 3 vong. Giong palm_mocap.intrinsics.calibrate."""
    names = [n for n, v in views.items() if len(v[0]) >= MIN_CORNERS]
    if len(names) < MIN_VIEWS:
        raise ValueError(f"chi co {len(names)} anh dung duoc (can >= {MIN_VIEWS}, nen ~{TARGET_VIEWS})")
    rejected = []
    for _ in range(3):
        obj = [corners3d[views[n][0]].astype(np.float32).reshape(-1, 1, 3) for n in names]
        img = [views[n][1].astype(np.float32).reshape(-1, 1, 2) for n in names]
        rms, K, dist, rvecs, _, std, _, per_view = cv2.calibrateCameraExtended(
            obj, img, tuple(size), None, None, flags=cv2.CALIB_FIX_K3 if fix_k3 else 0,
            criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-9))
        per_view = np.ravel(per_view)
        limit = max(3.0 * float(np.median(per_view)), 1.0)
        bad = [n for n, e in zip(names, per_view) if e > limit]
        if not bad or len(names) - len(bad) < MIN_VIEWS:
            break
        rejected += bad
        names = [n for n in names if n not in bad]
    tilts = [float(np.degrees(np.arccos(abs(cv2.Rodrigues(r)[0][2, 2])))) for r in rvecs]
    std = np.ravel(std)
    cover = float((sum(grid_counts(views[n][1], size) for n in names) > 0).mean())
    warnings = []
    if rms > 0.5:
        warnings.append(f"RMS {rms:.2f} px > 0.5: kiem tra do net, bang phang, nhoe chuyen dong")
    if cover < 0.8:
        warnings.append(f"goc moi phu {cover:.0%} anh: them anh o mep va 4 goc")
    if sum(t > 30 for t in tilts) < 5:
        warnings.append("duoi 5 anh nghieng > 30 do: tieu cu kem chinh xac")
    if len(names) < 20:
        warnings.append(f"moi dung {len(names)} anh (nen 30-50)")
    return {"K": K, "dist": np.ravel(dist)[:5], "size": tuple(size), "rms_px": float(rms), "views_used": len(names),
            "views_rejected": sorted(int(n) for n in rejected), "coverage": cover,
            "tilted_views": int(sum(t > 30 for t in tilts)), "tilt_max": max(tilts),
            "std": {"fx": float(std[0]), "fy": float(std[1]), "cx": float(std[2]), "cy": float(std[3])},
            "warnings": warnings}


@dataclass
class CamCalib:
    name: str
    views: dict = field(default_factory=dict)  # so anh -> (ids, goc)
    size: tuple | None = None
    seq: int = -1
    last: tuple | None = None                  # lan do moi nhat (ids, goc) hoac None
    last_jpeg: bytes | None = None
    last_t: float = 0.0
    still: bool = False
    captured_t: float = 0.0
    grid: np.ndarray = field(default_factory=lambda: np.zeros(GRID[::-1], int))
    result: dict | None = None
    maps: tuple | None = None                  # (size, map1, map2) de khu meo


class Calibrator:
    """Do bang ChArUco tren anh moi nhat cua tung Feed (thread rieng), chup anh, calibrate, ghi ket qua."""

    def __init__(self, feeds: dict, board_spec: dict | None, out_root: Path):
        self.feeds = feeds
        self.board = Board(board_spec)
        self.out_root = Path(out_root)
        self.session: Path | None = None
        self.cams = {n: CamCalib(n) for n in feeds}
        self.lock = threading.Lock()
        self.active = False
        self.auto = True
        self.undistort_on = False
        self.only: set[str] | None = None  # chi do bang / tu chup tren cac camera nay (calib tung Pi); None = tat ca
        self.busy = False
        self.status = ""
        self.hint = ("Dua bang vao tam nhin, giu yen ~0.5 s o moi vi tri: gan/xa, 4 goc va mep anh, "
                     "nghieng 30-45 do theo nhieu huong")
        self.next_sid = 0
        self._pool = ThreadPoolExecutor(4)
        threading.Thread(target=self._loop, daemon=True).start()

    # ---------- do bang
    def _loop(self):
        while True:
            t0 = time.perf_counter()
            if self.active and not self.undistort_on:
                only = self.only
                list(self._pool.map(self._process, [c for c in self.cams if only is None or c in only]))
            time.sleep(max(0.02, DETECT_PERIOD - (time.perf_counter() - t0)))

    def _process(self, name: str):
        jpeg, seq = self.feeds[name].latest()
        st = self.cams[name]
        if jpeg is None or seq == st.seq:
            return
        gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return
        size = (gray.shape[1], gray.shape[0])
        det = self.board.detect(gray)
        now = time.time()
        with self.lock:
            if st.size not in (None, size) and (st.views or st.result):
                self.status = f"{name}: anh doi {st.size[0]}x{st.size[1]} -> {size[0]}x{size[1]}, bo anh/ket qua cu"
                self._reset(st)
            prev, prev_t = st.last, st.last_t
            st.size, st.seq, st.last, st.last_jpeg, st.last_t = size, seq, det, jpeg, now
            st.still = (det is not None and prev is not None and now - prev_t < 0.5
                        and mean_shift(det, prev) < max(1.5, 0.003 * size[0]))
            take = (self.auto and st.still and len(det[0]) >= MIN_CORNERS and now - st.captured_t > 0.5
                    and all(mean_shift(det, v) > NOVEL_FRAC * size[0] for v in st.views.values()))
            if take:
                sid = self._new_sid()
                st.captured_t = now  # chan chup trung truoc khi ghi xong file
        if take:
            self._save(st, sid, jpeg, det)

    def _new_sid(self) -> int:
        sid, self.next_sid = self.next_sid, self.next_sid + 1
        if self.session is None:
            self.session = self.out_root / time.strftime("%Y%m%d_%H%M%S")
            self.session.mkdir(parents=True, exist_ok=True)
            (self.session / "board.yaml").write_text(yaml.safe_dump({"charuco": self.board.spec}, sort_keys=False))
        return sid

    def _save(self, st: CamCalib, sid: int, jpeg: bytes, det):
        d = self.session / palm_name(st.name)
        d.mkdir(exist_ok=True)
        (d / f"{sid:05d}.jpg").write_bytes(jpeg)
        with self.lock:
            st.views[sid] = det
            st.captured_t = time.time()
            st.grid += grid_counts(det[1], st.size)

    def capture_now(self, cams: list[str]) -> int:
        """Chup ngay moi camera (trong `cams`) dang thay bang, cung 1 so thu tu."""
        now = time.time()
        with self.lock:
            ready = [self.cams[c] for c in cams if self.cams[c].last is not None and now - self.cams[c].last_t < 0.5
                     and len(self.cams[c].last[0]) >= MIN_CORNERS]
            if not ready:
                return 0
            sid = self._new_sid()
            jobs = [(st, st.last_jpeg, st.last) for st in ready]
        for st, jpeg, det in jobs:
            self._save(st, sid, jpeg, det)
        return len(jobs)

    def _reset(self, st: CamCalib):
        st.views, st.result, st.maps = {}, None, None
        st.grid = np.zeros(GRID[::-1], int)

    def clear(self, cams: list[str]) -> int:
        """Xoa anh da chup (ca file) va ket qua cua cac camera."""
        n = 0
        with self.lock:
            for c in cams:
                st = self.cams[c]
                n += len(st.views)
                self._reset(st)
                if self.session is not None:
                    shutil.rmtree(self.session / palm_name(c), ignore_errors=True)
        return n

    def resume(self, session: Path) -> dict[str, int]:
        """Doc lai anh cua mot session cu (do lai bang tren tung anh) va chup tiep vao chinh thu muc do."""
        session = Path(session)
        by_palm = {palm_name(n): n for n in self.cams}
        jobs = [(by_palm[d.name], f) for d in sorted(session.iterdir()) if d.is_dir() and d.name in by_palm
                for f in sorted(d.glob("*.jpg")) if f.stem.isdigit()]

        def load(job):
            name, f = job
            gray = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            return name, int(f.stem), gray, (self.board.detect(gray) if gray is not None else None)

        counts: dict[str, int] = {}
        with self.lock:
            self.session = session
            for name, sid, gray, det in self._pool.map(load, jobs):
                self.next_sid = max(self.next_sid, sid + 1)
                if det is None or len(det[0]) < MIN_CORNERS:
                    continue
                st = self.cams[name]
                st.size = (gray.shape[1], gray.shape[0])
                st.views[sid] = det
                st.grid += grid_counts(det[1], st.size)
                counts[name] = counts.get(name, 0) + 1
        return counts

    # ---------- calibrate
    def calibrate_async(self, cams: list[str], on_done=None):
        if self.busy:
            return
        self.busy = True
        threading.Thread(target=self._calibrate, args=(cams, on_done), daemon=True).start()

    def _calibrate(self, cams: list[str], on_done):
        lines = []
        try:
            for c in cams:
                with self.lock:
                    st = self.cams[c]
                    views, size = dict(st.views), st.size
                if not views:
                    continue
                self.status = f"Dang calibrate {c} ({len(views)} anh) ..."
                try:
                    r = calibrate(views, self.board.corners3d, size)
                except (ValueError, cv2.error) as e:
                    lines.append(f"{c}: {e}")
                    continue
                with self.lock:
                    st.result, st.maps = r, None
                K = r["K"]
                lines.append(f"{c}: {r['views_used']} anh, RMS {r['rms_px']:.3f} px, fx {K[0, 0]:.1f}+-{r['std']['fx']:.1f} "
                             f"fy {K[1, 1]:.1f} cx {K[0, 2]:.1f} cy {K[1, 2]:.1f}, phu {r['coverage']:.0%}, "
                             f"nghieng>30: {r['tilted_views']}, dist {np.round(r['dist'], 4).tolist()}")
                lines += [f"    ! {w}" for w in r["warnings"]]
            path = self.write_results() if any(st.result for st in self.cams.values()) else None
            if lines:
                print("\n".join(lines + ([f"Da ghi {path}"] if path else [])), flush=True)
            done = [ln.split(":")[0] for ln in lines if " RMS " in ln]
            self.status = (f"Calibrate xong {len(done)} camera -> {path}" if path and done
                           else (lines[0] if lines else "Chua co anh nao de calibrate"))
        finally:
            self.busy = False
            if on_done:
                on_done()

    def write_results(self) -> Path:
        cams, info = {}, {}
        for name, st in self.cams.items():
            r = st.result
            if r is None:
                continue
            meta = self.feeds[name].get_meta()
            cams[palm_name(name)] = {
                "ros_camera": name, "image_size": list(r["size"]), "K": r["K"].ravel().tolist(),
                "dist": r["dist"].tolist(), "distortion_model": "plumb_bob", "rms_px": round(r["rms_px"], 4),
                "views_used": r["views_used"], "views_rejected": r["views_rejected"], "coverage": round(r["coverage"], 3),
                "tilt_degrees_max": round(r["tilt_max"], 1), "std": {k: round(v, 4) for k, v in r["std"].items()},
                "warnings": r["warnings"], **({"scaler_crop": meta["ScalerCrop"]} if "ScalerCrop" in meta else {})}
            K = r["K"]
            info[name.replace("/", "_")] = {
                "camera_name": name.replace("/", "_"), "calibrated": True,
                "image_width": int(r["size"][0]), "image_height": int(r["size"][1]),
                "camera_matrix": {"rows": 3, "cols": 3, "data": K.ravel().tolist()},
                "distortion_model": "plumb_bob",
                "distortion_coefficients": {"rows": 1, "cols": 5, "data": r["dist"].tolist()},
                "rectification_matrix": {"rows": 3, "cols": 3, "data": np.eye(3).ravel().tolist()},
                "projection_matrix": {"rows": 3, "cols": 4, "data": np.hstack([K, np.zeros((3, 1))]).ravel().tolist()}}
        if self.session is None:
            self._new_sid()
        path = self.session / "intrinsics.yaml"
        if path.exists():  # giu camera da calibrate truoc do (vd. --calib-resume roi chi calibrate lai mot Pi)
            old = (yaml.safe_load(path.read_text()) or {}).get("cameras") or {}
            cams = {**old, **cams}
        size = next(iter(cams.values()))["image_size"]
        data = {"schema": "palm.mocap.intrinsics.v1", "created": dt.datetime.now().isoformat(timespec="seconds"),
                "capture": {"size": list(size), "source": "ur5e_ros/tools/pi_cams.py", "board": self.board.spec},
                "cameras": dict(sorted(cams.items(), key=lambda kv: int(kv[0][3:])))}
        path.write_text(yaml.safe_dump(data, sort_keys=False, width=120, default_flow_style=None))
        (self.session / "camera_info").mkdir(exist_ok=True)
        for n, d in info.items():
            (self.session / "camera_info" / f"{n}.yaml").write_text(yaml.safe_dump(d, sort_keys=False, width=120, default_flow_style=None))
        return path

    # ---------- cho giao dien
    def view(self, name: str) -> dict:
        with self.lock:
            st = self.cams[name]
            now = time.time()
            fresh = st.last is not None and now - st.last_t < 0.5
            return {"corners": st.last[1].copy() if fresh else None, "still": st.still, "n": len(st.views),
                    "grid": st.grid.copy(), "cover": float((st.grid > 0).mean()),
                    "rms": st.result["rms_px"] if st.result else None, "flash": now - st.captured_t < 0.25}

    def undistort(self, name: str, jpeg: bytes):
        """Anh RGB da khu meo theo ket qua calibrate cua camera, hoac None neu chua co ket qua."""
        st = self.cams[name]
        r = st.result
        if r is None:
            return None
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None or (img.shape[1], img.shape[0]) != r["size"]:
            return None
        if st.maps is None:
            st.maps = cv2.initUndistortRectifyMap(r["K"], r["dist"], None, r["K"], r["size"], cv2.CV_16SC2)
        return cv2.cvtColor(cv2.remap(img, st.maps[0], st.maps[1], cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)


def board_pdf(spec: dict | None, path: Path, dpi: int = 600) -> Path:
    """PDF A4 (ngang/doc theo bang): bang dung kich thuoc that (dat theo mm, khong phu thuoc dpi may in) + thuoc 100 mm de kiem tra.
    In 100 % ("Actual size"), KHONG chon "Fit to page"."""
    import zlib

    board = Board(spec)
    s = board.spec
    w_mm, h_mm = s["squares"][0] * s["square_m"] * 1000, s["squares"][1] * s["square_m"] * 1000
    page_w, page_h = (297, 210) if w_mm >= h_mm else (210, 297)  # A4 ngang hoac doc theo huong bang
    if w_mm > page_w - 20 or h_mm > page_h - 40:
        raise ValueError(f"bang {w_mm:.0f} x {h_mm:.0f} mm khong vua trang A4 ({page_w - 20} x {page_h - 40} mm)")
    img = board.board.generateImage((round(w_mm / 25.4 * dpi), round(h_mm / 25.4 * dpi)), marginSize=0, borderBits=1)
    mm = 72 / 25.4
    pw, ph = page_w * mm, page_h * mm
    x0, y0 = (pw - w_mm * mm) / 2, (page_h - 10 - h_mm) * mm  # mep tren bang cach mep giay 10 mm
    ops = [f"q {w_mm * mm:.3f} 0 0 {h_mm * mm:.3f} {x0:.3f} {y0:.3f} cm /Im0 Do Q",
           f"0 G 0.6 w {x0:.3f} {20 * mm:.3f} m {x0 + 100 * mm:.3f} {20 * mm:.3f} l S"]
    for i in range(11):  # vach moi 10 mm, vach dai o 0/50/100 mm
        x, tick = x0 + i * 10 * mm, (4 if i % 5 == 0 else 2) * mm
        ops.append(f"{x:.3f} {20 * mm:.3f} m {x:.3f} {20 * mm + tick:.3f} l S")
    label = (f"ChArUco {s['squares'][0]}x{s['squares'][1]}, o {s['square_m'] * 1000:g} mm, marker {s['marker_m'] * 1000:g} mm, "
             f"{s['dictionary']}, bang {w_mm:g} x {h_mm:g} mm. In 100% (Actual size). Thuoc tren dai dung 100 mm.")
    ops.append(f"BT /F1 9 Tf {x0 + 105 * mm:.3f} {20 * mm:.3f} Td (0 - 100 mm) Tj ET")
    ops.append(f"BT /F1 9 Tf {x0:.3f} {11 * mm:.3f} Td ({label}) Tj ET")
    content = "\n".join(ops).encode()
    pixels = zlib.compress(img.tobytes(), 9)
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw:.3f} {ph:.3f}] /Contents 4 0 R "
            f"/Resources << /XObject << /Im0 5 0 R >> /Font << /F1 6 0 R >> >> >>".encode(),
            b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
            (f"<< /Type /XObject /Subtype /Image /Width {img.shape[1]} /Height {img.shape[0]} /ColorSpace /DeviceGray "
             f"/BitsPerComponent 8 /Filter /FlateDecode /Length {len(pixels)} >>\nstream\n").encode() + pixels + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return path
