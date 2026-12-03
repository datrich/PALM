"""Do khoi cube AprilTag tren 8 camera Pi, chay ngay trong cua so pi_cams.py (phim T hoac nut "Cube").

Moi camera duoc do ~7 lan/s voi intrinsic da calibrate (mac dinh recordings/pi_calib/<moi nhat>/intrinsics.yaml):
  - tung tag: khoang cach camera -> tam tag (mm) va goc nhin (goc giua tia nhin va phap tuyen mat tag, 0 = nhin thang).
    Vien tag do = 2 nghiem IPPE gan bang nhau (tag nho / nhin thang), goc nghieng kem tin cay.
  - ca cube: pose tam cube tu goc cua moi tag thay duoc cung luc (khoang cach, x y z trong he camera, RMS chieu lai)
    va do lech giua cac tag: moi tag tu suy ra 1 tam cube, lech lon = sai cach dan tag trong config hoac sai kich thuoc.
  - bo cuc do duoc: khi 2 tag cung hien trong 1 anh, xoay tuong doi cua chung cho biet tag nam o mat nao va mep tren
    huong dau. So voi config va bao lech; phim L in bo cuc do duoc dang YAML de dan vao config.

Hinh hoc cube: muc `cube:` cua config/pi_cams.yaml (cung dinh dang muc cube trong targets.yaml cua palm_mocap, them
`printed`). He cube: goc o tam cube; normal = truc cube ma mat co tag huong ra; up = truc cube ma mep tren cua tag
(mep tren khi xem anh tag dung chieu nhu luc in) chi toi.
OpenCV danh goc AprilTag xoay 180 do so voi anh tag chinh thuc (AprilRobotics/apriltag-imgs): goc 0 cua OpenCV la
goc duoi-phai cua anh in. `printed: official` bu phan nay; tag in bang cv2.aruco.generateImageMarker hoac
`mocap_calib make-targets` thi dat `printed: opencv`.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

DETECT_PERIOD = 0.15   # s giua 2 lan do tren cung camera
BACKGROUND_PERIOD = 0.15  # s giua 2 lan do nen (cube trong cua so tay 3D), moi lan 1 camera: loc canh tag chiem GIL
MIN_AMBIGUITY = 3.0    # nghiem IPPE thu 2 / nghiem tot nhat: duoi muc nay xoay cua tag kem tin cay
MAX_VIEW_DEG = 70.0    # tag nhin xien hon (gan nhu song song tia nhin): khoang cach / goc kem tin cay
AXES = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}
# Goc tag theo thu tu tren-trai, tren-phai, duoi-phai, duoi-trai (khi xem tag dung chieu), don vi canh tag;
# he tag: x sang phai, y len tren, z ra ngoai mat tag (thu tu SOLVEPNP_IPPE_SQUARE can)
UNIT = np.array([[-0.5, 0.5], [0.5, 0.5], [0.5, -0.5], [-0.5, -0.5]])
# Cube cua phong lab: canh 60 mm, tag36h11 vien den 40 mm, id 0-3 xung quanh, 4 tren nap. Cach dan tag mac dinh
# theo quy uoc palm_mocap; config/pi_cams.yaml muc `cube:` ghi de.
DEFAULT_CUBE = {
    "dictionary": "DICT_APRILTAG_36h11", "edge_m": 0.060, "tag_m": 0.040, "printed": "official",
    "faces": [{"normal": "+x", "up": "+z", "tags": [{"id": 0}]}, {"normal": "+y", "up": "+z", "tags": [{"id": 1}]},
              {"normal": "-x", "up": "+z", "tags": [{"id": 2}]}, {"normal": "-y", "up": "+z", "tags": [{"id": 3}]},
              {"normal": "+z", "up": "+y", "tags": [{"id": 4}]}],
}


def axis_name(v) -> str:
    """Truc gan nhat cua vector (vd. '+x')."""
    i = int(np.argmax(np.abs(v)))
    return ("+" if v[i] > 0 else "-") + "xyz"[i]


def rot_angle(R) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def refine_edges(gray: np.ndarray, c: np.ndarray, half: float = 3.0, step: float = 0.25) -> np.ndarray:
    """Goc tag = giao 4 duong thang khop voi bien ngoai vien den (diem gradient toi -> sang lon nhat doc phap tuyen
    moi canh, noi suy duoi pixel). cornerSubPix (CORNER_REFINE_SUBPIX) keo goc vao trong ~0.4 px -> khoang cach
    xa hon that ~1 %; CORNER_REFINE_APRILTAG khong lech nhung ~0.3 s/anh. Khong khop duoc thi tra lai goc cu."""
    ctr = c.mean(0)
    offs = np.arange(-half, half + step / 2, step)
    lines = []
    for k in range(4):
        a, b = c[k], c[(k + 1) % 4]
        L = float(np.linalg.norm(b - a))
        d = (b - a) / L
        nrm = np.array([-d[1], d[0]])
        if nrm @ (a - ctr) < 0:
            nrm = -nrm  # huong ra ngoai tag
        s = np.linspace(0.12, 0.88, max(8, int(L / 2)))  # bo 2 dau canh (goc bo tron do mo)
        P = a + (s[:, None, None] * L) * d + offs[None, :, None] * nrm
        vals = cv2.remap(gray, P[..., 0].astype(np.float32), P[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        grad = np.diff(vals, axis=1)
        j = np.argmax(grad, axis=1)
        ok = (j > 0) & (j < grad.shape[1] - 1) & (grad[np.arange(len(s)), j] > 2)
        if ok.sum() < 4:
            return c
        r, j = np.nonzero(ok)[0], j[ok]
        y0, y1, y2 = grad[r, j - 1], grad[r, j], grad[r, j + 1]
        den = y0 - 2 * y1 + y2
        sub = np.where(den != 0, 0.5 * (y0 - y2) / np.where(den != 0, den, 1), 0)
        pts = a + (s[r, None] * L) * d + (offs[j] + step / 2 + sub * step)[:, None] * nrm
        m = pts.mean(0)
        lines.append((m, np.linalg.svd(pts - m)[2][0]))
    out = []
    for k in range(4):  # goc k = giao canh k-1 va canh k
        (p1, d1), (p2, d2) = lines[k - 1], lines[k]
        A = np.column_stack([d1, -d2])
        if abs(np.linalg.det(A)) < 1e-3:
            return c
        out.append(p1 + np.linalg.solve(A, p2 - p1)[0] * d1)
    out = np.array(out)
    return out if np.abs(out - c).max() < 3.0 else c


def latest_intrinsics(root: Path) -> Path | None:
    found = sorted(root.glob("2*_*/intrinsics.yaml"))
    return found[-1] if found else None


def load_intrinsics(path: Path) -> dict:
    """{'pi1/cam0': (K, dist, (rong, cao))} tu intrinsics.yaml (schema palm.mocap.intrinsics.v1)."""
    data = yaml.safe_load(Path(path).read_text())
    return {c["ros_camera"]: (np.array(c["K"], float).reshape(3, 3), np.array(c["dist"], float), tuple(c["image_size"]))
            for c in data["cameras"].values() if "ros_camera" in c}


class Cube:
    def __init__(self, spec: dict | None = None):
        self.spec = s = {**DEFAULT_CUBE, **(spec or {})}
        self.edge, self.tag = float(s["edge_m"]), float(s["tag_m"])
        if s.get("printed", "official") not in ("official", "opencv"):
            raise ValueError(f"cube.printed phai la official hoac opencv, khong phai {s['printed']!r}")
        self.rotate = s.get("printed", "official") == "official"
        self.R, self.centre, self.corners3d = {}, {}, {}  # theo id: xoay tag -> cube, tam tag, 4 goc trong he cube
        for f in s["faces"]:
            n, u = np.array(AXES[f["normal"]], float), np.array(AXES[f["up"]], float)
            if abs(n @ u) > 1e-9:
                raise ValueError(f"mat {f}: up phai vuong goc voi normal")
            r = np.cross(u, n)
            for t in f["tags"]:
                ox, oy = t.get("offset_m", [0.0, 0.0])
                c = n * self.edge / 2 + r * ox + u * oy
                i = int(t["id"])
                self.R[i], self.centre[i] = np.column_stack([r, u, n]), c
                self.corners3d[i] = np.array([c + self.tag * (cx * r + cy * u) for cx, cy in UNIT])
        self.local = np.column_stack([UNIT * self.tag, np.zeros(4)])
        box = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * self.edge / 2
        self.box = box   # 8 dinh cube (ve khung)
        self.box_edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.sum(box[a] != box[b]) == 1]
        self._dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, s["dictionary"]))
        self._local = threading.local()  # moi thread mot ArucoDetector

    def describe(self) -> str:
        return (f"Cube {self.edge * 1000:.0f} mm, tag {self.tag * 1000:.0f} mm {self.spec['dictionary'].replace('DICT_', '')} "
                f"id {','.join(map(str, sorted(self.R)))}")

    def detect(self, gray: np.ndarray) -> dict[int, np.ndarray]:
        """{id: goc 4x2 theo thu tu tren-trai, tren-phai, duoi-phai, duoi-trai cua tag in}."""
        det = getattr(self._local, "det", None)
        if det is None:
            p = cv2.aruco.DetectorParameters()
            p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE  # tinh lai bang refine_edges
            det = self._local.det = cv2.aruco.ArucoDetector(self._dict, p)
        corners, ids, _ = det.detectMarkers(gray)
        out = {}
        g32 = None
        for c, i in zip(corners, ids.ravel() if ids is not None else []):
            if int(i) in self.R:
                if g32 is None:
                    g32 = gray.astype(np.float32)  # remap tren uint8 lam tron gia tri -> mat phan duoi pixel
                c = refine_edges(g32, c.reshape(4, 2).astype(float))
                out[int(i)] = np.roll(c, -2, axis=0) if self.rotate else c
        return out

    def tag_pose(self, img: np.ndarray, K, dist) -> dict:
        """Pose 1 tag (IPPE_SQUARE): R, t trong he camera, khoang cach (mm), goc nhin (do), RMS, ambiguity."""
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(self.local, img, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        errs = np.ravel(errs)
        order = np.argsort(errs)
        b = order[0]
        R, t = cv2.Rodrigues(rvecs[b])[0], tvecs[b].ravel()
        d = float(np.linalg.norm(t))
        view = float(np.degrees(np.arccos(np.clip(R[:, 2] @ (-t / d), -1, 1))))
        amb = float(errs[order[1]] / max(errs[b], 1e-9)) if n > 1 else float("inf")
        return {"R": R, "t": t, "dist_mm": d * 1000, "view_deg": view, "rms": float(errs[b]), "amb": amb}

    def cube_pose(self, found: dict, tags: dict, K, dist) -> dict | None:
        """Pose tam cube tu goc cua moi tag thay duoc. Khoi tao tu tung tag, giu nghiem RMS nho nhat (chong lat IPPE).
        Tag nhin qua xien (> MAX_VIEW_DEG, canh ngan, goc kem chinh xac) bi bo neu con tag khac."""
        ids = sorted(i for i in found if tags[i]["view_deg"] <= MAX_VIEW_DEG) or sorted(found)
        obj = np.vstack([self.corners3d[i] for i in ids])
        img = np.vstack([found[i] for i in ids])
        best = None
        for i in ids:  # T_cam_cube = T_cam_tag * T_tag_cube
            R0 = tags[i]["R"] @ self.R[i].T
            t0 = tags[i]["t"] - R0 @ self.centre[i]
            rv, tv = cv2.solvePnPRefineLM(obj, img, K, dist, cv2.Rodrigues(R0)[0], t0.reshape(3, 1).copy())
            proj = cv2.projectPoints(obj, rv, tv, K, dist)[0].reshape(-1, 2)
            rms = float(np.sqrt(np.mean(np.sum((proj - img) ** 2, axis=1))))
            if best is None or rms < best[0]:
                best = (rms, rv, tv)
        rms, rv, tv = best
        R, t = cv2.Rodrigues(rv)[0], tv.ravel()
        # moi tag tu suy ra tam cube: lech so voi pose chung
        spread_mm = spread_deg = 0.0
        for i in ids:
            Ri = tags[i]["R"] @ self.R[i].T
            ti = tags[i]["t"] - Ri @ self.centre[i]
            spread_mm = max(spread_mm, float(np.linalg.norm(ti - t)) * 1000)
            spread_deg = max(spread_deg, rot_angle(R.T @ Ri))
        return {"R": R, "t": t, "dist_mm": float(np.linalg.norm(t)) * 1000, "rms": rms, "n": len(ids),
                "spread_mm": spread_mm, "spread_deg": spread_deg,
                "box": cv2.projectPoints(self.box, rv, tv, K, dist)[0].reshape(-1, 2),
                "axes": cv2.projectPoints(np.vstack([np.zeros(3), np.eye(3) * self.edge]), rv, tv, K, dist)[0].reshape(-1, 2)}


class CubeTracker:
    def __init__(self, feeds: dict, cube_spec: dict | None, intrinsics: Path | None):
        self.feeds = feeds
        self.cube = Cube(cube_spec)
        self.intr_path = intrinsics
        self.intr = load_intrinsics(intrinsics) if intrinsics else {}
        self.active = False
        self.background = False            # do ca khi che do cube tat (cube trong cua so tay 3D), khong ve len o
        self.only: set[str] | None = None  # chi do tren cac camera nay; None = tat ca
        self.status = ""
        self.lock = threading.Lock()
        self.last: dict[str, dict] = {}    # camera -> ket qua do moi nhat
        self.seq: dict[str, int] = {}
        self.pairs: dict[tuple[int, int], deque] = {}  # (a, b) a < b -> cac xoay tuong doi R_a^T R_b do duoc
        self._pool = ThreadPoolExecutor(4)
        threading.Thread(target=self._loop, daemon=True).start()

    def describe(self) -> str:
        src = f"intrinsic {self.intr_path.parent.name}/{self.intr_path.name}" if self.intr_path else "CHUA CO intrinsic"
        return f"{self.cube.describe()}  |  {src}"

    def _K(self, name: str, size):
        """K, dist cho kich thuoc anh dang nhan (doi ty le neu khac luc calibrate, cung ty le khung)."""
        if name not in self.intr:
            return None
        K, dist, (w, h) = self.intr[name]
        if (w, h) == tuple(size):
            return K, dist
        if abs(size[0] / w - size[1] / h) > 1e-3:
            return None
        K = K.copy()
        K[:2] *= size[0] / w
        return K, dist

    # ---------- do
    def _loop(self):
        names, k = list(self.feeds), 0
        while True:
            t0 = time.perf_counter()
            if self.active:
                only = self.only
                list(self._pool.map(self._process, [c for c in names if only is None or c in only]))
            elif self.background:  # luan phien 1 camera moi lan: tai deu va nhe
                self._process(names[k % len(names)])
                k += 1
            period = DETECT_PERIOD if self.active else BACKGROUND_PERIOD
            time.sleep(max(0.02, period - (time.perf_counter() - t0)))

    def _process(self, name: str):
        jpeg, seq = self.feeds[name].latest()
        if jpeg is None or seq == self.seq.get(name):
            return
        self.seq[name] = seq
        gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return
        res = self.measure(name, gray)
        with self.lock:
            self.last[name] = res
            good = [i for i, tg in res["tags"].items() if tg.get("amb", 0) >= MIN_AMBIGUITY]
            for a in good:
                for b in good:
                    if a < b:
                        Ra, Rb = res["tags"][a]["R"], res["tags"][b]["R"]
                        self.pairs.setdefault((a, b), deque(maxlen=30)).append(Ra.T @ Rb)

    def measure(self, name: str, gray: np.ndarray) -> dict:
        size = (gray.shape[1], gray.shape[0])
        found = self.cube.detect(gray)
        kd = self._K(name, size)
        res = {"t": time.time(), "size": size, "found": found, "tags": {}, "cube": None, "intr": kd is not None}
        if kd is None:
            return res
        K, dist = kd
        res["tags"] = {i: self.cube.tag_pose(c, K, dist) for i, c in found.items()}
        if found:
            res["cube"] = self.cube.cube_pose(found, res["tags"], K, dist)
        return res

    # ---------- bo cuc do duoc
    def layout(self) -> dict[int, tuple[str, str]]:
        """{id: (normal, up)} suy tu xoay tuong doi giua cac tag (lam tron toi truc gan nhat). He cube: z = phap tuyen
        tag dang o mat +z trong config, x = phap tuyen tag dang o mat +x trong config."""
        with self.lock:
            rel = {}
            for (a, b), q in self.pairs.items():
                M = np.mean(q, axis=0)
                U, _, Vt = np.linalg.svd(M)  # trung binh xoay -> chieu ve SO(3)
                rel[(a, b)] = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        cfg = {axis_name(self.cube.R[i][:, 2]): i for i in self.cube.R}
        root, xtag = cfg.get("+z"), cfg.get("+x")
        if root is None or xtag is None:
            return {}
        frame = {root: np.eye(3)}  # xoay cua tung tag trong he tag goc
        todo = [root]
        while todo:
            a = todo.pop()
            for (p, q), M in rel.items():
                for x, y, Mx in ((p, q, M), (q, p, M.T)):
                    if x == a and y not in frame:
                        frame[y] = frame[a] @ Mx
                        todo.append(y)
        if xtag not in frame:
            return {}
        z = frame[root][:, 2]
        x = frame[xtag][:, 2]
        x = x - (x @ z) * z
        x /= np.linalg.norm(x)
        C = np.column_stack([x, np.cross(z, x), z])  # truc cube trong he tag goc
        return {i: (axis_name(C.T @ F[:, 2]), axis_name(C.T @ F[:, 1])) for i, F in frame.items()}

    def layout_report(self) -> tuple[str, str]:
        """(1 dong trang thai, YAML muc faces) so bo cuc do duoc voi config."""
        got = self.layout()
        if not got:
            return ("Bo cuc: chua du du lieu (cho nhieu camera thay tag tren va 1-2 tag xung quanh cung luc)", "")
        diff, ok = [], []
        for i in sorted(self.cube.R):
            want = (axis_name(self.cube.R[i][:, 2]), axis_name(self.cube.R[i][:, 1]))
            if i not in got:
                continue
            (ok if got[i] == want else diff).append(i)
        missing = [i for i in sorted(self.cube.R) if i not in got]
        text = "Bo cuc do duoc: "
        text += ("KHAC config: " + ", ".join(f"tag {i} normal {got[i][0]} up {got[i][1]}" for i in diff) + " (phim L in YAML)"
                 if diff else f"khop config {len(ok)} tag")
        if missing:
            text += f"; chua thay cung luc: tag {','.join(map(str, missing))}"
        faces = "\n".join(f"    - {{normal: {n}, up: {u}, tags: [{{id: {i}}}]}}" for i, (n, u) in sorted(got.items()))
        return text, "  faces:\n" + faces

    # ---------- cho giao dien
    def view(self, name: str, max_age: float = 0.6) -> dict | None:
        with self.lock:
            r = self.last.get(name)
        return r if r is not None and time.time() - r["t"] < max_age else None
