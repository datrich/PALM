"""Extrinsic 8 camera Pi tu khoi cube AprilTag, chay ngay trong cua so pi_cams.py (phim E hoac nut "Extrinsic").

Cach lam: dat cube dung yen o mot cho ma nhieu camera cung thay (it nhat 2), cho ~1 s -> tu chup 1 snapshot (goc tag
2D + pose cube cua moi camera dang thay cube dung yen). Doi cube sang cho / huong khac (xoay, ke len hop cho cao hon)
roi lap lai, ~10-20 lan phu ca vung lam viec. Moi snapshot giai lai:
  1. khoi tao: moi camera thay cube cho T_cam_cube; noi chuoi qua cac snapshot (camera A va B cung thay cube o lan k
     -> T_A_B), lay trung binh khi co nhieu duong.
  2. bundle adjustment: toi uu cung luc pose 8 camera + pose cube o moi snapshot (tru snapshot dau) de giam sai so
     chieu lai cua tat ca goc tag (Levenberg-Marquardt, Huber 1 px), loai quan sat lech > 3 px roi giai lai.
He world = he cube o snapshot DAU TIEN (goc o tam cube, truc theo muc `cube:` cua config; cube dat phang tag 4 len tren
-> z huong len). Nen dat cube lan dau o giua ban.

Ket qua ghi de sau moi lan giai vao recordings/pi_extrinsics/<thoi gian>/:
  cameras.yaml       schema palm.mocap.cameras.v1 (K, dist tu intrinsics.yaml + T_cam_world, vi tri / quaternion
                     camera trong world, bao cao RMS / do bat dinh tung camera)
  observations.json  goc tag 2D cua moi snapshot (giai lai offline duoc)
Do bat dinh (std) lay tu ma tran thong tin cua BA: chi la uoc luong duoi (bo qua sai intrinsic, lech dong ho cac Pi).
Kiem tra that: khi da giai, moi camera dang thay cube tu suy ra vi tri cube trong world; cac camera lech nhau bao nhieu
mm hien tren tung o va thanh duoi.

Cac Pi khong chup cung luc (chua dong bo phan cung) nen chi dung luc cube dung yen tren moi camera.
"""

from __future__ import annotations

import datetime as dt
import json
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import yaml

STILL_S = 0.6                 # cube phai dung yen it nhat ngan nay tren 1 camera
STILL_MM, STILL_DEG = 2.0, 0.6
MOVING_MM = 10.0              # lech hon muc nay trong cua so -> cube dang bi di chuyen (khong tu chup)
MOVE_MM, MOVE_DEG = 40.0, 20.0  # tu chup lai khi cube da doi cho / xoay it nhat ngan nay
MIN_GAP_S = 1.0               # giua 2 lan tu chup
MAX_CUBE_RMS = 1.5            # px: pose cube kem hon khong dua vao snapshot
MAX_OBS_RMS = 3.0             # px: sau BA, quan sat (camera, snapshot) lech hon bi loai
HUBER_PX = 1.0
CAMERAS_SCHEMA = "palm.mocap.cameras.v1"


# ------------------------------------------------------------------ hinh hoc

def make_T(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.ravel(t)
    return T


def inv_T(T) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def skew(v) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def rot_deg(R) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def average_T(Ts: list[np.ndarray]) -> np.ndarray:
    """Trung binh xoay (chieu tong ma tran ve SO(3)) va trung binh tinh tien."""
    U, _, Vt = np.linalg.svd(np.sum([T[:3, :3] for T in Ts], axis=0))
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    return make_T(R, np.mean([T[:3, 3] for T in Ts], axis=0))


def quat_xyzw(R) -> list[float]:
    w = np.sqrt(max(0.0, 1 + np.trace(R))) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [float(x), float(y), float(z), float(w)]


# ------------------------------------------------------------------ giai

def initialise(snaps: list[dict]) -> tuple[dict, dict]:
    """(T_cam_world theo camera, T_world_cube theo so snapshot) tu pose cube cua tung camera, noi chuoi tu snapshot 0.
    snaps[k] = {camera: {"T": T_cam_cube, ...}}. Camera / snapshot khong noi duoc ve snapshot 0 thi bo."""
    cams, cubes = {}, {0: np.eye(4)} if snaps else {}
    changed = True
    while changed:
        changed = False
        for name in sorted({c for s in snaps for c in s} - set(cams)):
            est = [snaps[k][name]["T"] @ inv_T(cubes[k]) for k in cubes if name in snaps[k]]
            if est:
                cams[name], changed = average_T(est), True
        for k, s in enumerate(snaps):
            if k not in cubes:
                est = [inv_T(cams[c]) @ o["T"] for c, o in s.items() if c in cams]
                if est:
                    cubes[k], changed = average_T(est), True
    return cams, cubes


def _left(T, d) -> np.ndarray:
    """exp(d) * T voi d = (xoay 3, tinh tien 3) nho (nhieu nhieu ben trai)."""
    return make_T(cv2.Rodrigues(d[:3].reshape(3, 1))[0], d[3:]) @ T


def bundle_adjust(snaps: list[dict], cams: dict, cubes: dict, iters: int = 30, drop: set | None = None) -> dict:
    """Toi uu T_cam_world (moi camera) va T_world_cube (moi snapshot tru 0, giu he world) theo sai so chieu lai.
    snaps[k][cam] = {"obj": Nx3 goc tag trong he cube, "img": Nx2 diem anh, "K", "dist"}. drop = {(cam, k)} bo qua."""
    drop = drop or set()
    names = sorted(cams)
    free = sorted(k for k in cubes if k != 0)
    col = {("c", n): 6 * i for i, n in enumerate(names)}
    col.update({("s", k): 6 * (len(names) + i) for i, k in enumerate(free)})
    nparam = 6 * (len(names) + len(free))
    obs = [(n, k, s[n]) for k, s in enumerate(snaps) if k in cubes for n in s if n in cams and (n, k) not in drop]
    cams, cubes = dict(cams), dict(cubes)

    def residuals(with_jac: bool):
        r_all, J_all, w_all = [], [], []
        for n, k, o in obs:
            Tcw, Twq = cams[n], cubes[k]
            Xw = o["obj"] @ Twq[:3, :3].T + Twq[:3, 3]
            Xc = Xw @ Tcw[:3, :3].T + Tcw[:3, 3]
            uv, jac = cv2.projectPoints(Xc, np.zeros(3), np.zeros(3), o["K"], o["dist"])
            r = (uv.reshape(-1, 2) - o["img"]).ravel()
            e = np.linalg.norm(r.reshape(-1, 2), axis=1)
            w = np.repeat(np.where(e <= HUBER_PX, 1.0, HUBER_PX / np.maximum(e, 1e-12)), 2)
            r_all.append(r)
            w_all.append(w)
            if with_jac:
                A = jac[:, 3:6]  # d(uv)/d(Xc): rvec = 0 nen tvec cong thang vao Xc
                J = np.zeros((len(r), nparam))
                Rcw = Tcw[:3, :3]
                for p in range(len(Xc)):
                    a = A[2 * p:2 * p + 2]
                    c = col[("c", n)]
                    J[2 * p:2 * p + 2, c:c + 3] = -a @ skew(Xc[p])
                    J[2 * p:2 * p + 2, c + 3:c + 6] = a
                    if k != 0:
                        c = col[("s", k)]
                        J[2 * p:2 * p + 2, c:c + 3] = -a @ Rcw @ skew(Xw[p])
                        J[2 * p:2 * p + 2, c + 3:c + 6] = a @ Rcw
                J_all.append(J)
        r, w = np.concatenate(r_all), np.concatenate(w_all)
        return r, w, (np.vstack(J_all) if with_jac else None)

    def cost(r, w):
        return float(np.sum(w * r * r))

    def apply(x):
        nc = {n: _left(cams[n], x[col[("c", n)]:col[("c", n)] + 6]) for n in names}
        nq = {k: (_left(cubes[k], x[col[("s", k)]:col[("s", k)] + 6]) if k != 0 else cubes[k]) for k in cubes}
        return nc, nq

    if not obs or nparam == 0:
        return {"cams": cams, "cubes": cubes, "rms": float("nan"), "per_obs": {}, "std": {}}
    lam = 1e-3
    r, w, J = residuals(True)
    for _ in range(iters):
        H = J.T @ (w[:, None] * J)
        g = J.T @ (w * r)
        c0 = cost(r, w)
        improved = False
        for _try in range(8):
            x = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), -g)
            saved = cams, cubes
            cams, cubes = apply(x)
            r1, w1, _ = residuals(False)
            if cost(r1, w) < c0:
                lam = max(lam / 3, 1e-7)
                improved = True
                break
            cams, cubes = saved
            lam *= 4
        if not improved:
            break
        r, w, J = residuals(True)
        if np.abs(x).max() < 1e-8:
            break
    # bao cao
    per_obs, i = {}, 0
    for n, k, o in obs:
        m = 2 * len(o["img"])
        per_obs[(n, k)] = float(np.sqrt(np.mean(r[i:i + m].reshape(-1, 2) ** 2) * 2))
        i += m
    H = J.T @ (w[:, None] * J)
    dof = max(1, len(r) - nparam)
    sigma2 = cost(r, w) / dof
    std = {}
    try:
        C = np.linalg.inv(H) * sigma2
        for n in names:
            c = col[("c", n)]
            Rwc = cams[n][:3, :3].T
            Cp = Rwc @ C[c + 3:c + 6, c + 3:c + 6] @ Rwc.T   # tam camera C = -Rwc t -> dC = -Rwc dt
            std[n] = (float(np.sqrt(np.trace(Cp))) * 1000, float(np.degrees(np.sqrt(np.trace(C[c:c + 3, c:c + 3])))))
    except np.linalg.LinAlgError:
        pass
    return {"cams": cams, "cubes": cubes, "rms": float(np.sqrt(np.mean(r.reshape(-1, 2) ** 2) * 2)),
            "per_obs": per_obs, "std": std}


def solve(snaps: list[dict]) -> dict | None:
    """Khoi tao + BA + loai quan sat lech > MAX_OBS_RMS (toi da 3 vong)."""
    cams, cubes = initialise(snaps)
    if not cams:
        return None
    init = dict(cams)
    drop: set = set()
    for _ in range(3):
        res = bundle_adjust(snaps, cams, cubes, drop=drop)
        bad = {key for key, e in res["per_obs"].items() if e > MAX_OBS_RMS}
        if not bad:
            break
        drop |= bad
        cams = {n: T for n, T in res["cams"].items()}
        cubes = res["cubes"]
    res["dropped"] = sorted(drop)
    res["moved_mm"] = {n: float(np.linalg.norm(inv_T(res["cams"][n])[:3, 3] - inv_T(init[n])[:3, 3])) * 1000
                       for n in res["cams"]}
    per_cam: dict[str, list] = {}
    for (n, _k), e in res["per_obs"].items():
        if (n, _k) not in drop:
            per_cam.setdefault(n, []).append(e)
    res["cam_rms"] = {n: float(np.sqrt(np.mean(np.square(v)))) for n, v in per_cam.items()}
    res["cam_snaps"] = {n: len(v) for n, v in per_cam.items()}
    return res


# ------------------------------------------------------------------ thu thap trong viewer

class ExtrinsicCollector:
    def __init__(self, tracker, out_root: Path, intrinsics_path: Path | None):
        self.tracker = tracker
        self.out_root = out_root
        self.intr_path = intrinsics_path
        self.active = False
        self.auto = True
        self.status = ""
        self.snaps: list[dict] = []
        self.result: dict | None = None
        self.session: Path | None = None
        self.busy = False
        self.flash: dict[str, float] = {}       # camera -> thoi diem vua chup (vien sang tren o)
        self._hist: dict[str, deque] = {}       # camera -> (t, T_cam_cube, res) cac lan do gan day
        self._last_snap_t = 0.0
        self._still_set: set = set()
        self._still_since = 0.0
        self._lock = threading.Lock()

    def reset(self):
        with self._lock:
            self.snaps, self.result, self.session = [], None, None
            self._hist.clear()
        self.status = "Da xoa. Dat cube dung yen o giua ban cho lan chup dau (lan dau = goc he world)."

    # ---------- theo doi cube tren tung camera
    def _update(self):
        now = time.time()
        for name in self.tracker.feeds:
            r = self.tracker.view(name)
            cb = r and r["cube"]
            h = self._hist.setdefault(name, deque(maxlen=20))
            if cb is None or cb["rms"] > MAX_CUBE_RMS:
                if not h or h[-1][2] is not None:
                    h.append((now, None, None))
                continue
            if h and h[-1][2] is r:
                continue
            h.append((r["t"], make_T(cb["R"], cb["t"]), r))

    def state(self, name: str) -> str:
        """'still' / 'moving' / 'noisy' / '' (khong thay cube)."""
        h = self._hist.get(name)
        if not h or h[-1][2] is None:
            return ""
        last_t, T, _ = h[-1]
        if time.time() - last_t > 0.6:
            return ""
        win = [e for e in h if e[0] >= last_t - STILL_S]
        if any(e[2] is None for e in win):
            return "noisy"
        d = [(np.linalg.norm(e[1][:3, 3] - T[:3, 3]) * 1000, rot_deg(e[1][:3, :3].T @ T[:3, :3])) for e in win]
        if max(x for x, _ in d) > MOVING_MM:
            return "moving"
        span = last_t - win[0][0]
        if len(win) >= 3 and span >= 0.8 * STILL_S and all(x <= STILL_MM and a <= STILL_DEG for x, a in d):
            return "still"
        return "noisy"

    def tick(self):
        """Goi tu vong lap giao dien (~10 lan/s)."""
        if not self.active:
            return
        self._update()
        states = {n: self.state(n) for n in self.tracker.feeds}
        still = [n for n, s in states.items() if s == "still"]
        now = time.time()
        if set(still) != self._still_set:
            self._still_set, self._still_since = set(still), now
        if not self.auto or self.busy or any(s == "moving" for s in states.values()):
            return
        if self.snaps and not self._novel(still):
            # cube chua doi cho: camera vua dung yen sau lan chup truoc thi bo sung vao lan chup do
            new = [n for n in still if n not in self.snaps[-1]]
            if new:
                self.capture(new, extend=True)
            return
        # lan chup moi: cho moi camera dang thay cube deu dung yen (camera rung mai thi bo qua sau 1.5 s)
        seeing = [n for n, s in states.items() if s]
        if len(still) < 2 or now - self._last_snap_t < MIN_GAP_S:
            return
        if len(still) < len(seeing) and now - self._still_since < 1.5:
            return
        self.capture(still)

    def _novel(self, still: list[str]) -> bool:
        """Cube da doi cho / xoay du so voi lan chup truoc (so tren camera chung)."""
        prev = self.snaps[-1]
        common = [n for n in still if n in prev]
        if not common:
            return True
        for n in common:
            T, P = self._hist[n][-1][1], prev[n]["T"]
            if np.linalg.norm(T[:3, 3] - P[:3, 3]) * 1000 < MOVE_MM and rot_deg(T[:3, :3].T @ P[:3, :3]) < MOVE_DEG:
                return False
        return True

    def capture(self, cams: list[str] | None = None, extend: bool = False) -> int:
        """Chup cac camera `cams` (mac dinh: moi camera dang thay cube dung yen) thanh 1 snapshot moi,
        hoac them vao snapshot cuoi (extend, cube chua doi cho)."""
        if self.tracker.intr_path is None:
            self.status = "Chua co intrinsic -> khong chup duoc"
            return 0
        self._update()
        cams = cams if cams is not None else [n for n in self.tracker.feeds if self.state(n) == "still"]
        from pi_cube import MAX_VIEW_DEG

        cube = self.tracker.cube
        snap = {}
        for n in cams:
            r = self._hist[n][-1][2] if self._hist.get(n) else None
            kd = self.tracker._K(n, r["size"]) if r is not None else None
            if kd is None:
                continue
            ids = sorted(i for i in r["found"] if r["tags"][i]["view_deg"] <= MAX_VIEW_DEG) or sorted(r["found"])
            snap[n] = {"T": self._hist[n][-1][1], "ids": ids, "obj": np.vstack([cube.corners3d[i] for i in ids]),
                       "img": np.vstack([r["found"][i] for i in ids]), "K": kd[0], "dist": kd[1], "size": r["size"]}
        if not snap:
            self.status = "Khong camera nao thay cube dung yen (giu yen ~1 s)"
            return 0
        now = time.time()
        with self._lock:
            if extend and self.snaps:
                self.snaps[-1].update(snap)
            else:
                self.snaps.append(snap)
        self._last_snap_t = now
        for n in snap:
            self.flash[n] = now
        self.solve_async()
        return len(snap)

    def drop_last(self):
        with self._lock:
            if self.snaps:
                self.snaps.pop()
        self.solve_async() if self.snaps else self.reset()

    # ---------- giai + luu
    def solve_async(self):
        self.busy = True
        threading.Thread(target=self._solve, daemon=True).start()

    def _solve(self):
        try:
            with self._lock:
                snaps = list(self.snaps)
            t0 = time.perf_counter()
            res = solve(snaps)
            if res is None:
                self.status = "Chua giai duoc"
                return
            res["n_snaps"] = len(snaps)
            res["seconds"] = time.perf_counter() - t0
            self.result = res
            path = self.save(snaps, res)
            self.status = self.summary() + f"  -> {path.parent.name}/{path.name}"
            print(self.report(), flush=True)
        except Exception as e:  # khong de thread chet im lang
            self.status = f"Loi khi giai: {e}"
            raise
        finally:
            self.busy = False

    def summary(self) -> str:
        res = self.result
        if not res:
            return ""
        n_all = len(self.tracker.feeds)
        worst = max(res["std"].values(), key=lambda v: v[0], default=None)
        text = (f"{res['n_snaps']} lan chup, {len(res['cams'])}/{n_all} camera noi duoc, RMS {res['rms']:.2f} px")
        if worst:
            text += f", std vi tri camera <= {worst[0]:.1f} mm / {worst[1]:.2f}°"
        if res["dropped"]:
            text += f", bo {len(res['dropped'])} quan sat lech"
        return text

    def report(self) -> str:
        res = self.result
        lines = [f"\nExtrinsic: {self.summary()}  (giai {res['seconds']:.2f} s)",
                 "  camera     x mm    y mm    z mm   nhin ve (x y z)     RMS px  so lan  std mm  std deg  BA dich mm"]
        for n in sorted(res["cams"]):
            Twc = inv_T(res["cams"][n])
            x, y, z = Twc[:3, 3] * 1000
            v = Twc[:3, 2]
            s = res["std"].get(n, (float("nan"), float("nan")))
            lines.append(f"  {n:9s} {x:7.0f} {y:7.0f} {z:7.0f}   {v[0]:+.2f} {v[1]:+.2f} {v[2]:+.2f}      "
                         f"{res['cam_rms'].get(n, float('nan')):5.2f}  {res['cam_snaps'].get(n, 0):6d}  {s[0]:6.1f}  "
                         f"{s[1]:7.2f}  {res['moved_mm'][n]:9.1f}")
        missing = sorted(set(self.tracker.feeds) - set(res["cams"]))
        if missing:
            lines.append(f"  chua noi duoc: {', '.join(missing)} (can 1 lan chup co camera nay va 1 camera da noi)")
        return "\n".join(lines)

    def save(self, snaps: list[dict], res: dict) -> Path:
        from pi_calib import palm_name

        if self.session is None:
            self.session = self.out_root / dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session.mkdir(parents=True, exist_ok=True)
        intr = {}
        if self.intr_path:
            intr = {c.get("ros_camera"): c for c in (yaml.safe_load(Path(self.intr_path).read_text())["cameras"].values())}
        cams = {}
        for n in sorted(res["cams"], key=palm_name):
            T = res["cams"][n]
            Twc = inv_T(T)
            base = {k: intr.get(n, {}).get(k) for k in ("ros_camera", "image_size", "K", "dist", "distortion_model")}
            s = res["std"].get(n)
            cams[palm_name(n)] = {**base, "T_cam_world": [[float(v) for v in row] for row in T],
                                  "world_from_camera": {"position": [float(v) for v in Twc[:3, 3]],
                                                        "quaternion_xyzw": quat_xyzw(Twc[:3, :3])},
                                  "time_offset_ns": 0.0,
                                  "rms_px": round(res["cam_rms"].get(n, float("nan")), 4),
                                  "snapshots": res["cam_snaps"].get(n, 0),
                                  "std_position_mm": round(s[0], 2) if s else None,
                                  "std_rotation_deg": round(s[1], 3) if s else None}
        data = {"schema": CAMERAS_SCHEMA, "calibration_id": self.session.name,
                "created": dt.datetime.now().isoformat(timespec="seconds"),
                "world_frame": "cube_snapshot0",
                "camera_frame_convention": "OpenCV optical (x right, y down, z forward); T_cam_world maps world -> camera",
                "source": "ur5e_ros/tools/pi_extrinsics.py (cube AprilTag)",
                "intrinsics": str(self.intr_path) if self.intr_path else None,
                "cube": self.tracker.cube.spec,
                "cameras": cams,
                "report": {"snapshots": len(snaps), "rms_px": round(res["rms"], 4),
                           "dropped": [[palm_name(n), k] for n, k in res["dropped"]],
                           "not_connected": [palm_name(n) for n in sorted(set(self.tracker.feeds) - set(res["cams"]))]}}
        path = self.session / "cameras.yaml"
        path.write_text(yaml.safe_dump(data, sort_keys=False, width=120, allow_unicode=True))
        obs = [{palm_name(n): {"ros_camera": n, "ids": o["ids"], "img": o["img"].round(3).tolist(),
                               "size": list(o["size"])} for n, o in s.items()} for s in snaps]
        (self.session / "observations.json").write_text(json.dumps({"cube": self.tracker.cube.spec, "snapshots": obs}))
        return path

    # ---------- cho giao dien
    def world_cube(self) -> dict[str, np.ndarray]:
        """{camera: vi tri tam cube trong world (m)} theo pose cube hien tai cua tung camera da noi."""
        res = self.result
        out = {}
        if not res:
            return out
        for n, T in res["cams"].items():
            r = self.tracker.view(n)
            cb = r and r["cube"]
            if cb and cb["rms"] <= MAX_CUBE_RMS:
                out[n] = (inv_T(T) @ np.append(cb["t"], 1.0))[:3]
        return out
