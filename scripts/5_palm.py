"""Bước 5: PALM gốc trên video demo 4 D435 (rig PALM, 30 Hz): nhận thức giai đoạn 1–2 + chọn tư thế kẹp -> palm_grasp.json
(tư thế gắp cho cách `ditto_palm`).

Bản chép NGUYÊN của ~/dd_palm_ws/scripts/3_palm.py, chỉ đổi module đường dẫn sang dittopalm.envs, để workspace
này tự chạy được PALM mà không cần dd_palm_ws. Kết quả PALM của 45 task đã chạy ở dd_palm_ws được chép vào work/ (cùng đầu
vào RGB-D 4 D435 rig4, cùng mã, cùng cấu hình -> cùng kết quả; nguồn và sha256 ở work/PALM_NGUON.md), nên run_batch.sh
KHÔNG chạy lại bước này khi đã có palm_grasp.json (PALM_RERUN=1 để chạy lại).

Chạy bằng venv ~/palm_perc/.venv (torch cu130 + WiLoR / FoundationPose / SAM 2 / Grounding DINO). Không chạy cùng job GPU khác.
Mã PALM (~/palm_reproduce) không bị sửa: giai đoạn 1 gọi nguyên module, phần cần bỏ GT được chép lại tối thiểu ở đây.

Dữ liệu PALM của mỗi env: work/<env>/palm_sim/ (bố cục `data` của palm.sim):
  render/rig4/<task>/{cams.json, cam0..3 -> symlink tới human_data/<task>/traj_0/rig4/cam*, DONE}
  clips/<task>.npz      obj_T = ĐƠN VỊ (không có GT), fps 30: palm.sim.eval_objpose bắt buộc đọc obj_T / lưới
  meshes/none.ply       lưới giả (khối 1 cm): eval_objpose chỉ dùng lưới GT để CHẤM, --mesh recon dựng lưới từ depth
  private_mano -> ~/palm_perc/private_mano (MANO không chumpy, jreg, vùng tay tự dựng)
Các bước (đúng cấu hình PALM của ~/dd_palm_ws):
  1a fit_mano   --stage obs/fit --variants pc --free_gate 0.5                 (WiLoR 4 camera + khớp MANO RGB-D)
  1b target_id  --hand_filter --single_obj                                    (Grounding DINO + SAM 2: mask vật dịch)
  1c eval_objpose --mesh recon --batched --graph 1 --recon_filter 1, mask dự đoán, tay dự đoán   (FoundationPose)
  2  tiếp xúc   = run_contact tổ hợp "pipe" (--plane --pred 0.002,0,0.003 --tsm 8 --hmin 0.8), chép lại KHÔNG GT:
                  run_contact gốc trộn GT (khung chấm = tay GT gần vật, A0 = G[f0]^-1) -> ở đây khung chấm = tay DỰ ĐOÁN
                  cách cloud <= NEAR_M (3 cm) và pose vật hợp lệ; A0 = I (hệ vật = thế giới khung f0).
  3  tư thế kẹp = perc_source (--frames lift) -> perc_m (mh_A3f_l2r10_f0_s0: vật ngoài tập PALM, không có fold riêng
                  -> cố định fold 0, như --fixed-run) -> perc_poses (--mls 0.006 --tws-static), gripper 2F-85, biến thể C1,
                  ưu tiên cổ tay = khớp 0 của tay dự đoán lúc t_g. perc_poses gốc dùng GT để đặt vào cảnh (Tf) và đo
                  D_h -> ở đây cảnh = chính hệ thế giới của demo (Tf = I), không đo D_h.
  t_g, t_end    = định nghĩa tws/replay_select (pha mang đầu tiên: khối tâm cao >= 2 cm, đỉnh >= 3 cm, >= 1 s; lùi tới
                  khi cao < 3 mm rồi - 0,1 s; t_end = hết pha, <= 8 s) trên chuyển động vật NHẬN THỨC (fused).
  Mang          = như tws/sim_replay: TCP(t) = W(t) W(t_g)^-1 T_g, W = khung giải phẫu cổ tay (contactsim.pcd) từ 21 khớp
                  fit_mano (thứ tự OpenPose: cổ tay 0, gốc trỏ 5, gốc giữa 9, gốc út 17), làm mịn Gauss sigma 1,5 khung.
Kiểm (CHỈ báo cáo, không vào mô hình): chuyển động vật nhận thức so với GT demo, t_g so với t_g tính trên GT.
Ra work/<env>/<task>/palm_grasp.json (+ work/<env>/palm_sim/...).

  env -u PYTHONPATH ~/palm_perc/.venv/bin/python scripts/5_palm.py --env hocap --tasks <task> ... [--steps all]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation as Rot

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
from dittopalm import envs as E  # noqa: E402

PALM = Path(os.environ.get("PALM_REPRO", Path.home() / "palm_reproduce"))
PERC = Path(os.environ.get("PALM_PERC", Path.home() / "palm_perc"))
sys.path.insert(0, str(PALM))
PASS, FIT, TID, OBJ = "rig4", "rig4_v1", "rig4_m3", "rig4_recon_pred_s2"
CONTACT = "rig4_v2"
M_RUN = "mh_A3f_l2r10_f0_s0"
GRIPPER, VARIANT = "2f85", "C1"
PRED, TSM, HMIN_C = (0.002, 0.0, 0.003), 8, 0.8          # test_v2 của run_contact
MLS_SEL = 0.006
OP_WRIST, OP_INDEX1, OP_MIDDLE1, OP_PINKY1 = 0, 5, 9, 17
SIGMA_W = 1.5                                            # tws/sim_replay.SIGMA
LIFT_POS, LIFT_MIN, PRE_S, MAX_S, MIN_S, DOWN_M = 0.005, 0.03, 0.1, 8.0, 1.0, 0.02   # tws/replay_select
PAD_TO_TCP = 0.005        # tâm mặt pad 2F-85 (z 0,09-0,16 m sau đế) nằm sau TCP (0,13 m) 5 mm theo hướng tiếp cận
DROP_WORDS = {"hot3d", "robolab", "ycb", "objaverse", "hope", "arena", "gso"}


def palm_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONPATH=str(PALM), PALM_REPOS=str(PERC / "repos"), PYOPENGL_PLATFORM="egl",
               TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    return env


def run(cmd: list, log: Path) -> None:
    print("  $", " ".join(map(str, cmd)), flush=True)
    t0 = time.time()
    with open(log, "a") as fh:
        fh.write("$ " + " ".join(map(str, cmd)) + "\n")
        fh.flush()
        r = subprocess.run([str(c) for c in cmd], env=palm_env(), stdout=fh, stderr=subprocess.STDOUT)
    print(f"    -> mã {r.returncode}, {time.time() - t0:.0f}s (log {log})", flush=True)
    if r.returncode != 0:
        raise SystemExit(f"[3] lỗi bước PALM, xem {log}")


def xf(T, X):
    return X @ T[:3, :3].T + T[:3, 3]


# ------------------------------------------------------------------ chuẩn bị bố cục data của PALM
def prep(env: str, tasks: list) -> Path:
    D = E.palm_data(env)
    for sub in ("clips", "meshes"):
        (D / sub).mkdir(parents=True, exist_ok=True)
    if not (D / "private_mano").exists():
        (D / "private_mano").symlink_to(PERC / "private_mano")
    dummy = D / "meshes" / "none.ply"
    if not dummy.exists():
        import trimesh
        trimesh.creation.box((0.01, 0.01, 0.01)).export(dummy)
    for t in tasks:
        src = E.rig_dir(env, t)
        dst = D / "render" / PASS / t
        dst.mkdir(parents=True, exist_ok=True)
        info = json.loads((src / "cams.json").read_text())
        name = " ".join(w for w in info["meta"]["obj_name"].split() if w.lower() not in DROP_WORDS)
        info["meta"].update(obj_name=name, mesh="none.ply", dataset="sim")     # tên vật = câu lệnh văn bản (đầu vào PALM)
        (dst / "cams.json").write_text(json.dumps(info, indent=1))
        for k in range(len(info["cams"])):
            ln = dst / f"cam{k}"
            if ln.is_symlink() or ln.exists():
                ln.unlink()
            ln.symlink_to(src / f"cam{k}")
        (dst / "DONE").write_text("ok\n")
        n = int(info["n"])
        fc = mano_faces()                       # mặt lưới MANO (topo cố định, không phải GT): pred_masks.HandMasks đọc ở đây
        np.savez_compressed(D / "clips" / f"{t}.npz", obj_T=np.repeat(np.eye(4)[None], n, 0), fps=np.float64(30.0),
                            frames=np.arange(n), faces_left=fc["left"], faces_right=fc["right"])
    (D / f"clips_{env}.json").write_text(json.dumps([{"clip": t, "split": "test"} for t in tasks]))
    return D


def stage1(env: str, tasks: list, D: Path) -> None:
    py = PERC / ".venv" / "bin" / "python"
    cl = D / f"clips_{env}.json"
    log = D / "logs"
    log.mkdir(exist_ok=True)
    common = ["--data", D, "--pass", PASS, "--clips", cl]
    run([py, "-m", "palm.sim.fit_mano", *common, "--name", FIT, "--stage", "obs", "--free_gate", "0.5"], log / "1a_fit_obs.txt")
    run([py, "-m", "palm.sim.fit_mano", *common, "--name", FIT, "--stage", "fit", "--variants", "pc", "--free_gate", "0.5"],
        log / "1a_fit.txt")
    run([py, "-m", "palm.sim.target_id", *common, "--name", TID, "--hands", f"fit_mano/{FIT}/fit:pc",
         "--ws", PERC / "gsam_ws", "--hand_filter", "--single_obj"], log / "1b_target_id.txt")
    run([py, "-m", "palm.sim.eval_objpose", *common, "--name", OBJ, "--mesh", "recon", "--batched", "--graph", "1",
         "--recon_filter", "1", "--mask_src", f"target_id/{TID}", "--hand_src", f"fit_mano/{FIT}/fit:pc"],
        log / "1c_eval_objpose.txt")
    miss = [t for t in tasks if not (D / "eval_obj" / OBJ / f"{t}.npz").exists()]
    if miss:                                    # eval_objpose bắt lỗi từng đoạn rồi vẫn thoát mã 0
        raise SystemExit(f"[3] eval_objpose không ra kết quả cho {miss}: xem {log / '1c_eval_objpose.txt'}")


# ------------------------------------------------------------------ giai đoạn 2 (không GT)
def mano_faces() -> dict:
    out = {}
    for s in ("left", "right"):
        with open(PERC / "private_mano" / f"MANO_{s.upper()}.pkl", "rb") as fh:
            out[s] = np.asarray(pickle.load(fh, encoding="latin1")["f"], np.int64)
    return out


def contact(D: Path, task: str) -> dict:
    from palm.contact import run_contact as RC
    from palm.contact.geom import outward_faces
    from palm.contact.ops import NREG, Params, Surface, gaussians, smooth_track, snap
    a = SimpleNamespace(pas=PASS, obj_run=OBJ, fit=f"fit_mano/{FIT}", tid=f"target_id/{TID}", mls=0.0, plane=True,
                        more=False, hmin=HMIN_C, tsm=TSM)
    info = json.loads((D / "render" / PASS / task / "cams.json").read_text())
    Ez = np.load(D / "eval_obj" / OBJ / f"{task}.npz")
    F, health = Ez["fused"], np.nan_to_num(Ez["health"], nan=0.0)
    Vp = np.load(D / a.fit / "fit" / f"{task}__pc.npz")["V"].astype(float)
    n = min(len(F), len(Vp))
    validF = np.isfinite(F[:n]).all((1, 2))
    f0 = int(np.flatnonzero(validF)[0]) if validF.any() else 0
    Vp = Vp[:n]
    okp = np.isfinite(Vp).all((2, 3))
    fc = mano_faces()
    Fh = []
    for h, side in enumerate(("left", "right")):
        f_ok = np.flatnonzero(okp[:, h])
        Fh.append(outward_faces(Vp[f_ok[0], h], fc[side]) if len(f_ok) else fc[side])
    L = SimpleNamespace(clip=task, info=info, F=F, health=health, n=n, validF=validF, f0=f0, Vp=Vp, okp=okp)
    cP, cN, cinfo = RC.build_cloud(D, a, L)
    sc = Surface(cP, cN, plane=True) if len(cP) > 100 else None
    region = np.load(D / "private_mano" / "mano_regions.npz")["region"].astype(np.int64)
    prm = Params(*PRED)
    Dp = [F[f0] @ np.linalg.inv(F[t]) if validF[t] else None for t in range(n)]
    usep = validF[:n] & (health[:n] >= HMIN_C)
    hand_pr = np.full((n, 2, 778, 3), np.nan, np.float32)
    for t in range(n):
        for h in range(2):
            if okp[t, h] and Dp[t] is not None:
                hand_pr[t, h] = xf(Dp[t], Vp[t, h])
    # khung chấm (thay eval_frames dùng tay GT): tay DỰ ĐOÁN cách cloud <= NEAR_M, pose vật dự đoán hợp lệ
    hev = np.zeros((n, 2), bool)
    if sc is not None:
        ct = cKDTree(cP)
        for t in range(n):
            for h in range(2):
                if np.isfinite(hand_pr[t, h]).all():
                    hev[t, h] = ct.query(hand_pr[t, h][::7].astype(float))[0].min() <= RC.NEAR_M
    ev = hev.any(1)
    r = dict(p=np.zeros((n, 2, NREG)), c=np.full((n, 2, NREG, 3), np.nan), nr=np.full((n, 2, NREG, 3), np.nan),
             sig=np.full((n, 2, NREG), np.nan), ci=np.full((n, 2, NREG), -1, np.int64), use=np.zeros((n, 2), bool))
    if sc is not None:
        for t in range(n):                                  # lượt 1 (tsm > 0: mọi khung có tay dự đoán)
            for h in range(2):
                if not okp[t, h] or Dp[t] is None:
                    continue
                g = gaussians(sc, xf(Dp[t], Vp[t, h]), Fh[h], region, prm)
                r["p"][t, h], r["c"][t, h], r["nr"][t, h], r["sig"][t, h], r["ci"][t, h] = g["p"], g["c"], g["n"], g["sig"], g["ci"]
                r["use"][t, h] = usep[t]
        for h in range(2):                                  # lượt 2: làm mượt thời gian rồi bám lại lên bề mặt
            x = np.concatenate([r["c"][:, h], r["nr"][:, h], r["sig"][:, h, :, None]], -1)
            ps, xs = smooth_track(r["p"][:, h], x, r["use"][:, h], TSM)
            for t in np.flatnonzero(hev[:, h]):
                for q in range(NREG):
                    if ps[t, q] >= 0.05 and np.isfinite(xs[t, q]).all():
                        nb = xs[t, q, 3:6] / max(np.linalg.norm(xs[t, q, 3:6]), 1e-12)
                        ci = snap(sc, xs[t, q, :3], nb)
                        r["ci"][t, h, q], r["c"][t, h, q], r["sig"][t, h, q] = ci, sc.P[ci], xs[t, q, 6]
                    elif ps[t, q] < 0.05:
                        r["ci"][t, h, q] = -1
            r["p"][:, h] = ps
    out = dict(p=np.zeros((n, 2, NREG), np.float32), c=np.full((n, 2, NREG, 3), np.nan, np.float32),
               sig=np.full((n, 2, NREG), np.nan, np.float32), ci=np.full((n, 2, NREG), -1, np.int32))
    for t in range(n):                                      # lượt 3: chỉ giữ khung chấm (như run_contact)
        for h in range(2):
            if ev[t] and hev[t, h]:
                for k in out:
                    out[k][t, h] = r[k][t, h]
    arr = dict(A0=np.eye(4), cl_P=cP.astype(np.float32), cl_N=cN.astype(np.float16), faces_l=Fh[0], faces_r=Fh[1],
               hand_pr=hand_pr.astype(np.float16), ev=ev, hev=hev, f0=f0, health=health[:n].astype(np.float32),
               **{f"pipe_{k}": v for k, v in out.items()})
    dst = D / "contact" / CONTACT
    dst.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst / f"{task}.npz", **arr)
    return dict(n=n, f0=f0, n_ev=int(ev.sum()), cloud=cinfo, n_valid_pose=int(validF.sum()),
                n_contact=int((out["p"] >= 0.5).any(-1).sum()))


# ------------------------------------------------------------------ giai đoạn 3: tư thế kẹp + t_g + cổ tay
def quat_seq(R):
    q = Rot.from_matrix(R).as_quat()
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0:
            q[i] = -q[i]
    return q


def smooth(T, sig):
    """= tws/sim_replay.smooth (Gauss vị trí + quaternion cùng dấu, chuẩn hoá; biên: chuẩn hoá trọng số)."""
    if sig <= 0 or len(T) < 3:
        return T.copy()
    n, r = len(T), int(np.ceil(3 * sig))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
    P, Q = T[:, :3, 3], quat_seq(T[:, :3, :3])
    out = T.copy()
    for i in range(n):
        lo, hi = max(0, i - r), min(n, i + r + 1)
        w = k[lo - i + r:hi - i + r]
        out[i, :3, 3] = (w[:, None] * P[lo:hi]).sum(0) / w.sum()
        q = (w[:, None] * Q[lo:hi]).sum(0)
        out[i, :3, :3] = Rot.from_quat(q / np.linalg.norm(q)).as_matrix()
    return out


def carry_phase(c: np.ndarray, fps: float, t0: int = 0):
    """tws/replay_select.scene_stats trên quỹ đạo khối tâm c (n,3) từ t0 -> (t_g, t_end) hoặc None."""
    h = c[t0:, 2] - c[t0, 2]
    up = h >= DOWN_M
    seg, k = None, 0
    while k < len(up):
        if not up[k]:
            k += 1
            continue
        e = k
        while e < len(up) and up[e]:
            e += 1
        if h[k:e].max() >= LIFT_MIN and (e - k) >= MIN_S * fps:
            seg = (k, e)
            break
        k = e
    if seg is None:
        return None
    a0 = seg[0]
    while a0 > 0 and h[a0 - 1] > 0.003:
        a0 -= 1
    tg = t0 + max(0, a0 - int(round(PRE_S * fps)))
    te = min(t0 + seg[1], tg + int(round(MAX_S * fps)))
    return tg, te


def fill(T, ok):
    idx = np.flatnonzero(ok)
    out = T.copy()
    for t in np.flatnonzero(~ok):
        out[t] = T[idx[np.argmin(np.abs(idx - t))]]
    return out


def anatomical_frame(wrist, index1, middle1, pinky1, side: int) -> np.ndarray:
    """Chép NGUYÊN VĂN contactsim/pcd.anatomical_frame (import contactsim.pcd kéo theo coacd / mô phỏng, không cần ở đây).
    (…,3) mỗi điểm -> (…,4,4). Pháp tuyến lòng bàn tay = (trỏ - cổ tay) x (út - cổ tay) với tay phải, ngược dấu với tay trái."""
    x = middle1 - wrist
    x /= np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12
    zr = np.cross(index1 - wrist, pinky1 - wrist) * (1.0 if side == 1 else -1.0)
    z = zr - (zr * x).sum(-1, keepdims=True) * x
    z /= np.linalg.norm(z, axis=-1, keepdims=True) + 1e-12
    T = np.zeros(wrist.shape[:-1] + (4, 4))
    T[..., :3, 0], T[..., :3, 1], T[..., :3, 2], T[..., :3, 3], T[..., 3, 3] = x, np.cross(z, x), z, wrist, 1.0
    return T


def anatomical(J, side):
    return anatomical_frame(J[:, OP_WRIST], J[:, OP_INDEX1], J[:, OP_MIDDLE1], J[:, OP_PINKY1], side)


def grasp(D: Path, env: str, task: str, cinfo: dict) -> dict:
    import torch
    from palm.grasp import m_data as MD
    from palm.grasp import physics as P
    from palm.grasp import select as SL
    from palm.grasp import train_m as TM
    from palm.grasp.perc_m import item_from_perc
    from palm.grasp.perc_poses import held_tws, sel_cloud
    from palm.grasp.perc_source import HMIN, P_MIN
    from tws import contact_data as CD
    from tws import contact_physics as PH
    from tws import gripper_bridge as GB
    from tws import train_contact as T
    from tws import wrench as W

    meta = E.load_meta(env, task)
    h = 0 if meta.get("hand", "right") == "left" else 1          # bên tay của demo (như clip PALM: c["hand"])
    fps = 30.0
    Z = np.load(D / "contact" / CONTACT / f"{task}.npz")
    Ez = np.load(D / "eval_obj" / OBJ / f"{task}.npz")
    F, health = Ez["fused"], np.nan_to_num(Ez["health"], nan=0.0)
    n = min(len(F), len(Z["pipe_p"]))
    validF = np.isfinite(F[:n]).all((1, 2))
    res = dict(found=0, hand=meta.get("hand", "right"), fps=fps, n=n)
    if not validF.any():
        return res | dict(fail="khong_pose_vat")
    f0 = int(np.flatnonzero(validF)[0])
    Pw, Nw = Z["cl_P"].astype(np.float64), Z["cl_N"].astype(np.float64)
    if len(Pw) < 100:
        return res | dict(fail="cloud_rong")
    Nw /= np.linalg.norm(Nw, axis=1, keepdims=True).clip(1e-9)
    # ---- perc_source.one_clip (frames = "lift"), A0 = I
    hull = ConvexHull(Pw)
    Fh = hull.simplices.copy()
    ctr = Pw[hull.vertices].mean(0)
    a_, b_, c_ = Pw[Fh[:, 0]], Pw[Fh[:, 1]], Pw[Fh[:, 2]]
    inward = np.einsum("ij,ij->i", np.cross(b_ - a_, c_ - a_), a_ - ctr) < 0
    Fh[inward] = Fh[inward][:, [0, 2, 1]]
    _, com, Iu = P.mass_properties(Pw, Fh)
    L = float(np.linalg.norm(Pw - com, axis=1).max())
    Fi = fill(F[:n], validF)
    Dw = np.einsum("nij,jk->nik", Fi, np.linalg.inv(Fi[f0]))
    w, cw = W.task_wrench(Dw[:, None], [com], [Iu], [1.0], 0, np.array([0.0, 0, 1.0]), fps, L)
    lift = (cw[:, 2] - cw[f0, 2]) >= W.LIFT_M
    use = validF & (health[:n] >= HMIN) & lift
    use[: W.SG_WIN // 2] = use[n - W.SG_WIN // 2:] = False
    tree = cKDTree(Pw)
    frames = []
    for t in np.flatnonzero(use):
        k = np.flatnonzero(Z["pipe_p"][t, h] >= P_MIN)
        cc = Z["pipe_c"][t, h, k].astype(np.float64)
        frames.append(dict(t=int(t), w=w[t].astype(np.float64), p=cc - com, n=Nw[tree.query(cc)[1]], finger=k.astype(int),
                           conf=Z["pipe_p"][t, h, k].astype(np.float64), sigma=Z["pipe_sig"][t, h, k].astype(np.float64)))
    imp = P.importance(frames, L, surf=(Pw - com, Nw), min_frames=3, agg="max2", infeas="zero")
    _, acc, Rm, om, al = W.rigid_kinematics(Dw, com, fps)
    tu = np.flatnonzero(use)
    tb = lambda v: np.einsum("nji,nj->ni", Rm[tu], v)        # noqa: E731
    g = np.array([0.0, 0, -W.G])
    zp = dict(pts=Pw.astype(np.float32), nrm=Nw.astype(np.float32), com=com, L=L, t=imp["t"],
              w_held=w[tu].astype(np.float32), gdir_held=tb(np.tile([0.0, 0, -1.0], (len(tu), 1))).astype(np.float32),
              acc_g=tb(acc[tu] - g).astype(np.float32), omega=tb(om[tu]).astype(np.float32),
              alpha=tb(al[tu]).astype(np.float32), meta=json.dumps(dict(clip=task, hand=h, n=n, fps=fps)))
    # ---- perc_m: mô hình M + tay (fold 0 cố định)
    run = TM.RUNS / M_RUN
    ma = json.loads((run / "m_args.json").read_text())
    cfg, _ = T.load_run(run, None)
    TM.patch_model(ma["flow"], ma.get("hand", False))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = T.make_model(cfg).to(dev)
    m.load_state_dict(torch.load(run / "ckpt_best.pt", map_location=dev, weights_only=False)["ema"])
    m.eval()
    hand = (Z, dict(np.load(D / "private_mano" / "jreg.npz"))) if ma.get("hand", False) else None
    it, com_m = item_from_perc(zp, np.random.default_rng(0), hand, ("pipe", "hand_pr"), None)
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        pr = m.predict(T.to_dev(CD.collate([it]), dev)).float().clamp(0, 1).cpu().numpy()[0]
    pr = pr.mean(0) if pr.ndim == 3 else pr
    cen = MD.centers_from_heat(it["pts"].astype(np.float64), it["feat"][:, :3].astype(np.float64), pr)
    cen["mu"] = cen["mu"].astype(np.float64) + com_m
    del m
    # ---- t_g, t_end trên chuyển động nhận thức (khối tâm cloud)
    cph = carry_phase(cw, fps, f0)
    if cph is None:
        return res | dict(fail="khong_pha_mang", f0=f0, n_lift=int(lift.sum()))
    tg, te = cph
    # ---- cổ tay dự đoán (fit_mano, thứ tự OpenPose)
    J = np.load(D / "fit_mano" / FIT / "fit" / f"{task}__pc.npz")["J"][:n, h].astype(np.float64)
    okJ = np.isfinite(J).all((1, 2))
    pw = None
    if 0 <= tg < len(J) and okJ[tg]:
        pw = xf(np.linalg.inv(Dw[tg]), J[tg, OP_WRIST][None])[0]          # cổ tay lúc t_g, hệ vật khung f0
    # ---- perc_poses.one (Tf = I) + select
    pts, nrm = sel_cloud(zp, MLS_SEL)
    ck = SL.kept(cen).copy()
    tws = held_tws(zp, True)
    tws = tws[PH.extreme_samples(tws, PH.MAX_TWS)] if len(tws) else tws
    sel = SL.select(pts, nrm, ck, tws, L, GB.GRIPPERS[GRIPPER], wrist=pw) if len(ck) and len(tws) else {VARIANT: None}
    rv = sel.get(VARIANT)
    info = dict(f0=f0, t_g=int(tg), t_end=int(te), n_lift_frames=int(use.sum()), n_centers=int(len(ck)),
                wrist_prior=pw is not None, contact=cinfo, m_run=M_RUN)
    if rv is None:
        return res | info | dict(fail="khong_tu_the")
    s = SL.summarize(rv, np.zeros((len(pts), 3)), pts)
    c, ex, ez, width = np.array(s["pose"][:3]), np.array(s["pose"][3:6]), np.array(s["pose"][6:9]), float(s["pose"][9])
    ex /= np.linalg.norm(ex)
    ez = ez - (ez @ ex) * ex
    ez /= np.linalg.norm(ez)
    Tsel = np.eye(4)                                   # TCP UR5e: z = tiếp cận, y = trục kẹp
    Tsel[:3, :3] = np.c_[np.cross(ex, ez), ex, ez]
    Tsel[:3, 3] = c + PAD_TO_TCP * ez
    Tg = Dw[tg] @ Tsel                                 # hệ vật khung f0 -> thế giới lúc t_g
    if not okJ.any():
        return res | info | dict(fail="khong_co_tay")
    Wt = smooth(anatomical(fill(J, okJ), h), SIGMA_W)
    rel = [Wt[f] @ np.linalg.inv(Wt[tg]) for f in range(tg, min(te, n))]
    res.update(info, found=1, gripper=GRIPPER, variant=VARIANT, T_g=Tg.tolist(), width_m=width,
               W_rel=[r.tolist() for r in rel], frames_30hz=[tg, tg + len(rel) - 1],
               select={k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in s.items() if k != "pose"},
               pose_palm=s["pose"])
    # ---- KIỂM so với GT demo (chỉ báo cáo)
    try:
        pdir = E.data_dir(env, task) / "traj_0" / "processed_3d"
        mi = next(j for j, o in enumerate(meta["objects"]) if o.get("main"))
        O15 = np.load(pdir / "demo_obj_pose.npy")[mi].astype(np.float64)
        ev = np.arange(0, n, 2)
        ev = ev[ev // 2 < len(O15)]
        Og = O15[ev // 2]
        Dgt = np.einsum("nij,jk->nik", Og, np.linalg.inv(O15[f0 // 2]))
        okv = validF[ev]
        e_t = np.linalg.norm(xf_many(Dw[ev], com) - xf_many(Dgt, com), axis=1)[okv]
        e_R = np.degrees(Rot.from_matrix(np.einsum("nji,njk->nik", Dw[ev][:, :3, :3], Dgt[:, :3, :3])).magnitude())[okv]
        cg = Og[:, :3, 3]
        cgt = carry_phase(np.repeat(cg, 2, 0)[:n], fps, 0)
        res["checks_gt"] = dict(obj_rel_t_mm_med=round(float(np.median(e_t) * 1000), 1),
                                obj_rel_t_mm_p95=round(float(np.percentile(e_t, 95) * 1000), 1),
                                obj_rel_R_deg_med=round(float(np.median(e_R)), 1), pose_valid=round(float(validF.mean()), 3),
                                t_g_gt=None if cgt is None else int(cgt[0]), t_end_gt=None if cgt is None else int(cgt[1]))
    except Exception as e:  # noqa: BLE001
        res["checks_gt"] = dict(error=repr(e)[:200])
    return res


def xf_many(T, p):
    return np.einsum("nij,j->ni", T[:, :3, :3], p) + T[:, :3, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, choices=list(E.ENVS))
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--steps", default="all", help="prep,stage1,contact,grasp | all")
    a = ap.parse_args()
    steps = {"prep", "stage1", "contact", "grasp"} if a.steps == "all" else set(a.steps.split(","))
    D = prep(a.env, a.tasks) if "prep" in steps else E.palm_data(a.env)
    if "stage1" in steps:
        stage1(a.env, a.tasks, D)
    for t in a.tasks:
        cinfo = {}
        if "contact" in steps:
            cinfo = contact(D, t)
            print(f"[3] {t}: tiếp xúc {json.dumps(cinfo)}", flush=True)
            (D / "contact" / CONTACT / f"{t}.json").write_text(json.dumps(cinfo))
        elif (D / "contact" / CONTACT / f"{t}.json").exists():
            cinfo = json.loads((D / "contact" / CONTACT / f"{t}.json").read_text())
        if "grasp" in steps:
            r = grasp(D, a.env, t, cinfo)
            out = E.work_dir(a.env, t) / "palm_grasp.json"
            out.write_text(json.dumps(r, indent=1))
            short = {k: r.get(k) for k in ("found", "fail", "t_g", "t_end", "width_m", "wrist_prior", "checks_gt")}
            print(f"[3] {t}: {json.dumps(short)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
