"""Chấm CÚ CẦM và ĐOẠN MANG của từng lần chạy robot theo cách đánh giá của PALM (luận văn mục 5.1, 5.6; mã
~/palm_reproduce/tws/sim_replay.py và palm/grasp/report_stages.py), thay cho thành công / thất bại của task.
Bản chép ~/dd_palm_ws/scripts/eval_grasp.py: cùng hình học, cùng ngưỡng, cùng vùng chạm người, cùng D_h; chỉ
đổi phần THỜI GIAN cho runner DITTO (robot không chạy cùng nhịp với demo) và tính lần không mô phỏng là hỏng mọi tầng.

Chỉ đọc kết quả đã có (results/<env>/<task>/<ditto|ditto_palm>/run<k>/{metrics.json, rollout.npz}, work/<env>/<task>/
palm_grasp.json) và GT của dữ liệu (lưới vật USD, chuyển động vật demo, lưới tay demo). GT CHỈ để chấm, không vào mô hình.

Định nghĩa:
  * Pha mang GT [g0, g1) (bước 15 Hz của demo): định nghĩa tws/replay_select (như scripts/5_palm.py, carry_phase) trên quỹ
    đạo vật GT: khối tâm cao ≥ 2 cm, đỉnh ≥ 3 cm, kéo dài ≥ 1 s; g0 lùi về lúc vật rời bàn − 0,1 s. Không có pha mang →
    không chấm.
  * Thời gian DITTO: robot đi HOME → lùi → tiến → khép → dừng → MANG → mở → rút (scripts/run_robot.py). Bước mang thứ i
    bám khung demo 30 Hz f_a + 2(i + 1) (f_a = t_start DITTO hoặc t_g PALM), tới t_stop của DITTO. Vậy khung demo f ↔ bước
    robot s_carry0 + (f − f_a)/2 − 1. Cửa sổ giữ = [t_c, bước ứng với hết pha mang người 2·g1), cắt ở cuối pha mang của
    robot (trước khi mở). Robot mang không phủ hết pha mang người (DITTO dừng sớm, hoặc f_a muộn) → ghi `carry_cover`
    (tỉ lệ pha mang người robot đã thực hiện); nếu không phủ chút nào → cửa sổ = cả pha mang của robot, cờ
    `carry_no_overlap`.
  * Vùng chạm của người (để đo D_h): điểm mặt vật (4000 điểm lấy đều trên lưới vật, hệ vật) cách lưới tay GT ≤ 5 mm ở
    các khung đang cầm (trong pha mang GT, vật cao ≥ 1,5 cm). Khung tay GT không chạm (tay tổng hợp của arena cách vật vài
    cm) thì lấy các điểm trong (khoảng cách nhỏ nhất + 5 mm), cờ `human_contact_approx`. PALM đo D_h so với nhãn độ quan
    trọng; vật mới không có nhãn đó nên dùng toàn bộ vùng chạm (như dd_palm_ws).
  * Kẹp (gripped) ở bước k: lệnh khép liên tục ≥ 6 bước (0,4 s), hai ngón không khép hết (< 0,75 rad) và không bị chặn
    (> 0,05 rad), ≥ 5 điểm của vật trong vùng hai má (hệ TCP: |x| ≤ 16 mm, z ∈ [−29, +19] mm quanh mặt pad 22 × 38 mm,
    |y| ≤ 45 mm). t_c = bước đầu của đoạn kẹp liên tục bắt đầu không muộn hơn đầu pha mang của robot + 1 s và phủ cửa sổ
    giữ nhiều nhất (kẹp đúng lúc: trước khi mang vật).
  * Trượt (như sim_replay): lệch tư thế vật so với gripper (hệ TCP) tại khối tâm, so với lúc t_c (mm / độ); max trên cửa
    sổ giữ. Rơi: trượt > 60 mm.
  * Hold = kẹp đúng lúc, vật nhấc ≥ 1 cm, trượt ≤ 20 mm và ≤ 15° suốt cửa sổ giữ.
  * D_h = khoảng cách trung bình từ điểm chạm của hai má lên vật (lúc t_c) tới vùng chạm của người (mm).
    Task = Hold và D_h ≤ 20 mm (quét thêm 10 / 30 mm).
  * Tầng (như report_stages, tích luỹ): có tư thế → kẹp → nhấc → Hold. Có tư thế = lần chạy có tư thế gắp và quỹ đạo DITTO
    để thực thi (ditto: Contact-GraspNet ra grasp khả thi; ditto_palm: PALM found và DITTO ra quỹ đạo). Lần không mô phỏng
    (bước DITTO hỏng, PALM không có tư thế `palm_no_pose`, gripper nổ) → mọi tầng = 0 (quy tắc PALM: tính hỏng).
  * Thêm: vật bị đẩy trước khi kẹp (mm), lệch quỹ đạo vật so với demo ở khung tương ứng trong cửa sổ giữ (mm, tham khảo như
    gt_mm của sim_replay), d_TCP–vùng chạm người lúc khép, độ trôi điểm giữa hai má (gripper mimic: ≈ 0).

  source env.sh; python3 scripts/eval_grasp.py [--env hocap] [--tasks t1 t2 ...] [--refresh]   (cần pxr, trimesh)
Ra: results/<env>/<task>/<mode>/run<k>/grasp_eval.json, results/<env>/<task>/human_contact_gt.npz (bộ nhớ đệm)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
from dittopalm import envs as E  # noqa: E402

MODES = ("ditto", "ditto_palm")
PHASES = ["transit", "approach", "close", "pause", "carry", "release", "retreat"]   # scripts/run_robot.py
TOL = dict(slip_mm=20.0, slip_deg=15.0, drop_mm=60.0, lift_m=0.01, task_mm=20.0)   # tws/sim_replay.TOL, report.py
THR = (10.0, 20.0, 30.0)                                                            # report_stages.THR
LIFT_MIN, PRE_S, MAX_S, MIN_S, DOWN_M = 0.03, 0.1, 8.0, 1.0, 0.02                   # tws/replay_select (như 5_palm.py)
HZ = 15
CONTACT_M = 0.005
HOLD_FR_M = 0.015                       # perc_source: khung đang cầm khi vật nhấc ≥ 1,5 cm
N_SURF = 4000
CLOSE_SETTLE = 6                        # bước 15 Hz
Q_FULL, Q_BLOCK = 0.75, 0.05            # rad finger_joint (0 mở 8,5 cm, 0,8 khép hết)
PAD = dict(x=0.011 + 0.005, z0=-0.005 - 0.019 - 0.005, z1=-0.005 + 0.019 + 0.005, y=0.045)   # 2F-85 pad 22 × 38 mm
PAD_FACE = 0.003
GRACE = HZ                              # 1 s
KN_Y, KN_Z = 0.0372, 0.0434             # 2F-85: trục finger_joint -> khớp inner finger (y, z) m


def jaw_mid(qL, qR):
    """Dời điểm giữa hai má so với lúc mở hết (hệ TCP, m). Gripper mimic: hai ngón cùng góc -> ≈ 0 (kiểm mimic)."""
    def dy(q):
        return -KN_Y * (np.cos(q) - 1) + KN_Z * np.sin(q)

    def dz(q):
        return KN_Y * np.sin(q) + KN_Z * (np.cos(q) - 1)
    y, z = (dy(qL) - dy(qR)) / 2, (dz(qL) + dz(qR)) / 2
    return np.stack([np.zeros_like(y), y, z], -1)


# ------------------------------------------------------------------ hình học
def T_of(p7):
    """pose 7 (x y z qx qy qz qw; Isaac Lab 3 root_pose_w) -> 4x4."""
    T = np.eye(4)
    T[:3, :3] = Rot.from_quat(p7[3:7]).as_matrix()
    T[:3, 3] = p7[:3]
    return T


def T_of12(v):
    """tcp_actual của run_robot DITTO: (x y z, R 3x3 theo hàng) -> 4x4."""
    T = np.eye(4)
    T[:3, 3] = v[:3]
    T[:3, :3] = np.asarray(v[3:12]).reshape(3, 3)
    return T


def rot_deg(Ra, Rb):
    return float(np.degrees(Rot.from_matrix(Ra.T @ Rb).magnitude()))


def mesh_root(usd):
    """Lưới vật (mọi Mesh dưới defaultPrim) trong hệ gốc của vật như lúc spawn: giữ scale của prim gốc, bỏ vị trí / hướng
    của nó; metersPerUnit chỉ áp khi stage có ghi."""
    import trimesh
    from pxr import Usd, UsdGeom
    st = Usd.Stage.Open(str(usd))
    root = st.GetDefaultPrim() or next(iter(st.GetPseudoRoot().GetChildren()))
    mpu = UsdGeom.GetStageMetersPerUnit(st) if st.HasAuthoredMetadata("metersPerUnit") else 1.0
    xc = UsdGeom.XformCache()
    Mr = np.array(xc.GetLocalToWorldTransform(root)).T
    S = np.linalg.norm(Mr[:3, :3], axis=0)
    Rr = np.eye(4)
    Rr[:3, :3], Rr[:3, 3] = Mr[:3, :3] / S, Mr[:3, 3]
    inv = np.linalg.inv(Rr)
    V, F, nv = [], [], 0
    for p in Usd.PrimRange(root):
        if not p.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(p).ComputePurpose() == "guide":
            continue
        m = UsdGeom.Mesh(p)
        pts = np.array(m.GetPointsAttr().Get() or [], float)
        if not len(pts):
            continue
        T = inv @ np.array(xc.GetLocalToWorldTransform(p)).T
        cnt, idx = np.array(m.GetFaceVertexCountsAttr().Get()), np.array(m.GetFaceVertexIndicesAttr().Get())
        tris, o = [], 0
        for c in cnt:
            f = idx[o:o + c]
            tris += [[f[0], f[k], f[k + 1]] for k in range(1, c - 1)]
            o += c
        V.append((pts @ T[:3, :3].T + T[:3, 3]) * mpu)
        F.append(np.array(tris, int) + nv)
        nv += len(pts)
    if not V:
        raise SystemExit(f"không có Mesh trong {usd}")
    return trimesh.Trimesh(np.vstack(V), np.vstack(F), process=False)


def carry_phase(z, fps):
    """tws/replay_select.scene_stats trên độ cao khối tâm z (n,) -> (g0, g1) hoặc None (như 5_palm.carry_phase)."""
    h = z - z[0]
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
    g0 = max(0, a0 - int(round(PRE_S * fps)))
    return g0, min(seg[1], g0 + int(round(MAX_S * fps)))


# ------------------------------------------------------------------ GT của task (bộ nhớ đệm)
def task_gt(env, task):
    cache = E.results_dir(env, task) / "human_contact_gt.npz"
    meta = json.loads((E.data_dir(env, task) / "meta.json").read_text())
    mi = next(i for i, o in enumerate(meta["objects"]) if o.get("main"))
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return dict(mi=mi, **{k: z[k] for k in z.files})
    import trimesh
    tm = mesh_root(meta["objects"][mi]["usd"])
    P, _ = trimesh.sample.sample_surface_even(tm, N_SURF, seed=0)
    P = np.asarray(P, float)
    com = P.mean(0)                         # khối tâm xấp xỉ (tâm điểm mặt) trong hệ vật
    pdir = E.data_dir(env, task) / "traj_0" / "processed_3d"
    O = np.load(pdir / "demo_obj_pose.npy")[mi].astype(float)       # (N, 4, 4) hệ đế robot, 15 Hz
    zc = np.einsum("nij,j->ni", O[:, :3, :3], com)[:, 2] + O[:, 2, 3]
    cp = carry_phase(zc, HZ)
    hf = pdir / "demo_hand_mesh.npz"
    if not hf.exists():
        hf = pdir / "demo_palm_skin.npz"
    H = np.load(hf)
    Hv = H["vertices"].astype(float)
    vis = H["visible"].astype(bool) if "visible" in H.files else np.ones(len(Hv), bool)
    cnt = np.zeros(len(P), int)
    approx, dmins, nfr = 0, [], 0
    if cp is not None:
        for t in range(cp[0], min(cp[1], len(O), len(Hv))):
            if not vis[t] or zc[t] - zc[0] < HOLD_FR_M:
                continue
            Pw = P @ O[t][:3, :3].T + O[t][:3, 3]
            d = cKDTree(Hv[t]).query(Pw)[0]
            dm = float(d.min())
            dmins.append(dm)
            nfr += 1
            if dm <= CONTACT_M:
                cnt += d <= CONTACT_M
            else:
                approx += 1
                cnt += d <= dm + CONTACT_M
    hc = P[cnt > 0]
    out = dict(P=P, com=com, carry=np.array(cp if cp is not None else (-1, -1)), human=hc, human_count=cnt,
               n_hold_frames=nfr, approx_frames=approx, hand_obj_dmin_mm=np.array(dmins) * 1000, zc=zc,
               O=O, hand_file=np.array(hf.name))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return dict(mi=mi, **out)


# ------------------------------------------------------------------ chấm một lần chạy
def segments(mask):
    segs, k = [], 0
    while k < len(mask):
        if mask[k]:
            e = k
            while e < len(mask) and mask[e]:
                e += 1
            segs.append((k, e))
            k = e
        else:
            k += 1
    return segs


def zero_stages(r):
    r.update(gripped=False, lifted=False, hold=False,
             stages=dict(found=bool(r.get("found_pose")), gripped=False, lifted=False, hold=False))
    for th in THR:
        r[f"region{int(th)}"] = False
        r[f"task{int(th)}"] = False
    r["task_ok"] = False
    return r


def eval_run(env, task, mode, k, G, palm_g):
    d = E.results_dir(env, task) / mode / f"run{k}"
    m = json.loads((d / "metrics.json").read_text())
    cp = tuple(int(x) for x in G["carry"])
    hc = G["human"]
    r = dict(env=env, task=task, mode=mode, run=k, carry_gt=None if cp[0] < 0 else [cp[0], cp[1]],
             human_contact_pts=int(len(hc)), human_contact_approx=bool(int(G["approx_frames"]) > 0),
             palm_no_pose=bool(mode == "ditto_palm" and not (palm_g or {}).get("found")))
    if cp[0] < 0:
        r.update(evaluable=False, why_not="demo không có pha mang (tws/replay_select): vật không được nhấc ≥ 3 cm trong ≥ 1 s")
        return r
    r["evaluable"] = True
    # ---- lần không mô phỏng: bước trước hỏng -> tính hỏng mọi tầng
    if not m.get("simulated") or not (d / "rollout.npz").exists():
        r.update(simulated=False, fail=m.get("fail"), fail_detail=m.get("fail_detail", ""),
                 found_pose=m.get("fail") == "gripper_unstable")
        return zero_stages(r)
    r.update(simulated=True, fail=m.get("fail"), found_pose=True)
    Z = np.load(d / "rollout.npz", allow_pickle=True)
    mi = int(G["mi"])
    tcp, objr, g, qg = Z["tcp_actual"], Z["obj"][:, mi], Z["grip_cmd"] > 0.5, Z["q_grip"][:, :2]
    ph = np.asarray(Z["phase"])
    T = len(g)
    B = np.stack([T_of12(v) for v in tcp])
    O = np.stack([T_of(p) for p in objr])
    P, com = G["P"], G["com"]
    htree = cKDTree(hc) if len(hc) else None
    # ---- thời gian: bước robot <-> khung demo 30 Hz trong pha mang của robot
    car = np.flatnonzero(ph == PHASES.index("carry"))
    f_a, f_stop = float(m["f_anchor"]), float(m["f_stop"])
    h0, h1 = 2.0 * cp[0], 2.0 * cp[1]                  # pha mang người, khung 30 Hz
    if len(car):
        s0, s_end = int(car[0]), int(car[-1]) + 1       # [s0, s_end): bước mang; bước s0 + i bám khung f_a + 2(i + 1)
        frame_of = lambda s: f_a + 2.0 * (s - s0 + 1)   # noqa: E731
        ov = max(0.0, min(f_stop, h1) - max(f_a, h0))
        r["carry_cover"] = float(ov / max(h1 - h0, 1e-9))
        r["carry_no_overlap"] = bool(ov <= 0)
        if ov > 0:
            w1 = s0 + int(np.ceil((min(f_stop, h1) - f_a) / 2.0))
            w1 = int(np.clip(w1, s0 + 1, s_end))
        else:
            w1 = s_end
    else:                                               # không có bước mang (t_g PALM không trước t_stop DITTO)
        s0 = int(np.flatnonzero(ph == PHASES.index("pause"))[-1]) + 1 if (ph == PHASES.index("pause")).any() else T
        w1, frame_of = s0, None
        r.update(carry_cover=0.0, carry_no_overlap=True)
    r.update(robot_carry_steps=[int(s0), int(w1)], f_anchor=f_a, f_stop=f_stop)
    # ---- trạng thái kẹp từng bước
    closed_run = np.zeros(T, int)
    for t in range(T):
        closed_run[t] = (closed_run[t - 1] + 1 if t else 1) if g[t] else 0
    inbox = np.zeros(T, int)
    for t in range(T):
        Mt = np.linalg.inv(B[t]) @ O[t]
        Q = P @ Mt[:3, :3].T + Mt[:3, 3]
        inbox[t] = int(((np.abs(Q[:, 0]) <= PAD["x"]) & (Q[:, 2] >= PAD["z0"]) & (Q[:, 2] <= PAD["z1"])
                        & (np.abs(Q[:, 1]) <= PAD["y"])).sum())
    qmin, qmax = qg.min(1), qg.max(1)
    settled = closed_run >= CLOSE_SETTLE
    gripped = settled & (qmin < Q_FULL) & (qmax > Q_BLOCK) & (inbox >= 5)
    segs = [s for s in segments(gripped) if s[0] <= s0 + GRACE]
    seg = max(segs, key=lambda s: (min(s[1], w1) - max(s[0], s0), -s[0])) if segs else None
    onsets = [t for t in range(T) if settled[t] and closed_run[t] == CLOSE_SETTLE]
    if seg is None:
        if onsets:
            tc = onsets[0]
            r["close_step"] = tc
            r["close_state"] = ("khép hết hành trình (khép hụt)" if qmin[tc] >= Q_FULL else
                                "hai má bị chặn" if qmax[tc] <= Q_BLOCK else
                                "không có vật giữa hai má" if inbox[tc] < 5 else "kẹp muộn (sau khi bắt đầu mang + 1 s)")
            if htree is not None:
                Mi = np.linalg.inv(O[tc]) @ B[tc]
                r["d_tcp_human_mm"] = float(htree.query(Mi[:3, 3])[0] * 1000)
        late = [s for s in segments(gripped) if s[0] > s0 + GRACE]
        if late:
            r["late_grip_step"] = int(late[0][0])
    tc = None if seg is None else int(seg[0])
    r.update(t_c=tc, gripped=tc is not None)
    if tc is not None:
        Mt = np.linalg.inv(B[tc]) @ O[tc]
        Q = P @ Mt[:3, :3].T + Mt[:3, 3]
        box = (np.abs(Q[:, 0]) <= PAD["x"]) & (Q[:, 2] >= PAD["z0"]) & (Q[:, 2] <= PAD["z1"]) & (np.abs(Q[:, 1]) <= PAD["y"])
        yb = Q[box, 1]
        pads = P[box][(yb >= yb.max() - PAD_FACE) | (yb <= yb.min() + PAD_FACE)]
        r["pad_pts"] = int(len(pads))
        r["width_obj_mm"] = float((yb.max() - yb.min()) * 1000)
        r["q_finger"] = [round(float(x), 3) for x in qg[tc]]
        if htree is not None:
            r["D_h_mm"] = float(htree.query(pads)[0].mean() * 1000)
            r["d_tcp_human_mm"] = float(htree.query((np.linalg.inv(O[tc]) @ B[tc])[:3, 3])[0] * 1000)
        r["push_mm"] = float(np.linalg.norm((O[tc][:3, :3] @ com + O[tc][:3, 3]) - (O[0][:3, :3] @ com + O[0][:3, 3])) * 1000)
        Rrel = np.linalg.inv(B[tc]) @ O[tc]
        a, b = tc, max(w1, tc + 1)
        sm, sd, drop_t = 0.0, 0.0, None
        for t in range(a, b):
            X = B[t] @ Rrel
            e = float(np.linalg.norm((X[:3, :3] @ com + X[:3, 3]) - (O[t][:3, :3] @ com + O[t][:3, 3])) * 1000)
            sm, sd = max(sm, e), max(sd, rot_deg(X[:3, :3], O[t][:3, :3]))
            if drop_t is None and e > TOL["drop_mm"]:
                drop_t = t
        zc = np.array([(O[t][:3, :3] @ com + O[t][:3, 3])[2] for t in range(T)])
        lift = float(zc[a:b].max() - zc[tc])
        r.update(hold_window=[int(a), int(b)], slip_mm=sm, slip_deg=sd, drop_step=drop_t, lift_cm=lift * 100,
                 lifted=lift > TOL["lift_m"])
        r["hold"] = bool(r["lifted"] and sm <= TOL["slip_mm"] and sd <= TOL["slip_deg"])
        r["jaw_drift_mm"] = float(np.linalg.norm(jaw_mid(*qg[a:b].T) - jaw_mid(*qg[tc]), axis=1).max() * 1000)
        Og = G["O"]                                        # lệch quỹ đạo vật so với demo ở khung tương ứng (tham khảo)
        if frame_of is not None:
            e = []
            for t in range(max(a, s0), b):
                i15 = int(round(frame_of(t) / 2.0))
                if 0 <= i15 < len(Og):
                    e.append(np.linalg.norm((O[t][:3, :3] @ com + O[t][:3, 3]) - (Og[i15][:3, :3] @ com + Og[i15][:3, 3])) * 1000)
            if e:
                r["obj_follow_mm"] = dict(mean=float(np.mean(e)), max=float(np.max(e)))
    else:
        r.update(lifted=False, hold=False)
    dh = r.get("D_h_mm", np.inf)
    r["stages"] = dict(found=True, gripped=bool(r["gripped"]), lifted=bool(r["gripped"] and r["lifted"]), hold=bool(r["hold"]))
    for th in THR:
        r[f"region{int(th)}"] = bool(r["gripped"] and dh <= th)
        r[f"task{int(th)}"] = bool(r["hold"] and dh <= th)
    r["task_ok"] = r["task20"]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", nargs="*", default=list(E.ENVS))
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--refresh", action="store_true", help="tính lại vùng chạm người (xoá human_contact_gt.npz)")
    a = ap.parse_args()
    for env in a.env:
        rdir = E.results_dir(env)
        if not rdir.exists():
            continue
        tasks = a.tasks or sorted(p.name for p in rdir.glob("*") if p.is_dir() and p.name != "logs")
        for task in tasks:
            if not (rdir / task).is_dir():
                continue
            if a.refresh:
                (rdir / task / "human_contact_gt.npz").unlink(missing_ok=True)
            G = task_gt(env, task)
            pj = E.WS / "work" / env / task / "palm_grasp.json"
            palm_g = json.loads(pj.read_text()) if pj.exists() else None
            line = []
            for mode in MODES:
                for rd in sorted((rdir / task / mode).glob("run*")):
                    if not (rd / "metrics.json").exists():
                        continue
                    k = int(rd.name[3:])
                    r = eval_run(env, task, mode, k, G, palm_g)
                    (rd / "grasp_eval.json").write_text(json.dumps(r, indent=1, default=float, ensure_ascii=False))
                    st = r.get("stages", {})
                    line.append(f"{mode}{k}:{''.join('1' if st.get(x) else '0' for x in ('found', 'gripped', 'lifted', 'hold'))}"
                                + (f"/Dh{r['D_h_mm']:.0f}" if "D_h_mm" in r else ""))
            print(f"{env}/{task}: carry {G['carry'].tolist()}, vùng chạm người {len(G['human'])} điểm"
                  f"{' (xấp xỉ)' if int(G['approx_frames']) else ''} | " + " ".join(line), flush=True)


if __name__ == "__main__":
    main()
