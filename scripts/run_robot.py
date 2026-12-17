"""Chạy 1 lần trên UR5e + Robotiq 2F-85 trong Isaac Lab có vật lý: DITTO (ditto) hoặc DITTO + PALM gốc (ditto_palm).

  * Cảnh giống hệt cảnh demo (src/dittopalm/scene.py). Camera D435 ngoài của DITTO đặt đúng live/cam.json (bước 2).
  * Quỹ đạo vật: DITTO đã warp sang cảnh robot (bước 3, warp_run<k>.npz, 11 khung mốc t_start..t_stop, frame đế robot).
  * Tư thế gắp T_g và khung neo f_a:
      ditto      : Contact-GraspNet + lọc IK + gần tay demo nhất (bước 4), f_a = t_start của DITTO
      ditto_palm : PALM gốc T_g (frame đế robot, ứng với pose vật ở khung t_g của demo), áp T_warp như DITTO:
                   T_g_live = T_warp · T_g; f_a = t_g của PALM. found = 0 -> fail = palm_no_pose,
                   KHÔNG dùng grasp của DITTO thay.
  * Thực thi (bài báo: lập kế hoạch gắp và quỹ đạo riêng, dừng giữa chừng để khép gripper và xác nhận; Franka + MoveIt ->
    ở đây UR5e + IK numpy): HOME -> (2 s, nội suy khớp) tư thế lùi PRE_D theo hướng tiếp cận -> tiến thẳng 0,6 s -> khép
    0,5 s -> dừng 0,5 s -> mang: T_ee(f) = T_obj(f) T_obj(f_a)^-1 T_g, f từ f_a tới t_stop (30 Hz, mỗi bước điều khiển
    15 Hz = 2 khung; T_obj nội suy giữa các khung mốc) -> mở 0,6 s -> rút lên 10 cm theo hướng tiếp cận 1 s.
    2F-85 đối xứng: T_g hay T_g·Rz(π) tuỳ cái gần TCP ở HOME hơn (như dd_palm_ws).
  * Bước trước hỏng (Hands23 / RANSAC / Contact-GraspNet / PALM không có tư thế) -> không có gì để chạy: ghi metrics.json
    với fail, không mô phỏng.
  * Runner KHÔNG chấm thành công / thất bại của task: chỉ ghi quỹ đạo, số đo vật (lệch cuối, độ nhấc) và
    rollout.npz; điểm là chỉ số cầm nắm của PALM (scripts/eval_grasp.py).
  * MỌI lần chạy đều có video.mp4: lần không mô phỏng -> video ảnh tĩnh ghi rõ lý do
    (dittopalm.fail_video.status_video); gripper nổ giữa chừng -> các khung đã quay + băng chữ đỏ; lỗi bất ngờ -> metrics
    fail = crash + video ảnh tĩnh.
  source ~/ditto_palm_ws/env.sh
  python scripts/run_robot.py --env hocap --task <task> --mode ditto|ditto_palm --run 1
Ra: results/<env>/<task>/<mode>/run<k>/{video.mp4, metrics.json, rollout.npz (chỉ lần mô phỏng xong)}"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--env", required=True, choices=["arena", "hocap", "hot3d"])
ap.add_argument("--task", required=True)
ap.add_argument("--mode", required=True, choices=["ditto", "ditto_palm"])
ap.add_argument("--run", type=int, default=1)
ap.add_argument("--no_video", action="store_true")
ap.add_argument("--grip_effort", type=float, default=None, help="N·m finger_joint; mặc định dittopalm.robot.GRIP_EFFORT")
ap.add_argument("--grip_armature", type=float, default=None, help="kg·m² khớp ngón; mặc định dittopalm.robot.GRIP_ARMATURE")
pre_args, _ = ap.parse_known_args()

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np  # noqa: E402
from dittopalm import envs as E  # noqa: E402

CTRL_HZ = 15
out = E.results_dir(pre_args.env, pre_args.task) / pre_args.mode / f"run{pre_args.run}"
out.mkdir(parents=True, exist_ok=True)
dd = E.ditto_dir(pre_args.env, pre_args.task)
wdir = E.work_dir(pre_args.env, pre_args.task)
base = dict(env=pre_args.env, task=pre_args.task, mode=pre_args.mode, run=pre_args.run)


def jload(p):
    return json.loads(p.read_text()) if p.exists() else None


def fail_early(fail, detail, crash_frames=None, **kw):
    """Lần không mô phỏng xong: ghi metrics.json (simulated = False -> eval_grasp tính 0 mọi tầng) và VẪN ra video.mp4."""
    res = dict(base, fail=fail, fail_detail=detail, simulated=False, objects=[], **kw)
    (out / "metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"[run] KẾT QUẢ {pre_args.env}/{pre_args.task} [{pre_args.mode} run{pre_args.run}]: không mô phỏng xong (fail={fail}: {detail})",
          flush=True)
    if not pre_args.no_video:
        from dittopalm import fail_video as FV
        v = None
        if crash_frames is not None and Path(crash_frames).exists():
            v = FV.crash_video(crash_frames, out, f"{fail}: {detail}")
        if v is None:
            v = FV.status_video(out, pre_args.env, pre_args.task, pre_args.mode, pre_args.run, fail, detail)
        print("[run] video ->", v, flush=True)
    os._exit(0)


# ------------------------------------------------------------------ đầu vào (trước khi bật Isaac)
st1 = jload(dd / "demo_status.json") or {"ok": False, "fail": "chua_chay_buoc_1"}
palm_g = jload(wdir / "palm_grasp.json") if pre_args.mode == "ditto_palm" else None
if pre_args.mode == "ditto_palm":
    if palm_g is None:
        fail_early("palm_missing", "thiếu work/<env>/<task>/palm_grasp.json (scripts/5_palm.py)")
    if not palm_g.get("found"):
        fail_early("palm_no_pose", f"PALM không ra tư thế kẹp ({palm_g.get('fail')})", palm_fail=palm_g.get("fail"))
if not st1.get("ok"):
    fail_early(f"ditto_{st1.get('fail')}", st1.get("error", ""), stage="1_ditto_demo")
ws = (jload(dd / "warp_status.json") or {}).get(f"run{pre_args.run}", {"ok": False, "fail": "chua_chay_buoc_3"})
if not ws.get("ok"):
    fail_early(f"ditto_{ws.get('fail')}", ws.get("error", ""), stage="3_ditto_warp")
Wp = np.load(dd / f"warp_run{pre_args.run}.npz")
F = np.asarray(Wp["frames"], float)
Tobj = np.asarray(Wp["traj_robot"])
if pre_args.mode == "ditto":
    gj = jload(dd / f"grasp_ditto_run{pre_args.run}.json") or {"ok": False, "fail": "chua_chay_buoc_4"}
    if not gj.get("ok"):
        fail_early(f"ditto_{gj.get('fail')}", gj.get("error", ""), stage="4_cgn_grasp")
    Tg = np.array(gj["T_g"]); f_a = float(F[0]); width = gj.get("width_m")
else:
    Tg = np.asarray(Wp["T_warp_robot"]) @ np.array(palm_g["T_g"]); f_a = float(palm_g["t_g"]); width = palm_g.get("width_m")

# ------------------------------------------------------------------ Isaac
from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.enable_cameras = True
args.headless = True
app = AppLauncher(args).app


def _die(*exc):
    import traceback
    traceback.print_exception(*exc); sys.stdout.flush(); sys.stderr.flush()
    try:                                    # lỗi bất ngờ: vẫn ghi metrics (fail = crash) và video để không thiếu kết quả
        tail = "".join(traceback.format_exception(*exc)).strip().splitlines()[-1][:300]
        (out / "metrics.json").write_text(json.dumps(dict(base, fail="crash", fail_detail=tail, simulated=False, objects=[]),
                                                     indent=1, ensure_ascii=False))
        if not pre_args.no_video:
            from dittopalm import fail_video as FV
            fd = out / "frames"
            if not (fd.exists() and FV.crash_video(fd, out, f"crash: {tail}")):
                FV.status_video(out, pre_args.env, pre_args.task, pre_args.mode, pre_args.run, "crash", tail)
    except Exception:
        traceback.print_exc()
    sys.stdout.flush(); sys.stderr.flush(); os._exit(1)


sys.excepthook = _die
from PIL import Image, ImageDraw  # noqa: E402

from dittopalm import scene as SC  # noqa: E402

U = SC.U
SUB = int(round(1 / (CTRL_HZ * SC.PHYS_DT)))
GK = {k: v for k, v in dict(grip_effort=args.grip_effort, grip_armature=args.grip_armature).items() if v is not None}
S = SC.Scene(args.env, args.task, **GK)   # 2F-85 liên động (mimic), cấu hình ở dittopalm.robot
meta = S.meta
cam = json.loads((dd / "live" / "cam.json").read_text())
DEMO_K, DEMO_T = st1["cam_K"], np.array(st1["cam_T_robot_cam"], float)   # camera demo DITTO (ditto_cam), ghi ở bước 1
if not args.no_video:
    S.add_camera("live", cam["K"], cam["W"], cam["H"])
    S.add_camera("demo", DEMO_K, cam["W"], cam["H"])
S.reset()
if not SC.ROBOT.gripper_ok(S.grip_q()):
    fail_early("gripper_unstable", f"khớp ngón 2F-85 mất ổn định sau reset: {np.round(S.grip_q(), 2).tolist()}", stage="sim",
               gripper=S.grip_cfg)
if not args.no_video:
    S.set_camera_pose("live", np.array(cam["T_robot_cam"]))
    S.set_camera_pose("demo", DEMO_T)
np.random.seed(args.run)

# ------------------------------------------------------------------ kế hoạch
RZ_PI = np.diag([-1.0, -1.0, 1.0, 1.0])
T_home = S.tcp()
a0, a1 = E.rot_deg(T_home[:3, :3], Tg[:3, :3]), E.rot_deg(T_home[:3, :3], (Tg @ RZ_PI)[:3, :3])
flip = bool(a1 < a0)
if flip:
    Tg = Tg @ RZ_PI
W_OPEN = 0.085 - 0.02
PTS = np.array([[sx * 0.012, sy * (W_OPEN / 2 + 0.01), sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-0.035, 0.03)]
               + [[sx * 0.045, sy * 0.05, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-0.13, -0.03)])


def low_z(T):
    return float((T[:3, 3] + PTS @ T[:3, :3].T)[:, 2].min())


ez = Tg[:3, 2]
pre_d = next((d for d in (0.08, 0.05, 0.03, 0.0) if low_z(np.r_[np.c_[Tg[:3, :3], Tg[:3, 3] - d * ez], [[0, 0, 0, 1]]]) > -0.002), 0.0)
T_pre = Tg.copy(); T_pre[:3, 3] -= pre_d * ez
f_end = float(F[-1])
T_a_inv = np.linalg.inv(E.pose_at(F, Tobj, f_a))
n_carry = int(np.ceil(max(0.0, f_end - f_a) / 2))
carry = [E.pose_at(F, Tobj, min(f_a + 2 * (i + 1), f_end)) @ T_a_inv @ Tg for i in range(n_carry)]
T_last = carry[-1] if carry else Tg
T_up = T_last.copy(); T_up[:3, 3] -= 0.10 * T_last[:3, 2]
PH = []                                        # (pha, T đích hoặc None, gripper)
n_tr = int(2.0 * CTRL_HZ)
PH += [("transit", None, 0.0)] * n_tr
n_ap = int(round(0.6 * CTRL_HZ))
PH += [("approach", E.interp_T(T_pre, Tg, (i + 1) / n_ap), 0.0) for i in range(n_ap)]
PH += [("close", Tg, 1.0)] * int(round(0.5 * CTRL_HZ))
PH += [("pause", Tg, 1.0)] * int(round(0.5 * CTRL_HZ))
PH += [("carry", T, 1.0) for T in carry]
PH += [("release", T_last, 0.0)] * int(round(0.6 * CTRL_HZ))
n_up = int(1.0 * CTRL_HZ)
PH += [("retreat", E.interp_T(T_last, T_up, (i + 1) / n_up), 0.0) for i in range(n_up)]
q_pre, info = U.choose_branch([T_pre, Tg] + carry)
q_pre = S.robot_q() + ((q_pre - S.robot_q() + np.pi) % (2 * np.pi) - np.pi)   # cùng tư thế, gần HOME nhất (không quay 2π)
pre_err = U.pose_error(T_pre, U.fk(q_pre))
print(f"[run] {args.env}/{args.task} {args.mode} run{args.run}: f_a = khung {f_a:.0f}, t_stop = {f_end:.0f} -> mang {n_carry} bước; "
      f"T_g {'·Rz(π)' if flip else ''} TCP {np.round(Tg[:3, 3], 3)}, lùi {pre_d * 100:.0f} cm; IK tư thế lùi lệch "
      f"{np.linalg.norm(pre_err[:3]) * 100:.1f} cm ({info['n_branches']} nhánh)", flush=True)

# ------------------------------------------------------------------ chạy
fdir = out / "frames"; fdir.mkdir(exist_ok=True)
for f in fdir.iterdir(): f.unlink()


def label(img, text):
    im = Image.fromarray(img); ImageDraw.Draw(im).text((8, 6), text, fill=(255, 255, 0), font=E.font()); return np.asarray(im)


def tile(img, w=480, h=360):
    return np.asarray(Image.fromarray(img).resize((w, h)))


log = dict(tcp_target=[], tcp_actual=[], grip_cmd=[], obj=[], q=[], q_grip=[], phase=[])
PHASES = ["transit", "approach", "close", "pause", "carry", "release", "retreat"]
q_home = S.robot_q()
q_cmd = q_home.copy()
grip_now = 0.0
rec = {}
t_wall = time.time()
for t, (ph, T_tgt, grip_cmd) in enumerate(PH):
    q_prev = q_cmd.copy()
    if ph == "transit":
        s = (t + 1) / n_tr; s = 0.5 - 0.5 * np.cos(np.pi * s)
        q_cmd = q_home + s * (q_pre - q_home)
        T_tgt = U.fk(q_cmd)
    else:
        q = S.robot_q()
        for _ in range(4):
            q, _ = U.ik_step(q, T_tgt, max_step=0.15)
        dq = q - q_prev; m = np.abs(dq).max() / 0.2
        q_cmd = q_prev + (dq / m if m > 1 else dq)
    for s_ in range(SUB):
        rate = SC.PHYS_DT / (0.3 if grip_cmd > grip_now else 0.6)
        grip_now += float(np.clip(grip_cmd - grip_now, -rate, rate))
        S.set_targets(q_prev + (s_ + 1) / SUB * (q_cmd - q_prev), grip_now)
        S.robot.write_data_to_sim(); S.sim.step(render=(s_ == SUB - 1)); S.robot.update(SC.PHYS_DT)
        for _, ro in S.objs: ro.update(SC.PHYS_DT)
    Ta = S.tcp()
    if ph == "approach" and PH[t + 1][0] == "close":
        rec["reach_err_cm"] = float(np.linalg.norm(Ta[:3, 3] - Tg[:3, 3]) * 100); rec["reach_err_deg"] = E.rot_deg(Ta[:3, :3], Tg[:3, :3])
    if ph == "transit" and t == n_tr - 1:
        rec["pre_err_cm"] = float(np.linalg.norm(Ta[:3, 3] - T_pre[:3, 3]) * 100)
    log["tcp_target"].append(np.r_[T_tgt[:3, 3], T_tgt[:3, :3].reshape(-1)]); log["tcp_actual"].append(np.r_[Ta[:3, 3], Ta[:3, :3].reshape(-1)])
    log["grip_cmd"].append(grip_cmd); log["obj"].append(S.obj_poses()); log["q"].append(S.robot_q()); log["q_grip"].append(S.grip_q())
    log["phase"].append(PHASES.index(ph))
    if not SC.ROBOT.gripper_ok(log["q_grip"][-1]):
        fail_early("gripper_unstable", f"khớp ngón 2F-85 mất ổn định ở bước {t} ({ph}): {np.round(log['q_grip'][-1], 2).tolist()}",
                   crash_frames=fdir, stage="sim", gripper=S.grip_cfg)
    if not args.no_video:
        txt = f"{args.mode} run{args.run} | t={t / CTRL_HZ:5.2f}s | {ph} | grip={'CLOSE' if grip_cmd > 0.5 else 'open'}"
        views = [label(tile(S.grab("live")), "D435 ngoai (camera DITTO live)"), label(tile(S.grab("demo")), f"{st1['cam']} (camera demo DITTO)")]
        info_img = label(np.zeros_like(views[0]), f"{args.task}\n{meta.get('prompt', '')}\n{txt}")
        Image.fromarray(np.concatenate(views + [info_img], 1)).save(fdir / f"{t:05d}.png")
    if t % 30 == 0:
        print(f"  t={t:4d}/{len(PH)} [{ph}] tcp err {np.linalg.norm(Ta[:3, 3] - T_tgt[:3, 3]) * 100:5.1f} cm grip {grip_cmd:.0f}", flush=True)
for _ in range(CTRL_HZ):
    S.physics(SUB, render_last=False)
final = S.obj_poses()

# ------------------------------------------------------------------ đánh giá (như dd_palm_ws/scripts/run_robot.py)
res = dict(base, simulated=True, n_steps=len(PH), wall_s=round(time.time() - t_wall, 1), f_anchor=f_a, f_stop=f_end, n_carry=n_carry,
           grasp=dict(source="contact_graspnet" if args.mode == "ditto" else "palm", flip_Rz_pi=flip, pre_d_m=pre_d, width_m=width,
                      T_g=Tg.tolist(), ik_pre_err_cm=float(np.linalg.norm(pre_err[:3]) * 100), **rec),
           live_cam=dict(az_deg=cam["az_deg"], pitch_deg=cam["pitch_deg"]), demo_cam=st1["cam"], gripper=S.grip_cfg)
tt = np.array(log["tcp_target"]); ta = np.array(log["tcp_actual"])
res["tcp_track_err_cm"] = dict(mean=float(np.linalg.norm(ta[:, :3] - tt[:, :3], axis=1).mean() * 100),
                               p90=float(np.percentile(np.linalg.norm(ta[:, :3] - tt[:, :3], axis=1), 90) * 100))
O = np.array(log["obj"])
start_poses = S.start_poses


def soft_cap(z, cap, knee=0.75):
    k = knee * cap; z = np.array(z, float); m = z > k
    z[m] = k + (cap - k) * np.tanh((z[m] - k) / (cap - k))
    return z


res["objects"] = []
for i, (o, _) in enumerate(S.objs):
    gt_traj = np.array(o.get("pos_traj_demo_15hz", o.get("pos_traj_15hz"))); gt_traj[:, 2] = soft_cap(gt_traj[:, 2], meta.get("z_cap", 0.55))
    p0 = start_poses[i, :3]; pe = final[i, :3]
    gt_lift = float(gt_traj[:, 2].max() - gt_traj[0, 2]); sim_lift = float(O[:, i, 2].max() - p0[2])
    gt_move = float(np.linalg.norm(gt_traj[-1] - gt_traj[0]))
    r = dict(name=o["name"], uid=o["uid"], main=o["main"], end_err_cm=float(np.linalg.norm(pe - gt_traj[-1]) * 100),
             gt_move_cm=gt_move * 100, sim_move_cm=float(np.linalg.norm(pe - p0)) * 100, gt_lift_cm=gt_lift * 100,
             sim_lift_cm=sim_lift * 100, fell_off_table=bool(pe[2] < -0.05))
    res["objects"].append(r)
(out / "metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
np.savez_compressed(out / "rollout.npz", **{k: np.array(v) for k, v in log.items()}, frames_ditto=F, traj_obj=Tobj, T_g=Tg, phases=np.array(PHASES))
main = [r for r in res["objects"] if r.get("main")]
print(f"[run] KẾT QUẢ {args.env}/{args.task} [{args.mode} run{args.run}]: mô phỏng xong  bám TCP {res['tcp_track_err_cm']['mean']:.1f} cm"
      + (f"  | {main[0]['name']}: lệch cuối {main[0]['end_err_cm']:.1f} cm, nâng {main[0]['sim_lift_cm']:.1f}/{main[0]['gt_lift_cm']:.1f} cm"
         if main else ""), flush=True)
if not args.no_video:
    from dittopalm import fail_video as FV
    FV.encode(fdir, out / "video.mp4", CTRL_HZ)
    for f in fdir.iterdir(): f.unlink()
    fdir.rmdir()
    print("[run] video ->", out / "video.mp4", flush=True)
os._exit(0)
