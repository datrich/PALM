"""Tổng hợp kết quả theo CÁC CHỈ SỐ CẦM NẮM kiểu PALM (luận văn mục 5.1, 5.6; ~/palm_reproduce/palm/grasp/report.py,
report_stages.py): so DD với DD + PALM ở các tầng có tư thế → kẹp → nhấc → giữ suốt pha mang (Hold), Task (Hold và D_h ≤
20 mm), D_h, trượt, ... Không so thành công / thất bại của task nữa (người dùng 15/12/2026).
Đọc results/<env>/<task>/<mode>/run<k>/grasp_eval.json (scripts/eval_grasp.py chạy trước).
  python3 scripts/summary.py   -> results/<env>/summary.md, results/TONG_HOP.md"""
import json
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
from ddpalm import envs as E  # noqa: E402

MODES = [("dd", "DD"), ("dd_palm", "DD + PALM")]
N_BOOT = 2000


def runs(env, task, mode, name="metrics.json"):
    return [json.loads(p.read_text()) for p in sorted((E.results_dir(env, task) / mode).glob(f"run*/{name}"))]


def evals(env, task, mode):
    return [r for r in runs(env, task, mode, "grasp_eval.json") if r.get("evaluable")]


PALM_FAIL = {
    "khong_pose_vat": "FoundationPose không ra pose vật ở khung nào",
    "cloud_rong": "cloud vật dựng từ depth < 100 điểm",
    "khong_pha_mang": "chuyển động vật nhận thức không có pha mang (định nghĩa tws/replay_select: khối tâm cao ≥ 2 cm, "
                      "đỉnh ≥ 3 cm, kéo dài ≥ 1 s)",
    "khong_tu_the": "select (2F-85, C1) không tìm được tư thế kẹp hợp lệ trên cloud",
    "khong_co_tay": "fit_mano không ra tay ở khung nào",
}


def init_hint(env, task):
    """Điểm kẹp mục tiêu của eef_pose[0] (eef = panda_link8, điểm kẹp = eef + 0,1558 m theo z, như run_robot.py): độ cao
    trên mặt bàn và góc trục tiếp cận so với phương ngang."""
    import numpy as np
    from scipy.spatial.transform import Rotation as Rot
    try:
        e = np.load(E.WS / "work" / env / task / "dd/traj_0/processed_3d/eef_pose.npy")[0]
        Rm = Rot.from_quat(e[3:7]).as_matrix()
        p = e[:3] + Rm[:, 2] * 0.1558
        el = np.degrees(np.arcsin(np.clip(-Rm[2, 2], -1, 1)))
        h = f": điểm kẹp mục tiêu cao {p[2] * 100:.1f} cm trên mặt bàn, trục tiếp cận chúc xuống {el:.0f}° so với phương ngang"
        if p[2] < 0.03 and el < 30:
            h += " → thân 2F-85 chạm bàn"
        return h
    except Exception:  # noqa: BLE001
        return ""


def palm_json(env, task):
    pj = E.WS / "work" / env / task / "palm_grasp.json"
    return json.loads(pj.read_text()) if pj.exists() else None


def palm_why(env, task):
    """Lý do PALM không ra tư thế (None nếu có tư thế)."""
    G = palm_json(env, task)
    if G is None:
        return "3_palm.py lỗi, không ra palm_grasp.json (log: work/logs_pipeline/3_<task>.txt, work/<env>/palm_sim/logs/)"
    if G.get("found"):
        return None
    f = G.get("fail", "")
    extra = f"; số khung vật nhấc ≥ 1,5 cm theo nhận thức: {G['n_lift']}" if "n_lift" in G else ""
    if f == "khong_tu_the":
        extra += f"; t_g / t_end = {G.get('t_g')} / {G.get('t_end')}, {G.get('n_centers', '?')} tâm quan trọng, {G.get('n_lift_frames', '?')} khung đang cầm"
    return f"`{f}`: {PALM_FAIL.get(f, f)}{extra}{tid_check(env, task)}{perc_check(env, task)}"


TID_WHY = {"cham + ten": "vật tay chạm đầu tiên, khớp tên", "cham (ten khong khop)": "vật tay chạm đầu tiên, Grounding DINO không khớp tên",
           "ten (khong co cham)": "chỉ theo tên, không phát hiện tay chạm vật nào"}


def tid_check(env, task):
    """Kiểm của module PALM palm.sim.target_id (so mask GT, CHỈ để báo cáo): bản ghi cuối của task trong log 1b."""
    import re
    lg = E.WS / "work" / env / "palm_sim" / "logs" / "1b_target_id.txt"
    d = None
    if lg.exists():
        for line in lg.read_text(errors="replace").splitlines():
            mm = re.search(r'(\{"clip".*\})\s*$', line)
            if mm and f'"clip": "{task}"' in mm.group(1):
                try:
                    d = json.loads(mm.group(1))
                except ValueError:
                    pass
    if d is None:
        return ""
    how = TID_WHY.get(d.get("why"), d.get("why"))
    iou = d.get("iou_med") or 0
    if d.get("correct") and iou > 0.5:
        return f"; target_id chọn đúng vật (IoU mask với GT trung vị {iou}; {how})"
    if d.get("correct"):
        return (f"; target_id chọn đúng vật ở khung đầu (IoU {d.get('iou0_views')} ở {len(d.get('iou0_views') or [])} camera) nhưng "
                f"mask SAM 2 lan theo video bị mất (IoU trung vị {iou}; {how})")
    return f"; target_id chọn **NHẦM** vật (IoU mask với GT {iou}; {how})"


def perc_check(env, task):
    """Kiểm (GT CHỈ để báo cáo): pose vật nhận thức của PALM (FoundationPose) so với chuyển động thật của vật."""
    import numpy as np
    try:
        Ez = np.load(E.WS / "work" / env / "palm_sim" / "eval_obj" / "rig4_recon_pred_s2" / f"{task}.npz")
        F, h = Ez["fused"], np.nan_to_num(Ez["health"], nan=0.0)
        ok = np.isfinite(F).all((1, 2))
        f0 = int(np.flatnonzero(ok)[0])
        dz = (F[ok, 2, 3] - F[f0, 2, 3]) * 100
        meta = json.loads((E.WS / "work" / env / task / "meta.json").read_text())
        mi = next(i for i, o in enumerate(meta["objects"]) if o.get("main"))
        O = np.load(E.data_dir(env, task) / "traj_0" / "processed_3d" / "demo_obj_pose.npy")[mi]
        gz = (O[:, 2, 3] - O[0, 2, 3]) * 100
        return (f" [kiểm so với GT: pose vật hợp lệ {ok.mean():.0%} khung, health ≥ 0,8 ở {(h >= 0.8).mean():.0%}; độ cao gốc vật "
                f"nhận thức {dz.min():.0f}..{dz.max():.0f} cm, thật 0..{gz.max():.0f} cm]")
    except Exception:  # noqa: BLE001
        return ""


def close_err(env, task, k, P):
    """TCP lệch T_g ở bước cuối của pha khép (s_g - 1), từ rollout.npz. (metrics.palm.reach_err_* đo TRƯỚC bước tiếp cận
    cuối nên luôn ~2,3 cm: 1 bước tiếp cận 8 cm / 6 bước + trễ bám.)"""
    import numpy as np
    from scipy.spatial.transform import Rotation as Rot
    try:
        Z = np.load(E.results_dir(env, task) / "dd_palm" / f"run{k}" / "rollout.npz")
        i = P["steps"]["s_g"] - 1
        a, b = Z["tcp_actual"][i], Z["tcp_target"][i]
        ang = np.degrees((Rot.from_quat(a[3:7]) * Rot.from_quat(b[3:7]).inv()).magnitude())
        return f"{np.linalg.norm(a[:3] - b[:3]) * 100:.1f} / {ang:.0f}"
    except Exception:  # noqa: BLE001
        return "?"




# ------------------------------------------------------------------ chỉ số
RATE = [("found", "có tư thế kẹp (DD + PALM) / có lệnh khép trước hết pha mang (DD)"),
        ("gripped", "kẹp được vật (đúng lúc: trước khi người nhấc + 1 s)"),
        ("lifted", "kẹp và nhấc ≥ 1 cm"),
        ("hold", "**Hold**: giữ suốt pha mang của người (trượt ≤ 20 mm và ≤ 15° so với thân gripper)"),
        ("task20", "**Task**: Hold và D_h ≤ 20 mm"),
        ("task10", "Task, ngưỡng D_h 10 mm"), ("task30", "Task, ngưỡng D_h 30 mm"),
        ("region20", "kẹp và D_h ≤ 20 mm (đúng vùng, chưa xét giữ)")]
MED = [("D_h_mm", "hold", "D_h (mm), trung vị các lần Hold (như luận văn)"),
       ("D_h_mm", "gripped", "D_h (mm), trung vị các lần kẹp được"),
       ("slip_mm", "lifted", "trượt lớn nhất (mm), trung vị các lần nhấc"),
       ("slip_deg", "lifted", "trượt xoay lớn nhất (°), trung vị các lần nhấc"),
       ("lift_cm", "gripped", "độ nhấc (cm), trung vị các lần kẹp được"),
       ("push_mm", "gripped", "vật bị đẩy trước khi kẹp (mm), trung vị các lần kẹp được")]


def flag(r, k):
    if k in ("found", "gripped", "lifted", "hold"):
        return float(bool(r["stages"][k]))
    return float(bool(r.get(k)))


def task_means(env, tasks, key):
    """{task: {mode: tỉ lệ trung bình các lần}} cho các task chấm được ở cả hai cách."""
    out = {}
    for t in tasks:
        v = {m: [flag(r, key) for r in evals(env, t, m)] for m, _ in MODES}
        if all(v.values()):
            out[t] = {m: float(np.mean(x)) for m, x in v.items()}
    return out


def boot_diff(d):
    """Hiệu ghép cặp theo task, CI 95 % bootstrap theo task (như tws/sim_report.boot theo cảnh)."""
    d = np.asarray(d, float)
    if len(d) < 2:
        return float(d.mean()) if len(d) else float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(0)
    bs = rng.choice(d, (N_BOOT, len(d))).mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def fmt_d(d, lo, hi):
    if not np.isfinite(d):
        return ""
    if not np.isfinite(lo):
        return f"{d:+.3f}"
    return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]{'*' if lo > 0 or hi < 0 else ''}"


def compare(groups):
    """groups: list (env, tasks). -> các dòng bảng so sánh DD với DD + PALM."""
    L = ["| chỉ số | DD | DD + PALM | Δ = (DD + PALM) − DD [CI 95 %] |", "|---|---|---|---|"]
    for key, name in RATE:
        tm = {}
        for env, tasks in groups:
            tm.update({(env, t): v for t, v in task_means(env, tasks, key).items()})
        if not tm:
            continue
        a = np.array([v["dd"] for v in tm.values()]); b = np.array([v["dd_palm"] for v in tm.values()])
        dl = "(định nghĩa khác nhau giữa hai cách, không so)" if key == "found" else fmt_d(*boot_diff(b - a))
        L.append(f"| {name} | {a.mean():.3f} | {b.mean():.3f} | {dl} |")
    for key, cond, name in MED:
        cells = []
        for m, _ in MODES:
            x = [r[key] for env, tasks in groups for t in tasks for r in evals(env, t, m)
                 if r["stages"].get(cond, r.get(cond)) and r.get(key) is not None]
            cells.append(f"{np.median(x):.1f} (n {len(x)})" if x else "– (n 0)")
        L.append(f"| {name} | {cells[0]} | {cells[1]} | |")
    return L


def n_eval(groups):
    nt = sum(len(task_means(env, tasks, "hold")) for env, tasks in groups)
    nr = {m: sum(len(evals(env, t, m)) for env, tasks in groups for t in tasks) for m, _ in MODES}
    return nt, nr


# ------------------------------------------------------------------ vì sao không giữ được vật (theo tầng)
def why_not_held(env, task, mode, r, m):
    if r is None:
        return "lần chạy không xong hoặc chưa chấm (không có grasp_eval.json)"
    if not r.get("evaluable"):
        return f"không chấm: {r.get('why_not', '')}"
    if r["stages"]["hold"]:
        return ""
    R = []
    if r.get("init_unreachable"):
        R.append(f"[không tới được `eef_pose[0]`: lệch {m['init_err_cm']:.1f} cm / {m['init_err_deg']:.0f}°{init_hint(env, task)}]")
    if r.get("palm_no_pose"):
        return f"PALM không ra tư thế ({palm_why(env, task)}) → tính hỏng mọi tầng (robot chạy DD)"
    P = (m or {}).get("palm") or {}
    if not r["stages"]["found"]:
        R.append("DD không có lệnh khép gripper trước khi hết pha mang của người")
    elif not r["gripped"]:
        if "late_grip_step" in r:
            R.append(f"kẹp được vật nhưng muộn (bước {r['late_grip_step']}, người nhấc ở bước {r['carry_gt'][0]}; cho phép trễ 1 s)")
        cs = r.get("close_state")
        if cs:
            s = f"khép ở bước {r['close_step']}: {cs}"
            if r.get("d_tcp_human_mm") is not None:
                s += f"; TCP cách vùng chạm của người {r['d_tcp_human_mm']:.0f} mm"
            R.append(s)
        if mode == "dd_palm" and "steps" in P:
            det = []
            k = P["steps"]["s_g"] - 1
            try:
                Z = np.load(E.results_dir(env, task) / mode / f"run{r['run']}" / "rollout.npz")
                e_g = float(np.linalg.norm(Z["tcp_actual"][k, :3] - Z["tcp_target"][k, :3]) * 100)
                det.append(f"TCP lệch T_g khi khép xong {e_g:.1f} cm" + (" (robot không tới được T_g)" if e_g > 5 else ""))
            except Exception:  # noqa: BLE001
                pass
            if P.get("gripper_low_z_at_Tg_m", 0) < -0.002:
                det.append(f"tại T_g thân gripper thấp hơn mặt bàn {-P['gripper_low_z_at_Tg_m'] * 100:.1f} cm")
            if P.get("width_m", 0) >= 0.08:
                det.append(f"độ mở PALM {P['width_m'] * 100:.1f} cm sát hành trình 8,5 cm của 2F-85")
            if det:
                R.append("PALM: " + ", ".join(det))
    elif not r["lifted"]:
        R.append(f"kẹp được (bước {r['t_c']}, D_h {r.get('D_h_mm', float('nan')):.0f} mm) nhưng vật không lên ≥ 1 cm "
                 f"(nhấc {r.get('lift_cm', 0):.1f} cm)" + (f"; tại T_g thân gripper thấp hơn mặt bàn "
                                                          f"{-P['gripper_low_z_at_Tg_m'] * 100:.1f} cm"
                                                          if P.get("gripper_low_z_at_Tg_m", 0) < -0.002 else ""))
    else:
        s = (f"kẹp (bước {r['t_c']}) và nhấc {r['lift_cm']:.0f} cm, nhưng trượt {r['slip_mm']:.0f} mm / {r['slip_deg']:.0f}° "
             f"so với thân gripper (ngưỡng 20 mm / 15°)")
        if r.get("drop_step") is not None:
            s += f", rơi (trượt > 60 mm) ở bước {r['drop_step']}"
        if mode == "dd_palm" and "hold_palm_segment" in r:
            s += ("; trong đoạn mang của PALM thì giữ được, trượt xảy ra sau khi trả lại DD" if r["hold_palm_segment"]
                  else "; trượt ngay trong đoạn mang của PALM")
        R.append(s)
    return "; ".join(R) if R else "không rõ (xem video)"


# ------------------------------------------------------------------ bảng từng môi trường
def cnt(rs, k):
    return f"{int(sum(flag(r, k) for r in rs))}/{len(rs)}"


def med(rs, key, cond=None):
    x = [r[key] for r in rs if r.get(key) is not None and (cond is None or flag(r, cond))]
    return f"{np.median(x):.0f}" if x else "–"


env_tasks = []
overview_env = []
for env in E.ENVS:
    rdir = E.results_dir(env)
    tasks = sorted(p.name for p in rdir.glob("*") if p.is_dir() and p.name != "logs") if rdir.exists() else []
    if not tasks:
        continue
    env_tasks.append((env, tasks))
    L = [f"# Chỉ số cầm nắm môi trường `{env}` (DD và DD + PALM, cách chấm của PALM)", "",
         "Mỗi ô tỉ lệ: số lần / số lần chấm được (3 lần mỗi cách). Tầng tích luỹ: có tư thế / lệnh khép → kẹp → nhấc → Hold; "
         "Task = Hold và D_h ≤ 20 mm. D_h, trượt, nhấc, đẩy: trung vị các lần có số đo (D_h, đẩy: lần kẹp được; trượt: lần "
         "nhấc). Định nghĩa: `scripts/eval_grasp.py`, `README.md` mục 7. Video: `<task>/<cách>/run<k>/video.mp4`.", "",
         "| task | cách | có tư thế / lệnh khép | kẹp | nhấc | Hold | Task | D_h (mm) | trượt (mm / °) | nhấc (cm) | "
         "đẩy trước khi kẹp (mm) | ghi chú |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in tasks:
        for mode, name in MODES:
            all_r = runs(env, t, mode, "grasp_eval.json")
            if not all_r:
                continue
            rs = [r for r in all_r if r.get("evaluable")]
            note = []
            if any(r.get("init_unreachable") for r in all_r):
                note.append("`init_unreachable`")
            if any(r.get("palm_no_pose") for r in all_r):
                note.append("PALM không có tư thế")
            if any(r.get("human_contact_approx") for r in all_r):
                note.append("vùng chạm người xấp xỉ")
            if not rs:
                L.append(f"| {t} | {name} | " + " | ".join([""] * 9) + f" | không chấm: {all_r[0].get('why_not', '')} |")
                continue
            sl = [r for r in rs if r["stages"]["lifted"]]
            slip = f"{np.median([r['slip_mm'] for r in sl]):.0f} / {np.median([r['slip_deg'] for r in sl]):.0f}" if sl else "–"
            L.append(f"| {t} | {name} | {cnt(rs, 'found')} | {cnt(rs, 'gripped')} | {cnt(rs, 'lifted')} | {cnt(rs, 'hold')} | "
                     f"{cnt(rs, 'task20')} | {med(rs, 'D_h_mm', 'gripped')} | {slip} | "
                     f"{med(rs, 'lift_cm', 'gripped')} | {med(rs, 'push_mm', 'gripped')} | "
                     f"{', '.join(note)} |")
    nt, nr = n_eval([(env, tasks)])
    L += ["", f"## So sánh `{env}`: {nt} task chấm được ở cả hai cách ({nr['dd']} lần DD, {nr['dd_palm']} lần DD + PALM)", "",
          "Tỉ lệ: trung bình theo task (mỗi task = trung bình 3 lần); Δ ghép cặp theo task, CI 95 % bootstrap theo task "
          "(* = có ý nghĩa). Trung vị: gộp mọi lần thoả điều kiện.", ""] + compare([(env, tasks)])
    L += ["", "## Tư thế PALM (scripts/3_palm.py)", "",
          "| task | found | t_g / t_end (khung 30 Hz) | t_g GT | độ mở (cm) | pose vật lệch GT (mm / °, trung vị) | lùi PRE_D (cm) | TCP lệch T_g khi khép xong (cm / °), từng lần |",
          "|---|---|---|---|---|---|---|---|"]
    for t in tasks:
        G = palm_json(env, t)
        if G is None:
            continue
        ck = G.get("checks_gt", {})
        if not G.get("found"):
            L.append(f"| {t} | 0 ({G.get('fail', '')}) | {G.get('t_g', '')} / {G.get('t_end', '')} | {ck.get('t_g_gt', '')} | | "
                     f"{ck.get('obj_rel_t_mm_med', '')} / {ck.get('obj_rel_R_deg_med', '')} | | |")
            continue
        rs = [m.get("palm") or {} for m in runs(env, t, "dd_palm")]
        re_ = "; ".join(close_err(env, t, k + 1, r) for k, r in enumerate(rs) if "steps" in r)
        pd_ = next((r["pre_d_m"] * 100 for r in rs if "pre_d_m" in r), None)
        L.append(f"| {t} | 1 | {G['t_g']} / {G['t_end']} | {ck.get('t_g_gt', '')} | {G['width_m'] * 100:.1f} | "
                 f"{ck.get('obj_rel_t_mm_med', '')} / {ck.get('obj_rel_R_deg_med', '')} | {'' if pd_ is None else f'{pd_:.0f}'} | {re_} |")
    (rdir / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L) + "\n")

# ------------------------------------------------------------------ TONG_HOP
O = ["# Tổng hợp: chỉ số cầm nắm của DemoDiffusion gốc (DD) và DemoDiffusion gốc + PALM gốc", "",
     "So sánh theo cách chấm của PALM (luận văn mục 5.1, 5.6; `tws/sim_replay.py`, `palm/grasp/report_stages.py`), không "
     "so thành công / thất bại của task. Định nghĩa đầy đủ: `scripts/eval_grasp.py`, `README.md` mục 7. Bảng từng task: "
     "`results/<env>/summary.md`.", "",
     "- **Pha mang**: pha mang của người trong demo (GT, định nghĩa `tws/replay_select`); robot cùng nhịp thời gian với demo.",
     "- **Kẹp**: gripper khép xong, hai ngón dừng trên vật (không khép hết, không bị chặn), vật nằm giữa hai má; phải "
     "kẹp trước lúc người nhấc vật + 1 s.",
     "- **Hold**: kẹp, nhấc ≥ 1 cm, và vật lệch so với thân gripper ≤ 20 mm, ≤ 15° (tại khối tâm) suốt tới hết pha mang "
     "của người (như `sim_replay`). **Task** = Hold và D_h ≤ 20 mm.",
     "- **D_h**: khoảng cách trung bình từ điểm chạm của hai má lên vật tới vùng tay người chạm vật (lưới tay GT cách vật "
     "≤ 5 mm trong các khung đang cầm). PALM đo so với nhãn độ quan trọng; ở đây so với toàn bộ vùng chạm.",
     "- **Gripper**: 2F-85 dùng khớp mimic của asset như gripper thật (chỉ `finger_joint` có PD, hai ngón luôn cùng góc).",
     "- DD + PALM không ra tư thế (`palm_no_pose`) tính 0 mọi tầng. Các lần `init_unreachable` vẫn chấm theo vật lý.", ""]
nt, nr = n_eval(env_tasks)
O += [f"## Mọi môi trường: {nt} task ({nr['dd']} lần DD, {nr['dd_palm']} lần DD + PALM)", ""] + compare(env_tasks)
for env, tasks in env_tasks:
    nt, nr = n_eval([(env, tasks)])
    O += ["", f"## `{env}`: {nt} task ({nr['dd']} lần DD, {nr['dd_palm']} lần DD + PALM)", ""] + compare([(env, tasks)])
for env, _ in env_tasks:
    note = E.WS / "configs" / f"notes_{env}.md"
    if note.exists():
        O += ["", note.read_text().rstrip()]
nopose, bad = [], []
for env, tasks in env_tasks:
    for t in tasks:
        w = palm_why(env, t)
        if w and (E.results_dir(env, t) / "dd_palm").exists():
            nopose.append(f"| {env} | {t} | {w} |")
        for mode, name in MODES:
            md = E.results_dir(env, t) / mode
            if not md.exists():
                continue
            grp = {}
            for rd in sorted(md.glob("run*")):
                ge, mt = rd / "grasp_eval.json", rd / "metrics.json"
                r = json.loads(ge.read_text()) if ge.exists() else None
                w2 = why_not_held(env, t, mode, r, json.loads(mt.read_text()) if mt.exists() else None)
                if w2:
                    grp.setdefault(w2, []).append(rd.name[3:])
            for w2, kk in grp.items():
                bad.append(f"| {env} | {t} | {name} | {', '.join(kk)} | {w2} |")
O += ["", "## Task PALM không ra tư thế kẹp (`found = 0` → mọi lần DD + PALM tính 0 mọi tầng)", ""]
O += (["| môi trường | task | lý do |", "|---|---|---|"] + nopose) if nopose else ["Không có."]
O += ["", "## Lần chạy không giữ được vật (Hold = 0) và vì sao", "",
      "Suy tự động từ `grasp_eval.json`, `metrics.json`, `rollout.npz`, `palm_grasp.json`; các lần cùng lý do gộp một dòng.", "",
      "| môi trường | task | cách | lần | vì sao |", "|---|---|---|---|---|"] + bad
(E.WS / "results/TONG_HOP.md").write_text("\n".join(O) + "\n")
print("\n".join(O))
