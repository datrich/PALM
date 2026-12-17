"""Tổng hợp theo CÁC CHỈ SỐ CẦM NẮM kiểu PALM (luận văn mục 5.1, 5.6; ~/palm_reproduce/palm/grasp/report.py,
report_stages.py), như ~/dd_palm_ws/scripts/summary.py: so DITTO với DITTO + PALM ở các tầng có tư thế → kẹp → nhấc → giữ
suốt pha mang (Hold), Task (Hold và D_h ≤ 20 mm), D_h, trượt. Không so thành công / thất bại của task.
Đọc results/<env>/<task>/<mode>/run<k>/grasp_eval.json (scripts/eval_grasp.py chạy trước) + trạng thái các bước DITTO.
  python3 scripts/summary.py   -> results/<env>/summary.md, results/TONG_HOP.md"""
import json
import re
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
from dittopalm import envs as E  # noqa: E402

MODES = [("ditto", "DITTO"), ("ditto_palm", "DITTO + PALM")]
PHASES = ["transit", "approach", "close", "pause", "carry", "release", "retreat"]


def jl(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def runs(env, task, mode):
    d = E.results_dir(env, task) / mode
    return {int(p.parent.name[3:]): json.loads(p.read_text()) for p in sorted(d.glob("run*/metrics.json"))}


# ------------------------------------------------------------------ PALM (scripts/5_palm.py, work/<env>/palm_sim)
PALM_FAIL = {
    "khong_pose_vat": "FoundationPose không ra pose vật ở khung nào",
    "cloud_rong": "cloud vật dựng từ depth < 100 điểm",
    "khong_pha_mang": "chuyển động vật nhận thức không có pha mang (khối tâm cao ≥ 2 cm, đỉnh ≥ 3 cm, kéo dài ≥ 1 s; "
                      "định nghĩa tws/replay_select)",
    "khong_tu_the": "select (2F-85, C1) không tìm được tư thế kẹp hợp lệ trên cloud vật",
    "khong_co_tay": "fit_mano không ra tay ở khung nào",
}
TID_WHY = {"cham + ten": "vật tay chạm đầu tiên, khớp tên", "cham (ten khong khop)": "vật tay chạm đầu tiên, Grounding DINO không khớp tên",
           "ten (khong co cham)": "chỉ theo tên, không phát hiện tay chạm vật nào"}


def tid_check(env, task):
    lg = E.palm_data(env) / "logs" / "1b_target_id.txt"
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
        return f"; target_id chọn đúng vật ở khung đầu nhưng mask SAM 2 lan theo video bị mất (IoU trung vị {iou}; {how})"
    return f"; target_id chọn **NHẦM** vật (IoU mask với GT {iou}; {how})"


def perc_check(env, task):
    """GT CHỈ để báo cáo: pose vật nhận thức của PALM (FoundationPose) so với chuyển động thật."""
    try:
        Ez = np.load(E.palm_data(env) / "eval_obj" / "rig4_recon_pred_s2" / f"{task}.npz")
        Fz, h = Ez["fused"], np.nan_to_num(Ez["health"], nan=0.0)
        ok = np.isfinite(Fz).all((1, 2))
        f0 = int(np.flatnonzero(ok)[0])
        dz = (Fz[ok, 2, 3] - Fz[f0, 2, 3]) * 100
        meta = E.load_meta(env, task)
        mi = next(i for i, o in enumerate(meta["objects"]) if o.get("main"))
        O = np.load(E.data_dir(env, task) / "traj_0" / "processed_3d" / "demo_obj_pose.npy")[mi]
        gz = (O[:, 2, 3] - O[0, 2, 3]) * 100
        return (f" [kiểm so với GT: pose vật hợp lệ {ok.mean():.0%} khung, health ≥ 0,8 ở {(h >= 0.8).mean():.0%}; độ cao gốc vật "
                f"nhận thức {dz.min():.0f}..{dz.max():.0f} cm, thật 0..{gz.max():.0f} cm]")
    except Exception:  # noqa: BLE001
        return ""


def palm_why(env, task):
    G = jl(E.work_dir(env, task, create=False) / "palm_grasp.json")
    if G is None:
        return "không có palm_grasp.json (scripts/5_palm.py)"
    if G.get("found"):
        return None
    f = G.get("fail", "")
    extra = f"; số khung vật nhấc ≥ 1,5 cm theo nhận thức: {G['n_lift']}" if "n_lift" in G else ""
    if f == "khong_tu_the":
        extra += f"; t_g / t_end = {G.get('t_g')} / {G.get('t_end')}, {G.get('n_centers', '?')} tâm quan trọng, {G.get('n_lift_frames', '?')} khung đang cầm"
    return f"`{f}`: {PALM_FAIL.get(f, f)}{extra}{tid_check(env, task)}{perc_check(env, task)}"


# ------------------------------------------------------------------ DITTO
def ditto_stage_why(env, task, m):
    f = m.get("fail", "")
    dd = E.ditto_dir(env, task)
    s1 = jl(dd / "demo_status.json") or {}
    cam = s1.get("cam", "?")
    if f == "ditto_hands23_no_grasp":
        return (f"DITTO bước 1: Hands23 không thấy tay đang cầm (cần 2 khung liền có kiểu cầm hợp lệ, không phải NP) trên camera demo "
                f"{cam}; Hands23 thấy tay ở {s1.get('n_frames_with_hand', '?')}/{s1.get('n_frames', '?')} khung -> không có t_start / t_stop")
    if f == "ditto_hands23_no_object":
        return f"DITTO bước 1: Hands23 thấy tay cầm từ khung {s1.get('t_start')} nhưng không ra mask vật cho tay đó ({cam})"
    if f == "ditto_mask_live_rong":
        return "DITTO bước 4: mask vật warp sang ảnh live rỗng -> không lọc được grasp"
    if f == "ditto_cgn_no_grasp":
        return "DITTO bước 4: Contact-GraspNet không ra grasp nào có điểm tiếp xúc trên mask vật"
    if f == "ditto_cgn_no_feasible":
        return f"DITTO bước 4: {m.get('fail_detail', '')}"
    if f == "palm_no_pose":
        return f"PALM không ra tư thế ({palm_why(env, task)})"
    if f == "gripper_unstable":
        return f"mô phỏng gripper 2F-85 (mimic) nổ, runner dừng: {m.get('fail_detail', '')}"
    return f"{f}: {m.get('fail_detail', '')}"[:300]


# ------------------------------------------------------------------ chỉ số cầm nắm (grasp_eval.json)
N_BOOT = 2000


def gevals(env, task, mode, only_eval=True):
    d = E.results_dir(env, task) / mode
    rs = [json.loads(p.read_text()) for p in sorted(d.glob("run*/grasp_eval.json"))]
    return [r for r in rs if r.get("evaluable")] if only_eval else rs


RATE = [("found", "có tư thế gắp và quỹ đạo DITTO để thực thi"),
        ("gripped", "kẹp được vật (đúng lúc: trước khi robot mang vật + 1 s)"),
        ("lifted", "kẹp và nhấc ≥ 1 cm"),
        ("hold", "**Hold**: giữ suốt pha mang (trượt ≤ 20 mm và ≤ 15° so với thân gripper)"),
        ("task20", "**Task**: Hold và D_h ≤ 20 mm"),
        ("task10", "Task, ngưỡng D_h 10 mm"), ("task30", "Task, ngưỡng D_h 30 mm"),
        ("region20", "kẹp và D_h ≤ 20 mm (đúng vùng, chưa xét giữ)")]
MED = [("D_h_mm", "hold", "D_h (mm), trung vị các lần Hold (như luận văn)"),
       ("D_h_mm", "gripped", "D_h (mm), trung vị các lần kẹp được"),
       ("slip_mm", "lifted", "trượt lớn nhất (mm), trung vị các lần nhấc"),
       ("slip_deg", "lifted", "trượt xoay lớn nhất (°), trung vị các lần nhấc"),
       ("lift_cm", "gripped", "độ nhấc (cm), trung vị các lần kẹp được"),
       ("push_mm", "gripped", "vật bị đẩy trước khi kẹp (mm), trung vị các lần kẹp được"),
       ("carry_cover", "found", "tỉ lệ pha mang của người robot đã thực hiện, trung vị các lần có mô phỏng")]


def flag(r, k):
    if k in ("found", "gripped", "lifted", "hold"):
        return float(bool(r["stages"][k]))
    return float(bool(r.get(k)))


def task_means(env, tasks, key):
    """{task: {mode: tỉ lệ trung bình các lần}} cho các task chấm được ở cả hai cách."""
    out = {}
    for t in tasks:
        v = {m: [flag(r, key) for r in gevals(env, t, m)] for m, _ in MODES}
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
    L = ["| chỉ số | DITTO | DITTO + PALM | Δ = (DITTO + PALM) − DITTO [CI 95 %] |", "|---|---|---|---|"]
    for key, name in RATE:
        tm = {}
        for env, tasks in groups:
            tm.update({(env, t): v for t, v in task_means(env, tasks, key).items()})
        if not tm:
            continue
        a = np.array([v["ditto"] for v in tm.values()]); b = np.array([v["ditto_palm"] for v in tm.values()])
        L.append(f"| {name} | {a.mean():.3f} | {b.mean():.3f} | {fmt_d(*boot_diff(b - a))} |")
    for key, cond, name in MED:
        cells = []
        for m, _ in MODES:
            x = [r[key] for env, tasks in groups for t in tasks for r in gevals(env, t, m)
                 if r["stages"].get(cond, r.get(cond)) and r.get(key) is not None]
            cells.append(f"{np.median(x):.{2 if key == 'carry_cover' else 1}f} (n {len(x)})" if x else "– (n 0)")
        L.append(f"| {name} | {cells[0]} | {cells[1]} | |")
    return L


def n_eval(groups):
    nt = sum(len(task_means(env, tasks, "hold")) for env, tasks in groups)
    nr = {m: sum(len(gevals(env, t, m)) for env, tasks in groups for t in tasks) for m, _ in MODES}
    return nt, nr


# ------------------------------------------------------------------ vì sao không giữ được vật (theo tầng)
def ditto_diag(env, task, k, m):
    """Chẩn đoán DITTO dùng GT (CHỈ để giải thích): warp lệch, quỹ đạo demo lệch, robot không tới T_g."""
    R = []
    dd = E.ditto_dir(env, task)
    g = (m or {}).get("grasp", {})
    if g.get("reach_err_cm", 0) > 2.0:
        R.append(f"robot không tới được tư thế gắp (TCP lệch T_g {g['reach_err_cm']:.1f} cm / {g.get('reach_err_deg', 0):.0f}° lúc khép"
                 + (f"; IK tư thế lùi lệch {g['ik_pre_err_cm']:.1f} cm" if g.get("ik_pre_err_cm", 0) > 1 else "") + ")")
    w = (jl(dd / "warp_status.json") or {}).get(f"run{k}", {}).get("checks_gt", {})
    if w and (w.get("T_warp_robot_t_cm", 0) > 3 or w.get("T_warp_robot_R_deg", 0) > 10):
        R.append(f"warp DITTO lệch (T_warp lệch I {w['T_warp_robot_t_cm']:.1f} cm / {w['T_warp_robot_R_deg']:.0f}°: cảnh robot giống hệt demo, "
                 "tư thế gắp và quỹ đạo vật bị dời sai)")
    st1 = jl(dd / "demo_status.json") or {}
    if st1.get("ransac_failed_steps"):
        mp = st1.get("mask_px", [])
        R.append(f"RANSAC theo dõi vật trong demo hỏng ở {st1['ransac_failed_steps']} / 10 bước, DITTO gốc coi vật đứng yên ở các bước đó "
                 f"(mask vật Hands23 rỗng ở {sum(p == 0 for p in mp)} / {len(mp)} khung mốc)")
    wk = (jl(dd / "warp_status.json") or {}).get(f"run{k}", {})
    if wk.get("ransac_failed_traj"):
        R.append("RANSAC warp vật hỏng, DITTO gốc dùng T_warp = I")
    if wk.get("ransac_failed_hand"):
        R.append("RANSAC warp vị trí tay hỏng, DITTO gốc không dời vị trí tay")
    s1 = st1.get("checks_gt", {})
    if s1 and s1.get("disp_err_cm_mean", 0) > 3:
        R.append(f"quỹ đạo vật DITTO trích từ demo lệch dời thật trung bình {s1['disp_err_cm_mean']:.1f} cm (tối đa {s1['disp_err_cm_max']:.1f})")
    return R


def why_not_held(env, task, mode, k, r, m):
    if r is None:
        if m is None:
            lg = E.results_dir(env) / "logs" / f"{task}_{mode}_run{k}.txt"
            line = ""
            if lg.exists():
                line = next((s.strip() for s in lg.read_text(errors="replace").splitlines()
                             if s.startswith(("DỪNG", "Traceback", "[scene] DỪNG")) or "Error" in s), "")
            return f"lần chạy không xong (không có metrics.json){': ' + line[:160] if line else ' (timeout / máy dừng)'}"
        return "chưa chấm (không có grasp_eval.json: chạy scripts/eval_grasp.py)"
    if not r.get("evaluable"):
        return f"không chấm: {r.get('why_not', '')}"
    if r["stages"]["hold"]:
        return ""
    if not r.get("simulated"):
        return ditto_stage_why(env, task, m) + " → tính hỏng mọi tầng"
    R = []
    if r.get("carry_no_overlap"):
        R.append(f"pha mang của robot (khung {r['f_anchor']:.0f}..{r['f_stop']:.0f}) không phủ pha mang của người "
                 f"(khung {2 * r['carry_gt'][0]}..{2 * r['carry_gt'][1]}) → giữ xét trên cả pha mang của robot")
    if not r["gripped"]:
        if "late_grip_step" in r:
            R.append(f"kẹp được vật nhưng muộn (bước {r['late_grip_step']}, robot bắt đầu mang ở bước {r['robot_carry_steps'][0]})")
        cs = r.get("close_state")
        if cs:
            s = f"khép ở bước {r['close_step']}: {cs}"
            if r.get("d_tcp_human_mm") is not None:
                s += f"; TCP cách vùng chạm của người {r['d_tcp_human_mm']:.0f} mm"
            R.append(s)
        w = (m or {}).get("grasp", {}).get("width_m")
        if w and w >= 0.08:
            R.append(f"độ mở {w * 100:.1f} cm sát hành trình 8,5 cm của 2F-85")
    elif not r["lifted"]:
        R.append(f"kẹp được (bước {r['t_c']}, D_h {r.get('D_h_mm', float('nan')):.0f} mm) nhưng vật không lên ≥ 1 cm "
                 f"(nhấc {r.get('lift_cm', 0):.1f} cm)")
    else:
        s = (f"kẹp (bước {r['t_c']}) và nhấc {r['lift_cm']:.0f} cm, nhưng trượt {r['slip_mm']:.0f} mm / {r['slip_deg']:.0f}° "
             f"so với thân gripper (ngưỡng 20 mm / 15°)")
        if r.get("drop_step") is not None:
            s += f", rơi (trượt > 60 mm) ở bước {r['drop_step']}"
        R.append(s)
    if r.get("carry_cover", 1) < 0.5 and not r.get("carry_no_overlap"):
        R.append(f"robot chỉ mang {r['carry_cover'] * 100:.0f} % pha mang của người (t_stop DITTO khung {r['f_stop']:.0f})")
    R += ditto_diag(env, task, k, m)
    return "; ".join(R) if R else "không rõ (xem video)"


# ------------------------------------------------------------------ bảng từng môi trường
def cnt(rs, k):
    return f"{int(sum(flag(r, k) for r in rs))}/{len(rs)}"


def med(rs, key, cond=None):
    x = [r[key] for r in rs if r.get(key) is not None and (cond is None or flag(r, cond))]
    return f"{np.median(x):.0f}" if x else "–"


env_tasks = []
for env in E.ENVS:
    rdir = E.results_dir(env)
    tasks = sorted(p.name for p in rdir.glob("*") if p.is_dir() and p.name != "logs") if rdir.exists() else []
    if not tasks:
        continue
    env_tasks.append((env, tasks))
    L = [f"# Chỉ số cầm nắm môi trường `{env}` (DITTO và DITTO + PALM, cách chấm của PALM)", "",
         "Mỗi ô tỉ lệ: số lần / số lần chấm được (3 lần mỗi cách). Tầng tích luỹ: có tư thế → kẹp → nhấc → Hold; Task = Hold "
         "và D_h ≤ 20 mm. Lần bước DITTO / PALM hỏng (không mô phỏng) tính 0 mọi tầng. D_h, trượt, nhấc, đẩy: trung vị các "
         "lần có số đo. Định nghĩa: `scripts/eval_grasp.py`. Video: `<task>/<cách>/run<k>/video.mp4` (trái: D435 ngoài = "
         "camera live của DITTO; giữa: camera demo của DITTO). MỌI lần chạy đều có video: lần không mô phỏng là ảnh tĩnh ghi "
         "lý do, lần gripper nổ giữ các khung tới lúc nổ và băng chữ đỏ. Video demo: `<task>/demo_video_ditto_cam.mp4` (quay từ "
         "camera demo của DITTO, `work/<env>/<task>/ditto_cam/`) và `<task>/demo_video.mp4` (dữ liệu gốc, rig4).", "",
         "| task | cách | có tư thế | kẹp | nhấc | Hold | Task | D_h (mm) | trượt (mm / °) | nhấc (cm) | đẩy trước khi kẹp (mm) | "
         "phủ pha mang người | ghi chú |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in tasks:
        for mode, name in MODES:
            all_r = gevals(env, t, mode, only_eval=False)
            if not all_r:
                continue
            rs = [r for r in all_r if r.get("evaluable")]
            note = sorted({f"`{r['fail']}`" for r in all_r if r.get("fail") and not r.get("simulated")})
            if any(r.get("human_contact_approx") for r in all_r):
                note.append("vùng chạm người xấp xỉ")
            if not rs:
                L.append(f"| {t} | {name} | " + " | ".join([""] * 10) + f" | không chấm: {all_r[0].get('why_not', '')} |")
                continue
            sl = [r for r in rs if r["stages"]["lifted"]]
            slip = f"{np.median([r['slip_mm'] for r in sl]):.0f} / {np.median([r['slip_deg'] for r in sl]):.0f}" if sl else "–"
            cov = [r["carry_cover"] for r in rs if r.get("carry_cover") is not None]
            L.append(f"| {t} | {name} | {cnt(rs, 'found')} | {cnt(rs, 'gripped')} | {cnt(rs, 'lifted')} | {cnt(rs, 'hold')} | "
                     f"{cnt(rs, 'task20')} | {med(rs, 'D_h_mm', 'gripped')} | {slip} | {med(rs, 'lift_cm', 'gripped')} | "
                     f"{med(rs, 'push_mm', 'gripped')} | {f'{np.median(cov):.2f}' if cov else '–'} | {', '.join(note)} |")
    nt, nr = n_eval([(env, tasks)])
    L += ["", f"## So sánh `{env}`: {nt} task chấm được ở cả hai cách ({nr['ditto']} lần DITTO, {nr['ditto_palm']} lần DITTO + PALM)", "",
          "Tỉ lệ: trung bình theo task (mỗi task = trung bình 3 lần); Δ ghép cặp theo task, CI 95 % bootstrap theo task "
          "(* = có ý nghĩa). Trung vị: gộp mọi lần thoả điều kiện.", ""] + compare([(env, tasks)])
    L += ["", "## Các bước DITTO từng task", "",
          "| task | camera demo (px vật trung vị) | Hands23: t_start..t_stop; RANSAC theo dõi | SAM khung 0 (IoU với Hands23) | kiểm GT quỹ đạo demo: lệch dời TB / max (cm) | "
          "camera live (phương vị / nhìn xuống) | warp: T_warp lệch I (cm / °), từng lần | Contact-GraspNet: số grasp / chọn (cách tay cm), từng lần |",
          "|---|---|---|---|---|---|---|---|"]
    for t in tasks:
        dd = E.ditto_dir(env, t)
        s1 = jl(dd / "demo_status.json") or {}
        lv = jl(dd / "live" / "cam.json") or {}
        wsj = jl(dd / "warp_status.json") or {}
        gsj = jl(dd / "grasp_status.json") or {}
        ci = s1.get("cam_info")                                 # camera demo DITTO (2b_render_demo_cam.py)
        camtxt = f"lệch live {ci['axis_angle_to_live_deg']:.0f}°, {ci['kind']} ({ci['obj_px_median']:.0f})" if ci else ""
        h23 = f"{s1.get('t_start')}..{s1.get('t_stop')}" + ("" if s1.get("ok") else f" ✘ {s1.get('fail')}") \
            + (f"; RANSAC hỏng {s1['ransac_failed_steps']}/10 bước (I)" if s1.get("ransac_failed_steps") else "")
        sm = s1.get("sam", {})
        samtxt = (f"{'SAM' if sm.get('sam_used') else 'mask Hands23'} ({sm.get('sam_iou_with_hands23') or 0:.2f})" if sm else "")
        ck = s1.get("checks_gt", {})
        cktxt = f"{ck['disp_err_cm_mean']:.1f} / {ck['disp_err_cm_max']:.1f}" if ck else ""
        lvtxt = f"{lv.get('az_deg')}° / {lv.get('pitch_deg')}°" if lv else ""
        wtxt = "; ".join((f"{v['checks_gt']['T_warp_robot_t_cm']:.1f} / {v['checks_gt']['T_warp_robot_R_deg']:.0f}" if v.get("checks_gt") else "")
                         + (" (RANSAC hỏng → I)" if v.get("ransac_failed_traj") else "")
                         + ("" if v.get("ok") else f" ✘ {v.get('fail')}") for v in wsj.values())
        gtxt = "; ".join((f"{v.get('n_grasps_cgn', 0)} / #{v['rank_by_hand']} ({v['hand_dist_cm']:.1f})" if v.get("ok") else f"✘ {v.get('fail')}")
                         for v in gsj.values())
        L.append(f"| {t} | {camtxt} | {h23} | {samtxt} | {cktxt} | {lvtxt} | {wtxt} | {gtxt} |")
    (rdir / "summary.md").write_text("\n".join(L) + "\n")

# ------------------------------------------------------------------ TONG_HOP
O = ["# Tổng hợp: chỉ số cầm nắm của DITTO gốc và DITTO gốc + PALM gốc (UR5e + Robotiq 2F-85 mimic, Isaac Lab)", "",
     "So sánh theo cách chấm của PALM (luận văn mục 5.1, 5.6; `tws/sim_replay.py`, `palm/grasp/report_stages.py`), như "
     "`~/dd_palm_ws` (DD với DD + PALM), không so thành công / thất bại của task. Định nghĩa đầy đủ: `scripts/eval_grasp.py`. "
     "Bảng từng task và các bước DITTO: `results/<env>/summary.md`.", "",
     "- **Pha mang**: pha mang của người trong demo (GT, định nghĩa `tws/replay_select`). Robot DITTO không cùng nhịp với "
     "demo: nó tới tư thế gắp, khép, rồi mang vật theo quỹ đạo DITTO từ khung f_a (t_start DITTO / t_g PALM) tới t_stop DITTO; "
     "bước mang ứng với khung demo tương ứng, và Hold xét tới bước ứng với hết pha mang của người (không quá lúc robot mở).",
     "- **Kẹp**: gripper khép xong, hai ngón dừng trên vật (không khép hết, không bị chặn), vật nằm giữa hai má; trước khi "
     "robot bắt đầu mang + 1 s.",
     "- **Hold**: kẹp, nhấc ≥ 1 cm, và vật lệch so với thân gripper ≤ 20 mm, ≤ 15° (tại khối tâm) suốt cửa sổ giữ. "
     "**Task** = Hold và D_h ≤ 20 mm.",
     "- **D_h**: khoảng cách trung bình từ điểm chạm của hai má lên vật tới vùng tay người chạm vật (lưới tay GT cách vật "
     "≤ 5 mm trong các khung đang cầm). PALM đo so với nhãn độ quan trọng; ở đây so với toàn bộ vùng chạm.",
     "- **Có tư thế**: lần chạy có tư thế gắp và quỹ đạo DITTO để thực thi. Bước DITTO hỏng (Hands23 không thấy tay cầm / "
     "không ra mask vật, Contact-GraspNet), PALM không ra tư thế (`palm_no_pose`) → không mô phỏng, tính 0 mọi tầng. RANSAC "
     "hỏng (theo dõi vật hoặc warp) KHÔNG dừng: như DITTO gốc, bước đó dùng ma trận đơn vị rồi robot vẫn chạy.",
     "- Gripper 2F-85 liên động (khớp mimic, chỉ `finger_joint` có PD) như gripper thật.", ""]
nt, nr = n_eval(env_tasks)
O += [f"## Mọi môi trường: {nt} task ({nr['ditto']} lần DITTO, {nr['ditto_palm']} lần DITTO + PALM)", ""] + compare(env_tasks)
_nx = WS / "docs" / "NHAN_XET_TONG_HOP.md"          # nhận xét viết tay (không bị summary ghi đè)
if _nx.exists():
    O += ["", _nx.read_text().rstrip()]
for env, tasks in env_tasks:
    nt, nr = n_eval([(env, tasks)])
    O += ["", f"## `{env}`: {nt} task ({nr['ditto']} lần DITTO, {nr['ditto_palm']} lần DITTO + PALM)", ""] + compare([(env, tasks)])
nopose, bad = [], []
for env, tasks in env_tasks:
    for t in tasks:
        w = palm_why(env, t)
        if w and (E.results_dir(env, t) / "ditto_palm").exists():
            nopose.append(f"| {env} | {t} | {w} |")
        for mode, name in MODES:
            md = E.results_dir(env, t) / mode
            if not md.exists():
                continue
            grp = {}
            for rd in sorted(md.glob("run*")):
                ge, mt = rd / "grasp_eval.json", rd / "metrics.json"
                w2 = why_not_held(env, t, mode, int(rd.name[3:]), jl(ge), jl(mt))
                if w2:
                    grp.setdefault(w2, []).append(rd.name[3:])
            for w2, kk in grp.items():
                bad.append(f"| {env} | {t} | {name} | {', '.join(kk)} | {w2} |")
O += ["", "## Task PALM không ra tư thế kẹp (`found = 0` → mọi lần DITTO + PALM tính 0 mọi tầng, không dùng grasp của DITTO thay)", ""]
O += (["| môi trường | task | lý do |", "|---|---|---|"] + nopose) if nopose else ["Không có."]
O += ["", "## Lần chạy không giữ được vật (Hold = 0) và vì sao", "",
      "Suy tự động từ `grasp_eval.json`, `metrics.json`, trạng thái các bước DITTO (`work/<env>/<task>/ditto/*_status.json`), "
      "`palm_grasp.json`; các lần cùng lý do gộp một dòng. Số đo so với GT (T_warp lệch I, quỹ đạo demo lệch thật, TCP lệch "
      "vùng chạm người) CHỈ để giải thích, không vào mô hình.", "",
      "| môi trường | task | cách | lần | vì sao |", "|---|---|---|---|---|"] + bad
(WS / "results").mkdir(exist_ok=True)
(WS / "results/TONG_HOP.md").write_text("\n".join(O) + "\n")
print("\n".join(O))
