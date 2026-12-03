"""Tổng hợp kết quả -> results/<env>/summary.md (từng lần chạy) + results/TONG_HOP.md (một bảng cho mọi môi trường).
  python3 scripts/summary.py"""
import json
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
from ddpalm import envs as E  # noqa: E402

MODES = [("dd", "DD"), ("dd_palm", "DD + PALM")]


def runs(env, task, mode):
    return [json.loads(p.read_text()) for p in sorted((E.results_dir(env, task) / mode).glob("run*/metrics.json"))]


def detail(m):
    if "success_checks" not in m:
        o = next((r for r in m["objects"] if r.get("main")), m["objects"][0])
        return f"lệch cuối {o['end_err_cm']:.1f} cm"
    k, it = m["success_checks"]["kind"], m["success_checks"]["items"]
    if k == "in_container":
        return ", ".join(f"{c['object']} {'trong' if c['inside'] else 'ngoài'}" for c in it)
    if k == "goal_pose":
        return f"z {it[0]['z_world']:.2f} m, lệch hướng {it[0]['rot_err_rad']:.2f} rad"
    if k == "lift_target":
        return f"nhấc {it[0]['lift_cm']:.0f} cm, cách đích {it[0]['dist_to_target_cm']:.0f} cm"
    if k == "upright":
        return f"nghiêng {it[0]['tilt_rad']:.2f} rad"
    if k == "proximity":
        return f"lệch gốc vật - đích x {it[0]['dx_cm']:.1f} / y {it[0]['dy_cm']:.1f} / z {it[0]['dz_cm']:.1f} cm (cần ≤ 2)"
    return ""


def cell(m):
    o = next((r for r in m["objects"] if r.get("main")), m["objects"][0])
    if m.get("fail") == "palm_no_pose":
        return f"✘ PALM không có tư thế (DD dự phòng {'✔' if m.get('fallback_success') else '✘'})"
    return f"{'✔' if m.get('success') else '✘'} nhấc {o['sim_lift_cm']:.1f}/{o['gt_lift_cm']:.0f} cm; {detail(m)}"


overview = ["# Tổng hợp kết quả DemoDiffusion (DD) và DemoDiffusion + PALM ở đuôi", "",
            "Mỗi ô: số lần đạt / số lần chạy. Chi tiết từng lần: `results/<env>/summary.md`.", "",
            "| môi trường | task | DD | DD + PALM |", "|---|---|---|---|"]
for env in E.ENVS:
    rdir = E.results_dir(env)
    tasks = sorted(p.name for p in rdir.glob("*") if p.is_dir() and p.name != "logs") if rdir.exists() else []
    if not tasks:
        continue
    L = [f"# Kết quả môi trường `{env}`", "",
         "Ô: ✔/✘ theo điều kiện thành công; nhấc sim / demo; chi tiết điều kiện. Video: `<task>/<cách>/run<k>/video.mp4`, "
         "video demo tay người: `<task>/demo_video.mp4`.", "",
         "| task | cách | lần 1 | lần 2 | lần 3 | đạt |", "|---|---|---|---|---|---|"]
    tot = {k: [0, 0] for k, _ in MODES}
    rule = ""
    for t in tasks:
        cells_ov = []
        for mode, name in MODES:
            ms = runs(env, t, mode)
            if not ms:
                cells_ov.append("-"); continue
            rule = rule or ms[0].get("success_rule", "")
            ok = sum(bool(m.get("success")) for m in ms)
            tot[mode][0] += ok; tot[mode][1] += len(ms)
            cs = [cell(m) for m in ms] + [""] * (3 - len(ms))
            L.append(f"| {t} | {name} | " + " | ".join(cs[:3]) + f" | {ok}/{len(ms)} |")
            cells_ov.append(f"{ok}/{len(ms)}")
        overview.append(f"| {env} | {t} | " + " | ".join(cells_ov) + " |")
    L += ["", "Tổng: " + ", ".join(f"{n} {tot[k][0]}/{tot[k][1]}" for k, n in MODES), "", ("Điều kiện thành công: điều kiện success của env nguồn từng task (meta.success: in_container, goal_pose, lift_target, "
           "upright, proximity), xét ở bước cuối, vật đứng yên." if env == "arena" else f"Điều kiện thành công: {rule}."), "",
          "## Tư thế PALM", "", "| task | lần cầm | found | độ mở (cm) | N* (mg) | lệch TCP demo lúc khép (cm / °) | TCP thật lệch T_g (cm), từng lần |",
          "|---|---|---|---|---|---|---|"]
    for t in tasks:
        pj = E.WS / "work" / env / t / "traj_0/processed_3d/palm_grasp.json"
        if not pj.exists():
            continue
        G = json.loads(pj.read_text())
        rs = [m.get("palm") for m in runs(env, t, "dd_palm")]
        for g in G["grasps"]:
            if not g["found"]:
                L.append(f"| {t} | {g['grasp']} | 0 | | | | {g.get('reason', '')} |"); continue
            re_ = "; ".join(f"{r[g['grasp']]['reach_err_cm']:.2f}" for r in rs if isinstance(r, list) and len(r) > g["grasp"])
            L.append(f"| {t} | {g['grasp']} | 1 | {g['width_m'] * 100:.1f} | {g['nstar_mg']:.1f} | "
                     f"{g['dist_from_demo_tcp_cm']:.1f} / {g['dev_from_demo_tcp_deg']:.0f} | {re_} |")
    (rdir / "summary.md").write_text("\n".join(L) + "\n")
    overview.append(f"| **{env}: tổng** | | **{tot['dd'][0]}/{tot['dd'][1]}** | **{tot['dd_palm'][0]}/{tot['dd_palm'][1]}** |")
    print("\n".join(L) + "\n")
(E.WS / "results/TONG_HOP.md").write_text("\n".join(overview) + "\n")
print("\n".join(overview))
