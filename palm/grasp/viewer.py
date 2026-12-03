"""Viewer S1 (docs/05 muc 7.1): truong diem cham quan trong cua phuong an D-GT, hai nguong khe dat canh nhau.

Trai: nguong 1.67 mm (gt_t0); phai: 4 mm (gt_t4). He VAT dat theo trong luc luc t0 (he G: z len, goc = khoi tam).
  - point cloud vat to heat quan trong (xam 0 -> vang -> cam -> do 1);
  - tam quan trong (cum giu lai): cau trong suot ban kinh sigma, mau theo vung tay, nhan "vung I sigma";
  - khung dang xem: diem cham cua tay dang cam (mau theo vung tay; diem to = gang >= 15 % luc khung do),
    khop tay (21 diem), mui ten = luc tay tac dung len vat / m (huong; 1 cm = 1 m/s^2).
Tinh lai tu du lieu GT khi chon doan (cung code voi run_importance), tham so lay tu params.json cua tung luot.
Chay (PC, venv tws, trong task_grasp_data): python -m palm.grasp.viewer --port 8099
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np

import viewer_ui as U
from palm.contact.viewer import cmap
from palm.grasp import gt_source as S
from palm.grasp import physics as P
from tws import build as B

REG = ["ngón cái", "ngón trỏ", "ngón giữa", "ngón áp út", "ngón út", "lòng bàn tay"]
PAL = U.finger_palette()
RUNS = (("gt_t0", "khe ≤ 1,67 mm"), ("gt_t4", "khe ≤ 4 mm"))
ROOT = B.ROOT.parent / "palm_grasp" / "imp_gt"


def sphere(r: float, n: int = 10):
    th, ph = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n))
    V = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3) * r
    F = []
    for i in range(2 * n - 1):
        for j in range(n - 1):
            a, b = i * n + j, (i + 1) * n + j
            F += [[a, b, a + 1], [a + 1, b, b + 1]]
    return V, np.array(F)


def review_set(ep, per: int = 8) -> list:
    v = ep[S.part_mask(ep, 1, "val")].reset_index(drop=True).sort_values("file")
    out = []
    for ds in ("taco", "hot3d", "arctic"):
        e = v[v["dataset"] == ds]
        if len(e):
            out += list(e.iloc[np.linspace(0, len(e) - 1, min(per, len(e))).astype(int)]["file"])
    return out


class Seg:
    def __init__(self, row, prms):
        self.row = row
        seq = S.Sequence(row.dataset, row.key)
        self.res, self.sg = [], None
        for prm in prms:
            touch = prm.pop("touch_mm")
            prm.pop("version", None)
            sg = S.segment(seq, row, touch)
            r = P.importance(sg["frames"], sg["L"], surf=sg["surf_b"], **prm)
            A = sg["A"]
            cG = r["centers"].copy()
            cG["mu"] = cG["mu"].astype(np.float64) @ A.T
            cG["n"] = cG["n"].astype(np.float64) @ A.T
            self.res.append(dict(r=r, sg=sg, cG=cG, H=P.heat(sg["pts_G"], sg["nrm_G"], cG)))
            self.sg = sg
        sg = self.sg
        self.A = sg["A"]
        self.P = sg["pts_G"]
        self.ext = float(np.ptp(self.P[:, 0])) + 0.12
        st = seq.state(int(row.obj))
        obj = seq.meta["objects"][int(row.obj)]
        T, a = st["T"], int(row.t0)
        XG = S.I.world_to_G(np.asarray(seq.meta["up"], float), st["com"][a])
        TGb = XG @ T[a, obj["base"]]
        J = seq.z["joints"][:, int(row.hand)].astype(np.float64)                # (n, 21, 3) the gioi
        self.J = {}
        for t in sg["t_held"]:
            M = TGb @ np.linalg.inv(T[t, obj["base"]])
            self.J[int(t)] = J[t] @ M[:3, :3].T + M[:3, 3]
        self.t = [int(t) for t in sg["t_held"]]


def main():
    import viser

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args()
    root = Path(a.root)
    prms = [json.loads((root / n / "params.json").read_text()) for n, _ in RUNS]
    ep0 = S.episodes()
    sets = {"S1: 24 đoạn validation fold 1": review_set(ep0),
            "Validation fold 1 (tất cả)": sorted(ep0[S.part_mask(ep0, 1, "val")]["file"])}
    ep = ep0.set_index("file", drop=False)
    sv = viser.ViserServer(host="127.0.0.1", port=a.port, label="Điểm chạm quan trọng (GWS)")
    U.apply_theme(sv)
    sv.scene.set_up_direction("+z")
    st = dict(seg=None, i=0, busy=threading.RLock(), sph={})
    with sv.gui.add_folder("Đoạn"):
        dset = sv.gui.add_dropdown("Tập", list(sets), initial_value=list(sets)[0])
        dd = sv.gui.add_dropdown("Đoạn", sets[dset.value], initial_value=sets[dset.value][0])
        info = sv.gui.add_html("")
    with sv.gui.add_folder("Khung"):
        play = sv.gui.add_checkbox("Phát", False)
        sl = sv.gui.add_slider("Khung đang cầm", 0, 1, 1, 0)
        fps = sv.gui.add_number("Khung/giây", 8, min=1, max=30, step=1)
    with sv.gui.add_folder("Hiển thị"):
        cb_heat = sv.gui.add_checkbox("Heat quan trọng", True)
        cb_ctr = sv.gui.add_checkbox("Tâm quan trọng + σ", True)
        cb_cnt = sv.gui.add_checkbox("Điểm chạm khung này", True)
        cb_hand = sv.gui.add_checkbox("Khớp tay", True)
        ps = sv.gui.add_slider("Cỡ điểm", 0.0008, 0.004, 0.0002, 0.0015)
    tbl = sv.gui.add_html("")
    sv.gui.add_html(U.legend([
        ("Heat", [U.item(U.ramp(lambda x: tuple(cmap([x])[0] / 255), 0, 1), "độ quan trọng 0 → 1")]),
        ("Vùng tay", [U.item(U.sw(PAL[k], "dot"), REG[k]) for k in range(6)]),
        ("Khung đang xem", [U.item(U.sw((230, 230, 230), "dot"), "điểm to: gánh ≥ 15 % lực"),
                            U.item(U.sw((80, 200, 255), "line"), "lực tay / m (1 cm = 1 m/s²)"),
                            U.item(U.sw((200, 200, 200), "ring"), "cầu trong suốt: bán kính σ")])]))

    def draw(i):
        sg_ = st["seg"]
        if sg_ is None:
            return
        i = int(np.clip(i, 0, len(sg_.t) - 1))
        t = sg_.t[i]
        rows = []
        for k, (rr, (nm, lab)) in enumerate(zip(sg_.res, RUNS)):
            dx = np.array([k * sg_.ext, 0, 0])
            r, cG = rr["r"], rr["cG"]
            col = cmap(rr["H"]) if cb_heat.value else np.full((len(sg_.P), 3), 150, np.uint8)
            sv.scene.add_point_cloud(f"/{nm}/pts", sg_.P + dx, col, point_size=ps.value)
            sv.scene.add_label(f"/{nm}/title", lab, position=sg_.P.max(0) * [0, 0, 1] + dx + [0, 0, 0.04])
            keep = np.flatnonzero(cG["keep"])
            for j in range(len(cG)):
                key = f"/{nm}/ctr{j}"
                if j in keep and cb_ctr.value:
                    V, F = sphere(float(cG["sigma"][j]))
                    st["sph"][key] = sv.scene.add_mesh_simple(key, V + cG["mu"][j] + dx, F,
                                                              color=tuple(int(x) for x in PAL[cG["finger"][j]]),
                                                              opacity=0.35)
                    sv.scene.add_label(f"{key}l", f"{REG[cG['finger'][j]]} {cG['I'][j]:.2f}"
                                       f"{' *' if cG['essential'][j] else ''}", position=cG["mu"][j] + dx + [0, 0, 0.012])
                else:
                    for kk in (key, f"{key}l"):
                        try:
                            sv.scene.remove_by_name(kk)
                        except Exception:  # noqa: BLE001
                            pass
            fi = i
            fr = rr["sg"]["frames"][fi]
            pc = fr["p"] @ sg_.A.T + dx if len(fr["p"]) else np.zeros((0, 3))
            share = np.zeros(len(fr["p"]))
            sol = P.distribute(fr["p"], fr["n"], fr["w"], rr["sg"]["L"], fr.get("conf"), fr.get("sigma"))
            share = sol["share"] if sol["feas"] else share
            big = share >= 0.15
            for tag, m, sz in (("cb", big, 0.007), ("cs", ~big, 0.0035)):
                pts_ = pc[m] if m.any() else np.zeros((1, 3))
                cols = PAL[np.asarray(fr["finger"])[m]] if m.any() else np.zeros((1, 3), np.uint8)
                sv.scene.add_point_cloud(f"/{nm}/{tag}", pts_, cols, point_size=sz, point_shape="circle",
                                         visible=bool(cb_cnt.value and m.any()))
            F = sg_.A @ fr["w"][:3]
            sv.scene.add_line_segments(f"/{nm}/force", np.array([[dx, dx + F * 0.01]]), colors=(80, 200, 255),
                                       line_width=3.0)
            sv.scene.add_point_cloud(f"/{nm}/hand", sg_.J[t] + dx, np.tile([200, 200, 200], (21, 1)).astype(np.uint8),
                                     point_size=0.005, point_shape="circle", visible=bool(cb_hand.value))
            fe = "khả thi" if sol["feas"] else f"KHÔNG khả thi (dư {sol['resid']:.0%})"
            cr = "".join(f"<tr><td>{REG[cG['finger'][j]]}</td><td>{cG['I'][j]:.2f}</td><td>{cG['sigma'][j] * 1e3:.1f}</td>"
                         f"<td>{cG['n_frames'][j]}</td><td>{'có' if cG['essential'][j] else ''}</td>"
                         f"<td>{r['S'][fi, j]:.2f}</td></tr>" for j in keep)
            rows.append(f"<div style='font-size:12px;padding:4px 12px'><b>{lab}</b>: khung {t} {fe}, "
                        f"{len(fr['p'])} điểm chạm; khả thi {r['feas'].mean():.0%} khung<br>"
                        f"<table style='width:100%;font-size:11.5px'><tr><th>vùng</th><th>I</th><th>σ mm</th>"
                        f"<th>khung</th><th>thiết yếu</th><th>gánh lúc này</th></tr>{cr}</table></div>")
        tbl.content = "".join(rows)
        st["i"] = i

    def load(name):
        row = ep.loc[name]
        seg = Seg(row, [dict(p) for p in prms])
        st["seg"] = seg
        info.content = U.card([("Bộ dữ liệu", row.dataset), ("Vật", row.object), ("Tay", "trái" if row.hand == 0 else "phải"),
                               ("Khung đang cầm", str(len(seg.t))), ("Fold vật", str(row.fold))], title=name)
        sl.max = max(len(seg.t) - 1, 1)
        draw(len(seg.t) // 2)
        sl.value = st["i"]
        c = seg.P.mean(0) + np.array([seg.ext / 2, 0, 0])
        for cl in sv.get_clients().values():
            cl.camera.look_at = c
            cl.camera.position = c + np.array([0.0, -0.5, 0.3])

    @dset.on_update
    def _(_):
        dd.options = sets[dset.value]
        dd.value = sets[dset.value][0]

    @dd.on_update
    def _(_):
        with st["busy"]:
            load(dd.value)

    @sl.on_update
    def _(_):
        if st["seg"] is not None and int(sl.value) != st["i"]:
            with st["busy"]:
                draw(int(sl.value))

    for w in (cb_heat, cb_ctr, cb_cnt, cb_hand, ps):
        @w.on_update
        def _(_):
            with st["busy"]:
                draw(st["i"])

    with st["busy"]:
        load(dd.value)
    print(f"viewer: http://127.0.0.1:{a.port}", flush=True)
    while True:
        if play.value and st["seg"] is not None:
            with st["busy"]:
                draw((st["i"] + 1) % len(st["seg"].t))
                sl.value = st["i"]
        time.sleep(1.0 / max(fps.value, 1))


if __name__ == "__main__":
    main()
