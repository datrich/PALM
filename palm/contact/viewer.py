"""Viewer giai doan 2: vung cham GT (trai) va du doan pipeline v1 (phai), he VAT, theo tung khung.
Trai : diem mau luoi vat GT to heat GT + 2 tay GT + tam cham GT (cau mau theo vung tay).
Phai : point cloud TICH LUY cua vat (giai doan 1) to heat du doan (pipeline chinh: pipe_v1 o dev_v1, pipe o v2) + 2 tay du doan (dat theo chuyen dong vat du doan) + tam.
Heat: xam (0) -> vang -> cam -> do (1). Chi doc <palm_sim>/contact/<name>/*.npz (khong can env palm_fp).
Chay (venv tws): python -m palm.contact.viewer --data ../recordings/task_grasp_data/palm_sim --name dev_v1 --port 8098"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np

REG = ["cai", "tro", "giua", "ap ut", "ut", "long ban tay"]
REG_COL = np.array([(220, 40, 40), (245, 140, 20), (230, 210, 30), (40, 170, 70), (30, 170, 200), (60, 90, 230)], np.uint8)
HAND_COL = [(60, 200, 90), (200, 70, 200)]            # trai xanh la, phai tim
HAND_NAME = ["trai", "phai"]
STOPS = np.array([0.0, 0.05, 0.3, 0.6, 1.0])
COLS = np.array([(165, 165, 165), (200, 200, 150), (250, 220, 70), (245, 130, 30), (200, 20, 20)], float)


def cmap(h):
    h = np.clip(np.asarray(h, float), 0, 1)
    return np.stack([np.interp(h, STOPS, COLS[:, c]) for c in range(3)], 1).astype(np.uint8)


class Clip:
    def __init__(self, path: Path):
        zf = np.load(path)
        z = {k: zf[k] for k in zf.files}                 # nap het vao bo nho (NpzFile giai nen lai moi lan truy cap)
        self.z = z
        self.n = len(z["ev"])
        self.gP = z["gt_P"].astype(float)
        A0 = z["A0"]
        self.cP = z["cl_P"].astype(float) @ A0[:3, :3].T + A0[:3, 3]
        self.ext = float(np.ptp(self.gP[:, 0])) + 0.12            # dich canh du doan sang phai
        self.Fh = [z["faces_l"], z["faces_r"]]
        self.hg, self.hp = z["hand_gt"], z["hand_pr"]
        self.ev = z["ev"]
        self.mk = "pipe" if "pipe_p" in z else "pipe_v1"            # khoa pipeline chinh (v2: pipe, dev_v1: pipe_v1)

    def heat(self, k, t, npts):
        off = self.z[f"heat_{k}_off"]
        i = self.z[f"heat_{k}_idx"][off[t]:off[t + 1]]
        H = np.zeros(npts); H[i] = self.z[f"heat_{k}_val"][off[t]:off[t + 1]].astype(float)
        return H


def main():
    import viser

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", default="dev_v1")
    ap.add_argument("--port", type=int, default=8098)
    a = ap.parse_args()
    out = Path(a.data).resolve() / "contact" / a.name
    meta = {}
    for p in sorted(out.glob("summary.partial*.jsonl")):            # moi phan (--shard) mot file checkpoint
        for ln in p.read_text().splitlines()[1:]:
            if ln.strip():
                r = json.loads(ln); meta[r["clip"]] = r
    labels = {}
    for c, r in meta.items():
        f1 = 2 * r["v1_tp"] / max(2 * r["v1_tp"] + r["v1_fp"] + r["v1_fn"], 1) * 100
        labels[f"{r['obj']} | {c} | F1 {f1:.0f}% | {r['split']}{'' if r['ok_id'] else ' | NHAN SAI VAT'}"] = c
    order = sorted(labels)
    server = viser.ViserServer(host="127.0.0.1", port=a.port, label="Vung cham giai doan 2")
    server.scene.set_up_direction("+z")
    st = dict(clip=None, f=0, busy=threading.RLock(), h={})   # RLock: dat slider trong load() goi lai callback cung luong
    with server.gui.add_folder("Doan"):
        dd = server.gui.add_dropdown("Doan", order, initial_value=order[0])
        info = server.gui.add_markdown("")
    with server.gui.add_folder("Phat"):
        play = server.gui.add_checkbox("Phat", False)
        sl = server.gui.add_slider("Khung", 0, 10, 1, 0)
        fps = server.gui.add_number("Khung/giay", 8, min=1, max=30, step=1)
        b_prev = server.gui.add_button("< Khung cham truoc")
        b_next = server.gui.add_button("Khung cham sau >")
    with server.gui.add_folder("Hien thi"):
        cb_hand = server.gui.add_checkbox("Tay", True)
        op_hand = server.gui.add_slider("Do dac cua tay", 0.1, 1.0, 0.05, 0.45)
        cb_ctr = server.gui.add_checkbox("Tam cham (cau mau theo vung tay)", True)
        ps = server.gui.add_slider("Co diem", 0.0008, 0.004, 0.0002, 0.0016)
    fr_info = server.gui.add_markdown("")
    server.gui.add_markdown("**Trai:** GT (luoi vat GT, tay GT). **Phai:** du doan (point cloud tich luy, tay du doan, "
                            "pipeline chinh). Heat: xam 0 -> vang -> cam -> do 1. Tam: do = ngon cai, cam = tro, vang = giua, "
                            "xanh la = ap ut, xanh lam nhat = ut, xanh dam = long ban tay. Tay trai xanh la, tay phai tim.")

    def draw(t):
        c = st["clip"]
        if c is None:
            return
        t = int(np.clip(t, 0, c.n - 1))
        z, dx = c.z, np.array([c.ext, 0, 0])
        mk = c.mk
        Hg, Hp = c.heat("gt", t, len(c.gP)), c.heat(mk, t, len(c.cP))
        st["h"]["g"] = server.scene.add_point_cloud("/gt/pts", c.gP, cmap(Hg), point_size=ps.value)
        st["h"]["p"] = server.scene.add_point_cloud("/pred/pts", c.cP + dx, cmap(Hp), point_size=ps.value)
        rows = []
        for h in range(2):
            for nm, V, off in (("gt", c.hg[t, h], 0 * dx), ("pred", c.hp[t, h], dx)):
                key = f"/{nm}/hand{h}"
                if np.isfinite(V.astype(float)).all():
                    st["h"][key] = server.scene.add_mesh_simple(key, V.astype(float) + off, c.Fh[h], color=HAND_COL[h],
                                                                opacity=op_hand.value, visible=cb_hand.value)
                elif key in st["h"]:
                    st["h"][key].visible = False
        for nm, k, off in (("gt", "gt", 0 * dx), ("pred", mk, dx)):
            p, C = z[f"{k}_p"][t], z[f"{k}_c"][t]
            m = p >= 0.05
            pts = C[m] + off if m.any() else np.zeros((1, 3))
            cols = REG_COL[np.nonzero(m)[1]] if m.any() else np.zeros((1, 3), np.uint8)
            st["h"][f"/{nm}/ctr"] = server.scene.add_point_cloud(f"/{nm}/ctr", pts, cols, point_size=0.006,
                                                                 point_shape="circle", visible=bool(cb_ctr.value and m.any()))
        gp, pp = z["gt_p"][t], z[f"{mk}_p"][t]
        for h in range(2):
            for k in range(6):
                if gp[h, k] >= 0.05 or pp[h, k] >= 0.05:
                    e = np.linalg.norm(z[f"{mk}_c"][t, h, k] - z["gt_c"][t, h, k]) * 1000
                    rows.append(f"| {HAND_NAME[h]} | {REG[k]} | {gp[h, k]:.2f} | {pp[h, k]:.2f} | "
                                f"{'' if not np.isfinite(e) else f'{e:.1f}'} | {z['gt_sig'][t, h, k] * 1000:.1f} | "
                                f"{z[mk + '_sig'][t, h, k] * 1000:.1f} | {z['gt_pen'][t, h, k] * 1000:.1f} |")
        fr_info.content = (f"**Khung {t}** {'(duoc cham)' if c.ev[t] else '(khong cham: tay GT xa vat hoac vat ngoai rig)'}  \n"
                           + ("| tay | vung | p GT | p du doan | lech tam (mm) | sigma GT | sigma du doan | lun GT (mm) |\n"
                              "|---|---|---|---|---|---|---|---|\n" + "\n".join(rows) if rows else "khong co vung cham"))
        st["f"] = t

    def load(label):
        clip = labels[label]
        c = Clip(out / f"{clip}.npz")
        st["clip"] = c
        r = meta[clip]
        info.content = (f"**{clip}** ({r['obj']}, {r['split']}, {'nhan dung vat' if r['ok_id'] else 'NHAN SAI VAT'})  \n"
                        f"{c.n} khung, {r['n_ev']} khung duoc cham | vung tay cham (GT) {r['gt_pos']}: bat dung {r['v1_tp']}, "
                        f"bao nham {r['v1_fp']}, bo sot {r['v1_fn']}  \n"
                        f"luoi GT {len(c.gP)} diem | point cloud {len(c.cP)} diem")
        sl.max = c.n - 1
        evs = np.flatnonzero(c.ev)
        t0 = int(evs[len(evs) // 2]) if len(evs) else 0
        draw(t0)                                     # st["f"] = t0 truoc khi dat slider -> callback khong ve lai
        sl.value = t0
        ctr = c.gP.mean(0) + np.array([c.ext / 2, 0, 0])
        for cl in server.get_clients().values():
            cl.camera.look_at = ctr
            cl.camera.position = ctr + np.array([0.0, -0.45, 0.3])

    def jump(d):
        c = st["clip"]
        if c is None:
            return
        evs = np.flatnonzero(c.ev & ((c.z["gt_p"] >= 0.5).any((1, 2)) | (c.z[f"{c.mk}_p"] >= 0.5).any((1, 2))))
        cand = evs[evs > st["f"]] if d > 0 else evs[evs < st["f"]][::-1]
        if len(cand):
            sl.value = int(cand[0])

    @dd.on_update
    def _(_):
        with st["busy"]:
            load(dd.value)

    @sl.on_update
    def _(_):
        if st["clip"] is not None and int(sl.value) != st["f"]:
            with st["busy"]:
                draw(int(sl.value))

    @b_prev.on_click
    def _(_):
        jump(-1)

    @b_next.on_click
    def _(_):
        jump(1)

    for w in (cb_hand, op_hand, cb_ctr, ps):
        @w.on_update
        def _(_):
            with st["busy"]:
                draw(st["f"])

    @server.on_client_connect
    def _(cl):
        c = st["clip"]
        if c is not None:
            ctr = c.gP.mean(0) + np.array([c.ext / 2, 0, 0])
            cl.camera.look_at = ctr
            cl.camera.position = ctr + np.array([0.0, -0.45, 0.3])

    with st["busy"]:
        load(order[0])
    print(f"viewer: http://127.0.0.1:{a.port}", flush=True)
    while True:
        if play.value and st["clip"] is not None:
            with st["busy"]:
                draw((st["f"] + 1) % st["clip"].n)
                sl.value = st["f"]
        time.sleep(1.0 / max(fps.value, 1))


if __name__ == "__main__":
    main()
