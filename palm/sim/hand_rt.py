"""Theo vet 21 diem 2 tay thoi gian thuc tu 4 camera (WiLoR), dung chung cho do toc do (rt_bench, bench_hand) va danh gia
do chinh xac cua DUNG cau hinh thoi gian thuc (eval_hand --method wilor_rt).

Moi khung:
  - Che do DO (khoi tao / ca hai tay deu mat, tay dang thieu moi REDETECT_EVERY khung, va moi DET_EVERY khung): YOLO tren 4 anh -> WiLoR theo lo moi hop ->
    mv_hands (gom cum hinh hoc da camera + kiem chieu tay + do bu + do lai theo thoi gian).
  - Che do THEO VET (cac khung con lai): KHONG chay bo do. Chieu tay 3D khung truoc sang tung camera -> hop -> WiLoR MOT
    lan cho moi hop (<= 2 tay x 4 camera, chieu tay da biet) -> tam giac hoa, loai lap camera co sai so chieu lai > CL_PX;
    con >= 2 camera -> cap nhat, khong thi danh dau mat (tay con lai van theo vet; do lai theo lich).
"""
from __future__ import annotations

import numpy as np

from palm.sim.eval_hand import CL_PX, SIDES, mv_hands, reproj_err, tri_all

DET_EVERY = 10
REDETECT_EVERY = 5                     # tay dang thieu: thu do lai moi 5 khung (khong do moi khung)
BOX_SCALE, BOX_PAD = 0.75, 12          # nua canh hop = BOX_SCALE x canh lon cua bbox khop chieu + BOX_PAD px


def make_async_detector(reg):
    """(det_reg, executor) cho do bat dong bo thoi gian thuc: det_reg = ban sao nong cua MeshReg dung CHUNG trong so
    WiLoR nhung bo dem CUDA graph RIENG (2 luong khong ghi de bo dem cua nhau); executor 1 luong co CUDA stream rieng."""
    import copy
    from concurrent.futures import ThreadPoolExecutor
    import torch
    det_reg = copy.copy(reg)
    if reg.graph is not None:
        from palm.sim.wilor_graph import GraphWiLoR
        det_reg.graph = GraphWiLoR(reg.model, int(reg.cfg.MODEL.IMAGE_SIZE), fp16=reg.fp16)

    def init():
        torch.cuda.set_stream(torch.cuda.Stream())

    return det_reg, ThreadPoolExecutor(1, initializer=init)


class HandTracker:
    """det_delay > 0: che do DO BAT DONG BO - khi con >= 1 tay dang theo vet, lan do dinh ky / do lai tay mat KHONG chan
    khung: khung do van theo vet binh thuong, viec do (YOLO + WiLoR + mv_hands) chay rieng va ket qua chi dung de BAT LAI
    tay dang mat (tay dang theo vet giu nguyen). Ca hai tay deu mat -> do dong bo nhu cu.
      - det_reg / async_exec: thoi gian thuc - do chay o luong nen (det_reg = MeshReg rieng, bo dem graph rieng),
        ket qua ap dung o khung dau tien sau khi xong (>= 1 khung sau).
      - khong co async_exec (danh gia offline): tinh ngay nhung chi ap dung sau dung det_delay khung (mo phong do tre
        co dinh, lap lai duoc)."""

    def __init__(self, det, reg, K, Twc, W=640, H=480, det_every=DET_EVERY, views_per_hand=4, det_delay=0,
                 det_reg=None, async_exec=None):
        self.det, self.reg, self.K = det, reg, np.asarray(K, float)
        self.Twc = [np.asarray(T, float) for T in Twc]
        self.Tcw = [np.linalg.inv(T) for T in self.Twc]
        self.P = [self.K @ T[:3, :] for T in self.Tcw]
        self.W, self.H, self.det_every, self.vph = W, H, det_every, views_per_hand
        self.J = {s: None for s in SIDES}
        self.n = 0
        self.last_det = -10 ** 9
        self.mode = None
        self.det_delay, self.det_reg, self.ex = det_delay, (det_reg or reg), async_exec
        self.pending = None                                  # (khung gui, ket qua | future)
        self.n_async_applied = 0

    def _detect(self, bgrs, deps, prevJ, reg):
        """YOLO + WiLoR + mv_hands -> {side: J (21,3) | None} (chi tay thay >= 2 camera)."""
        dets = self.det.all_multi(bgrs)
        rr = lambda reqs: self._rerun(reg, bgrs, reqs)    # noqa: E731
        outs = reg.run_multi(bgrs, dets)
        prev = {s: (None if prevJ[s] is None else prevJ[s][0]) for s in SIDES}
        mv = mv_hands(outs, self.K, self.Twc, self.Tcw, deps, prev, None, prevJ=dict(prevJ), chi_check=True,
                      rerun_many=rr)
        return {s: (mv[s]["J"] if (s in mv and mv[s]["n_view"] >= 2) else None) for s in SIDES}

    def _poll_async(self):
        """Ap dung ket qua do bat dong bo neu da den han: chi bat lai tay dang mat."""
        if self.pending is None:
            return
        n0, res = self.pending
        if self.ex is not None:
            if not res.done():
                return
            res = res.result()
        elif self.n - n0 < self.det_delay:
            return
        self.pending = None
        for s in SIDES:
            if self.J[s] is None and res.get(s) is not None:
                self.J[s] = res[s]
                self.n_async_applied += 1

    def box_from(self, J, k):
        pc = J @ self.Tcw[k][:3, :3].T + self.Tcw[k][:3, 3]
        if (pc[:, 2] <= 0.05).any():
            return None
        uv = (pc @ self.K.T)[:, :2] / pc[:, 2:3]
        ins = (uv[:, 0] >= 0) & (uv[:, 0] < self.W) & (uv[:, 1] >= 0) & (uv[:, 1] < self.H)
        if ins.sum() < 15:
            return None
        lo, hi = uv.min(0), uv.max(0)
        c, h = (lo + hi) / 2, max(hi - lo) * BOX_SCALE + BOX_PAD
        return np.array([c[0] - h, c[1] - h, c[0] + h, c[1] + h])

    def rerun_many(self, bgrs, reqs):
        """Gom cac lan chay lai (k, hop, ben) -> MOT luot WiLoR; tra ve dau ra theo dung thu tu reqs."""
        return self._rerun(self.reg, bgrs, reqs)

    @staticmethod
    def _rerun(reg, bgrs, reqs):
        if not reqs:
            return []
        items = [[] for _ in bgrs]
        pos = []
        for (k, b, s) in reqs:
            pos.append((k, len(items[k])))
            items[k].append((b, s, 0.0))
        outs = reg.run_multi(bgrs, items)
        return [outs[k][j] for (k, j) in pos]

    def step(self, bgrs: list, deps: list) -> dict:
        """bgrs, deps: 4 anh BGR uint8 va 4 do sau (m). Tra ve {side: (21,3) hoac None}."""
        if self.det_delay > 0:
            self._poll_async()
        missing = any(self.J[s] is None for s in SIDES)
        none = all(self.J[s] is None for s in SIDES)
        full = (self.n % self.det_every == 0 or none
                or (missing and self.n - self.last_det >= REDETECT_EVERY))
        if full and self.det_delay > 0 and not none:          # do bat dong bo: khung nay van theo vet
            if self.pending is None:
                prevJ = dict(self.J)
                if self.ex is not None:
                    self.pending = (self.n, self.ex.submit(self._detect, [b.copy() for b in bgrs],
                                                           [d.copy() for d in deps], prevJ, self.det_reg))
                else:
                    self.pending = (self.n, self._detect(bgrs, deps, prevJ, self.det_reg))
                self.last_det = self.n
            full = False
        self.n += 1
        if not full:
            items = [[] for _ in bgrs]
            for s in SIDES:                                  # moi tay: vph camera thay tay lon nhat (hop chieu)
                if self.J[s] is None:
                    continue
                cand = [(k, b) for k in range(len(bgrs)) if (b := self.box_from(self.J[s], k)) is not None]
                cand = sorted(cand, key=lambda kb: -(kb[1][2] - kb[1][0]))[:self.vph]
                for k, b in cand:
                    items[k].append((b, s, 1.0))
            outs = self.reg.run_multi(bgrs, items)
            for s in SIDES:
                got = [dict(o, view=k) for k, lst in enumerate(outs) for o in lst if o["side"] == s]
                X = None
                while len(got) >= 2:
                    X = tri_all([self.P[g["view"]] for g in got], [g["uv"] for g in got])
                    e = reproj_err([self.P[g["view"]] for g in got], [g["uv"] for g in got], X)
                    if e.max() < CL_PX:
                        break
                    got.pop(int(np.argmax(e)))
                    X = None
                if self.J[s] is None:
                    continue
                if X is not None and len(got) >= 2 and np.linalg.norm(X[0] - self.J[s][0]) < 0.15:
                    self.J[s] = X
                else:
                    self.J[s] = None                         # mat dau: do lai theo lich (khong do ngay moi khung)
            self.mode = "track"
            return dict(self.J)
        # che do DO (khoi tao / mat dau / dinh ky)
        if self.det_delay > 0 and self.pending is not None and self.ex is not None:
            self.pending[1].result()                         # khong chay 2 luot do cung luc (bo dem graph rieng)
            self.pending = None
        dets = self.det.all_multi(bgrs)
        outs = self.reg.run_multi(bgrs, dets)
        prev = {s: (None if self.J[s] is None else self.J[s][0]) for s in SIDES}
        mv = mv_hands(outs, self.K, self.Twc, self.Tcw, deps, prev, None, prevJ=dict(self.J), chi_check=True,
                      rerun_many=lambda reqs: self.rerun_many(bgrs, reqs))
        for s in SIDES:
            self.J[s] = mv[s]["J"] if (s in mv and mv[s]["n_view"] >= 2) else None
        self.mode = "detect"
        self.last_det = self.n
        return {s: (mv[s]["J"] if s in mv else None) for s in SIDES}
