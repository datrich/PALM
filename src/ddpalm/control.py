"""Phần điều khiển dùng chung của runner: PALM ở đuôi DemoDiffusion (PalmTail / PalmChain) và khâu thả (ReleaseGuard).

Chép từ ~/hocap_ws_sim/scripts/06_demodiffusion_sim.py và ~/arena_ws_sim/scripts/04_dd_sim.py, sửa 02/12:
  * ReleaseGuard: bước rút cuối trả về pose lúc nhả (bộ đếm bị đặt lại TRƯỚC khi tính pose) -> cánh tay giật ngược
    xuống 8 cm về chỗ vật vừa nhả trong một bước rồi mới đi tiếp. Đã sửa.
  * ReleaseGuard.hold: trong pha chờ càng mở, runner KHOÁ CỨNG lệnh khớp (không giải IK lại mỗi bước). Trước đây IK
    giải lại từ khớp đo được nên TCP trôi 3-8 mm đúng lúc ngón đang mở, vật xoay 5-27° khi nhả.
"""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp


def min_jerk(Ta, Tb, w):
    """Nội suy min-jerk giữa hai pose 4x4 (vị trí tuyến tính, hướng slerp), w trong [0, 1]."""
    w = float(np.clip(w, 0.0, 1.0)); w = 10 * w ** 3 - 15 * w ** 4 + 6 * w ** 5
    T = np.eye(4); T[:3, 3] = (1 - w) * Ta[:3, 3] + w * Tb[:3, 3]
    T[:3, :3] = Slerp([0, 1], Rot.from_matrix([Ta[:3, :3], Tb[:3, :3]]))(w).as_matrix()
    return T


def grip_spans(g):
    """Các đoạn khép [bắt đầu, kết thúc] (bước) của lịch gripper."""
    e = np.flatnonzero(np.diff(np.r_[0, (np.asarray(g) > 0.5).astype(int), 0]))
    return [(int(a), int(b) - 1) for a, b in zip(e[::2], e[1::2])]


class PalmTail:
    """PALM gắn ở ĐUÔI DemoDiffusion cho MỘT lần cầm (cách A2 + công thức mang vật của README palm_reproduce mục 5.4).
    Nhận pose vào E_in(t) (= E_m của DemoDiffusion, hoặc đầu ra của PalmTail lần cầm trước) và thay bằng E'(t):
      t < t_b                 : E' = E_in                                  (X tự đi)
      t_b <= t < t_p          : min-jerk từ E_in tới điểm chờ Pre = T_g lùi PRE m dọc -trục tiếp cận
      t_p <= t < t_a          : tiến thẳng từ Pre vào T_g
      t_a <= t <= t_c         : đứng ở T_g, gripper mở; khép đúng t_c (lịch khép của demo, cùng t_g với X)
      t_c .. t_c + N_CLOSE    : khép tại chỗ (như sim_replay của PALM: khép xong mới mang)
      + N_CATCH               : min-jerk sang công thức mang vật (không mất đoạn nhấc X làm trong lúc khép)
      đang cầm                : E' = E_in(t) E_in(t_c)^-1 T_g   (gripper gắn cứng vào chuyển động của X)
      nhả                     : khi X ra lệnh mở 2 bước liền: ReleaseGuard giữ yên/rút; ở đây vẫn mang theo N_KEEP
                                bước rồi hoà về E_in trong N_BACK bước."""
    PRE, N_BLEND, N_APP, N_DWELL, N_CLOSE, N_CATCH, N_KEEP, N_BACK = 0.08, 12, 10, 4, 8, 6, 30, 10

    def __init__(self, g, t_c, t_min=0):
        self.Tg = np.array(g["T_tcp_robot"], float)
        self.Pre = self.Tg.copy(); self.Pre[:3, 3] -= self.Tg[:3, 2] * self.PRE
        self.t_c = int(t_c)
        self.t_a = self.t_c - self.N_DWELL; self.t_p = self.t_a - self.N_APP; self.t_b = max(t_min, self.t_p - self.N_BLEND)
        self.E_c = None; self.t_rel = None; self.n_open = 0

    def __call__(self, t, E_in, x_grip, g_in):
        if t < self.t_b:
            return E_in, g_in
        if t < self.t_p:
            return min_jerk(E_in, self.Pre, (t - self.t_b + 1) / (self.t_p - self.t_b + 1)), 0.0
        if t < self.t_a:
            return min_jerk(self.Pre, self.Tg, (t - self.t_p + 1) / (self.t_a - self.t_p)), 0.0
        if t < self.t_c:
            return self.Tg, 0.0
        if self.E_c is None:
            self.E_c = E_in.copy()                        # mốc gắn cứng = E_in(t_c) (W(t) W(t_g)^-1 T_g của PALM)
        carry = E_in @ np.linalg.inv(self.E_c) @ self.Tg
        k = t - self.t_c
        if self.t_rel is None:
            if k < self.N_CLOSE:                          # khép tại chỗ, chưa nhấc
                E = self.Tg
            else:                                         # đuổi kịp chuyển động X đã làm trong lúc khép, rồi gắn cứng
                E = min_jerk(self.Tg, carry, (k - self.N_CLOSE + 1) / self.N_CATCH)
            self.n_open = self.n_open + 1 if (x_grip < 0.5 and k >= self.N_CLOSE) else 0
            if self.n_open < 2:
                return E, 1.0
            self.t_rel = t
        k = t - self.t_rel                                # đã nhả: mang theo thêm N_KEEP bước rồi hoà về E_in
        return (carry if k < self.N_KEEP else min_jerk(carry, E_in, (k - self.N_KEEP + 1) / self.N_BACK)), 0.0


class PalmChain:
    """Nhiều lần cầm: các PalmTail nối tiếp, E' = tail_K(... tail_1(E_m)). Lần cầm sau rẽ từ đầu ra của lần trước
    (không nhảy). Delta = E_m^-1 E' để đưa trạng thái về hệ của X khi hỏi Pi-0."""

    def __init__(self, grasps, t_closes):
        self.tails = []
        for g, t_c in zip(grasps, t_closes):
            t_min = (self.tails[-1].t_c + PalmTail.N_CLOSE + PalmTail.N_CATCH) if self.tails else 0
            self.tails.append(PalmTail(g, t_c, t_min=t_min))
        self.Delta = np.eye(4)

    def __call__(self, t, E_m, x_grip):
        E, g = E_m, x_grip
        for tl in self.tails:
            E, g = tl(t, E, x_grip, g)
        self.Delta = np.linalg.inv(E_m) @ E
        return E, g


class ReleaseGuard:
    """Khâu thả (cả DD và DD + PALM, mọi lần nhả): khi lệnh kẹp chuyển đóng -> mở (2 bước liền, lọc nhiễu của Pi-0):
      open : cánh tay ĐỨNG YÊN (runner khoá cứng lệnh khớp khi `hold` = True), gripper mở theo dốc 0,6 s; chờ tới khi
             khớp ngón đo được đã mở hết (< OPEN_TOL hành trình) thêm N_SETTLE bước
      ret  : rút thẳng RET m dọc -trục tiếp cận trong N_RET bước
      join : hoà về quỹ đạo đang chạy trong N_JOIN bước, rồi đặt lại cho lần nhả sau."""
    OPEN_TOL, N_SETTLE, N_MAX, RET, N_RET, N_JOIN = 0.05, 3, 45, 0.08, 8, 10

    def __init__(self):
        self.events = []
        self.reset()

    def reset(self):
        self.phase, self.k, self.n_closed, self.n_zero, self.n_ok = None, 0, 0, 0, 0
        self.Tf = self.post = None

    @property
    def hold(self):
        return self.phase == "open"

    def __call__(self, t, T, g, q_grip_frac, T_last):
        if self.phase is None:
            if g > 0.5:
                self.n_closed += 1; self.n_zero = 0
                return T, g
            self.n_zero += 1
            if self.n_closed < 4:                         # chưa từng cầm: để nguyên
                return T, g
            if self.n_zero < 2:                           # 1 bước mở lẻ: giữ kẹp (lọc nhiễu)
                return T, 1.0
            self.phase, self.k, self.Tf = "open", 0, T_last.copy()
            self.post = self.Tf.copy(); self.post[:3, 3] -= self.Tf[:3, 2] * self.RET
            self.events.append(dict(t_release=t))
        if self.phase == "open":
            self.k += 1
            self.n_ok = self.n_ok + 1 if float(np.max(np.abs(q_grip_frac))) < self.OPEN_TOL else 0
            if self.n_ok >= self.N_SETTLE or self.k >= self.N_MAX:
                self.events[-1].update(t_open=t, open_steps=self.k, opened=self.n_ok >= self.N_SETTLE)
                self.phase, self.k = "ret", 0
            return self.Tf, 0.0
        if self.phase == "ret":
            self.k += 1
            Tr = min_jerk(self.Tf, self.post, self.k / self.N_RET)     # tính TRƯỚC khi đổi pha (lỗi giật 8 cm, 02/12)
            if self.k >= self.N_RET:
                self.phase, self.k = "join", 0
            return Tr, 0.0
        if self.phase == "join":
            self.k += 1
            Tj = min_jerk(self.post, T, self.k / self.N_JOIN)
            if self.k >= self.N_JOIN:
                self.reset()                              # sẵn sàng cho lần nhả sau
            return Tj, 0.0
        return T, g
