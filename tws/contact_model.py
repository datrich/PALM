"""Mo hinh sinh truong cham: backbone PointNet++ (thuan PyTorch, chay ca Windows va Linux) + hai dau.

  M1 (ContactM1): du doan truc tiep truong 3 kenh (ngon cai / ngon khac / long ban tay) tren tung diem; loss focal BCE
     + soft Dice tung kenh (diem chạm chi chiem ~9-15%).
  M2 (ContactM2): diffusion co dieu kien tren truong 3 kenh cua tung diem (DDPM du doan nhieu, lich cosine T buoc, sinh
     bang DDIM). Mot vat co nhieu cach cam dung: M2 sinh K mau, M1 chi tra ve trung binh.
Dieu kien toan cuc c: bo ma hoa tap TWS (DeepSets tren mau wrench + huong trong luc) + dac trung toan cuc (co dang ty),
dua vao moi tang FP bang FiLM; M2 cong them nhung buoc thoi gian.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


NPOINT = (512, 256, 64, 16)                 # so tam cua 4 tang SA


# ------------------------------------------------------------------ phep toan diem
def fps(xyz: torch.Tensor, m: int) -> torch.Tensor:
    """Lay mau xa nhat (B, N, 3) -> chi so (B, m). Diem dau = diem xa trong tam nhat, nen ket qua khong phu thuoc thu
    tu diem (mang bat bien hoan vi)."""
    B, N, _ = xyz.shape
    idx = torch.zeros(B, m, dtype=torch.long, device=xyz.device)
    dist = torch.full((B, N), float("inf"), device=xyz.device)
    far = ((xyz - xyz.mean(1, keepdim=True)) ** 2).sum(-1).argmax(-1)
    ar = torch.arange(B, device=xyz.device)
    for i in range(m):
        idx[:, i] = far
        d = ((xyz - xyz[ar, far][:, None]) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        far = dist.argmax(-1)
    return idx


def gather(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x (B, N, C), idx (B, ...) -> (B, ..., C)."""
    B = x.shape[0]
    flat = idx.reshape(B, -1)
    out = torch.gather(x, 1, flat[..., None].expand(-1, -1, x.shape[-1]))
    return out.reshape(*idx.shape, x.shape[-1])


def ball_query(xyz: torch.Tensor, new: torch.Tensor, r: float, k: int) -> torch.Tensor:
    """k lang gieng gan nhat trong ban kinh r (thieu thi lap lai lang gieng gan nhat) -> (B, m, k)."""
    d = torch.cdist(new, xyz)
    k = min(k, xyz.shape[1])
    dk, ik = d.topk(k, dim=-1, largest=False)
    return torch.where(dk <= r, ik, ik[..., :1].expand_as(ik))


class SA(nn.Module):
    """Set abstraction: m tam (FPS), nhom trong ban kinh r, MLP chung, max pool."""

    def __init__(self, m: int, r: float, k: int, cin: int, mlp: list[int]):
        super().__init__()
        self.m, self.r, self.k = m, r, k
        layers, c = [], cin + 3
        for h in mlp:
            layers += [nn.Conv2d(c, h, 1), nn.GroupNorm(8, h), nn.GELU()]
            c = h
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz, feat, idx=None):
        """idx: chi so FPS tinh truoc (B, m) tu worker nap du lieu (contact_data.fps_levels); None thi tinh tren GPU
        (vong lap Python ~80 ms / buoc: nghen chinh khi huan luyen)."""
        m = min(self.m, xyz.shape[1])
        new = gather(xyz, fps(xyz, m) if idx is None else idx)
        nb = ball_query(xyz, new, self.r, self.k)
        g = torch.cat([(gather(xyz, nb) - new[:, :, None]) / self.r, gather(feat, nb)], -1)   # (B, m, k, C)
        return new, self.mlp(g.permute(0, 3, 1, 2)).amax(-1).transpose(1, 2)


class FP(nn.Module):
    """Feature propagation: noi suy 3 lang gieng nghich dao khoang cach + noi tat + MLP, FiLM theo dieu kien c."""

    def __init__(self, cin: int, mlp: list[int], c_dim: int):
        super().__init__()
        layers, c = [], cin
        for h in mlp:
            layers += [nn.Conv1d(c, h, 1), nn.GroupNorm(8, h), nn.GELU()]
            c = h
        self.mlp = nn.Sequential(*layers)
        self.film = nn.Linear(c_dim, 2 * c)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, xyz1, xyz2, f1, f2, c):
        d, i = torch.cdist(xyz1, xyz2).topk(min(3, xyz2.shape[1]), dim=-1, largest=False)
        w = 1.0 / (d + 1e-8)
        w = w / w.sum(-1, keepdim=True)
        up = (gather(f2, i) * w[..., None]).sum(2)
        h = self.mlp(torch.cat([up, f1], -1).transpose(1, 2))
        a, b = self.film(c).chunk(2, -1)
        return (h * (1 + a[..., None]) + b[..., None]).transpose(1, 2)


class TWSEnc(nn.Module):
    """DeepSets tren mau TWS (B, S, 9) co mat na -> (B, d)."""

    def __init__(self, d: int = 128):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(9, 64), nn.GELU(), nn.Linear(64, 128), nn.GELU())
        self.rho = nn.Sequential(nn.Linear(256, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, x, mask):
        h = self.phi(x)
        m = mask[..., None]
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        mx = torch.where(m > 0, h, torch.full_like(h, -1e4)).amax(1)
        mx = torch.where(mask.sum(1, keepdim=True) > 0, mx, torch.zeros_like(mx))
        return self.rho(torch.cat([mean, mx], -1))


class Backbone(nn.Module):
    """PointNet++ phan doan (4 SA + 4 FP), dau ra dac trung tung diem (B, N, out)."""

    def __init__(self, cin: int, c_dim: int, width: int = 1, radii=(0.03, 0.06, 0.12, 0.24), npoint=NPOINT):
        super().__init__()
        w = lambda x: int(x * width)  # noqa: E731
        self.sa = nn.ModuleList([
            SA(npoint[0], radii[0], 32, cin, [w(32), w(32), w(64)]),
            SA(npoint[1], radii[1], 32, w(64), [w(64), w(64), w(128)]),
            SA(npoint[2], radii[2], 32, w(128), [w(128), w(128), w(256)]),
            SA(npoint[3], radii[3], 16, w(256), [w(256), w(256), w(512)])])
        self.fp = nn.ModuleList([
            FP(w(512) + w(256), [w(256), w(256)], c_dim),
            FP(w(256) + w(128), [w(256), w(256)], c_dim),
            FP(w(256) + w(64), [w(256), w(128)], c_dim),
            FP(w(128) + cin, [w(128), w(128)], c_dim)])
        self.out_dim = w(128)

    def forward(self, xyz, feat, c, fps_idx=None):
        xs, fs = [xyz], [feat]
        ids = [None] * len(self.sa)
        if fps_idx is not None:                     # (B, sum m_k): chi so tung tang, tuong doi voi tang truoc
            n, o = xyz.shape[1], 0
            for j, sa in enumerate(self.sa):
                m = min(sa.m, n)
                ids[j], o, n = fps_idx[:, o:o + m], o + m, m
        for sa, i in zip(self.sa, ids):
            x, f = sa(xs[-1], fs[-1], i)
            xs.append(x)
            fs.append(f)
        h = fs[-1]
        for j, fp in enumerate(self.fp):
            lvl = len(self.sa) - 1 - j
            h = fp(xs[lvl], xs[lvl + 1], fs[lvl], h, c)
        return h


class Cond(nn.Module):
    """Dieu kien toan cuc: TWS (neu dung) + dac trung toan cuc -> c."""

    def __init__(self, glob_dim: int, use_tws: bool, c_dim: int = 128):
        super().__init__()
        self.use_tws = use_tws
        self.tws = TWSEnc(c_dim) if use_tws else None
        self.glob = nn.Linear(glob_dim, c_dim) if glob_dim else None
        self.c_dim = c_dim

    def forward(self, b):
        c = torch.zeros(b["pts"].shape[0], self.c_dim, device=b["pts"].device)
        if self.tws is not None:
            c = c + self.tws(b["tws"], b["tws_mask"])
        if self.glob is not None:
            c = c + self.glob(b["glob"])
        return c


def point_input(b) -> torch.Tensor:
    return torch.cat([b["pts"], b["feat"]], -1)


# ------------------------------------------------------------------ ham mat mat GWS (ke_hoach_huan_luyen.md 4.4)
W_PART = (1.0, 1.0, 0.5)                    # ngon cai, ngon khac, long ban tay (= wrench.W_FINGER / W_PALM)


def gws_primitives(pts, nrm, L, mu: float = 0.5, n_edges: int = 8):
    """Wrench canh non ma sat tai moi diem (B, N, K, 6), giong wrench.primitives: luc phap tuyen 1 huong vao vat
    (phap tuyen ngoai nrm), mo men chia L. pts quanh goc G (= khoi tam uoc luong), L (B,)."""
    nin = -F.normalize(nrm, dim=-1)
    kw = dict(device=pts.device, dtype=pts.dtype)
    ex = torch.tensor([1.0, 0, 0], **kw).expand_as(nin)
    ey = torch.tensor([0, 1.0, 0], **kw).expand_as(nin)
    a = torch.where(nin[..., :1].abs() < 0.9, ex, ey)
    t1 = F.normalize(torch.cross(nin, a, dim=-1), dim=-1)
    t2 = torch.cross(nin, t1, dim=-1)
    th = 2 * math.pi * torch.arange(n_edges, **kw) / n_edges
    f = nin[..., None, :] + mu * (th.cos()[:, None] * t1[..., None, :] + th.sin()[:, None] * t2[..., None, :])
    tau = torch.cross(pts[..., None, :].expand_as(f), f, dim=-1) / L[:, None, None, None]
    return torch.cat([f, tau], -1)


def gws_support(U, prim, c):
    """Ham tua GWS h(u) = sum_i c_i max(0, max_k u . w_ik); U (B, D, 6), prim (B, N, K, 6), c (B, N) -> (B, D)."""
    s = torch.einsum("bdj,bnkj->bdnk", U, prim).amax(-1).clamp(min=0)
    return (s * c[:, None, :]).sum(-1)


def gws_terms(b, yhat, n_dirs: int = 64):
    """Hai thanh phan (moi mau, (B,)) so GWS cua truong du doan voi tay nguoi, chuan hoa theo tong cong suat:
      cov  : muc phu cac wrench quan sat (tws_ref). w thuoc GWS(f) <=> u . w <= f h(u) moi huong u, nen muc phu cua w
             la lambda(w) = min_u h(u) / (u . w) tren cac huong u . w > 0.1 (lambda* cua tung wrench, kieu
             Li - Sastry; uoc luong tren n_dirs huong ngau nhien). Phat khi lambda cua cach cam du doan kem tay nguoi.
             (Chi xet h doc DUNG huong w la chua du: mot diem cham mot ben van co h > 0 theo huong "day len".)
      shape: khop hinh dang GWS voi nhan that tren cung cac huong (cach cam khac cho nhung tuong duong ve luc khong
             bi phat)."""
    prim = gws_primitives(b["pts"].float(), b["feat"][..., :3].float(), b["L"].float())
    wp = torch.tensor(W_PART, device=yhat.device)
    cp, cg = (yhat.float() * wp).sum(-1), (b["y"].float() * wp).sum(-1)
    B = yhat.shape[0]

    def nh(U, c):
        return gws_support(U, prim, c) / c.sum(-1, keepdim=True).clamp(min=1e-3)

    # mau ma phan nhin thay khong co diem cham GT nao (tay cham phia khuat): GWS GT = 0 -> bo qua, neu khong chuan hoa
    # chia cho ~0 lam loss phat no (thu nghiem 15/11: loss 3764 o buoc 1050 voi trong so 2)
    valid = (cg.sum(-1) > 0.5).float()
    U = F.normalize(torch.randn(B, n_dirs, 6, device=yhat.device), dim=-1)
    hp, hg = nh(U, cp), nh(U, cg).detach()
    shape = (hp - hg).abs().mean(-1) / hg.mean(-1).clamp(min=0.05) * valid
    Wd = F.normalize(b["tws_ref"].float(), dim=-1)
    uw = torch.einsum("bdj,bsj->bds", U, Wd)
    ok = uw > 0.1
    big = torch.full_like(uw, 1e6)
    lp = torch.where(ok, hp[..., None] / uw.clamp(min=0.1), big).amin(1)          # (B, S)
    lg = torch.where(ok, hg[..., None] / uw.clamp(min=0.1), big).amin(1)
    m = b["tws_ref_mask"].float() * (lg < 1e5).float() * valid[:, None]
    lp, lg = lp.clamp(max=1e3), lg.clamp(max=1e3)
    mean_lg = ((lg * m).sum(-1) / m.sum(-1).clamp(min=1)).clamp(min=0.05)
    cov = ((lg - lp).clamp(min=0) * m).sum(-1) / m.sum(-1).clamp(min=1) / mean_lg
    return cov, shape


def gws_weighted(model, b, yhat, w=None):
    """Tong co trong so cua hai thanh phan GWS (0 neu tat); w (B,) trong so tung mau (M2: theo muc nhieu)."""
    wc, ws, nd = getattr(model, "gws", (0.0, 0.0, 64))
    if wc == 0 and ws == 0:
        return yhat.new_zeros(())
    cov, shape = gws_terms(b, yhat, nd)
    t = wc * cov + ws * shape
    return (t * w).sum() / w.sum().clamp(min=1e-6) if w is not None else t.mean()


# ------------------------------------------------------------------ M1
def focal_bce(logit, y, gamma: float = 2.0):
    p = torch.sigmoid(logit)
    ce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    pt = p * y + (1 - p) * (1 - y)
    return ((1 - pt) ** gamma * ce).mean()


def soft_dice(p, y, eps: float = 1.0):
    inter = (p * y).sum(1)
    return (1 - (2 * inter + eps) / (p.sum(1) + y.sum(1) + eps)).mean()


class ContactM1(nn.Module):
    def __init__(self, feat_dim: int, glob_dim: int, use_tws: bool, width: float = 1.0, c_dim: int = 128):
        super().__init__()
        self.cond = Cond(glob_dim, use_tws, c_dim)
        self.net = Backbone(3 + feat_dim, c_dim, width)
        self.head = nn.Sequential(nn.Linear(self.net.out_dim, 64), nn.GELU(), nn.Linear(64, 3))

    def forward(self, b):
        h = self.net(b["pts"], point_input(b), self.cond(b), b.get("fps_idx"))
        return self.head(h)                                          # logit (B, N, 3)

    def loss(self, b):
        logit = self(b)
        p = torch.sigmoid(logit)
        return focal_bce(logit, b["y"]) * 10 + soft_dice(p, b["y"]) + gws_weighted(self, b, p)

    @torch.no_grad()
    def predict(self, b, k: int = 1, **_):
        return torch.sigmoid(self(b))[:, None]                       # (B, 1, N, 3)


# ------------------------------------------------------------------ M2
def cosine_alpha_bar(T: int, s: float = 0.008) -> torch.Tensor:
    t = torch.linspace(0, T, T + 1)
    ab = torch.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2
    return (ab / ab[0])[1:].clamp(1e-5, 1.0)


class ContactM2(nn.Module):
    """Diffusion tren x0 = 2 y - 1 (B, N, 3); mang khu nhieu du doan epsilon."""

    def __init__(self, feat_dim: int, glob_dim: int, use_tws: bool, width: float = 1.0, c_dim: int = 128,
                 T: int = 100):
        super().__init__()
        self.T = T
        self.cond = Cond(glob_dim, use_tws, c_dim)
        self.temb = nn.Sequential(nn.Linear(128, c_dim), nn.GELU(), nn.Linear(c_dim, c_dim))
        self.net = Backbone(3 + feat_dim + 3, c_dim, width)
        self.head = nn.Sequential(nn.Linear(self.net.out_dim, 64), nn.GELU(), nn.Linear(64, 3))
        self.register_buffer("ab", cosine_alpha_bar(T))

    def eps(self, b, xt, t, c0):
        f = torch.arange(64, device=xt.device)
        e = t[:, None].float() * torch.exp(-math.log(1e4) * f / 64)[None]
        c = c0 + self.temb(torch.cat([e.sin(), e.cos()], -1))
        return self.head(self.net(b["pts"], torch.cat([point_input(b), xt], -1), c, b.get("fps_idx")))

    def loss(self, b):
        x0 = b["y"] * 2 - 1
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        ab = self.ab[t][:, None, None]
        e = torch.randn_like(x0)
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * e
        eh = self.eps(b, xt, t, self.cond(b))
        out = F.mse_loss(eh, e)
        if getattr(self, "gws", (0.0, 0.0, 64))[:2] != (0.0, 0.0):    # GWS tren x0 du doan, trong so = alpha_bar
            y0 = (((xt - (1 - ab).sqrt() * eh) / ab.sqrt()).clamp(-1, 1) + 1) / 2
            out = out + gws_weighted(self, b, y0, self.ab[t])
        return out

    @torch.no_grad()
    def predict(self, b, k: int = 8, steps: int = 20, generator: torch.Generator | None = None,
                noise: torch.Tensor | None = None):
        """DDIM (eta = 0), k mau moi doan -> (B, k, N, 3) trong [0, 1]. noise (B * k, N, 3): nhieu khoi dau cho san
        (vd sinh rieng theo tung doan de ket qua khong phu thuoc thu tu / lo)."""
        B, N = b["pts"].shape[:2]
        c0 = self.cond(b)
        bb = {kk: v.repeat_interleave(k, 0) for kk, v in b.items()}
        c0 = c0.repeat_interleave(k, 0)
        x = noise.to(c0.device, c0.dtype) if noise is not None else \
            torch.randn(B * k, N, 3, device=c0.device, generator=generator)
        ts = torch.linspace(self.T - 1, 0, steps, device=c0.device).long()
        for j, t in enumerate(ts):
            ab = self.ab[t]
            e = self.eps(bb, x, t.repeat(B * k), c0)
            x0 = ((x - (1 - ab).sqrt() * e) / ab.sqrt()).clamp(-1, 1)
            ab2 = self.ab[ts[j + 1]] if j + 1 < len(ts) else torch.tensor(1.0, device=x.device)
            x = ab2.sqrt() * x0 + (1 - ab2).sqrt() * e
        return ((x0 + 1) / 2).clamp(0, 1).view(B, k, N, 3)


def build(model: str, feat_dim: int, glob_dim: int, use_tws: bool, width: float = 1.0,
          gws=(0.0, 0.0, 64)) -> nn.Module:
    """gws = (trong so phu huong wrench quan sat, trong so khop hinh dang GWS, so huong ngau nhien).
    model = "affnet": 3D AffordanceNet DGCNN hoc tren nhan cua ta (tws/baseline_affnet.py; chi dung xyz)."""
    if model == "affnet":
        from tws.baseline_affnet import AffNetOurs
        m = AffNetOurs()
        m.gws = tuple(gws)
        return m
    m = (ContactM1 if model == "m1" else ContactM2)(feat_dim, glob_dim, use_tws, width)
    m.gws = tuple(gws)
    return m
