"""Du lieu cho mo hinh sinh truong cham (ke_hoach_huan_luyen.md): chia fold theo vat, augment, dac trung tung diem.

Moi mau = mot doan MOT TAY (inputs_1tay/, tws/inputs.py --subset 1tay). Dau vao chi gom dai luong robot do duoc:
  diem nhin thay co nhieu D435 (1 view), phap tuyen UOC LUONG tu chinh diem nhieu (PCA k diem gan, dinh huong ve camera),
  [A1] do cao tren mat do + co dang ty, goc dat o khoi tam uoc luong, [A2] TWS (mau wrench + huong trong luc), [A3] vung
  tac dong, [A4] mot phan diem cham demo. KHONG co ID vat, ten dataset, ten task (test chong ro ri trong tests/).
Nhan: truong cham cua tay dang cam (ngon cai / ngon khac / long ban tay) tai chinh cac diem dau vao.
Ngau nhien cua moi mau sinh tu (seed, epoch, chi so) -> chay lai / tiep tuc tu checkpoint cho dung cung du lieu.
"""
from __future__ import annotations

import json
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from tws import inputs as I

ROOT_IN = I.SUBSET_OUT["1tay"]
SPLIT_FILE = ROOT_IN / "splits_1tay.json"
LADDER = {                                   # thang ablation dau vao
    "A0": dict(origin="centroid", support=False, tws=False, act=False, demo=False),
    "A1": dict(origin="est", support=True, tws=False, act=False, demo=False),
    "A2": dict(origin="est", support=True, tws=True, act=False, demo=False),
    "A3": dict(origin="est", support=True, tws=True, act=True, demo=False),
    "A4": dict(origin="est", support=True, tws=True, act=True, demo=True),
}
ALLOWED = ("pts", "feat", "y", "tws", "tws_mask", "glob", "fps_idx",   # key duy nhat dua vao mang / loss
           "tws_ref", "tws_ref_mask", "L")   # chi cho ham mat mat GWS (khong vao mang)
NPOINT = (512, 256, 64, 16)                  # = contact_model.NPOINT (test kiem tra trung)


@dataclass
class DataCfg:
    ladder: str = "A2"
    n_points: int = 2048
    n_tws: int = 64
    views: str = "all"                       # all | virt | ego
    noise: bool = True
    normals: str = "est"                     # est | gt
    knn: int = 16
    demo_frac: float = 0.3                   # A4: ti le diem cham GT (y > 0.2) dua vao lam "demo"
    n_views: int = 1                         # so view ghep (danh gia); 3 la chinh tu 15/11 (1 view chi thay ~33% vat)
    n_views_min: int = 1                     # huan luyen: so view ngau nhien trong [n_views_min, n_views]

    @property
    def flags(self) -> dict:
        return LADDER[self.ladder]

    def feat_dim(self) -> int:
        f = self.flags
        return 3 + int(f["support"]) + int(f["act"]) + 3 * int(f["demo"])   # phap tuyen + ...

    def glob_dim(self) -> int:
        return 1 if self.flags["support"] else 0


# ------------------------------------------------------------------ chia tap
def group_of(row) -> str:
    """Vat de chia fold: mesh (TACO, HOT3D), ten vat (ARCTIC: top + bottom la mot vat)."""
    return f"arctic/{row['object']}" if row["dataset"] == "arctic" else str(row["mesh"])


def make_splits(ep: pd.DataFrame, n_fold: int = 5, val_frac: float = 0.1, seed: int = 0) -> dict:
    """5 fold theo vat, chia rieng trong tung dataset roi gop; trong moi fold, val = ~val_frac so vat huan luyen."""
    fold, val = {}, {str(f): [] for f in range(n_fold)}
    for ds in sorted(ep["dataset"].unique()):
        objs = sorted({group_of(r) for _, r in ep[ep["dataset"] == ds].iterrows()})
        rng = np.random.default_rng([seed, zlib.crc32(ds.encode())])
        for i, o in enumerate(rng.permutation(objs)):
            fold[o] = i % n_fold
        for f in range(n_fold):
            tr = sorted(o for o in objs if fold[o] != f)
            k = max(1, int(round(val_frac * len(tr)))) if len(tr) > 2 else 0
            val[str(f)] += sorted(rng.permutation(tr)[:k].tolist())
    sp = dict(n_fold=n_fold, val_frac=val_frac, seed=seed, fold=fold, val=val)
    sp["hash"] = f"{zlib.crc32(json.dumps(sp, sort_keys=True).encode()):08x}"
    return sp


def load_splits(path: Path = SPLIT_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf8"))


def episodes(datasets=("taco", "arctic", "hot3d"), root: Path = ROOT_IN) -> pd.DataFrame:
    ep = pd.read_csv(root / "episodes.csv")
    ep = ep[ep["dataset"].isin(datasets) & (ep["error"].isna() if "error" in ep else True)].copy()
    ep["group"] = [group_of(r) for _, r in ep.iterrows()]
    ep["path"] = [str(root / d / f"{f}.npz") for d, f in zip(ep["dataset"], ep["file"])]
    return ep.reset_index(drop=True)


def select(ep: pd.DataFrame, sp: dict, fold: int, part: str) -> pd.DataFrame:
    """part: train | val | test."""
    f = ep["group"].map(sp["fold"])
    val = set(sp["val"][str(fold)])
    if part == "test":
        m = f == fold
    elif part == "val":
        m = (f != fold) & ep["group"].isin(val)
    else:
        m = (f != fold) & ~ep["group"].isin(val)
    return ep[m].reset_index(drop=True)


# ------------------------------------------------------------------ dac trung
def estimate_normals(q: np.ndarray, cam: np.ndarray, k: int = 16) -> np.ndarray:
    """Phap tuyen PCA tu k diem gan (diem nhieu, nhu robot uoc luong tu anh depth), dinh huong ve phia camera."""
    k = min(k, len(q))
    _, nb = cKDTree(q).query(q, k=k)
    nb = nb.reshape(len(q), -1)
    X = q[nb] - q[nb].mean(1, keepdims=True)
    _, vec = np.linalg.eigh(np.einsum("nki,nkj->nij", X, X))
    n = vec[:, :, 0]
    n *= np.where(((cam - q) * n).sum(1) < 0, -1.0, 1.0)[:, None]
    return n.astype(np.float32)


def fps_np(x: np.ndarray, m: int) -> np.ndarray:
    """Lay mau xa nhat, cung thuat toan voi contact_model.fps (diem dau = xa trong tam nhat)."""
    x = np.ascontiguousarray(x, np.float32)
    xt = np.ascontiguousarray(x.T)                       # (3, N): tru theo hang nhanh hon
    d = np.full(len(x), np.inf, np.float32)
    t, diff = np.empty_like(d), np.empty_like(d)
    idx = np.empty(m, np.int64)
    far = int(((x - x.mean(0)) ** 2).sum(1).argmax())
    for i in range(m):
        idx[i] = far
        np.subtract(xt[0], xt[0, far], out=diff)
        np.multiply(diff, diff, out=t)
        for k in (1, 2):
            np.subtract(xt[k], xt[k, far], out=diff)
            t += diff * diff
        np.minimum(d, t, out=d)
        far = int(d.argmax())
    return idx


def fps_levels(x: np.ndarray, npoint=NPOINT) -> np.ndarray:
    """Chi so FPS cua cac tang SA, moi tang tuong doi voi tap diem cua tang truoc, noi lai (sum m_k,). Tinh trong
    worker nap du lieu (CPU) thay cho vong lap Python tren GPU."""
    out, cur = [], x.astype(np.float32)
    for m in npoint:
        i = fps_np(cur, min(m, len(cur)))
        out.append(i)
        cur = cur[i]
    return np.concatenate(out)


def cam_center(X: np.ndarray) -> np.ndarray:
    """Tam camera trong G tu G -> camera (4x4)."""
    return -X[:3, :3].T @ X[:3, 3]


class ContactSet:
    """Tap mau cho torch DataLoader (pickle duoc cho worker tren Windows). train=True: augment ngau nhien theo
    (seed, epoch, i); train=False: co dinh theo ten doan (view, goc quay, nhieu) de danh gia tai lap."""

    def __init__(self, paths: list[str], cfg: DataCfg, seed: int = 0, train: bool = True, extras: bool = False):
        """extras: them tws_full (moi mau TWS, cung he voi pts) va L cho do do vat ly (khong vao mang)."""
        self.paths, self.cfg, self.seed, self.train, self.epoch = list(paths), cfg, seed, train, 0
        self.extras = extras

    def __len__(self):
        return len(self.paths)

    def set_epoch(self, e: int):
        self.epoch = e

    def rng(self, i: int, epoch: int | None = None) -> np.random.Generator:
        if self.train:
            return np.random.default_rng([self.seed, self.epoch if epoch is None else epoch, i])
        return np.random.default_rng([10_000 + self.seed, zlib.crc32(Path(self.paths[i]).stem.encode())])

    def views_of(self, d: dict) -> list[int]:
        names = d["meta"]["views"]
        allv = [i for i, n in enumerate(names) if self.cfg.views == "all" or n.startswith(self.cfg.views)]
        return allv or list(range(len(names)))

    def __getitem__(self, key) -> dict:
        """key = i, hoac (epoch, i) tu sampler cua vong huan luyen (worker khong can biet epoch hien tai)."""
        epoch, i = key if isinstance(key, tuple) else (None, key)
        c, fl, rng = self.cfg, self.cfg.flags, self.rng(i, epoch)
        d = I.load(self.paths[i])
        resting = bool(d["meta"]["resting"])
        if c.n_views > 1:
            d, idx, q, nrm = self._multi_view(d, rng, fl, resting)
        else:                                     # 1 view: giu nguyen duong cu (lan chay cu tiep tuc dung du lieu)
            vs = [v for v in self.views_of(d) if d["vis"][v].sum() >= 32] or self.views_of(d)
            v = int(rng.choice(vs))
            if fl["origin"] == "est":             # goc G = khoi tam uoc luong (extrude khi ty ban, hull neu khong)
                ce = d["com_est"][v]
                for j in ((2, 1, 0) if resting else (1, 0)):
                    if np.isfinite(ce[j]).all():
                        d = I.shift_origin(d, ce[j])
                        break
            elif fl["origin"] == "centroid":      # A0: chi hinh hoc, goc = trong tam diem nhin thay
                m = d["vis"][v]
                if m.any():
                    d = I.shift_origin(d, d["pts"][m].mean(0))
            d = I.rotate_z(d, float(rng.uniform(0, 2 * np.pi)))
            if c.noise:
                idx, q = I.noisy_view(d, v, rng)
            else:
                idx = np.flatnonzero(d["vis"][v])
                q = d["pts"][idx]
            if len(idx) < 8:                      # gan nhu khong thay gi: dung diem GT nhin thay
                idx = np.flatnonzero(d["vis"][v]) if d["vis"][v].any() else np.arange(len(d["pts"]))
                q = d["pts"][idx]
            cam = cam_center(d["cam_X"][v].astype(np.float64))
            nrm = estimate_normals(q.astype(np.float64), cam, c.knn) if c.normals == "est" else d["nrm"][idx]
        sel = rng.choice(len(idx), c.n_points, replace=len(idx) < c.n_points)
        idx, q, nrm = idx[sel], q[sel].astype(np.float32), nrm[sel]
        y = d["y"][idx].astype(np.float32)
        feat = [nrm]
        if fl["support"]:
            feat.append((q[:, 2:3] - d["meta"]["support_z"]).astype(np.float32))
        if fl["act"]:
            a = d["act"][idx].astype(np.float32) if "act" in d else np.zeros(len(idx), np.float32)
            feat.append(a[:, None])
        if fl["demo"]:                            # A4: mot phan diem cham thay duoc trong demo
            seen = (y.max(1) > 0.2) & (rng.random(len(y)) < c.demo_frac)
            feat.append(np.where(seen[:, None], y, 0.0).astype(np.float32))
        out = dict(pts=q, feat=np.concatenate(feat, 1).astype(np.float32), y=y,
                   glob=np.array([float(resting)] if fl["support"] else [], np.float32), fps_idx=fps_levels(q))
        n = len(d["tws"])
        if fl["tws"]:
            j = rng.choice(n, c.n_tws, replace=n < c.n_tws) if n else np.zeros(0, int)
            tw = np.zeros((c.n_tws, 9), np.float32)
            mk = np.zeros(c.n_tws, np.float32)
            if n:
                tw[:] = np.c_[d["tws"][j] / 9.81, d["g_dir"][j]]
                mk[:] = 1.0
            out.update(tws=tw, tws_mask=mk)
        else:
            out.update(tws=np.zeros((c.n_tws, 9), np.float32), tws_mask=np.zeros(c.n_tws, np.float32))
            j = rng.choice(n, c.n_tws, replace=n < c.n_tws) if n else np.zeros(0, int)   # boc moi o CUOI: khong doi du lieu cu
        ref = np.zeros((c.n_tws, 6), np.float32)          # wrench quan sat (tham chieu GWS), cung he voi pts
        if n:
            ref[:] = d["tws"][j]
        out.update(tws_ref=ref, tws_ref_mask=np.full(c.n_tws, float(n > 0), np.float32),
                   L=np.float32(d["meta"]["L"]))
        if self.extras:
            out.update(tws_full=d["tws"].astype(np.float64), L=float(d["meta"]["L"]))
        return out

    def _multi_view(self, d: dict, rng: np.random.Generator, fl: dict, resting: bool):
        """Ghep k view (huan luyen: k ngau nhien trong [n_views_min, n_views]; danh gia: k = n_views co dinh theo ten
        doan). Moi view: nhieu D435 rieng, phap tuyen uoc luong theo camera cua view do (nhu robot ghep nhieu anh
        depth); diem thay o nhieu view lay o view dau. Khoi tam uoc luong tu phan nhin thay da ghep."""
        c = self.cfg
        vs = [v for v in self.views_of(d) if d["vis"][v].sum() >= 32] or self.views_of(d)
        k = int(rng.integers(min(c.n_views_min, c.n_views), c.n_views + 1)) if self.train else c.n_views
        V = [int(v) for v in rng.choice(vs, min(k, len(vs)), replace=False)]
        union = d["vis"][V].any(0)
        if fl["origin"] == "est" and union.any():
            ce = I.com_estimates(d["pts"][union].astype(np.float64), float(d["meta"]["support_z"]), resting)
            for j in ((2, 1, 0) if resting else (1, 0)):
                if np.isfinite(ce[j]).all():
                    d = I.shift_origin(d, ce[j])
                    break
        elif fl["origin"] == "centroid" and union.any():
            d = I.shift_origin(d, d["pts"][union].mean(0))
        d = I.rotate_z(d, float(rng.uniform(0, 2 * np.pi)))
        seen = np.zeros(len(d["pts"]), bool)
        ids, qs, ns = [], [], []
        for v in V:
            if c.noise:
                idx, q = I.noisy_view(d, v, rng)
            else:
                idx = np.flatnonzero(d["vis"][v])
                q = d["pts"][idx]
            if len(idx) < 8:
                continue
            cam = cam_center(d["cam_X"][v].astype(np.float64))
            n = estimate_normals(q.astype(np.float64), cam, c.knn) if c.normals == "est" else d["nrm"][idx]
            keep = ~seen[idx]
            seen[idx] = True
            ids.append(idx[keep])
            qs.append(q[keep])
            ns.append(n[keep])
        if not ids:                               # gan nhu khong thay gi: dung diem GT nhin thay
            idx = np.flatnonzero(union) if union.any() else np.arange(len(d["pts"]))
            return d, idx, d["pts"][idx], d["nrm"][idx]
        return d, np.concatenate(ids), np.concatenate(qs), np.concatenate(ns)

    def meta_of(self, i: int) -> dict:
        """Thong tin de phan tich ket qua (KHONG dua vao mang)."""
        m = json.loads(str(np.load(self.paths[i])["meta"]))
        return dict(file=Path(self.paths[i]).stem, dataset=m["dataset"], task=m["task"], object=m["object"],
                    resting=m["resting"])


def collate(batch: list[dict]) -> dict:
    import torch
    return {k: torch.as_tensor(np.stack([b[k] for b in batch])) for k in ALLOWED if k in batch[0]}


def cfg_dict(c: DataCfg) -> dict:
    return asdict(c)
