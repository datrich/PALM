"""Huan luyen / danh gia mo hinh sinh truong cham (M1, M2) co checkpoint (ke_hoach_huan_luyen.md muc 7).

    python -m tws.train_contact splits                                   # tao splits_1tay.json (mot lan, co dinh)
    python -m tws.train_contact train --model m1 --ladder A2 --fold 0 --seed 0 [--steps 30000] [--name ...]
    python -m tws.train_contact eval  --name <run>                       # danh gia tap test bang ckpt tot nhat

Checkpoint (runs/<ten>/):
  ckpt_last.pt / ckpt_prev.pt : trong so, EMA, optimizer, scheduler, buoc, (epoch, vi tri trong hoan vi epoch), trang
                                thai ngau nhien Python / NumPy / torch / CUDA, bam config. Ghi qua file tam + os.replace.
                                Luu moi --ckpt-min phut, moi --ckpt-every buoc, khi dung (file STOP, Ctrl+C, SIGTERM).
  ckpt_best.pt                : EMA tot nhat theo val.
  Chay lai DUNG lenh: tu tiep tuc tu ckpt_last (ket qua giong chay lien mot mach: du lieu cua moi buoc sinh tu
  (seed, epoch, chi so)). Config khac bam: dung lai va bao; --fresh de bo checkpoint.
  Tam dung: tao file runs/<ten>/STOP (vd de nhuong GPU cho Isaac) -> luu roi thoat ma 3; chay lai de tiep tuc.
  heartbeat.json cap nhat moi 50 buoc (phat hien treo); log.jsonl: loss, lr, toc do, ket qua val.
  Danh gia test: tung doan ghi ngay vao eval_test.partial.jsonl (flush + fsync), bi ngat thi chay lai de tiep tuc.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tws import build as B
from tws import contact_data as D
from tws import contact_metrics as CM
from tws import contact_model as CMod
from tws import contact_physics as PH
from tws import gripper_bridge as GB

RUNS = B.ROOT / "contact_runs"
NO_HASH = ("workers", "ckpt_min", "ckpt_every", "eval_every", "n_val", "device", "name",   # khong anh huong ket qua
           "phys_workers")
DATA_ADDED = dict(n_views=1, n_views_min=1)             # them 15/11 (nhieu view); gia tri mac dinh = hanh vi cu
CFG_ADDED = dict(gws_cov=0.0, gws_shape=0.0, gws_dirs=64,   # them 15/11 (ham mat mat GWS); mac dinh = tat
                 opt="adamw",                                # them 16/11 (baseline ContactDB dung SGD)
                 clip=1.0, lr_min=0.0)                       # them 25/11 (baseline AffNet: khong cat gradient, eta_min)
MULTI = ("m2", "cdb")              # mo hinh cho K gia thuyet moi doan (M2: K mau DDIM; ContactDB: K thanh vien)


@dataclass
class TrainCfg:
    model: str = "m1"
    ladder: str = "A2"
    fold: int = 0
    seed: int = 0
    datasets: tuple = ("taco", "arctic", "hot3d")
    steps: int = 30000
    batch: int = 16
    lr: float = 1e-3
    wd: float = 1e-4
    warmup: int = 500
    ema: float = 0.999
    width: float = 1.0
    amp: str = "bf16"                        # bf16 | none
    deterministic: bool = False
    k_eval: int = 8                          # M2: so mau moi doan khi danh gia test
    k_val: int = 4
    ddim_steps: int = 20
    gws_cov: float = 0.0                     # ham mat mat GWS (4.4): phu huong wrench quan sat
    gws_shape: float = 0.0                   #                        khop hinh dang GWS voi nhan that
    gws_dirs: int = 64
    opt: str = "adamw"                       # adamw | sgd (momentum 0.9; baseline ContactDB)
    clip: float = 1.0                        # cat chuan gradient (0 = khong cat; baseline AffNet)
    lr_min: float = 0.0                      # lr cuoi cua cosine (tuyet doi; baseline AffNet eta_min 1e-3)
    data: dict = field(default_factory=lambda: asdict(D.DataCfg()))
    # khong vao bam:
    workers: int = 6
    ckpt_min: float = 10.0
    ckpt_every: int = 2000
    eval_every: int = 2000
    n_val: int = 400
    device: str = "cuda"
    name: str = ""
    phys_workers: int = 0                    # so tien trinh tinh do do vat ly khi danh gia test (0: tuan tu)

    def hash(self, split_hash: str = "") -> str:
        d = {k: v for k, v in asdict(self).items() if k not in NO_HASH}
        d["split"] = split_hash
        # khoa them sau (mac dinh cu) khong vao bam -> lan chay cu van tiep tuc duoc tu checkpoint
        d["data"] = {k: v for k, v in d["data"].items() if not (k in DATA_ADDED and v == DATA_ADDED[k])}
        d = {k: v for k, v in d.items() if not (k in CFG_ADDED and v == CFG_ADDED[k])}
        return f"{zlib.crc32(json.dumps(d, sort_keys=True, default=str).encode()):08x}"

    def data_cfg(self) -> D.DataCfg:
        return D.DataCfg(**{**self.data, "ladder": self.ladder})


def code_version() -> str:
    """Commit git + bam noi dung tws/*.py (code chua commit van truy vet duoc)."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        head = "?"
    h = 0
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h = zlib.crc32(p.read_bytes(), h)
    return f"{head}+{h:08x}"


# ------------------------------------------------------------------ sampler tat dinh, tiep tuc duoc
def next_pos(epoch: int, pos: int, n: int, batch: int) -> tuple[int, int]:
    pos += batch
    if pos + batch > n:
        return epoch + 1, 0
    return epoch, pos


class Batches:
    """Lo (epoch, i) vo han bat dau tu (epoch0, pos0); hoan vi moi epoch tu (seed, epoch). Bo lo cuoi le."""

    def __init__(self, n: int, batch: int, seed: int, epoch0: int = 0, pos0: int = 0):
        self.n, self.batch, self.seed, self.epoch0, self.pos0 = n, batch, seed, epoch0, pos0

    def perm(self, e: int) -> np.ndarray:
        return np.random.default_rng([self.seed, 99, e]).permutation(self.n)

    def __iter__(self):
        e, p = self.epoch0, self.pos0
        while True:
            pm = self.perm(e)
            yield [(e, int(i)) for i in pm[p:p + self.batch]]
            e, p = next_pos(e, p, self.n, self.batch)


# ------------------------------------------------------------------ checkpoint
def atomic_save(obj, path: Path):
    """File tam + fsync + os.replace: du lieu xuong dia TRUOC khi doi ten, nen may treo / mat dien (PC 5090 tung bi)
    khong de lai checkpoint cut cut mang ten that."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        torch.save(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def read_partial(part: Path, log=print) -> list[dict]:
    """Doc <tag>.partial.jsonl. Dong CUOI cut cut (mat dien giua luc ghi) -> cat bo khoi file roi tiep tuc; dong hong o
    giua -> dung (khong tu sua)."""
    if not part.exists():
        return []
    raw = part.read_bytes()
    lines = raw.split(b"\n")
    rows, good = [], 0
    for k, x in enumerate(lines):
        if not x.strip():
            good += len(x) + 1
            continue
        try:
            rows.append(json.loads(x.decode("utf8")))
            good += len(x) + 1
        except (json.JSONDecodeError, UnicodeDecodeError):
            if any(y.strip() for y in lines[k + 1:]):
                raise SystemExit(f"{part}: dong {k + 1} hong o giua file -> kiem tay")
            log(f"CANH BAO: {part.name} co dong cuoi cut cut ({len(x)} byte) -> bo, tinh lai doan do")
            with open(part, "r+b") as fh:
                fh.truncate(min(good, len(raw)))
            return rows
    if raw and not raw.endswith(b"\n"):                     # dong cuoi du nhung mat "\n": ghi noi se dinh dong
        with open(part, "ab") as fh:
            fh.write(b"\n")
    return rows


def rng_state() -> dict:
    s = dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state())
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s: dict):
    """Trang thai RNG phai la ByteTensor tren CPU: torch.load(map_location=cuda) chuyen chung sang GPU va
    torch.set_rng_state bao loi (gap 15/11 khi chay tiep tren 4090) -> luon dua ve CPU."""
    random.setstate(s["py"])
    np.random.set_state(s["np"])
    torch.set_rng_state(s["torch"].cpu())
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in s["cuda"]])


class Stopper:
    """Dung an toan: file STOP trong thu muc chay, Ctrl+C, SIGTERM / SIGBREAK."""

    def __init__(self, run: Path):
        self.run, self.flag = run, False
        for s in ("SIGINT", "SIGTERM", "SIGBREAK"):
            if hasattr(signal, s):
                try:
                    signal.signal(getattr(signal, s), self._h)
                except ValueError:                   # khong o luong chinh (vd trong test)
                    pass

    def _h(self, *_):
        self.flag = True

    def __call__(self) -> bool:
        return self.flag or (self.run / "STOP").exists()


def lr_lambda(cfg: TrainCfg):
    def f(step):
        if step < cfg.warmup:
            return (step + 1) / cfg.warmup
        c = 0.5 * (1 + math.cos(math.pi * min(1.0, (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup))))
        if cfg.lr_min:                        # cosine toi lr_min (nhu CosineAnnealingLR eta_min); 0 = cong thuc cu
            m = cfg.lr_min / cfg.lr
            return m + (1 - m) * c
        return c
    return f


def to_dev(b: dict, dev) -> dict:
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


# ------------------------------------------------------------------ huan luyen
def make_model(cfg: TrainCfg) -> torch.nn.Module:
    dc = cfg.data_cfg()
    return CMod.build(cfg.model, dc.feat_dim(), dc.glob_dim(), dc.flags["tws"], cfg.width,
                      (cfg.gws_cov, cfg.gws_shape, cfg.gws_dirs))


def train(cfg: TrainCfg, run: Path, train_set, val_set=None, split_hash: str = "", fresh: bool = False,
          max_steps: int | None = None, log=print) -> dict:
    """Vong huan luyen. max_steps: dung som sau so buoc nay (de test ngat / tiep tuc). Tra ve trang thai cuoi."""
    run.mkdir(parents=True, exist_ok=True)
    h = cfg.hash(split_hash)
    cfile = run / "config.json"
    if cfile.exists() and not fresh:
        old = json.loads(cfile.read_text(encoding="utf8"))
        if old.get("hash") != h:
            raise SystemExit(f"config khac lan chay truoc ({old.get('hash')} != {h}) trong {run}: dung --fresh "
                             "de bo checkpoint, hoac dat --name khac")
    if fresh:
        for p in run.glob("ckpt_*.pt"):
            p.unlink()
        for f in ("log.jsonl", "heartbeat.json", "TRAINED", "DONE"):     # log cu doi ten, khong ghi noi
            if (run / f).exists():
                os.replace(run / f, run / f"{f}.old")
    cfile.write_text(json.dumps(dict(hash=h, split=split_hash, code=code_version(), cfg=asdict(cfg)), indent=1,
                                default=str), encoding="utf8")
    if cfg.device != "cpu" and not torch.cuda.is_available():     # khong lui ve CPU lang le (vd GPU rot khoi bus)
        raise SystemExit("GPU khong san sang (torch.cuda.is_available() = False): kiem tra nvidia-smi; "
                         "checkpoint van con, chay lai lenh cu sau khi GPU on dinh")
    dev = torch.device(cfg.device)
    if cfg.deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    model = make_model(cfg).to(dev)
    ema = make_model(cfg).to(dev)
    ema.load_state_dict(model.state_dict())
    ema.requires_grad_(False)
    opt = (torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9, weight_decay=cfg.wd) if cfg.opt == "sgd"
           else torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(cfg))
    st = dict(step=0, epoch=0, pos=0, best=-1.0, trained_s=0.0)
    last = run / "ckpt_last.pt"
    if last.exists() and not fresh:
        ck, src = None, None
        for p in (last, run / "ckpt_prev.pt"):                # ckpt_last hong (mat dien) -> lui ve ckpt_prev
            if not p.exists():
                continue
            try:
                ck, src = torch.load(p, map_location=dev, weights_only=False), p
                break
            except Exception as e:                          # noqa: BLE001 (file cut: EOF / zip / pickle)
                log(f"CANH BAO: khong doc duoc {p.name} ({type(e).__name__}: {e})")
        if ck is None:
            raise SystemExit(f"ckpt_last va ckpt_prev trong {run} deu khong doc duoc: kiem tra tay (khong tu xoa)")
        if ck["hash"] != h:
            raise SystemExit(f"checkpoint {src} co bam {ck['hash']} != {h}")
        if src != last:                                     # giu file hong de xem, khong de save() day no sang prev
            bad = run / f"ckpt_last.hong_{time.strftime('%Y%m%d_%H%M%S')}.pt"
            os.replace(last, bad)
            log(f"tiep tuc tu ckpt_prev.pt; ckpt_last hong doi ten thanh {bad.name}")
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        st = ck["state"]
        set_rng_state(ck["rng"])
        bp = run / "ckpt_best.pt"                           # ckpt_best co the moi hon checkpoint vua nap
        if bp.exists():
            try:
                bv = torch.load(bp, map_location="cpu", weights_only=False).get("val")
                if bv is not None and bv > st["best"]:
                    st["best"] = float(bv)
            except Exception as e:                          # noqa: BLE001
                log(f"CANH BAO: ckpt_best.pt khong doc duoc ({type(e).__name__}); se ghi lai o lan val tiep theo")
                os.replace(bp, run / f"ckpt_best.hong_{time.strftime('%Y%m%d_%H%M%S')}.pt")
                st["best"] = -1.0
        log(f"tiep tuc tu buoc {st['step']} (epoch {st['epoch']}, vi tri {st['pos']})")

    def save(path=last):
        if path == last and last.exists():
            os.replace(last, run / "ckpt_prev.pt")
        atomic_save(dict(hash=h, model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                         sched=sched.state_dict(), state=dict(st), rng=rng_state(), cfg=asdict(cfg)), path)

    stop = Stopper(run)
    loader = torch.utils.data.DataLoader(
        train_set, batch_sampler=Batches(len(train_set), cfg.batch, cfg.seed, st["epoch"], st["pos"]),
        collate_fn=D.collate, num_workers=cfg.workers, persistent_workers=cfg.workers > 0,
        prefetch_factor=4 if cfg.workers > 0 else None, pin_memory=dev.type == "cuda",
        generator=torch.Generator().manual_seed(cfg.seed))    # bo sinh rieng: tao iterator khong ton RNG chung
                                                               # (neu khong, chay tiep tu checkpoint lech RNG cua M2)
    amp = dev.type == "cuda" and cfg.amp == "bf16"
    end = cfg.steps if max_steps is None else min(cfg.steps, st["step"] + max_steps)
    t_ck, t0, s0, run_loss, n_loss = time.time(), time.time(), st["step"], 0.0, 0
    logf = open(run / "log.jsonl", "a", encoding="utf8")
    status = "done"
    it = iter(loader)
    while st["step"] < end:
        b = to_dev(next(it), dev)
        model.train()
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            loss = model.loss(b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
        opt.step()
        sched.step()
        with torch.no_grad():                     # EMA khoi dong dan: decay = min(ema, (1 + buoc) / (10 + buoc))
            dec = min(cfg.ema, (1 + st["step"]) / (10 + st["step"]))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - dec)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        st["step"] += 1
        st["epoch"], st["pos"] = next_pos(st["epoch"], st["pos"], len(train_set), cfg.batch)
        run_loss += float(loss.detach())
        n_loss += 1
        if st["step"] % 50 == 0 or st["step"] == end:
            sps = (st["step"] - s0) / max(time.time() - t0, 1e-9)
            rec = dict(step=st["step"], epoch=st["epoch"], loss=run_loss / n_loss, lr=sched.get_last_lr()[0],
                       steps_per_s=round(sps, 3), time=time.strftime("%Y-%m-%d %H:%M:%S"),
                       gpu_mb=int(torch.cuda.max_memory_allocated() / 2 ** 20) if dev.type == "cuda" else 0)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            (run / "heartbeat.json").write_text(json.dumps(rec), encoding="utf8")
            run_loss, n_loss = 0.0, 0
        if val_set is not None and cfg.eval_every and st["step"] % cfg.eval_every == 0:
            m = evaluate(ema, val_set, cfg, dev, k=cfg.k_val, limit=cfg.n_val)
            score = float(np.nanmean(m["f1_20_best" if "f1_20_best" in m else "f1_20"]))
            logf.write(json.dumps(dict(step=st["step"], val_f1_20=score, val_n=len(m))) + "\n")
            logf.flush()
            if score > st["best"]:
                st["best"] = score
                atomic_save(dict(hash=h, ema=ema.state_dict(), step=st["step"], val=score, cfg=asdict(cfg)),
                            run / "ckpt_best.pt")
            log(f"  buoc {st['step']}: val f1_20 {score:.3f} (tot nhat {st['best']:.3f})")
        if (time.time() - t_ck > cfg.ckpt_min * 60 or st["step"] % cfg.ckpt_every == 0 or st["step"] == end):
            st["trained_s"] += time.time() - t_ck
            save()
            t_ck = time.time()
        if stop():
            st["trained_s"] += time.time() - t_ck
            save()
            status = "paused"
            log(f"dung o buoc {st['step']} (da luu checkpoint); chay lai lenh cu de tiep tuc")
            break
    logf.close()
    if st["step"] >= cfg.steps:
        if not (run / "ckpt_best.pt").exists():
            atomic_save(dict(hash=h, ema=ema.state_dict(), step=st["step"], val=None, cfg=asdict(cfg)),
                        run / "ckpt_best.pt")
        (run / "TRAINED").write_text(json.dumps(dict(step=st["step"], best_val=st["best"])), encoding="utf8")
    return dict(status=status, **st, model=model, ema=ema)


# ------------------------------------------------------------------ danh gia
def episode_noise(name: str, seed: int, k: int, n: int) -> torch.Tensor:
    """Nhieu khoi dau DDIM rieng cho tung doan (theo ten + seed): mau sinh ra khong phu thuoc thu tu doan, kich thuoc
    lo hay viec danh gia bi ngat roi chay tiep."""
    g = torch.Generator().manual_seed(zlib.crc32(f"{seed}/{name}".encode()))
    return torch.randn(k, n, 3, generator=g)


def _physics_job(a):
    return PH.physics_metrics(*a)


def _matched_job(a):
    return PH.physics_matched(*a)


def _twof_job(a):
    return PH.physics_2f(*a)


def _bridge_job(a):
    return GB.bridge(*a)


# che do do do tu pred_test: (ten file ket qua, dau xong, ham, can them hat giong theo doan)
PHYS_MODES = {"full": ("eval_test", "DONE", _physics_job, False),
              "matched": ("eval_matched", "MATCHED_DONE", _matched_job, True),
              "2f": ("eval_2f", "TWOF_DONE", _twof_job, True),
              "bridge": ("eval_bridge", "BRIDGE_DONE", _bridge_job, True)}


@torch.no_grad()
def evaluate(model, ds, cfg: TrainCfg, dev, k: int = 1, limit: int | None = None, start: int = 0,
             partial: Path | None = None, done: set | None = None, phys_workers: int = 0) -> pd.DataFrame:
    """Moi doan mot dong do do. partial: ghi tung doan (flush + fsync) va bo qua doan trong `done`.
    phys_workers > 0: do do vat ly (quy hoach tuyen tinh, CPU) chay song song tren nhieu tien trinh, theo nhom doan.
    Ket qua giong het chay tuan tu (cung dinh nghia, cung du lieu)."""
    from concurrent.futures import ProcessPoolExecutor
    model.eval()
    n = len(ds) if limit is None else min(len(ds), limit)
    idx = [i for i in range(start, n) if done is None or Path(ds.paths[i]).stem not in done]
    rows = []
    fp = open(partial, "a", encoding="utf8") if partial is not None else None
    phys = getattr(ds, "extras", False)
    pool = ProcessPoolExecutor(phys_workers) if phys and phys_workers > 0 else None
    bs = max(1, cfg.batch // max(1, k))
    group = max(bs, 4 * phys_workers) if pool else bs
    try:
        for g0 in range(0, len(idx), group):
            gidx, out, jobs = idx[g0:g0 + group], [], []
            for j in range(0, len(gidx), bs):
                chunk = gidx[j:j + bs]
                items = [ds[i] for i in chunk]
                b = to_dev(D.collate(items), dev)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda" and cfg.amp == "bf16"):
                    if cfg.model in MULTI:
                        noise = torch.cat([episode_noise(Path(ds.paths[i]).stem, cfg.seed, k, b["pts"].shape[1])
                                           for i in chunk]).to(dev)
                        p = model.predict(b, k=k, steps=cfg.ddim_steps, noise=noise)
                    else:
                        p = model.predict(b)
                p, pts, y = p.float().cpu().numpy(), b["pts"].cpu().numpy(), b["y"].cpu().numpy()
                for r, i in enumerate(chunk):
                    out.append(dict(ds.meta_of(i), **CM.sample_metrics(pts[r], p[r], y[r])))
                    if phys:                               # do do vat ly (CPU, quy hoach tuyen tinh)
                        it = items[r]
                        jobs.append((pts[r].astype(np.float64), it["feat"][:, :3].astype(np.float64),
                                     p[r].astype(np.float64), y[r].astype(np.float64), it["tws_full"], it["L"]))
            if phys:
                res = list(pool.map(_physics_job, jobs)) if pool else [_physics_job(a) for a in jobs]
                for row, ph in zip(out, res):
                    row.update(ph)
            for row in out:
                rows.append(row)
                if fp is not None:
                    fp.write(json.dumps(row, default=float) + "\n")
            if fp is not None:
                fp.flush()
                os.fsync(fp.fileno())
    finally:
        if pool:
            pool.shutdown()
        if fp is not None:
            fp.close()
    return pd.DataFrame(rows)


def eval_test(run: Path, log=print) -> pd.DataFrame:
    c = json.loads((run / "config.json").read_text(encoding="utf8"))
    cfg = TrainCfg(**{k: tuple(v) if k == "datasets" else v for k, v in c["cfg"].items()})
    dev = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    ck = torch.load(run / "ckpt_best.pt", map_location=dev, weights_only=False)
    model = make_model(cfg).to(dev)
    model.load_state_dict(ck["ema"])
    ep = D.episodes(cfg.datasets)
    sp = D.load_splits()
    te = D.select(ep, sp, cfg.fold, "test")
    ds = D.ContactSet(te["path"].tolist(), cfg.data_cfg(), cfg.seed, train=False, extras=True)
    part = run / "eval_test.partial.jsonl"
    prev = read_partial(part, log)
    if prev:
        log(f"tiep tuc danh gia: {len(prev)} doan da xong")
    df = evaluate(model, ds, cfg, dev, k=cfg.k_eval if cfg.model in MULTI else 1, partial=part,
                  done={r["file"] for r in prev}, phys_workers=cfg.phys_workers)
    df = pd.concat([pd.DataFrame(prev), df], ignore_index=True)
    df.to_csv(run / "eval_test.csv", index=False)
    part.unlink(missing_ok=True)
    return df


# ------------------------------------------------------------------ tach danh gia: du doan (GPU) / do do (CPU may khac)
SHARD = 64


def load_run(run: Path, dev):
    c = json.loads((run / "config.json").read_text(encoding="utf8"))
    cfg = TrainCfg(**{k: tuple(v) if k == "datasets" else v for k, v in c["cfg"].items()})
    ep = D.episodes(cfg.datasets)
    te = D.select(ep, D.load_splits(), cfg.fold, "test")
    return cfg, te["path"].tolist()


def item_hash(it: dict) -> int:
    return zlib.crc32(np.ascontiguousarray(it["pts"], np.float32).tobytes())


@torch.no_grad()
def shard_ok(f: Path, n: int) -> bool:
    """Goi pred_test doc duoc day du va co dung n doan (file cut sau mat dien -> False)."""
    try:
        with np.load(f, allow_pickle=False) as z:
            return len(z["names"]) == len(z["hashes"]) == len(z["preds"]) == n
    except Exception:                                       # noqa: BLE001
        return False


def predict_test(run: Path, log=print, limit: int = 0):
    """GPU: du doan tren tap test bang ckpt tot nhat -> pred_test/<so>.npz moi goi SHARD doan: ten doan, bam diem dau
    vao (de may khac kiem dung mau), du doan float16 (n, K, N, 3). Goi da co thi bo qua (checkpoint)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, paths = load_run(run, dev)
    paths = paths[:limit] if limit else paths
    ck = torch.load(run / "ckpt_best.pt", map_location=dev, weights_only=False)
    model = make_model(cfg).to(dev)
    model.load_state_dict(ck["ema"])
    model.eval()
    ds = D.ContactSet(paths, cfg.data_cfg(), cfg.seed, train=False)
    k = cfg.k_eval if cfg.model in MULTI else 1
    out = run / "pred_test"
    out.mkdir(exist_ok=True)
    bs = max(1, cfg.batch // k)
    for s0 in range(0, len(ds), SHARD):
        f = out / f"{s0 // SHARD:04d}.npz"
        if f.exists():
            if shard_ok(f, min(SHARD, len(ds) - s0)):
                continue
            bad = f.with_name(f"{f.stem}.hong_{time.strftime('%Y%m%d_%H%M%S')}")    # khong khop glob [0-9]*.npz
            os.replace(f, bad)
            log(f"  goi {f.name} khong doc duoc / thieu doan -> doi ten {bad.name}, du doan lai")
        names, hashes, preds = [], [], []
        for j in range(s0, min(s0 + SHARD, len(ds)), bs):
            chunk = list(range(j, min(j + bs, s0 + SHARD, len(ds))))
            items = [ds[i] for i in chunk]
            b = to_dev(D.collate(items), dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda" and cfg.amp == "bf16"):
                if cfg.model in MULTI:
                    noise = torch.cat([episode_noise(Path(paths[i]).stem, cfg.seed, k, b["pts"].shape[1])
                                       for i in chunk]).to(dev)
                    p = model.predict(b, k=k, steps=cfg.ddim_steps, noise=noise)
                else:
                    p = model.predict(b)
            preds.append(p.float().clamp(0, 1).cpu().numpy().astype(np.float16))   # uint8 qua tho: lat diem sat nguong
            names += [Path(paths[i]).stem for i in chunk]
            hashes += [item_hash(it) for it in items]
        tmp = out / f".{s0 // SHARD:04d}.tmp"                  # an khoi glob [0-9]*.npz cua ben doc
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, names=np.array(names), hashes=np.array(hashes, np.int64),
                                preds=np.concatenate(preds))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, f)
        log(f"  du doan {min(s0 + SHARD, len(ds))}/{len(ds)}")
    (run / "PRED_DONE").write_text(json.dumps(dict(n=len(ds), k=k, shards=len(list(out.glob("[0-9]*.npz"))))),
                                   encoding="utf8")


def physics_test(run: Path, workers: int = 8, log=print, limit: int = 0, mode: str = "full") -> pd.DataFrame:
    """CPU: tu pred_test/ tinh do do truong cham + do do vat ly (song song) -> eval_test.csv, DONE. Dung lai tung mau
    (tat dinh, trung tung bit giua PC / 3060 / 4090, da kiem 15/11) va kiem bam diem dau vao. Checkpoint: moi doan
    xong ghi vao eval_test.partial.jsonl, chay lai thi bo qua.
    mode (PHYS_MODES): "full" -> eval_test.csv, DONE; "matched" = can so diem GT (PH.physics_matched) ->
    eval_matched.csv, MATCHED_DONE; "2f" = 2 ma kep kieu gripper (PH.physics_2f) -> eval_2f.csv, TWOF_DONE. Cac moc
    ngau nhien co hat giong theo ten doan nen tat dinh."""
    from concurrent.futures import ProcessPoolExecutor
    cfg, paths = load_run(run, torch.device("cpu"))
    paths = paths[:limit] if limit else paths
    ds = D.ContactSet(paths, cfg.data_cfg(), cfg.seed, train=False, extras=True)
    pos = {Path(p).stem: i for i, p in enumerate(paths)}
    tag, mark, job, seeded = PHYS_MODES[mode]
    part = run / f"{tag}.partial.jsonl"
    prev = read_partial(part, log)
    done = {r["file"] for r in prev}
    if prev:
        log(f"tiep tuc: {len(prev)} doan da xong")
    rows = list(prev)
    with open(part, "a", encoding="utf8") as fp, ProcessPoolExecutor(max(1, workers)) as pool:
        for f in sorted((run / "pred_test").glob("[0-9]*.npz")):
            z = np.load(f)
            todo = [j for j, nm in enumerate(z["names"]) if str(nm) not in done]
            if not todo:
                continue
            metas, jobs = [], []
            for j in todo:
                i = pos[str(z["names"][j])]
                it = ds[i]
                if item_hash(it) != int(z["hashes"][j]) & 0xFFFFFFFF:
                    raise SystemExit(f"mau {z['names'][j]} dung lai KHAC luc du doan (bam diem): dung lai")
                p = z["preds"][j].astype(np.float32)
                a = (it["pts"].astype(np.float64), it["feat"][:, :3].astype(np.float64), p.astype(np.float64),
                     it["y"].astype(np.float64), it["tws_full"], it["L"])
                if seeded:
                    metas.append(dict(ds.meta_of(i)))
                    jobs.append(a + (zlib.crc32(str(z["names"][j]).encode()),))
                else:
                    metas.append(dict(ds.meta_of(i), **CM.sample_metrics(it["pts"], p, it["y"])))
                    jobs.append(a)
            for row, ph in zip(metas, pool.map(job, jobs)):
                row.update(ph)
                rows.append(row)
                fp.write(json.dumps(row, default=float) + "\n")
            fp.flush()
            os.fsync(fp.fileno())
            log(f"  {f.name}: {len(rows)} doan")
    df = pd.DataFrame(rows)
    df.to_csv(run / f"{tag}.csv", index=False)
    part.unlink(missing_ok=True)
    (run / mark).write_text(summary(df).to_json(), encoding="utf8")
    return df


def summary(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if df[c].dtype.kind == "f" and c not in ("resting",)]
    return df.groupby("dataset")[cols].mean().round(3)


# ------------------------------------------------------------------ CLI
def low_priority():
    """Windows: uu tien BELOW_NORMAL cho tien trinh (va tien trinh con ke thua) de may van muot khi huan luyen."""
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)


def main():
    low_priority()
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["splits", "train", "eval", "predict", "physics", "physics_matched", "physics_2f",
                                    "physics_bridge"],
                    help="predict: du doan tap test (GPU) -> pred_test/; physics: do do tu pred_test (CPU, may khac); "
                         "physics_matched: do do vat ly can so diem GT -> eval_matched.csv; "
                         "physics_2f: 2 ma kep kieu gripper -> eval_2f.csv; "
                         "physics_bridge: cau noi gripper theo kinematic (2F-85, Hand-E, 2F-140) -> eval_bridge.csv")
    ap.add_argument("--name", default="")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--force", action="store_true", help="splits: ghi de file chia tap da co")
    ap.add_argument("--no-test", action="store_true", help="chay thu: bo qua danh gia tap test sau huan luyen")
    for f, v in asdict(TrainCfg()).items():
        if f in ("data", "name", "datasets"):
            continue
        if isinstance(v, bool):
            ap.add_argument(f"--{f.replace('_', '-')}", action="store_true", default=v)
        else:
            ap.add_argument(f"--{f.replace('_', '-')}", type=type(v), default=v)
    ap.add_argument("--datasets", nargs="+", default=list(TrainCfg().datasets))
    for f, v in asdict(D.DataCfg()).items():
        typ = (lambda s: s.lower() in ("1", "true", "yes", "co")) if isinstance(v, bool) else type(v)
        ap.add_argument(f"--data-{f.replace('_', '-')}", type=typ, default=None)
    a = ap.parse_args()
    if a.cmd == "splits":
        if D.SPLIT_FILE.exists() and not a.force:
            print(f"{D.SPLIT_FILE} da co (bam {D.load_splits()['hash']}); --force de tao lai")
            return
        sp = D.make_splits(D.episodes())
        D.SPLIT_FILE.write_text(json.dumps(sp, indent=1, ensure_ascii=False), encoding="utf8")
        print(f"XONG {len(sp['fold'])} vat, bam {sp['hash']}")
        return
    data = asdict(D.DataCfg(ladder=a.ladder))
    data.update({f: getattr(a, f"data_{f}") for f in data if getattr(a, f"data_{f}") is not None})
    cfg = TrainCfg(**{f: (tuple(a.datasets) if f == "datasets" else data if f == "data" else getattr(a, f, v))
                      for f, v in asdict(TrainCfg()).items() if f != "name"})
    cfg.name = a.name or f"{cfg.model}_{cfg.ladder}_f{cfg.fold}_s{cfg.seed}"
    run = RUNS / cfg.name
    if a.cmd == "eval":
        df = eval_test(run)
        print(summary(df).to_string())
        return
    if a.cmd == "predict":
        predict_test(run, log=lambda s: print(s, flush=True))
        print("XONG du doan", flush=True)
        return
    if a.cmd in ("physics", "physics_matched", "physics_2f", "physics_bridge"):
        df = physics_test(run, workers=a.phys_workers or 8, log=lambda s: print(s, flush=True),
                          mode={"physics": "full", "physics_matched": "matched", "physics_2f": "2f",
                                "physics_bridge": "bridge"}[a.cmd])
        print(summary(df).to_string(), flush=True)
        return
    sp = D.load_splits()
    ep = D.episodes(cfg.datasets)
    dc = cfg.data_cfg()
    tr = D.ContactSet(D.select(ep, sp, cfg.fold, "train")["path"].tolist(), dc, cfg.seed, train=True)
    va = D.ContactSet(D.select(ep, sp, cfg.fold, "val")["path"].tolist(), dc, cfg.seed, train=False)
    print(f"{cfg.name}: huan luyen {len(tr)} doan, val {len(va)}, bam {cfg.hash(sp['hash'])}", flush=True)
    r = train(cfg, run, tr, va, sp["hash"], fresh=a.fresh, log=lambda s: print(s, flush=True))
    if r["status"] == "paused":
        sys.exit(3)
    if a.no_test:
        print("XONG (bo qua danh gia test)", flush=True)
        return
    df = eval_test(run, log=lambda s: print(s, flush=True))
    s = summary(df)
    print(s.to_string(), flush=True)
    (run / "DONE").write_text(s.to_json(), encoding="utf8")


if __name__ == "__main__":
    main()
