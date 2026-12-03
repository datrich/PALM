"""Nhan dien vat can tuong tac (ten vat dang van ban + vat tay se cham) va mask cua no theo thoi gian, tu RGB-D 4 camera.
Thay mask GT trong pipeline pose vat (palm.sim.eval_objpose --mask_src). Chay tren env gsam (palm/sim/setup_gsam.sh).

B1 ung vien, khung dau (vat dung yen): Grounding DINO (HF IDEA-Research/grounding-dino-base) voi 2 cau: ten vat (vd
   "white mug.") va cau chung "object." -> hop moi camera -> SAM 2.1 (anh) -> mask -> diem 3D (do sau D435 co nhieu) ->
   gom giua cac camera theo tam 3D (< MERGE_M) -> gia thuyet: diem 3D, diem khop ten (max diem hop cua cau ten), so camera.
   --hand_filter (anh co tay): bo ung vien la chinh tay / cang tay va cat diem tay khoi mask, theo be mat tay DU DOAN
   khung dau (kiem 3D, HAND_R).
B2 chon vat: co du lieu tay (21 khop the gioi moi khung, vd palm.sim.fit_mano) -> gia thuyet bi tay CHAM dau tien (mot khop
   cach dam diem cua no <= TOUCH_M trong >= TOUCH_RUN khung lien tiep) va co diem khop ten >= TEXT_MIN; khong gia thuyet
   nao vua cham vua khop ten -> gia thuyet cham dau tien; khong co cham -> diem khop ten cao nhat.
B3 mask theo thoi gian: SAM 2.1 video moi camera, khoi tao bang mask khung dau cua gia thuyet duoc chon (camera khong co ->
   chieu diem 3D, kiem che khuat bang do sau -> hop -> SAM 2 anh), lan truyen het doan.
Cham (chi de bao cao, khong dung khi chay): dung vat neu IoU mask khung dau voi mask GT (nhan 1) >= 0.5 o da so camera
   co vat; IoU mask moi khung.
Ra <data>/target_id/<name>/<clip>.npz (masks packbits (n,V,H,W)), summary.partial.jsonl (checkpoint theo doan).
Dung: python -m palm.sim.target_id --data ~/palm_ws/data --pass B_rigd --name B_rigd_v1 --hands fit_mano/<ten>/fit:pc
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from palm.sim.d435 import d435_noise

PROMPT = {"aria_small": "glasses", "birdhouse_toy": "toy birdhouse", "bottle_bbq": "barbecue sauce bottle",
          "bottle_mustard": "mustard bottle", "bottle_ranch": "ranch dressing bottle", "bowl": "bowl",
          "can_parmesan": "parmesan cheese can", "can_soup": "soup can", "can_tomato_sauce": "tomato sauce can",
          "carton_milk": "milk carton", "carton_oj": "orange juice carton", "cellphone": "cellphone",
          "coffee_pot": "coffee pot", "dino_toy": "toy dinosaur", "dumbbell_5lb": "dumbbell", "dvd_remote": "remote control",
          "flask": "flask", "food_vegetables": "box of frozen vegetables", "food_waffles": "box of waffles",
          "holder_black": "black holder", "holder_gray": "gray holder", "keyboard": "keyboard", "mouse": "computer mouse",
          "mug_patterned": "patterned mug", "mug_white": "white mug", "plate_bamboo": "bamboo plate",
          "potato_masher": "potato masher", "puzzle_toy": "puzzle toy", "spatula_red": "red spatula",
          "spoon_wooden": "wooden spoon", "vase": "vase", "whiteboard_eraser": "whiteboard eraser",
          "whiteboard_marker": "marker", "capsulemachine": "capsule toy machine", "ketchup": "ketchup bottle",
          "scissors": "scissors", "box": "box", "espressomachine": "espresso machine", "microwave": "microwave",
          "mixer": "mixer", "notebook": "notebook", "phone": "phone", "waffleiron": "waffle iron"}
BOX_TH, TEXT_TH, TEXT_MIN = 0.25, 0.20, 0.30
MERGE_M, TOUCH_M, MIN_PX = 0.05, 0.025, 150
TOUCH_RUN = 3        # cham phai keo dai >= 3 khung lien tiep (tay du doan lech 1-2 khung khong tinh la cham)
CFG, CKPT = "configs/sam2.1/sam2.1_hiera_b+.yaml", "weights/sam2/sam2.1_hiera_base_plus.pt"


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--pass", dest="pas", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--hands", default="", help="<thu muc>:<bien the> ket qua palm.sim.fit_mano (J the gioi), hoac 'gt' "
                    "(CHI de go loi: khop tay GT) hoac trong (khong dung tay)")
    ap.add_argument("--clips", default="")
    ap.add_argument("--ws", default=str(Path.home() / "palm_ws"))
    ap.add_argument("--no_video", action="store_true", help="chi B1 + B2 (khong lan truyen mask)")
    ap.add_argument("--hand_filter", action="store_true",
                    help="anh CO tay (luot B / thuc te): bo ung vien la chinh tay va cat diem tay khoi mask, theo be mat "
                         "tay DU DOAN (--hands fit) khung dau, kiem tra 3D. Luot A (tay khong render) thi khong bat")
    ap.add_argument("--hand_r", type=float, default=HAND_R, help="ban kinh diem tay cho --hand_filter (m)")
    ap.add_argument("--hand_frac", type=float, default=HAND_FRAC, help="ty le diem tay 3D de bo ung vien")
    ap.add_argument("--hand2d", action="store_true", help="them loc tay 2D (GDINO 'hand.' + SAM 2); tat mac dinh")
    ap.add_argument("--single_obj", action="store_true",
                    help="loc mask khung dau bang do sau: chi giu cum 3D (vat don le) duoc nhieu camera cung thay (mask3d)")
    ap.add_argument("--max_commit_gb", type=float, default=0.0,
                    help="> 0: sau moi doan, neu bo nho cam ket cua tien trinh vuot nguong thi thoat ma 75 (chay lai tu "
                         "checkpoint). Windows giu dinh bo nho cua SAM 2 video (tang theo doan dai nhat), khong tra lai")
    return ap.parse_args()


def depth_m(d, info, k, f):
    dep = np.array(Image.open(d / f"cam{k}" / "depth" / f"{f:05d}.png"))
    return d435_noise(dep, seed=(int(info["seed"]) * 7919 + k * 104729 + f + 17) % (2 ** 32)) / 1000.0


def backproject(mask, dep, K, Twc):
    ys, xs = np.nonzero(mask & (dep > 0))
    z = dep[ys, xs]
    pc = np.stack([(xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z], 1)
    return pc @ Twc[:3, :3].T + Twc[:3, 3]


class Models:
    def __init__(self, ws: Path, video=True):
        import torch
        from sam2.build_sam import build_sam2, build_sam2_video_predictor
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.torch = torch
        mid = "IDEA-Research/grounding-dino-base"
        self.proc = AutoProcessor.from_pretrained(mid)
        self.gd = AutoModelForZeroShotObjectDetection.from_pretrained(mid).to("cuda").eval()
        self.img = SAM2ImagePredictor(build_sam2(CFG, str(ws / CKPT), device="cuda"))
        self.vid = build_sam2_video_predictor(CFG, str(ws / CKPT), device="cuda") if video else None

    def detect(self, rgb, prompt):
        torch = self.torch
        pil = Image.fromarray(rgb)
        inp = self.proc(images=pil, text=prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = self.gd(**inp)
        try:
            r = self.proc.post_process_grounded_object_detection(out, inp.input_ids, threshold=BOX_TH,
                                                                 text_threshold=TEXT_TH, target_sizes=[pil.size[::-1]])[0]
        except TypeError:
            r = self.proc.post_process_grounded_object_detection(out, inp.input_ids, box_threshold=BOX_TH,
                                                                 text_threshold=TEXT_TH, target_sizes=[pil.size[::-1]])[0]
        return r["boxes"].cpu().numpy(), r["scores"].cpu().numpy()

    def segment(self, rgb, boxes):
        if len(boxes) == 0:
            return np.zeros((0,) + rgb.shape[:2], bool)
        with self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            self.img.set_image(rgb)
            m, _, _ = self.img.predict(box=np.asarray(boxes, np.float32), multimask_output=False)
        m = np.asarray(m)
        if m.ndim == 4:
            m = m[:, 0]
        return m > 0

    def propagate(self, frame_dir: Path, m0: np.ndarray, n: int):
        torch = self.torch
        out = np.zeros((n,) + m0.shape, bool)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            st = self.vid.init_state(video_path=str(frame_dir), offload_video_to_cpu=True, offload_state_to_cpu=False)
            self.vid.add_new_mask(st, frame_idx=0, obj_id=1, mask=m0)
            for fi, _, logits in self.vid.propagate_in_video(st):
                if fi < n:
                    out[fi] = (logits[0, 0] > 0).cpu().numpy()
            self.vid.reset_state(st)
        st.clear()                    # tha anh video (n x 3 x 1024^2 float32, ~2,3 GB / camera) ngay, khong cho GC
        del st
        import gc
        gc.collect()
        return out


HAND_R = 0.01       # diem anh (chieu nguoc theo depth do) cach be mat tay DU DOAN < 1 cm = diem tay (2 cm xoa ca
                    # vat mong dang cam: but, ta; dev 53 doan: 1 cm = 2 cm = 48/53 dung nhung giu vat dang cam)
HAND_FRAC = 0.5     # ung vien co > 50 % diem la diem tay = chinh ban tay / cang tay -> bo
HAND2D_IN = 0.7     # --hand2d: ung vien co > 70 % diem anh trong mask tay 2D (GDINO "hand." + SAM 2) -> bo. TAT mac
                    # dinh: GDINO goi dia / binh / coc / chai la "hand" -> mat vat dich (dev: 43/53 so voi 48/53)


HAND_DF, HAND_R_DF = 10, 0.002   # tay chua khop o khung f: lay khung gan nhat <= 10 khung, noi ban kinh 2 mm / khung


def hand_tree(spec, data, clip, f=0, r0=None):
    """(cay kd be mat tay DU DOAN quanh khung f (luoi MANO da khop + ong cang tay lam day, the gioi), ban kinh) hoac None.
    Moi tay: khung f, neu chua khop (vd tay o mep anh) thi khung gan nhat trong HAND_DF khung va noi ban kinh.
    Kiem tra trong 3D nen dung ca khi tay nam SAU vat (mask chieu 2D se cat nham diem anh cua vat)."""
    if not spec or spec == "gt":
        return None
    d, var = spec.split(":")
    p = data / d / f"{clip}__{var}.npz"
    if not p.exists():
        return None
    from scipy.spatial import cKDTree
    from palm.sim.place_distractors import ARM_RING, ARM_SEG, forearm
    fr = np.load(data / Path(d).parent / "obs" / f"{clip}.npz")["frames"].astype(int)
    z = np.load(p)
    pts, dfm = [], 0
    t = np.linspace(0, 1, 17)[:, None, None]                    # 5 vong cach 8 cm -> noi suy 16 buoc (~5 mm)
    for si in range(2):
        ok = np.isfinite(z["V"][:, si]).all((1, 2)) & (np.abs(fr - f) <= HAND_DF)
        if not ok.any():
            continue
        cand = np.flatnonzero(ok)
        i = int(cand[np.argmin(np.abs(fr[cand] - f))])
        dfm = max(dfm, abs(int(fr[i]) - f))
        pts.append(z["V"][i, si].astype(np.float64))
        A = forearm(z["J"][i, si].astype(np.float64)).reshape(ARM_RING, ARM_SEG, 3)
        for r in range(ARM_RING - 1):
            pts.append(((1 - t) * A[r] + t * A[r + 1]).reshape(-1, 3))
    return (cKDTree(np.concatenate(pts)), (HAND_R if r0 is None else r0) + HAND_R_DF * dfm) if pts else None


def strip_hand(mask, dep, K, Twc, ht):
    """ht = hand_tree(). Bo diem anh cua mask co diem 3D (theo depth do) cach be mat tay du doan < r.
    -> (mask moi, ty le diem tay)."""
    tree, r = ht
    ys, xs = np.nonzero(mask & (dep > 0))
    if not len(ys):
        return mask, 0.0
    z = dep[ys, xs]
    pc = np.stack([(xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z], 1) @ Twc[:3, :3].T + Twc[:3, 3]
    near = tree.query(pc, distance_upper_bound=r)[0] < r
    m = mask.copy()
    m[ys[near], xs[near]] = False
    return m, float(near.mean())


def hypotheses(models, frames, deps, K, Twc, text, htree=None, hand2d=False, hand_frac=HAND_FRAC):
    """frames: list RGB khung dau (V). htree: hand_tree() (tay du doan khung dau) hoac None. hand2d: phat hien tay
    bang Grounding DINO "hand." + SAM 2 -> bo ung vien nam > HAND2D_IN trong mask tay (anh co tay).
    -> list gia thuyet dict(pts (N,3), text (float), views {k: mask})."""
    cands = []
    for k, rgb in enumerate(frames):
        bt, st = models.detect(rgb, text + ".")
        bo, so = models.detect(rgb, "object.")
        boxes = list(bt) + list(bo)
        tsc = list(st) + [0.0] * len(bo)
        if not boxes:
            continue
        ms = models.segment(rgb, np.array(boxes))
        hm2 = None
        if hand2d:
            bh, _ = models.detect(rgb, "hand.")
            if len(bh):
                hm2 = models.segment(rgb, np.array(bh)).any(0)
        cv = []
        for s, m in zip(tsc, ms):
            if hm2 is not None and m.sum() and (m & hm2).sum() > HAND2D_IN * m.sum():
                continue                                                 # mask nam trong vung tay 2D -> chinh la tay
            if htree is not None and m.sum():
                m, fr = strip_hand(m, deps[k], K, Twc[k], htree)         # cat diem tay (khong cho diem 3D tay vao vat)
                if fr > hand_frac:                                       # chinh la tay / cang tay -> bo
                    continue
            if m.sum() < MIN_PX or m.mean() > 0.25:                     # bo mask qua nho / qua lon (nen, mat ban)
                continue
            for x in cv:                                                 # mask gan trung (IoU > 0.9): gop, giu diem ten
                if iou(x["mask"], m) > 0.9:
                    x["text"] = max(x["text"], float(s))
                    break
            else:
                cv.append(dict(mask=m, text=float(s), area=int(m.sum())))
        # mask "ghep" (hop bao nhieu vat): chua >= 70 % cua >= 2 mask nho hon khac -> bo
        keep = [x for x in cv if sum(1 for y in cv if y is not x and y["area"] < 0.8 * x["area"]
                                     and (x["mask"] & y["mask"]).sum() >= 0.7 * y["area"]) < 2]
        for x in keep:
            P = backproject(x["mask"], deps[k], K, Twc[k])
            if len(P) < 50:
                continue
            cands.append(dict(view=k, mask=x["mask"], pts=P, c=np.median(P, 0), text=x["text"],
                              ext=float(np.ptp(P, 0).max())))
    hyps = []
    for cd in sorted(cands, key=lambda x: (-x["text"], -x["mask"].sum())):
        if cd["ext"] > 0.5:                                              # dam diem > 50 cm: mat ban / nen
            continue
        for h in hyps:
            if np.linalg.norm(h["c"] - cd["c"]) < MERGE_M:
                if cd["view"] not in h["views"]:                         # moi camera: mask dau tien = diem ten cao nhat
                    h["pts"].append(cd["pts"])
                    h["views"][cd["view"]] = cd["mask"]
                h["text"] = max(h["text"], cd["text"])
                break
        else:
            hyps.append(dict(c=cd["c"], pts=[cd["pts"]], text=cd["text"], views={cd["view"]: cd["mask"]}))
    for h in hyps:
        h["pts"] = np.concatenate(h["pts"])
        if len(h["pts"]) > 4000:
            h["pts"] = h["pts"][np.random.default_rng(0).choice(len(h["pts"]), 4000, replace=False)]
    return hyps


def choose(hyps, J):
    """J (F,2,21,3) khop tay the gioi (nan = khong co) hoac None. -> (chi so, ly do, khung cham)."""
    if not hyps:
        return None, "khong co ung vien", None
    from scipy.spatial import cKDTree
    touch = []
    if J is not None:
        for i, h in enumerate(hyps):
            tr = cKDTree(h["pts"])
            run = 0
            for f in range(len(J)):
                P = J[f].reshape(-1, 3)
                P = P[np.isfinite(P).all(1)]
                run = run + 1 if (len(P) and tr.query(P)[0].min() <= TOUCH_M) else 0
                if run >= TOUCH_RUN:                                 # cham keo dai -> tinh tu khung bat dau
                    touch.append((f - TOUCH_RUN + 1, i))
                    break
    touch.sort()
    if touch:
        txt = [(f, i) for f, i in touch if hyps[i]["text"] >= TEXT_MIN]
        if txt:
            return txt[0][1], "cham + ten", txt[0][0]
        return touch[0][1], "cham (ten khong khop)", touch[0][0]
    i = int(np.argmax([h["text"] for h in hyps]))
    return i, "ten (khong co cham)", None


def init_masks(models, frames, deps, K, Tcw, h, W, H, htree=None):
    """Mask khung dau moi camera cho gia thuyet h; camera thieu -> chieu diem 3D (bo diem bi che) -> hop -> SAM 2.
    htree: hand_tree() -> cat diem tay khoi mask moi tao."""
    out = {}
    for k in range(len(frames)):
        if k in h["views"]:
            out[k] = h["views"][k]
            continue
        pc = h["pts"] @ Tcw[k][:3, :3].T + Tcw[k][:3, 3]
        z = pc[:, 2]
        ok = z > 0.1
        uv = (pc[ok] @ K.T)[:, :2] / z[ok, None]
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ins = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if ins.sum() < 50:
            continue
        D = deps[k][v[ins], u[ins]]
        vis = (D == 0) | (z[ok][ins] <= D + 0.01)
        if vis.sum() < 50:
            continue
        uu, vv = u[ins][vis], v[ins][vis]
        box = np.array([[uu.min(), vv.min(), uu.max(), vv.max()]], float)
        m = models.segment(frames[k], box)
        if len(m) and htree is not None:
            m = strip_hand(m[0], deps[k], K, np.linalg.inv(Tcw[k]), htree)[0][None]
        if len(m) and m[0].sum() >= MIN_PX:
            out[k] = m[0]
    return out


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else np.nan


def load_hands(spec, data, clip, n):
    if not spec:
        return None
    if spec == "gt":
        z = np.load(data / "clips" / f"{clip}.npz")
        J = np.full((n, 2, 21, 3), np.nan)
        for si, s in enumerate(("left", "right")):
            ok = z[f"{s}_ok"][:n].astype(bool)
            J[ok, si] = z[f"{s}_j21"][:n][ok]
        return J
    d, var = spec.split(":")
    p = data / d / f"{clip}__{var}.npz"
    if not p.exists():
        return None
    obs = np.load(data / Path(d).parent / "obs" / f"{clip}.npz")
    J = np.full((n, 2, 21, 3), np.nan)
    fr = obs["frames"]
    Jp = np.load(p)["J"]
    keep = fr < n
    J[fr[keep]] = Jp[keep]
    return J


def main():
    a = parse()
    data = Path(a.data).expanduser().resolve()
    ws = Path(a.ws).expanduser()
    root = data / "render" / a.pas
    out = data / "target_id" / a.name
    out.mkdir(parents=True, exist_ok=True)
    part = out / "summary.partial.jsonl"
    done = set()
    if part.exists():
        done = {json.loads(x)["clip"] for x in part.read_text().splitlines() if x.strip() and "clip" in x}
    clips = sorted(p.parent.name for p in root.glob("*/DONE"))
    if a.clips:
        keep = {c["clip"] for c in json.loads(Path(a.clips).read_text())}
        clips = [c for c in clips if c in keep]
    models = Models(ws, video=not a.no_video)
    t_all = time.time()
    for ci, clip in enumerate(clips):
        if clip in done:
            continue
        t0 = time.time()
        d = root / clip
        info = json.loads((d / "cams.json").read_text())
        K = np.array(info["K"], float)
        Twc = [np.array(c["T_world_cam"], float) for c in info["cams"]]
        Tcw = [np.linalg.inv(T) for T in Twc]
        V, n, W, H = len(Twc), int(info["n"]), int(info["W"]), int(info["H"])
        name = info["meta"].get("obj_name", "")
        text = PROMPT.get(name, name.replace("_", " "))
        frames = [np.array(Image.open(d / f"cam{k}" / "rgb" / "00000.jpg"))[..., :3] for k in range(V)]
        deps = [depth_m(d, info, k, 0) for k in range(V)]
        htree = hand_tree(a.hands, data, clip, 0, a.hand_r) if a.hand_filter else None
        hyps = hypotheses(models, frames, deps, K, Twc, text, htree, hand2d=a.hand2d, hand_frac=a.hand_frac)
        J = load_hands(a.hands, data, clip, n)
        ci_, why, ft = choose(hyps, J)
        gt0 = [np.array(Image.open(d / f"cam{k}" / "mask" / "00000.png")) for k in range(V)]
        rec = dict(clip=clip, obj=name, text=text, n_hyp=len(hyps), why=why, touch_frame=ft,
                   hyp_text=[round(h["text"], 3) for h in hyps],
                   hand_filter=None if htree is None else round(htree[1], 3))
        masks = np.zeros((n, V, H, W), bool)
        if ci_ is not None:
            h = hyps[ci_]
            ious0 = [iou(h["views"][k], gt0[k] == 1) for k in h["views"]]
            rec["iou0_views"] = [round(x, 3) for x in ious0]
            rec["correct"] = bool(np.median(ious0) >= 0.5) if ious0 else False
            # gia thuyet nao la vat dich that (de biet loi do B1 hay B2)
            best = [np.median([iou(hh["views"][k], gt0[k] == 1) for k in hh["views"]]) for hh in hyps]
            rec["gt_in_hyps"] = bool(max(best) >= 0.5)
            if not rec["correct"]:                                  # chon nham: trung vat nhieu nao (nhan 7/8/9)?
                ov = {L: float(np.median([iou(h["views"][k], gt0[k] == L) for k in h["views"]])) for L in (7, 8, 9)}
                L = max(ov, key=ov.get)
                rec["distractor_hit"] = L if ov[L] >= 0.3 else None
            m0 = init_masks(models, frames, deps, K, Tcw, h, W, H, htree)
            if a.single_obj:                                    # vat dich = mot cum 3D duoc nhieu camera thay
                from palm.sim.mask3d import single_object
                m0, so = single_object(m0, deps, K, Twc, hint=h["c"], plane_z=info.get("z_support"))
                rec["single_obj"] = so
            rec["init_views"] = sorted(m0)
            if not a.no_video:
                for k, mk in m0.items():
                    masks[:, k] = models.propagate(d / f"cam{k}" / "rgb", mk, n)
                ious = []
                for f in range(0, n, 5):
                    for k in range(V):
                        g = np.array(Image.open(d / f"cam{k}" / "mask" / f"{f:05d}.png")) == 1
                        if g.sum() >= MIN_PX:
                            ious.append(iou(masks[f, k], g))
                rec["iou_med"] = round(float(np.nanmedian(ious)), 3) if ious else None
                rec["iou_p10"] = round(float(np.nanpercentile(ious, 10)), 3) if ious else None
        tmp = out / f"{clip}.part.npz"
        sub = [h["pts"][np.random.default_rng(0).choice(len(h["pts"]), min(1000, len(h["pts"])), replace=False)]
               for h in hyps]                                     # luu gia thuyet: chon lai offline khi doi luat B2
        np.savez_compressed(tmp, masks=np.packbits(masks, axis=-1), shape=np.array(masks.shape), chosen=-1 if ci_ is None else ci_,
                            hyp_c=np.array([h["c"] for h in hyps]) if hyps else np.zeros((0, 3)),
                            hyp_text=np.array([h["text"] for h in hyps], float),
                            hyp_pts=np.concatenate(sub) if sub else np.zeros((0, 3)),
                            hyp_off=np.cumsum([0] + [len(s) for s in sub]),
                            hyp_views=np.array([sum(1 << k for k in h["views"]) for h in hyps], int))
        os.replace(tmp, out / f"{clip}.npz")
        rec["sec"] = round(time.time() - t0, 1)
        del masks
        try:                                                          # theo doi bo nho tien trinh (bat ro ri qua doan)
            import psutil
            mi = psutil.Process().memory_info()
            rec["rss_gb"] = round(mi.rss / 2 ** 30, 2)
            rec["commit_gb"] = round(getattr(mi, "private", getattr(mi, "vms", 0)) / 2 ** 30, 2)
        except Exception:
            pass
        with open(part, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"[{ci + 1}/{len(clips)} {time.time() - t_all:.0f}s] {json.dumps(rec)}", flush=True)
        if a.max_commit_gb > 0 and rec.get("commit_gb", 0) > a.max_commit_gb:
            print(f"KHOI DONG LAI: bo nho {rec['commit_gb']} GB > {a.max_commit_gb} GB", flush=True)
            sys.exit(75)
    print("XONG", flush=True)


if __name__ == "__main__":
    main()
