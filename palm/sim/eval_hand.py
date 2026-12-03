"""Danh gia uoc luong 21 diem tay (thu tu OpenPose) tu 4 camera RGB-D render (luot B), chay tren Linux (env hand).

Phuong phap 2D / 3D tung camera (--method), dung chung bo do tay YOLO cua WiLoR (hop + trai/phai) tru mediapipe:
  wilor     : WiLoR (MANO) -> 21 khop 3D he camera (dang tuong doi) + 21 diem 2D (chieu theo camera yeu cua mo hinh)
  hamer     : HaMeR, nhu tren
  rtmpose   : RTMPose-m hand5 (rtmlib, onnxruntime) -> 21 diem 2D + do tin
  mediapipe : MediaPipe Hands (tu do + theo doi, CPU) -> 21 diem 2D + nhan trai/phai
Ghep 4 camera (luon tinh ca hai, chon o buoc tong hop):
  tri  : tam giac hoa DLT co trong so tung khop, loai camera co sai so chieu lai > REPROJ_PX (lap), can >= 2 camera
  lift : (wilor/hamer) moi camera: dich t de 21 khop 3D khop diem 2D theo K that (binh phuong toi thieu tuyen tinh),
         chinh t theo do sau quan sat (trung vi chenh lech o cac khop co do sau hop le) -> he the gioi -> trung vi theo khop
  hyb  : tri khi co >= 2 camera, khong thi lift
Sai so tren khung co GT tay va tay hien >= HAND_PX diem trong >= 2 camera: MPJPE, PA-MPJPE (mm), co tay (mm), ti le co
ket qua. Ra <data>/eval_hand/<ten>/<clip>.npz + summary.partial.jsonl (checkpoint theo doan).
Dung: python -m palm.sim.eval_hand --data ~/palm_ws/data --pass B --method wilor --name B_wilor --stride 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# checkpoint ultralytics / lightning cua WiLoR, HaMeR (nguon chinh thuc) can pickle day du; torch >= 2.6 mac dinh
# weights_only=True -> bat lai che do cu CHI trong tien trinh nay
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
# renderer cua WiLoR/HaMeR (chi import, khong dung) dat PYOPENGL_PLATFORM=egl neu chua co -> Windows khong co EGL
os.environ.setdefault("PYOPENGL_PLATFORM", "nt" if os.name == "nt" else "egl")
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from palm.sim import fp_env
from palm.sim.d435 import d435_noise

SIDES = ("left", "right")
REPROJ_PX, HAND_PX, DET_CONF = 15.0, 300, 0.3
CL_PX = 20.0                      # px: nguong sai so chieu lai de 2 dau ra o 2 camera la cung mot tay
CHI_PX = 3.0                      # px: chenh sai so chieu lai giua 2 chieu tay tuong ung 1 don vi diem
R = fp_env.default_repos()   # Linux ~/palm_ws/repos; PC recordings/.../palm_sim/repos (hoac bien PALM_REPOS)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--pass", dest="pas", default="B")
    ap.add_argument("--name", required=True)
    ap.add_argument("--method", choices=["wilor", "hamer", "rtmpose", "mediapipe", "wilor_rt"], required=True)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--vph", type=int, default=4, help="wilor_rt: so camera moi tay o che do theo vet")
    ap.add_argument("--skip_blocks", action="store_true", help="wilor_rt: WiLoR bo bot lop ViT")
    ap.add_argument("--gpu_crop", action="store_true", help="cat hop tren GPU")
    ap.add_argument("--graph", type=int, default=0, help="WiLoR: luot chay thuan bang CUDA graph (ket qua trung tung bit)")
    ap.add_argument("--det_every", type=int, default=10, help="wilor_rt: chay bo do moi N khung")
    ap.add_argument("--det_delay", type=int, default=0, help="wilor_rt: >0 = do bat dong bo, ket qua ap dung sau N khung")
    ap.add_argument("--depth", choices=["clean", "d435"], default="d435")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--clips", default="")
    ap.add_argument("--limit", type=int, default=0)
    return ap.parse_args()


# ------------------------------------------------------------------ mo hinh
class Detector:
    def __init__(self, graph=False):
        from ultralytics import YOLO
        self.m = YOLO(str(R / "WiLoR/pretrained_models/detector.pt")).to("cuda")
        self.graph, self._g = graph, None

    def _multi(self, bgrs):
        """= self.m(bgrs, conf=DET_CONF) ; graph=True: mang YOLO chay bang CUDA graph (lo + kich thuoc anh co dinh),
        tien/hau xu ly van la ham cua predictor ultralytics (preprocess / postprocess) -> cung ket qua."""
        if not self.graph:
            return self.m(bgrs, conf=DET_CONF, verbose=False)
        import torch
        if self._g is None:
            r = self.m(bgrs, conf=DET_CONF, verbose=False)            # lan dau: dung predictor (args, batch, model)
            p = self.m.predictor
            x = p.preprocess(bgrs).clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(3):
                    p.inference(x)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(g):
                y = p.inference(x)
            self._g, self._x, self._y = g, x, y
            return r
        p = self.m.predictor
        im = p.preprocess(bgrs)
        if im.shape != self._x.shape:
            return self.m(bgrs, conf=DET_CONF, verbose=False)
        self._x.copy_(im)
        self._g.replay()

        def clone(o):
            return o.clone() if torch.is_tensor(o) else type(o)(clone(v) for v in o) if isinstance(o, (list, tuple)) else o
        return p.postprocess(clone(self._y), im, bgrs)

    def __call__(self, bgr):
        r = self.m(bgr, conf=DET_CONF, verbose=False)[0]
        out = {}
        for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            side = "right" if int(c) == 1 else "left"
            if side not in out or s > out[side][1]:
                out[side] = (b, float(s))
        return out                                      # side -> (xyxy, conf)

    def all_multi(self, bgrs: list, max_n=4) -> list:
        """YOLO MOT lan cho nhieu anh -> list theo anh (nhu all)."""
        out = []
        for r in self._multi(bgrs):
            o = [(b, "right" if int(c) == 1 else "left", float(s))
                 for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]
            out.append(sorted(o, key=lambda x: -x[2])[:max_n])
        return out

    def all(self, bgr, max_n=4):
        """Moi hop >= DET_CONF: list (xyxy, side, conf), xep giam dan theo conf."""
        r = self.m(bgr, conf=DET_CONF, verbose=False)[0]
        out = [(b, "right" if int(c) == 1 else "left", float(s))
               for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]
        return sorted(out, key=lambda x: -x[2])[:max_n]


class MeshReg:
    """WiLoR / HaMeR: hop -> 21 khop 3D (he camera, dang tuong doi) + 21 diem 2D."""

    def __init__(self, kind, fp16=False, gpu_crop=False, graph=False):
        import torch
        self.torch = torch
        self.kind = kind
        self.fp16 = fp16
        self.gpu_crop = gpu_crop
        self.graph = None
        cwd = os.getcwd()
        if kind == "wilor":
            os.chdir(R / "WiLoR")
            sys.path.insert(0, str(R / "WiLoR"))
            from wilor.datasets.vitdet_dataset import ViTDetDataset
            from wilor.models import WiLoR, load_wilor
            from wilor.utils.renderer import cam_crop_to_full
            WiLoR.__init__.__defaults__ = (False,)          # init_renderer=False: khong tao pyrender (Windows khong EGL)
            self.model, self.cfg = load_wilor(checkpoint_path="./pretrained_models/wilor_final.ckpt",
                                              cfg_path="./pretrained_models/model_config.yaml")
        else:
            os.chdir(R / "hamer")
            sys.path.insert(0, str(R / "hamer"))
            from hamer.datasets.vitdet_dataset import ViTDetDataset
            from hamer.models import DEFAULT_CHECKPOINT, HAMER, load_hamer
            from hamer.utils.renderer import cam_crop_to_full
            HAMER.__init__.__defaults__ = (False,)
            self.model, self.cfg = load_hamer(DEFAULT_CHECKPOINT)
        os.chdir(cwd)
        self.DS, self.c2f = ViTDetDataset, cam_crop_to_full
        self.model = self.model.to("cuda").eval()
        if graph:                                       # luot chay thuan bang CUDA graph (palm.sim.wilor_graph)
            assert kind == "wilor", "graph chi ho tro WiLoR"
            vit = (R / "WiLoR" / "wilor/models/backbones/vit.py").read_text(encoding="utf-8")
            assert "PALM_GRAPH_PATCH" in vit, "chua va WiLoR: python palm/sim/win/patch_wilor_graph.py <WiLoR>"
            from palm.sim.wilor_graph import GraphWiLoR
            self.graph = GraphWiLoR(self.model, int(self.cfg.MODEL.IMAGE_SIZE), fp16=fp16)

    def __call__(self, bgr, dets: dict):
        sides = list(dets)
        out = self.run_list(bgr, [(dets[s][0], s, dets[s][1]) for s in sides])
        return {o["side"]: o for o in out}

    def crop_gpu(self, bgrs, index, items):
        """Cat + chuan hoa hop tren GPU (thay ViTDetDataset tren CPU), cung hinh hoc: tam hop, canh = max(mo rong 2.0 x
        hop theo ti le BBOX_SHAPE), lat ngang voi tay trai, BGR -> RGB, (x - mean) / std. grid_sample song tuyen tinh."""
        torch, F = self.torch, self.torch.nn.functional
        S = int(self.cfg.MODEL.IMAGE_SIZE)
        wt, ht = self.cfg.MODEL.BBOX_SHAPE
        imgs = torch.as_tensor(np.stack(bgrs), device="cuda").permute(0, 3, 1, 2).float()   # (V,3,H,W) BGR
        H, W = imgs.shape[2:]
        cen, size, right = [], [], []
        for (box, side, _) in items:
            b = np.asarray(box, float)
            c = (b[:2] + b[2:]) / 2
            w, h = 2.0 * (b[2:] - b[:2])
            if h / w < ht / wt:
                h = max(w * ht / wt, h)
            else:
                w = max(h * wt / ht, w)
            cen.append(c); size.append(max(w, h)); right.append(1.0 if side == "right" else 0.0)
        cen = torch.as_tensor(np.array(cen), device="cuda", dtype=torch.float32)
        size = torch.as_tensor(np.array(size), device="cuda", dtype=torch.float32)
        rt = torch.as_tensor(np.array(right), device="cuda", dtype=torch.float32)
        g = (torch.arange(S, device="cuda", dtype=torch.float32) + 0.5) / S - 0.5          # [-0.5, 0.5)
        sx = torch.where(rt > 0, 1.0, -1.0)[:, None] * size[:, None] * g[None]            # trai: lat
        xs = cen[:, 0:1] + sx                                                              # (N,S)
        ys = cen[:, 1:2] + size[:, None] * g[None]
        gx = (2 * xs + 1) / W - 1
        gy = (2 * ys + 1) / H - 1
        grid = torch.stack([gx[:, None, :].expand(-1, S, -1), gy[:, :, None].expand(-1, -1, S)], -1)
        src = imgs[torch.as_tensor(index, device="cuda")]
        patch = F.grid_sample(src, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        patch = patch.flip(1)                                                              # BGR -> RGB
        mean = torch.as_tensor(np.array(self.cfg.MODEL.IMAGE_MEAN) * 255.0, device="cuda", dtype=torch.float32)
        std = torch.as_tensor(np.array(self.cfg.MODEL.IMAGE_STD) * 255.0, device="cuda", dtype=torch.float32)
        patch = (patch - mean[None, :, None, None]) / std[None, :, None, None]
        n = len(items)
        return dict(img=patch, personid=torch.arange(n, device="cuda"), box_center=cen, box_size=size,
                    img_size=torch.tensor([[float(W), float(H)]], device="cuda").expand(n, -1), right=rt)

    def run_list(self, bgr, items: list):
        """items: list (xyxy, side, conf) -> list dict(box, side, conf, uv (21,2), kconf (21,), j3 (21,3) he camera)."""
        return self.run_multi([bgr], [items])[0]

    def run_multi(self, bgrs: list, items_per_view: list) -> list:
        """MOT lan chay mang cho moi hop cua moi anh. items_per_view[k] = list (xyxy, side, conf) cua anh k.
        Tra ve list theo anh, moi phan tu la list dau ra nhu run_list."""
        index, items = [], []
        for k, its in enumerate(items_per_view):
            for it in its:
                index.append(k); items.append(it)
        res = [[] for _ in bgrs]
        if not items:
            return res
        if self.gpu_crop:
            batch = self.crop_gpu(bgrs, index, items)
        else:
            samples = []
            for k, (bgr, its) in enumerate(zip(bgrs, items_per_view)):
                if not its:
                    continue
                boxes = np.stack([np.asarray(it[0], float) for it in its])
                right = np.array([1.0 if it[1] == "right" else 0.0 for it in its])
                ds = self.DS(self.cfg, bgr, boxes, right, rescale_factor=2.0)
                samples += [ds[i] for i in range(len(ds))]
            batch = self.torch.utils.data.default_collate(samples)
            batch = {k: v.cuda() if self.torch.is_tensor(v) else v for k, v in batch.items()}
        if self.graph is not None:
            out = self.graph(batch["img"])
        else:
            with self.torch.no_grad(), self.torch.autocast("cuda", dtype=self.torch.float16, enabled=self.fp16):
                out = self.model(batch)
        out = {k: v.float() if self.torch.is_tensor(v) else v for k, v in out.items()}
        sides = [it[1] for it in items]
        right = np.array([1.0 if s == "right" else 0.0 for s in sides])
        mult = 2 * batch["right"] - 1
        pc = out["pred_cam"].clone()
        pc[:, 1] = mult * pc[:, 1]
        img_size = batch["img_size"].float()
        focal = self.cfg.EXTRA.FOCAL_LENGTH / self.cfg.MODEL.IMAGE_SIZE * img_size.max(1).values
        ct = self.c2f(pc, batch["box_center"].float(), batch["box_size"].float(), img_size, focal).cpu().numpy()
        J = out["pred_keypoints_3d"].cpu().numpy()
        mp = out.get("pred_mano_params")                 # chi co o luot thuong (graph chi tra cam + khop)
        if mp is not None:                               # tham so MANO cua anh DA LAT voi tay trai (= tay phai)
            mp = {k: v.float().cpu().numpy() for k, v in mp.items()}
        for n, s in enumerate(sides):
            j = J[n].copy()
            j[:, 0] *= (2 * right[n] - 1)
            p = j + ct[n]
            W, H = img_size[n].cpu().numpy()
            uv = np.stack([float(focal[n]) * p[:, 0] / p[:, 2] + W / 2, float(focal[n]) * p[:, 1] / p[:, 2] + H / 2], 1)
            o = dict(box=np.asarray(items[n][0], float), side=s, det_conf=items[n][2], uv=uv, conf=np.ones(21), j3=j)
            if mp is not None:
                o["mano"] = dict(go=mp["global_orient"][n].reshape(3, 3), hp=mp["hand_pose"][n].reshape(15, 3, 3),
                                 b=mp["betas"][n].reshape(10))
            res[index[n]].append(o)
        return res


class RTM:
    def __init__(self):
        from rtmlib import RTMPose
        url = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
               "rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip")
        self.m = RTMPose(onnx_model=url, model_input_size=(256, 256), backend="onnxruntime", device="cuda")

    def __call__(self, bgr, dets):
        sides = list(dets)
        if not sides:
            return {}
        kp, sc = self.m(bgr, bboxes=[list(dets[s][0]) for s in sides])
        return {s: dict(uv=kp[i], conf=np.clip(sc[i], 0, 1)) for i, s in enumerate(sides)}


class MP:
    def __init__(self, n_views):
        import mediapipe as mp
        self.h = [mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=1,
                                           min_detection_confidence=0.3, min_tracking_confidence=0.3) for _ in range(n_views)]

    def __call__(self, rgb, k):
        r = self.h[k].process(rgb)
        res = {}
        if not r.multi_hand_landmarks:
            return res
        H, W = rgb.shape[:2]
        for lm, hd in zip(r.multi_hand_landmarks, r.multi_handedness):
            s = hd.classification[0].label.lower()          # anh KHONG lat: nhan dung giai phau (da kiem tren rig Pi)
            sc = hd.classification[0].score
            uv = np.array([[p.x * W, p.y * H] for p in lm.landmark])
            if s not in res or sc > res[s]["score"]:
                res[s] = dict(uv=uv, conf=np.full(21, sc), score=sc)
        return res


# ------------------------------------------------------------------ hinh hoc
def triangulate(P: list, uv: list, w: list):
    """DLT co trong so + loai camera sai so chieu lai lon (lap). P: ma tran chieu 3x4."""
    idx = list(range(len(P)))
    while len(idx) >= 2:
        A = []
        for i in idx:
            u, v = uv[i]
            A += [w[i] * (u * P[i][2] - P[i][0]), w[i] * (v * P[i][2] - P[i][1])]
        X = np.linalg.svd(np.array(A))[2][-1]
        X = X[:3] / X[3]
        err = [np.linalg.norm((P[i] @ np.append(X, 1))[:2] / (P[i] @ np.append(X, 1))[2] - uv[i]) for i in idx]
        if max(err) <= REPROJ_PX:
            return X, len(idx)
        idx.pop(int(np.argmax(err)))
    return None, 0


def lift_one(j3, uv, K, dep):
    """t (he camera) sao cho chieu (j3 + t) ~ uv; roi chinh do sau theo anh do sau."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    A, b = [], []
    for (X, Y, Z), (u, v) in zip(j3, uv):
        A += [[fx, 0, -(u - cx)], [0, fy, -(v - cy)]]
        b += [(u - cx) * Z - fx * X, (v - cy) * Z - fy * Y]
    t = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
    p = j3 + t
    H, W = dep.shape
    r = []
    for (X, Y, Z), (u, v) in zip(p, uv):
        x, y = int(round(u)), int(round(v))
        if 1 <= x < W - 1 and 1 <= y < H - 1:
            w = dep[y - 1:y + 2, x - 1:x + 2]
            w = w[w > 0]
            if len(w):
                r.append(np.median(w) - Z)
    if len(r) >= 5:
        r = np.array(r)
        med = np.median(r)
        dz = np.median(r[np.abs(r - med) < 0.03]) if (np.abs(r - med) < 0.03).sum() >= 3 else med
        s = (t[2] + dz) / t[2]
        t = t * s                                            # truot doc tia qua goc -> giu khop 2D
    return j3 + t


def reproj_err(P: list, uvs: list, X: np.ndarray) -> np.ndarray:
    """Sai so chieu lai trung binh (px) cua 21 khop X (21,3) vao tung camera."""
    out = []
    for Pk, uv in zip(P, uvs):
        h = np.c_[X, np.ones(len(X))] @ Pk.T
        out.append(np.linalg.norm(h[:, :2] / np.maximum(h[:, 2:3], 1e-6) - uv, axis=1).mean())
    return np.array(out)


def tri_all(P: list, uvs: list) -> np.ndarray:
    """Tam giac hoa DLT 21 khop tu cac camera (khong loai ngoai lai)."""
    X = np.zeros((21, 3))
    for j in range(21):
        A = []
        for Pk, uv in zip(P, uvs):
            A += [uv[j][0] * Pk[2] - Pk[0], uv[j][1] * Pk[2] - Pk[1]]
        v = np.linalg.svd(np.array(A))[2][-1]
        X[j] = v[:3] / v[3]
    return X


def mv_hands(outs: list, K, Twc, Tcw, deps, prev: dict, rerun, W=640, H=480, cl_px=CL_PX, w_prev=0.1, prevJ=None,
             chi_check=True, rerun_many=None, free_gate=None):
    """Ghep tay da camera cho mo hinh co 21 khop 3D (wilor/hamer).
    outs[k] = list dau ra cua camera k (dict box, side, det_conf, uv, conf, j3); rerun(k, box, side) -> dau ra moi.
    1) gom cum bang HINH HOC DA CAMERA: hai dau ra o 2 camera cung tay neu tam giac hoa 21 khop tu chung co sai so chieu
       lai trung binh < cl_px; them dau ra camera khac neu chieu tay da tam giac hoa vao no < cl_px (moi camera <= 1);
       dau ra chi o 1 camera thanh cum don (dung lift); 2) gan trai/phai cho <= 2 cum: toi da hoa
       phieu (det_conf co dau) - khoang cach co tay toi khung truoc / w_prev; 3) dau ra nham ben -> chay lai ben dung;
    4) camera chua co dau ra cua cum -> chieu tay 3D sang, tao hop, chay mo hinh; 5) tam giac hoa tung khop (REPROJ_PX),
       khop that bai lay trung vi lift; 7) tay co o khung truoc (prevJ) ma khung nay khong do duoc -> do lai theo thoi gian.
    free_gate (None = tat): loai cum / do lai ma 21 khop tam giac hoa co ti le khop nam TRUOC mat do duoc > FREE_MARGIN
    (camera nhin xuyen qua cho do -> 'tay ma' do ghep 2 camera nhin 2 vat khac nhau) vuot free_gate, tren moi camera.
    Tra ve {side: dict(J (21,3), n_view, tri_ok (21,))}."""
    if rerun_many is None:                                          # mac dinh: chay lai tung cai (cham)
        def rerun_many(reqs):
            return [rerun(k_, b_, s_) for (k_, b_, s_) in reqs]
    P = [K @ T[:3, :] for T in Tcw]
    items = []
    for k, lst in enumerate(outs):
        for o in lst:
            L = lift_one(o["j3"], o["uv"], K, deps[k])
            items.append(dict(o, view=k, Lw=L @ Twc[k][:3, :3].T + Twc[k][:3, 3]))
    pairs = []
    for a_ in range(len(items)):
        for b_ in range(a_ + 1, len(items)):
            A_, B_ = items[a_], items[b_]
            if A_["view"] == B_["view"]:
                continue
            X = tri_all([P[A_["view"]], P[B_["view"]]], [A_["uv"], B_["uv"]])
            e = reproj_err([P[A_["view"]], P[B_["view"]]], [A_["uv"], B_["uv"]], X).max()
            if e < cl_px and free_gate is not None and free_frac(X, deps, K, Tcw, W, H) > free_gate:
                continue
            if e < cl_px:
                pairs.append((e - 0.1 * (A_["det_conf"] + B_["det_conf"]), a_, b_))
    used, clusters = set(), []
    for _, a_, b_ in sorted(pairs):
        if a_ in used or b_ in used:
            continue
        mem = [a_, b_]
        for c_ in sorted(range(len(items)), key=lambda x: -items[x]["det_conf"]):
            if c_ in used or c_ in mem or items[c_]["view"] in {items[m]["view"] for m in mem}:
                continue
            X = tri_all([P[items[m]["view"]] for m in mem], [items[m]["uv"] for m in mem])
            if reproj_err([P[items[c_]["view"]]], [items[c_]["uv"]], X)[0] < cl_px:
                mem.append(c_)
        used.update(mem)
        Xc = tri_all([P[items[m]["view"]] for m in mem], [items[m]["uv"] for m in mem])
        clusters.append(dict(m=[items[m] for m in mem], w=Xc[0]))
    for c_ in range(len(items)):                                  # don le (1 camera) -> cum don
        if c_ not in used:
            clusters.append(dict(m=[items[c_]], w=items[c_]["Lw"][0]))
    clusters = sorted(clusters, key=lambda c: (-len(c["m"]), -sum(x["det_conf"] for x in c["m"])))
    # bo cum trung (co tay gan nhau < 4 cm, giu cum lon hon)
    keep = []
    for c in clusters:
        if all(np.linalg.norm(c["w"] - k["w"]) > 0.04 for k in keep):
            keep.append(c)
    clusters = keep[:2]
    for c in clusters:
        tot = sum(x["det_conf"] for x in c["m"]) + 1e-6
        c["vote"] = sum(x["det_conf"] * (1 if x["side"] == "right" else -1) for x in c["m"]) / tot     # [-1, 1]

    # kiem chieu tay: chay mo hinh voi CA HAI chieu tren moi thanh vien; chieu dung -> 21 khop nhat quan giua cac camera
    # (sai so chieu lai sau tam giac hoa nho), chieu sai -> diem 2D lat guong, khong khop. Khong dua vao nhan bo do.
    reqs, slots = [], []                                          # gom moi lan chay lai -> 1 luot mang
    for ci_, c in enumerate(clusters):
        c["alt"], c["chi"] = {}, {}
        for s_ in SIDES:
            if not chi_check and not any(x["side"] == s_ for x in c["m"]) and prev.get(s_) is None:
                continue                                           # che do nhanh: khong chay chieu doi nghich
            c["alt"][s_] = [None] * len(c["m"])
            for mi, it in enumerate(c["m"]):
                if it["side"] == s_:
                    c["alt"][s_][mi] = it
                else:
                    reqs.append((it["view"], it["box"], s_))
                    slots.append((ci_, s_, mi))
    for (ci_, s_, mi), o in zip(slots, rerun_many(reqs)):
        it = clusters[ci_]["m"][mi]
        L = lift_one(o["j3"], o["uv"], K, deps[it["view"]])
        clusters[ci_]["alt"][s_][mi] = dict(o, view=it["view"], Lw=L @ Twc[it["view"]][:3, :3].T + Twc[it["view"]][:3, 3],
                                            det_conf=it["det_conf"])
    for c in clusters:
        for s_, mem_s in c["alt"].items():
            if len(mem_s) >= 2:
                X = tri_all([P[x["view"]] for x in mem_s], [x["uv"] for x in mem_s])
                c["chi"][s_] = float(np.median(reproj_err([P[x["view"]] for x in mem_s], [x["uv"] for x in mem_s], X)))

    def score(c, s):
        v = 0.3 * (c["vote"] if s == "right" else -c["vote"])                       # nhan bo do: trong so nho
        if len(c["chi"]) == 2:                                                     # chieu tay: chinh
            o = "left" if s == "right" else "right"
            v += np.clip((c["chi"][o] - c["chi"][s]) / CHI_PX, -2.0, 2.0)
        d = np.linalg.norm(c["w"] - prev[s]) / w_prev if prev.get(s) is not None else 0.0
        return v - min(d, 3.0)

    sides = {}
    if len(clusters) == 2:
        a0 = score(clusters[0], "left") + score(clusters[1], "right")
        a1 = score(clusters[0], "right") + score(clusters[1], "left")
        sides = {0: "left", 1: "right"} if a0 >= a1 else {0: "right", 1: "left"}
    elif len(clusters) == 1:
        sides = {0: "right" if score(clusters[0], "right") >= score(clusters[0], "left") else "left"}
    res = {}
    plan = []                                                       # (side, mem, J3)
    reqs, slots = [], []
    for i, c in enumerate(clusters):
        s = sides[i]
        if s not in c["alt"]:                                       # che do nhanh: chieu nay chua chay -> gom chay
            c["alt"][s] = [it if it["side"] == s else None for it in c["m"]]
            for mi, it in enumerate(c["m"]):
                if it["side"] != s:
                    reqs.append((it["view"], it["box"], s))
                    slots.append((i, s, mi))
    for (i, s, mi), o in zip(slots, rerun_many(reqs)):
        it = clusters[i]["m"][mi]
        clusters[i]["alt"][s][mi] = dict(o, view=it["view"], Lw=it["Lw"], det_conf=it["det_conf"])
    reqs, slots = [], []
    for i, c in enumerate(clusters):
        s = sides[i]
        mem = list(c["alt"][s])                                     # dau ra da chay theo chieu tay duoc chon
        J3 = tri_all([P[x["view"]] for x in mem], [x["uv"] for x in mem]) if len(mem) >= 2 else mem[0]["Lw"]
        plan.append((s, mem, J3))
        for k in range(len(Twc)):                                   # camera bo sot -> chieu tay 3D sang, do bu
            if k in {x["view"] for x in mem}:
                continue
            pc = J3 @ Tcw[k][:3, :3].T + Tcw[k][:3, 3]
            if (pc[:, 2] <= 0.05).any():
                continue
            uv = (pc @ K.T)[:, :2] / pc[:, 2:3]
            inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            if inside.sum() < 15:
                continue
            lo, hi = uv.min(0), uv.max(0)
            ctr, half = (lo + hi) / 2, max(hi - lo) * 0.65 + 8
            reqs.append((k, np.array([ctr[0] - half, ctr[1] - half, ctr[0] + half, ctr[1] + half]), s))
            slots.append((len(plan) - 1, k))
    for (pi, k), o in zip(slots, rerun_many(reqs)):
        s, mem, J3 = plan[pi]
        if reproj_err([P[k]], [o["uv"]], J3)[0] < cl_px:
            L = lift_one(o["j3"], o["uv"], K, deps[k])
            mem.append(dict(o, view=k, Lw=L @ Twc[k][:3, :3].T + Twc[k][:3, 3], det_conf=0.0))
    for s, mem, J3 in plan:
        J = np.median([x["Lw"] for x in mem], 0)
        tri_ok = np.zeros(21, bool)
        if len(mem) >= 2:
            for j in range(21):
                X, nv = triangulate([P[x["view"]] for x in mem], [x["uv"][j] for x in mem], [1.0] * len(mem))
                if X is not None:
                    J[j], tri_ok[j] = X, True
        res[s] = dict(J=J, n_view=len(mem), tri_ok=tri_ok, mem=[_slim(x) for x in mem])
    # do lai theo thoi gian: tay khung truoc (prevJ) khong co trong khung nay -> chieu sang moi camera, chay mo hinh (gom
    # 1 luot), giu tap camera nhat quan (loai lap camera co sai so chieu lai > cl_px)
    reqs, slots = [], []
    for s in SIDES:
        if s in res or prevJ is None or prevJ.get(s) is None:
            continue
        for k in range(len(Twc)):
            pc = prevJ[s] @ Tcw[k][:3, :3].T + Tcw[k][:3, 3]
            if (pc[:, 2] <= 0.05).any():
                continue
            uv = (pc @ K.T)[:, :2] / pc[:, 2:3]
            inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            if inside.sum() < 15:
                continue
            lo, hi = uv.min(0), uv.max(0)
            ctr, half = (lo + hi) / 2, max(hi - lo) * 0.8 + 12
            reqs.append((k, np.array([ctr[0] - half, ctr[1] - half, ctr[0] + half, ctr[1] + half]), s))
            slots.append((s, k))
    got = {s: [] for s in SIDES}
    for (s, k), o in zip(slots, rerun_many(reqs)):
        got[s].append(dict(o, view=k))
    for s, g_ in got.items():
        X = None
        while len(g_) >= 2:
            X = tri_all([P[x["view"]] for x in g_], [x["uv"] for x in g_])
            e = reproj_err([P[x["view"]] for x in g_], [x["uv"] for x in g_], X)
            if e.max() < cl_px:
                break
            g_.pop(int(np.argmax(e)))
            X = None
        if X is not None and free_gate is not None and free_frac(X, deps, K, Tcw, W, H) > free_gate:
            X = None
        if X is not None and len(g_) >= 2 and np.linalg.norm(X[0] - prevJ[s][0]) < 0.15:
            res[s] = dict(J=X, n_view=len(g_), tri_ok=np.ones(21, bool), redetect=True, mem=[_slim(x) for x in g_])
    return res


FREE_MARGIN = 0.03                # m: khop nam truoc mat do duoc hon muc nay = vi pham khong gian trong


def free_frac(X, deps, K, Tcw, W, H, margin=FREE_MARGIN):
    """Ti le (tren moi camera, moi khop chieu vao anh co do sau) khop X (21,3) nam truoc mat do duoc > margin."""
    n = bad = 0
    for k, dep in enumerate(deps):
        pc = X @ Tcw[k][:3, :3].T + Tcw[k][:3, 3]
        z = pc[:, 2]
        ok = z > 0.05
        uv = (pc[ok] @ K.T)[:, :2] / z[ok, None]
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ins = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        D = dep[v[ins], u[ins]]
        val = D > 0
        n += int(val.sum())
        bad += int((D[val] > z[ok][ins][val] + margin).sum())
    return bad / n if n else 0.0


def _slim(x: dict) -> dict:
    """Thanh vien cua mot tay da ghep: camera, 21 diem 2D, tham so MANO (neu co) -> cho buoc khop MANO RGB-D."""
    return dict(view=int(x["view"]), uv=np.asarray(x["uv"], float), side=x.get("side"), mano=x.get("mano"))


def batch_rerun(model, bgrs, reqs):
    """Gom cac lan chay lai (k, hop, ben) -> MOT luot mo hinh; dau ra theo thu tu reqs."""
    if not reqs:
        return []
    items, pos = [[] for _ in bgrs], []
    for (k, b, s) in reqs:
        pos.append((k, len(items[k])))
        items[k].append((b, s, 0.0))
    outs = model.run_multi(bgrs, items)
    return [outs[k][j] for (k, j) in pos]


def procrustes(P, G):
    mp, mg = P.mean(0), G.mean(0)
    X, Y = P - mp, G - mg
    U, S, Vt = np.linalg.svd(X.T @ Y)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    Rm = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (X ** 2).sum()
    return s * X @ Rm + mg


# ------------------------------------------------------------------ cau hinh thoi gian thuc
def run_rt(a, d, info, z, model, det, K, Twc, frames, out, part, clip, ci, nclips, t_all):
    from palm.sim.hand_rt import HandTracker
    n = info["n"]
    if a.skip_blocks:
        model.model.backbone.skip_blocks = True
    tr = HandTracker(det, model, K, Twc, views_per_hand=a.vph, det_every=a.det_every, det_delay=a.det_delay)
    V = len(Twc)
    pred = np.full((len(frames), 2, 21, 3), np.nan)
    gt = np.full((len(frames), 2, 21, 3), np.nan)
    hpx = np.zeros((len(frames), 2, V), np.int64)
    fidx = {f: i for i, f in enumerate(frames)}
    tms, modes = [], []
    for f in range(n):
        bgrs, deps = [], []
        for k in range(V):
            bgrs.append(cv2.imread(str(d / f"cam{k}" / "rgb" / f"{f:05d}.jpg")))
            dep = np.array(Image.open(d / f"cam{k}" / "depth" / f"{f:05d}.png"))
            deps.append(d435_noise(dep, seed=(int(info["seed"]) * 7919 + k * 104729 + f + 17) % (2 ** 32)) / 1000.0)
        t1 = time.time()
        r = tr.step(bgrs, deps)
        tms.append(time.time() - t1)
        modes.append(tr.mode)
        if f in fidx:
            fi = fidx[f]
            for k in range(V):
                msk = np.array(Image.open(d / f"cam{k}" / "mask" / f"{f:05d}.png"))
                for si in range(2):
                    hpx[fi, si, k] = int((msk == 2 + si).sum())
            for si, s in enumerate(SIDES):
                if z[f"{s}_ok"][f]:
                    gt[fi, si] = z[f"{s}_j21"][f]
                if r.get(s) is not None:
                    pred[fi, si] = r[s]
    ev = np.isfinite(gt).all((2, 3)) & ((hpx >= HAND_PX).sum(2) >= 2)
    ok = np.isfinite(pred).all((2, 3)) & ev
    e = np.linalg.norm(pred - gt, axis=3) * 1000
    mpj = np.where(ok, e.mean(2), np.nan)
    wr = np.where(ok, e[..., 0], np.nan)
    pa = np.full(ok.shape, np.nan)
    for fi, si in zip(*np.nonzero(ok)):
        pa[fi, si] = np.linalg.norm(procrustes(pred[fi, si], gt[fi, si]) - gt[fi, si], axis=1).mean() * 1000
    np.savez_compressed(out / f"{clip}.npz", frames=np.array(frames), gt=gt, hpx=hpx, ev=ev, mv_pred=pred,
                        mv_mpjpe=mpj, mv_wrist=wr, mv_pa=pa, ms=np.array(tms), modes=np.array(modes))
    rec = dict(clip=clip, n_eval=int(ev.sum()), ms_per_frame=float(np.median(tms) * 1000),
               ms_p95=float(np.percentile(tms, 95) * 1000), frac_detect=float(np.mean([m_ == "detect" for m_ in modes])),
               mv_mpjpe_med=float(np.nanmedian(mpj[ev])) if ok.any() else None, mv_det=float(ok.sum() / max(ev.sum(), 1)))
    with open(part, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    print(f"[{ci + 1}/{nclips} {time.time() - t_all:.0f}s] {json.dumps(rec)}", flush=True)


# ------------------------------------------------------------------ chay
def main():
    a = parse()
    data = Path(a.data).expanduser()
    root = data / "render" / a.pas
    out = data / "eval_hand" / a.name
    out.mkdir(parents=True, exist_ok=True)
    part = out / "summary.partial.jsonl"
    cfg = dict(vars(a))
    done = set()
    if part.exists():
        lines = [json.loads(x) for x in part.read_text().splitlines() if x.strip()]
        if lines and lines[0].get("cfg") == cfg:
            done = {x["clip"] for x in lines[1:]}
        else:
            part.unlink()
    if not part.exists():
        part.write_text(json.dumps(dict(cfg=cfg)) + "\n")
    clips = sorted(p.parent.name for p in root.glob("*/DONE"))
    if a.clips:
        keep = {c["clip"] for c in json.loads(Path(a.clips).read_text())}
        clips = [c for c in clips if c in keep]
    if a.limit:
        clips = clips[:a.limit]
    det = (Detector(graph=bool(a.graph) and a.method in ("wilor", "wilor_rt")) if a.method != "mediapipe" else None)
    model = (MeshReg("wilor" if a.method == "wilor_rt" else a.method, fp16=a.fp16, gpu_crop=a.gpu_crop,
                     graph=bool(a.graph) and a.method in ("wilor", "wilor_rt")) if a.method in ("wilor", "hamer", "wilor_rt")
             else RTM() if a.method == "rtmpose" else None)
    t_all = time.time()
    for ci, clip in enumerate(clips):
        if clip in done:
            continue
        d = root / clip
        info = json.loads((d / "cams.json").read_text())
        z = np.load(data / "clips" / f"{clip}.npz")
        n = info["n"]
        K = np.array(info["K"])
        Twc = [np.array(c["T_world_cam"]) for c in info["cams"]]
        Tcw = [np.linalg.inv(T) for T in Twc]
        P = [K @ T[:3, :] for T in Tcw]
        V = len(Twc)
        mp_ = MP(V) if a.method == "mediapipe" else None
        frames = list(range(0, n, a.stride))
        if a.method == "wilor_rt":                       # cau hinh thoi gian thuc: chay MOI khung, cham khung stride
            run_rt(a, d, info, z, model, det, K, Twc, frames, out, part, clip, ci, len(clips), t_all)
            continue
        pred = {m: np.full((len(frames), 2, 21, 3), np.nan) for m in ("tri", "lift", "hyb", "mv")}
        prev = {"left": None, "right": None}
        prevJ = {"left": None, "right": None}
        gt = np.full((len(frames), 2, 21, 3), np.nan)
        hpx = np.zeros((len(frames), 2, V), np.int64)
        nview = np.zeros((len(frames), 2, 21), np.int8)
        tms = []
        for fi, f in enumerate(frames):
            per, outs, bgrs = [], [], []
            for k in range(V):
                rgb = np.array(Image.open(d / f"cam{k}" / "rgb" / f"{f:05d}.jpg"))[..., :3]
                dep = np.array(Image.open(d / f"cam{k}" / "depth" / f"{f:05d}.png"))
                if a.depth == "d435":
                    dep = d435_noise(dep, seed=(int(info["seed"]) * 7919 + k * 104729 + f + 17) % (2 ** 32))
                msk = np.array(Image.open(d / f"cam{k}" / "mask" / f"{f:05d}.png"))
                for si in range(2):
                    hpx[fi, si, k] = int((msk == 2 + si).sum())
                t1 = time.time()
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                bgrs.append(bgr)
                if a.method == "mediapipe":
                    r = mp_(rgb, k)
                elif a.method == "rtmpose":
                    r = model(bgr, det(bgr))
                else:                                            # wilor / hamer: moi hop -> dau ra (dung cho mv)
                    o = model.run_list(bgr, det.all(bgr))
                    outs.append(o)
                    r = {}
                    for x in o:                                  # cach cu: hop tot nhat moi nhan trai/phai
                        if x["side"] not in r:
                            r[x["side"]] = x
                tms.append(time.time() - t1)
                per.append((r, dep / 1000.0))
            if outs:
                deps_m = [dp for (_, dp) in per]
                mv = mv_hands(outs, K, Twc, Tcw, deps_m, prev, None, prevJ=prevJ,
                              rerun_many=lambda reqs: batch_rerun(model, bgrs, reqs))
                for si, s_ in enumerate(SIDES):
                    if s_ in mv:
                        pred["mv"][fi, si] = mv[s_]["J"]
                        prev[s_] = mv[s_]["J"][0] if mv[s_]["n_view"] >= 2 else prev[s_]
                        prevJ[s_] = mv[s_]["J"] if mv[s_]["n_view"] >= 2 else prevJ[s_]
                    else:
                        prev[s_] = prevJ[s_] = None
            for si, s in enumerate(SIDES):
                if z[f"{s}_ok"][f]:
                    gt[fi, si] = z[f"{s}_j21"][f]
                lifts = []
                for k, (r, dep) in enumerate(per):
                    if s in r and "j3" in r[s]:
                        pc = lift_one(r[s]["j3"], r[s]["uv"], K, dep)
                        lifts.append(pc @ Twc[k][:3, :3].T + Twc[k][:3, 3])
                if lifts:
                    pred["lift"][fi, si] = np.median(np.stack(lifts), 0)
                for j in range(21):
                    Ps, uvs, ws = [], [], []
                    for k, (r, _) in enumerate(per):
                        if s in r and r[s]["conf"][j] > 0.2:
                            Ps.append(P[k]); uvs.append(r[s]["uv"][j]); ws.append(r[s]["conf"][j])
                    if len(Ps) >= 2:
                        X, nv = triangulate(Ps, uvs, ws)
                        if X is not None:
                            pred["tri"][fi, si, j] = X
                            nview[fi, si, j] = nv
                tri_ok = np.isfinite(pred["tri"][fi, si]).all()
                pred["hyb"][fi, si] = pred["tri"][fi, si] if tri_ok else pred["lift"][fi, si]
        ev = np.isfinite(gt).all((2, 3)) & ((hpx >= HAND_PX).sum(2) >= 2)
        rec = dict(clip=clip, n_eval=int(ev.sum()), ms_per_view=float(np.median(tms) * 1000) if tms else None)
        res = {}
        for m, Pm in pred.items():
            ok = np.isfinite(Pm).all((2, 3)) & ev
            e = np.linalg.norm(Pm - gt, axis=3) * 1000                 # (F,2,21)
            mpj = np.where(ok, e.mean(2), np.nan)
            wr = np.where(ok, e[..., 0], np.nan)
            pa = np.full(ok.shape, np.nan)
            for fi, si in zip(*np.nonzero(ok)):
                pa[fi, si] = np.linalg.norm(procrustes(Pm[fi, si], gt[fi, si]) - gt[fi, si], axis=1).mean() * 1000
            res[m] = dict(mpjpe=mpj, wrist=wr, pa=pa)
            rec[f"{m}_mpjpe_med"] = float(np.nanmedian(mpj[ev])) if ok.any() else None
            rec[f"{m}_det"] = float(ok.sum() / max(ev.sum(), 1))
        np.savez_compressed(out / f"{clip}.npz", frames=np.array(frames), gt=gt, hpx=hpx, ev=ev, nview=nview,
                            **{f"{m}_pred": pred[m] for m in pred},
                            **{f"{m}_{k}": v for m, dd in res.items() for k, v in dd.items()})
        with open(part, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        print(f"[{ci + 1}/{len(clips)} {time.time() - t_all:.0f}s] {json.dumps(rec)}", flush=True)
    print("XONG", flush=True)


if __name__ == "__main__":
    main()
