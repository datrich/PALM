"""FoundationPose theo doi DA CAMERA theo lo: 1 lan render + 1 lan chay mang refiner cho ca V camera (thay vi V lan).

Sao tu learning/training/predict_pose_refine.py (make_crop_data_batch, PoseRefinePredictor.predict) cua FoundationPose,
chi doi: anh quan sat rgb / xyz_map la LO theo camera (V,H,W,3) thay vi 1 anh expand; pose (V,4,4) la pose vat trong
tung camera. K dung chung (4 camera D435 cung noi tai). Moi buoc lap tinh y het ban goc cho tung phan tu cua lo, nen ket
qua ~ goi track_one tung camera voi cung pose dau (kiem bang test_fp_multi tren the CPU server).
"""
from __future__ import annotations

import numpy as np
import torch


_WPK = {}


def _wp_kernels():
    """Kernel erode / bilateral cua FoundationPose (Utils.py) chep NGUYEN than, chi them chi so lo b (mang 3 chieu)."""
    if _WPK:
        return _WPK
    import warp as wp

    @wp.kernel(enable_backward=False)
    def erode3(depth: wp.array(dtype=float, ndim=3), out: wp.array(dtype=float, ndim=3), radius: int,
               depth_diff_thres: float, ratio_thres: float, zfar: float):
        b, h, w = wp.tid()
        H = depth.shape[1]
        W = depth.shape[2]
        if w >= W or h >= H:
            return
        d_ori = depth[b, h, w]
        if d_ori < 0.001 or d_ori >= zfar:
            out[b, h, w] = 0.0
        bad_cnt = float(0)
        total = float(0)
        for u in range(w - radius, w + radius + 1):
            if u < 0 or u >= W:
                continue
            for v in range(h - radius, h + radius + 1):
                if v < 0 or v >= H:
                    continue
                cur_depth = depth[b, v, u]
                total += 1.0
                if cur_depth < 0.001 or cur_depth >= zfar or abs(cur_depth - d_ori) > depth_diff_thres:
                    bad_cnt += 1.0
        if bad_cnt / total > ratio_thres:
            out[b, h, w] = 0.0
        else:
            out[b, h, w] = d_ori

    @wp.kernel(enable_backward=False)
    def bilateral3(depth: wp.array(dtype=float, ndim=3), out: wp.array(dtype=float, ndim=3), radius: int, zfar: float,
                   sigmaD: float, sigmaR: float):
        b, h, w = wp.tid()
        H = depth.shape[1]
        W = depth.shape[2]
        if w >= W or h >= H:
            return
        out[b, h, w] = 0.0
        mean_depth = float(0.0)
        num_valid = int(0)
        for u in range(w - radius, w + radius + 1):
            if u < 0 or u >= W:
                continue
            for v in range(h - radius, h + radius + 1):
                if v < 0 or v >= H:
                    continue
                cur_depth = depth[b, v, u]
                if cur_depth >= 0.001 and cur_depth < zfar:
                    num_valid += 1
                    mean_depth += cur_depth
        if num_valid == 0:
            return
        mean_depth /= float(num_valid)
        depthCenter = depth[b, h, w]
        sum_weight = float(0.0)
        sum = float(0.0)
        for u in range(w - radius, w + radius + 1):
            if u < 0 or u >= W:
                continue
            for v in range(h - radius, h + radius + 1):
                if v < 0 or v >= H:
                    continue
                cur_depth = depth[b, v, u]
                if cur_depth >= 0.001 and cur_depth < zfar and abs(cur_depth - mean_depth) < 0.01:
                    weight = wp.exp(-float((u - w) * (u - w) + (h - v) * (h - v)) / (2.0 * sigmaD * sigmaD)
                                    - (depthCenter - cur_depth) * (depthCenter - cur_depth) / (2.0 * sigmaR * sigmaR))
                    sum_weight += weight
                    sum += weight * cur_depth
        if sum_weight > 0 and num_valid > 0:
            out[b, h, w] = sum / sum_weight

    _WPK.update(wp=wp, erode=erode3, bil=bilateral3)
    return _WPK


def filter_depth_batch(D, radius=2, depth_diff_thres=0.001, ratio_thres=0.8, zfar=100.0, sigmaD=2.0, sigmaR=100000.0):
    """erode_depth roi bilateral_filter_depth cua FoundationPose cho CA LO (B,H,W) torch float32 cuda: 2 lan khoi chay
    warp thay vi 2B lan, dau ra cap phat bang torch (kernel ghi moi diem anh). Ket qua giong het ban goc tung anh
    (cung than kernel, cung thu tu cong) - kiem bang palm.sim.check_filter_depth."""
    K = _wp_kernels()
    wp = K["wp"]
    D = D.contiguous().float()
    E = torch.empty_like(D)
    O = torch.empty_like(D)
    wp.launch(K["erode"], dim=tuple(D.shape), inputs=[wp.from_torch(D), wp.from_torch(E), radius, depth_diff_thres,
                                                    ratio_thres, zfar], device="cuda")
    wp.launch(K["bil"], dim=tuple(D.shape), inputs=[wp.from_torch(E), wp.from_torch(O), radius, zfar, sigmaD, sigmaR],
              device="cuda")
    return O


def make_crop_data_multi(render_size, ob_in_cams, mesh, rgbs, K, crop_ratio, xyz_maps, mesh_diameter, cfg, glctx,
                         mesh_tensors, dataset):
    import kornia
    from learning.datasets.h5_dataset import BatchPoseData
    from Utils import compute_crop_window_tf_batch, nvdiffrast_render, transform_pts
    H, W = rgbs.shape[1:3]
    tf_to_crops = compute_crop_window_tf_batch(pts=mesh.vertices, H=H, W=W, poses=ob_in_cams, K=K, crop_ratio=crop_ratio,
                                               out_size=(render_size[1], render_size[0]), method="box_3d",
                                               mesh_diameter=mesh_diameter)
    poseA = torch.as_tensor(ob_in_cams, dtype=torch.float, device="cuda")
    bbox2d_crop = torch.as_tensor(np.array([0, 0, cfg["input_resize"][0] - 1, cfg["input_resize"][1] - 1]).reshape(2, 2),
                                  device="cuda", dtype=torch.float)
    bbox2d_ori = transform_pts(bbox2d_crop, tf_to_crops.inverse()).reshape(-1, 4)
    extra = {}
    rgb_r, depth_r, _ = nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=poseA, context="cuda", get_normal=False, glctx=glctx,
                                          mesh_tensors=mesh_tensors, output_size=cfg["input_resize"], bbox2d=bbox2d_ori,
                                          use_light=True, extra=extra)
    rgb_rs = rgb_r.permute(0, 3, 1, 2) * 255
    xyz_map_rs = extra["xyz_map"].permute(0, 3, 1, 2)
    Ks = torch.as_tensor(K, device="cuda", dtype=torch.float).reshape(1, 3, 3)
    rgbBs = kornia.geometry.transform.warp_perspective(rgbs.permute(0, 3, 1, 2), tf_to_crops, dsize=render_size,
                                                       mode="bilinear", align_corners=False)
    rgbAs = rgb_rs if rgb_rs.shape[-2:] == cfg["input_resize"] else kornia.geometry.transform.warp_perspective(
        rgb_rs, tf_to_crops, dsize=render_size, mode="bilinear", align_corners=False)
    xyz_mapAs = xyz_map_rs if xyz_map_rs.shape[-2:] == cfg["input_resize"] else kornia.geometry.transform.warp_perspective(
        xyz_map_rs, tf_to_crops, dsize=render_size, mode="nearest", align_corners=False)
    xyz_mapBs = kornia.geometry.transform.warp_perspective(xyz_maps.permute(0, 3, 1, 2), tf_to_crops, dsize=render_size,
                                                           mode="nearest", align_corners=False)
    md = torch.ones((len(rgbAs)), dtype=torch.float, device="cuda") * mesh_diameter
    pd = BatchPoseData(rgbAs=rgbAs, rgbBs=rgbBs, depthAs=None, depthBs=None, normalAs=None, normalBs=None, poseA=poseA,
                       poseB=None, xyz_mapAs=xyz_mapAs, xyz_mapBs=xyz_mapBs, tf_to_crops=tf_to_crops, Ks=Ks,
                       mesh_diameters=md)
    return dataset.transform_batch(batch=pd, H_ori=H, W_ori=W, bound=1)


@torch.no_grad()
def refine_multi(refiner, rgbs, xyz_maps, K, ob_in_cams, mesh, mesh_tensors, glctx, mesh_diameter, iteration):
    """rgbs (V,H,W,3) float cuda, xyz_maps (V,H,W,3) cuda, ob_in_cams (V,4,4) pose he luoi TRUNG TAM -> (V,4,4)."""
    from learning.training.predict_pose_refine import egocentric_delta_pose_to_pose
    from Utils import so3_exp_map
    cfg = refiner.cfg
    B_in_cams = torch.as_tensor(ob_in_cams, device="cuda", dtype=torch.float)
    tn = cfg["trans_normalizer"]
    if not isinstance(tn, float):
        tn = torch.as_tensor(list(tn), device="cuda", dtype=torch.float).reshape(1, 3)
    for _ in range(iteration):
        pd = make_crop_data_multi(cfg.input_resize, B_in_cams, mesh, rgbs, K, cfg["crop_ratio"], xyz_maps, mesh_diameter,
                                  cfg, glctx, mesh_tensors, refiner.dataset)
        A = torch.cat([pd.rgbAs.cuda(), pd.xyz_mapAs.cuda()], dim=1).float()
        Bb = torch.cat([pd.rgbBs.cuda(), pd.xyz_mapBs.cuda()], dim=1).float()
        with torch.cuda.amp.autocast(enabled=refiner.amp):
            out = refiner.model(A, Bb)
        out = {k: v.float() for k, v in out.items()}
        if cfg["trans_rep"] != "tracknet":
            raise NotImplementedError(f"trans_rep {cfg['trans_rep']}")
        trans_delta = out["trans"] if cfg["normalize_xyz"] else torch.tanh(out["trans"]) * tn
        if cfg["rot_rep"] != "axis_angle":
            raise NotImplementedError(f"rot_rep {cfg['rot_rep']}")
        rot = so3_exp_map(torch.tanh(out["rot"]) * cfg["rot_normalizer"]).permute(0, 2, 1)
        if cfg["normalize_xyz"]:
            trans_delta = trans_delta * (mesh_diameter / 2)
        B_in_cams = egocentric_delta_pose_to_pose(pd.poseA, trans_delta=trans_delta, rot_mat_delta=rot)
    return B_in_cams


class GraphRefiner:
    """refine_multi bang CUDA graph (cho Windows/WDDM, noi moi lan khoi chay kernel / dong bo dat).

    Moi vong tinh chinh = graph A (cua so cat, ma tran chieu, toa do clip, cat theo hop bao) -> dr.rasterize chay
    thuong (bo raster CUDA cua nvdiffrast doc so dem ve CPU, khong bat duoc) -> graph B (noi suy xyz, texture, chieu
    sang, lat, 2 phep warp kornia, chuan hoa xyz nhu transform_batch, mang refiner, cap nhat pose ghi thang vao bo dem
    pose). Chep dung thu tu phep tinh cua make_crop_data_multi / nvdiffrast_render(use_light) / transform_batch; chi
    khac: nghich dao 3x3 cua cua so cat dung cong thuc dong (torch.inverse/cusolver khong bat duoc graph) - sai khac
    ~1e-7 tuong doi; ban do phap tuyen (khong dung khi tinh chinh) bo qua. Bat san cho moi so camera trong `views`.
    """

    def __init__(self, est, K, H=480, W=640, views=(1, 2, 3, 4)):
        from Utils import glcam_in_cvcam, projection_matrix_from_intrinsics, to_homo_torch
        self.est, self.H, self.W = est, H, W
        ref = est.refiner
        self.ref, self.cfg = ref, ref.cfg
        cfg = self.cfg
        self.rs = tuple(cfg.input_resize)
        self.mt = est.mesh_tensors
        self.diam = est.diameter
        # cua so cat tinh nhu compute_crop_window_tf_batch: torch.tensor(list) / torch.as_tensor(K) suy kieu tu du lieu
        # (diameter np.float64, K float64 -> tinh bang float64, ket qua gan vao ma tran float32) - dung kieu khac lam
        # .round() cua bien cua so lech 1 px o vai khung
        r = est.diameter * cfg["crop_ratio"] / 2
        self.offsets = torch.tensor([0, 0, 0, r, 0, 0, -r, 0, 0, 0, r, 0, 0, -r, 0], device="cuda").reshape(-1, 3)
        self.Kc = torch.as_tensor(K, device="cuda")
        self.bbox_crop = torch.as_tensor(np.array([0, 0, self.rs[0] - 1, self.rs[1] - 1]).reshape(2, 2), device="cuda",
                                         dtype=torch.float)
        self.glcam = torch.tensor(glcam_in_cvcam, device="cuda", dtype=torch.float)[None]
        self.proj = torch.as_tensor(projection_matrix_from_intrinsics(K, height=H, width=W, znear=0.001, zfar=100)
                                    .reshape(-1, 4, 4), device="cuda", dtype=torch.float)
        self.pos_homo = to_homo_torch(self.mt["pos"])
        self.light_neg = -torch.as_tensor(np.array([0, 0, 1]), dtype=torch.float, device="cuda")
        tn = cfg["trans_normalizer"]
        self.tn = tn if isinstance(tn, float) else torch.as_tensor(list(tn), device="cuda", dtype=torch.float).reshape(1, 3)
        if cfg["trans_rep"] != "tracknet" or cfg["rot_rep"] != "axis_angle":
            raise NotImplementedError("chi ho tro trans_rep tracknet + rot_rep axis_angle")
        self.pool = torch.cuda.graph_pool_handle()
        self.S = {}
        for v in sorted(views, reverse=True):
            self._capture(v)

    # ---- cac buoc (chay ca khi bat graph lan khoi dong)
    def _pre(self, s):
        from kornia.core.utils import _inverse_3x3_closed_form
        from Utils import transform_pts
        B, V, H, W = s["B"], s["V"], self.H, self.W
        out_size = (self.rs[1], self.rs[0])
        pts = B[:, :3, 3].reshape(-1, 1, 3) + self.offsets.reshape(1, -1, 3)        # compute_crop_window_tf_batch box_3d
        projected = (self.Kc @ pts.reshape(-1, 3).T).T
        uvs = (projected[:, :2] / projected[:, 2:3]).reshape(V, -1, 2)
        center = uvs[:, 0]
        radius = torch.abs(uvs - center.reshape(-1, 1, 2)).reshape(V, -1).max(axis=-1)[0].reshape(-1)
        left, right = (center[:, 0] - radius).round(), (center[:, 0] + radius).round()
        top, bottom = (center[:, 1] - radius).round(), (center[:, 1] + radius).round()
        tf = torch.eye(3, device="cuda")[None].expand(V, -1, -1).contiguous()
        tf[:, 0, 2] = -left
        tf[:, 1, 2] = -top
        new_tf = torch.eye(3, device="cuda")[None].expand(V, -1, -1).contiguous()
        new_tf[:, 0, 0] = out_size[0] / (right - left)
        new_tf[:, 1, 1] = out_size[1] / (bottom - top)
        tfc = new_tf @ tf
        bb = transform_pts(self.bbox_crop, _inverse_3x3_closed_form(tfc)).reshape(-1, 4)
        mtx = self.proj @ (self.glcam @ B)                                            # nvdiffrast_render, truoc raster
        pos_clip = (mtx[:, None] @ self.pos_homo[None, ..., None])[..., 0]
        l, t, r, b = bb[:, 0], H - bb[:, 1], bb[:, 2], H - bb[:, 3]
        ct = torch.eye(4, dtype=torch.float, device="cuda").reshape(1, 4, 4).expand(V, 4, 4).contiguous()
        ct[:, 0, 0] = W / (r - l)
        ct[:, 1, 1] = H / (t - b)
        ct[:, 3, 0] = (W - r - l) / (r - l)
        ct[:, 3, 1] = (H - t - b) / (t - b)
        s["tfc"].copy_(tfc)
        s["pos_clip"].copy_(pos_clip @ ct)

    def _post(self, s):
        import kornia
        import torch.nn.functional as F
        from Utils import so3_exp_map, transform_dirs, transform_pts
        from learning.training.predict_pose_refine import egocentric_delta_pose_to_pose
        import nvdiffrast.torch as dr
        mt, cfg, V, B, rast, tfc = self.mt, self.cfg, s["V"], s["B"], s["rast"], s["tfc"]
        pos_idx = mt["faces"]
        pts_cam = transform_pts(mt["pos"], B)
        xyz_map, _ = dr.interpolate(pts_cam, rast, pos_idx)
        if "tex" in mt:
            texc, _ = dr.interpolate(mt["uv"], rast, mt["uv_idx"])
            color = dr.texture(mt["tex"], texc, filter_mode="linear")
        else:
            color, _ = dr.interpolate(mt["vertex_color"], rast, pos_idx)
        vnormals_cam = transform_dirs(mt["vnormals"], B)
        diffuse = (F.normalize(vnormals_cam, dim=-1) * F.normalize(self.light_neg, dim=-1)).sum(dim=-1).clip(0, 1)[..., None]
        diffuse_map, _ = dr.interpolate(diffuse, rast, pos_idx)
        color = color * 0.8 + diffuse_map * color * 0.5
        color = color.clip(0, 1)
        color = color * torch.clamp(rast[..., -1:], 0, 1)
        color = torch.flip(color, dims=[1])
        xyz_map = torch.flip(xyz_map, dims=[1])
        rgbAs = color.permute(0, 3, 1, 2) * 255                                         # make_crop_data_multi
        xyzAs = xyz_map.permute(0, 3, 1, 2)
        rgbBs = kornia.geometry.transform.warp_perspective(s["rg"].permute(0, 3, 1, 2), tfc, dsize=self.rs,
                                                           mode="bilinear", align_corners=False)
        if rgbAs.shape[-2:] != tuple(cfg["input_resize"]):
            rgbAs = kornia.geometry.transform.warp_perspective(rgbAs, tfc, dsize=self.rs, mode="bilinear", align_corners=False)
        if xyzAs.shape[-2:] != tuple(cfg["input_resize"]):
            xyzAs = kornia.geometry.transform.warp_perspective(xyzAs, tfc, dsize=self.rs, mode="nearest", align_corners=False)
        xyzBs = kornia.geometry.transform.warp_perspective(s["xyz"].permute(0, 3, 1, 2), tfc, dsize=self.rs, mode="nearest",
                                                           align_corners=False)
        md = torch.ones((V,), dtype=torch.float, device="cuda") * self.diam             # transform_batch
        rgbAs = rgbAs.float() / 255.0
        rgbBs = rgbBs.float() / 255.0
        mesh_radius = md / 2
        xyzs = []
        for X in (xyzAs, xyzBs):
            invalid = X[:, 2:3] < 0.1
            X = X - B[:, :3, 3].reshape(V, 3, 1, 1)
            if cfg["normalize_xyz"]:
                X = X * (1 / mesh_radius.reshape(V, 1, 1, 1))
                invalid = invalid.expand(V, 3, -1, -1) | (torch.abs(X) >= 2)
                X[invalid.expand(V, 3, -1, -1)] = 0
            xyzs.append(X)
        A = torch.cat([rgbAs, xyzs[0]], dim=1).float()
        Bb = torch.cat([rgbBs, xyzs[1]], dim=1).float()
        with torch.cuda.amp.autocast(enabled=self.ref.amp):
            out = self.ref.model(A, Bb)
        out = {k: v.float() for k, v in out.items()}
        trans_delta = out["trans"] if cfg["normalize_xyz"] else torch.tanh(out["trans"]) * self.tn
        rot = so3_exp_map(torch.tanh(out["rot"]) * cfg["rot_normalizer"]).permute(0, 2, 1)
        if cfg["normalize_xyz"]:
            trans_delta = trans_delta * (self.diam / 2)
        B.copy_(egocentric_delta_pose_to_pose(B, trans_delta=trans_delta, rot_mat_delta=rot))

    def _raster(self, s):
        import nvdiffrast.torch as dr
        rast, _ = dr.rasterize(self.est.glctx, s["pos_clip"], self.mt["faces"], resolution=np.asarray(self.rs))
        s["rast"].copy_(rast)

    def _capture(self, V):
        H, W, N = self.H, self.W, len(self.mt["pos"])
        s = dict(V=V, B=torch.eye(4, device="cuda")[None].repeat(V, 1, 1),
                 rg=torch.zeros(V, H, W, 3, device="cuda"), xyz=torch.zeros(V, H, W, 3, device="cuda"),
                 tfc=torch.zeros(V, 3, 3, device="cuda"), pos_clip=torch.zeros(V, N, 4, device="cuda"),
                 rast=torch.zeros(V, self.rs[0], self.rs[1], 4, device="cuda"))   # resolution=[H, W]
        s["B"][:, 2, 3] = 0.6                                       # pose gia de khoi dong (vat truoc camera)
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st), torch.no_grad():
            for _ in range(2):
                self._pre(s); self._raster(s); self._post(s)
                s["B"].copy_(torch.eye(4, device="cuda")[None].repeat(V, 1, 1)); s["B"][:, 2, 3] = 0.6
        torch.cuda.current_stream().wait_stream(st)
        ga, gb = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.no_grad():
            with torch.cuda.graph(ga, pool=self.pool):
                self._pre(s)
            self._raster(s)
            with torch.cuda.graph(gb, pool=self.pool):
                self._post(s)
        s["ga"], s["gb"] = ga, gb
        self.S[V] = s

    @torch.no_grad()
    def __call__(self, rg, xyz, ob_in_cams, iteration):
        """Nhu refine_multi: rg/xyz (V,H,W,3) cuda, ob_in_cams (V,4,4) he luoi trung tam -> (V,4,4) moi (ban sao)."""
        V = len(ob_in_cams)
        s = self.S[V]
        s["B"].copy_(ob_in_cams)
        s["rg"].copy_(rg)
        s["xyz"].copy_(xyz)
        for _ in range(iteration):
            s["ga"].replay()
            self._raster(s)
            s["gb"].replay()
        return s["B"].clone()


class MultiViewTracker:
    """Giu 1 pose ghep (the gioi <- vat). Moi khung: dua pose ghep vao tung camera, refine theo lo, ghep lai.
    graph=True: tinh chinh bang GraphRefiner (CUDA graph) thay refine_multi."""

    def __init__(self, est, Twc: list, K: np.ndarray, iteration: int = 2, graph: bool = False):
        from Utils import bilateral_filter_depth, depth2xyzmap_batch, erode_depth
        self.est, self.K, self.it = est, K, iteration
        self.Twc = torch.as_tensor(np.stack(Twc), device="cuda", dtype=torch.float)
        self.Tcw = torch.linalg.inv(self.Twc)
        self.tfc = est.get_tf_to_centered_mesh()          # pose he goc = pose he trung tam @ tfc
        self.tfc_inv = torch.linalg.inv(self.tfc)
        self._erode, self._bil, self._xyz = erode_depth, bilateral_filter_depth, depth2xyzmap_batch
        self.Kt = torch.as_tensor(K, dtype=torch.float, device="cuda")
        self.graph = GraphRefiner(est, K, views=range(1, len(Twc) + 1)) if graph else None

    def prep(self, rgbs: np.ndarray, depths: np.ndarray):
        # chep uint8 roi doi float tren GPU (it hon 4 lan du lieu qua PCIe, cung gia tri); loc do sau ca lo 1 lan
        # (filter_depth_batch == erode_depth + bilateral_filter_depth tung anh, giong het)
        rg = torch.as_tensor(np.ascontiguousarray(rgbs), device="cuda").float()
        D = filter_depth_batch(torch.as_tensor(np.ascontiguousarray(depths), device="cuda", dtype=torch.float))
        xyz = self._xyz(D, self.Kt[None].expand(len(D), -1, -1), zfar=np.inf)
        return rg, xyz

    def step(self, T_world_obj: np.ndarray, rgbs, depths, views: list[int], it: int | None = None, prepped=None):
        """Tra ve pose the gioi <- vat (he luoi goc) cua tung camera trong `views`, (len(views),4,4) numpy.
        prepped: (rg, xyz) da tinh tu prep() (dung lai khi tinh chinh them tren cung khung)."""
        rg, xyz = prepped if prepped is not None else self.prep(rgbs, depths)
        self.last_prep = (rg, xyz)
        T = torch.as_tensor(T_world_obj, device="cuda", dtype=torch.float)
        idx = torch.as_tensor(views, device="cuda")
        init = self.Tcw[idx] @ T[None] @ self.tfc_inv[None]                        # he trung tam trong camera
        e = self.est
        if self.graph is not None:
            out = self.graph(rg, xyz, init, it or self.it)
        else:
            out = refine_multi(e.refiner, rg, xyz, self.K, init, e.mesh, e.mesh_tensors, e.glctx, e.diameter, it or self.it)
        Tw = self.Twc[idx] @ out @ self.tfc[None]
        return Tw.cpu().numpy()


@torch.no_grad()
def multiview_register(ests, frames, reg_views, score_views, Twc, K, w_score=None, topk=5, iteration=5, refine_iter=3,
                       prior=None, prior_w=1.0, prior_deg=30.0):
    """Dang ky da camera: moi camera trong reg_views chay register (giu top-k gia thuyet da tinh chinh), dua TAT CA gia
    thuyet ve he the gioi, cham diem tung gia thuyet bang scorer cua FoundationPose trong MOI camera score_views
    (z-score theo camera, trong so w_score), chon gia thuyet tong diem cao nhat, roi tinh chinh chung (refine_multi) tren
    score_views. frames[i] = (rgb, depth_m, mask). prior (4x4 he luoi goc): tru prior_w x (goc lech / prior_deg) vao diem
    -> chi doi huong khi bang chung da camera du manh. Tra ve (T_the_gioi<-vat he luoi goc, thong tin)."""
    from Utils import bilateral_filter_depth, erode_depth
    e0 = ests[0]
    tfc = e0.get_tf_to_centered_mesh()
    tfc_inv = torch.linalg.inv(tfc)
    Twc_t = torch.as_tensor(np.stack(Twc), device="cuda", dtype=torch.float)
    Tcw_t = torch.linalg.inv(Twc_t)
    cands = []
    for i in reg_views:
        rgb, dep, m = frames[i]
        ests[i].register(K=K, rgb=rgb, depth=dep, ob_mask=m, iteration=iteration)
        P = ests[i].poses[:topk]                                    # he trung tam, da xep theo diem cua camera i
        cands.append(Twc_t[i][None] @ P @ tfc[None])
    C = torch.cat(cands)                                            # (N,4,4) the gioi <- vat (he goc)
    total = torch.zeros(len(C), device="cuda")
    w_score = w_score or {j: 1.0 for j in score_views}
    for j in score_views:
        rgb, dep, _ = frames[j]
        d = torch.as_tensor(dep, device="cuda", dtype=torch.float)
        d = bilateral_filter_depth(erode_depth(d, radius=2, device="cuda"), radius=2, device="cuda")
        Pc = Tcw_t[j][None] @ C @ tfc_inv[None]
        s, _ = e0.scorer.predict(mesh=e0.mesh, rgb=rgb, depth=d, K=K, ob_in_cams=Pc.cpu().numpy(), normal_map=None,
                                 mesh_tensors=e0.mesh_tensors, glctx=e0.glctx, mesh_diameter=e0.diameter, get_vis=False)
        s = torch.as_tensor(s, device="cuda", dtype=torch.float).reshape(-1)
        total += w_score[j] * (s - s.mean()) / (s.std() + 1e-6)
    if prior is not None:                                           # uu tien huong gan pose tot gan nhat (tranh lat)
        Rp = torch.as_tensor(np.asarray(prior)[:3, :3], device="cuda", dtype=torch.float)
        c = ((torch.einsum("ij,nij->n", Rp, C[:, :3, :3]) - 1) / 2).clamp(-1, 1)
        total = total - prior_w * torch.rad2deg(torch.arccos(c)) / prior_deg
    best = int(total.argmax())
    T = C[best]
    if refine_iter and score_views:
        from Utils import depth2xyzmap_batch
        rg = torch.as_tensor(np.stack([frames[j][0] for j in score_views]), device="cuda", dtype=torch.float)
        ds = []
        for j in score_views:
            d = torch.as_tensor(frames[j][1], device="cuda", dtype=torch.float)
            ds.append(bilateral_filter_depth(erode_depth(d, radius=2, device="cuda"), radius=2, device="cuda"))
        D = torch.stack(ds)
        Kt = torch.as_tensor(K, dtype=torch.float, device="cuda")
        xyz = depth2xyzmap_batch(D, Kt[None].expand(len(D), -1, -1), zfar=np.inf)
        idx = torch.as_tensor(score_views, device="cuda")
        init = Tcw_t[idx] @ T[None] @ tfc_inv[None]
        out = refine_multi(e0.refiner, rg, xyz, K, init, e0.mesh, e0.mesh_tensors, e0.glctx, e0.diameter, refine_iter)
        Tw = (Twc_t[idx] @ out @ tfc[None]).cpu().numpy()
        return Tw, dict(n_cand=len(C), best_from_view=reg_views[best // topk] if len(reg_views) else None)
    return T.cpu().numpy()[None], dict(n_cand=len(C))


@torch.no_grad()
def silhouette_health(est, T_world_mesh, views, Tcw, K, obj_masks, hand_masks, H=480, W=640, tol_px=0):
    """Do khop bong hinh cua pose (he luoi goc) voi mask bo phan doan o tung camera: render bong (nvdiffrast) R,
    mask vat M, mask tay Hd (phan bi tay che khong tinh). Tra ve list min(precision, recall) theo camera:
    precision = |R n M| / |R - Hd|, recall = |R n M| / |M|."""
    from Utils import nvdiffrast_render
    if not views:
        return []
    tfc_inv = torch.linalg.inv(est.get_tf_to_centered_mesh())
    T = torch.as_tensor(T_world_mesh, device="cuda", dtype=torch.float)
    P = torch.stack([torch.as_tensor(Tcw[i], device="cuda", dtype=torch.float) @ T @ tfc_inv for i in views])
    _, depth, _ = nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=P, glctx=est.glctx, mesh_tensors=est.mesh_tensors)
    R = (depth > 0).cpu().numpy()
    from scipy.ndimage import binary_dilation
    out = []
    for k, i in enumerate(views):
        M, Hd = obj_masks[i], hand_masks[i]
        Md = binary_dilation(M, iterations=tol_px) if tol_px else M        # dung sai mep (vat mong)
        Rd = binary_dilation(R[k], iterations=tol_px) if tol_px else R[k]
        prec = float((R[k] & Md).sum()) / max(1.0, float((R[k] & ~Hd).sum()))
        rec = float((Rd & M).sum()) / max(1.0, float(M.sum()))
        out.append(min(prec, rec))
    return out


@torch.no_grad()
def pose_gate(est, T_world_mesh, frames, Tcw, K, radius, band_px=25, min_frac=0.3, depth_tol=0.02, H=480, W=640,
              min_px=150):
    """Dung pose dang bam (du doan cho khung nay) de kiem mask cua bo phan doan o tung camera (tracking giam phu thuoc
    vao nhan dien): render bong luoi theo pose -> chi giu pixel mask (a) nam trong vung bong noi band_px va (b) co diem 3D
    cach tam vat <= radius + 3 cm (vat don le: cat vat khac dinh vao mask). Neu phan con lai < min_frac vung bong nhin
    thay (mask mat / ket o cho cu) -> thay bang mask suy tu pose: bong & khong phai tay & do sau khop render (< depth_tol).
    frames: list (rgb, do sau, mask vat, mask tay, mask GT) -> (frames moi, che do moi camera: 'giu' / 'cat' / 'pose')."""
    from scipy.ndimage import binary_dilation
    from Utils import nvdiffrast_render
    tfc_inv = torch.linalg.inv(est.get_tf_to_centered_mesh())
    T = torch.as_tensor(T_world_mesh, device="cuda", dtype=torch.float)
    P = torch.stack([torch.as_tensor(Tc, device="cuda", dtype=torch.float) @ T @ tfc_inv for Tc in Tcw])
    _, dren, _ = nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=P, glctx=est.glctx, mesh_tensors=est.mesh_tensors)
    dren = dren.cpu().numpy()
    ctr = np.asarray(T_world_mesh, float)[:3, 3]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    out, modes = [], []
    for k, fr in enumerate(frames):
        rgb, dep, om, hm, g = fr
        S = dren[k] > 0
        vis = S & ~hm
        if vis.sum() < min_px:                               # du doan khong thay vat o camera nay: giu mask goc
            out.append(fr); modes.append("giu")
            continue
        m = om & binary_dilation(S, iterations=band_px)
        v, u = np.nonzero(m & (dep > 0))
        if len(v):
            z = dep[v, u]
            Twc = np.linalg.inv(Tcw[k])
            Pw = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], 1) @ Twc[:3, :3].T + Twc[:3, 3]
            far = np.linalg.norm(Pw - ctr, axis=1) > radius + 0.03
            m[v[far], u[far]] = False
        mode = "cat" if m.sum() < om.sum() else "giu"
        if m.sum() < min_frac * vis.sum():
            cons = vis & (dep > 0) & (np.abs(dep - dren[k]) < depth_tol)
            if cons.sum() >= min_px:
                m, mode = cons, "pose"
        out.append((rgb, dep, m, hm, g))
        modes.append(mode)
    return out, modes


@torch.no_grad()
def recenter(est, T_world_mesh, views, Tcw, K, depths, obj_masks, hand_masks, H=480, W=640, min_px=200):
    """Can tam tinh tien truoc khi tinh chinh (khi co mask bo phan doan): o moi camera, tam 3D (trung vi) cua diem quan
    sat (mask vat & do sau, tru tay) so voi tam 3D cua be mat render theo pose du doan (cung tru vung tay) -> vector lech
    (he the gioi); lay trung vi qua cac camera du diem. Tra ve pose da dich + do lech (m)."""
    from Utils import nvdiffrast_render
    if not views:
        return T_world_mesh, 0.0
    tfc_inv = torch.linalg.inv(est.get_tf_to_centered_mesh())
    T = torch.as_tensor(T_world_mesh, device="cuda", dtype=torch.float)
    P = torch.stack([torch.as_tensor(Tcw[i], device="cuda", dtype=torch.float) @ T @ tfc_inv for i in views])
    _, dren, _ = nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=P, glctx=est.glctx, mesh_tensors=est.mesh_tensors)
    dren = dren.cpu().numpy()
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    def c3(dm, sel, Tcw_i):
        v, u = np.nonzero(sel)
        z = dm[v, u]
        p = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], 1)
        Twc = np.linalg.inv(Tcw_i)
        return np.median(p @ Twc[:3, :3].T + Twc[:3, 3], 0)

    deltas = []
    for k, i in enumerate(views):
        obs = obj_masks[i] & ~hand_masks[i] & (depths[i] > 0)
        ren = (dren[k] > 0) & ~hand_masks[i]
        if obs.sum() < min_px or ren.sum() < min_px:
            continue
        deltas.append(c3(depths[i], obs, Tcw[i]) - c3(dren[k], ren, Tcw[i]))
    if not deltas:
        return T_world_mesh, 0.0
    dlt = np.median(np.stack(deltas), 0)
    out = np.array(T_world_mesh, copy=True)
    out[:3, 3] += dlt
    return out, float(np.linalg.norm(dlt))
