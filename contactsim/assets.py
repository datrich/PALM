"""Tai san cho tung mesh vat (cache): mesh hien thi, khoi loi va cham (CoACD), mau be mat co phap tuyen.

Cache: ~/taskgrasp_ws/contacts/assets/<dataset>/<ma>.npz
  disp_v, disp_f, disp_n : mesh hien thi (<= DISP_FACES mat), phap tuyen dinh
  hull_v, hull_n_off     : dinh cac khoi loi noi lien (m, he vat), offset bat dau tung khoi
  surf_p, surf_n         : SURF_PTS diem mau be mat + phap tuyen (chieu diem cham len be mat that)
  meta (json)            : watertight, the tich, kich thuoc, so khoi, do phinh khoi loi so voi be mat (mm)
"""
from __future__ import annotations

import json
from pathlib import Path

import coacd
import fast_simplification
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .datasets import ROOT, mesh_file

CACHE = ROOT / "contacts/assets"
DISP_FACES, COACD_FACES, SURF_PTS = 40000, 20000, 60000
COACD_KW = dict(threshold=0.04, max_convex_hull=48, preprocess_mode="auto", preprocess_resolution=100,
                max_ch_vertex=128, seed=0)


def _decimate(m: trimesh.Trimesh, faces: int) -> trimesh.Trimesh:
    if len(m.faces) <= faces:
        return m
    v, f = fast_simplification.simplify(m.vertices, m.faces, target_reduction=1 - faces / len(m.faces))
    return trimesh.Trimesh(v, f, process=True)


def build(mesh_key: str) -> Path:
    out = CACHE / f"{mesh_key}.npz"
    if out.exists():
        return out
    path, scale = mesh_file(mesh_key)
    m = trimesh.load(path, force="mesh", process=True)
    m.vertices *= scale
    disp = _decimate(m, DISP_FACES)
    sp, fi = trimesh.sample.sample_surface(m, SURF_PTS, seed=0)
    coacd.set_log_level("error")
    src = _decimate(m, COACD_FACES)
    hulls = [np.asarray(v) for v, f in coacd.run_coacd(coacd.Mesh(src.vertices, src.faces), **COACD_KW)]
    hulls = [h for h in hulls if len(h) >= 4 and trimesh.convex.convex_hull(h).volume > 1e-9]
    hv = np.concatenate(hulls)
    excess = cKDTree(sp).query(hv)[0]
    meta = dict(mesh_key=mesh_key, source=str(path), watertight=bool(m.is_watertight),
                volume_cm3=round(float(abs(m.volume)) * 1e6, 2), extents_m=m.extents.round(4).tolist(),
                faces=len(m.faces), disp_faces=len(disp.faces), n_hulls=len(hulls),
                hull_excess_mm=dict(p50=round(float(np.median(excess)) * 1e3, 2),
                                    p95=round(float(np.percentile(excess, 95)) * 1e3, 2)))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, disp_v=disp.vertices.astype(np.float32), disp_f=disp.faces.astype(np.int32),
                        disp_n=disp.vertex_normals.astype(np.float32), hull_v=hv.astype(np.float32),
                        hull_off=np.cumsum([0] + [len(h) for h in hulls]), surf_p=sp.astype(np.float32),
                        surf_n=m.face_normals[fi].astype(np.float32), meta=json.dumps(meta))
    return out


class Asset:
    def __init__(self, mesh_key: str):
        z = np.load(build(mesh_key))
        self.key = mesh_key
        self.disp_v, self.disp_f, self.disp_n = z["disp_v"], z["disp_f"], z["disp_n"]
        off = z["hull_off"]
        self.hulls = [z["hull_v"][a:b] for a, b in zip(off[:-1], off[1:])]
        self.surf_p, self.surf_n = z["surf_p"], z["surf_n"]
        self.meta = json.loads(str(z["meta"]))
        self._surf_tree = self._disp_tree = None

    @property
    def surf_tree(self) -> cKDTree:
        if self._surf_tree is None:
            self._surf_tree = cKDTree(self.surf_p)
        return self._surf_tree

    @property
    def disp_tree(self) -> cKDTree:
        if self._disp_tree is None:
            self._disp_tree = cKDTree(self.disp_v)
        return self._disp_tree

    def project(self, p: np.ndarray):
        """Diem (K,3) he vat -> diem be mat gan nhat + phap tuyen ngoai."""
        _, i = self.surf_tree.query(p)
        return self.surf_p[i], self.surf_n[i]
