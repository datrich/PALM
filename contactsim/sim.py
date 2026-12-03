"""Scene MuJoCo cho mot chuoi + phat lai kinematic (tay va vat bam dung GT, sim chi tinh va cham).

- Tay MANO (TACO, ARCTIC): 2 x 16 khau la mocap body, moi khau 1 geom mesh = bao loi cac dinh MANO thuoc khau
  (he khau, tu the nghi).  Tay robot (V2D): MJCF Sharpa gan vao mocap o co tay, 22 khop dat qpos theo du lieu.
- Vat: moi phan 1 body co freejoint (body mocap-mocap bi MuJoCo loc va cham), geom = cac khoi loi CoACD.
  Qpos dat thang tu GT moi khung, khong tich phan.
- Loc va cham: tay contype 2 / conaffinity 0, vat contype 1 / conaffinity 3 -> tay-vat, vat-vat; khong tay-tay.
  Seq.exclude bo cap phan (ARCTIC top-bottom). margin: tay 4 mm (bat ca khe ho do sai so fit), vat-vat 3 mm.
- multiccd (mac dinh): mot cap mat-mat cho nhieu diem (vung cham), khong chi 1 diem.
"""
from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .assets import Asset
from .datasets import Seq
from .hands import JOINT_PART, SEG_NAMES, SIDES

HAND_MARGIN, OBJ_MARGIN = 0.004, 0.003
CONTACT_DTYPE = np.dtype([("t", "i4"), ("side", "i1"), ("seg", "i1"), ("part", "i1"), ("part2", "i1"),
                          ("p", "f4", 3), ("n", "f4", 3), ("dist", "f4")])


def _quat(R: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat(scalar_first=True).reshape(*R.shape[:-2], 4)


class Scene:
    def __init__(self, seq: Seq, assets: dict[str, Asset]):
        spec = mujoco.MjSpec()
        spec.option.gravity = [0.0, 0.0, 0.0]          # multiccd + nativeccd mac dinh bat (MuJoCo >= 3.x)
        spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
        spec.memory = 256 << 20
        if seq.robot:
            from .robot import add_robot_hands, finger_of
            hand_bodies = add_robot_hands(spec, seq, HAND_MARGIN)
        else:
            hand_bodies = []
            for side in SIDES:
                h = seq.hands[side]
                for j in range(16):
                    spec.add_mesh(name=f"m_{side}_{j}", uservert=h.v_rest[h.seg == j].ravel().tolist())
                    b = spec.worldbody.add_body(name=f"h_{side}_{j}", mocap=True)
                    b.add_geom(name=f"g_{side}_{j}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m_{side}_{j}",
                               contype=2, conaffinity=0, margin=HAND_MARGIN, rgba=[0.9, 0.7, 0.6, 0.5])
                    hand_bodies.append(f"h_{side}_{j}")
        for p in seq.parts:
            a = assets[p.mesh_key]
            b = spec.worldbody.add_body(name=f"o_{p.name}", mass=0.1, inertia=[1e-4] * 3, explicitinertial=True)
            b.add_freejoint(name=f"j_{p.name}")
            for i, hv in enumerate(a.hulls):
                spec.add_mesh(name=f"m_{p.name}_{i}", uservert=hv.ravel().tolist())
                b.add_geom(name=f"g_{p.name}_{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m_{p.name}_{i}",
                           contype=1, conaffinity=3, margin=OBJ_MARGIN, rgba=[0.6, 0.7, 0.9, 1])
        for a, b in seq.exclude:
            spec.add_exclude(bodyname1=f"o_{a}", bodyname2=f"o_{b}")
        self.spec, self.m, self.seq = spec, spec.compile(), seq
        m = self.m

        # body -> (tay, khau) / phan vat; khau robot = body tay co geom va cham
        bside, bseg, bpart = (np.full(m.nbody, -1) for _ in range(3))
        if seq.robot:
            col = {m.geom_bodyid[g] for g in range(m.ngeom) if m.geom_contype[g] == 2}
            hand_bodies = [n for n in hand_bodies if m.body(n).id in col]
            self.seg_names = hand_bodies                   # khau robot danh so chung cho ca 2 tay
            self.seg_finger = np.array([finger_of(n) for n in hand_bodies])
        else:
            self.seg_names, self.seg_finger = SEG_NAMES, JOINT_PART
        for i, n in enumerate(hand_bodies):
            bid = m.body(n).id
            bside[bid] = SIDES.index(n.split("/")[0] if seq.robot else n.split("_")[1])
            bseg[bid] = i if seq.robot else int(n.rsplit("_", 1)[1])
        for k, p in enumerate(seq.parts):
            bpart[m.body(f"o_{p.name}").id] = k
        gb = m.geom_bodyid
        self.g_side, self.g_seg, self.g_part = bside[gb], bseg[gb], bpart[gb]
        self.geom_info = list(zip(self.g_side, self.g_seg, self.g_part))

        # trang thai theo khung
        N = seq.n
        self.mocap_pos = np.zeros((N, m.nmocap, 3))
        self.mocap_quat = np.zeros((N, m.nmocap, 4))
        self.qpos = np.zeros((N, m.nq))
        if seq.robot:
            for side in SIDES:
                rb = seq.robot[side]
                mid = m.body_mocapid[m.body(f"w_{side}").id]
                self.mocap_pos[:, mid], self.mocap_quat[:, mid] = rb["wrist_pos"], rb["wrist_quat"]
                for j, jn in enumerate(rb["joints"]):
                    self.qpos[:, m.jnt_qposadr[m.joint(f"{side}/{jn}").id]] = rb["q"][:, j]
        else:
            for side in SIDES:
                T = seq.hands[side].T_seg
                for j in range(16):
                    mid = m.body_mocapid[m.body(f"h_{side}_{j}").id]
                    self.mocap_pos[:, mid], self.mocap_quat[:, mid] = T[:, j, :3, 3], _quat(T[:, j, :3, :3])
        for p in seq.parts:
            a = m.jnt_qposadr[m.joint(f"j_{p.name}").id]
            self.qpos[:, a:a + 3], self.qpos[:, a + 3:a + 7] = p.T[:, :3, 3], _quat(p.T[:, :3, :3])

    def set_frame(self, d: mujoco.MjData, t: int):
        d.mocap_pos[:] = self.mocap_pos[t]
        d.mocap_quat[:] = self.mocap_quat[t]
        d.qpos[:] = self.qpos[t]
        mujoco.mj_kinematics(self.m, d)

    def classify(self, t: np.ndarray, geom: np.ndarray, pos, frame_n, dist) -> np.ndarray:
        """Contact MuJoCo -> CONTACT_DTYPE. Tay-vat: p = diem tren be mat vat, n = phap tuyen tu vat ra tay.
        Vat-vat: part -> part2, n tu part sang part2, p = trung diem."""
        g0, g1 = geom[:, 0], geom[:, 1]
        hand0 = self.g_side[g0] >= 0
        hand1 = self.g_side[g1] >= 0
        out = np.zeros(len(t), CONTACT_DTYPE)
        out["t"] = t
        hg = np.where(hand0, g0, g1)
        og = np.where(hand0, g1, g0)
        ho = hand0 | hand1
        n_out = np.where(hand0[:, None], -frame_n, frame_n)          # frame_n: geom0 -> geom1
        out["side"] = np.where(ho, self.g_side[hg], -1)
        out["seg"] = np.where(ho, self.g_seg[hg], -1)
        out["part"] = np.where(ho, self.g_part[og], self.g_part[g0])
        out["part2"] = np.where(ho, -1, self.g_part[g1])
        out["n"] = np.where(ho[:, None], n_out, frame_n)
        out["p"] = np.where(ho[:, None], pos - n_out * dist[:, None] / 2, pos)
        out["dist"] = dist
        return out

    def replay(self) -> np.ndarray:
        d = mujoco.MjData(self.m)
        chunks = []
        for t in range(self.seq.n):
            self.set_frame(d, t)
            mujoco.mj_collision(self.m, d)
            nc = d.ncon
            if nc:
                c = d.contact
                chunks.append(self.classify(np.full(nc, t), c.geom.copy(), c.pos.copy(), c.frame[:, :3].copy(),
                                            c.dist.copy()))
        return np.concatenate(chunks) if chunks else np.zeros(0, CONTACT_DTYPE)

    def replay_warp(self, batch: int = 512, nconmax: int = 128) -> np.ndarray:
        """Nhu replay() nhung tren GPU (MuJoCo Warp): moi khung la mot world, kinematics + collision theo lo.
        Lan dau bien dich kernel ~1 phut (cache ~/.cache/warp). Da doi chieu voi CPU: cung tap nhom tiep xuc."""
        import mujoco_warp as mjw
        import warp as wp
        mw = mjw.put_model(self.m)
        chunks = []
        for s in range(0, self.seq.n, batch):
            n = min(batch, self.seq.n - s)
            d = mjw.make_data(self.m, nworld=n, nconmax=nconmax, naconmax=n * nconmax)
            d.qpos.assign(self.qpos[s:s + n].astype(np.float32))
            d.mocap_pos.assign(self.mocap_pos[s:s + n].astype(np.float32))
            d.mocap_quat.assign(self.mocap_quat[s:s + n].astype(np.float32))
            mjw.kinematics(mw, d)
            mjw.collision(mw, d)
            wp.synchronize()
            k = int(d.nacon.numpy()[0])
            if k >= n * nconmax:
                raise RuntimeError(f"tran bo dem contact GPU ({k}), tang nconmax")
            if k:
                c = d.contact
                chunks.append(self.classify(c.worldid.numpy()[:k] + s, c.geom.numpy()[:k], c.pos.numpy()[:k],
                                            c.frame.numpy()[:k].reshape(k, -1)[:, :3], c.dist.numpy()[:k]))
        return np.concatenate(chunks) if chunks else np.zeros(0, CONTACT_DTYPE)

    def robot_visual(self, max_faces: int = 3000):
        """Tay robot de hien thi: mesh hinh (group 1) trong he body + pose body theo khung.
        Tra ve body_T (N, L, 4, 4), body_side (L,), danh sach (body index, v, f)."""
        import fast_simplification
        m = self.m
        bodies = sorted({m.geom_bodyid[g] for g in range(m.ngeom) if m.geom_group[g] == 1 and
                         m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH})
        meshes = []
        for g in range(m.ngeom):
            if m.geom_group[g] != 1 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(np.float64)
            f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
            if len(f) > max_faces:
                v, f = fast_simplification.simplify(v, f, target_reduction=1 - max_faces / len(f))
            R = Rotation.from_quat(m.geom_quat[g], scalar_first=True).as_matrix()
            meshes.append((bodies.index(m.geom_bodyid[g]), v @ R.T + m.geom_pos[g], f))
        d = mujoco.MjData(m)
        T = np.tile(np.eye(4, dtype=np.float32), (self.seq.n, len(bodies), 1, 1))
        for t in range(self.seq.n):
            self.set_frame(d, t)
            T[t, :, :3, :3] = d.xmat[bodies].reshape(-1, 3, 3)
            T[t, :, :3, 3] = d.xpos[bodies]
        side = np.array([SIDES.index(m.body(b).name.split("/")[0]) if "/" in m.body(b).name else -1 for b in bodies])
        return T, side, meshes

    def hull_world(self, t: int):
        """Dinh cac geom va cham o khung t (de kiem tra / viewer): list (side, seg, part, verts world)."""
        d = mujoco.MjData(self.m)
        self.set_frame(d, t)
        out = []
        for g in range(self.m.ngeom):
            if self.m.geom_contype[g] == 0:               # bo hinh hien thi cua robot
                continue
            mid = self.m.geom_dataid[g]
            a, n = self.m.mesh_vertadr[mid], self.m.mesh_vertnum[mid]
            v = self.m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            out.append((*self.geom_info[g], v))
        return out
