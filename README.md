# DD_PALM: DemoDiffusion và DemoDiffusion + PALM trên UR5e trong Isaac Lab

Repo này cho robot **UR5e + gripper Robotiq 2F-85** làm lại một thao tác người đã làm mẫu, trong mô phỏng Isaac Lab có
vật lý. Đầu vào chỉ là **video người làm mẫu quay bằng 4 camera RealSense D435** (RGB + depth, 30 Hz). Hai cách được
chạy và so sánh trên cùng task:

| Cách | Tên trong code | Ý tưởng |
|---|---|---|
| **DD** | `dd` | [DemoDiffusion](https://github.com/demodiffusion/demodiffusion) giữ đúng code gốc: HaMeR → keypoint tay 3D → `save_eef_gripper` (tư thế mặt bích + độ khép gripper theo độ mở tay) → Pi-0 DROID khử nhiễu quanh quỹ đạo đó (`time` = 0,2). |
| **DD + PALM** | `dd_palm` | Như DD, nhưng quanh lần cầm thì [PALM](https://github.com/datrich/PALM) (bản gốc) thay DD. PALM tự nhận thức tay, vật và pose vật từ RGB-D, dự đoán vùng chạm quan trọng, chọn tư thế kẹp 2F-85, rồi tiếp cận, khép và mang vật theo cổ tay người. Xong đoạn đó, điều khiển trả lại cho DD. |

> **Nguyên tắc:** mô hình **không bao giờ** dùng ground-truth (GT). Đầu vào của DD là keypoint HaMeR trên ảnh; đầu vào
> của PALM là RGB-D của 4 camera. GT (pose và lưới vật, lưới tay, mask render) chỉ dùng để dựng cảnh, quay demo, chấm
> điểm và đo sai số.

## Mục lục

1. [Yêu cầu](#1-yêu-cầu)
2. [Cài đặt](#2-cài-đặt)
3. [Dữ liệu đầu vào](#3-dữ-liệu-đầu-vào)
4. [Pipeline](#4-pipeline)
5. [Cách chạy](#5-cách-chạy)
6. [Ví dụ: `arena_04_lift_object`](#6-ví-dụ-arena_04_lift_object)
7. [Cách chấm: chỉ số cầm nắm kiểu PALM](#7-cách-chấm-chỉ-số-cầm-nắm-kiểu-palm)
8. [DemoDiffusion gốc trên UR5e](#8-demodiffusion-gốc-trên-ur5e)
9. [PALM gốc](#9-palm-gốc)
10. [Chỗ khác bản gốc](#10-chỗ-khác-bản-gốc)
11. [Cấu trúc repo](#11-cấu-trúc-repo)
12. [Ghi nhận](#12-ghi-nhận)

---

## 1. Yêu cầu

- Linux, GPU NVIDIA **16 GB VRAM** trở lên (đã chạy trên RTX 4070 Ti SUPER 16 GB).
- **Isaac Sim 6.0 + Isaac Lab 3.0.0b2** (Python 3.12).
- Repo [DemoDiffusion](https://github.com/demodiffusion/demodiffusion) kèm các submodule: HaMeR (`collect/hamer`),
  openpi (`deploy/openpi`), manimo (`deploy/manimo`).
- Repo [PALM](https://github.com/datrich/PALM) cùng môi trường nhận thức của nó: WiLoR, FoundationPose, SAM 2,
  Grounding DINO, MANO.
- Mô hình **MANO** (tải từ <https://mano.is.tue.mpg.de>, cần đăng ký và đồng ý giấy phép).
- USD của camera D435 (dùng để gắn camera cổ tay trong sim).
- Dữ liệu demo: xin gói dựng sẵn hoặc tự dựng theo định dạng ở [mục 3](#3-dữ-liệu-đầu-vào).

Mức dùng GPU (16 GB), nên chạy từng thứ một:

| Thành phần | VRAM | Ghi chú |
|---|---|---|
| HaMeR (bước 1) | ~12 GB | tắt server Pi-0 trước khi chạy |
| Nhận thức PALM (bước 3) | gần hết GPU | tắt server Pi-0 trước khi chạy |
| Server Pi-0 + một Isaac Lab (bước 4) | ~9 GB + ~4–5 GB | vừa đủ; không chạy hai Isaac cùng lúc khi Pi-0 đang bật |

## 2. Cài đặt

### 2.1. Repo này

```bash
git clone git@github.com:Veus09/DD_PALM.git ~/dd_palm_ws
cd ~/dd_palm_ws
```

Mọi đường dẫn ngoài đều đặt trong `env.sh`. Mỗi biến có giá trị mặc định và có thể ghi đè bằng biến môi trường trước khi
`source env.sh`:

| Biến | Mặc định | Là gì |
|---|---|---|
| `LAB_VENV` | `~/fall26_envtest/.venv` | venv Isaac Lab 3 (chạy `run_robot.py`, `eval_grasp.py`, `summary.py`) |
| `ISAAC_PYTHON` | `~/env_isaacsim6/bin/python` | Python của Isaac Sim 6.0 (chạy `00_build_robot.py`) |
| `HAMER_PYTHON` | `~/miniconda3/envs/manimo-latest/bin/python` | env HaMeR của DemoDiffusion (bước 1, 2) |
| `DEMODIFFUSION_DIR` | `~/demodiffusion` | repo DemoDiffusion |
| `PALM_REPRO` | `~/palm_reproduce` | repo PALM |
| `PALM_PERC` | `~/palm_perc` | thư mục môi trường nhận thức PALM (venv, repo phụ, MANO) |
| `PALM_PYTHON` | `$PALM_PERC/.venv/bin/python` | Python nhận thức PALM (bước 3) |
| `ARENA_DATA`, `HOCAP_DATA`, `HOT3D_DATA` | `~/{arena,hocap,hot3d}_ws_sim/human_data` | dữ liệu demo từng môi trường |
| `D435_USD` | `~/d435_import/d435_1/completed435ros.usd` | USD camera D435 |

### 2.2. Isaac Sim 6.0 + Isaac Lab 3.0.0b2

Cài theo hướng dẫn của [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) vào một venv Python 3.12, rồi trỏ `LAB_VENV`
tới venv đó. Venv này cần thêm `trimesh` (dùng khi chấm điểm); `pxr`, `numpy`, `scipy` đã có sẵn trong Isaac.

Lắp robot một lần (tay UR5e + 2F-85 thành một USD, khớp gắn gripper đúng hướng, giữ khớp mimic của asset):

```bash
source env.sh
$ISAAC_PYTHON scripts/00_build_robot.py        # -> assets/robot/ur5e_robotiq_2f85.usd
```

### 2.3. DemoDiffusion: HaMeR và Pi-0

```bash
git clone --recursive https://github.com/demodiffusion/demodiffusion.git ~/demodiffusion
```

- **HaMeR** (bước 1, 2): cài theo `demodiffusion/collect/hamer/README.md` (dùng đúng submodule đã kèm), tải checkpoint
  HaMeR / ViTPose / detectron2 (`fetch_demo_data.sh`). Env conda của nó được trỏ bằng `HAMER_PYTHON`; env này cần thêm
  `scipy` và `scikit-learn`.
- **Pi-0 DROID** (bước 4): cài openpi trong `demodiffusion/deploy/openpi` bằng `uv` như README của nó
  (`GIT_LFS_SKIP_SMUDGE=1 uv sync`), tạo `.venv` trong thư mục đó. Checkpoint `pi0_droid` (~12 GB) được lấy từ
  `~/.cache/openpi/openpi-assets/checkpoints/pi0_droid`; nếu chưa có, openpi tự tải từ `s3://openpi-assets`. Bật server:

  ```bash
  bash scripts/serve_pi0.sh          # cổng 8000; tắt: pkill -f "serve_policy.py --port 8000"
  ```

  `run_batch.sh` tự bật và tắt server, nên thường không cần gọi tay.

### 2.4. PALM và môi trường nhận thức

```bash
git clone https://github.com/datrich/PALM.git ~/palm_reproduce
```

Repo PALM hiện chưa công khai. Muốn xin quyền truy cập repo và checkpoint mô hình M, liên hệ qua email ở
[mục 3.1](#31-lấy-gói-dữ-liệu-đã-dựng-sẵn). Mã PALM không bị sửa. Môi trường nhận thức (`$PALM_PERC`) gồm:

- `.venv/`: Python 3.12, PyTorch có CUDA (đã dùng torch 2.11 + cu130), cùng các gói trong `requirements.txt` của PALM,
  `scikit-learn` và `pybind11`.
- `repos/`:
  - [WiLoR](https://github.com/rolpotamias/WiLoR), kèm `pretrained_models` và `mano_data/MANO_RIGHT.pkl`.
  - [FoundationPose](https://github.com/NVlabs/FoundationPose): build phần mở rộng C++ `mycpp`, thiếu nó thì
    `eval_objpose` lỗi ở `cluster_poses`.
  - [SAM 2](https://github.com/facebookresearch/sam2), với checkpoint `sam2.1_hiera_base_plus.pt`.
  - [nvdiffrast](https://github.com/NVlabs/nvdiffrast).
- Grounding DINO: cấu hình theo `palm/sim/target_id.py` của PALM.
- `private_mano/`: `MANO_{LEFT,RIGHT}.pkl` bản không chumpy, `jreg.npz` (J_regressor 16 × 778 mỗi tay),
  `mano_regions.npz` (vùng tay theo trọng số skinning). Hai file sau có thể tự dựng từ MANO.
- Checkpoint mô hình M của PALM: `mh_A3f_l2r10_f0_s0`.

Chạy bước 3 luôn bằng `env -u PYTHONPATH $PALM_PYTHON ...`, để venv này không lẫn gói của Isaac Lab.

## 3. Dữ liệu đầu vào

Repo này **chỉ đọc** dữ liệu. Demo được dựng và quay ở các workspace sim riêng; các workspace đó không nằm trong repo
này.

### 3.1. Lấy gói dữ liệu đã dựng sẵn

Dữ liệu đã render dùng trong nghiên cứu này không đưa lên GitHub, vì có hình học tay PALM và asset bị giới hạn license.
Dữ liệu gồm 45 task: 3 `arena`, 37 `hocap`, 5 `hot3d`. Muốn tái lập kết quả, hãy gửi email để nhận link Google Drive:

- **taotau2109@gmail.com**
- **buiminhtuandat@gmail.com**

Trong email, ghi họ tên, đơn vị và mục đích sử dụng. Dữ liệu chỉ cấp cho **nghiên cứu phi thương mại**; người dùng phải
giữ và tuân theo các license đi kèm trong thư mục `LICENSES/` của gói.

Gói gồm bốn file `.tar`, giải nén cùng vào một thư mục, ví dụ `~/DD_PALM_data`:

| File | Nội dung | Dung lượng |
|---|---|---|
| `DD_PALM_data_common.tar` | `d435/d435_1/` (USD camera D435), `LICENSES/` | ~11 MB |
| `DD_PALM_data_arena.tar` | `arena_ws_sim/human_data/<3 task>/`, `arena_ws_sim/assets_usd/arena/{<3 task>, _deps}/` | ~0,8 GB |
| `DD_PALM_data_hocap.tar` | `hocap_ws_sim/human_data/<37 task>/`, `hocap_ws_sim/assets_usd/hocap/` | ~4 GB |
| `DD_PALM_data_hot3d.tar` | `hot3d_ws_sim/human_data/<5 task>/`, `hot3d_ws_sim/assets_usd/hot3d/` | ~0,4 GB |

Mỗi task trong `human_data/` chỉ gồm `meta.json`, `demo_video.mp4`, `traj_0/rig4/` và `traj_0/processed_3d/` (định dạng
ở [mục 3.2](#32-định-dạng-dữ-liệu)). Chỉ cần tải các env muốn chạy, cộng thêm `common`.

```bash
mkdir -p ~/DD_PALM_data
for f in DD_PALM_data_*.tar; do tar -xf "$f" -C ~/DD_PALM_data; done
python3 scripts/relocate_data.py ~/DD_PALM_data     # viết lại đường dẫn tuyệt đối trong meta.json / cams.json / *.usda
# rồi đặt các biến mà script in ra, trước khi source env.sh:
export ARENA_DATA=~/DD_PALM_data/arena_ws_sim/human_data
export HOCAP_DATA=~/DD_PALM_data/hocap_ws_sim/human_data
export HOT3D_DATA=~/DD_PALM_data/hot3d_ws_sim/human_data
export D435_USD=~/DD_PALM_data/d435/d435_1/completed435ros.usd
source env.sh
```

`meta.json` và USD trỏ tới asset bằng đường dẫn tuyệt đối. Nếu bỏ qua `relocate_data.py`, `run_robot.py` sẽ DỪNG vì
thiếu asset.

### 3.2. Định dạng dữ liệu

Phần này dành cho người muốn tự dựng task mới theo cùng định dạng. Đã dùng ba môi trường:

| `env` | Nguồn | Biến đường dẫn |
|---|---|---|
| `arena` | IsaacLab-Arena / RoboLab (bàn + vật USD thật) | `ARENA_DATA` |
| `hocap` | HO-Cap | `HOCAP_DATA` |
| `hot3d` | HOT3D | `HOT3D_DATA` |

Muốn thêm môi trường mới thì thêm một dòng vào `ENVS` trong `src/ddpalm/envs.py`.

Mỗi task là một thư mục `<data>/<task>/`:

```
<task>/
  meta.json                 mô tả cảnh và task
  demo_video.mp4            video demo (để so với video robot)
  traj_0/rig4/              4 D435 đặt theo rig camera của PALM, 30 Hz
    cams.json               W, H, K (pinhole 640×480), cams[i].T_world_cam (quy ước OpenCV), ...
    cam0..cam3/{rgb,depth,mask}/%05d.*      cam0 = camera gửi cho Pi-0 (góc trước-bên như bài DemoDiffusion)
    DONE                    đánh dấu đã quay xong
  traj_0/processed_3d/      GT, CHỈ để chấm và kiểm (không vào mô hình)
    demo_obj_pose.npy       (số vật, N, 4, 4) pose vật theo thời gian, hệ đế robot, 15 Hz
    demo_hand_mesh.npz | demo_palm_skin.npz   lưới tay demo (vertices, visible)
    gt_righthand_3d_keypoints.npy             21 keypoint tay GT (chỉ để báo sai số HaMeR)
```

Các khoá `meta.json` mà code dùng:

| Khoá | Ý nghĩa |
|---|---|
| `hand` | `"right"` / `"left"` |
| `prompt` | câu lệnh gửi Pi-0 |
| `T_world_robot` | 4×4, đổi từ hệ đế robot về world của môi trường nguồn |
| `floor_z_robot` | độ cao sàn trong hệ đế robot |
| `background_usd` | (`arena`) USD nền: bàn, phòng |
| `tables_robot` | (`hocap`, `hot3d`) danh sách bàn hộp: `center`, `size_xy_world`, `yaw` |
| `objects[]` | `uid`, `name`, `usd`, `mass`, `T_robot_obj_start`, `main` (vật chính), tuỳ chọn `kinematic`, `display_color` |
| `demo_events` | (tuỳ chọn) mốc cầm / thả của demo, chỉ để báo cáo |

Quy ước: mọi thứ ở hệ đế robot (mặt bàn z = 0), ma trận 4×4 theo vector cột, quaternion của Isaac Lab 3 theo thứ tự
**xyzw**.

## 4. Pipeline

```
<data>/<task>/ : meta.json, demo_video.mp4, traj_0/rig4 (RGB-D 4 D435, 30 Hz)
   │
   ├─ 1  scripts/1_dd_hamer.py      khung 0, 2, 4, ... (15 Hz): detectron2 → ViTPose → HaMeR trên từng camera,
   │                                triangulate_with_ransac GỐC qua 4 camera → righthand_3d_keypoints.npy
   ├─ 2  scripts/2_dd_retarget.py   save_eef_gripper GỐC → eef_pose.npy, retarget_gripper_action.npy
   │                                (work/<env>/<task>/dd/traj_0/processed_3d/)
   └─ 3  scripts/3_palm.py          PALM gốc → work/<env>/<task>/palm_grasp.json
            1a fit_mano (WiLoR 4 camera + khớp MANO với depth)   1b target_id (Grounding DINO + SAM 2)
            1c eval_objpose (FoundationPose, lưới dựng từ depth)  2 tiếp xúc tay–vật
            3 perc_source → perc_m (mô hình M + tay) → select (2F-85, C1); t_g / t_end; cổ tay W(t)
   ▼
 4  scripts/run_robot.py    UR5e trong Isaac Lab ↔ server Pi-0 mỗi 8 bước  [--palm: đoạn PALM, Pi-0 tắt]
      → results/<env>/<task>/{dd,dd_palm}/run<k>/{video.mp4, metrics.json, rollout.npz}
 5  scripts/eval_grasp.py   chấm cú cầm và đoạn mang kiểu PALM (Hold, Task, D_h, trượt) → grasp_eval.json
 6  scripts/summary.py      → results/<env>/summary.md, results/TONG_HOP.md (so DD với DD + PALM)
```

Bước 1–3 chỉ chạy một lần cho mỗi task. Bước 4–6 chạy lại được bao nhiêu lần tuỳ ý.

## 5. Cách chạy

```bash
source env.sh

# Bước 1–3: chuẩn bị đầu vào mô hình. Pi-0 phải TẮT (GPU).
$HAMER_PYTHON scripts/1_dd_hamer.py    --env arena --tasks <task> [<task> ...]   # [--no_video]
$HAMER_PYTHON scripts/2_dd_retarget.py --env arena --tasks <task> [<task> ...]
env -u PYTHONPATH $PALM_PYTHON scripts/3_palm.py --env arena --tasks <task> [...] # [--steps prep,stage1,contact,grasp]

# Bước 4–6: chạy robot N lần mỗi cách, rồi chấm và tổng hợp. Server Pi-0 được bật / tắt tự động.
bash scripts/run_batch.sh arena 3 <task> [<task> ...]
```

`run_batch.sh <env> [N] [task ...]`:
- Bỏ trống task thì chạy mọi task của env đã có `eef_pose.npy`.
- **Xoá `results/<env>/<task>/` trước khi chạy**, nên mỗi lần chỉ còn kết quả mới nhất.
- Lần thứ k chạy DD rồi DD + PALM, cùng `--seed k`, sau đó gọi `eval_grasp.py` và `summary.py`.
- Biến môi trường:
  - `MODES=dd_palm`: chỉ chạy lại DD + PALM, giữ kết quả DD.
  - `RESUME=1`: chạy tiếp sau khi bị ngắt; không xoá, bỏ qua các lần đã có `metrics.json` + `video.mp4`.
  - `KEEP_SERVER=1`: không tắt server Pi-0 khi xong, dùng khi nối nhiều batch.
- Log: `results/<env>/logs/<task>_<cách>_run<k>.txt`. Mỗi lần chạy in một dòng `XONG ...`; nếu dừng giữa chừng thì in
  `DỪNG: ...`.

Chạy lẻ và chấm lại:

```bash
python scripts/run_robot.py --env arena --task <task> [--palm] --run 1 [--gui]   # một lần chạy (server Pi-0 phải bật)
python3 scripts/eval_grasp.py [--env hocap] [--tasks ...] [--refresh]            # chấm lại từ rollout.npz, không chạy robot
python3 scripts/summary.py                                                        # dựng lại các bảng tổng hợp
```

Các tuỳ chọn hay dùng của `run_robot.py`:

| Tuỳ chọn | Mặc định | Ý nghĩa |
|---|---|---|
| `--palm` | tắt | DD + PALM thay vì DD |
| `--run`, `--seed` | 1, = `--run` | số thứ tự lần chạy (thư mục `run<k>`) và seed |
| `--time_denoise` | 0,2 | `time` khử nhiễu của DemoDiffusion |
| `--gripper_threshold` | 0,2 | ngưỡng nhị phân hoá gripper của demo |
| `--grip_effort`, `--grip_stiffness`, `--grip_armature` | 10 N·m, 1000, 0,005 | `finger_joint` của 2F-85 |
| `--gui`, `--no_video` | tắt | mở cửa sổ Isaac / không ghi video |

Trước mỗi batch nên xem một khung `video.mp4` cạnh `demo_video.mp4`. Cảnh robot phải giống cảnh demo: vật, màu, bàn,
góc camera. Runner kiểm asset USD lúc khởi động và DỪNG nếu thiếu.

## 6. Ví dụ: `arena_04_lift_object`

Task: nhấc khối lập phương lên khoảng 30 cm, tay phải, prompt `"pick up the cube and lift it up"`.

```bash
source env.sh
T=arena_04_lift_object
$HAMER_PYTHON scripts/1_dd_hamer.py    --env arena --tasks $T
$HAMER_PYTHON scripts/2_dd_retarget.py --env arena --tasks $T
env -u PYTHONPATH $PALM_PYTHON scripts/3_palm.py --env arena --tasks $T
bash scripts/run_batch.sh arena 3 $T
```

Sau bước 1–3, thư mục `work/arena/arena_04_lift_object/` chứa:

```
meta.json                      bản chép meta của dữ liệu (các bước ghi thêm số đo kiểm vào đây)
hamer_overlay.mp4              HaMeR 2D (xanh lá), điểm 3D chiếu lại (đỏ), GT (xanh dương, chỉ để xem)
dd/calib/cam<i>_{intrinsics,extrinsics}.npy
dd/traj_0/processed_3d/{hamer_kp2d.npz, righthand_3d_keypoints.npy, eef_pose.npy, retarget_gripper_action.npy}
palm_grasp.json                found, t_g / t_end (khung 30 Hz), T_g (4×4), độ mở, quỹ đạo cổ tay, ...
```

Sau bước 4–6:

```
results/arena/arena_04_lift_object/
  demo_video.mp4
  dd/run1..3/       {video.mp4, metrics.json, rollout.npz, grasp_eval.json}
  dd_palm/run1..3/  {video.mp4, metrics.json, rollout.npz, grasp_eval.json}
results/arena/summary.md       bảng theo task + so sánh DD với DD + PALM + tư thế PALM
results/TONG_HOP.md            tổng hợp mọi môi trường + lý do từng lần không giữ được vật
```

Mỗi lần chạy mất khoảng 30 giây trên GPU 16 GB (không tính lúc khởi động Isaac); lần đầu tiên lâu hơn. Kết quả đã thu được với cấu hình
trên (3 lần mỗi cách):

| Cách | có tư thế / lệnh khép | kẹp | nhấc | Hold | Task | D_h (mm) | trượt (mm / °) |
|---|---|---|---|---|---|---|---|
| DD | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 | – | – |
| DD + PALM | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 6 | 5 / 6 |

DD có ra lệnh khép nhưng lịch gripper theo độ mở tay khép quá sớm, khi tay còn đang với tới vật, nên không kẹp được.
DD + PALM kẹp đúng chỗ người cầm và giữ khối suốt lúc nhấc.

Các tệp kết quả:
- `metrics.json`: số đo của lần chạy (sai số tới tư thế đầu, sai số bám TCP, thời gian suy luận Pi-0, cấu hình gripper,
  các mốc đoạn PALM) và `fail` nếu có: `init_unreachable` (không tới được `eef_pose[0]`, vẫn chạy để có video) hoặc
  `palm_no_pose`.
- `rollout.npz`: theo từng bước 15 Hz, gồm `tcp_target`, `tcp_actual` (xyz + quaternion xyzw), `grip_cmd`, `q_grip`
  (khớp ngón), `obj` (pose các vật), `q` (khớp UR5e), `qF` (khớp Franka bóng), `src` (DD hay PALM điều khiển),
  `demo_eef`, `demo_grip`.
- `grasp_eval.json`: các tầng và chỉ số ở [mục 7](#7-cách-chấm-chỉ-số-cầm-nắm-kiểu-palm).

## 7. Cách chấm: chỉ số cầm nắm kiểu PALM

DD và DD + PALM được so bằng **thông số cầm nắm**, theo cách đánh giá của PALM (`tws/sim_replay.py`,
`palm/grasp/report.py`, `report_stages.py`). `scripts/eval_grasp.py` chấm từ `rollout.npz` đã có, không cần chạy robot
lại; GT chỉ dùng để chấm.

| Chỉ số | Định nghĩa ở đây | Trong PALM |
|---|---|---|
| pha mang | pha mang của người trong demo GT (`tws/replay_select`: khối tâm cao ≥ 2 cm, đỉnh ≥ 3 cm, kéo dài ≥ 1 s; bắt đầu lúc vật rời bàn − 0,1 s). Robot chạy cùng nhịp thời gian với demo (bước t = khung 15 Hz thứ t) | đoạn phát lại từ t_g tới hết pha mang |
| có tư thế | DD + PALM: `found`; DD: có lệnh khép gripper trước khi hết pha mang | `khong_co_tu_the` |
| kẹp | lệnh khép kéo dài ≥ 0,4 s, `finger_joint` dừng trên vật (0,05–0,75 rad: không khép hết, không bị chặn), ≥ 5 điểm của vật nằm trong vùng hai má; đoạn kẹp phải bắt đầu trước lúc người bắt đầu mang + 1 s | lực hai má > 0,3 F (`khong_kep`) |
| nhấc | khối tâm vật lên > 1 cm trong [t_c, hết pha mang) | `lifted` |
| trượt | lệch tư thế vật so với thân gripper (hệ TCP), đo tại khối tâm, so với lúc bắt đầu kẹp t_c; lấy max (mm / độ) | như vậy (so với `base_link`) |
| **Hold** | kẹp + nhấc + trượt ≤ 20 mm và ≤ 15° tới hết pha mang | kẹp + trượt ≤ 20 mm / 15° suốt phát lại |
| D_h | trung bình khoảng cách từ các điểm chạm của hai má lên vật (lúc t_c) tới **vùng tay người chạm vật** (điểm mặt vật cách lưới tay GT ≤ 5 mm ở các khung đang cầm) | tới vùng chạm GT có nhãn độ quan trọng ≥ ngưỡng |
| **Task** | Hold và D_h ≤ 20 mm (quét thêm 10 / 30 mm) | như vậy |

Các tầng tích luỹ: có tư thế → kẹp → nhấc → Hold. Bảng so sánh dùng tỉ lệ trung bình theo task (mỗi task N lần) và hiệu
ghép cặp (DD + PALM) − DD, với khoảng tin cậy 95 % bootstrap theo task (`*` = có ý nghĩa). D_h, trượt và độ nhấc lấy
trung vị các lần thoả điều kiện. Hai quy ước:
- DD + PALM không ra tư thế (`palm_no_pose`) thì tính 0 ở mọi tầng, dù robot vẫn chạy DD để có video.
- Các lần `init_unreachable` vẫn được chấm theo vật lý; cột ghi chú đánh dấu các lần này.

Khác PALM, cần biết khi đọc số:
- Robot ở đây là cánh tay UR5e bám quỹ đạo, không phải gripper bay tự do bám cổ tay như `sim_replay`. Lực kẹp do giới
  hạn mô-men `finger_joint` (10 N·m) quyết định, không phải 20 lần trọng lượng vật.
- Vùng chạm của người dùng toàn bộ điểm chạm, vì vật mới không có nhãn độ quan trọng. Khi tay demo không chạm vật ở
  một khung (tay tổng hợp của `arena`), lấy phần vật gần tay nhất (khoảng cách nhỏ nhất + 5 mm) và đánh dấu "vùng chạm
  người xấp xỉ".
- Gripper 2F-85 dùng khớp mimic của asset như gripper thật: chỉ `finger_joint` có PD (10 N·m), 5 khớp ngón còn lại bám
  theo qua `PhysxMimicJointAPI`, nên hai ngón luôn cùng góc. Khớp ngón có armature 0,005 kg·m² (`--grip_armature`;
  2F-85 thật truyền động vít, gần như không bị đẩy ngược). Armature nhỏ hơn thì mimic mất ổn định khi gripper bị ép vào
  bàn. Khớp ngón ra ngoài [−1, 1] rad thì runner DỪNG và không ghi kết quả.

Đầu ra: `results/<env>/<task>/<cách>/run<k>/grasp_eval.json`, và bộ nhớ đệm vùng chạm người
`results/<env>/<task>/human_contact_gt.npz` (`--refresh` để tính lại).

## 8. DemoDiffusion gốc trên UR5e

- Các hàm gốc được nạp **nguyên văn** từ `collect/hamer/preprocess.py` (`src/ddpalm/dd_orig.py`):
  - `triangulate_with_ransac`: 100 vòng, ngưỡng 25 px.
  - EMA α = 0,1.
  - `save_eef_gripper`: z = (cổ tay → ngón cái) + (cổ tay → trung bình 4 đầu ngón), x = −(CA × BA), vị trí = cổ tay
    − 6,2 cm theo z, gripper = 1 − độ mở tay / 8,5 cm.
- Vòng lặp như `deploy/demodiffusion.py`: 15 Hz, `predict_action_horizon` 10, gripper demo nhị phân hoá ở 0,2, chạy tới
  `N − 10`, khởi đầu tại `eef_pose[0]`. Pi-0 được gọi **mỗi 8 bước** với ảnh camera ngoài + cổ tay (224 px), 7 khớp,
  độ mở gripper, prompt và 10 hành động retarget; chạy 8 hành động đầu, gripper > 0,5 thì khép.
- Đổi robot: Pi-0 DROID ra vận tốc khớp Franka. Một **"Franka bóng"** (`src/ddpalm/droid_franka.py`, IK DROID tại
  `pinch_site`) chạy song song, và UR5e bám điểm kẹp của nó. Trạng thái gửi Pi-0 là khớp của Franka bóng, đồng bộ từ TCP
  thật của UR5e. `eef_pose` là pose `panda_link8` (manimo: `cartesian_position` = FK tới `panda_link8`), nên điểm kẹp
  = eef ⊕ 0,1558 m theo z.
- Cảnh: `arena` dùng USD nền thật + vật; `hocap` / `hot3d` dùng bàn hộp + vật tô màu như lúc quay demo. 4 camera ngoài
  đặt đúng theo `rig4/cams.json`; thêm một D435 gắn cổ tay kiểu DROID.

## 9. PALM gốc

Mã PALM không bị sửa. `scripts/3_palm.py` dựng `work/<env>/palm_sim/` theo bố cục dữ liệu của `palm.sim` (symlink tới
ảnh rig4), rồi chạy:

| Bước | Module / cấu hình | Ghi chú |
|---|---|---|
| 1a | `palm.sim.fit_mano --variants pc --free_gate 0.5` | WiLoR 4 camera + khớp MANO với depth |
| 1b | `palm.sim.target_id --hand_filter --single_obj` | Grounding DINO + SAM 2: mask vật được dùng |
| 1c | `palm.sim.eval_objpose --mesh recon --batched --graph 1 --recon_filter 1` | FoundationPose, lưới dựng từ depth, mask và tay dự đoán |
| 2 | tiếp xúc, tổ hợp `pipe` (`--plane --pred 0.002,0,0.003 --tsm 8 --hmin 0.8`) | chép lại không GT: khung chấm là tay **dự đoán** gần cloud |
| 3 | `perc_source --frames lift` → `perc_m` (`mh_A3f_l2r10_f0_s0`) → `perc_poses --mls 0.006 --tws-static` → `select` (2F-85, C1, ưu tiên cổ tay) | chép lại không GT: cảnh = hệ thế giới của demo (Tf = I) |

- **t_g / t_end**: định nghĩa `tws/replay_select` (pha mang đầu tiên: khối tâm cao ≥ 2 cm, đỉnh ≥ 3 cm, ≥ 1 s), tính
  trên chuyển động vật **nhận thức**, không phải GT.
- **Mang vật** như `tws/sim_replay`: TCP(t) = W(t) W(t_g)⁻¹ T_g, với W là khung giải phẫu cổ tay từ tay MANO dự đoán,
  làm mịn Gauss σ = 1,5 khung.
- **Trên robot** (`run_robot.py --palm`), quanh lần cầm PALM thay DD và Pi-0 tắt. Trình tự:
  1. Chuyển trong 1 s tới T_g lùi một đoạn PRE_D theo hướng tiếp cận (PRE_D lớn nhất trong 8 / 5 / 3 / 0 cm mà không
     chạm bàn).
  2. Tiến thẳng tới T_g trong 0,4 s.
  3. Khép gripper.
  4. Mang vật theo W(t) tới t_end.
  5. Trả lại DD: Pi-0 bật lại, bắt đầu từ trạng thái thật của robot.
- `found = 0` thì ghi `fail = palm_no_pose` và robot chạy DD để có video; khi chấm, lần đó tính hỏng.
- `palm_grasp.json` có thêm mục `checks_gt` (pose vật nhận thức so với GT, t_g so với t_g tính trên GT), chỉ để báo cáo.

## 10. Chỗ khác bản gốc

| # | Chỗ khác | Lý do |
|---|---|---|
| 1 | 4 D435 theo rig PALM; Pi-0 nhìn rig cam1 (trước-bên, +110° so với hướng về robot); cả rig được nâng dz theo từng task (tự chọn theo tầm nhìn tay + vật) | rig PALM thiết kế cho nhấc thấp; vật ở đây nhấc cao, tay ra khỏi khung của nhiều camera |
| 2 | Demo quay 30 Hz; DD lấy mỗi 2 khung (15 Hz) | lựa chọn thiết kế: rig PALM quay 30 Hz, DD gốc chạy 15 Hz |
| 3 | Gọi Pi-0 mỗi 8 bước (code gốc gọi mỗi bước) | lựa chọn thiết kế |
| 4 | Tay trái: chỉ đổi dấu trục x, `x = +(CA × BA)`, vị trí giữ nguyên; keypoint HaMeR lật lại đúng vị trí ảnh | lựa chọn thiết kế |
| 5 | Ảnh sim không có người, nên detectron2 hay trượt: thử hộp tay của khung trước (phóng × 4), rồi cả khung hình | bắt buộc |
| 6 | Keypoint đưa vào triangulation theo (v, u) (hàm gốc đọc `y, x = kp`); khung < 2 camera inlier lấy khung gần nhất; khung không camera nào thấy tay thì không gọi `triangulate_with_ransac` | khớp định dạng gốc; tránh EMA kéo về gốc toạ độ; hàm gốc lỗi SVD với mảng rỗng |
| 7 | `quat_to_rmat` thay bằng `Rotation.from_quat(q).as_matrix()` | scipy mới bỏ tham số `degrees` |
| 8 | UR5e + 2F-85 bám Franka bóng; `eef_pose` (link8) → điểm kẹp + 0,1558 m | đổi robot |
| 9 | PALM: `obj_T` = I và lưới giả cho `eval_objpose` (module gốc chỉ dùng chúng để chấm); tiếp xúc / `perc_*` / poses chép lại không GT | không đưa GT vào mô hình |
| 10 | `jreg.npz`, `mano_regions.npz` tự dựng từ MANO | bản của tác giả không có sẵn |
| 11 | Mô hình M cố định fold 0 | vật ngoài tập dữ liệu PALM, không có fold riêng |
| 12 | Trong đoạn PALM, Pi-0 tắt: chuyển (1 s) → tiếp cận PRE_D (0,4 s) → khép (0,5 s) → mang tới t_end | lựa chọn thiết kế |
| 13 | Tên vật bỏ hậu tố bộ dữ liệu (`hot3d`, `robolab`, `ycb`, ...) trước khi làm câu lệnh Grounding DINO | tên trong meta có hậu tố nguồn |
| 14 | Lúc rẽ sang PALM chọn T_g hoặc T_g·Rz(π) (cùng tâm, trục kẹp, hướng tiếp cận; chỉ đổi hai má), cái nào gần TCP hiện tại hơn | 2F-85 đối xứng nên PALM không quy định chiều trục kẹp; trên cánh tay, chiều sai làm cổ tay quay ~180° trước khi gắp |

Không thêm khâu tự chế nào vào DD hay PALM: không chặn nhả gripper, không nâng sàn / cổ tay, không tự suy gripper từ độ
mở tay ngoài công thức gốc.

## 11. Cấu trúc repo

```
env.sh                       đường dẫn + kích hoạt venv Isaac Lab
scripts/
  00_build_robot.py          lắp USD UR5e + 2F-85 (một lần)
  1_dd_hamer.py              DD bước 1: HaMeR 4 camera + triangulate gốc
  2_dd_retarget.py           DD bước 2: save_eef_gripper gốc
  relocate_data.py           viết lại đường dẫn của gói dữ liệu sau khi giải nén (mục 3.1)
  3_palm.py                  PALM gốc → palm_grasp.json
  run_robot.py               một lần chạy robot (DD hoặc DD + PALM)
  run_batch.sh               N lần × 2 cách + chấm + tổng hợp; tự quản server Pi-0
  serve_pi0.sh               server Pi-0 DROID (openpi)
  eval_grasp.py              chấm kiểu PALM → grasp_eval.json
  summary.py                 bảng tổng hợp → results/<env>/summary.md, results/TONG_HOP.md
src/ddpalm/
  dd_orig.py                 hàm gốc của DemoDiffusion (nạp nguyên văn)
  envs.py                    đường dẫn dữ liệu / work / results theo env
  robot.py, ur5e.py          UR5e + 2F-85: FK / IK, TCP
  droid_franka.py            Franka bóng (IK DROID)
configs/
  hocap_collision_overrides.json   kiểu collision riêng cho vài vật HO-Cap
  notes_<env>.md             ghi chú từng env, được chép vào TONG_HOP.md
work/, results/, assets/     sinh ra khi chạy (không commit)
```

## 12. Ghi nhận

Repo này dựa trên các công trình: [DemoDiffusion](https://github.com/demodiffusion/demodiffusion),
[PALM](https://github.com/datrich/PALM), [openpi / Pi-0](https://github.com/Physical-Intelligence/openpi),
[HaMeR](https://github.com/geopavlakos/hamer), [WiLoR](https://github.com/rolpotamias/WiLoR),
[FoundationPose](https://github.com/NVlabs/FoundationPose), [SAM 2](https://github.com/facebookresearch/sam2),
[Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), [MANO](https://mano.is.tue.mpg.de),
[Isaac Lab](https://github.com/isaac-sim/IsaacLab), cùng dữ liệu [HO-Cap](https://irvlutd.github.io/HOCap/),
[HOT3D](https://facebookresearch.github.io/hot3d/) và IsaacLab-Arena / RoboLab. Mỗi thành phần tuân theo giấy phép
riêng của nó.
