# DD_PALM: DemoDiffusion and DemoDiffusion + PALM on a UR5e in Isaac Lab

This repo has a **UR5e arm with a Robotiq 2F-85 gripper** redo a manipulation that a human demonstrated, in a physics
simulation in Isaac Lab. The only input is a **human demonstration video captured by 4 RealSense D435 cameras** (RGB +
depth, 30 Hz). Two methods are run and compared on the same tasks:

| Method | Name in code | Idea |
|---|---|---|
| **DD** | `dd` | [DemoDiffusion](https://github.com/demodiffusion/demodiffusion), with the original code unchanged: HaMeR → 3D hand keypoints → `save_eef_gripper` (flange pose + gripper closure from hand aperture) → Pi-0 DROID denoises around that trajectory (`time` = 0.2). |
| **DD + PALM** | `dd_palm` | Like DD, but around the grasp, [PALM](https://github.com/datrich/PALM) (original) replaces DD. PALM perceives the hand, the object and the object pose from RGB-D, predicts the important contact regions, selects a 2F-85 grasp pose, then approaches, closes the gripper and carries the object following the human wrist. After that segment, control returns to DD. |

> **Principle:** no model **ever** uses ground truth (GT). DD's input is HaMeR keypoints on the images; PALM's input is
> the RGB-D of the 4 cameras. GT (object pose and mesh, hand mesh, rendered masks) is only used to build the scene,
> render the demo, score the runs and measure errors.

## Contents

1. [Requirements](#1-requirements)
2. [Installation](#2-installation)
3. [Input data](#3-input-data)
4. [Pipeline](#4-pipeline)
5. [Running](#5-running)
6. [Example: `arena_04_lift_object`](#6-example-arena_04_lift_object)
7. [Scoring: PALM-style grasp metrics](#7-scoring-palm-style-grasp-metrics)
8. [Original DemoDiffusion on the UR5e](#8-original-demodiffusion-on-the-ur5e)
9. [Original PALM](#9-original-palm)
10. [Differences from the originals](#10-differences-from-the-originals)
11. [Repo layout](#11-repo-layout)
12. [Acknowledgements](#12-acknowledgements)

> **Language note:** the code comments, docstrings and generated reports (`results/**/summary.md`,
> `results/TONG_HOP.md`) are written in Vietnamese. Some log messages are also Vietnamese (`XONG`, `DỪNG`; see
> [section 5](#5-running)). File names such as `TONG_HOP.md` ("overall summary") are kept as they are.

---

## 1. Requirements

- Linux, NVIDIA GPU with **16 GB VRAM** or more (tested on an RTX 4070 Ti SUPER 16 GB).
- **Isaac Sim 6.0 + Isaac Lab 3.0.0b2** (Python 3.12).
- The [DemoDiffusion](https://github.com/demodiffusion/demodiffusion) repo with its submodules: HaMeR
  (`collect/hamer`), openpi (`deploy/openpi`), manimo (`deploy/manimo`).
- The [PALM](https://github.com/datrich/PALM) repo and its perception environment: WiLoR, FoundationPose, SAM 2,
  Grounding DINO, MANO.
- The **MANO** model (download from <https://mano.is.tue.mpg.de>; registration and license agreement required).
- The D435 camera USD (used to mount the wrist camera in the simulation).
- Demo data: request the prebuilt package, or build your own in the format of [section 3](#3-input-data).

GPU memory use (16 GB); run one thing at a time:

| Component | VRAM | Note |
|---|---|---|
| HaMeR (step 1) | ~12 GB | stop the Pi-0 server first |
| PALM perception (step 3) | almost the whole GPU | stop the Pi-0 server first |
| Pi-0 server + one Isaac Lab (step 4) | ~9 GB + ~4–5 GB | just fits; do not run two Isaac instances while Pi-0 is on |

## 2. Installation

### 2.1. This repo

```bash
git clone -b dd-palm-ur5e git@github.com:datrich/PALM.git ~/dd_palm_ws
cd ~/dd_palm_ws
```

All external paths are set in `env.sh`. Each variable has a default and can be overridden with an environment variable
before `source env.sh`:

| Variable | Default | What it is |
|---|---|---|
| `LAB_VENV` | `~/fall26_envtest/.venv` | Isaac Lab 3 venv (runs `run_robot.py`, `eval_grasp.py`, `summary.py`) |
| `ISAAC_PYTHON` | `~/env_isaacsim6/bin/python` | Isaac Sim 6.0 Python (runs `00_build_robot.py`) |
| `HAMER_PYTHON` | `~/miniconda3/envs/manimo-latest/bin/python` | DemoDiffusion's HaMeR env (steps 1, 2) |
| `DEMODIFFUSION_DIR` | `~/demodiffusion` | DemoDiffusion repo |
| `PALM_REPRO` | `~/palm_reproduce` | PALM repo |
| `PALM_PERC` | `~/palm_perc` | PALM perception environment (venv, auxiliary repos, MANO) |
| `PALM_PYTHON` | `$PALM_PERC/.venv/bin/python` | PALM perception Python (step 3) |
| `ARENA_DATA`, `HOCAP_DATA`, `HOT3D_DATA` | `~/{arena,hocap,hot3d}_ws_sim/human_data` | demo data per environment |
| `D435_USD` | `~/d435_import/d435_1/completed435ros.usd` | D435 camera USD |

### 2.2. Isaac Sim 6.0 + Isaac Lab 3.0.0b2

Install following the [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) guide into a Python 3.12 venv, then point
`LAB_VENV` at it. This venv additionally needs `trimesh` (used for scoring); `pxr`, `numpy` and `scipy` ship with Isaac.

Assemble the robot once (UR5e arm + 2F-85 into one USD, gripper mount joint oriented correctly, the asset's mimic joints
kept):

```bash
source env.sh
$ISAAC_PYTHON scripts/00_build_robot.py        # -> assets/robot/ur5e_robotiq_2f85.usd
```

### 2.3. DemoDiffusion: HaMeR and Pi-0

```bash
git clone --recursive https://github.com/demodiffusion/demodiffusion.git ~/demodiffusion
```

- **HaMeR** (steps 1, 2): install following `demodiffusion/collect/hamer/README.md` (use the bundled submodule) and
  download the HaMeR / ViTPose / detectron2 checkpoints (`fetch_demo_data.sh`). Its conda env is referenced by
  `HAMER_PYTHON`; this env additionally needs `scipy` and `scikit-learn`.
- **Pi-0 DROID** (step 4): install openpi in `demodiffusion/deploy/openpi` with `uv` as in its README
  (`GIT_LFS_SKIP_SMUDGE=1 uv sync`), which creates a `.venv` in that directory. The `pi0_droid` checkpoint (~12 GB) is
  read from `~/.cache/openpi/openpi-assets/checkpoints/pi0_droid`; if absent, openpi downloads it from
  `s3://openpi-assets`. Start the server:

  ```bash
  bash scripts/serve_pi0.sh          # port 8000; stop: pkill -f "serve_policy.py --port 8000"
  ```

  `run_batch.sh` starts and stops the server itself, so you usually do not need to call this by hand.

### 2.4. PALM and the perception environment

```bash
git clone https://github.com/datrich/PALM.git ~/palm_reproduce
```

The PALM repo is not public yet. To request access to the repo and to the model-M checkpoint, contact the emails in
[section 3.1](#31-getting-the-prebuilt-data-package). The PALM code is not modified. The perception environment
(`$PALM_PERC`) consists of:

- `.venv/`: Python 3.12, PyTorch with CUDA (torch 2.11 + cu130 was used), the packages in PALM's `requirements.txt`,
  `scikit-learn` and `pybind11`.
- `repos/`:
  - [WiLoR](https://github.com/rolpotamias/WiLoR), with `pretrained_models` and `mano_data/MANO_RIGHT.pkl`.
  - [FoundationPose](https://github.com/NVlabs/FoundationPose): build the C++ extension `mycpp`; without it
    `eval_objpose` fails in `cluster_poses`.
  - [SAM 2](https://github.com/facebookresearch/sam2), with the checkpoint `sam2.1_hiera_base_plus.pt`.
  - [nvdiffrast](https://github.com/NVlabs/nvdiffrast).
- Grounding DINO: configured as in PALM's `palm/sim/target_id.py`.
- `private_mano/`: `MANO_{LEFT,RIGHT}.pkl` without chumpy, `jreg.npz` (16 × 778 J_regressor per hand),
  `mano_regions.npz` (hand regions from skinning weights). The last two can be rebuilt from MANO.
- PALM's model-M checkpoint: `mh_A3f_l2r10_f0_s0`.

Always run step 3 with `env -u PYTHONPATH $PALM_PYTHON ...`, so that this venv does not mix with Isaac Lab's packages.

## 3. Input data

This repo **only reads** data. Demos are built and rendered in separate simulation workspaces that are not part of this
repo.

### 3.1. Getting the prebuilt data package

The rendered data used in this research is not on GitHub, because it contains PALM hand geometry and assets with
restricted licenses. It covers 45 tasks: 3 `arena`, 37 `hocap`, 5 `hot3d`. To reproduce the results, email us to get a
Google Drive link:

- **taotau2109@gmail.com**
- **buiminhtuandat@gmail.com**

In the email, give your name, affiliation and intended use. The data is provided for **non-commercial research only**;
you must keep and comply with the licenses in the package's `LICENSES/` folder.

The package is four `.tar` files, to be extracted into one folder, e.g. `~/DD_PALM_data`:

| File | Contents | Size |
|---|---|---|
| `DD_PALM_data_common.tar` | `d435/d435_1/` (D435 camera USD), `LICENSES/` | ~11 MB |
| `DD_PALM_data_arena.tar` | `arena_ws_sim/human_data/<3 tasks>/`, `arena_ws_sim/assets_usd/arena/{<3 tasks>, _deps}/` | ~0.8 GB |
| `DD_PALM_data_hocap.tar` | `hocap_ws_sim/human_data/<37 tasks>/`, `hocap_ws_sim/assets_usd/hocap/` | ~4 GB |
| `DD_PALM_data_hot3d.tar` | `hot3d_ws_sim/human_data/<5 tasks>/`, `hot3d_ws_sim/assets_usd/hot3d/` | ~0.4 GB |

Each task in `human_data/` contains only `meta.json`, `demo_video.mp4`, `traj_0/rig4/` and `traj_0/processed_3d/` (format
in [section 3.2](#32-data-format)). Download only the environments you want to run, plus `common`.

```bash
mkdir -p ~/DD_PALM_data
for f in DD_PALM_data_*.tar; do tar -xf "$f" -C ~/DD_PALM_data; done
python3 scripts/relocate_data.py ~/DD_PALM_data     # rewrites absolute paths in meta.json / cams.json / *.usda
# then set the variables the script prints, before sourcing env.sh:
export ARENA_DATA=~/DD_PALM_data/arena_ws_sim/human_data
export HOCAP_DATA=~/DD_PALM_data/hocap_ws_sim/human_data
export HOT3D_DATA=~/DD_PALM_data/hot3d_ws_sim/human_data
export D435_USD=~/DD_PALM_data/d435/d435_1/completed435ros.usd
source env.sh
```

`meta.json` and the USD files refer to assets by absolute path. If you skip `relocate_data.py`, `run_robot.py` STOPS
because of missing assets.

### 3.2. Data format

This part is for anyone who wants to build new tasks in the same format. Three environments have been used:

| `env` | Source | Path variable |
|---|---|---|
| `arena` | IsaacLab-Arena / RoboLab (real USD table + objects) | `ARENA_DATA` |
| `hocap` | HO-Cap | `HOCAP_DATA` |
| `hot3d` | HOT3D | `HOT3D_DATA` |

To add a new environment, add one line to `ENVS` in `src/ddpalm/envs.py`.

Each task is a folder `<data>/<task>/`:

```
<task>/
  meta.json                 description of the scene and task
  demo_video.mp4            demo video (to compare with the robot video)
  traj_0/rig4/              4 D435 placed as PALM's camera rig, 30 Hz
    cams.json               W, H, K (pinhole 640×480), cams[i].T_world_cam (OpenCV convention), ...
    cam0..cam3/{rgb,depth,mask}/%05d.*      cam0 = the camera sent to Pi-0 (front-side view, as in the DemoDiffusion paper)
    DONE                    marks that rendering has finished
  traj_0/processed_3d/      GT, ONLY for scoring and checks (never fed to a model)
    demo_obj_pose.npy       (num objects, N, 4, 4) object pose over time, robot-base frame, 15 Hz
    demo_hand_mesh.npz | demo_palm_skin.npz   demo hand mesh (vertices, visible)
    gt_righthand_3d_keypoints.npy             21 GT hand keypoints (only to report HaMeR error)
```

The `meta.json` keys that the code uses:

| Key | Meaning |
|---|---|
| `hand` | `"right"` / `"left"` |
| `prompt` | the instruction sent to Pi-0 |
| `T_world_robot` | 4×4, maps the robot-base frame to the source environment's world |
| `floor_z_robot` | floor height in the robot-base frame |
| `background_usd` | (`arena`) background USD: table, room |
| `tables_robot` | (`hocap`, `hot3d`) list of box tables: `center`, `size_xy_world`, `yaw` |
| `objects[]` | `uid`, `name`, `usd`, `mass`, `T_robot_obj_start`, `main` (the target object), optional `kinematic`, `display_color` |
| `demo_events` | (optional) grasp / release marks of the demo, for reporting only |

Conventions: everything is in the robot-base frame (table surface z = 0), 4×4 matrices act on column vectors, and
Isaac Lab 3 quaternions are ordered **xyzw**.

## 4. Pipeline

```
<data>/<task>/ : meta.json, demo_video.mp4, traj_0/rig4 (RGB-D 4 D435, 30 Hz)
   │
   ├─ 1  scripts/1_dd_hamer.py      frames 0, 2, 4, ... (15 Hz): detectron2 → ViTPose → HaMeR on each camera,
   │                                ORIGINAL triangulate_with_ransac over 4 cameras → righthand_3d_keypoints.npy
   ├─ 2  scripts/2_dd_retarget.py   ORIGINAL save_eef_gripper → eef_pose.npy, retarget_gripper_action.npy
   │                                (work/<env>/<task>/dd/traj_0/processed_3d/)
   └─ 3  scripts/3_palm.py          original PALM → work/<env>/<task>/palm_grasp.json
            1a fit_mano (WiLoR on 4 cameras + MANO fit to depth)   1b target_id (Grounding DINO + SAM 2)
            1c eval_objpose (FoundationPose, mesh built from depth)  2 hand–object contact
            3 perc_source → perc_m (model M + hand) → select (2F-85, C1); t_g / t_end; wrist W(t)
   ▼
 4  scripts/run_robot.py    UR5e in Isaac Lab ↔ Pi-0 server every 8 steps  [--palm: PALM segment, Pi-0 off]
      → results/<env>/<task>/{dd,dd_palm}/run<k>/{video.mp4, metrics.json, rollout.npz}
 5  scripts/eval_grasp.py   scores the grasp and the carry, PALM style (Hold, Task, D_h, slip) → grasp_eval.json
 6  scripts/summary.py      → results/<env>/summary.md, results/TONG_HOP.md (DD vs DD + PALM)
```

Steps 1–3 run once per task. Steps 4–6 can be repeated as often as you like.

## 5. Running

```bash
source env.sh

# Steps 1–3: prepare the model inputs. Pi-0 must be OFF (GPU).
$HAMER_PYTHON scripts/1_dd_hamer.py    --env arena --tasks <task> [<task> ...]   # [--no_video]
$HAMER_PYTHON scripts/2_dd_retarget.py --env arena --tasks <task> [<task> ...]
env -u PYTHONPATH $PALM_PYTHON scripts/3_palm.py --env arena --tasks <task> [...] # [--steps prep,stage1,contact,grasp]

# Steps 4–6: run the robot N times per method, then score and summarize. The Pi-0 server is started / stopped automatically.
bash scripts/run_batch.sh arena 3 <task> [<task> ...]
```

`run_batch.sh <env> [N] [task ...]`:
- With no tasks, it runs every task of the env that has an `eef_pose.npy`.
- It **deletes `results/<env>/<task>/` before running**, so only the latest results remain.
- Run k runs DD then DD + PALM with the same `--seed k`, then calls `eval_grasp.py` and `summary.py`.
- Environment variables:
  - `MODES=dd_palm`: rerun only DD + PALM, keeping the DD results.
  - `RESUME=1`: resume after an interruption; nothing is deleted, and runs that already have `metrics.json` +
    `video.mp4` are skipped.
  - `KEEP_SERVER=1`: leave the Pi-0 server running when done, for chaining several batches.
- Logs: `results/<env>/logs/<task>_<method>_run<k>.txt`. Each run prints one `XONG ...` ("done") line; if it stops
  midway it prints `DỪNG: ...` ("stopped").

Single runs and re-scoring:

```bash
python scripts/run_robot.py --env arena --task <task> [--palm] --run 1 [--gui]   # one run (the Pi-0 server must be on)
python3 scripts/eval_grasp.py [--env hocap] [--tasks ...] [--refresh]            # re-score from rollout.npz, no robot run
python3 scripts/summary.py                                                        # rebuild the summary tables
```

Commonly used options of `run_robot.py`:

| Option | Default | Meaning |
|---|---|---|
| `--palm` | off | DD + PALM instead of DD |
| `--run`, `--seed` | 1, = `--run` | run index (folder `run<k>`) and seed |
| `--time_denoise` | 0.2 | DemoDiffusion's denoising `time` |
| `--gripper_threshold` | 0.2 | threshold used to binarize the demo gripper |
| `--grip_effort`, `--grip_stiffness`, `--grip_armature` | 10 N·m, 1000, 0.005 | 2F-85 `finger_joint` |
| `--gui`, `--no_video` | off | open the Isaac window / do not record video |

Before each batch, look at one frame of `video.mp4` next to `demo_video.mp4`. The robot scene must match the demo scene:
objects, colors, table, camera angles. The runner checks the USD assets at startup and STOPS if any is missing.

## 6. Example: `arena_04_lift_object`

Task: lift a cube about 30 cm, right hand, prompt `"pick up the cube and lift it up"`.

```bash
source env.sh
T=arena_04_lift_object
$HAMER_PYTHON scripts/1_dd_hamer.py    --env arena --tasks $T
$HAMER_PYTHON scripts/2_dd_retarget.py --env arena --tasks $T
env -u PYTHONPATH $PALM_PYTHON scripts/3_palm.py --env arena --tasks $T
bash scripts/run_batch.sh arena 3 $T
```

After steps 1–3, the folder `work/arena/arena_04_lift_object/` contains:

```
meta.json                      copy of the data's meta (the steps append check measurements to it)
hamer_overlay.mp4              HaMeR 2D (green), reprojected 3D points (red), GT (blue, for viewing only)
dd/calib/cam<i>_{intrinsics,extrinsics}.npy
dd/traj_0/processed_3d/{hamer_kp2d.npz, righthand_3d_keypoints.npy, eef_pose.npy, retarget_gripper_action.npy}
palm_grasp.json                found, t_g / t_end (30 Hz frames), T_g (4×4), aperture, wrist trajectory, ...
```

After steps 4–6:

```
results/arena/arena_04_lift_object/
  demo_video.mp4
  dd/run1..3/       {video.mp4, metrics.json, rollout.npz, grasp_eval.json}
  dd_palm/run1..3/  {video.mp4, metrics.json, rollout.npz, grasp_eval.json}
results/arena/summary.md       per-task tables + DD vs DD + PALM comparison + PALM pose
results/TONG_HOP.md            summary over all environments + the reason each run failed to hold the object
```

Each run takes about 30 seconds on a 16 GB GPU (excluding Isaac startup); the first run takes longer. Results obtained
with this configuration (3 runs per method):

| Method | pose / close command | grasp | lift | Hold | Task | D_h (mm) | slip (mm / °) |
|---|---|---|---|---|---|---|---|
| DD | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 | – | – |
| DD + PALM | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 6 | 5 / 6 |

DD does issue a close command, but the gripper schedule derived from hand aperture closes too early, while the hand is
still reaching for the object, so it cannot grasp. DD + PALM grasps exactly where the human held the cube and keeps it
throughout the lift.

Result files:
- `metrics.json`: measurements of the run (error to the initial pose, TCP tracking error, Pi-0 inference time, gripper
  configuration, the PALM segment's milestones) and `fail` if any: `init_unreachable` (could not reach `eef_pose[0]`; the
  run still goes on to produce a video) or `palm_no_pose`.
- `rollout.npz`: per 15 Hz step: `tcp_target`, `tcp_actual` (xyz + quaternion xyzw), `grip_cmd`, `q_grip` (finger
  joint), `obj` (object poses), `q` (UR5e joints), `qF` (shadow Franka joints), `src` (whether DD or PALM was in control),
  `demo_eef`, `demo_grip`.
- `grasp_eval.json`: the stages and metrics of [section 7](#7-scoring-palm-style-grasp-metrics).

### 6.1. Highlighted results: DD + PALM vs. DD

Overall, over all **44 scored tasks** (132 runs per method; scoring rules in [section 7](#7-scoring-palm-style-grasp-metrics)):

| Metric | DD | DD + PALM | Δ = (DD + PALM) − DD [95 % CI] |
|---|---|---|---|
| grasp (on the object, in time) | 0.000 | 0.447 | +0.447 [+0.311, +0.591]* |
| grasp and lift ≥ 1 cm | 0.000 | 0.348 | +0.348 [+0.220, +0.485]* |
| **Hold** (no slip > 20 mm / 15° until the human stops carrying) | 0.000 | 0.205 | +0.205 [+0.091, +0.318]* |
| **Task** (Hold and D_h ≤ 20 mm) | 0.000 | 0.182 | +0.182 [+0.068, +0.295]* |

DD never grasped the object in any scored run (the gripper schedule derived from hand aperture closes too early, while the
hand is still reaching). DD + PALM grasped in 45 % of runs and completed the whole task in 18 %, a significant gain. It is
not uniform: in 11 of the 44 tasks PALM produces no grasp pose at all (`palm_no_pose`, counted as 0), and many other
tasks end in a grasp that is correct but slips. The five tasks below are the ones where it works best. They were
**selected from the 44** (all with Task = 3/3 for DD + PALM and 0/3 for DD, ranked by lift height), so they show what the
method can do, not its typical result. Full per-task tables: `results/<env>/summary.md` and `results/TONG_HOP.md`
(generated, not committed).

| Task | Object, prompt | Hand | Method | pose | grasp | lift | Hold | Task | D_h (mm) | slip (mm / °) | lift (cm) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `hocap_0004_G04_1` | bottle, "pick up the bottle and put it back down" | right | DD | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 | – | – | – |
| | | | **DD + PALM** | 3/3 | **3/3** | **3/3** | **3/3** | **3/3** | 2 | 0 / 0 | 31 |
| `arena_04_lift_object` | cube, "pick up the cube and lift it up" | right | DD | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 | – | – | – |
| | | | **DD + PALM** | 3/3 | **3/3** | **3/3** | **3/3** | **3/3** | 6 | 5 / 6 | 29 |
| `hocap_0005_G19_3` | green cup, "pick up the green cup and put it back down" | right | DD | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 | – | – | – |
| | | | **DD + PALM** | 3/3 | **3/3** | **3/3** | **3/3** | **3/3** | 3 | 0 / 0 | 29 |
| `hocap_0002_G10_2` | small bottle, "pick up the small bottle and put it back down" | right | DD | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 | – | – | – |
| | | | **DD + PALM** | 3/3 | **3/3** | **3/3** | **3/3** | **3/3** | 8 | 1 / 1 | 26 |
| `hocap_0000_G18_3` | shoe, "pick up the shoe and put it back down" | left | DD | 2/3 | 0/3 | 0/3 | 0/3 | 0/3 | – | – | – |
| | | | **DD + PALM** | 3/3 | **3/3** | **3/3** | **3/3** | **3/3** | 0 | 0 / 1 | 25 |

In all five, DD + PALM grasps in every run, within 8 mm of where the human hand touched the object (D_h), lifts it
25–31 cm, and the object slips at most 5 mm / 6° relative to the gripper while being carried. Two of the five
(`hocap_0002_G10_2`, `hocap_0000_G18_3`) are flagged `init_unreachable`: the UR5e could not reach the first retargeted pose,
so the run continues anyway; they are still scored by physics. `hocap_0000_G18_3` is a left-hand demo. Each number
is the median over 3 runs per method; the rollouts are in `results/<env>/<task>/{dd,dd_palm}/run<k>/` (`video.mp4`).

## 7. Scoring: PALM-style grasp metrics

DD and DD + PALM are compared by **grasp metrics**, following PALM's evaluation (`tws/sim_replay.py`,
`palm/grasp/report.py`, `report_stages.py`). `scripts/eval_grasp.py` scores from the existing `rollout.npz`, with no
need to rerun the robot; GT is used only for scoring.

| Metric | Definition here | In PALM |
|---|---|---|
| carry phase | the human's carry phase in the GT demo (`tws/replay_select`: center of mass ≥ 2 cm high, peak ≥ 3 cm, lasting ≥ 1 s; starts when the object leaves the table − 0.1 s). The robot runs in step with the demo (step t = 15 Hz frame t) | replay segment from t_g to the end of the carry phase |
| pose | DD + PALM: `found`; DD: a gripper close command occurs before the carry phase ends | `khong_co_tu_the` ("no pose") |
| grasp | close command lasting ≥ 0.4 s, `finger_joint` stops on the object (0.05–0.75 rad: not fully closed, not blocked), ≥ 5 object points inside the region between the two pads; the grasp segment must begin before the human starts carrying + 1 s | pad force > 0.3 F (`khong_kep`, "no grasp") |
| lift | object center of mass rises > 1 cm within [t_c, end of carry phase) | `lifted` |
| slip | object pose change relative to the gripper body (TCP frame), measured at the center of mass, relative to the moment the grasp begins t_c; the max is taken (mm / degrees) | same (relative to `base_link`) |
| **Hold** | grasp + lift + slip ≤ 20 mm and ≤ 15° until the carry phase ends | grasp + slip ≤ 20 mm / 15° over the whole replay |
| D_h | mean distance from the contact points of the two pads on the object (at t_c) to the **region where the human hand touches the object** (object-surface points within 5 mm of the GT hand mesh in the frames being held) | to the GT contact region with importance label ≥ threshold |
| **Task** | Hold and D_h ≤ 20 mm (sweeping 10 / 30 mm as well) | same |

The stages are cumulative: pose → grasp → lift → Hold. The comparison tables use the per-task mean rate (N runs per
task) and the paired difference (DD + PALM) − DD, with a 95 % bootstrap confidence interval over tasks (`*` =
significant). D_h, slip and lift height are medians over the runs that satisfy the condition. Two conventions:
- If DD + PALM produces no pose (`palm_no_pose`), the run counts as 0 at every stage, even though the robot still runs DD
  to produce a video.
- `init_unreachable` runs are still scored by physics; the notes column flags them.

Differences from PALM to keep in mind when reading the numbers:
- The robot here is a UR5e arm tracking a trajectory, not a free-flying gripper tracking the wrist as in `sim_replay`. The
  grip force is set by the `finger_joint` torque limit (10 N·m), not by 20 times the object's weight.
- The contact region here is all contact points, because new objects have no importance labels. When the demo hand does
  not touch the object in a frame (the synthetic hand of `arena`), the part of the object nearest the hand is used
  (minimum distance + 5 mm) and marked "approximate human contact region".
- The 2F-85 gripper uses the asset's mimic joints like the real gripper: only `finger_joint` has a PD controller
  (10 N·m), and the other 5 finger joints follow via `PhysxMimicJointAPI`, so the two fingers always have the same
  angle. The finger joint has armature 0.005 kg·m² (`--grip_armature`; the real 2F-85 has a screw drive that is almost
  not back-drivable). A smaller armature makes the mimic unstable when the gripper is pressed against the table. If the
  finger joint leaves [−1, 1] rad, the runner STOPS and writes no result.

Output: `results/<env>/<task>/<method>/run<k>/grasp_eval.json`, and the human-contact cache
`results/<env>/<task>/human_contact_gt.npz` (`--refresh` recomputes it).

## 8. Original DemoDiffusion on the UR5e

- The original functions are loaded **verbatim** from `collect/hamer/preprocess.py` (`src/ddpalm/dd_orig.py`):
  - `triangulate_with_ransac`: 100 iterations, 25 px threshold.
  - EMA α = 0.1.
  - `save_eef_gripper`: z = (wrist → thumb) + (wrist → mean of the 4 fingertips), x = −(CA × BA), position = wrist
    − 6.2 cm along z, gripper = 1 − hand aperture / 8.5 cm.
- The loop follows `deploy/demodiffusion.py`: 15 Hz, `predict_action_horizon` 10, demo gripper binarized at 0.2, runs up
  to `N − 10`, starts at `eef_pose[0]`. Pi-0 is called **every 8 steps** with the external + wrist camera images
  (224 px), 7 joints, gripper opening, the prompt and the 10 retargeted actions; the first 8 actions are executed, and the
  gripper closes if its value > 0.5.
- Robot change: Pi-0 DROID outputs Franka joint velocities. A **"shadow Franka"** (`src/ddpalm/droid_franka.py`, DROID IK
  at `pinch_site`) runs in parallel and the UR5e tracks its pinch point. The state sent to Pi-0 is the shadow Franka's
  joints, synchronized from the UR5e's real TCP. `eef_pose` is the `panda_link8` pose (manimo: `cartesian_position` = FK to
  `panda_link8`), so the pinch point = eef ⊕ 0.1558 m along z.
- Scene: `arena` uses the real background USD + objects; `hocap` / `hot3d` use a box table + colored objects as when the
  demo was rendered. The 4 external cameras are placed exactly as in `rig4/cams.json`; one D435 is mounted on the wrist
  DROID-style.

## 9. Original PALM

The PALM code is not modified. `scripts/3_palm.py` builds `work/<env>/palm_sim/` in the data layout of `palm.sim`
(symlinks to the rig4 images), then runs:

| Step | Module / configuration | Note |
|---|---|---|
| 1a | `palm.sim.fit_mano --variants pc --free_gate 0.5` | WiLoR on 4 cameras + MANO fit to depth |
| 1b | `palm.sim.target_id --hand_filter --single_obj` | Grounding DINO + SAM 2: the object mask is used |
| 1c | `palm.sim.eval_objpose --mesh recon --batched --graph 1 --recon_filter 1` | FoundationPose, mesh reconstructed from depth, mask and predicted hand |
| 2 | contact, `pipe` combination (`--plane --pred 0.002,0,0.003 --tsm 8 --hmin 0.8`) | re-implemented without GT: the scoring frames are those where the **predicted** hand is near the cloud |
| 3 | `perc_source --frames lift` → `perc_m` (`mh_A3f_l2r10_f0_s0`) → `perc_poses --mls 0.006 --tws-static` → `select` (2F-85, C1, wrist preferred) | re-implemented without GT: scene = the demo's world frame (Tf = I) |

- **t_g / t_end**: defined as in `tws/replay_select` (first carry phase: center of mass ≥ 2 cm high, peak ≥ 3 cm, ≥ 1 s),
  computed on the **perceived** object motion, not GT.
- **Carrying the object** as in `tws/sim_replay`: TCP(t) = W(t) W(t_g)⁻¹ T_g, where W is the anatomical wrist frame from the
  predicted MANO hand, Gaussian-smoothed with σ = 1.5 frames.
- **On the robot** (`run_robot.py --palm`), around the grasp PALM replaces DD and Pi-0 is off. Sequence:
  1. Move in 1 s to T_g backed off by PRE_D along the approach direction (PRE_D is the largest of 8 / 5 / 3 / 0 cm that
     does not touch the table).
  2. Move straight to T_g in 0.4 s.
  3. Close the gripper.
  4. Carry the object following W(t) until t_end.
  5. Hand control back to DD: Pi-0 is turned back on, starting from the robot's real state.
- If `found = 0`, it records `fail = palm_no_pose` and the robot runs DD to produce a video; in scoring, that run counts
  as failed.
- `palm_grasp.json` also has a `checks_gt` section (perceived object pose vs. GT, t_g vs. t_g computed on GT), for
  reporting only.

## 10. Differences from the originals

| # | Difference | Reason |
|---|---|---|
| 1 | 4 D435 on PALM's rig; Pi-0 sees rig cam1 (front-side, +110° from the direction facing the robot); the whole rig is raised by dz per task (chosen automatically from hand + object visibility) | PALM's rig is designed for low lifts; objects here are lifted high and the hand leaves the frame of many cameras |
| 2 | Demo captured at 30 Hz; DD takes every 2nd frame (15 Hz) | design choice: PALM's rig renders at 30 Hz, original DD runs at 15 Hz |
| 3 | Pi-0 is called every 8 steps (the original calls it every step) | design choice |
| 4 | Left hand: only the x-axis sign flips, `x = +(CA × BA)`, position unchanged; HaMeR keypoints are flipped back to the right image positions | design choice |
| 5 | Simulated images contain no person, so detectron2 often misses: try the previous frame's hand box (enlarged × 4), then the whole frame | necessary |
| 6 | Keypoints go into triangulation as (v, u) (the original function reads `y, x = kp`); frames with < 2 inlier cameras take the nearest frame; frames where no camera sees the hand do not call `triangulate_with_ransac` | match the original format; avoid the EMA pulling toward the origin; the original function fails in SVD on an empty array |
| 7 | `quat_to_rmat` replaced by `Rotation.from_quat(q).as_matrix()` | newer scipy dropped the `degrees` parameter |
| 8 | UR5e + 2F-85 tracks the shadow Franka; `eef_pose` (link8) → pinch point + 0.1558 m | robot change |
| 9 | PALM: `obj_T` = I and a dummy mesh for `eval_objpose` (the original module only uses them for scoring); contact / `perc_*` / poses re-implemented without GT | keep GT out of the models |
| 10 | `jreg.npz`, `mano_regions.npz` rebuilt from MANO | the authors' versions are not available |
| 11 | Model M fixed to fold 0 | objects are outside PALM's dataset, so there is no fold of their own |
| 12 | In the PALM segment, Pi-0 is off: move (1 s) → approach PRE_D (0.4 s) → close (0.5 s) → carry to t_end | design choice |
| 13 | Dataset suffixes (`hot3d`, `robolab`, `ycb`, ...) are stripped from the object name before it is used as the Grounding DINO prompt | names in the meta carry a source suffix |
| 14 | When switching to PALM, choose T_g or T_g·Rz(π) (same center, grasp axis and approach direction; only the two pads swap), whichever is closer to the current TCP | the 2F-85 is symmetric so PALM does not fix the sense of the grasp axis; on the arm, the wrong sense makes the wrist rotate ~180° before grasping |

No home-made component is added to DD or PALM: no gripper-release guard, no floor / wrist lifting, no deriving the gripper
from hand aperture beyond the original formula.

## 11. Repo layout

```
env.sh                       paths + Isaac Lab venv activation
scripts/
  00_build_robot.py          assemble the UR5e + 2F-85 USD (once)
  1_dd_hamer.py              DD step 1: HaMeR on 4 cameras + original triangulate
  2_dd_retarget.py           DD step 2: original save_eef_gripper
  relocate_data.py           rewrite the data package's paths after extraction (section 3.1)
  3_palm.py                  original PALM → palm_grasp.json
  run_robot.py               one robot run (DD or DD + PALM)
  run_batch.sh               N runs × 2 methods + scoring + summary; manages the Pi-0 server
  serve_pi0.sh               Pi-0 DROID server (openpi)
  eval_grasp.py              PALM-style scoring → grasp_eval.json
  summary.py                 summary tables → results/<env>/summary.md, results/TONG_HOP.md
src/ddpalm/
  dd_orig.py                 DemoDiffusion's original functions (loaded verbatim)
  envs.py                    data / work / results paths per env
  robot.py, ur5e.py          UR5e + 2F-85: FK / IK, TCP
  droid_franka.py            shadow Franka (DROID IK)
configs/
  hocap_collision_overrides.json   custom collision type for a few HO-Cap objects
  notes_<env>.md             per-env notes, copied into TONG_HOP.md
work/, results/, assets/     generated at run time (not committed)
```

## 12. Acknowledgements

This repo builds on: [DemoDiffusion](https://github.com/demodiffusion/demodiffusion),
[PALM](https://github.com/datrich/PALM), [openpi / Pi-0](https://github.com/Physical-Intelligence/openpi),
[HaMeR](https://github.com/geopavlakos/hamer), [WiLoR](https://github.com/rolpotamias/WiLoR),
[FoundationPose](https://github.com/NVlabs/FoundationPose), [SAM 2](https://github.com/facebookresearch/sam2),
[Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), [MANO](https://mano.is.tue.mpg.de),
[Isaac Lab](https://github.com/isaac-sim/IsaacLab), and the [HO-Cap](https://irvlutd.github.io/HOCap/) and
[HOT3D](https://facebookresearch.github.io/hot3d/) datasets plus IsaacLab-Arena / RoboLab. Each component is subject to
its own license.
