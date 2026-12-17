# DITTO_PALM: DITTO and DITTO + PALM on a UR5e in Isaac Lab

This repo has a **UR5e arm with a Robotiq 2F-85 gripper** redo a manipulation that a human demonstrated, in a physics
simulation in Isaac Lab. The input is a **human demonstration video** (RGB + depth) and one RGB-D snapshot of the robot's
scene. Two methods are run and compared on the same tasks:

| Method | Name in code | Idea |
|---|---|---|
| **DITTO** | `ditto` | [DITTO](https://github.com/robot-learning-freiburg/DITTO) (IROS 2024), with the original code: Hands23 + SAM masks → the object's 6-DoF trajectory (RAFT flow + depth + RANSAC) → LoFTR + RANSAC warp of that trajectory onto the robot's scene. The grasp pose comes from Contact-GraspNet, filtered by IK, taking the grasp closest to the warped human hand (as in the paper). |
| **DITTO + PALM** | `ditto_palm` | Identical to DITTO, except for one step: the grasp pose comes from [PALM](https://github.com/datrich/PALM) (original), which perceives the hand, the object and the object pose from the RGB-D of 4 D435 cameras and selects a 2F-85 grasp pose. The warped object trajectory and the carry are the same as in DITTO. |

The two methods differ only in how the grasp pose is chosen, so the difference between them is PALM's contribution.

> **Principle:** no model **ever** uses ground truth (GT). DITTO's input is the RGB-D of one demo camera plus the RGB-D
> of one live camera; PALM's input is the RGB-D of the 4 D435 cameras of its rig (`rig4`). GT (object pose and mesh, hand
> mesh, rendered masks) is only used to build the scene, render the demo, place the cameras, score the runs and measure
> errors.

The sister workspace `dd_palm_ws` (DemoDiffusion and DemoDiffusion + PALM, branch
[`dd-palm-ur5e`](https://github.com/datrich/PALM/tree/dd-palm-ur5e)) is the reference: same robot, same tasks, same PALM
results, same scoring.

## Contents

1. [Requirements](#1-requirements)
2. [Installation](#2-installation)
3. [Input data](#3-input-data)
4. [Pipeline](#4-pipeline)
5. [Running](#5-running)
6. [Example: `hocap_0002_G10_2`](#6-example-hocap_0002_g10_2)
7. [Scoring: PALM-style grasp metrics](#7-scoring-palm-style-grasp-metrics)
8. [Original DITTO on the UR5e](#8-original-ditto-on-the-ur5e)
9. [Original PALM](#9-original-palm)
10. [Differences from the originals](#10-differences-from-the-originals)
11. [Repo layout](#11-repo-layout)
12. [Acknowledgements](#12-acknowledgements)

> **Language note:** the code comments, docstrings and generated reports (`results/**/summary.md`,
> `results/TONG_HOP.md`) are written in Vietnamese. Some log messages are also Vietnamese (`KẾT QUẢ`, `DỪNG`; see
> [section 5](#5-running)). File names such as `TONG_HOP.md` ("overall summary") are kept as they are.

---

## 1. Requirements

- Linux, NVIDIA GPU with **16 GB VRAM** or more (tested on an RTX 4070 Ti SUPER 16 GB, compute capability 8.9).
- **Isaac Sim 6.0 + Isaac Lab 3.0.0b2** (Python 3.12).
- The [DITTO](https://github.com/robot-learning-freiburg/DITTO) repo (tested at commit `46f9c71`) and its dependencies:
  casino, flowcontrol, RAFT, CNOS, Hands23, Contact-GraspNet ([section 2.3](#23-ditto-and-contact-graspnet)).
- The [PALM](https://github.com/datrich/PALM) repo and its perception environment: WiLoR, FoundationPose, SAM 2,
  Grounding DINO, MANO ([section 2.4](#24-palm-and-the-perception-environment)).
- The **MANO** model (download from <https://mano.is.tue.mpg.de>; registration and license agreement required).
- Demo data: the same package as `dd_palm_ws` ([section 3.1](#31-getting-the-data)).

Run one GPU job at a time. `run_batch.sh` runs the steps one after the other; if another job is using the GPU, wait for it
to finish before starting a batch.

## 2. Installation

### 2.1. This repo

```bash
git clone -b ditto-palm-ur5e git@github.com:datrich/PALM.git ~/ditto_palm_ws
cd ~/ditto_palm_ws
```

All external paths are set in `env.sh`. Each variable has a default and can be overridden with an environment variable
before `source env.sh`:

| Variable | Default | What it is |
|---|---|---|
| `LAB_VENV` | `~/fall26_envtest/.venv` | Isaac Lab 3 venv (activated by `env.sh`; runs steps 2, 2b, robot, `eval_grasp.py`, `summary.py`) |
| `ISAAC_PYTHON` | `~/env_isaacsim6/bin/python` | Isaac Sim 6.0 Python (runs `00_build_robot.py`) |
| `DITTO_REPO` | `~/DITTO` | the original DITTO repo |
| `DITTO_DEPS` | `~/ditto_deps` | DITTO's dependencies (casino, flowcontrol, RAFT, cnos, hands23_detector, contact_graspnet) |
| `DITTO_PYTHON` | `~/miniconda3/envs/ditto/bin/python` | conda env `ditto` (steps 1, 3) |
| `CGN_PYTHON` | `~/miniconda3/envs/cgn/bin/python` | conda env `cgn`: Contact-GraspNet, TensorFlow (step 4) |
| `PALM_REPRO` | `~/palm_reproduce` | PALM repo |
| `PALM_PERC` | `~/palm_perc` | PALM perception environment (venv, auxiliary repos, MANO) |
| `PALM_PYTHON` | `$PALM_PERC/.venv/bin/python` | PALM perception Python (step 5) |
| `ARENA_DATA`, `HOCAP_DATA`, `HOT3D_DATA` | `~/{arena,hocap,hot3d}_ws_sim/human_data` | demo data per environment (read only) |

`env.sh` also puts `src/` on `PYTHONPATH`. Run the conda and PALM scripts with `env -u PYTHONPATH ...`, so that those
environments do not mix with Isaac Lab's packages.

### 2.2. Isaac Sim 6.0 + Isaac Lab 3.0.0b2

Install following the [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) guide into a Python 3.12 venv, then point
`LAB_VENV` at it. This venv additionally needs `trimesh` (used for scoring); `pxr`, `numpy` and `scipy` ship with Isaac.

Assemble the robot once (UR5e arm + 2F-85 into one USD, gripper mount joint oriented correctly, the asset's mimic joints
kept):

```bash
source env.sh
$ISAAC_PYTHON scripts/00_build_robot.py        # -> assets/robot/ur5e_robotiq_2f85.usd
```

### 2.3. DITTO and Contact-GraspNet

```bash
git clone https://github.com/robot-learning-freiburg/DITTO.git ~/DITTO
nice -n 15 bash scripts/setup_envs.sh all > work/logs/setup_envs.txt 2>&1     # or: ditto | cgn
```

`setup_envs.sh` can be run again: a step that is already done is skipped. The extra repos are cloned to `~/ditto_deps`.

- **Conda env `ditto`** (Python 3.10; steps 1, 3): torch 2.1.2 + cu121; the packages of DITTO's `requirements.txt`;
  [detectron2](https://github.com/facebookresearch/detectron2) built for sm_89; [casino](https://github.com/SuperN1ck/casino),
  [flowcontrol](https://github.com/SuperN1ck/flowcontrol), [RAFT](https://github.com/kwikwag/RAFT) (package branch, with
  `raft-things.pth`); [CNOS](https://github.com/SuperN1ck/cnos); SAM `vit_h`
  (`~/DITTO/data/sam_checkpoints/sam_vit_h_4b8939.pth`); the public Hands23 weights `model_hands23.pth`
  (`~/ditto_deps/hands23_detector/model_weights/`); DINOv2 `vitl14` (torch hub); LoFTR (kornia 0.7.1).
- **Conda env `cgn`** (Python 3.10; step 4): TensorFlow 2.15.1 (CUDA 12) and the original
  [Contact-GraspNet](https://github.com/NVlabs/contact_graspnet) with its checkpoint
  `checkpoints/scene_test_2048_bs3_hor_sigma_001`. The `pointnet2` `tf_ops` are rebuilt for TF 2.15 / sm_89 (c++17, with a
  `cudaDeviceSynchronize()` around each kernel call; without it the grasp output is empty or CUDA reports an illegal
  address).

### 2.4. PALM and the perception environment

Same as in `dd_palm_ws`: the PALM repo at `~/palm_reproduce` (not public yet; sections 2.4 and 3.1 of that README say how
to request access) and the perception environment `~/palm_perc` (`.venv/` with WiLoR, FoundationPose, SAM 2, Grounding DINO,
nvdiffrast; `private_mano/` with `MANO_{LEFT,RIGHT}.pkl`, `jreg.npz`, `mano_regions.npz`; PALM's model-M checkpoint
`mh_A3f_l2r10_f0_s0`). The PALM code is not modified.

`scripts/5_palm.py` is the same PALM run as `dd_palm_ws/scripts/3_palm.py` (same code, same configuration, same RGB-D input
from the 4 D435 cameras), so both workspaces get the same `palm_grasp.json`. `run_batch.sh` runs step 5 for a task only when
its `palm_grasp.json` is missing. To reuse the results of a `dd_palm_ws` checkout instead of recomputing them, copy
`work/<env>/palm_sim/` (`cp -a`, to keep the symlinks) and `work/<env>/<task>/palm_grasp.json` into this workspace. To
recompute anyway, set `PALM_RERUN=1`.

## 3. Input data

This repo **only reads** the demo data. Demos are built and rendered in separate simulation workspaces that are not part of
this repo; everything this repo writes goes to `work/` and `results/`.

### 3.1. Getting the data

The data is the same package as in `dd_palm_ws`: 45 tasks (3 `arena`, 37 `hocap`, 5 `hot3d`). Follow section 3.1 of the
`dd_palm_ws` README to get it, extract it, and rewrite its absolute paths (`scripts/relocate_data.py` there), then set
`ARENA_DATA`, `HOCAP_DATA` and `HOT3D_DATA` before sourcing `env.sh`. The data is for **non-commercial research only**;
keep and comply with the licenses in the package's `LICENSES/` folder. If the assets of a task are missing, the runner
STOPS.

### 3.2. Data format

Three environments are used:

| `env` | Source | Path variable |
|---|---|---|
| `arena` | IsaacLab-Arena / RoboLab (real USD table + objects) | `ARENA_DATA` |
| `hocap` | HO-Cap | `HOCAP_DATA` |
| `hot3d` | HOT3D (only the 5 tasks whose `traj_0/rig4/DONE` exists) | `HOT3D_DATA` |

To add a new environment, add one line to `ENVS` in `src/dittopalm/envs.py`.

Each task is a folder `<data>/<task>/`:

```
<task>/
  meta.json                 description of the scene and task
  demo_video.mp4            demo video seen by the 4 D435 rig cameras (to compare with the robot video)
  traj_0/rig4/              4 D435 placed as PALM's camera rig, 30 Hz  (used by PALM, and to compare / check)
    cams.json               W, H, K (pinhole 640×480), cams[i].T_world_cam (OpenCV convention), ...
    cam0..cam3/{rgb,depth,mask}/%05d.*
    DONE                    marks that rendering has finished
  traj_0/processed_3d/      GT, ONLY to build the scene, render / place cameras, score and check (never fed to a model)
    demo_obj_pose.npy       (num objects, N, 4, 4) object pose over time, robot-base frame, 15 Hz
    demo_hand_mesh.npz | demo_palm_skin.npz   demo hand mesh (vertices, visible)
```

The `meta.json` keys the code uses:

| Key | Meaning |
|---|---|
| `hand` | `"right"` / `"left"` |
| `prompt` | the task instruction (only shown in the still-image videos; neither DITTO nor PALM uses text) |
| `T_world_robot` | 4×4, maps the robot-base frame to the source environment's world |
| `floor_z_robot` | floor height in the robot-base frame |
| `background_usd` | (`arena`) background USD: table, room |
| `tables_robot` | (`hocap`, `hot3d`) list of box tables: `center`, `size_xy_world`, `yaw` |
| `objects[]` | `uid`, `name`, `usd`, `mass`, `T_robot_obj_start`, `main` (the target object), optional `kinematic`, `display_color` |
| `demo_events` | (optional) grasp / release marks of the demo, for reporting only |

The two cameras DITTO uses are **not** in the data; this repo creates them for each task ([section 8](#8-original-ditto-on-the-ur5e)):

```
work/<env>/<task>/ditto/live/{rgb.png, depth.npy, cam.json}      live camera: one RGB-D snapshot of the robot's scene
work/<env>/<task>/ditto_cam/{cams.json, cam0/{rgb,depth,mask}/%05d.*, DONE, preview.jpg, demo_cam.mp4}
                                                                  demo camera: the demo re-rendered, 30 Hz
```

Conventions: everything is in the robot-base frame (table surface z = 0), cameras follow the OpenCV axes (`T_robot_cam`,
z looks forward), 4×4 matrices act on column vectors, and Isaac Lab 3 quaternions are ordered **xyzw**.

## 4. Pipeline

```
<data>/<task>/ : meta.json, demo_video.mp4, traj_0/rig4 (RGB-D 4 D435, 30 Hz)
   │
   ├─ 2  scripts/2_live_snapshot.py     [Isaac]  robot scene at HOME, an external D435 ("live camera") high behind or
   │                                             beside the base, looking down 40–50° → live/{rgb.png, depth.npy, cam.json}
   ├─ 2b scripts/2b_render_demo_cam.py  [Isaac]  re-render the human demo with ONE "demo camera" whose optical axis is
   │                                             exactly 20° off the live camera → work/<env>/<task>/ditto_cam/
   │
   ├─ 1  scripts/1_ditto_demo.py        [ditto]  Hands23 on every frame → t_start / t_stop → SAM on frame 0 →
   │                                             RAFT + depth + RANSAC → object trajectory → demo_traj.npz
   ├─ 3  scripts/3_ditto_warp.py        [ditto]  LoFTR + RANSAC from demo frame 0 to the live image → T_warp, warped
   │                                             trajectory, hand and object mask  (one seed per run k)
   ├─ 4  scripts/4_cgn_grasp.py         [cgn]    Contact-GraspNet on the warped mask + IK filter + nearest to the demo
   │                                             hand → grasp_ditto_run<k>.json
   └─ 5  scripts/5_palm.py              [palm]   original PALM on the 4 D435 of rig4 → work/<env>/<task>/palm_grasp.json
   ▼
 6  scripts/run_robot.py   UR5e in Isaac Lab  [--mode ditto | ditto_palm]
      → results/<env>/<task>/{ditto,ditto_palm}/run<k>/{video.mp4, metrics.json, rollout.npz}
 7  scripts/eval_grasp.py   scores the grasp and the carry, PALM style (Hold, Task, D_h, slip) → grasp_eval.json
 8  scripts/check_videos.py every run and every demo has a video
 9  scripts/summary.py      → results/<env>/summary.md, results/TONG_HOP.md (DITTO vs DITTO + PALM)
```

The order in `run_batch.sh` is **2 → 2b → 1 → 3 → 4 → 5 → robot → eval → videos → summary**. Steps 2–5 run once per task
(steps 3 and 4 once per seed k); steps 6–9 can be repeated as often as you like.

## 5. Running

```bash
source env.sh

# Whole batch: arena (3 tasks), hocap (37), hot3d (5) × 3 runs × 2 methods, then score and summarize (hours of GPU)
bash scripts/run_all.sh > results/RUN_ALL.log 2>&1

# One environment, N runs per method, optionally a subset of tasks
bash scripts/run_batch.sh hocap 3 [<task> ...]
```

`run_batch.sh <env> [N] [task ...]`:
- With no tasks, it runs every task of the env that has `traj_0/rig4/DONE`.
- Without `RESUME=1` it **deletes `results/<env>/<task>/` and `work/<env>/<task>/ditto/` before running** (keeping
  `ditto/live/` and `ditto_cam/`, which are the camera setup), so only the latest results remain.
- Step 2b is only redone when `ditto_cam/` is missing or does not match the live camera (`envs.demo_cam` STOPS otherwise).
- Run k runs DITTO then DITTO + PALM with the same seed k, then calls `check_videos.py --fill` for that run.
- At the end it calls `eval_grasp.py`, `check_videos.py --fill` (its exit code 0 means every result has a video) and
  `summary.py`.
- Environment variables:
  - `RESUME=1`: resume after an interruption; nothing is deleted, steps that already have a result are skipped, and runs
    that already have `metrics.json` are skipped.
  - `PALM_RERUN=1`: recompute `palm_grasp.json` with step 5.
- Logs: `results/<env>/logs/<task>_<method>_run<k>.txt` and one log per step (`1_ditto_demo.txt`, `3_ditto_warp.txt`,
  `4_cgn_grasp.txt`, `5_palm.txt`, `eval_grasp.txt`). Each robot run prints one `[run] KẾT QUẢ ...` ("result") line; if
  it stops midway it prints `DỪNG: ...` ("stopped").

Each step can also be run by hand:

```bash
python scripts/2_live_snapshot.py --env hocap --task <t>                                   # Isaac
python scripts/2b_render_demo_cam.py --env hocap --task <t> [--angle 20] [--check_rig 1]   # Isaac
env -u PYTHONPATH $DITTO_PYTHON scripts/1_ditto_demo.py --env hocap --tasks <t> [--overwrite]
env -u PYTHONPATH $DITTO_PYTHON scripts/3_ditto_warp.py --env hocap --runs 3 --tasks <t>
env -u PYTHONPATH $CGN_PYTHON   scripts/4_cgn_grasp.py  --env hocap --runs 3 --tasks <t>
env -u PYTHONPATH $PALM_PYTHON  scripts/5_palm.py       --env hocap --tasks <t>            # only to recompute PALM
python scripts/run_robot.py --env hocap --task <t> --mode ditto|ditto_palm --run 1
python3 scripts/eval_grasp.py [--env hocap] [--tasks ...] [--refresh]    # re-score from rollout.npz, no robot run
python3 scripts/check_videos.py [--env hocap] [--tasks ...] [--fill]      # check every run and demo has a video
python3 scripts/summary.py                                               # rebuild the summary tables
```

If you change the code of a step, rerun that step without `RESUME=1`; otherwise the old result is reused.

Options of `run_robot.py` (the Isaac app is always headless; the AppLauncher options are also accepted):

| Option | Default | Meaning |
|---|---|---|
| `--mode` | required | `ditto` or `ditto_palm` |
| `--run` | 1 | run index (folder `run<k>`), also the seed and the index of the `warp_run<k>` / `grasp_ditto_run<k>` it reads |
| `--grip_effort`, `--grip_armature` | 10 N·m, 0.005 kg·m² | 2F-85 `finger_joint` (defaults in `dittopalm.robot`) |
| `--no_video` | off | do not record video |

Every run has a `video.mp4`, including runs that do not simulate (see [section 6](#6-example-hocap_0002_g10_2)).
`check_videos.py` verifies this, and `run_batch.sh` runs it after each run and at the end of a batch. Before a batch, look
at one frame of `video.mp4` next to `demo_video.mp4`. The robot scene must match the demo scene: objects, colors, table.
The runner checks the USD assets at startup and STOPS if any is missing.

## 6. Example: `hocap_0002_G10_2`

Task: pick up a small bottle and put it back down, right hand, prompt `"pick up the small bottle and put it back down"`.

```bash
source env.sh
T=hocap_0002_G10_2
bash scripts/run_batch.sh hocap 3 $T          # steps 2 → 9 for this task, 3 runs per method
```

To run the steps one by one (see [section 5](#5-running)) and then the batch, pass `RESUME=1` to the batch so that it does not
delete what you computed: `RESUME=1 bash scripts/run_batch.sh hocap 3 $T`.

After the steps, `work/hocap/hocap_0002_G10_2/` contains:

```
meta.json                      copy of the data's meta
palm_grasp.json                found, t_g / t_end (30 Hz frames), T_g (4×4), aperture, wrist trajectory, ...
ditto_cam/                     demo camera: cams.json, cam0/{rgb,depth,mask}, preview.jpg (demo ↔ live), demo_cam.mp4
ditto/
  live/{rgb.png, depth.npy, cam.json}
  demo/                        the demo in DITTO's record layout (rgb, depth, intrinsics, hands23/, sam_refined/, ...)
  demo_traj.npz, demo_status.json, demo_overlay.jpg
  warp_run1..3.{npz,jpg}, warp_status.json
  grasp_ditto_run1..3.json, grasp_status.json
```

After the robot and the scoring:

```
results/hocap/hocap_0002_G10_2/
  demo_video.mp4               the demo seen by the rig4 cameras (copied from the data)
  demo_video_ditto_cam.mp4     the demo seen by DITTO's demo camera (copied from work/.../ditto_cam/demo_cam.mp4)
  human_contact_gt.npz         human contact region (cache of eval_grasp.py)
  ditto/run1..3/        {video.mp4, metrics.json, grasp_eval.json}               ← no rollout.npz: the robot did not run
  ditto_palm/run1..3/   {video.mp4, metrics.json, rollout.npz, grasp_eval.json}
results/hocap/summary.md       per-task tables + DITTO vs DITTO + PALM + the state of every step
results/TONG_HOP.md            summary over all environments + the reason each run failed to hold the object
```

Results on this task (3 runs per method):

| Method | pose | grasp | lift | Hold | Task | D_h (mm) | slip (mm / °) | lift (cm) |
|---|---|---|---|---|---|---|---|---|
| DITTO | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | – | – | – |
| DITTO + PALM | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 18 | 1 / 3 | 25 |

DITTO never reaches the robot here: Contact-GraspNet gives no grasp on the warped object mask (`ditto_cgn_no_grasp`), so
the three runs are not simulated, count as 0 at every stage, and each has a still-image `video.mp4` that states the reason.
DITTO + PALM takes the same object trajectory and grasps the bottle where the human held it (D_h 18 mm against a 20 mm
threshold), lifts it 25 cm and keeps it for the whole carry (median slip 1 mm / 3°).

Result files:
- `metrics.json`: measurements of the run (`simulated`, `fail` and `fail_detail` if any, the grasp used and how well the
  TCP reached it, TCP tracking error, gripper configuration, object measures, `wall_s`).
- `rollout.npz` (only for runs that finished the simulation): per 15 Hz step, the TCP target and actual poses, the gripper
  command and finger joint, the object poses, the robot joints and the phase.
- `grasp_eval.json`: the stages and metrics of [section 7](#7-scoring-palm-style-grasp-metrics).
- `video.mp4`:
  - a finished run: the robot video;
  - a run that is not simulated: a 3 s still image (live camera, demo camera, and the reason in red);
  - a gripper that blew up (`gripper_unstable`): the frames up to the blow-up, then a red banner;
  - an unexpected error (`fail = crash`) or a killed runner (`fail = killed`, set by `check_videos.py --fill`): a still image.

`fail` codes: `ditto_hands23_no_grasp`, `ditto_hands23_no_object` (step 1), `ditto_mask_live_rong`, `ditto_cgn_no_grasp`,
`ditto_cgn_no_feasible` (step 4), `palm_no_pose` (PALM found no pose; DITTO's grasp is **not** used instead),
`gripper_unstable`, `crash`, `killed`.

### 6.1. Results over all tasks: DITTO + PALM vs. DITTO

Over all **44 scored tasks** (132 runs per method; `hot3d` `di_chuot_2` has no carry phase and cannot be scored; scoring
rules in [section 7](#7-scoring-palm-style-grasp-metrics)):

| Metric | DITTO | DITTO + PALM | Δ = (DITTO + PALM) − DITTO [95 % CI] |
|---|---|---|---|
| has a grasp pose and a trajectory to execute | 0.303 | 0.750 | +0.447 [+0.273, +0.614]* |
| grasp (on the object, in time) | 0.098 | 0.394 | +0.295 [+0.167, +0.432]* |
| grasp and lift ≥ 1 cm | 0.053 | 0.227 | +0.174 [+0.076, +0.280]* |
| **Hold** (no slip > 20 mm / 15° until the human stops carrying) | 0.038 | 0.091 | +0.053 [+0.008, +0.114]* |
| **Task** (Hold and D_h ≤ 20 mm) | 0.030 | 0.091 | +0.061 [+0.015, +0.129]* |

(`*` = the 95 % bootstrap interval over tasks excludes 0.)

PALM's advantage is clear up to the lift, but the end result is small: only 5 (DITTO) and 12 (DITTO + PALM) of the 132 runs
reach Hold, so the lower bound of the Hold interval is close to 0. Where the runs are lost:

- **DITTO**: 95 of 132 runs never reach the robot, because step 4 finds nothing usable: 48 `ditto_cgn_no_feasible`
  (no grasp passes the IK / table filter), 26 `ditto_cgn_no_grasp`, 21 `ditto_mask_live_rong` (the warped object mask is
  empty). When DITTO does lift the object it holds it well (median slip 2.3 mm / 4.2° over 7 lifts).
- **DITTO + PALM**: 36 runs (12 tasks) have no PALM pose (`palm_no_pose`, counted as 0), and 2 runs end with
  `gripper_unstable`. Of the 97 simulated runs, 30 lift the object, but 18 of those do not hold it (9 drop it), because the
  robot carries the object along DITTO's trajectory, and that trajectory is often wrong: 33 of the 45 tasks have a RANSAC
  tracking step that failed (identity, as in the original DITTO), and the trajectory's median error against GT is 13 cm
  (7 cm for the 12 tasks without a failed step). Many trajectories also sink below the table, so the TCP tracking error
  exceeds 5 cm in 34 of 97 runs (0 of 40 for DITTO).

The tasks where any run reached Hold, all five of them, are listed below (median over 3 runs; `hocap_0000_G18_3` is a
left-hand demo):

| Task | Object, prompt | Method | pose | grasp | lift | Hold | Task | D_h (mm) | slip (mm / °) | lift (cm) |
|---|---|---|---|---|---|---|---|---|---|---|
| `hocap_0000_G18_3` | shoe, "pick up the shoe and put it back down" | DITTO | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3 | 1 / 2 | 30 |
| | | DITTO + PALM | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 1 | 0 / 0 | 23 |
| `hocap_0002_G10_2` | small bottle, "pick up the small bottle and put it back down" | DITTO | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | – | – | – |
| | | DITTO + PALM | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 18 | 1 / 3 | 25 |
| `hocap_0017_G09_4` | bottle, "pick up the bottle and put it back down" | DITTO | 3/3 | 3/3 | 3/3 | 2/3 | 1/3 | 6 | 2 / 4 | 24 |
| | | DITTO + PALM | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 1 | 1 / 2 | 25 |
| `arena_04_lift_object` | cube, "pick up the cube and lift it up" | DITTO | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | – | – | – |
| | | DITTO + PALM | 3/3 | 2/3 | 2/3 | 2/3 | 2/3 | 8 | 0 / 0 | 15 |
| `hocap_0048_G16_2` | small box, "pick up the small box and put it back down" | DITTO | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 | – | – | – |
| | | DITTO + PALM | 3/3 | 3/3 | 1/3 | 1/3 | 1/3 | 1 | 8 / 5 | 0 |

In the other 39 tasks no run reached Hold. Full per-task tables, the tasks where PALM gives no pose, and the reason each
run failed to hold the object: `results/<env>/summary.md` and `results/TONG_HOP.md` (generated).

## 7. Scoring: PALM-style grasp metrics

DITTO and DITTO + PALM are compared by **grasp metrics**, following PALM's evaluation (`tws/sim_replay.py`,
`palm/grasp/report.py`, `report_stages.py`). `scripts/eval_grasp.py` is a copy of the one in `dd_palm_ws` (same geometry,
same thresholds, same human contact region, same D_h); only the time mapping differs, because DITTO's robot does not run
in step with the demo. It scores from the existing `rollout.npz`, with no need to rerun the robot; GT is used only for
scoring.

| Metric | Definition here | In PALM |
|---|---|---|
| carry phase | the human's carry phase in the GT demo (`tws/replay_select`: center of mass ≥ 2 cm high, peak ≥ 3 cm, lasting ≥ 1 s; starts when the object leaves the table − 0.1 s) | replay segment from t_g to the end of the carry phase |
| pose | the run has a grasp pose **and** a DITTO trajectory to execute (`ditto`: Contact-GraspNet found a feasible grasp; `ditto_palm`: PALM `found` and DITTO's steps 1–3 succeeded) | `khong_co_tu_the` ("no pose") |
| grasp | close command lasting ≥ 0.4 s, `finger_joint` stops on the object (0.05–0.75 rad: not fully closed, not blocked), ≥ 5 object points inside the region between the two pads; the grasp must begin before the robot starts carrying + 1 s | pad force > 0.3 F (`khong_kep`, "no grasp") |
| lift | object center of mass rises > 1 cm | `lifted` |
| slip | object pose change relative to the gripper body (TCP frame), measured at the center of mass, relative to the moment the grasp begins t_c; the max over the holding window (mm / degrees). A slip > 60 mm counts as a drop | same (relative to `base_link`) |
| **Hold** | grasp + lift + slip ≤ 20 mm and ≤ 15° over the whole holding window | grasp + slip ≤ 20 mm / 15° over the whole replay |
| D_h | mean distance from the contact points of the two pads on the object (at t_c) to the **region where the human hand touches the object** (object-surface points within 5 mm of the GT hand mesh in the frames being held) | to the GT contact region with importance label ≥ threshold |
| **Task** | Hold and D_h ≤ 20 mm (sweeping 10 / 30 mm as well) | same |

The stages are cumulative: pose → grasp → lift → Hold. The comparison tables use the per-task mean rate (N runs per
task) and the paired difference (DITTO + PALM) − DITTO, with a 95 % bootstrap confidence interval over tasks (`*` =
significant). D_h, slip and lift height are medians over the runs that satisfy the condition.

How the robot's time is mapped to the human's carry phase (the difference from `dd_palm_ws`):
- The robot goes HOME → back-off → approach → close → pause → **carry** → open → retreat. Carry step i follows demo frame
  f_a + 2(i + 1) at 30 Hz, where f_a is DITTO's `t_start` (`ditto`) or PALM's `t_g` (`ditto_palm`), up to DITTO's `t_stop`.
- A demo frame f therefore corresponds to robot step s_carry0 + (f − f_a) / 2 − 1, and the holding window ends when the
  human's carry phase ends, or when the robot opens the gripper, whichever comes first.
- The robot may not cover the whole human carry phase (DITTO stops early, or f_a is late). `grasp_eval.json` records
  `carry_cover` (the fraction of the human's carry phase the robot performed), and `carry_no_overlap` if there is no overlap.

Conventions:
- A run that is **not simulated** (a DITTO step failed, `palm_no_pose`, `gripper_unstable`) counts as 0 at every stage. A
  PALM run that finds no pose is not given DITTO's grasp instead.
- When the demo hand does not touch the object in a frame (the synthetic hand of `arena`), the part of the object nearest
  the hand is used (minimum distance + 5 mm) and marked `human_contact_approx`.
- The contact region here is all contact points, because new objects have no importance labels.

Differences from PALM to keep in mind when reading the numbers:
- The robot here is a UR5e arm tracking a trajectory, not a free-flying gripper tracking the wrist as in `sim_replay`. The
  grip force is set by the `finger_joint` torque limit (10 N·m), not by 20 times the object's weight.
- The 2F-85 gripper uses the asset's mimic joints like the real gripper: only `finger_joint` has a PD controller and is
  given a target, and the other 5 finger joints follow via `PhysxMimicJointAPI`, so the two fingers always have the same
  angle. The finger joint has armature 0.005 kg·m² (`--grip_armature`), the same as `dd_palm_ws`; a smaller armature makes the
  mimic unstable when the gripper is pressed against the table. If the finger joint leaves
  [−1, 1] rad, the runner stops that run (`fail = gripper_unstable`), still writes `metrics.json` and a video, and the run
  counts as 0 at every stage. The runner does not score the task's own success; the grasp metrics are the score.

Output: `results/<env>/<task>/<method>/run<k>/grasp_eval.json`, and the human-contact cache
`results/<env>/<task>/human_contact_gt.npz` (`--refresh` recomputes it).

## 8. Original DITTO on the UR5e

**Stage 1: the object's trajectory from the demo** (`1_ditto_demo.py`, offline, once per task). The original scripts and
functions are called as they are:
- `process_with_hands23.py`: Hands23 on every frame → hand and object masks.
- `auto_annotate_timesteps` (`hands23_helpers.extract_start_stop`): `t_start` (the hand starts holding) and `t_stop` (the
  release), with no manual correction.
- `refine_with_sam.py`: SAM `vit_h` on frame 0; the mask that overlaps Hands23's object mask at `t_start` the most
  (IoU ≥ 0.25) is the object.
- `Trajectory.from_hands23(loader, 11)`: 11 key frames (10 steps) between `t_start` and `t_stop`; for each pair of
  consecutive frames, RAFT optical flow inside the object mask, lifted to 3D with the depth, and RANSAC rigid fit (5 mm
  threshold) → one relative 4×4 transform; the chain is `trajectory_3D` in the camera frame, plus the hand position at
  `t_start`.

**Stage 2: onto the robot's scene** (`3_ditto_warp.py`, once per seed k). `warp_3D_onto_live_frame` (LoFTR + RANSAC
between demo frame 0 and the live image) gives `T_warp`; the trajectory, the demo hand position and the object mask are
warped with it, then converted to the robot-base frame with the live camera's `T_robot_cam`. The robot scene is set up like
the demo scene, so a correct `T_warp` is close to the identity in the robot-base frame (GT is used only to check this).

**Grasp** (`4_cgn_grasp.py`; the public DITTO code has none, so this follows Sec. III-C of the paper): Contact-GraspNet on
the point cloud of the live depth, segmentation = the warped object mask, keeping grasps with contact points on the object;
converted to the UR5e + 2F-85 TCP; filtered by IK (reach the grasp, the back-off pose and the whole carry trajectory
`T_ee(t) = T_obj(t) T_obj(t_start)⁻¹ T_g` within 1 cm / 3°, gripper body not through the table, wrist not below the table);
then the grasp closest to the warped human hand.

**Execution** (`run_robot.py`): HOME → back-off pose PRE_D (the largest of 8 / 5 / 3 / 0 cm along the approach direction
that does not touch the table; 2 s) → straight approach (0.6 s) → close (0.5 s) → pause (0.5 s) → carry
`T_ee(f) = T_obj(f) T_obj(f_a)⁻¹ T_g` (one control step = 2 demo frames at 30 Hz = 15 Hz control) → open (0.6 s) → retreat
10 cm along the approach direction (1 s). `T_g` or `T_g·Rz(π)` is used, whichever is closer to the TCP at HOME (the 2F-85 is
symmetric). The UR5e follows with IK in Isaac Lab; the gripper is the mimic 2F-85 ([section 7](#7-scoring-palm-style-grasp-metrics)).

**The two cameras** (DITTO is single-camera; in the paper the demo and the robot use the same ZED2i on a mobile base, which
stands in a different place):
- **Live camera** (step 2): one external D435 (640×480, rig4's intrinsics) high behind or beside the robot base, looking down
  40–50° at the table, at 0.40 / 0.60 / 0.80 m from the base; the candidate where the main object and every touched object
  are fully in view is chosen. The robot is at HOME. GT only places it.
- **Demo camera** (step 2b): the demo re-rendered by **one** camera whose optical axis is **exactly 20°** off the live
  camera (the live camera's heading rotated about the vertical axis, same height and downward angle; 28.4° of azimuth for a
  45° pitch). It is placed on the position nearest to the live camera that still sees the whole demo, with the main object and
  every touched object in view in frame 0 (DITTO takes the object mask and does the warp on frame 0). The scene, hand,
  colors, 15 → 30 Hz interpolation and lighting are those of rig4; on `hocap_0000_G18_3`, re-rendering rig4's cam1 with this
  script differs from the existing image by 1.05 / 255 on average (RGB, about JPEG noise) and 0.25 mm (depth). The 4 rig4
  cameras that PALM uses are not touched.
  Why: rig4's cameras are 44–102° off the live camera, too much for LoFTR.
- On `hot3d` the live camera sits very close to the object while the demo camera must stand back to see the whole demo,
  so the image scales differ a lot and the warp is harder.

**Failure policy:**
- **Hands23 misses the hand or the object** on the simulated images: the task fails (`ditto_hands23_no_grasp` /
  `ditto_hands23_no_object`). It is DITTO's failure; there is no fallback.
- **RANSAC fails** (tracking in step 1, warp in step 3): as in the original, the identity transform is used and the run goes
  on, and the robot still runs. `1_ditto_demo.py` and `3_ditto_warp.py` patch `fitting_ransac.Ransac.run` only to count the
  failures (`demo_status.json["ransac_failed_steps"]`, `warp_status.json`), which are reported next to each failed run. No
  home-made threshold discards a bad warp or trajectory.

## 9. Original PALM

The PALM code is not modified. `scripts/5_palm.py` is a copy of `dd_palm_ws/scripts/3_palm.py` (only the path module is
changed to `dittopalm.envs`). It builds `work/<env>/palm_sim/` in the data layout of `palm.sim` (symlinks to the rig4
images), then runs:

| Step | Module / configuration | Note |
|---|---|---|
| 1a | `palm.sim.fit_mano --variants pc --free_gate 0.5` | WiLoR on 4 cameras + MANO fit to depth |
| 1b | `palm.sim.target_id --hand_filter --single_obj` | Grounding DINO + SAM 2: the object mask is used |
| 1c | `palm.sim.eval_objpose --mesh recon --batched --graph 1 --recon_filter 1` | FoundationPose, mesh reconstructed from depth, mask and predicted hand |
| 2 | contact, `pipe` combination (`--plane --pred 0.002,0,0.003 --tsm 8 --hmin 0.8`) | re-implemented without GT: the scoring frames are those where the **predicted** hand is near the cloud |
| 3 | `perc_source --frames lift` → `perc_m` (`mh_A3f_l2r10_f0_s0`) → `perc_poses --mls 0.006 --tws-static` → `select` (2F-85, C1, wrist preferred) | re-implemented without GT: scene = the demo's world frame (Tf = I) |

- **t_g / t_end**: defined as in `tws/replay_select`, computed on the **perceived** object motion, not GT.
- **How it joins DITTO** (`ditto_palm`): PALM replaces **only** the grasp-pose step. The grasp `T_g` (robot-base frame,
  matching the object pose at demo frame `t_g`) is moved to the live scene like DITTO's own grasp: `T_g_live = T_warp · T_g`,
  and the carry follows DITTO's warped object trajectory, anchored at `f_a = t_g`. PALM's wrist trajectory is **not** used.
  DITTO has no policy to hand control back to, so there is no "switch off and on" step as in `dd_palm_ws`.
- If `found = 0`, `fail = palm_no_pose`: the run is not simulated and counts as failed. DITTO's grasp is not used instead.
- `palm_grasp.json` also has a `checks_gt` section (perceived object pose vs. GT, t_g vs. t_g computed on GT), for
  reporting only.
- The PALM results of the 45 tasks are the same as those of `dd_palm_ws` and can be copied from it (section 2.4);
  re-running steps 2–3 on `hocap_0005_G19_3` and `hocap_0006_G19_4` here reproduced them byte for byte.

## 10. Differences from the originals

| # | Difference | Reason |
|---|---|---|
| 1 | Contact-GraspNet wrapper + UR5e IK filter written here, following the paper | the public DITTO code has no grasping module |
| 2 | Franka + MoveIt → UR5e + IK in Isaac Lab: back-off, approach, close, pause, carry along the interpolated trajectory, open, retreat | robot change |
| 3 | torch cu121 / TF 2.15 (CUDA 12) instead of cu117 / TF 2.2 (CUDA 10.1); detectron2 and flowcontrol / RAFT built by hand; `tf_ops` rebuilt (c++17, sm_89, with device synchronization) | the GPU is sm_89; older CUDA does not support it |
| 4 | Hands23 predictor rebuilt in `src/dittopalm/hands23.py` as in the original `demo.py`'s `set_cfg`, with the public `model_hands23.pth` | the authors' `hodetector.utils.demo.get_hands23` that DITTO imports is not public |
| 5 | No manual annotation: `time_steps.yaml` has only the automatic `t_start` / `t_stop`; no container object, no `redetect_with_cnos` | the paper checks and corrects masks by hand; here everything is automatic |
| 6 | The live camera is a fixed external D435 in the scene of a fixed UR5e | the paper uses a ZED2i on a mobile base |
| 7 | The demo camera is a simulated camera, rendered by this repo's `2b_render_demo_cam.py`, with its optical axis exactly 20° off the live camera | the paper uses the same camera for the demo and the live scene, standing in a different place |
| 8 | Hands23 missing the hand / object on simulated images is DITTO's failure, with no fallback | decision, not a workaround |
| 9 | A failed RANSAC (tracking, warp) uses the identity and the run goes on; the failures are only counted | what the original does |
| 10 | DITTO + PALM: only the grasp step is replaced; `T_g_live = T_warp · T_g`, anchored at PALM's `t_g`; `T_g` or `T_g·Rz(π)` is the one closer to the TCP | PALM's contribution is the grasp pose |
| 11 | PALM: `obj_T` = I and a dummy mesh for `eval_objpose`; contact / `perc_*` / poses re-implemented without GT; model M fixed to fold 0; `jreg.npz`, `mano_regions.npz` rebuilt from MANO | keep GT out of the models; the authors' versions are not available (as in `dd_palm_ws`) |
| 12 | The PALM results of the 45 tasks can be copied from `dd_palm_ws` instead of recomputed | the same code, configuration and RGB-D input give the same result; saves hours of GPU |
| 13 | 2F-85 mimic gripper: armature 0.005 and only `finger_joint` is given a target, as in `dd_palm_ws` | the two repos' gripper behaves the same, so the two repos' numbers can be compared |
| 14 | Every run has a video; runs that do not simulate get a still image with the reason | so that no result is left unseen |

Nothing is added to DITTO or PALM that decides whether a result is good: no threshold removes a bad warp or trajectory, no
fallback grasp replaces a missing PALM pose, and the runner does not score the task's own success.

## 11. Repo layout

```
env.sh                       paths + Isaac Lab venv activation
scripts/
  setup_envs.sh              install the conda envs `ditto` and `cgn` (repeatable)
  00_build_robot.py          assemble the UR5e + 2F-85 USD (once)
  2_live_snapshot.py         step 2: live camera + RGB-D snapshot of the robot scene
  2b_render_demo_cam.py      step 2b: re-render the demo with DITTO's demo camera
  1_ditto_demo.py            step 1: Hands23, t_start / t_stop, SAM, RAFT + RANSAC → object trajectory
  3_ditto_warp.py            step 3: LoFTR + RANSAC warp, hand and mask
  4_cgn_grasp.py             step 4: Contact-GraspNet + IK filter + nearest to the hand
  5_palm.py                  step 5: original PALM → palm_grasp.json (a copy of dd_palm_ws's 3_palm.py)
  run_robot.py               one robot run (ditto or ditto_palm)
  run_batch.sh               one environment: steps 2 → 9 for N runs × 2 methods
  run_all.sh                 the whole batch: arena, hocap, hot3d × 3 runs
  eval_grasp.py              PALM-style scoring → grasp_eval.json
  check_videos.py            check (and with --fill, make up) the video of every run and demo
  summary.py                 summary tables → results/<env>/summary.md, results/TONG_HOP.md (inserts docs/NHAN_XET_TONG_HOP.md
                             if you write one)
src/dittopalm/
  envs.py                    data / work / results paths per env, demo-camera check, shared transforms
  scene.py                   the robot scene, identical to the demo scene (stops if a USD asset is missing)
  robot.py, ur5e.py          UR5e + 2F-85 (mimic gripper): FK / IK, TCP, gripper configuration
  hands23.py                 the Hands23 predictor
  fail_video.py              still-image and crash videos for runs that do not (fully) simulate
configs/
  hocap_collision_overrides.json   custom collision type for a few HO-Cap objects
work/, results/, assets/     generated at run time (not committed)
```

## 12. Acknowledgements

This repo builds on: [DITTO](https://github.com/robot-learning-freiburg/DITTO), [PALM](https://github.com/datrich/PALM),
[Contact-GraspNet](https://github.com/NVlabs/contact_graspnet), [Hands23](https://github.com/EvaCheng-cty/hands23_detector),
[RAFT](https://github.com/princeton-vl/RAFT), [flowcontrol](https://github.com/SuperN1ck/flowcontrol),
[casino](https://github.com/SuperN1ck/casino), [CNOS](https://github.com/nv-nguyen/cnos),
[Segment Anything](https://github.com/facebookresearch/segment-anything), [LoFTR](https://github.com/zju3dv/LoFTR) (through
[kornia](https://github.com/kornia/kornia)), [detectron2](https://github.com/facebookresearch/detectron2),
[WiLoR](https://github.com/rolpotamias/WiLoR), [FoundationPose](https://github.com/NVlabs/FoundationPose),
[SAM 2](https://github.com/facebookresearch/sam2), [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO),
[MANO](https://mano.is.tue.mpg.de), [Isaac Lab](https://github.com/isaac-sim/IsaacLab), and the
[HO-Cap](https://irvlutd.github.io/HOCap/) and [HOT3D](https://facebookresearch.github.io/hot3d/) datasets plus
IsaacLab-Arena / RoboLab. Each component is subject to its own license.
