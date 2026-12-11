# PALM: Contact-Point-Guided Adaptively-Learned Trajectories for Few-Shot Robot Manipulation

PALM turns **one human demonstration**, recorded by RGB-D cameras, into a **parallel-jaw grasp at the place where the
human held the object** that also **resists the motion the task imposes**.

The key idea is physical. From the object motion we compute the **task wrench** the hand had to apply in every frame
(TWS). We distribute it over the friction cones of the human contacts (GWS) and obtain a **contact-importance field**:
which contacts actually carried the load. A PointNet++ model conditioned on the task wrenches and on the
demonstrator's hand (**M + hand**) learns this field. A selection step then anchors one jaw on the most important
reachable contact and keeps the grasp that resists the task wrenches with the smallest grip force.

![PALM pipeline](assets/pipeline_overview.png)

## Results (objects unseen in training, three Robotiq grippers)

| | Isaac Sim replay, GT input (150 scenes) | Full pipeline from the simulated 4× D435 rig (51 scenes) | Analytic check (6,037 items) |
|---|---|---|---|
| | Hold / Task | Hold / Task | success per gripper |
| **M + hand (ours)** | **0.51 / 0.48** | **0.50 / 0.48** | **0.88–0.91** |
| OpenAD + wrist prior | 0.34 / 0.15 | 0.44 / 0.20 | – |
| 3D AffordanceNet + wrist prior | 0.37 / 0.17 | 0.40 / 0.15 | – |
| OpenAD | 0.29 / 0.10 | – | 0.44–0.79 |
| 3D AffordanceNet | 0.37 / 0.11 | – | 0.51–0.82 |

- **Hold**: the gripper closes, follows the whole demonstrated wrist motion, and the object slips at most 20 mm / 15°.
- **Task**: Hold, and the jaws touch within 20 mm of where the human hand touched.
- **Analytic**: a grasp is found that resists every task wrench of the demonstration (friction-cone model).

Our jaws land 3.5 mm from the human contact, against 22–32 mm for the baselines.

## Repository layout

A file-by-file description (in Vietnamese) is in [FILES.md](FILES.md).

| Path | Content |
|---|---|
| `palm/sim/` | Stage 1: simulated 4× D435 rig (Isaac Sim), D435 noise model, target identification, MANO hand fit, model-free 6-DoF tracking, evaluation |
| `palm/contact/` | Stage 2: per-frame hand–object contact on the perceived cloud |
| `palm/grasp/` | Stage 3: task wrench + GWS importance (D), M + hand (training / prediction), GWS-anchored jaw selection, analytic and Isaac evaluation |
| `tws/` | Shared library: data export, items, contact model, gripper bridge, Isaac replay, published-baseline adapters |
| `contactsim/`, `run_contacts.py`, `one_hand.py`, `export_tws.py` | Ground-truth contacts from TACO / ARCTIC / HOT3D (MuJoCo) and one-hand episode selection |
| `rig/` | Real eight-camera Raspberry Pi rig: live view, ChArUco / AprilTag-cube calibration, synchronization, 3-D hands |
| `checkpoints/` | M + hand, one model per fold (5 folds, split by object) |
| `data/` | Five TACO test episodes in the data layout expected by the code |
| `examples/` | `check_taco_samples.py` + reference outputs |
| `results/stage1_d435/` | Final evaluation tables of stage 1 on the simulated 4× D435 rig |
| `docs/` | Method notes of stages 1–3, the stage-1 validation log, and the verified result numbers (Vietnamese) |

## Quick check (CPU, about one minute)

```bash
pip install -r requirements.txt
python examples/check_taco_samples.py
```

The check runs three steps on five TACO test episodes:
- the D + GWS importance, which reproduces the shipped labels exactly;
- M + hand with the checkpoint of the fold that never saw the object (same input points; CPU vs GPU differs by < 0.01);
- C1 jaw selection with the analytic check for 2F-85, Hand-E and 2F-140, which reproduces the reference rows exactly.

## Data layout and environment variables

| Variable | Default | Meaning |
|---|---|---|
| `PALM_DATA` | `<repo>/data` | processed data: `tws/` (episodes, items, meshes), `palm_grasp/` (importance labels, caches, outputs), `palm_sim/` (rig clips) |
| `PALM_RUNS` | `<repo>/checkpoints` | M + hand runs (training writes here; prediction reads here) |
| `PALM_DATASETS` | `~/taskgrasp_ws` | raw TACO / ARCTIC / HOT3D (`<root>/datasets/...`) for data preparation |

Five folds are split **by object** within each dataset (`data/tws/inputs_1tay/splits_1tay.json`). The model of fold *f*
is trained on the other folds, with about 10% of their objects for validation, and evaluated on fold *f*.

## Full pipeline (main commands)

```bash
# 0. data preparation from the raw datasets (MuJoCo contacts, one-hand episodes, export, items)
python run_contacts.py --dataset taco --workers 10          # also arctic, hot3d
python one_hand.py --workers 10
python export_tws.py --datasets taco arctic hot3d --workers 10
python -m tws.build --workers 16
python -m tws.one_hand_v2 --workers 14
python -m tws.inputs --workers 12

# 1. contact importance from the demonstrations (D + GWS) = labels of M + hand
python -m palm.grasp.run_importance --name gt_t0
python -m palm.grasp.motion_cache --imp gt_t0
python -m palm.grasp.hand_cache --imp gt_t0
python -m palm.grasp.rig_vis                                 # rig-style views for perception augmentation

# 2. M + hand (one model per fold)
python -m palm.grasp.train_m train --fold 0 --seed 0 --ladder A3 --imp gt_t0 --hand --hand-aug 2 --perc-aug 1 \
    --name mh_A3f_l2r10_f0_s0
python -m palm.grasp.train_m predict --run mh_A3f_l2r10_f0_s0 --part test

# 3. jaw selection + analytic check, then Isaac Sim replay
python -m palm.grasp.eval_analytic --fold 0 --part test --name TEST_f0_mh --pred checkpoints/mh_A3f_l2r10_f0_s0
python -m palm.grasp.replay_scenes select --fold 0 --part test --out <scene dir>
python -m palm.grasp.replay_scenes export --fold 0 --part test --out <scene dir>
python -m palm.grasp.replay_poses --sim <scene dir> --part test --fold 0 --tag mh --pred checkpoints/mh_A3f_l2r10_f0_s0 --no-gt
<isaac python> tws/sim_replay.py ...                         # see the module docstring
python -m palm.grasp.report isaac <trials.csv> --ref gwsC1w_mh
```

The perception path (stage 1 → stage 2 → M + hand on perceived inputs) is in `palm/sim/`, `palm/contact/run_contact.py`,
`palm/grasp/perc_source.py`, `perc_m.py` and `perc_poses.py`. It needs Isaac Sim 6.0.1, FoundationPose, WiLoR, SAM 2
and Grounding DINO (see `requirements.txt`). Each module documents its own command line.

## Stage 1 on the simulated 4× D435 rig (evaluation)

Stage 1 (two-hand pose, target-object identification, model-free 6-DoF object pose) was validated in Isaac Sim 6.0.1
before moving to the real rig:
- 145 HOT3D / ARCTIC clips placed on a fixed rig table; 4 D435 cameras at the calibrated poses of the real rig
  (cam1/3/5/7); D435 depth-noise model (`palm/sim/d435.py`); 3 static distractor objects per scene;
- pass A renders the object only, pass B adds textured MANO hands;
- split dev 40 / test 105. Settings were tuned on dev only; the test set was run once.

| Criterion (pass B) | Threshold | Test (105 clips) | Dev (40 clips) |
|---|---|---|---|
| Hand MPJPE, median / p95 | ≤ 12 / 25 mm | **5.21 / 15.99 mm** (met) | 5.63 / 16.36 mm |
| Target identification | ≥ 95 % | **96.2 %** [92.4, 99.0] (met) | 92.5 % |
| Object pose: moving frames with ADD(-S)-rel > 20 mm, correctly identified clips | ≤ 5 % | **6.7 %** (not met) | 4.8 % |
| Dev and test agree | within the 95 % CI | met | |

Object pose is measured relative to the object's initial pose. On the test set with predicted masks the median error
is 1.78 mm, 90.6 % of the moving frames are within 10 mm and 0.1 % are lost. Ground-truth masks give 5.3 % frames
above 20 mm, so the remaining tail comes from the tracker, mostly on near-symmetric objects.

Evaluation tools (`palm/sim/`; `<palm_sim>` is the data folder of the renders and runs):

```bash
python -m palm.sim.qa_render --data <palm_sim> --pass B_rig2 --frames 0,15,29               # render geometry check
python -m palm.sim.fit_mano  --data <palm_sim> --pass B_rig2 --name rig2_v1 --stage eval     # hands vs ground truth
python -m palm.sim.agg_tid   --data <palm_sim> --runs B_rig2_m3 --clips clips_rig2_d3.json    # identification
python -m palm.sim.agg_rel   --data <palm_sim> --runs B_rig2_recon_pred_s2,B_rig2_recon_gtm \
    --clips clips_rig2_d3.json --target_id target_id/B_rig2_m3/summary.partial.jsonl         # object pose
```

`results/stage1_d435/` holds the final summary tables: the clip list with the dev/test split, identification, object
pose per pass and mask source, the hand summary, and the contact numbers used as a reference for stage 2. Running
`agg_tid` and `agg_rel` of this repository on the original runs reproduces these files exactly. The full write-up is in
`docs/03_tong_ket_giai_doan_1.md` (summary), `docs/02_kiem_chung_sim_6dof.md` (all experiments) and
`docs/01_nhan_thuc_6dof.md` (initial plan), in Vietnamese.

## Real eight-camera rig

`rig/` contains the tools of the real capture rig:
- 4 Raspberry Pi 5 boards, each with 2 Camera Module v2 (IMX219), streaming 1280×960 at 30 fps over ROS 2;
- ChArUco intrinsics and AprilTag-cube extrinsics (`rig/calibration/cameras.yaml` is the calibration used to place the
  simulated cameras);
- frame synchronization check and live 3-D hands with MediaPipe on the GPU.

Run `pixi run pi-cams` in `rig/` (Windows, ROS 2 Jazzy via RoboStack).

## Data, models and attribution

- **Sample data:** `data/` holds derived data of five TACO episodes (TACO, Liu et al. 2024, CC BY 4.0).
- **Checkpoints:** trained on labels derived from TACO, HOT3D and ARCTIC. Use them for research only, under the
  licenses of those datasets.
- **Not included:** the MANO hand model and the raw datasets. Obtain them from their official sources.
- **Baselines:** their original repositories are not included. `tws/ext_*.py` only adapts their outputs to the common
  gripper model.
