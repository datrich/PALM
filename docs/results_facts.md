# Verified facts for the final report (thesis v5) and slides — collected 2026-12-03


## Pipeline (PALM)
Stage 1 perception (sim rig 4x D435) -> Stage 2 per-frame hand-object contact -> Stage 3:
TWS from object motion + GWS of human contacts -> contact importance (D) / learned (M + hand) -> GWS-anchored jaw selection
-> Isaac replay (gripper follows the demonstrated wrist motion).

## Data
- One-hand episodes: 9,353 (TACO, HOT3D, ARCTIC); 5 folds split by OBJECT; test folds 0-2 = 6,037 items (121 objects).
- Isaac test scenes (GT input): 150 (50 per fold 0/1/2), mix HOT3D / TACO / ARCTIC; x3 grippers = 450 pairs.
- Perception test scenes: 51 (all HOT3D, 22 objects), from 105 perception test clips (73 with a carry phase).

## Stage 1 (docs/03)
- Sim rig: 4 Intel RealSense D435 at the positions of cams 1/3/5/7 of the real Pi rig; 640x480, 30 fps, fx=fy~615 px.
  Table 100x60 cm at the centre of the 4 cameras. HOT3D/ARCTIC scenes rotated (30 deg steps)/shifted (5 cm grid) to fit.
  3 HOT3D distractors per scene (75/145 with a same-category distractor). Isaac Sim 6.0.1 RTX; MANO hand with DART
  skin textures + forearm; randomized lighting (seeded). Clean depth + D435 noise model: sigma_z = z^2 s/(f_d B),
  s=0.08, B=50 mm, f_d~430 px (3.19 mm measured at 0.93 m vs 3.17 theory), edge dropout, oblique dropout, random holes,
  1 mm quantization. Render QA: back-projected depth 0.25-0.30 mm from GT mesh, 145/145 clips.
- Clips: 145 placed (HOT3D 143, ARCTIC 2), 33 objects, 17,080 frames; dev 40 / test 105 (run once).
- Block A hands: YOLO + WiLoR per camera -> multi-view fusion (wrist clustering, left/right vote, re-run with right side,
  project to missed cams, triangulation, "ghost hand" free-space check free_gate 0.5) -> MANO RGB-D fit per sequence
  (300 iters; first 100 2D only; E2d + Epc point-to-plane + prior + Eacc). Test MPJPE median 5.21 / p95 15.99 mm, wrist 3.6 mm.
  (mv only: 8.8/25.5 mm.) 99.8% frames with output.
- Block B target object: Grounding DINO("name.") -> SAM 2 masks -> 3D hypotheses (back-projection, multi-view grouping)
  -> remove hand candidates (>50% points within 1 cm of predicted hand/forearm) -> choose touched hypothesis
  (joint within 2.5 cm for >=3 consecutive frames, earliest touched with text score >= 0.3) -> single-object depth filter
  (cluster at 1.5 cm, keep most-seen cluster) -> SAM 2 video propagation, all 4 cams. Test identification 96.2% [92.4, 99.0].
  Name only: 65.7%; +touch: 82.6%; +3D hand removal +3 frames: 90.0%.
- Block C 6-DoF, model-free: mesh from first 5 static frames (masked coloured points of 4 cams, cluster filter, Poisson
  depth 8, <=30k faces) -> FoundationPose multi-view registration (5 hypotheses per cam, scored on all cams) -> per-frame
  tracking (constant velocity prediction, mask/depth centring, 2 refine iters batched over 4 cams, fuse) -> silhouette
  health check (re-register if <0.65 for 3 frames; extra refine if <0.8) -> guards (15 cm jump, 1.5 m from rig).
  Output dT(t)=T(t)T(0)^-1. Test (correct object, moving frames): ADD(-S)-rel median 1.78 mm, 90.6% <=10 mm,
  6.7% > 20 mm, 0.1% lost; with GT masks 1.68 mm / 5.3% (predicted masks ~ GT masks).

## Stage 2 (docs/04) per-frame contact
- Surface: accumulated point cloud of first static frames, per-camera normals (oriented to camera), voxel 1.5 mm split by
  normal direction. Hand regions: 5 fingers + palm from MANO skinning weights.
- Signed distance from each hand vertex to the object surface (nearest point with opposing normal; sign from 12-NN normals),
  contact weight w=1 if d<=tau (4 mm), else exp(-((d-tau)/tau_g)^2); per region Gaussian: p=max w, centre = weighted
  centroid projected to the surface, sigma = sqrt(spread^2 + (a/2)^2), a = sqrt(R * penetration) (Hertz-like), clamped
  [3,10] mm (palm 20 mm). Heat by geodesic spread (Dijkstra, edges <= 4 mm and normals < 60 deg); H = 1 - prod(1 - h_k).
  Temporal median smoothing in the object frame (v2). Platt calibration on dev.
- Test (105 clips): F1 88.5% (P 93.3 / R 84.3), centre error median 6.19 mm, 71.2% <= 10 mm, ECE 0.087 (dev Platt).

## Stage 3 physics (docs/05 §3, §12)
- Frames: object frame / G frame (z up, origin at COM at t0). Up axis from metadata (HOT3D Aria z-up, Quest y-up).
- Mass properties: uniform density on a closed mesh, polyhedral integration (Mirtich 1996); perception: convex hull of the
  accumulated cloud (uniform density). Unit mass; torques divided by characteristic length L.
- Task wrench per frame: w(t) = [a_c(t) - g ; (I alpha + omega x I omega)/L] in the object frame; pose smoothed with
  Savitzky-Golay (window 11, order 3); point acceleration a_p = a_c + alpha x r + omega x (omega x r).
- Friction cones: mu = 0.5, 8 edges; G(t) maps edge weights lambda >= 0 to wrench.
- Force distribution: lambda* = argmin_{lambda>=0} ||G lambda - w||^2 + eps ||W^-1 lambda||^2 (W = contact confidence);
  solved through the 6-D dual (r = w - G lambda) with semi-smooth Newton + Armijo (~0.7-1 ms per frame, 16 contacts,
  640 vars). Feasibility checked with unregularized NNLS (residual <= 0.1%).
- Share s_j(t) = f_n,j / sum_k f_n,k. Clusters per hand region in the object frame, radius 10 mm, present in >= 3 frames.
- Importance I_k = SECOND-largest share over holding frames (robust to one-frame spikes); infeasible frames give no share.
  Perception variant p1: q75 aggregation + 'fallback' when frames infeasible.
- Essential flag: leave-one-out with the true minimum force (min-max LP, ~4-5 ms per frame) on <= 8 frames where the
  cluster carries most; essential if removing it makes a frame infeasible or raises the needed force > 50%.
- Pruning: I < 0.05 and not essential. sigma_k = 3 + 12 (1 - I_k) mm (sigma_min 3, sigma_max 15, gamma 1).
- Heat: H(x) = max_k I_k exp(-||x - mu_k||^2 / 2 sigma_k^2) with a normal gate.
- Selftest 23/23 (21 synthetic + 3 real episodes). D-GT on 9,353 episodes in ~10-15 min on 12 cores (the CPU server).
- Most important cluster by region (150 episodes): thumb 59, index 44, middle 28, ring 7, little 9, palm 3.

## Stage 3 model M + hand (main)
- Backbone: PointNet++ (4 SA levels, 512/256/64/16 centres) + FP decoder; global condition = DeepSets TWS encoder
  (64 wrench samples + gravity direction) injected by FiLM in every FP layer; head -> 3 channels
  (thumb / other fingers / palm importance heat).
- Per-point input: normals (estimated, kNN 16), height above support, impact region channel, 3-D flow features
  (mean_t a_p/g (3) + max_t |a_p|/g (1) over holding frames), 4 hand channels (contact fraction per group thumb / other / palm
  with surface Gaussian + normal gate; exp(-median_t min_j |q - J_tj| / 2 cm) to 21 hand joints).
- Point cloud: 2048 points from 2-3 virtual views of the object (ladder A3, D435-like noise, est. normals), origin = COM estimate.
- Labels: D-GT importance heat per group (label3), normalized to the episode's strongest centre (peak 1).
- Loss: 10 x focal BCE (gamma 2) + soft Dice + GWS terms (coverage: Li-Sastry lambda* of each observed task wrench in the
  predicted GWS vs the label GWS, 64 random directions; shape: match of GWS support functions), weights 0.5 / 0.5.
- Training: 20,000 steps, batch 16, AdamW lr 1e-3, wd 1e-4, warmup 500, EMA 0.999, bf16, grad clip 1.0; ~4.4 it/s,
  1.3 GB GPU; best checkpoint by val F1@0.2 (fold 1: 0.538; seed 1: 0.532). 5 folds trained.
- Augmentation: stage-2 contact error model (recall/false alarms/centre offsets per finger measured on 40 dev clips),
  strength lambda = 2; rig-style views (4 fixed rig cams, f 615, 15-45 frame window, omega/alpha noise 0.38 x median),
  probability 1.0 (config "r10").
- Inference: heat -> centres by local maxima (thr 0.1, r 15 mm), sigma from heat spread -> same format as D.
- Perception inputs (perc_m): accumulated rig cloud (2048 pts), hull COM, motion from FoundationPose 'fused',
  hand joints (16 MANO-regressed + 5 fingertips from predicted MANO) and stage-2 contacts (p >= 0.5).

## Jaw selection (palm/grasp/select.py)
- Grippers: Robotiq 2F-85 (stroke 85 mm), Hand-E (50 mm), 2F-140 (140 mm); pad / finger / body models (thesis Table 3).
- Anchor = most important REACHABLE centre (up to 6 tried). (1st version anchored top-3 only: 24-27% no pose because 78% of
  those top centres face down - supporting fingers under the object.)
- Candidates G0 per anchor: closing axis around -n (tilt 0/10/20 deg x 8 azimuths, inside the friction cone),
  12 approach directions, 3 depth offsets; kinematic close on the cloud (tws.gripper_bridge.close: object within stroke,
  no point inside the body, table clearance 2 mm, pad recess 5 mm). Second jaw = where closing stops.
- Overlap O(g) = sum_k I_k max_{q in Qg} exp(-||q - mu_k||^2/2 sigma_k^2) / sum_k I_k, coverage constraint on the anchor.
- Wrist prior: approach within 30 deg (then 60 deg) of the demonstrator's wrist direction at lift.
- C0: argmax O. C1 (main): among O >= 0.95 max O, max TWS feasibility, then min N* (grip force needed, LP over
  pad friction cones, per-jaw normal-force limit). Fallback: closing lines in the heat region, then whole object.
- Perception-only fix (chosen on dev): MLS 6 mm surface/normals for selection + static TWS [0,0,g,0,0,0] if no lift frames.

## Evaluation protocol (Isaac)
- Isaac Sim 6.0.1, PhysX CPU, TGS, 240 Hz; official Robotiq assets; pads calibrated (2F-85 22x38 mm, Hand-E 20x18,
  2F-140 22x65); grip force 20 mg via calibrated maxForce; object 0.5 kg, convex decomposition (CoACD) of the GT mesh,
  mu 0.5; gripper on a kinematic base, approach, close, then follow W(t) W(t_g)^-1 T_g (demonstrated wrist).
- Hold = object within 20 mm / 15 deg of its pose relative to the gripper during the whole carry. Task = Hold and D_h <= 20 mm
  (D_h = mean distance from gripper pad contacts to the human contact region). CI 95% bootstrap over scenes.
- Analytic: success = pose found and TWS feasible (>= 0.999 of 16 extreme samples); CI over objects.

## RESULTS (all test, each config run once)
H1 GT input, 150 scenes x 3 grippers:
- M + hand C1: Hold .509, Task .484, D_h 3.5 mm; C0 .501/.483.
- D + GWS (D-GT) C0: .481/.450 (3.0 mm). M+hand C1 - D-GT C0: +2.9/+3.6 (n.s.).
- External: OpenAD + wrist .336/.150 (+17.1*/+33.3*); 3D AffordanceNet + wrist .372/.165 (+13.4*/+31.8*);
  OpenAD .294/.096 (+21.4*/+38.7*); 3D AffordanceNet .371/.112 (+13.5*/+37.2*).
- Fold 1 (50): M+hand C1 .436/.409; GCNGrasp (31) .355/.054 (+16.3*/+43.5*); ContactGen .369/.128 (+6.8/+28.4*);
  VRB + wrist (17) .255/.118 (+23.5*/+33.3*); 3D AffordanceNet our labels + wrist .430/.268 (0.0/+14.2*).
  Seed 1: .416/.389 (-2.0, n.s.).
- Per gripper Hold/Task M+hand C1: 2F-85 .53/.52, Hand-E .32/.31, 2F-140 .68/.62.
H2 perception, 51 scenes:
- M + hand C1 (fix): .503/.477, D_h 6.7 mm; C0 .516/.490. With GT hand+contacts on the same cloud: .529/.490 (H4 gap -2.6/-1.3).
- D-GT (GT inputs, same scenes) .536/.510; D-perc p1 .484/.431.
- External: OpenAD + wrist (same fix) .444/.196 (+5.9/+28.1*); 3D AffordanceNet + wrist (fix) .395/.151 (+10.5/+32.2*);
  without fix OpenAD .366/.137 (+13.7*/+34.0*), AffNet .418/.163 (+8.5/+31.4*).
H3 analytic test folds 0-2 (6,037 items, 121 objects), success: M+hand C1 2F-85 .899, Hand-E .876, 2F-140 .909;
  D_h median 3.6 / 3.2 / 4.0 mm; vs D-GT C0 +9.7* / +9.8* / +8.1*.
Published-metric extras (docs/05 §15.9): item 1 stages; item 4 affordance metrics; item 2 analytic quality:
  success(mu=0.5) M+hand C1 .899/.876/.909 vs AffNet-our-labels .767/.627/.773, AffNet .712/.510/.821, OpenAD .684/.442/.786;
  better at every mu 0.2-1.2 (+7 to +46 pts*); at mu 0.2 still .83/.78/.85. Force closure (eps>0, all items) .885/.855/.900
  vs OpenAD .682/.440/.784, AffNet .701/.504/.819, AffNet-ours .762/.623/.771. Pose found .933/.923/.939 vs .45-.83.
  Among found poses eps equal; q_TWS of OpenAD/AffNet slightly higher (-0.02..-0.07*) (they grasp anywhere, near COM).
  Validation: 79,276 poses re-derived, 36 mismatches (0.05%).
Item 1 (150): stages M+hand found .879 placed .804 gripped .663 lifted .632 held .509; region@20 .824 (OpenAD+w .268,
  AffNet+w .258); Task@10/20/30 .429/.484/.496 (OpenAD+w .085/.150/.197; AffNet+w .094/.165/.227); all diffs significant.
Item 4 (GT human contact, bin 0.5): M+hand AUC .983 aIoU .203 SIM .631 MAE .032 AP .598 MSE .008;
  OpenAD .537/.021/.173/.506/.041/.309; AffNet .540/.024/.176/.524/.053/.317; AffNet our labels .716/.037/.260/.058/.111/.018;
  VRB (761 TACO items) .526/.022/.154/.115/.046/.059. CAVEAT: M+hand sees the demo hand.
