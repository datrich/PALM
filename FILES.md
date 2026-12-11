# Cấu trúc repo và tác dụng từng file

Tài liệu này mô tả mọi file trong repo theo cây thư mục. Code chia theo các giai đoạn của PALM:
- giai đoạn 1: nhận thức trên rig 4×D435;
- giai đoạn 2: điểm chạm tay–vật từng khung;
- giai đoạn 3: TWS/GWS → độ quan trọng → M + hand → chọn má kẹp → đánh giá.

Mỗi module Python có docstring ghi cách chạy chi tiết (`python -m <module> --help`).

Ký hiệu thường gặp:
- **D**: độ quan trọng điểm chạm tính trực tiếp từ demo (task wrench chia qua nón ma sát của điểm chạm người).
- **M + hand**: mô hình học độ quan trọng từ point cloud, chuyển động và bàn tay người.
- **C1**: quy tắc chọn cú kẹp. Giữ cú kẹp có độ trùng ≥ 95 % mức tốt nhất, ưu tiên cú kẹp chịu được mọi task wrench, rồi chọn lực kẹp N\* nhỏ nhất.

```
.
├── README.md                    Giới thiệu, kết quả chính, cài đặt, kiểm tra nhanh, các lệnh của pipeline (tiếng Anh)
├── FILES.md                     Tài liệu này
├── requirements.txt             Thư viện cho phần lõi; thư viện tùy chọn ghi theo từng phần của pipeline
├── .gitignore                   Bỏ qua kết quả chạy, cache, file MANO và dataset gốc
├── assets/
│   └── pipeline_overview.png    Hình tổng quan pipeline dùng trong README
│
├── palm/                        Code chính của PALM
│   ├── __init__.py
│   ├── sim/                     GIAI ĐOẠN 1: rig 4×D435 mô phỏng và nhận thức
│   │   ├── __init__.py
│   │   ├── select_clips.py      Chọn các đoạn HOT3D/ARCTIC để dựng cảnh kiểm chứng
│   │   ├── export_clips.py      Xuất ground truth từng đoạn (pose vật, tay MANO) để render trong Isaac Sim
│   │   ├── rig_pi4.py           Đặt 4 camera D435 mô phỏng đúng vị trí đã calib của rig thật (cam1/3/5/7) → rig_pi4.json
│   │   ├── rig_select.py        Chọn đoạn và vị trí đặt cảnh lên bàn rig (bản tịnh tiến)
│   │   ├── rig_place.py         Đặt cảnh lên bàn rig bằng xoay quanh trục đứng + tịnh tiến (bản dùng cho tập cuối)
│   │   ├── support_geom.py      Mặt đỡ hữu hạn (bàn) của cảnh rig, tính từ ground truth
│   │   ├── place_distractors.py Đặt 3 vật gây nhiễu lên bàn trước khi render
│   │   ├── render_isaac.py      Render 4 camera RGB-D kiểu D435 trong Isaac Sim 6.0.1 (chạy bằng python của Isaac)
│   │   ├── d435.py              Mô hình nhiễu độ sâu RealSense D435 (σ_z = z²·s/(f·B), mất điểm ở mép và mặt nghiêng, lỗ, lượng tử), có seed
│   │   ├── target_id.py         Nhận diện vật đích: Grounding DINO + SAM 2, chọn vật tay chạm đầu tiên, lan mask qua clip
│   │   ├── mask3d.py            Lọc mask theo nguyên tắc "một vật đơn lẻ" bằng độ sâu nhiều camera
│   │   ├── pred_masks.py        Mask dự đoán của vật và tay (không dùng GT) cho bước bám pose
│   │   ├── fit_mano.py          Khớp MANO bằng RGB-D sau khi ghép WiLoR từ 4 camera; đánh giá so với GT tay
│   │   ├── hand_rt.py           Bám 21 khớp hai tay thời gian thực từ 4 camera (WiLoR)
│   │   ├── wilor_graph.py       Chạy WiLoR bằng CUDA graph để giảm chi phí khởi chạy
│   │   ├── eval_hand.py         Đánh giá ước lượng 21 khớp tay trên ảnh render (nhiều phương pháp)
│   │   ├── agg_hand.py          Tổng hợp chỉ số tay (MPJPE trung vị, p95, cổ tay, tỉ lệ có kết quả)
│   │   ├── eval_objpose.py      Bám pose 6-DoF vật bằng FoundationPose (dựng lưới Poisson không cần CAD) và đánh giá
│   │   ├── fp_multi.py          FoundationPose đa camera theo lô (một lần render + refine cho cả 4 camera)
│   │   ├── fp_env.py            Đường dẫn dữ liệu / repo ngoài (FoundationPose, WiLoR) dùng chung Linux và Windows
│   │   ├── eval_contact.py      Độ chính xác quan hệ tay–vật lúc chạm từ kết quả giai đoạn 1
│   │   ├── qa_render.py         Kiểm tra hình học ảnh render: chiếu ngược độ sâu trong mask vật tới lưới GT (< 1 mm khi đúng)
│   │   ├── agg_tid.py           Tổng hợp nhận diện vật đích (đúng, GT có trong giả thuyết, nhầm vật nhiễu), KTC bootstrap theo đoạn
│   │   ├── agg_rel.py           Chấm pose vật so với vị trí ban đầu: ADD(-S)-rel, tâm, góc; khung đang di chuyển; dev / test
│   │   ├── agg_objpose.py       Tổng hợp pose vật tuyệt đối theo mục tiêu G1 / G2 (so cặp lượt B với lượt A)
│   │   ├── rescore_objpose.py   Chấm lại pose vật với phép đo đối xứng hình học đầy đủ hơn, không chạy lại bám pose
│   │   ├── compare_runs.py      So cặp hai lượt đánh giá pose vật trên cùng các khung (dùng để chọn cấu hình)
│   │   ├── coverage.py          Độ phủ bề mặt vật của 4 camera (theo hình học và theo point cloud D435)
│   │   ├── check_filter_depth.py  Kiểm lọc độ sâu theo lô của fp_multi trùng với bản gốc của FoundationPose
│   │   ├── hot3d_scene_objs.py  Pose mọi vật HOT3D trong chuỗi, dùng để ước lượng mặt bàn thật khi đặt cảnh
│   │   └── win/                 Chạy FoundationPose / WiLoR native trên Windows
│   │       ├── mycpp.py         Thay module C++ mycpp của FoundationPose (gom cụm pose) bằng Python
│   │       ├── patch_fp_win.py  Vá bản sao FoundationPose để chạy trên Windows
│   │       └── patch_wilor_graph.py  Vá bản sao WiLoR để bắt được CUDA graph
│   │
│   ├── contact/                 GIAI ĐOẠN 2: điểm chạm tay–vật từng khung
│   │   ├── __init__.py
│   │   ├── geom.py              Hình học chung: pháp tuyến, bề mặt mẫu, đồ thị trắc địa, heat Gaussian theo khoảng cách trắc địa
│   │   ├── ops.py               Toán tử vùng chạm: lưới tay MANO + bề mặt vật → mỗi vùng tay (5 ngón, lòng bàn tay) một Gaussian
│   │   ├── run_contact.py       Chạy giai đoạn 2 cho các clip rig (GT và dự đoán), hiệu chỉnh xác suất (Platt)
│   │   ├── agg_contact.py       Tổng hợp chỉ số giai đoạn 2: precision / recall / F1, sai số tâm, ECE
│   │   ├── selftest.py          Tự kiểm toán tử vùng chạm trên ca tổng hợp (không cần dữ liệu)
│   │   └── viewer.py            Viewer viser: vùng chạm GT và dự đoán theo từng khung
│   │
│   └── grasp/                   GIAI ĐOẠN 3: độ quan trọng (TWS/GWS), M + hand, chọn má kẹp, đánh giá
│       ├── __init__.py
│       ├── physics.py           LÕI PHƯƠNG PHÁP: task wrench → chia tải qua nón ma sát (NNLS, Newton bán trơn) → tỉ lệ tải,
│       │                        độ quan trọng I_k (tải lớn thứ hai), kiểm tra thiết yếu (leave-one-out min-max LP), dung sai σ_k
│       ├── gt_source.py         Nguồn GT cho D: khung đang cầm, task wrench từng khung, điểm chạm chắc của tay, bề mặt vật
│       ├── run_importance.py    Chạy D + GWS trên các đoạn một tay → trường độ quan trọng (nhãn của M + hand)
│       ├── selftest.py          Kiểm thử tổng hợp cho physics.py
│       ├── motion_cache.py      Bộ đệm chuyển động (a_c − g, ω, α) trong các khung đang cầm, cho đặc trưng luồng 3D
│       ├── hand_cache.py        Bộ đệm bàn tay (điểm chạm theo vùng tay + 21 khớp) cho các kênh tay của M + hand
│       ├── hand_err.py          Thống kê lỗi giai đoạn 1–2 trên clip dev để mô phỏng lỗi nhận thức khi huấn luyện
│       ├── rig_vis.py           Tăng cường kiểu rig: mặt nạ điểm nhìn thấy từ 4 camera cố định của rig
│       ├── m_data.py            Bộ dữ liệu của M + hand: nhãn 3 kênh, kênh luồng 3D, 4 kênh tay, tăng cường nhận thức
│       ├── train_m.py           Huấn luyện / dự đoán M + hand (PointNet++ + FiLM từ tập task wrench, loss focal + Dice + GWS)
│       ├── select.py            Chọn má kẹp: neo tại tâm quan trọng với tới được → ứng viên động học → độ trùng → C0 / C1
│       ├── eval_analytic.py     Kiểm tra giải tích: chọn cú kẹp từ trường quan trọng (D hoặc M) và kiểm khả thi với mọi task wrench
│       ├── eval_quality.py      Chất lượng cú kẹp theo metric đã công bố: ε Ferrari–Canny, hệ số TWS Li–Sastry, quét hệ số ma sát
│       ├── quality_pack.py      Đóng gói item test để chạy eval_quality trên máy khác (chỉ cần numpy / scipy)
│       ├── report_quality.py    Báo cáo eval_quality (CI bootstrap theo vật)
│       ├── eval_aff_metrics.py  Metric bản đồ affordance của IAGNet / 3D AffordanceNet (AUC, aIoU, SIM, MAE, AP, MSE)
│       ├── replay_scenes.py     Chọn và xuất cảnh phát lại Isaac từ các đoạn test / val
│       ├── replay_poses.py      Tư thế kẹp cho cảnh Isaac (C0 / C1, prior cổ tay) từ D hoặc dự đoán M
│       ├── perc_source.py       Đường nhận thức: D trên đầu ra giai đoạn 1 + 2 (không dùng GT)
│       ├── perc_m.py            Đường nhận thức: M + hand trên point cloud, chuyển động và tay nhận thức (mô hình của fold chứa vật)
│       ├── perc_poses.py        Đường nhận thức: tư thế kẹp cho cảnh Isaac (bề mặt MLS, TWS tĩnh khi không có khung nhấc)
│       ├── perc_base.py         Baseline affordance trên cùng đầu vào nhận thức
│       ├── report.py            Tổng hợp kết quả giải tích và Isaac (Hold, Task, D_h; CI bootstrap, hiệu ghép cặp)
│       ├── report_stages.py     Tách tầng (có tư thế → đặt → kẹp → nhấc → giữ) và độ đúng vùng theo ngưỡng D_h
│       └── viewer.py            Viewer viser: trường độ quan trọng của D trên từng đoạn
│
├── tws/                         Thư viện dùng chung: dữ liệu, task wrench, mô hình, cầu nối gripper, mô phỏng, baseline
│   ├── __init__.py
│   ├── wrench.py                Task wrench (TWS) từ chuyển động vật, grasp wrench space (GWS) từ điểm chạm tay
│   ├── build.py                 TWS / GWS từng khung cho mỗi (chuỗi, vật); khai báo thư mục dữ liệu ($PALM_DATA)
│   ├── one_hand_v2.py           Phát hiện các khoảng một tay cầm vật (tay kia không tương tác)
│   ├── inputs.py                Tạo item cho mô hình: điểm nhìn thấy từ camera ảo kiểu D435, TWS trong hệ G, nhãn chạm
│   ├── contact_data.py          Chia 5 fold theo vật, bộ dữ liệu, tăng cường, đặc trưng từng điểm
│   ├── contact_model.py         Mô hình PointNet++ (PyTorch thuần) + FiLM; khung chung cho M1/M2 và baseline học lại
│   ├── train_contact.py         Vòng huấn luyện / đánh giá có checkpoint (dùng chung cho M + hand)
│   ├── contact_metrics.py       Độ đo trường chạm trên từng đoạn
│   ├── contact_physics.py       Độ đo vật lý: điểm chạm có tạo được task wrench không
│   ├── gripper_bridge.py        Mô hình động học 3 gripper Robotiq (2F-85, Hand-E, 2F-140): khép kẹp trên point cloud,
│   │                            lực kẹp cần thiết N\* (LP trên nón ma sát của má kẹp)
│   ├── sim_export.py            Xuất cảnh Isaac (khối lồi CoACD, khối lượng, TWS cực trị, tư thế kẹp)
│   ├── sim_isaac.py             Mô phỏng vật lý cú kẹp trong Isaac Sim (PhysX)
│   ├── replay_select.py         Chọn cảnh cho đánh giá gripper bám theo demo
│   ├── sim_replay.py            Đánh giá trong Isaac: gripper kẹp rồi đi theo chuyển động cổ tay người (Hold / Task)
│   ├── sim_report.py            Báo cáo các lần thử trong Isaac
│   ├── replay_video.py          Dựng video từ log Isaac (không chạy lại vật lý)
│   ├── export_items.py          Xuất item test thành npz thuần numpy cho baseline chạy trong môi trường riêng
│   ├── ext_common.py            Phần chung của baseline ngoài: đọc item, nối vào cùng mô hình gripper
│   ├── ext_affordance.py        Baseline OpenAD, 3D AffordanceNet, VRB: bản đồ affordance → vùng dẫn đường cho gripper
│   ├── ext_contactgen.py        Baseline ContactGen (checkpoint gốc)
│   ├── ext_gcngrasp.py          Baseline GCNGrasp (trọng số gốc, đồ thị tri thức TaskGrasp)
│   ├── ext_gcngrasp_map.json    Ánh xạ tên vật của ta sang lớp vật của GCNGrasp
│   ├── vrb_prep.py              Chuẩn bị ảnh RGB và phép chiếu cho baseline VRB (chỉ TACO có video egocentric)
│   ├── baseline_affnet.py       3D AffordanceNet học trên nhãn của ta, chạy trong cùng khung huấn luyện
│   └── aff/
│       ├── convert_affnet.py    Chuyển dữ liệu gốc của 3D AffordanceNet sang npz gọn (mở pkl có giới hạn, an toàn)
│       └── train_affnet.py      Huấn luyện lại 3D AffordanceNet (DGCNN) theo đúng thiết lập gốc
│
├── contactsim/                  Điểm chạm GT từ dataset (MuJoCo), dùng để tạo dữ liệu huấn luyện
│   ├── __init__.py
│   ├── datasets.py              Đọc GT của TACO / ARCTIC / HOT3D về một dạng chung (pose vật + 2 tay MANO); thư mục $PALM_DATASETS
│   ├── hands.py                 Tay MANO → lưới từng khung + khâu cứng cho mô phỏng
│   ├── assets.py                Tài sản của mesh vật: lưới hiển thị, khối lồi CoACD, mẫu bề mặt có pháp tuyến
│   ├── sim.py                   Cảnh MuJoCo và phát lại kinematic (tay, vật bám GT; chỉ tính va chạm)
│   ├── splats.py                Điểm chạm MuJoCo → Gaussian trên bề mặt vật
│   ├── pcd.py                   Point cloud GT của vật + nhãn chạm từng điểm + khung xương / hướng cổ tay
│   └── robot.py                 Chuyển động TACO đã retarget sang tay robot (dữ liệu V2D), dùng trong contactsim
├── run_contacts.py              Chạy contactsim cho một dataset: tài sản vật → MuJoCo → Gaussian chạm → lưu
├── one_hand.py                  Lọc các vật được cầm bằng một tay từ điểm chạm hình học (bản đầu)
├── export_tws.py                Xuất dữ liệu rút gọn (pose vật, điểm chạm, point cloud, khung xương, hướng lên) cho tws/
├── viewer_ui.py                 Giao diện chung (màu, chú giải) cho các viewer viser
│
├── rig/                         RIG THẬT 8 CAMERA RASPBERRY PI (đang triển khai)
│   ├── pixi.toml                Môi trường ROS 2 Jazzy (RoboStack) + MediaPipe + ONNX Runtime GPU; tác vụ `pixi run pi-cams`
│   ├── config/
│   │   └── pi_cams.yaml         Cấu hình chung của 8 camera (phơi sáng, gain, cân bằng trắng, 30 fps), bảng ChArUco, khối cube
│   ├── calibration/
│   │   └── cameras.yaml         Kết quả calib ngoại của rig (8 camera, hệ cube AprilTag); dùng để đặt camera mô phỏng
│   └── tools/
│       ├── pi_cams.py           Cửa sổ xem lưới 4×2 của 8 camera qua ROS 2; bật / tắt camera trên các Pi; điểm vào cho calib, cube, tay 3D
│       ├── pi_calib.py          Calib nội từng camera bằng bảng ChArUco
│       ├── pi_cube.py           Đo khối cube AprilTag trên 8 camera
│       ├── pi_extrinsics.py     Calib ngoại 8 camera từ cube AprilTag (bundle adjustment) → cameras.yaml
│       ├── pi_hands.py          Khung xương tay 3D (khuỷu tay → đầu ngón) từ 8 camera, tam giác hóa có loại ngoại lai
│       ├── pi_hands_gpu.py      MediaPipe Hand + Pose trên GPU cho 8 camera cùng lúc (ONNX Runtime CUDA)
│       └── mp_to_onnx.py        Chuyển model MediaPipe sang ONNX để pi_hands chạy trên GPU
│
├── checkpoints/                 M + hand đã huấn luyện, mỗi fold một mô hình (5 fold chia theo vật)
│   └── mh_A3f_l2r10_f{0..4}_s0/
│       ├── ckpt_best.pt         Trọng số EMA tốt nhất theo F1 trên tập val (không phải tập test)
│       ├── config.json          Cấu hình huấn luyện (dữ liệu, số bước, trọng số loss, mã hash tập chia)
│       └── m_args.json          Tham số dòng lệnh của lần huấn luyện (kênh tay, tăng cường lỗi ×2, tăng cường kiểu rig)
│
├── data/                        Dữ liệu mẫu: 5 đoạn TACO trong tập test, theo đúng bố cục mà code đọc ($PALM_DATA)
│   ├── tws/
│   │   ├── data/
│   │   │   ├── meshes.npz       Điểm mẫu + pháp tuyến + khối lượng / quán tính của 10 mesh vật trong các đoạn mẫu
│   │   │   ├── one_hand_events.csv   Các khoảng một tay cầm vật của các chuỗi mẫu
│   │   │   └── taco/<chuỗi>.npz Dữ liệu xuất của 5 chuỗi TACO: pose vật, điểm chạm (splat), 21 khớp + cổ tay, camera
│   │   ├── inputs_1tay/
│   │   │   ├── episodes.csv     Danh sách 5 đoạn mẫu (vật, khung, nhiệm vụ)
│   │   │   ├── splits_1tay.json Bảng chia 5 fold theo vật (đầy đủ 198 vật) và danh sách val của từng fold
│   │   │   └── taco/<đoạn>.npz  Item của từng đoạn: tầm nhìn camera ảo, TWS trong hệ G, nhãn chạm theo điểm
│   │   ├── contact_runs_lab/m1_A3v3g05_f0_s2/config.json      Cấu hình lượt tham chiếu xác định item đánh giá của fold 0
│   │   └── contact_runs_3060/m1_A3v3g05_f{1..4}_s0/config.json  Như trên cho fold 1–4 (chỉ cấu hình, không có trọng số)
│   └── palm_grasp/
│       ├── imp_gt/gt_t0/taco/<đoạn>.npz   Độ quan trọng D + GWS (nhãn của M + hand; tham chiếu cho bước 1 của ví dụ)
│       ├── motion/taco/<đoạn>.npz         Bộ đệm chuyển động
│       ├── handc/taco/<đoạn>.npz          Bộ đệm bàn tay
│       └── hand_err_dev_v2.json           Thống kê lỗi giai đoạn 1–2 trên clip dev (dùng khi huấn luyện với tăng cường lỗi)
│
├── examples/
│   ├── check_taco_samples.py    Kiểm tra tái lập trên 5 đoạn TACO (CPU, khoảng 1 phút): D + GWS → M + hand → chọn má kẹp C1
│   ├── samples.json             Danh sách đoạn mẫu theo fold
│   └── reference/
│       ├── m_hand_pred_f{0,1,2}.npz     Dự đoán gốc của M + hand cho các đoạn mẫu (tên, hash điểm, heat 3 kênh)
│       └── analytic_f{0,1,2}.jsonl      Kết quả gốc của chọn má kẹp + kiểm tra giải tích (C0 / C1, 3 gripper)
│
├── results/
│   └── stage1_d435/             Bảng kết quả cuối của giai đoạn 1 với rig 4×D435 mô phỏng (01/12/2026)
│       ├── clips_rig2_d3.json   145 đoạn: chia dev / test, cách đặt cảnh lên bàn, vật nhiễu
│       ├── eval_obj/agg_maskfix_{A,B}_{dev,test,all}.json  Pose vật so với vị trí ban đầu, theo lượt và nguồn mask
│       ├── eval_obj/contact_all_*.json   Tham khảo cho giai đoạn 2: sai số và F1 tiếp xúc tay–vật
│       ├── eval_obj/sym_geo.json         Đối xứng hình học của từng lưới (dùng cho ADD-S)
│       ├── target_id/agg_maskfix_{all,dev}.json  Nhận diện vật đích
│       └── fit_mano/rig2_v1/summary.json         Tay: MPJPE, cổ tay, PVE theo đoạn và theo tập
│
└── docs/                        Ghi chép phương pháp và kết quả (tiếng Việt)
    ├── 01_nhan_thuc_6dof.md                Kế hoạch ban đầu của giai đoạn 1: chọn mô hình, mục tiêu G1–G5
    ├── 02_kiem_chung_sim_6dof.md           Nhật ký kiểm chứng trong sim với rig 4×D435: mọi lần chạy, bảng trung gian, quyết định
    ├── 03_tong_ket_giai_doan_1.md          Tổng kết giai đoạn 1: rig mô phỏng, nhận thức tay / vật / 6-DoF, kết quả
    ├── 03b_kien_thuc_va_code_giai_doan_1.md Kiến thức nền và bản đồ code của giai đoạn 1
    ├── 04_ke_hoach_giai_doan_2.md          Giai đoạn 2: thiết kế toán tử vùng chạm, thí nghiệm, kết quả test
    ├── 05_ke_hoach_giai_doan_3.md          Giai đoạn 3: vật lý TWS/GWS, D, M + hand, chọn má kẹp, toàn bộ quá trình phát triển và test
    └── results_facts.md                     Các con số kết quả đã kiểm chứng (tiếng Anh), dùng cho báo cáo
```

## Luồng dữ liệu tóm tắt

```
dataset gốc (TACO / ARCTIC / HOT3D)
   └─ run_contacts.py, one_hand.py, export_tws.py, tws/build.py, tws/one_hand_v2.py, tws/inputs.py   → data/tws/
         └─ palm/grasp/run_importance.py (D + GWS)            → data/palm_grasp/imp_gt/   (nhãn)
               ├─ motion_cache.py, hand_cache.py, rig_vis.py   → bộ đệm cho M + hand
               └─ train_m.py (M + hand)                         → checkpoints/
                     └─ eval_analytic.py / replay_poses.py → tws/sim_replay.py (Isaac) → report.py

rig 4×D435 mô phỏng (palm/sim) → nhận thức (target_id, fit_mano, eval_objpose)
   → đánh giá (qa_render, agg_tid, agg_rel, fit_mano --stage eval) → results/stage1_d435/
   → điểm chạm (palm/contact/run_contact.py) → perc_m.py / perc_source.py → perc_poses.py → Isaac
```

## Không có trong repo

- Dataset gốc TACO / HOT3D / ARCTIC và mô hình tay MANO: tải từ nguồn chính thức. MANO cần đăng ký.
- Repo của mô hình ngoài: FoundationPose, WiLoR, SAM 2, Grounding DINO, và mã của các baseline.
- Asset Robotiq cho Isaac Sim (https://github.com/robotiq/isaacsim_assets) và Isaac Sim 6.0.1.
- Các script điều phối chạy thí nghiệm (shell / batch), log, và dữ liệu trung gian lớn.
