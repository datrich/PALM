# Giai đoạn 1: kiến thức nền và code

Cập nhật 01/12/2026. File này đi kèm [03_tong_ket_giai_doan_1.md](03_tong_ket_giai_doan_1.md):
- File 03 trả lời *giai đoạn 1 làm gì và được kết quả gì*.
- File này trả lời *mỗi bước dựa trên kiến thức gì, và code nằm ở đâu, chạy ra sao*.

Mọi đường dẫn code ở đây đều nằm trong `task_grasp_data/palm/sim/`, trừ khi ghi khác. Hằng số được trích đúng giá trị trong code tại thời điểm đóng băng (01/12/2026).

**Mục lục**
- Phần A, kiến thức: A1 hình học camera · A2 cảm biến D435 · A3 render · A4 đặt cảnh lên bàn rig · A5 tay · A6 nhận diện vật đích · A7 pose vật model-free · A8 đánh giá và thống kê
- Phần B, code: B1 luồng dữ liệu · B2 bảng module · B3 môi trường chạy · B4 quy ước chung · B5 chuỗi chạy · B6 chạy lại và gỡ lỗi · B7 code không còn dùng · B8 cạm bẫy kỹ thuật

---

# Phần A. Kiến thức

## A1. Hình học camera và phép biến đổi cứng

### Mô hình camera lỗ kim (pinhole)

Một điểm X = (X, Y, Z) trong hệ camera được chiếu lên pixel (u, v):

```
u = fx · X / Z + cx          K = | fx  0  cx |
v = fy · Y / Z + cy              | 0  fy  cy |
                                 | 0   0   1 |
```

- **Chiếu ngược** (từ pixel và độ sâu z ra điểm 3D): X = (u − cx)·z/fx, Y = (v − cy)·z/fy, Z = z.
- Mọi bước "lấy point cloud từ mask" trong code đều dùng đúng công thức này: `mask3d.backproject`, `target_id.backproject`, `eval_objpose.recon_mesh`.
- Camera sim: 640×480, fx = fy ≈ 615 px, giống D435.

**Quy ước trục:** kiểu OpenCV (x sang phải, y xuống dưới, z nhìn tới trước). Pose camera lưu là `T_world_cam` (camera → thế giới) trong `render/<lượt>/<đoạn>/cams.json`; chiều ngược lại là `Tcw = inv(T_world_cam)`.

### Phép biến đổi cứng SE(3)

- T = [R t; 0 1], với R là ma trận quay 3×3 và t là vector dịch.
- Điểm biến đổi theo p' = R·p + t.
- Ghép hai phép: T_ac = T_ab · T_bc. Nghịch đảo: T⁻¹ = [Rᵀ −Rᵀt; 0 1].
- **Chuyển động so với ban đầu**, đại lượng chính của giai đoạn 1: ΔT(t) = T(t) · T(0)⁻¹. Ví dụ: vật dịch 20 cm sang phải và không xoay thì ΔT(t) có R = I, t = (0,2; 0; 0).
- **Sai số góc** giữa hai phép quay (góc geodesic): e_R = arccos((tr(R̂ᵀR) − 1)/2). Code: `eval_objpose.rot_err_deg`, `agg_rel.rot_deg`.

### Lấy trung bình nhiều phép quay

Mỗi camera cho một pose của vật; cần ghép thành một (`eval_objpose.fuse`):
- **Quay:** trung bình chordal. Đổi mỗi R thành quaternion q, lập M = Σ q·qᵀ, rồi lấy vector riêng ứng với trị riêng lớn nhất (`chordal_mean`). Chỉ lấy các camera lệch ≤ `GATE_DEG = 15°` so với camera "trung vị" (camera có tổng góc lệch tới các camera khác nhỏ nhất), để loại camera sai.
- **Dịch:** trung vị theo từng trục của các camera đó.
- Pose không hữu hạn (NaN) bị bỏ trước khi ghép; không còn pose nào thì khung đó coi là mất dấu.

### Trục hướng lên

- HOT3D quay bằng kính Aria thì trục +z hướng lên; quay bằng Quest 3 thì trục +y hướng lên.
- `export_clips` xoay các đoạn Quest bằng `R_YUP_TO_ZUP = [[1,0,0],[0,0,−1],[0,1,0]]` và ghi `world="z_up_v2"`, `world_rot` vào meta.
- ARCTIC dùng z-up.

## A2. Cảm biến độ sâu D435 và mô hình nhiễu (`d435.py`)

D435 là camera stereo. Độ sâu suy ra từ độ chênh d (disparity) giữa hai ảnh: z = f·B/d, với B = 50 mm là khoảng cách giữa hai ống kính.

**Vì sao sai số tăng theo bình phương khoảng cách:** đạo hàm dz/dd = −f·B/d² = −z²/(f·B). Nếu độ chênh sai σ_d pixel thì độ sâu sai

σ_z = z² · σ_d / (f·B)

Với σ_d = s = 0,08 px và f_d ≈ 430 px: ở 0,93 m tính ra 3,17 mm; đo lại trên ảnh có nhiễu được 3,19 mm.

**Mô hình nhiễu** (`d435_noise(depth_mm, seed)`, áp lúc đọc ảnh, không ghi ra đĩa):
1. Lượng tử độ chênh: làm tròn d theo 1/32 px rồi đổi lại thành z.
2. Nhiễu theo trục với σ(z) như trên: 50 % nhiễu độc lập từng điểm, 50 % nhiễu tương quan không gian (lọc Gauss 1,5 px), giống nhiễu của khớp cửa sổ stereo.
3. Mất điểm ở mép có độ sâu nhảy lớn.
4. Bóng che stereo: điểm mà camera phải không thấy thì độ sâu bằng 0.
5. Lỗ ngẫu nhiên.

Seed của mỗi ảnh = (seed_đoạn·7919 + camera·104729 + khung) mod 2³², nên mọi lần chạy cho cùng một nhiễu.

## A3. Mô phỏng và render (`render_isaac.py`, Isaac Sim 6.0.1 RTX)

- **USD:** cảnh là cây prim. Asset vật được *tham chiếu* (reference) vào prim con `/World/object/asset`, còn pose đặt ở prim cha.
  - Lý do: đặt pose thẳng lên prim tham chiếu sẽ xoá xform gốc của asset. 6 asset HOT3D có scale 0,001 ở gốc, nên lỗi này làm vật to gấp 1.000 lần.
- **Annotator** của Replicator lấy ra ảnh màu, độ sâu (khoảng cách tới mặt phẳng ảnh) và mask instance.
  - Phải dùng `rep.orchestrator.step` với `set_capture_on_play(False)`, nếu không annotator trả mảng rỗng.
- **Mã nhãn mask:** 1 = vật đích; 2, 3, 5, 6 = hai tay và hai cẳng tay; 7, 8, 9 = vật nhiễu.
- **Tay:** lưới MANO GT phủ texture da DART. DART dùng đúng template MANO, nên UV gán thẳng được. Tay được gắn thêm cẳng tay (`forearm(j21)`: một ống có trục từ cổ tay về phía khớp gốc ngón giữa) và làm mượt pháp tuyến. Thiếu cẳng tay thì bộ dò tay chỉ bắt được 52–63 % số tay.
- **Bàn, tấm đỡ, sàn:** dựng bằng `add_box` theo hệ rig, rồi đổi sang hệ cảnh bằng S⁻¹ (mục A4).
- **Camera:** pose rig thật (`rig_pi4.json`), đổi sang hệ cảnh: T_cảnh_cam = S⁻¹ · T_rig_cam.
- **Kiểm hình học** (`qa_render.py`): chiếu ngược độ sâu trong mask vật, đưa về hệ vật bằng pose GT, đo khoảng cách tới lưới. Đúng quy ước thì khoảng cách cỡ mức lượng tử, 0,25–0,30 mm.

## A4. Đặt cảnh lên bàn rig (`rig_place.py`, `support_geom.py`)

**Bài toán:** cảnh HOT3D được quay trong nhiều phòng khác nhau. Cần đặt nó lên một bàn rig cố định mà không phá tính thật của chuyển động.

**Phép đặt:** S = [R_z(yaw) | t], từ hệ cảnh sang hệ rig (`make_S`). Chỉ xoay quanh trục đứng và dịch, nên trọng lực vẫn đúng hướng.

**Tìm S:**
- Duyệt yaw theo bước `YAW_STEP = 30°`, và vị trí tâm vật ở khung 0 trên lưới `GRID = 5 cm` trên mặt bàn.
- Mỗi cách đặt phải thoả:
  - đáy vật ở khung 0 nằm trọn trên bàn (lề `EDGE = 2 cm`);
  - mặt bàn đặt ở **mức bàn thật** (`table_level`): mốt độ cao đáy của các vật HOT3D khác trong cảnh, trong bán kính `LEVEL_R = 0,8 m` quanh vật đích. Chỉ được hạ tối đa `LEVEL_MAX_DROP = 10 cm`.
- **Khung vi phạm:** quá `HAND_PEN = 3 %` điểm tay và cẳng tay lún > 1,5 cm vào lớp mặt bàn dày 4 cm, hoặc quá `OBJ_PEN = 2 %` điểm vật lún > 5 mm.
- **Vùng nhìn:** ≥ 2 camera thấy trọn vật; cắt đoạn khi có ≥ 5 khung liên tiếp không đạt.
- Số khung giữ lại = min(vùng nhìn, khung vi phạm đầu tiên).
  - Đoạn đạt nếu giữ ≥ 60 khung và còn ≥ 30 khung sau lúc bắt đầu tương tác.
  - Chọn cách đặt giữ được nhiều khung nhất.
  - Bàn 100×60 cho kết quả kém hơn 90 % so với bàn nhỏ hơn thì thử bàn nhỏ (`TABLE_SIZES`).
- **Tấm đỡ** (`support_geom.patches_for`): những lần vật nằm yên mà không có tay chạm, ở ngoài mặt bàn, sẽ có một tấm đỡ (nếu nằm trên bàn) hoặc một cột từ sàn.

## A5. Tay

### MANO

- Mô hình tay tham số, gồm:
  - θ: 15 khớp × 3 góc (dạng trục–góc), cộng hướng gốc 3 số;
  - β: 10 số hình dáng.
- Lưới 778 đỉnh sinh ra bằng **linear blend skinning**: mỗi đỉnh là trung bình có trọng số của các biến đổi khớp.
- 21 điểm = 16 khớp MANO + 5 đầu ngón (đỉnh số `TIPS = [744, 320, 443, 554, 671]`), sắp theo thứ tự OpenPose bằng bảng `MANO_TO_OPENPOSE`.
- Code dùng `smplx` với `use_pca=False, flat_hand_mean=True`. File MANO nằm trong `palm_sim/private_mano/` (không được phân phối lại).

### WiLoR, ước lượng tay trên từng ảnh

- YOLO tìm hộp tay và đoán trái/phải (ngưỡng `DET_CONF = 0,3`).
- Mạng transformer hồi quy tham số MANO và một camera phối cảnh yếu, cho ra 21 khớp 3D (dạng tương đối, chưa có độ sâu thật) và 21 điểm 2D.
- Code: `eval_hand.Detector`, `eval_hand.MeshReg` (cắt hộp trên GPU, chạy theo lô nhiều hộp).

### Tam giác hoá

Mỗi camera k có ma trận chiếu P_k = K·[R|t]. Một điểm 2D (u, v) cho hai phương trình tuyến tính theo X:

u·P_k[2]·X − P_k[0]·X = 0,  v·P_k[2]·X − P_k[1]·X = 0

Gom phương trình của mọi camera rồi giải bằng SVD (phương pháp DLT). Code: `eval_hand.triangulate` có trọng số và lặp, bỏ camera có sai số chiếu lại > `REPROJ_PX = 15 px`.

### Ghép tay 4 camera (`eval_hand.mv_hands`)

1. **Gom cụm.** Hai lần dò ở hai camera là cùng một tay nếu tam giác hoá 21 khớp của chúng có sai số chiếu lại trung bình < `CL_PX = 20 px`. Thêm camera khác nếu tay đã tam giác hoá chiếu vào đó cũng < 20 px.
2. **Gán trái/phải** cho tối đa 2 cụm: tối đa hoá phiếu bầu (độ tin cậy có dấu của YOLO) trừ khoảng cách cổ tay tới vị trí ở khung trước.
3. Lần dò bị gán nhầm bên thì **chạy lại mô hình với đúng bên**.
4. Camera chưa thấy tay thì **chiếu tay 3D sang**, tạo hộp và chạy mô hình (dò bù).
5. **Tam giác hoá từng khớp**; khớp thất bại thì lấy từ cách nâng 3D.
6. Tay có ở khung trước mà khung này không dò được thì dò lại theo vị trí cũ.
7. **Lọc tay ma** (`free_gate = 0,5`): bỏ cụm có > 50 % khớp nằm *trước* bề mặt mà camera đo được quá `FREE_MARGIN = 3 cm` (`free_frac`). Ở đó camera nhìn xuyên qua, tức là trống.

### Khớp MANO bằng RGB-D (`fit_mano.py`)

- **Biến** (mỗi tay, tối ưu chung cả đoạn): hướng gốc và vị trí gốc theo từng khung; 15 khớp theo từng khung; β dùng chung cả đoạn.
- **Khởi tạo:** θ và β lấy từ WiLoR ở camera thấy tay lớn nhất (tay trái lật gương tham số). Hướng và vị trí gốc tìm bằng **Kabsch** (phép quay và dịch tốt nhất giữa hai tập điểm tương ứng, giải bằng SVD), khớp MANO vào 21 khớp đã ghép.
- **Hàm mục tiêu**, mỗi phần dư đi qua hàm bền **Geman–McClure** ρ(r) = r²/(r² + 1), với r đã chia cho thang đo:

  | Thành phần | Nội dung | Thang đo |
  |---|---|---|
  | E2d | 21 điểm 2D WiLoR ở các camera thành viên so với hình chiếu MANO | `S2D = 5 px` |
  | Epc | Điểm D435 quanh tay so với mặt MANO, phần dư điểm–mặt phẳng n·(p − v) tại đỉnh gần nhất quay về camera. Điểm lấy trong hộp chiếu và cách lưới khởi tạo ≤ `TAU = 3 cm` (không dùng mask GT) | `SPC = 5 mm` |
  | Eprior | θ gần WiLoR (`W_POSE = 0,5`); β gần trung vị WiLoR (`W_BETA = 0,01`) | |
  | Eacc | Gia tốc 21 khớp theo thời gian (`W_ACC = 0,2`) | `SACC = 1 cm/khung²` |
  | (Efree) | Đỉnh không được nằm trong không gian trống. Chỉ có ở biến thể `full`; biến thể chốt `pc` không dùng | `SFREE = 1 cm` |

- **Tối ưu:** Adam, 300 vòng. Tốc độ học 0,01 cho hướng và khớp, 0,001 cho vị trí, 0,01 cho β.
  - 100 vòng đầu (`warm = iters // 3`) chỉ dùng 2D.
  - Từ vòng 100 thêm point cloud; cặp điểm–đỉnh gần nhất được tính lại mỗi 10 vòng.
- **Biến thể:** `kp2d` (2D + prior + gia tốc), **`pc` (+ point cloud, chốt)**, `full` (+ không gian trống), `full_gtmask` (chẩn đoán: lấy điểm tay bằng mask GT).

### Chỉ số tay

- **MPJPE:** trung bình khoảng cách 21 khớp, trong hệ thế giới, không căn chỉnh.
- **PA-MPJPE:** như trên nhưng sau khi căn bằng Procrustes (xoay, dịch, co giãn tốt nhất). Chỉ số này bỏ qua sai số vị trí tổng thể của tay.
- **PVE:** như MPJPE nhưng trên 778 đỉnh.

## A6. Nhận diện vật đích (`target_id.py`, `mask3d.py`)

### Các mô hình

- **Grounding DINO** (`IDEA-Research/grounding-dino-base`): phát hiện vật theo câu chữ (open-vocabulary). Nhận ảnh và câu, trả về hộp kèm điểm khớp câu.
  - Chạy với hai câu: tên vật (ví dụ `"white mug."`) và câu chung `"object."`. Câu chung giúp không sót vật khi tên vật đề xuất kém. Điểm khớp tên của một giả thuyết là điểm cao nhất mà câu tên vật cho các hộp của nó.
  - Ngưỡng `BOX_TH = 0,25`, `TEXT_TH = 0,20`.
  - Tên vật HOT3D được đổi sang ngôn ngữ tự nhiên bằng bảng `PROMPT`, ví dụ `aria_small` → `"glasses"`.
- **SAM 2.1** (hiera b+):
  - Bản ảnh: nhận hộp, trả mask.
  - Bản video: nhận mask khung đầu rồi lan theo thời gian, nhờ bộ nhớ các khung trước.

### Các bước

1. **Giả thuyết** (`hypotheses`):
   - mask của từng camera được chiếu ngược ra điểm 3D;
   - các mask ở nhiều camera được gom thành một giả thuyết nếu tâm 3D cách nhau < `MERGE_M = 5 cm`;
   - mỗi giả thuyết có: điểm 3D, điểm khớp tên, số camera thấy.
2. **Lọc tay** (`hand_tree`, `strip_hand`, `--hand_filter`):
   - dựng KD-tree trên bề mặt MANO dự đoán ở khung 0, cộng một ống cẳng tay;
   - ứng viên có > `HAND_FRAC = 50 %` điểm cách tay < `HAND_R = 1 cm` thì bị bỏ;
   - các ứng viên còn lại bị cắt bớt những điểm đó;
   - khung 0 chưa có tay thì lấy khung gần nhất trong 10 khung, nới bán kính 2 mm cho mỗi khung lệch.
3. **Chọn** (`choose`):
   - "chạm" = một khớp tay cách điểm của giả thuyết ≤ `TOUCH_M = 2,5 cm`, kéo dài ≥ `TOUCH_RUN = 3` khung liên tiếp;
   - lấy giả thuyết bị chạm sớm nhất có điểm tên ≥ `TEXT_MIN = 0,3`;
   - không có giả thuyết nào như vậy thì lấy giả thuyết bị chạm sớm nhất;
   - không có cái chạm nào thì lấy giả thuyết có điểm tên cao nhất.
4. **Lọc "vật đơn lẻ"** (`mask3d.single_object`, `--single_obj`):
   - chiếu mask khung đầu của các camera lên 3D;
   - bỏ điểm ≤ mặt bàn + `PLANE_TOL = 5 mm`;
   - nối các điểm cách nhau < `R_LINK = 1,5 cm` thành đồ thị và lấy thành phần liên thông (`components`);
   - chọn cụm theo thứ tự ưu tiên: nhiều camera thấy nhất, gần điểm gợi ý, nhiều điểm (`pick_component`);
   - cắt pixel thuộc cụm khác; giữ pixel mặt bàn nếu cách hình chiếu đứng của vật < `XY_TOL = 2 cm`;
   - giữ vùng không có độ sâu nếu nó liền trong ảnh với phần đã giữ (gán nhãn thành phần 2D).
5. **Mask camera thiếu** (`init_masks`): chiếu điểm 3D của giả thuyết sang camera đó, bỏ điểm bị che (kiểm bằng độ sâu), lấy hộp bao rồi chạy SAM 2.
6. **Lan theo thời gian:** SAM 2 video trên từng camera.

**Chấm** (chỉ để báo cáo): nhận đúng nếu IoU giữa mask khung đầu và mask GT ≥ 0,5 ở đa số camera có vật.

## A7. Pose vật model-free

### Dựng lưới vật (`eval_objpose.recon_mesh`)

1. Gộp điểm có màu trong mask vật của 4 camera, trên `--recon_frames = 5` khung tĩnh đầu.
2. Có `--recon_filter 1` thì lọc cụm bằng `mask3d.filter_points` (cùng ý với lọc vật đơn lẻ).
3. Gộp voxel 2 mm; bỏ điểm ngoại lai (20 lân cận, 2σ); ước lượng pháp tuyến (bán kính 8 mm) rồi **quay ra xa tâm vật**.
   - Cách quay này sai với mặt trong của vật lõm (bát, cốc): xem file 03, mục 8, và docs/04, mục 3.0.
4. **Dựng mặt Poisson** (depth 8): tìm một hàm chỉ thị "trong/ngoài" có gradient khớp với trường pháp tuyến, rồi lấy mặt mức của nó.
5. Bỏ 5 % đỉnh có mật độ thấp nhất; cắt theo hộp bao điểm + 5 mm; giảm còn ≤ `RECON_FACES = 30.000` mặt; giữ thành phần lớn nhất.
6. Dời gốc lưới về tâm lưới (`c0`). Trục lưới trùng trục thế giới ở khung đầu.

### FoundationPose (2024)

- **Refiner:** mạng nhận cặp ảnh cắt, gồm ảnh render của lưới theo pose hiện tại và ảnh quan sát (màu + bản đồ xyz từ độ sâu), rồi dự đoán bước sửa pose. Lặp vài vòng (render rồi so sánh).
- **Scorer:** mạng chấm xem một pose khớp ảnh tốt đến đâu, dùng để xếp hạng các giả thuyết.
- **Đăng ký:** sinh hàng trăm hướng quay lấy đều trên mặt cầu, vị trí ban đầu lấy từ mask và độ sâu; refine từng giả thuyết, chấm điểm, giữ top-k.

### Bám đa camera (`fp_multi.py`, `eval_objpose.run_clip`)

- **Đăng ký đa camera** (`multiview_register`):
  - ≤ `REG_MAX = 2` camera thấy vật rõ nhất chạy đăng ký, mỗi camera giữ 5 giả thuyết tốt nhất;
  - mọi giả thuyết được đưa về hệ thế giới và chấm bằng scorer ở *mọi* camera đang thấy vật (chuẩn hoá z-score theo camera, trọng số theo số pixel mask chia 2.000);
  - chọn giả thuyết có tổng điểm cao nhất, rồi refine chung.
  - Chỉ đăng ký khi một camera có ≥ `REG_PX = 1.000` pixel vật, hoặc ít nhất 2 camera có ≥ `REG_PX_MIN = 400` pixel.
- **Bám mỗi khung** (`MultiViewTracker.step`):
  1. dự đoán vận tốc không đổi: T_dự_đoán = T(t−1) · T(t−2)⁻¹ · T(t−1);
  2. căn tâm (`recenter`): lấy trung vị độ lệch giữa tâm 3D của điểm quan sát và tâm bề mặt render (đã trừ vùng tay); chỉ dịch khi lệch > `RECENTER_MIN = 1 cm`;
  3. refine `--track_iter = 2` vòng, theo lô cho mọi camera đang thấy vật (một lần render và một lần chạy mạng cho cả lô);
  4. ghép bằng `fuse` (mục A1).
- **Kiểm sức khoẻ** (`silhouette_health`):
  - render bóng R của lưới theo pose; M là mask vật; Hd là phần bị tay che;
  - precision = |R ∩ M| / |R − Hd|, recall = |R ∩ M| / |M|; điểm mỗi camera là min của hai số; lấy trung vị qua các camera;
  - < `HEALTH_MIN = 0,65` trong `BAD_STREAK = 3` khung liên tiếp thì đăng ký lại; < `HEALTH_REFINE = 0,8` thì refine thêm `--extra_iter = 3` vòng.
  - **Điểm mù:** vật lật quanh trục đối xứng cho bóng gần như y hệt, nên bước này không phát hiện được (ví dụ cốc trắng ở file 03).
- **Chốt chặn:** nhảy > `MAX_JUMP = 15 cm` trong một khung (4,5 m/s), hoặc cách tâm rig > `MAX_FAR = 1,5 m`, thì khung đó là mất dấu.

**Quy ước hệ của kết quả:**
- `fused[t]` lưu pose theo quy ước *hệ vật GT*: fused = T_rec · Trec, với Trec = C0⁻¹ · G(0) chỉ dùng để chấm điểm.
- Khi tính chuyển động F(t)·F(0)⁻¹ thì Trec triệt tiêu, nên pipeline thật không cần GT.

### Tăng tốc (đã làm cho mục tiêu 30 fps, nay không còn là yêu cầu)

- CUDA graph cho refiner (`fp_multi.GraphRefiner`), cho WiLoR (`wilor_graph.py`) và YOLO.
- Lọc độ sâu theo lô (`filter_depth_batch`).
- Trên Windows (driver WDDM), chạy tuần tự trong một luồng là nhanh nhất. Chi tiết ở docs/02, mục G4.

## A8. Đánh giá và thống kê

### Pose vật (`agg_rel.py`)

- X0 = điểm mặt vật GT ở khung đầu (2.000 điểm). D_p = F(t)·F(0)⁻¹ là chuyển động dự đoán, D_g = G(t)·G(0)⁻¹ là chuyển động thật.
- **ADD-rel** = trung bình ‖D_p·x − D_g·x‖ trên x ∈ X0.
- **ADD-S-rel** = trung bình khoảng cách từ D_p·x tới điểm *gần nhất* của D_g·X0.
- **ADD(-S)-rel:** vật đối xứng dùng ADD-S, vật còn lại dùng ADD (quy ước LINEMOD).
- **Đối xứng** (`sym_geo`): thử quay 30°…330° quanh 3 trục chính; một phép quay được coi là đối xứng nếu khoảng cách điểm gần nhất trung bình (trừ mức nhiễu lấy mẫu) < 0,5 % đường kính. Kết quả cache ở `eval_obj/sym_geo.json`.
- **Khung chấm được** (`inrig`): vật cách tâm rig ≤ `R_WS = 0,45 m` và ≥ 2 camera có mask GT ≥ 200 px.
- **Khung đang di chuyển:** GT dịch > 10 mm hoặc xoay > 5° so với khung đầu.
- Sai số tuyệt đối (e_R, e_t) và bản có xét đối xứng kiểu MSSD của BOP nằm ở `eval_objpose` và `rescore_objpose.py`; chỉ dùng ở các bảng cũ.

### Tay và nhận diện

- **Tay** (`fit_mano --stage eval`, `agg_hand.py`):
  - tập khung: tay GT ≥ `HAND_PX = 300` px ở ≥ 2 camera, và ≤ 30 % đỉnh nằm trong hộp bàn hoặc tấm đỡ (`agg_hand.under_plane`);
  - so cặp hai biến thể: bootstrap theo *khối 10 khung liên tiếp* (`fit_mano.paired`), vì các khung liền nhau tương quan.
- **Nhận diện** (`agg_tid.py`): tỉ lệ đúng, GT có trong giả thuyết, chọn nhầm vật nhiễu, IoU, lý do chọn.

### Thống kê

- **Khoảng tin cậy 95 %:** bootstrap theo *đoạn* (`agg_rel.boot_clip`), lấy mẫu lại các đoạn 2.000 lần.
- **So cặp hai cấu hình:** hiệu theo từng đoạn, rồi bootstrap.

---

# Phần B. Code

## B1. Luồng dữ liệu

```
the CPU server (dữ liệu HOT3D/ARCTIC gốc)            PC
────────────────────────────────────             ────────────────────────────────────────────────────
select_clips → clips_full/dev.json
export_clips → clips/<đoạn>.npz  ───────────►    rig_pi4 → rig_pi4.json
hot3d_scene_objs → scene_objs/   ───────────►    rig_place → clips_rig2.json (+ support_geom: tấm đỡ)
hot3d_ego_meta → ego_meta/       ───────────►    place_distractors → clips_rig2_d3.json
                                                 render_isaac (A_rig2, B_rig2) → render/<lượt>/<đoạn>/
                                                 qa_render (kiểm hình học)
                                                       │
                       ┌───────────────────────────────┼──────────────────────────────┐
                       ▼                               ▼                              ▼
              fit_mano (obs → fit → eval)      target_id (cần tay)           eval_objpose (cần mask vật,
              → fit_mano/rig2_v1/              → target_id/B_rig2_m3/         mask tay) → eval_obj/<lượt chạy>/
                       │                               │                              │
                       └──────────────► agg_hand · agg_tid · agg_rel · eval_contact ◄──┘
                                                 → *.json tổng hợp → docs/02, docs/03
```

Từ ngày 29/11, mọi bước đều chạy trên PC. the CPU server chỉ dùng cho các bước cần dữ liệu HOT3D gốc (ba script ở cột trái).

## B2. Bảng module

| Module | Vai trò | Hàm / lớp chính | Đầu vào → đầu ra | Chạy bằng |
|---|---|---|---|---|
| `select_clips.py` | Chọn đoạn "giữ" từ trang review | `pick` | decisions.csv, events.csv → `clips_full.json`, `clips_dev.json` | the CPU server, env tg |
| `export_clips.py` | Xuất GT mỗi đoạn, xoay Quest về z-up, lùi điểm đầu về đoạn tĩnh | `export`, `joints21`, `static_start` | HOT3D/ARCTIC → `clips/<đoạn>.npz` (`obj_T`, tay `*_verts`, `*_j21`, `meta`) | the CPU server, env tg |
| `hot3d_scene_objs.py` | Pose mọi vật trong cảnh HOT3D (để ước lượng mức bàn) | `main` | → `scene_objs/<đoạn>.npz` | the CPU server |
| `hot3d_ego_meta.py`, `ego_project.py` | Chiếu lên video gốc HOT3D để kiểm cảnh (FISHEYE624) | `fisheye624`, `project_video` | → `ego_meta/<đoạn>.json` | the CPU server / PC |
| `rig_pi4.py` | Rig 4 D435 theo vị trí cam1/3/5/7 của rig Pi | `load_rig`, `n_views` | `cameras.yaml` → `rig_pi4.json` | PC |
| `rig_place.py` | Xoay + dịch cảnh lên bàn rig, cắt đoạn | `make_S`, `table_level`, `place_clip` | → `clips_rig2.json`, `rig_place_all.json` | PC |
| `support_geom.py` | Bàn hữu hạn, tấm đỡ, số liệu xuyên | `scene_to_rig`, `table_box`, `compute`, `patches_for` | → `support/<đoạn>.json` | PC |
| `place_distractors.py` | 3 vật nhiễu tĩnh trên bàn | `stable`, `forearm` | → `clips_rig2_d3.json` | PC |
| `render_isaac.py` | Render 4 camera, lượt A/B | `render_clip`, `add_box`, `forearm`, `place_cameras` | → `render/<lượt>/<đoạn>/cam{0..3}/{rgb,depth,mask}`, `cams.json`, `DONE` | Isaac, qua `isaac_pc.win.orchestrate` |
| `qa_render.py` | Kiểm hình học ảnh render | `check_clip` | → in sai số | venv tws |
| `d435.py` | Nhiễu D435 | `d435_noise`, `sigma_z_mm` | ảnh độ sâu sạch → có nhiễu | (thư viện) |
| `eval_hand.py` | WiLoR/HaMeR/RTMPose/MediaPipe, ghép đa camera | `Detector`, `MeshReg`, `triangulate`, `mv_hands`, `free_frac` | (thư viện cho `fit_mano`; còn tự chấm G3 được) | palm_rt |
| `fit_mano.py` | Khớp MANO bằng RGB-D | `collect`, `Mano`, `kabsch`, `fit_side`, `score_clip`, `paired` | → `fit_mano/<tên>/{obs,fit}/`, `summary.json` | palm_rt |
| `agg_hand.py` | Lọc tay nằm trong bàn (`fit_mano --stage eval` gọi `under_plane`); tổng hợp G3 của các bảng cũ | `under_plane`, `summarize` | → bảng G3 | (thư viện) |
| `target_id.py` | Nhận diện vật đích + mask theo thời gian | `Models`, `hypotheses`, `strip_hand`, `choose`, `init_masks` | tay dự đoán → `target_id/<tên>/<đoạn>.npz`, `summary.partial.jsonl` | palm_gsam |
| `mask3d.py` | Lọc vật đơn lẻ bằng độ sâu | `single_object`, `filter_points`, `components` | (thư viện) | |
| `pred_masks.py` | Mask dự đoán cho bước pose: vật (từ target_id), tay (MANO + cẳng tay chiếu vào ảnh) | `ObjMasks`, `HandMasks` | (thư viện) | |
| `eval_objpose.py` | Dựng lưới + bám pose đa camera + chấm | `recon_mesh`, `run_clip`, `fuse`, `frame_loader` | → `eval_obj/<lượt chạy>/<đoạn>.npz`, `_recon.ply` | palm_fp |
| `fp_multi.py` | FoundationPose theo lô đa camera | `MultiViewTracker`, `multiview_register`, `silhouette_health`, `recenter`, `GraphRefiner`, `pose_gate` | (thư viện) | |
| `fp_env.py` | Đường dẫn Linux/Windows, nạp FoundationPose | `setup_fp`, `default_data` | | |
| `agg_rel.py` | Chấm pose vật so với ban đầu | `sym_geo`, `clip_rel`, `summarize`, `boot_clip` | → `eval_obj/agg_*.json` | palm_fp |
| `agg_tid.py` | Tổng hợp nhận diện | `summ`, `ci` | → `target_id/agg_*.json` | palm_fp |
| `eval_contact.py` | Khoảng cách đầu ngón–vật (tham khảo cho giai đoạn 2) | `main` | → `eval_obj/contact_*.json` | palm_fp |
| `support_viewer.py`, `viz_rig2_clip.py`, `viz_hand_cases.py` | Xem cảnh và kết quả | | viewer viser cổng 8097; video ở `review/` | tws / palm_fp |

## B3. Môi trường chạy (PC)

| Môi trường | Dùng cho | Ghi chú |
|---|---|---|
| Isaac Sim 6.0.1 (`C:\isaacsim`) | `render_isaac` | Chạy bằng python của Isaac Sim. Không chạy chồng với job GPU nặng |
| conda `palm_fp` | FoundationPose, `eval_objpose`, các script tổng hợp | Python 3.12, CUDA 12.8 từ conda-forge; nvdiffrast tự build; `mycpp` thay bằng `win/mycpp.py`; vá bằng `win/patch_fp_win.py` |
| conda `palm_rt` | WiLoR, `fit_mano` | Bản sao `palm_fp` + WiLoR |
| conda `palm_gsam` | `target_id` | Bản sao `palm_rt` + transformers + SAM 2; trọng số ở `palm_sim/gsam_ws` |
| venv `tws` | `qa_render`, `support_viewer` | OpenCV 5.0 trong venv này không ghi được video H.264, nên video dùng `palm_fp` |

## B4. Quy ước chung trong code

- **Đơn vị:** mét trong mọi `.npz` và `.json`; ảnh độ sâu là uint16, đơn vị mm.
- **Mask:**
  - mask render là PNG nhãn (mục A3);
  - mask dự đoán được nén bit theo trục cuối (`np.packbits(..., axis=-1)`) kèm trường `shape`;
  - giải nén: `np.unpackbits(m, axis=-1)[..., :W]`.
- **Checkpoint và tự tiếp tục:**
  - mỗi lượt chạy ghi `summary.partial.jsonl`: dòng đầu là `cfg`, mỗi đoạn xong thêm một dòng;
  - chạy lại thì bỏ qua đoạn đã có;
  - cấu hình khác thì báo lỗi; khi so cấu hình, `eval_objpose` bỏ qua `clips` và `limit`;
  - render ghi file `DONE` trong thư mục của đoạn.
- **Khoá:** mỗi chuỗi chạy giữ một thư mục khoá (`.lock_rig2`, `.lock_maskfix`) để không chạy hai bản cùng lúc.
- **Mã thoát 75:** `target_id --max_commit_gb 24` thoát với mã 75 khi bộ nhớ cam kết vượt ngưỡng (SAM 2 trên Windows giữ đỉnh bộ nhớ). Chuỗi chạy lặp lại lệnh, và lệnh tự tiếp tục từ checkpoint.
- **Tên lượt chạy:**
  - `<lượt>_rig2` (render);
  - `fit_mano/rig2_v1` (tay);
  - `target_id/<lượt>_rig2[_m3]` (nhận diện; `_m3` là bản có lọc vật đơn lẻ);
  - `eval_obj/<lượt>_rig2_recon_{pred,gtm}[_s1|_s2|_s3|_f]` (pose vật).
- **Đường dẫn:** `fp_env.setup_fp` đổi thư mục làm việc vào repo FoundationPose, nên `--clips` của `eval_objpose` phải là đường dẫn tuyệt đối.

## B5. Chuỗi chạy

| Script | Nội dung | Ngày |
|---|---|---|
| `run_rig2_pc.sh` | Với dev rồi test: render A/B → QA → `fit_mano rig2_v1` (`--free_gate 0.5 --variants kp2d,pc`) → `target_id` A/B → `eval_objpose` A/B (mask dự đoán + mask GT) → tổng hợp | 29–30/11 |
| `run_maskfix_dev.sh` | Dev: `target_id --single_obj` (`_m3`); pose vật s1, s2, s3 | 01/12 |
| `run_maskfix_dev2.sh` | Dev: A s2, mask GT + lọc lưới (`_gtm_f`), số tiếp xúc | 01/12 |
| `run_maskfix_test.sh` | Test, chạy một lần với s2, rồi tổng hợp 145 đoạn | 01/12 |

Lệnh của từng khối nằm ở file 03, mục 10. Ví dụ chạy đầy đủ cho khối vật:

```bash
cd task_grasp_data
D=../recordings/task_grasp_data/palm_sim
<palm_fp python> -u -m palm.sim.eval_objpose --data $D --pass B_rig2 \
    --name B_rig2_recon_pred_s2 --mesh recon --batched --graph 1 --clips "<đường dẫn tuyệt đối>.json" \
    --mask_src target_id/B_rig2_m3 --hand_src fit_mano/rig2_v1/fit:pc --recon_filter 1
```

## B6. Chạy lại một đoạn và gỡ lỗi

- **Chạy lại một đoạn:** tạo một file danh sách chỉ có đoạn đó (cùng định dạng `clips_rig2_d3.json`), rồi chạy với `--name` mới để không lẫn với kết quả chính.
- **Xem cảnh và bàn:** `python -m palm.sim.support_viewer --clips clips_rig2_d3.json --port 8097` (venv tws). Viewer cho xem bàn, tấm đỡ, và video gốc HOT3D bên cạnh.
- **Xem kết quả một đoạn bằng video:** `viz_rig2_clip.py` (chạy bằng `palm_fp`), ghi vào `review/rig2_videos/`.
- **Ca lỗi tay:** `viz_hand_cases.py`, ghi vào `review/hand_2cam/`.
- **Kiểm render:** `python -m palm.sim.qa_render --data <palm_sim> --pass B_rig2`.
- **Phân tích phần đuôi pose vật:** dùng lại `agg_rel.clip_rel` cho từng đoạn. Mảng `health` trong npz của `eval_obj` cho thấy bộ bám có biết mình sai hay không.

## B7. Code không còn dùng trong cấu hình chốt

| Code | Lý do còn giữ |
|---|---|
| `rig_select.py` | Bản đặt cảnh cũ (chỉ dịch); đã thay bằng `rig_place.py` |
| `hand_rt.py`, `rt_bench.py`, `wilor_graph.py`, `fp_multi.GraphRefiner`, `bench_hand.py` | Phục vụ mục tiêu 30 fps (đã bỏ 30/11). `GraphRefiner` vẫn được dùng qua `--graph 1` vì cho kết quả trùng, chỉ nhanh hơn |
| Các phương pháp tay khác trong `eval_hand.py` (HaMeR, RTMPose, MediaPipe) | Dùng khi chọn mô hình tay (26/11) |
| `fp_multi.pose_gate` (`--pose_gate`) | Cấu hình s3, đã thử và bỏ |
| `rescore_objpose.py`, `agg_objpose.py`, `compare_runs.py` | Chấm sai số tuyệt đối cho các bảng cũ |
| `coverage.py`, `coverage_page.py`, `hand_page.py` | Trang kiểm độ phủ camera và trang tay (26–27/11) |

## B8. Cạm bẫy kỹ thuật đã gặp

| Cạm bẫy | Cách tránh |
|---|---|
| Đặt pose lên prim tham chiếu USD xoá xform gốc của asset | Tham chiếu vào prim con |
| Annotator Isaac trả mảng rỗng | `rep.orchestrator.step` + `set_capture_on_play(False)`; thử lại nếu rỗng |
| Lấy dấu trong/ngoài theo pháp tuyến một điểm gần nhất sai ở mép vật | Dùng tổng hình chiếu của nhiều điểm, hoặc số vòng quấn |
| `fp_env` đổi thư mục làm việc | Truyền đường dẫn tuyệt đối |
| SAM 2 video trên Windows giữ đỉnh bộ nhớ cam kết (17 → 52 GB) | `--max_commit_gb 24` + mã 75 + chuỗi lặp |
| OpenCV 5.0 (venv tws) không ghi được avc1 | Ghi video bằng `palm_fp`, kiểm `isOpened` |
| Script chép sang Linux bị CRLF | `sed -i 's/\r$//'` |
| `TaskStop` chỉ dừng bash ngoài, tiến trình con vẫn chạy | Khoá chuỗi; dừng tiến trình theo đúng PID |
| Game chạy cùng làm sai số đo tốc độ | Kiểm `nvidia-smi` trước khi đo |
| Bộ đọc HOT3D cũ (`contactsim`) coi mọi chuỗi là z-up | `export_clips` của PALM tự xoay; không dùng bộ đọc cũ cho việc mới |
