> Tài liệu chép từ workspace gốc (`task_grasp_data/palm/docs/`). Code nằm ở `palm/sim/` của repo này; đường dẫn `recordings/...` là thư mục dữ liệu, không nằm trong repo; các script điều phối (`*.sh`, `*.ps1`) không được phát hành.

# Giai đoạn 1: nhận thức 6DoF của vật và tay từ demo người

Trạng thái: **đề xuất, chờ bạn duyệt** (26/11/2026). Chưa cài đặt gì.

## 1. Đầu vào, đầu ra, chỉ tiêu

**Đầu vào** (mỗi demo):
- 4 camera RGB-D cố định quanh vùng làm việc.
- Đoạn **trước tiếp xúc**: vật đứng yên, chưa bị che.
- Đoạn **cầm nắm**: vật bị tay che một phần.

**Đầu ra** (mỗi khung t, theo một trục thời gian chung):

| Đại lượng | Ký hiệu | Ghi chú |
|---|---|---|
| Mô hình vật | M (lưới tam giác + điểm) | Dựng từ đoạn trước tiếp xúc (mục 4.4) |
| Pose vật trong hệ thế giới (bàn) | T_WO(t) ∈ SE(3) | |
| Chuyển động so với ban đầu | ΔT(t) = T_WO(t) · T_WO(0)⁻¹ | Đúng yêu cầu "so với vị trí ban đầu" |
| Tay | MANO: β (cố định mỗi người), θ(t), R(t), t(t); kèm 21 khớp | Xuất cả MANO và khung xương |
| Độ tin cậy | điểm số mỗi camera, phần trăm bị che, cờ lỗi (mục 5, tầng 4) | Khung bị cờ không đưa vào metric PALM |

**Chỉ tiêu đề xuất** (bạn chỉnh). Lý do: metric cầm nắm của PALM dựa trên vị trí tiếp xúc tay–vật. Đầu ngón rộng khoảng 15–20 mm, nên sai số tương đối tay–vật cần dưới khoảng 5 mm.

| Đại lượng | Trung vị | Phân vị 95 |
|---|---|---|
| Vật: sai số tịnh tiến | ≤ 3 mm | ≤ 8 mm |
| Vật: sai số quay | ≤ 2° | ≤ 5° |
| Vật: ADD-S | ≤ 4 mm | ≤ 10 mm |
| Tay: MPJPE (trên DexYCB) | ≤ 12 mm | ≤ 25 mm |
| Xuyên thấu tay–vật | ≤ 3 mm | ≤ 6 mm |
| Vật trôi khi đứng yên (nhiễu nền) | ≤ 1 mm / 0,5° | |

## 2. Nhận định chính

1. **Tận dụng đoạn trước tiếp xúc.** Vật đứng yên và không bị che từ 4 phía, nên dựng được mô hình vật ngay trong demo. Khi đã có mô hình, bài toán khó (theo dõi vật lạ, không mô hình, bị tay che) trở thành bài toán theo dõi có mô hình. Các mô hình hiện nay làm tốt nhất ở dạng thứ hai. Đoạn này cũng cho đo nhiễu nền miễn phí, vì vật đứng yên thì pose ước lượng phải không đổi.
2. **"SOTA" phụ thuộc bài toán.** Đứng đầu bảng BOP 2025 (FRTPose-WAPR.v2 0,844 AR, FreeZeV2.2 0,833 trên BOP-Classic-Core) là định vị trên ảnh đơn, không theo dõi theo thời gian, và chưa rõ có mã mở. Với bài toán của mình (video, bị tay che, RGB-D, cần trọng số mở), lựa chọn thực tế mạnh nhất là **FoundationPose** (2024). Nó chạy được cả khi có mô hình lẫn không có, có chế độ theo dõi, và là đường cơ sở chuẩn trong các bài mới. Đối thủ cần thử: Any6D (2025, có kết quả trên HO3D), BundleSDF (2023), Point2Pose (ECCV 2026, chưa rõ mã chính thức). Chọn bằng **benchmark của mình** (mục 5), không theo bảng xếp hạng.
3. **Mọi mô hình mở đều là đơn camera.** Phần ghép 4 camera là việc của mình. Đây cũng là phần cần kiểm chứng kỹ nhất, cả cho vật lẫn tay.
4. **Tay:** WiLoR / HaMeR trên từng camera cho MANO nhưng mơ hồ về độ sâu. Muốn chính xác theo mét phải khớp MANO đồng thời trên 4 camera, kèm độ sâu và ràng buộc không xuyên vào vật. Bộ dữ liệu DexYCB và HO-3D được gán nhãn đúng theo cách này.
5. **Kiểm chứng cần chuẩn vật lý, không chỉ sự nhất quán.** Nguồn chuẩn mạnh nhất có sẵn trong lab là **UR5e**: gắn vật lên mặt bích, cho robot chạy quỹ đạo biết trước. Độ lặp lại của UR5e là ±0,03 mm.
6. **D435 dùng được**, nhưng có 3 điểm phải xử lý trong thiết kế (mục 3.2): RGB chụp kiểu rolling shutter, RGB không đồng bộ phần cứng được, và băng thông USB.

## 3. Phần cứng

### 3.1. Chọn camera

Sai số độ sâu lý thuyết: RMS_z ≈ z² · s / (f · B), với s = 0,08 px (giả định thường dùng của Intel), ở độ phân giải 1280×720. Số thực tế sẽ lớn hơn ở mép vật, bề mặt tối hoặc bóng, nên cần đo lại (mục 5, tầng 2).

| Camera | B (mm) | Màn trập depth / RGB | Z tối thiểu | RMS_z ở 0,6 m | ở 0,8 m |
|---|---|---|---|---|---|
| D435 / D435i | 50 | global / **rolling** | ~0,28 m | ~0,9 mm | ~1,5 mm |
| D455 | 95 | global / global (theo datasheet, cần xác nhận khi mua) | ~0,52 m | ~0,45 mm | ~0,8 mm |
| D415 | 55 | rolling / rolling | ~0,45 m | ~0,5 mm | ~0,9 mm |
| D405 | 18 | global (RGB lấy từ ảnh trái) | 7 cm | ~2,4 mm (tốt nhất trong 7–50 cm) | |

Đề xuất:
- **Nếu đã có D435:** dùng D435. Đây là loại phổ biến nhất nên dễ tái lập.
- **Nếu mua mới:** cân nhắc D455. Ở khoảng 0,6–0,8 m nó chính xác gấp khoảng 2 lần và RGB không bị rolling shutter, đổi lại vùng làm việc phải cách camera trên 0,52 m.
- DexYCB dùng 8 camera D415, nên rig 4 camera RealSense là cấu hình đã được chứng minh trong cộng đồng.

### 3.2. Ba điểm phải xử lý với D435

| Vấn đề | Hệ quả | Cách xử lý |
|---|---|---|
| Chỉ cặp IR/depth đồng bộ phần cứng được (chế độ 1 master / 2 slave, cáp 9 chân). RGB là bo mạch riêng nên **không** đồng bộ phần cứng được. | Lệch RGB giữa các camera tới 1 khung (33 ms ở 30 fps) | Bật Global Time cho timestamp, nội suy theo thời gian. Dùng depth + IR (đã đồng bộ, global shutter) làm tín hiệu hình học chính; RGB chỉ dùng cho mask và điểm khớp tay. Đo độ lệch thật bằng bảng LED đếm ms mà cả 4 camera cùng thấy. |
| RGB rolling shutter | Tay chuyển động 0,3 m/s × ~16 ms đọc ảnh ≈ 5 mm méo | Phơi sáng ngắn, đèn đủ sáng; đưa độ lệch đo được vào ngân sách sai số |
| Băng thông: 1 camera ở depth 848×480 + RGB 1280×720, 30 fps ≈ 0,64 Gb/s; 4 camera ≈ 2,5 Gb/s, cộng thêm cặp IR nếu dùng FoundationStereo | Rớt khung khi dồn vào một bộ điều khiển USB | Tối đa 2 camera trên mỗi bộ điều khiển USB 3; ghi ra NVMe. Một demo 30 s ≈ 10–14 GB nếu ghi thô, nên nén RGB và ghi depth bằng PNG16 |

Nhiều D400 chiếu IR chồng lên nhau không gây nhiễu đáng kể; mẫu chấm của camera này còn giúp camera kia. Vẫn sẽ kiểm bằng cách đo khi bật/tắt từng projector.

### 3.3. Bố trí

- 4 camera cách nhau 90° theo phương vị, xoay lệch 45° so với hướng người đứng, để thân người không che 2 camera cùng lúc.
- Cao khoảng 0,45–0,55 m so với mặt bàn, chúc xuống 35–45°, cách tâm vùng làm việc 0,55–0,7 m.
- Bài học từ rig Pi: camera đặt thấp (~10 cm trên bàn) làm mất khuỷu tay và thấy kém mặt trên của vật.
- Mặt dưới vật luôn bị bàn che. Việc này xử lý ở bước dựng mô hình (mục 4.4).

### 3.4. Hiệu chuẩn

1. **Nội tại:** dùng hiệu chuẩn của nhà máy, kiểm bằng ChArUco. Nếu lệch thì chạy on-chip calibration và tare của RealSense.
2. **Ngoại tại:** dùng lại bundle adjustment với khối AprilTag 60 mm từ rig Pi (`pi_extrinsics.py`, bộ dò cạnh không lệch `pi_cube.py`), 10–20 lần chụp. Tinh chỉnh thêm bằng ICP depth–depth trên cảnh tĩnh.
   - Kiểm: RMS chiếu lại; mặt bàn từ 4 camera phải trùng nhau ≤ 1–2 mm.
3. **Thang độ sâu:** so khoảng cách đo bằng depth với bảng ChArUco (khoảng cách biết từ PnP) ở 3 khoảng cách.
4. **Robot ↔ thế giới** (chỉ cho thí nghiệm chuẩn UR5e): ChArUco gắn trên mặt bích, giải T_WB.

## 4. Pipeline phần mềm (chạy offline)

Thu dữ liệu chạy trên PC; xử lý nặng chạy trên lab GPU1. FoundationPose cần build nvdiffrast / kaolin trên Linux, còn RTX 5090 (sm_120) trên PC có thể thiếu bản build. Mỗi bước có checkpoint theo chuỗi demo, dùng file `.partial` và đánh dấu xong từng bước. Chạy được thêm một bản xem trực tiếp độ phân giải thấp cho người làm demo, không dùng cho số liệu.

| Bước | Việc | Công cụ (mở trọng số) |
|---|---|---|
| 4.1 Thu | 4 × (RGB, depth, IR trái/phải nếu cần), timestamp Global Time, metadata phơi sáng, ảnh chụp hiệu chuẩn | librealsense (Python) |
| 4.2 Độ sâu | So depth của camera với FoundationStereo trên cặp IR (đã được thử trên RealSense D4xx). Chọn theo số đo ở tầng 2 | FoundationStereo (NVIDIA) |
| 4.3 Phân đoạn | Mask vật và mask tay từng camera, lan theo video; mask tay dùng để bỏ điểm tay khỏi đám mây điểm vật | SAM 3 / 3.1 (lời nhắc chữ "hand", tên vật) hoặc SAM 2.1 |
| 4.4 Dựng mô hình vật | Gộp 4 camera ở đoạn trước tiếp xúc → đám mây điểm thiếu mặt dưới → lưới (TSDF hoặc Poisson). Ba cách bù mặt dưới: (a) quay vật trước demo khoảng 20 s, kiểu onboarding của BOP-H3; (b) SAM 3D Objects sinh phần thiếu rồi khớp tỉ lệ bằng ICP vào điểm thật, nhưng phần sinh ra phải đánh dấu và **không** dùng cho metric tiếp xúc; (c) vật có lưới sẵn (YCB, in 3D) cho benchmark. T_WO(0) lấy từ đám mây gộp. | Open3D, SAM 3D Objects |
| 4.5 Theo dõi vật | FoundationPose chế độ có mô hình, chạy theo dõi riêng từng camera từ T_WO(0) → 4 ước lượng kèm điểm số. Ghép: trung bình quay có trọng số (chordal L2, dạng vector riêng của quaternion) + trung vị tịnh tiến. Sau đó tinh chỉnh chung trên 4 camera: ICP điểm–mặt phẳng trên các điểm thuộc mask vật đã trừ tay, thêm mask biên dạng (nvdiffrast) và ràng buộc mượt theo thời gian. Điểm số thấp thì khởi tạo lại bằng chế độ đăng ký của FoundationPose. | FoundationPose; đối thủ: Any6D, BundleSDF, Point2Pose; mốc cổ điển: chỉ ICP trên đám mây gộp |
| 4.6 Tay | WiLoR từng camera (dò tay + MANO + 2D). Tam giác hoá 2D bền vững, dùng lại phần ghép và DLT bỏ ngoại lai của `pi_hands.py`. Khớp MANO bằng E = E_2D (mọi camera, trọng số theo độ tin) + E_depth (điểm depth trong mask tay → mặt MANO) + E_prior(θ) + E_mượt + E_xuyên(tay, M tại T_WO(t)). β hiệu chuẩn một lần cho mỗi người. | WiLoR (dự phòng HaMeR), MANO |
| 4.7 Cờ vật lý | Xem tầng 4 ở mục 5 | numpy, MuJoCo |

Theo dõi thêm: HOST/HOPG (arXiv 2606.15908) bắt tay–vật nhiều camera không cần lưới quét trước, nhưng chưa rõ có mã.

## 5. Kiểm chứng tính đúng (4 tầng)

**Tầng 1: dữ liệu có nhãn chuẩn (làm ngay, chưa cần phần cứng)**
- **DexYCB** subject-01 đã có trên lab. Lấy 4 trong 8 camera, cách nhau gần 90°, để giả lập rig. Ablation 1 / 2 / 4 / 8 camera, để chứng minh vì sao cần 4 camera.
- **HOT3D** đã có trên lab: góc nhìn egocentric, nhãn từ hệ mocap, dùng để kiểm độ bền.
- HO3D v3 cần tải thêm; hỏi trước khi tải.
- **Metric:**
  - Vật: e_R (độ, góc geodesic), e_t (mm), ADD, ADD-S, AUC theo kiểu BOP (MSSD, MSPD).
  - Tay: MPJPE, PA-MPJPE, MPVPE.
  - Tay–vật: độ xuyên, F1 tiếp xúc so với tiếp xúc tính từ lưới chuẩn.

**Tầng 2: rig thật với chuẩn vật lý**
- **(a) UR5e** chạy quỹ đạo biết trước với vật gắn cứng trên mặt bích: quay tới 180°, tịnh tiến tới 30 cm. Chạy cả có và không có tay người đặt lên vật để che. Chuẩn lấy từ:

  ΔT_W(t) = T_WB · T_BF(t) · T_BF(0)⁻¹ · T_WB⁻¹

  Biểu thức này **không phụ thuộc** cách gắn vật vào mặt bích T_FO, vì T_FO triệt tiêu. Hơn nữa, góc quay của ΔT bất biến khi liên hợp, nên với quỹ đạo chỉ quay, góc quay chuẩn không cần cả T_WB. Với quỹ đạo chỉ tịnh tiến, độ dài tịnh tiến chuẩn cũng không cần T_WB. Đây là chuẩn tuyệt đối không phụ thuộc hiệu chuẩn.
- **(b) Nhiễu nền:** độ lệch chuẩn của pose trong đoạn vật đứng yên.
- **(c) Khối AprilTag** gắn vào vật làm chuẩn độc lập thứ hai. Rẻ hơn, nhưng làm đổi bề mặt vật.
- **(d) Tay** (không có chuẩn mocap):
  - Để-một-camera-ra: khớp bằng 3 camera, đo sai số 2D trên camera thứ 4 so với khoảng 100 khung gán tay.
  - Dư depth: khoảng cách từ điểm depth trong mask tay tới mặt MANO.
  - Cầm vật hình học biết trước (trụ in 3D): đầu ngón phải chạm mặt trụ.
- **(e) Thời gian:** bảng LED đếm ms để đo lệch RGB giữa các camera và lệch RGB so với depth.

**Tầng 3: kiểm chứng công thức theo quy trình PALM** (Lean → hypothesis → tổng hợp)

| Mệnh đề | Lean | Kiểm số |
|---|---|---|
| e_R(R₁, R₂) = arccos((tr(R₁ᵀR₂) − 1)/2) ∈ [0, π], đối xứng, = 0 ⇔ R₁ = R₂ (trên SO(3)) | có | hypothesis trên quay ngẫu nhiên |
| Bất biến hai phía: e_R(QR₁, QR₂) = e_R(R₁Q, R₂Q) = e_R(R₁, R₂); góc của QAQᵀ bằng góc của A | có | hypothesis |
| ΔT không phụ thuộc T_FO (đẳng thức trong nhóm) | có | hypothesis trên SE(3) |
| ADD-S ≤ ADD; ADD-S bất biến theo nhóm đối xứng của vật | có | hypothesis |
| Trung bình quay chordal: nghiệm là vector riêng lớn nhất của Σ wᵢ qᵢqᵢᵀ; bất biến khi đổi dấu qᵢ | một phần | so với tối ưu số |

Cuối tầng 3: **cảnh tổng hợp đầu–cuối**. Render 4 camera RGB-D của lưới YCB và tay MANO với quỹ đạo biết trước, thêm nhiễu kiểu D435 (theo RMS_z ở mục 3.1, lỗ ở mép, lệch thời gian RGB), cho chạy pipeline và so với đáp án.

**Tầng 4: cờ hợp lý vật lý trên demo thật** (không có chuẩn, dùng để loại khung)
1. Trôi khi đứng yên vượt nhiễu nền.
2. "Không tiếp xúc mà vật chạy": vật dịch hoặc quay khi không có điểm tay nào trong ε quanh mặt vật.
3. Độ xuyên tay–vật và vật–bàn.
4. Vật đang ở trên không mà không có tiếp xúc nào.
5. Phát lại trong MuJoCo: tay MANO điều khiển động học, vật tự do, xem vật có theo tay không. Bước này để giai đoạn metric sau, nhưng bộ khung dựng luôn.

## 6. Thứ tự triển khai

| Bước | Việc | Máy | Cần phần cứng mới |
|---|---|---|---|
| P0 | Viết đặc tả và chứng minh Lean cho metric pose (tầng 3); cài FoundationPose, WiLoR, SAM trên lab GPU1; dựng bộ benchmark DexYCB 4 camera; cảnh tổng hợp | PC + lab | không |
| P1 | Chọn mô hình theo số liệu P0: FoundationPose và các đối thủ; ghép đa camera cho vật và tay | lab | không |
| P2 | Lắp rig: 4 camera, giá, cáp đồng bộ, card USB; công cụ thu có đồng bộ phần cứng và checkpoint; hiệu chuẩn; đo độ sâu và thời gian (tầng 2 b, e) | PC | có |
| P3 | Thí nghiệm UR5e (tầng 2a), AprilTag, để-một-camera-ra | PC + UR5e | có |
| P4 | Demo người thật, cờ vật lý; nối sang metric cầm nắm PALM | PC + lab | có |

P0–P1 không chờ phần cứng: chúng chạy song song với việc mua và lắp rig.

## 7. Rủi ro và giấy phép

- Vật bóng, trong suốt hoặc mỏng làm hỏng depth. Lúc đầu giới hạn ở vật đục, có vân; thử FoundationStereo.
- Vật đối xứng làm quay mơ hồ. Báo ADD-S và e_R theo nhóm đối xứng.
- Cầm kiểu nắm cả bàn tay (power grasp) che gần hết ngón kể cả với 4 camera. Khi đó dựa vào ràng buộc không xuyên và mượt theo thời gian, và gắn cờ những khung này.
- **Giấy phép** (đều cho phép nghiên cứu, cấm thương mại hoặc có điều kiện):
  - FoundationPose: NVIDIA Source Code License, chỉ phi thương mại. Riêng bản trên NGC/TAO dùng giấy phép khác.
  - WiLoR: CC-BY-NC-ND theo README, cần xác nhận ở repo chính thức.
  - MANO: không phân phối lại.
  - SAM 3 / SAM 3D: giấy phép riêng của Meta, phải xin quyền tải trên Hugging Face.
