> Tài liệu chép từ workspace gốc (`task_grasp_data/palm/docs/`). Code nằm ở `palm/sim/` của repo này; đường dẫn `recordings/...` là thư mục dữ liệu, không nằm trong repo; các script điều phối (`*.sh`, `*.ps1`) không được phát hành.

# Kiểm chứng trong sim: pose 6DoF của vật và 21 điểm tay

Bắt đầu 26/11/2026, theo yêu cầu của bạn: kiểm chứng trong sim trước, chọn mô hình theo số đo, rồi cho hai mô hình chạy song song ở khoảng 30 fps. Kế hoạch tổng thể ở [01_nhan_thuc_6dof.md](01_nhan_thuc_6dof.md).

## Các lựa chọn đã chốt (26/11/2026)

| Mục | Chốt |
|---|---|
| Dữ liệu | Các đơn vị "giữ" của HOT3D (vật cứng, glb có texture PBR) và ARCTIC (`mesh_tex.obj` + `material.jpg`). Với ARCTIC chỉ lấy các đoạn mà góc khớp gần như không đổi. TACO bị loại vì mesh không có texture. |
| Render | Isaac Sim 6.0.1 RTX trên PC, qua bộ điều phối `isaac_pc.win.orchestrate` (kiểm tra trước khi chạy, theo dõi GPU, dọn dẹp) |
| Mô hình | Chạy trên server 3060 (Ubuntu 24.04, RTX 3060). Bước đo 30 fps cuối cùng chạy trên WSL2 của PC (RTX 5090), khi bạn cài xong WSL2 |
| Tay ghép vào cảnh | MANO lấy từ GT, phủ texture DART |
| Dung lượng | Được xoá trên <server>: `datasets/*/zips` (sau khi kiểm bản đã giải nén) và `contacts/hot3d` |

## Cảnh sim

- **4 camera kiểu D435**, ảnh màu và độ sâu cùng 640×480, 30 fps, K giống D435 (fx = fy ≈ 615 px).
  - Đặt camera ở các phương vị 45°, 135°, 225°, 315° quanh tâm quỹ đạo của đoạn.
  - Mỗi camera cao hơn mặt đỡ 0,45 m và cách tâm quỹ đạo 0,7 m theo phương ngang, nhìn vào tâm quỹ đạo.
  - Vật phải nằm trọn trong khung hình ở mọi khung; nếu không, tăng khoảng cách.
- **Mặt đỡ:** một mặt phẳng có texture, nằm ngay dưới điểm thấp nhất của vật lúc t0. Ánh sáng: dome + đèn chiếu xa, đổi ngẫu nhiên theo đoạn với seed cố định.
- **Mỗi đoạn:** từ t0 − 1,0 s đến t1 + 0,5 s quanh một khoảng cầm. 1 s đầu vật đứng yên, không bị che, dùng để dựng mô hình vật và đo nhiễu nền.
- **Lưu mỗi khung, mỗi camera:**
  - RGB (PNG);
  - độ sâu sạch (uint16, mm);
  - mask instance của vật và của từng tay;
  - pose GT của vật;
  - 21 khớp GT của tay (16 khớp MANO + 5 đầu ngón, theo thứ tự OpenPose).
- **Nhiễu kiểu D435** áp lúc đọc, có seed:
  - σ_z = z²·s/(f_d·B), với s = 0,08, B = 50 mm, f_d ≈ 430 px;
  - mất điểm ở mép có độ sâu nhảy lớn và ở góc nhìn xiên;
  - lỗ ngẫu nhiên;
  - lượng tử 1 mm.

  Có thể chạy cả bản sạch lẫn bản nhiễu mà không phải render lại.
- **Hai lượt render:** (A) chỉ có vật, (B) vật và tay GT. Cùng quỹ đạo, cùng ánh sáng, nên so sánh được theo từng cặp.

## Mục tiêu (bạn có thể chỉnh)

Mọi số đo đều trên ảnh độ sâu có nhiễu kiểu D435, ghép 4 camera, tính trên tất cả các khung của mọi đoạn.

| Mã | Mục tiêu | Ngưỡng đạt |
|---|---|---|
| G1 | Pose vật, không có tay (lượt A) | Trung vị e_t ≤ 3 mm và e_R ≤ 2°; ADD-S trung vị ≤ 4 mm; p95 e_t ≤ 8 mm và e_R ≤ 5°; khung hỏng (e_t > 2 cm hoặc e_R > 15°) ≤ 2 % |
| G2 | Pose vật khi có tay GT (lượt B), phải **tương đương** lượt A | Vẫn đạt ngưỡng G1. Hiệu ghép cặp theo đoạn (B − A) của trung vị e_t ≤ 1 mm và của e_R ≤ 0,5°, xét theo cận trên của khoảng tin cậy bootstrap 95 %. Khung hỏng ≤ 3 % |
| G3 | 21 điểm tay (lượt B) | MPJPE trung vị ≤ 12 mm, p95 ≤ 25 mm; cổ tay trung vị ≤ 10 mm; có kết quả ở ≥ 98 % số khung mà tay hiện trong ≥ 2 camera; đúng trái/phải ≥ 99 % |
| G4 | Hai mô hình chạy song song | Đo cuối trên RTX 5090: ≥ 30 bộ khung/s (4 camera), giữ liên tục 10 phút; độ trễ p95 ≤ 100 ms; không có khung nào bị lệch chỉ số giữa đầu ra vật và đầu ra tay; ở chế độ chạy nhanh vẫn đạt G1–G3. Trên RTX 3060 chỉ báo số đo được |
| ~~G4~~ | **Bỏ (30/11/2026, quyết định của bạn):** demo người và bước xử lý demo đều chạy offline, giai đoạn 2 cũng chạy offline trước, nên không cần đạt 30 fps | – |
| G5 | Vận hành | Mọi lần chạy khởi động và kết thúc sạch: không sót tiến trình, VRAM về mức nền. Chạy lại cùng lệnh thì tự tiếp tục; mỗi lần chạy có log và nhật ký GPU |

**Định nghĩa:**
- e_R là góc geodesic.
- e_t = ‖t̂ − t‖, với t là tâm khung vật.
- ADD-S là trung bình khoảng cách tới điểm gần nhất, trên 2000 điểm lấy trên mặt lưới.
- MPJPE là trung bình 21 khoảng cách khớp, tính trong hệ thế giới. Không căn chỉnh Procrustes; PA-MPJPE chỉ báo kèm.

**Luật chọn mô hình:**
- Trong các mô hình đạt G1 và G2, chọn mô hình chính xác nhất mà vẫn có khả năng đạt G4.
- Nếu hai mô hình hoà nhau, chọn mô hình có giấy phép thoáng hơn hoặc đơn giản hơn.
- Nếu không mô hình nào đạt, báo số thật và nguyên nhân, không nới ngưỡng trừ khi bạn đồng ý.

## Ứng viên

**Pose vật** (mỗi camera một ước lượng, rồi ghép 4 camera bằng mã của mình):
- FoundationPose, chế độ theo dõi. Chạy với hai loại lưới: lưới GT (cận trên) và lưới dựng từ 1 s đầu bằng TSDF có màu (đúng với điều kiện thật).
- Các mô hình khác nếu có mã chạy được: Any6D, Point2Pose, BundleSDF.
- Mốc cổ điển: ICP trên đám mây điểm gộp 4 camera.

**Tay** (21 điểm):
- WiLoR, HaMeR, MediaPipe Hands (đã có bản ONNX chạy GPU trong `ur5e_ros/tools`), RTMPose-hand.
- Ghép đa camera bằng mã của mình: tam giác hoá bền vững, rồi tinh chỉnh theo độ sâu trong mask tay.

## Nhật ký

**26/11/2026, dựng dữ liệu và công cụ**
- **Chọn đoạn** (`palm.sim.select_clips`): tập đầy đủ 396 đoạn (HOT3D 382, ARCTIC 14), tập dev 108 đoạn.
- **Xuất GT** (`palm.sim.export_clips`, chạy trên server 3060): 100/108 đoạn dev hợp lệ, tổng 14.490 khung.
  - 8 đoạn ARCTIC bị bỏ vì coi vật là cứng sẽ sai quá 2 mm (nắp xoay khi dùng).
  - Điểm đầu đoạn được lùi về cửa sổ 25 khung gần nhất mà vật đứng yên (≤ 2 mm, ≤ 1°). 81/100 đoạn tìm được cửa sổ này.
- **Render** (`palm.sim.render_isaac`):
  - Kiểm hình học: chiếu ngược điểm độ sâu bằng K, pose camera và pose GT thì cách mặt lưới 0,2–0,3 mm (trung vị), đúng mức lượng tử. Không có lệch khung.
  - Bản đầu đặt camera cho vừa toàn quỹ đạo, nên khoảng cách trung vị lên tới 1,35 m, không giống rig bàn. Đã sửa: khoảng cách kẹp trong 0,6–0,9 m. Khi vật rời một camera, bước ghép loại camera đó dựa trên mask (vai trò của bộ phân đoạn).
- **Nhiễu D435** (`palm.sim.d435`): độ lệch chuẩn đo được 3,19 mm ở 0,93 m, lý thuyết 3,17 mm.
- **Texture tay DART:**
  - `hand.obj` của DART trùng hoàn toàn với template MANO phải: cùng đỉnh và cùng thứ tự mặt. UV gán thẳng được, kể cả cho tay trái (tra theo tập đỉnh của từng mặt).
  - Dùng 50 texture "basic" (da nâu, trắng, vàng), giấy phép MIT.
- **Môi trường <server>:**
  - `fp` cho FoundationPose (torch 2.8 cu128, build cho sm_86 và sm_120, để dùng lại trên RTX 5090).
  - `hand` cho WiLoR, HaMeR, RTMPose, MediaPipe.

**26/11/2026, lỗi tìm thấy và cách sửa (theo thứ tự gặp)**
1. **Render sai tỉ lệ với 6 asset HOT3D.** Asset có scale 0,001 nằm trên prim gốc của file USD. Khi đặt pose lên chính prim tham chiếu, toàn bộ xform op của prim đó bị xoá, nên vật to gấp 1000 lần.
   - Sửa: tham chiếu asset vào prim con `/World/object/asset`. Render lại 36 đoạn và kiểm lại hình học, đạt 0,3 mm.
2. **Đăng ký một camera không đủ với vật nhỏ ở xa** (khoảng 1.000 pixel): pose bị lật 115°.
   - Sửa: đăng ký đa camera. Mỗi camera cho 5 giả thuyết tốt nhất, chấm từng giả thuyết bằng scorer của FoundationPose trên mọi camera đang thấy vật, chọn giả thuyết tốt nhất rồi tinh chỉnh chung.
3. **Các camera đồng thuận với nhau ngay cả khi pose sai:** chúng được gieo từ cùng một pose ghép, nên bước kiểm bất đồng không kích hoạt.
   - Sửa: kiểm sức khoẻ bằng bóng hình (render pose, so với mask, bỏ phần tay che). Nếu độ khớp dưới 0,65 trong 3 khung liên tiếp thì đăng ký lại; dưới 0,8 thì tinh chỉnh thêm 3 vòng.
4. **Vật chạy nhanh (1–2 m/s, 6 cm mỗi khung) làm bộ theo dõi tụt lại.**
   - Sửa: dự đoán vận tốc không đổi, và căn tâm tịnh tiến theo mask + độ sâu trước khi tinh chỉnh.
   - Thêm chốt chặn: pose nhảy quá 0,15 m trong một khung, hoặc cách tâm rig quá 1,5 m, thì coi là mất dấu.
5. **Vật nhỏ không bao giờ được đăng ký** vì ngưỡng 1.000 pixel ở một camera.
   - Sửa: cho đăng ký khi có một camera đạt ≥ 1.000 pixel, hoặc ít nhất 2 camera đạt ≥ 400 pixel.
6. **Đối xứng:** nhiều vật HOT3D gần đối xứng (lon, chai, hộp, khối puzzle).
   - Sai số có xét đối xứng tính theo nhóm đối xứng hình học dò từ lưới (`rescore_objpose`): lệch trung bình ≤ min(4 mm, 2,5% đường kính), p95 ≤ min(5 mm, 3%), và ≤ 10% quãng dịch chuyển của phép xoay, theo tinh thần MSSD của BOP.
   - Số thô vẫn được báo kèm.
7. **Tay render trông giả:** cụt ở cổ tay, mặt gãy khúc. Bộ dò tay của WiLoR chỉ bắt được 52–63% số tay.
   - Sửa: thêm cẳng tay và pháp tuyến mượt, tỉ lệ bắt tay tăng lên 83%. Render lại toàn bộ lượt B.
8. **Ghép tay đa camera:** 55% các khung sai trên 100 mm là do tráo tay trái với tay phải.
   - Sửa (`mv`): gom cụm theo cổ tay 3D; chọn trái/phải bằng bỏ phiếu kết hợp vị trí hai tay ở khung trước; lần dò bị gán nhầm bên thì chạy lại mô hình đúng bên; chiếu tay 3D sang camera bị sót để dò bù; tam giác hoá từng khớp, khớp nào thiếu thì lấy từ cách nâng 3D.

**Tập khung để chấm:** vật cách tâm rig ≤ 0,45 m (vùng làm việc trên bàn).
- **Tập chính:** ít nhất 2 camera thấy trọn vật (mask không chạm mép ảnh, ≥ 200 pixel).
- **Tập rộng:** ít nhất 2 camera thấy vật, kể cả bị cắt.
- Báo thêm riêng các khung vật chạy ≤ 1 m/s, vì ảnh render chưa có nhoè chuyển động.

## Kết quả (26/11/2026, tập dev 100 đoạn: HOT3D 94 + ARCTIC 6, nhiễu D435, ghép 4 camera)

### G1 và G2: pose vật (FoundationPose v5)

Tập chính gồm khoảng 9.100 khung mỗi lượt. Sai số có xét đối xứng theo định nghĩa chặt (gần MSSD của BOP). Lượt A là chỉ có vật; lượt B có tay GT kèm cẳng tay.

| | e_R trung vị | e_t trung vị | ADD-S trung vị | e_R p95 | e_t p95 | Khung hỏng |
|---|---|---|---|---|---|---|
| Ngưỡng G1 | ≤ 2° | ≤ 3 mm | ≤ 4 mm | ≤ 5° | ≤ 8 mm | ≤ 2 % |
| A, toàn bộ | 0,68° | 0,97 mm | 1,05 mm | 8,2° | 5,2 mm | 3,1 % |
| B, toàn bộ | 1,04° | 1,14 mm | 1,33 mm | 9,0° | 6,9 mm | 4,1 % |
| A, bỏ 5 vật gần đối xứng trục (85 % số khung) | | | | 3,8° | | 0,55 % |
| B, bỏ 5 vật gần đối xứng trục | | | | 4,5° | | 1,1 % |
| ARCTIC (A) | 0,61° | 1,20 mm | | 1,6° | 2,2 mm | 0 % |

Phần đuôi chưa đạt nằm ở 5 vật gần đối xứng quanh trục: mug_patterned, holder_black, dumbbell_5lb, spoon_wooden, bottle_mustard. Ở các vật này hình dáng vẫn khớp (ADD-S trung vị 1,1–2,3 mm), nhưng góc xoay quanh trục không xác định được khi chi tiết phân biệt (quai cốc, nhãn chai, mặt lõm của thìa) bị che hoặc quá nhỏ trong ảnh. Đây là giới hạn của dữ liệu quan sát được, không phải lỗi ghép.

**G2**, so cặp B − A trên cùng các khung, theo trung vị của hiệu từng đoạn (97 đoạn), khoảng tin cậy bootstrap 95 %:

| | Hiệu B − A | CI95 | Ngưỡng | Kết luận |
|---|---|---|---|---|
| e_t | +0,12 mm | [0,09; 0,21] | ≤ 1 mm | đạt |
| e_R | +0,31° | [0,23; 0,48] | ≤ 0,5° | đạt |
| Khung hỏng ở B | 4,2 % | | ≤ 3 % | chưa đạt |

81 % số đoạn có hiệu e_t ≤ 1 mm. Nếu lấy trung bình thay cho trung vị thì kết quả bị chi phối bởi vài đoạn chỉ có 1–4 khung được chấm, nên báo theo trung vị.

### G3: 21 điểm tay (lượt B)

Đã loại 589 khung có hơn 30 % đỉnh bàn tay GT nằm dưới mặt đỡ nhân tạo (tay xuyên qua bàn, chỉ xảy ra trong sim). Kết quả chấm trên 5.754 khung còn lại.

| Phương pháp | Có kết quả | MPJPE trung vị | MPJPE p95 | Cổ tay | G3 |
|---|---|---|---|---|---|
| Ngưỡng | ≥ 98 % | ≤ 12 mm | ≤ 25 mm | ≤ 10 mm | |
| **WiLoR + ghép đa camera (`mv`), offline** | 98,4 % | 7,3 mm | 21,6 mm | 7,4 mm | **đạt** |
| HaMeR + `mv` | 98,4 % | 8,3 mm | 26,5 mm | 8,3 mm | p95 vượt |
| RTMPose + tam giác hoá | 75 % | 8,2 mm | 15,9 mm | 10,3 mm | thiếu kết quả, cổ tay |
| MediaPipe | 60 % | 378 mm | | | hỏng |
| WiLoR thời gian thực, 2 camera mỗi tay, dò lại tay thiếu ngay | 98,9 % | 8,5 mm | 26,3 mm | 8,5 mm | p95 vượt nhẹ |
| WiLoR thời gian thực, 3 camera mỗi tay, dò lại tay thiếu mỗi 5 khung (~31 ms/khung trên 5090) | 96,6 % | 7,9 mm | 22,7 mm | 8,1 mm | thiếu 1,4 điểm tỉ lệ có kết quả |

**Chọn: WiLoR** (giấy phép CC-BY-NC-ND, phi thương mại).

### G4: tốc độ

- **Chỉ phần tay, RTX 5090:**
  - 2 camera mỗi tay: trung vị 38,5 fps, trung bình 32,2 fps.
  - 3 camera mỗi tay: 33,8 / 28,2 fps.
- **Hai tiến trình song song trên RTX 3060** (server 3060): 7,4 fps, không khung nào lệch chỉ số giữa vật và tay. Phần tay chiếm 110 ms mỗi khung; một card 3060 không đủ cho 4 camera.
- **RTX 5090, chạy thẳng trên Windows (không cần WSL2)** — xem mục "G4 trên Windows" bên dưới.

#### G4 trên Windows (PC, RTX 5090, 26/11/2026)

**Dựng FoundationPose trên Windows:**
- Chỉ nvdiffrast cần biên dịch CUDA: VS 2022 Build Tools cộng CUDA 12.8 lấy từ conda-forge, xem `win/setup_fp_win.ps1`.
- `mycpp` (C++) được thay bằng [`win/mycpp.py`](../palm/sim/win/mycpp.py), kết quả trùng bản C++ trên 5 trường hợp thử.
- Trên ảnh tổng hợp, kết quả trùng Linux tới 0,01 mm (ADD-S 1,61 so với 1,62 mm).

**Vì sao Windows chậm** (driver WDDM; WSL2 cũng đi qua WDDM nên không tránh được):
- Khởi chạy một kernel đắt hơn Linux khoảng 1,7 lần; đồng bộ và chép CPU↔GPU đắt hơn 2–4 lần.
- Hai tiến trình dùng chung GPU phải chia lượt, tốn thêm khoảng 18 ms mỗi khung.
- Hai CUDA stream trong cùng một tiến trình cũng không chạy chồng lên nhau, kể cả khi đặt ưu tiên stream.
- Vì vậy chạy tuần tự trong một luồng là nhanh nhất.

**Cách gỡ: CUDA graph cho cả hai mô hình.** Kết quả trùng chạy thường, kiểm bằng các script `check_*`.
- WiLoR: lượt chạy thuận theo lô 1–16 hộp ([`wilor_graph.py`](../palm/sim/wilor_graph.py)). Vá hai chỗ chỉ số list trong WiLoR, và thay một hàm smplx lúc chạy.
- YOLO: mạng chạy bằng graph, còn tiền xử lý và hậu xử lý vẫn dùng hàm của ultralytics.
- FoundationPose (`fp_multi.GraphRefiner`): mỗi vòng refine = graph A, rồi `rasterize` chạy thường, rồi graph B.
  - Chỉ khác bản gốc ở phép nghịch đảo 3×3 dạng đóng: lệch trung vị 0,002 mm, tối đa 0,3 mm.
  - Khi bản gốc cũng dùng nghịch đảo dạng đóng thì hai bên trùng nhau hoàn toàn.
- Bộ lọc độ sâu chạy theo lô 4 camera trong 2 lần khởi chạy kernel, kết quả giống hệt bản gốc.

| `rt_bench`, đoạn `hot3d__P0003_1fa0bb65__4`, camera 30 fps | fps đầu ra | vật (ms) | tay (ms) | Lệch chỉ số |
|---|---|---|---|---|
| v0: 2 tiến trình (`palm_fp` + `palm_hand`) | 13,4 | 53,5 | 57,3 | 0 |
| v1: + graph WiLoR | 12,4 | 57,5 | 26,9 | 0 |
| v2: 1 tiến trình, 2 luồng / 2 stream | 13,7 | 53,6 | 30,0 | 0 |
| v3: 1 luồng tuần tự | 16,2 | 29,1 | 19,5 | 0 |
| v5: tuần tự + graph vật và tay | 27,6 | 10,0 | 18,5 (khung dò ~85) | 0 |
| v8: + graph YOLO, WiLoR theo lô tới 16 hộp; dò đồng bộ, mỗi 15 khung | 28,1 | 9,0 | 18,5 | 0 |
| v8: dò đồng bộ, mỗi 30 khung | 29,0 | 8,6 | 18,5 | 0 |
| v8: dò chạy nền, mỗi 15 khung | 29,1 | 8,5 | 18,4 | 0 |
| v8: **dò chạy nền, mỗi 30 khung** | **29,5** | 8,5 | 18,5 | 0 |

**Về các lượt v8:**
- Đều đo khi GPU rảnh. Hai lượt đo xen giữa (v6, v7) bị bỏ vì có tiến trình khác chạy cùng lúc, chiếm GPU khoảng 22%.
- Cả bốn cấu hình có tỉ lệ bám được vật 100%, độ trễ p50 khoảng 28–29 ms.
- Tỉ lệ khung camera bị bỏ từ 6,3% (đồng bộ, mỗi 15 khung) xuống 1,6% (chạy nền, mỗi 30 khung).

**G3 của các cấu hình tay thời gian thực** (lượt B, 5.754 khung, bố trí camera cũ):

| Cấu hình | Có kết quả | MPJPE trung vị / p95 | Cổ tay | fps |
|---|---|---|---|---|
| WiLoR offline | 98,4% | 7,3 / 21,6 mm | 7,4 mm | – |
| Dò đồng bộ, mỗi 15 khung | 96,6% | 7,9 / 22,7 mm | 8,1 mm | 28,1 |
| **Dò đồng bộ, mỗi 30 khung (chọn)** | 96,2% | 8,0 / 23,6 mm | 8,1 mm | **29,0** |
| Dò chạy nền, mỗi 15 khung (độ trễ 2 khung) | 94,2% | 8,2 / 139 mm | 8,3 mm | 29,1 |
| Dò chạy nền, mỗi 30 khung | 94,2% | 8,1 / 69 mm | 8,3 mm | 29,5 |

- **Bỏ dò chạy nền:** p95 vọt lên vì kết quả dò đến trễ, và tay đang theo vết không còn được dò lại định kỳ.
- CUDA graph cho WiLoR và YOLO cho kết quả trùng từng bit: các đoạn đã chạy của `g_d15` trùng `rt3`.

**Dò chạy nền** (`hand_rt`, `det_delay`, tùy chọn, mặc định tắt):
- Khi còn ít nhất một tay đang theo vết, việc dò (YOLO, WiLoR, ghép đa camera) chạy ở một luồng riêng. Luồng này có bộ đệm graph và CUDA stream riêng, nên khung hiện tại không phải chờ.
- Kết quả dò chỉ dùng để bắt lại tay đang mất. Tay đang theo vết thì giữ nguyên.
- Nếu cả hai tay đều mất thì dò đồng bộ như cũ.
- Khi đánh giá G3 offline, chế độ này được mô phỏng bằng độ trễ cố định 2 khung.

**Độ chính xác của cấu hình thời gian thực** (lượt B, 2 vòng refine, chạy theo lô, CUDA graph, Linux/3060, [`compare_runs.py`](../palm/sim/compare_runs.py)). So cặp với v5 gốc trên cùng khung:

| B, tập chính, 96 đoạn | e_R trung vị | e_t trung vị | ADD-S | e_R p95 | e_t p95 | Hỏng | Hỏng (bỏ 5 vật) |
|---|---|---|---|---|---|---|---|
| v5 gốc (từng camera, chạy thường) | 1,05° | 1,13 mm | 1,33 mm | 9,1° | 7,0 mm | 4,2% | 1,2% |
| Theo lô + CUDA graph, 2 vòng | 1,06° | 1,12 mm | 1,33 mm | 8,0° | 6,4 mm | 3,9% | 1,5% |
| Theo lô + CUDA graph, 1 vòng | 1,05° | 1,17 mm | 1,34 mm | 16,5° | 7,7 mm | 5,5% | 2,9% |

- **Theo lô + CUDA graph so với v5:** hiệu trung vị từng đoạn là e_t −0,002 mm (CI [−0,009; 0,007]) và e_R 0,00°. 90% số đoạn lệch không quá 0,5 mm. Vậy cấu hình thời gian thực không làm giảm độ chính xác.
- **1 vòng so với 2 vòng (cùng chạy theo lô):** e_t +0,03 mm, CI [0,016; 0,057]. e_R p95 tăng gấp đôi, tỉ lệ hỏng khi bỏ 5 vật tăng từ 1,5% lên 2,9%. Phần đuôi xấu đi là do số vòng, không phải do chạy theo lô. Vì vậy giữ 2 vòng.
- 1 đoạn (`hot3d__P0003_5f939a5a__3`) hết bộ nhớ trên card 12 GB của 3060. Trên 5090 thì không gặp.

**Lưu ý về độ tin cậy:** các con số G1 ở trên đều đo với mask GT của renderer ở mọi khung (`health`, `recenter`, `vis=mask`). Cấu hình thời gian thực không dùng mask sau bước khởi tạo, và độ chính xác của đúng cấu hình đó chưa được chấm (việc P1 trong danh sách đề xuất).

### Lưới dựng lại thay cho lưới GT (onboarding thật, lượt A)

Ở rig thật không có lưới CAD của vật, nên lưới phải dựng từ RGB-D 4 camera trong lúc vật còn đứng yên ở đầu đoạn.

**Cách dựng (`--mesh recon`):**
1. Gộp điểm có màu trong mask của 4 camera, trên 5 khung tĩnh đầu tiên.
2. Lọc nhiễu, ước lượng pháp tuyến.
3. Dựng mặt bằng Poisson (depth 8).
4. Cắt bỏ phần mật độ thấp, cắt theo hộp bao của các điểm.
5. Giảm lưới xuống ≤ 30k mặt.

TSDF của Open3D 0.20 trả về lưới rỗng nên không dùng. Mặt dựng lại cách mặt GT 1,4–2,3 mm (trung vị). Mặt đáy chạm giá đỡ thì không camera nào thấy.

**Quy ước chấm:** hệ của lưới dựng lại là hệ thế giới ở khung đầu, gốc đặt ở tâm lưới. Để chấm tuyệt đối, nối với hệ vật GT bằng T_rec←obj = C0⁻¹·G(0). Sai số tuyệt đối vì vậy gồm cả độ lệch cố định giữa gốc lưới dựng lại và gốc lưới GT. Độ lệch này không ảnh hưởng tới việc đo chuyển động của vật.

**Sai số tuyệt đối** (98/100 đoạn chạy được, 2 đoạn lỗi):

| Lượt A, tập chính | e_R trung vị | e_t trung vị | ADD-S trung vị | e_R p95 | e_t p95 | Khung hỏng |
|---|---|---|---|---|---|---|
| Lưới GT | 0,68° | 0,97 mm | 1,05 mm | 8,2° | 5,2 mm | 3,1 % |
| Lưới dựng lại | 1,33° | 3,21 mm | 2,51 mm | 9,8° | 8,8 mm | 4,0 % |
| Lưới dựng lại, bỏ 5 vật gần đối xứng trục | | | | 8,3° | | 2,7 % |

**Sai số chuyển động so với khung đầu.** Đây là đại lượng pipeline cần: chuyển động của vật so với vị trí ban đầu. Ký hiệu:
- D_p = T(t)·T(0)⁻¹ là chuyển động ước lượng, D_g là chuyển động GT.
- Các điểm của vật ở khung đầu, trong hệ thế giới, được dời bằng D_p và bằng D_g, rồi so khoảng cách.

Độ lệch cố định của gốc lưới triệt tiêu trong phép này. Cũng không có đòn bẩy theo khoảng cách tới gốc hệ thế giới (`dt_rel` trong npz có đòn bẩy đó nên không dùng).

| Tập chính | Dịch tâm vật trung vị / p95 | ADD tương đối trung vị / p95 | ADD-S tương đối trung vị / p95 | ADD ≤ 5 mm |
|---|---|---|---|---|
| Lưới GT | 0,82 / 22,1 mm | 1,08 / 56,9 mm | 1,01 / 10,9 mm | 89 % |
| Lưới dựng lại | 1,16 / 14,8 mm | 1,63 / 39,3 mm | 1,46 / 8,7 mm | 82 % |
| Lưới GT, bỏ 5 vật | 0,80 / 5,9 mm | 1,04 / 7,0 mm | 0,97 / 3,6 mm | 94 % |
| Lưới dựng lại, bỏ 5 vật | 1,22 / 9,3 mm | 1,70 / 14,5 mm | 1,50 / 6,8 mm | 82 % |

**Kết luận:**
- Phần lớn khoảng cách 3,2 mm so với 1,0 mm ở sai số tịnh tiến tuyệt đối là độ lệch gốc lưới cố định.
- Đo theo chuyển động, lưới dựng lại chỉ kém lưới GT khoảng 0,4–0,6 mm ở trung vị.
- Phần đuôi rộng gấp khoảng 2 lần: ADD-S p95 6,8 mm so với 3,6 mm khi bỏ 5 vật.
- Như vậy FoundationPose vẫn dùng được khi không có lưới CAD.
- Hướng cải thiện phần đuôi: dựng lưới từ nhiều tư thế của vật (khi người lật vật), hoặc dùng mô hình dựng lưới có học (ví dụ BundleSDF).

## Giai đoạn 27/11/2026: rig 4 D435 cố định, vật model-free, khớp MANO bằng RGB-D

**Quyết định của bạn (27/11):**
- Khớp MANO bằng RGB-D chạy offline trước, đưa vào vòng thời gian thực sau.
- Scale lên toàn bộ đoạn task với rig mới, báo riêng tập dev và tập test.
- Nhận diện vật cần tương tác bằng Grounded-SAM 2 (tên vật + vật tay sẽ chạm).
- Pose vật model-free: chỉ dùng lưới dựng từ các khung tĩnh đầu + FoundationPose.
- Thêm 3 vật gây nhiễu vào cảnh.

### Khớp MANO bằng RGB-D (`palm/sim/fit_mano.py`)

**Cách làm (offline, mỗi tay tối ưu chung cả đoạn):**
- Khởi tạo khớp ngón và hình dáng tay (β) từ tham số MANO của WiLoR, lấy ở camera thấy tay lớn nhất. Tay trái lật gương tham số.
- Quay gốc và dịch: Kabsch từ khớp MANO tới 21 khớp ghép 4 camera.
- Hàm mục tiêu:
  - 21 điểm 2D WiLoR ở các camera thành viên;
  - point cloud D435 quanh tay → mặt MANO (điểm–mặt phẳng). Điểm tay lấy trong hộp chiếu và cách lưới khởi tạo ≤ 3 cm, **không dùng mask GT**;
  - ràng buộc không gian trống;
  - prior khớp/β theo WiLoR; gia tốc khớp theo thời gian.
- Chấm: MPJPE / PVE so với GT của HOT3D, cùng tập khung như G3.

**Lỗi phát hiện và sửa: "tay ma" khi ghép 2 camera.**
- Một camera nhận nhầm tay trái thành tay phải, rồi được ghép với tay phải thật ở camera khác. Hai tia "giao" nhau ở một chỗ trống → tay lệch khoảng 225 mm suốt 28 khung.
- Depth phát hiện được ngay: 100 % khớp của tay ma nằm trước mặt đo được (camera nhìn xuyên qua). Với tay GT, tỉ lệ này là 0 %.
- Sửa: `eval_hand.mv_hands(..., free_gate=0.5)` loại cặp camera hoặc lần dò lại có > 50 % khớp vi phạm không gian trống (lề 3 cm). Mặc định vẫn tắt, nên các số cũ không đổi.

**Kết quả trên 2 đoạn rig (cốc trắng, bình cà phê; 354 khung-tay, stride 1):**

| Biến thể | MPJPE trung vị / p95 | Cổ tay | PVE trung vị / p95 | Khung > 50 mm |
|---|---|---|---|---|
| WiLoR ghép 4 camera (mv) | 7,8 / 96,1 mm | 12,2 | – | 5,4 % |
| mv + lọc không gian trống | 7,8 / 12,5 | 11,2 | – | 1,7 % |
| + khớp MANO, chỉ 2D | 6,0 / 10,1 | 5,5 | 6,0 / 10,1 | 1,1 % |
| **+ point cloud (không mask GT)** | **4,6 / 9,4** | **3,1** | **4,4 / 8,9** | 1,1 % |
| + không gian trống | 4,7 / 9,2 | 3,1 | 4,4 / 8,8 | 1,1 % |
| Cận trên: điểm tay lấy bằng mask GT | 4,4 / 8,9 | 2,4 | 4,1 / 8,4 | 1,1 % |

- So cặp MPJPE (point cloud − mv): −2,9 mm, khoảng tin cậy 95 % [−3,5; −2,4] (bootstrap theo khối 10 khung).
- Bản không dùng mask chỉ kém cận trên khoảng 0,3 mm.
- **Lưu ý:** tay trong sim chính là lưới MANO, nên việc khớp MANO vào point cloud có lợi thế "sân nhà". Ngoài thực tế, bề mặt tay khác MANO, nên mức lợi sẽ nhỏ hơn. Cần kiểm lại khi có dữ liệu thật.

### Chọn đoạn cho rig (`palm/sim/rig_select.py`)

- Cảnh chỉ tịnh tiến; mặt đỡ ở `table_z`. Có 2 cách đặt: vật khung 0 ở `work_center`, hoặc tâm quỹ đạo ở `work_center`.
- HOT3D: người mang vật đi quanh phòng (nâng cao 40–100 cm, mang xa 60–150 cm), nên nhiều đoạn ra khỏi vùng bàn của rig.
- Đoạn được **cắt tại lúc vật rời vùng nhìn**: lần đầu có ≥ 5 khung liên tiếp mà dưới 2 camera thấy trọn vật.
- Giữ đoạn nếu dài ≥ 60 khung và còn ≥ 30 khung sau lúc bắt đầu tương tác. Mốc tương tác lấy sớm hơn giữa lúc bắt đầu cầm và lúc vật dịch > 1 cm, vì có 44 đoạn tay kia đã cầm trước.
- Kết quả: **201 / 388 đoạn** (dev 53, test 148), 25,6 nghìn khung; 124 đoạn nguyên, 77 đoạn cắt.

### Vật gây nhiễu (`palm/sim/place_distractors.py`)

- 3 vật HOT3D tĩnh trên bàn, tư thế nằm ổn định (trimesh), cách quỹ đạo vật đích, tay và cẳng tay ≥ 3 cm.
- Ưu tiên 1 vật cùng loại: 117 / 201 đoạn có vật cùng loại.
- Render: `A_rigd`, `B_rigd` (mask 7/8/9 = vật nhiễu). Bản không vật nhiễu: `A_rigf`, `B_rigf`.

### Scale lên 201 đoạn rig (có 3 vật nhiễu): tay

- `B_rigd`, 20.541 khung-tay chấm được, chạy trên PC: quan sát 49 phút, khớp 60 phút. Lệnh: `palm/sim/run_rigd_pc.sh`.
- Các tham số chỉnh trên 2 đoạn dev được giữ nguyên.

| Biến thể | Tập | Phát hiện | MPJPE trung vị / p95 | Cổ tay | PVE trung vị / p95 | Khung > 50 mm | So cặp với mv, KTC 95 % |
|---|---|---|---|---|---|---|---|
| mv + lọc không gian trống | tất cả | 99,6 % | 8,0 / 22,7 mm | 7,8 | – | 1,9 % | – |
| + MANO, chỉ 2D | tất cả | 99,6 % | 6,8 / 17,9 | 6,9 | 6,7 / 18,1 | 1,7 % | −0,85 [−0,91; −0,80] |
| **+ point cloud** | tất cả | 99,6 % | **4,9 / 13,9** | **3,9** | **4,7 / 13,6** | 1,7 % | **−2,48 [−2,57; −2,40]** |
| + point cloud | dev (53) | 99,9 % | 4,9 / 13,5 | 4,1 | 4,6 / 13,0 | 1,9 % | −2,38 [−2,53; −2,23] |
| + point cloud | test (148) | 99,5 % | 5,0 / 14,1 | 3,8 | 4,7 / 13,9 | 1,6 % | −2,52 [−2,62; −2,42] |

- Dev và test gần như bằng nhau, nên không có dấu hiệu chỉnh quá khớp.
- Khung chỉ có 2 camera thấy tay là khó nhất: point cloud cho MPJPE 5,4 / 35,4 mm, khung > 50 mm 4,2 %.
- Có 1 đoạn (`hot3d__P0001_15c4300c__1`) không phát hiện được tay nào: tay chủ yếu ngoài khung nhìn, và nhỏ (300–1.100 px).

### Scale lên 201 đoạn: nhận diện vật đích (`palm/sim/target_id.py`, tổng hợp bằng `palm/sim/agg_tid.py`)

Lượt A (chỉ vật + 3 vật nhiễu), chỉ chấm đúng/sai theo khung đầu:

| Cách chọn | Tất cả (201) | dev | test | Có vật nhiễu cùng loại (117) | Vật nhiễu khác loại (84) |
|---|---|---|---|---|---|
| Chỉ tên (điểm text Grounding DINO cao nhất) | 65,7 % [59,7; 71,6] | 73,6 % | 62,8 % | 53,0 % | 83,3 % |
| Tên + tay **GT** chạm (gỡ lỗi, không phải pipeline) | 96,0 % [93,0; 98,5] | 96,2 % | 95,9 % | 95,7 % | 96,4 % |

- **Chỉ tên:** mọi ca sai đều là chọn vật nhiễu. Vật nhiễu cùng loại (ví dụ chai BBQ cạnh chai ketchup) gần như hoà điểm text.
- **Tên + tay GT chạm:** 7 trong 8 ca sai còn lại là do vật đích không có trong tập giả thuyết. Grounding DINO không đề xuất được vật đúng (kính `aria_small`, `dino_toy`, `bottle_mustard`, `carton_milk`). Tỉ lệ có vật GT trong giả thuyết là 96,5 %, nên đây là trần của bộ đề xuất hiện tại.

### Scale lên 201 đoạn: pose vật model-free, cận trên mask GT (`A_rigd_recon_gtm`, tổng hợp bằng `palm/sim/agg_rel.py`)

**Chỉ số mới: ADD(-S)-rel theo quy ước LINEMOD.**
- Vật đối xứng hình học dùng ADD-S, vật còn lại dùng ADD.
- Đối xứng xác định trên lưới GT, chỉ để chấm: thử quay 30–330° quanh 3 trục chính. Phép quay được coi là đối xứng nếu khoảng cách điểm gần nhất trung bình, trừ mức nhiễu lấy mẫu, < 0,5 % đường kính.
- Kết quả: 109 / 201 đoạn là vật đối xứng (lon, đĩa, bát, chai, hộp, bút…). Cốc có quai, `dino_toy`, `aria_small`, ketchup, kéo được đánh dấu không đối xứng.
- Cache tại `eval_obj/sym_geo.json`.
- Vẫn báo ADD-rel chặt song song.

Khung vật đang di chuyển:

| Nhóm | Số đoạn | ADD-rel trung vị | ADD(-S)-rel trung vị [KTC 95 %] | ADD(-S) p95 | ≤ 10 mm | > 20 mm (ADD → ADD(-S)) |
|---|---|---|---|---|---|---|
| Tất cả | 201 | 1,97 mm | **1,77 [1,61; 2,00]** | 40,6 | 89,3 % | 13,5 % → 8,4 % |
| dev | 53 | 1,79 | 1,57 | 7,5 | 95,8 % | 8,1 % → 3,4 % |
| test | 148 | 2,06 | 1,87 | 47,8 | 86,6 % | 15,7 % → 10,4 % |
| Vật đối xứng | 109 | 2,17 | 1,74 | 7,7 | 94,3 % | 15,8 % → 4,2 % |
| Vật không đối xứng | 92 | 1,81 | 1,81 | 56,7 | 85,3 % | 11,7 % |

- Mất khung: 0,9 %.
- Trung vị khoảng 2 mm, tương đương bản cũ trước rig.
  - Bản cũ: `A_recon_d435_v5`, 98 đoạn dev, không vật nhiễu, chấm lại bằng cùng script. Khung đang di chuyển: ADD(-S)-rel trung vị 1,86 mm, > 20 mm 6,8 %.
  - Phần đuôi của bản mới nặng hơn một chút: 8,4 % so với 6,8 %. Hai tập đoạn và cách đặt camera khác nhau, nên đây không phải so cặp. Nguyên nhân chưa tách được.
- **Phần đuôi:** 22 đoạn có > 20 % khung sai > 20 mm.
  - Chúng tập trung ở `puzzle_toy` (5 đoạn), `aria_small` (4), `mug_patterned` (3), `dino_toy` (2) và `spatula_red` (2). Đây là các vật gần đối xứng nhưng không đối xứng thật, hoặc có phần mảnh.
  - Bộ bám nhảy sang tư thế gần giống, dR p95 lên tới 143°.
  - Đây là giới hạn của bộ bám pose với lưới dựng lại. Không phải lỗi mask (đang dùng mask GT) và không phải do tay che (lượt A không có tay).

### Nhận diện ở lượt B (ảnh có tay): lỗi phát hiện và luật chốt

Lượt B, luật cũ, tay dự đoán: chỉ đúng **82,6 %** trên 201 đoạn, trong khi lượt A dùng tay GT đúng 96 %. Gỡ lỗi bằng cách đọc thành phần nhãn GT của mask đã chọn (chỉ để gỡ lỗi):
- **Chọn nhầm chính bàn tay hoặc cẳng tay (15 đoạn).** Grounding DINO với câu "object." đề xuất cả tay người, và tay thì luôn "bị chạm". Ngoài thực tế cũng sẽ gặp lỗi này.
- **Cái chạm giả.** Tay dự đoán lệch trong 1–2 khung, bị tính là chạm vào vật nhiễu hoặc một mảng nền. Ví dụ: tay dự đoán cách vật nhiễu 0,2 cm, trong khi tay GT cách 6,6 cm.
- **Thiếu tay ở khung 0.** Tay ở mép ảnh, nên chỉ được khớp từ khung 1–3, và bộ lọc tay không chạy.
- **Cùng tay dự đoán, lượt A (không có tay trong ảnh) đúng 92/98 đoạn**, xấp xỉ tay GT (94/98). Vậy lỗi đến từ việc ảnh có tay, không phải từ tay dự đoán.

**Luật chốt** (`target_id.py`):
- `--hand_filter`, chỉ bật cho ảnh có tay: chiếu ngược mask ứng viên theo depth, rồi kiểm trong 3D theo bề mặt MANO dự đoán ở khung 0 (cộng ống cẳng tay làm dày).
  - Bỏ ứng viên có > 50 % điểm cách tay < 1 cm.
  - Cắt các điểm đó khỏi ứng viên còn lại.
  - Kiểm 3D nên đúng cả khi tay nằm sau vật.
  - Thiếu tay ở khung 0 thì lấy khung gần nhất trong 10 khung, nới bán kính 2 mm cho mỗi khung lệch.
- **Chạm phải kéo dài ≥ 3 khung liên tiếp** (`TOUCH_RUN`).
- Lưu tập giả thuyết của từng đoạn (tâm, điểm text, 1.000 điểm, camera) trong npz, để đổi luật chọn thì chấm lại được offline.

**Chọn cấu hình trên tập dev (53 đoạn, chỉ nhận diện):**

| Biến thể lượt B | Đúng | GT có trong giả thuyết |
|---|---|---|
| Luật cũ | 44 / 53 | 52 |
| Lọc tay 3D 2 cm + chạm ≥ 3 khung | 48 | 50 (mất bút và tạ đang cầm) |
| **Lọc tay 3D 1 cm + chạm ≥ 3 khung (chốt)** | **48** | **52** |
| + lọc tay 2D (GDINO "hand." + SAM 2) | 43 | 47 (GDINO gọi đĩa, bình hoa, cốc, chai là "hand") |

- Cùng luật mới, lượt A trên dev đúng 49/53. Luật cũ với tay GT là 51/53.
- **Lưu ý phương pháp:** lỗi "chọn nhầm tay" được nhận ra khi xem các ca sai trên toàn bộ 201 đoạn, gồm cả test. Cách sửa là sửa lỗi tổng quát, các ngưỡng đặt trước; chỉ việc chọn giữa các biến thể ở bảng trên là làm trên dev. Ngưỡng 1 cm được chọn vì giữ được vật đang cầm, không phải vì cho số cao hơn: trên dev, 1 cm và 2 cm cùng 48/53. Số trên test vì vậy không hoàn toàn "mù".
- **Thử thêm trên 60 đoạn lượt B** (35 đang sai + 25 đang đúng), với bộ lọc 2 cm, chưa có luật chạm 3 khung: sửa được 14/35 ca sai, 25/25 ca đúng vẫn đúng.

**Lỗi môi trường đã sửa:**
- SAM 2 video trên Windows giữ đỉnh bộ nhớ cam kết, tăng theo đoạn dài nhất (17 → 52 GB). Không sửa thì vỡ ở trần khoảng 120 GB. Cách sửa: `--max_commit_gb 24` cho thoát mã 75, chuỗi tự chạy lại từ checkpoint. Trên Linux bộ nhớ đứng ở khoảng 4 GB.
- `eval_objpose` giữ `--data` tương đối, rồi `fp_env` đổi thư mục làm việc, nên tìm ra 0 đoạn. Giờ chuyển sang đường dẫn tuyệt đối trước khi đổi.

> **CẢNH BÁO (29/11/2026): cảnh sim của các chuỗi HOT3D Quest bị xoay 90°.**
> - HOT3D dùng trục lên khác nhau theo thiết bị: Aria là +z, Quest 3 là +y. Kiểm bằng quỹ đạo kính so với vị trí vật, trên 64 chuỗi.
> - Bộ đọc `contactsim.datasets.hot3d_load` coi mọi chuỗi là z-up. Vì vậy 156 / 199 đoạn HOT3D của rig được dựng nằm nghiêng: vật đi xuống trung vị 20,6 cm thay vì đi lên; tay có trung vị 55 % bề mặt nằm dưới mặt bàn giả.
> - Xoay các đoạn Quest về z-up thì vật đi lên 22,9 cm, tay dưới mặt bàn còn 1,8 %.
> - Các số bên dưới là phép đo đúng trên ảnh đã render, nhưng cảnh không thực tế với 78 % số đoạn. Đoạn Quest có phần đuôi lỗi nặng hơn Aria:
>   - tay > 50 mm: 2,8 % so với 0,2 %;
>   - vật lượt B mask dự đoán, tỉ lệ khung > 20 mm (trung bình theo đoạn): 17,0 % so với 11,2 %.
> - Cần xuất lại, chọn đoạn lại, render và chạy lại toàn bộ trước khi kết luận. Phân tích "khung chỉ có 2 camera" cũng phải làm lại.

### Kết quả chốt 201 đoạn (27/11/2026): nhận diện v2 + pose vật model-free với mask dự đoán

Chuỗi chạy: `palm/sim/run_rigd_pc2.sh` (PC: nhận diện A, B; vật B) và `palm/sim/obj_A_pred_v2.sh` (<server>: vật A).
Tổng hợp: `agg_tid.py` cho nhận diện; `agg_rel.py` cho vật (`eval_obj/agg_A_final.json`, `eval_obj/agg_B_final.json`).

**Nhận diện vật đích (luật chốt v2), đúng theo khung đầu:**

| Lượt | Tất cả (201) [KTC 95 %] | dev (53) | test (148) | Vật nhiễu cùng loại (117) | GT có trong giả thuyết | IoU mask trung vị (cả đoạn) |
|---|---|---|---|---|---|---|
| A (không tay) | **93,5 % [90,0; 97,0]** | 92,5 % | 93,9 % | 93,2 % | 96,5 % | 0,959 |
| B (có tay, `--hand_filter`) | **90,0 % [86,1; 94,0]** | 90,6 % | 89,9 % | 91,5 % | 96,5 % | 0,948 |
| B, luật cũ (so sánh) | 82,6 % [77,1; 87,6] | 83,0 % | 82,4 % | 83,8 % | 97,0 % | 0,947 |

**Pose vật so với vị trí ban đầu, khung vật đang di chuyển, ADD(-S)-rel:**

| Lượt | Mask | Đoạn | Trung vị [KTC 95 %] | p95 | ≤ 10 mm | > 20 mm | Mất khung |
|---|---|---|---|---|---|---|---|
| A (không tay) | GT (cận trên) | 201 | 1,77 [1,61; 2,00] mm | 40,6 | 89,3 % | 8,4 % | 0,9 % |
| A | dự đoán | 201 | 2,26 [2,02; 2,70] | 109,5 | 79,3 % | 17,7 % | 2,4 % |
| A | dự đoán, đoạn nhận đúng | 188 | 2,14 [1,92; 2,52] | 75,6 | 83,0 % | 14,1 % | 2,5 % |
| B (có tay) | GT (cận trên) | 201 | 2,15 [1,97; 2,40] | 46,3 | 86,1 % | 9,4 % | 0,8 % |
| B | dự đoán | 201 | 2,72 [2,42; 3,54] | 200,6 | 70,5 % | 25,1 % | 2,9 % |
| B | dự đoán, đoạn nhận đúng | 181 | 2,42 [2,16; 2,91] | 119,3 | 77,9 % | 18,4 % | 2,6 % |

- dev / test, B dự đoán: 3,21 / 2,59 mm, > 20 mm 28,9 % / 23,5 %. A dự đoán: 2,18 / 2,30 mm, 11,2 % / 20,4 %.
- Vật đối xứng / không đối xứng, B dự đoán: 2,29 / 3,78 mm, > 20 mm 15,1 % / 32,9 %.
- Đoạn nhận sai vật (A 13, B 20): trung vị khoảng 84–100 mm, đúng như kỳ vọng vì đang bám vật khác.

**So ghép cặp theo đoạn** (trung vị của hiệu trung vị ADD(-S)-rel mỗi đoạn; trung bình của hiệu tỉ lệ khung > 20 mm; KTC bootstrap 95 %):

| So sánh | Hiệu trung vị theo đoạn | Hiệu trung bình tỉ lệ > 20 mm |
|---|---|---|
| Tay che: B − A, cùng mask GT (201) | +0,17 mm [0,12; 0,27] | +0,8 điểm % [−0,4; 2,0] |
| Mask dự đoán − GT, lượt A, nhận đúng (188) | +0,05 mm [0,04; 0,08] | +4,2 điểm % [2,3; 6,6] |
| Mask dự đoán − GT, lượt B, nhận đúng (181) | +0,06 mm [0,04; 0,12] | +6,1 điểm % [3,6; 8,9] |

- **Tay che gần như không làm hỏng pose vật** khi mask đúng: hiệu trung vị ≤ 1 mm, tương đương tinh thần G2.
- **Mask dự đoán không làm lệch đoạn điển hình**, nhưng làm dày phần đuôi ở một nhóm đoạn. Đây là khoảng cách chính còn lại giữa pipeline và cận trên.
- Cả cận trên vẫn còn 8–9 % khung > 20 mm (bộ bám nhảy tư thế ở vật gần đối xứng), nên chưa đạt ngưỡng khung hỏng ≤ 2–3 % của G1 / G2 ở dạng tương đối.

**Phân tích lỗi mask dự đoán (lượt B, 181 đoạn nhận đúng; xem trên cả dev và test):**
- 34 đoạn có > 20 % khung sai > 20 mm với mask dự đoán. 16 đoạn hỏng cả với mask GT (đuôi của bộ bám). 18 đoạn chỉ hỏng với mask dự đoán.
- **Camera bị "tạo thêm" mask sai ở khung đầu.** Camera nào không phát hiện được vật thì `init_masks` chiếu điểm 3D của giả thuyết sang, lấy hộp bao rồi nhờ SAM 2 phân đoạn. 14 / 181 đoạn có ít nhất một camera như vậy với IoU < 0,3 (mask dính vật khác hoặc nền), và camera đó bám sai suốt đoạn. Trung bình tỉ lệ khung > 20 mm ở các đoạn này là 34 %, so với 9,4 % ở các đoạn còn lại. Giải thích 6 / 18 đoạn chỉ hỏng với mask dự đoán.
- **SAM 2 video mất hoặc trôi mask** khi vật ra khỏi rig rồi quay lại, hoặc khi tay che nhiều (cốc, bình, kéo). Đây là kiểu thấy ở các đoạn còn lại đã soi theo thời gian (6 đoạn), chưa đếm tự động cho cả 12 đoạn.
- **Khung gốc sai** (12 đoạn có ADD tuyệt đối ở khung đầu > 20 mm): thường khi tay đã chạm vật từ khung 0 và mask khung đầu dính phần thừa (IoU 0,5–0,8). Vì chỉ số tính so với khung đầu, khung gốc sai làm hỏng cả đoạn dù các khung sau đúng (ví dụ ketchup: khung ≥ 10 lệch tuyệt đối khoảng 9 mm, khung 0 lệch 173 mm).

**Lỗi đã sửa trong lúc chạy:** `fuse()` (`eval_objpose.py`) vỡ khi mọi pose camera là NaN (2 / 201 đoạn lượt A). Giờ bỏ pose không hữu hạn trước khi ghép; nếu không còn pose thì coi là mất dấu. Khi mọi pose hữu hạn, kết quả giống hệt bản cũ. Hai đoạn lỗi được chạy lại bằng `palm/sim/obj_A_retry.sh`.

## Chạy lại giai đoạn 1 (29–30/11/2026): trục đã sửa + đặt cảnh mới trên bàn rig

**Thay đổi so với các kết quả trên:**
- Chuỗi HOT3D Quest được xoay về z-up (`export_clips`).
- Đặt cảnh bằng `rig_place`:
  - xoay quanh trục đứng và dịch cảnh trên bàn rig cố định 100 × 60 cm, tâm bàn ở giữa 4 camera; thu bàn nhỏ lại nếu cần;
  - mặt bàn ở độ cao bàn thật, ước lượng từ các vật HOT3D khác trong cảnh;
  - cắt đoạn tại khung đầu tiên có tay hoặc vật xuyên bàn;
  - có tấm đỡ hoặc cột đỡ khi vật nằm yên ngoài mặt bàn; có sàn ở dưới.
- Bộ lọc tay khi chấm: chỉ loại tay nằm trong hộp bàn hoặc tấm đỡ.
- Chạy toàn bộ trên PC: `palm/sim/run_rig2_pc.sh`, ngày 29/11 20:45 → 30/11 06:40.
- Không đoạn nào lỗi. Kiểm render: 145/145 đoạn khớp GT (sai lệch depth so với lưới 0,25–0,30 mm).
- **Tập đoạn khác các lần trước** (145 đoạn: dev 38, test 107), nên không so cặp trực tiếp được với các bảng ở trên.

**Kiểm tra setup:**
- Tay lọt vào bàn: 1,5 % khung-tay, sâu trung vị 2 cm, tức là tay tì lên bàn. Vật xuyên bàn: 0,06 % khung.
- Bàn che tay giả tạo: chỉ 0,7 % số camera thiếu ở các khung có 2 camera thấy tay.
- Khung chỉ có 2 camera thấy tay: 17 %, do tay nằm ngoài khung hình (97 %), cách tâm rig khoảng 58 cm.
- Xoay bàn 90° gần như không đổi kết quả: 148 so với 145 đoạn, khung có ≥ 3 camera thấy trọn vật 76 % so với 75 %.

**Tay** (`fit_mano/rig2_v1`, biến thể point cloud, 30.091 khung-tay):

| Tập | MPJPE trung vị / p95 | Cổ tay | PVE trung vị / p95 | Phát hiện | > 50 mm |
|---|---|---|---|---|---|
| Tất cả | **5,32 / 16,10** | 3,66 | 5,02 / 15,62 | 99,8 % | 1,1 % |
| dev | 5,62 / 16,18 | 4,00 | 5,36 / 15,42 | 99,9 % | 0,7 % |
| test | 5,23 / 16,07 | 3,57 | 4,91 / 15,70 | 99,8 % | 1,3 % |

- Theo số camera thấy tay: 2 camera 8,5 / 33,8 mm; 3 camera 6,1 / 20,7 mm; 4 camera 4,7 / 10,9 mm.
- So cặp với ghép 4 camera (mv): −2,79 mm [−2,86; −2,72].

**Nhận diện vật đích** (`agg_rig2_all.json`):

| Lượt | Tất cả | dev | test | Vật nhiễu cùng loại | GT có trong giả thuyết |
|---|---|---|---|---|---|
| A | 93,8 % [89,7; 97,2] | 94,7 % | 93,5 % | 90,7 % | 95,9 % |
| B | 95,2 % [91,0; 98,6] | 92,1 % | 96,3 % | 92,0 % | 97,9 % |

**Pose vật so với vị trí ban đầu** (khung vật đang di chuyển, ADD(-S)-rel; `agg_rig2_{A,B}_all.json`):

| Lượt | Mask | Trung vị [KTC 95 %] | ≤ 10 mm | > 20 mm | > 20 mm: dev / test | > 20 mm: đối xứng / không |
|---|---|---|---|---|---|---|
| A | GT | 1,33 [1,20; 1,55] | 92,1 % | 4,7 % | 3,0 / 5,2 % | 0,9 / 7,7 % |
| A | dự đoán | 1,59 [1,40; 1,97] | 83,4 % | 14,1 % | 14,5 / 14,0 % | 10,7 / 16,8 % |
| B | GT | 1,73 [1,55; 1,97] | 89,9 % | 6,1 % | 9,4 / 5,0 % | 1,3 / 9,8 % |
| B | dự đoán | 2,01 [1,80; 2,54] | 81,3 % | 15,5 % | 25,9 / 12,3 % | 18,0 / 13,6 % |

- Tay che (B − A, cùng mask GT): +0,25 mm [0,21; 0,32]; tỉ lệ > 20 mm +0,45 điểm % [−0,3; 1,4], không có ý nghĩa.
- Mask dự đoán so với GT, chỉ tính đoạn nhận đúng: trung vị gần như không đổi (A +0,01, B +0,12 mm), nhưng tỉ lệ > 20 mm tăng (A +3,7, B +6,7 điểm %).

**Quan hệ tay – vật lúc chạm** (`palm/sim/eval_contact.py`, lượt B):
- Phạm vi: các khung mà tay GT có đầu ngón cách vật < 1 cm, khoảng 10.500 khung-tay × 5 đầu ngón.
- Cách đo: sai số khoảng cách từ đầu ngón tới bề mặt vật, và đúng/sai nhãn "ngón đang chạm" (< 1 cm).
- Vật dự đoán = chuyển động tương đối dự đoán áp lên lưới GT.

| Tổ hợp | Sai số trung vị / p90 | ≤ 5 mm | ≤ 10 mm | Precision / Recall / F1 nhãn chạm |
|---|---|---|---|---|
| Tay dự đoán + vật GT | 2,5 / 7,1 mm | 79,5 % | 95,1 % | 83,7 / 89,3 / 86,4 % |
| Tay GT + vật (mask dự đoán) | 0,8 / 10,8 | 86,7 % | 89,8 % | 95,6 / 83,9 / 89,3 % |
| **Pipeline** (tay dự đoán + vật mask dự đoán) | **3,0 / 19,7** | 68,4 % | 84,7 % | 82,3 / 77,5 / **79,8 %** |
| Pipeline với vật mask GT (cận trên) | 2,7 / 8,9 | 74,1 % | 91,7 % | 82,9 / 85,4 / 84,1 % |

- Pipeline theo tập: dev 3,7 mm (≤ 10 mm: 74,6 %), test 2,9 mm (87,8 %).
- **Đọc bảng:** sai số điển hình lúc chạm đến từ tay (khoảng 2,5 mm). Phần đuôi đến từ mask dự đoán của vật: p90 tăng từ 8,9 lên 19,7 mm.
- **Giới hạn của phép đo:** dùng lưới GT và pose ban đầu GT (giống ADD-rel). Sai số hình dạng của lưới dựng lại chưa được tính.

## Sửa lỗi mask dự đoán (01/12/2026): lọc "vật đơn lẻ" bằng depth + lọc cụm khi dựng lưới

**Phạm vi (quyết định của bạn, 01/12):**
- Giai đoạn 1 gồm: tư thế hai bàn tay, nhận diện vật đích, pose 6DoF của vật.
- Quan hệ tay – vật lúc chạm thuộc giai đoạn 2; số tiếp xúc dưới đây chỉ để tham khảo.
- Hai đoạn `hot3d__P0003_5e1a34f8__3` và `hot3d__P0003_52b7b3ef__4` chuyển từ test sang dev, vì đã xem khi thiết kế bộ lọc. Chia tập mới: dev 40 / test 105.

**Cách làm:**
- **Lọc mask khung đầu** (`mask3d.single_object`, `target_id --single_obj`):
  - chiếu mask các camera lên 3D, bỏ điểm sát mặt bàn (≤ 5 mm), chia cụm theo khoảng 1,5 cm;
  - giữ cụm được nhiều camera thấy nhất; cắt pixel thuộc vật khác và mặt bàn ở xa vật;
  - giữ vùng thiếu depth (vật tối) nếu liền trong ảnh với phần đã giữ.
- **Lọc cụm khi dựng lưới** (`eval_objpose --recon_filter 1`).
- **Đã thử và bỏ:** kiểm mask theo pose đang bám (`--pose_gate`), vì trên dev không khác s2 một cách có ý nghĩa.

**Chọn cấu hình trên dev (38 đoạn, nhận đúng, khung đang di chuyển, tỉ lệ > 20 mm):**

| Lượt | Bản cũ | s1: lọc mask | **s2: + lọc lưới** | s3: + kiểm theo pose | Mask GT | Mask GT + lọc lưới |
|---|---|---|---|---|---|---|
| A | 12,1 % | – | 7,4 % | 3,8 % | 3,1 % | 6,4 % |
| B | 17,3 % | 9,3 % | **5,3 %** | 9,9 % | 9,5 % | 7,1 % |

- So cặp theo đoạn trên dev: B s2 so với bản cũ −8,7 điểm % [−17,0; −2,1]; s3 so với s2 không có ý nghĩa ở cả hai lượt.
- Chốt s2.

**Kết quả test (105 đoạn chưa xem, chạy một lần với s2):**

| Lượt | Mask | Trung vị | ≤ 10 mm | > 20 mm | Mất dấu |
|---|---|---|---|---|---|
| B | dự đoán, bản cũ | 1,93 mm | 88,1 % | 8,5 % | 1,3 % |
| B | **dự đoán, s2** | **1,78** | **90,6 %** | **6,7 %** | **0,1 %** |
| B | GT | 1,68 | 90,9 % | 5,3 % | 0,1 % |
| B | GT + lọc lưới | 1,73 | 90,2 % | 6,1 % | 0,1 % |
| A | dự đoán, bản cũ | 1,48 | 89,5 % | 8,9 % | 1,4 % |
| A | dự đoán, s2 | 1,37 | 92,2 % | 6,3 % | 0,1 % |
| A | GT | 1,31 | 91,7 % | 5,6 % | 0,1 % |

- Các số trên tính trên đoạn nhận đúng, khung đang di chuyển.
- So cặp trên test (s2 − bản cũ): B −3,5 điểm % [−7,5; −0,0], tốt hơn ở 8 đoạn, kém hơn ở 4; A −2,1 [−5,5; +0,5].
- **Kết luận:** với s2, mask dự đoán đạt gần ngang mask GT; phần đuôi còn lại là giới hạn của bộ bám pose. Dev 40 đoạn (s2, nhận đúng): 4,8 %.

**Tay** (chia tập mới): test 5,21 / 15,99 mm, cổ tay 3,57; dev 5,63 / 16,36.

**Nhận diện lượt B:** test 96,2 % [92,4; 99,0], dev 92,5 %. Lượt A: test 93,3 %, dev 95,0 %. Bộ lọc không thay đổi khâu chọn vật.

**Tiếp xúc (tham khảo cho giai đoạn 2, lượt B, s2):** sai số trung vị 2,8 mm; ≤ 10 mm 88,2 % (test 90,3 %); F1 82,3 %.
