# Tổng kết giai đoạn 1 của PALM: tư thế hai bàn tay, vật đích và pose 6DoF của vật (kiểm chứng trong sim)

Cập nhật 01/12/2026. File này tổng kết toàn bộ giai đoạn 1 để bạn đọc một lần là nắm được: giai đoạn này làm gì, nhận gì vào, trả gì ra, chạy thế nào, đánh giá ra sao, kết quả cuối cùng và các thuật ngữ.
- Nhật ký chi tiết, các bảng trung gian và các lần chạy cũ: [02_kiem_chung_sim_6dof.md](02_kiem_chung_sim_6dof.md).
- Kế hoạch ban đầu: [01_nhan_thuc_6dof.md](01_nhan_thuc_6dof.md).
- Kiến thức nền (công thức, mô hình) và code (module, hàm, môi trường, quy ước): [03b_kien_thuc_va_code_giai_doan_1.md](03b_kien_thuc_va_code_giai_doan_1.md).

Thuật ngữ in đậm ở lần xuất hiện đầu được giải thích ở [mục 9](#9-thuật-ngữ).

---

## Đọc nhanh

- **Giai đoạn 1 làm gì:** nhận video RGB-D từ 4 camera cố định quay một người làm demo. Từ đó lấy ra ba thứ:
  1. tư thế hai bàn tay ở mọi khung;
  2. vật nào là vật người đó tương tác (**vật đích**);
  3. vật đích đã dịch và xoay bao nhiêu so với lúc đầu (**pose 6DoF** tương đối).

  Pipeline không cần mô hình CAD của vật (**model-free**): lưới vật được dựng ngay từ đầu demo.
- **Kiểm chứng ở đâu:** trong sim Isaac.
  - 4 camera D435 đặt đúng vị trí camera của rig thật.
  - Cảnh lấy từ HOT3D và ARCTIC, hai bộ dữ liệu có sẵn **GT** (đáp án đúng) cho tay và vật.
  - Tổng 145 **đoạn**: **dev** 40 đoạn (để soi lỗi, chỉnh tham số), **test** 105 đoạn (chạy đúng một lần).
- **Kết quả trên test:**

  | Thành phần | Kết quả |
  |---|---|
  | Tay | sai trung vị 5,2 mm |
  | Nhận diện vật | đúng 96,2 % |
  | Pose vật | sai trung vị 1,8 mm; 6,7 % khung sai > 20 mm |

- **Chấm theo tiêu chí:** đạt 3/4.
  - Pose vật vượt ngưỡng 5 % một chút.
  - Mask dự đoán đã gần ngang mask GT, nên phần đuôi còn lại do bộ bám pose. Trên test, 60 % số khung hỏng đến từ một vật là `puzzle_toy` (6 đoạn); trên dev là kéo và cốc trắng (mục 6.2).
- **Quyết định của bạn (01/12):** sang giai đoạn 2; cải thiện bộ bám pose song song.

---

## 1. Giai đoạn 1 nằm ở đâu trong PALM

```
Demo người (4 camera RGB-D)
   │
   ▼
GIAI ĐOẠN 1 (file này): nhận thức
   tay hai bàn + vật đích + chuyển động 6DoF của vật
   │
   ▼
GIAI ĐOẠN 2: quan hệ tay – vật lúc chạm
   (ngón nào chạm, chạm vào đâu trên vật, ...)
   │
   ▼
Các bước sau của PALM
```

**Phạm vi (chốt 01/12/2026):**

| Thuộc giai đoạn 1 | Không thuộc giai đoạn 1 |
|---|---|
| Tư thế hai bàn tay: MANO và 21 khớp | Quan hệ tay–vật lúc chạm. Đây là việc của giai đoạn 2; số tiếp xúc ở mục 6.4 chỉ để tham khảo |
| Nhận diện vật đích từ tên vật và từ việc tay chạm vào nó | Chạy 30 fps. Đã bỏ ngày 30/11 vì demo và bước xử lý demo đều chạy offline |
| Lưới vật dựng từ chính demo (model-free) | Dữ liệu thật. Chỉ làm sau khi pipeline trong sim hoàn chỉnh |
| Pose 6DoF của vật so với vị trí ban đầu | Vật biến dạng hoặc có khớp. Giai đoạn này chỉ xét vật cứng |

---

## 2. Đầu vào và đầu ra

### 2.1. Đầu vào (mỗi demo)

| Đầu vào | Dạng | Ở rig thật lấy từ | Trong sim lấy từ |
|---|---|---|---|
| Ảnh màu, 4 camera | 640×480, 30 fps | D435 | Isaac render |
| Ảnh độ sâu, 4 camera | uint16, đơn vị mm, 640×480 | D435 | Render sạch, cộng nhiễu D435 mô phỏng |
| Nội tham số camera K | Ma trận 3×3, fx = fy ≈ 615 px | Thông số của camera | Giống D435 |
| Pose 4 camera trong hệ rig | Ma trận 4×4 mỗi camera | Hiệu chuẩn rig (vị trí cam1/3/5/7 của rig Pi) | `rig_pi4.json`; đúng tuyệt đối trong sim |
| Độ cao mặt bàn | Một số z | Hiệu chuẩn | Biết trước |
| Tên vật | Chuỗi chữ, ví dụ `"computer mouse"` | Người làm demo nhập | Tên vật trong HOT3D hoặc ARCTIC |
| Giả định về demo | Vật đứng yên và chưa bị che trong khoảng 1 s đầu | Quy trình quay demo | Khâu chọn đoạn đảm bảo |

**Lưu ý:** GT chỉ dùng để chấm điểm, cùng một ngoại lệ là chọn khung nào được đưa vào tính điểm. Pipeline không đọc GT ở bất kỳ bước nào khác.

### 2.2. Đầu ra (mỗi demo, T khung)

| Đầu ra | Nội dung | File trong sim |
|---|---|---|
| **Tay** | Mỗi tay ở mỗi khung có 21 khớp 3D (thứ tự OpenPose) và 778 đỉnh lưới MANO. Mỗi tay có một vector hình dáng β (10 số) cho cả đoạn | `fit_mano/rig2_v1/fit/<đoạn>__pc.npz`: `J` (T, 2, 21, 3), `V` (T, 2, 778, 3), với chỉ số 0 = trái, 1 = phải; β nằm trong `info` |
| **Vật đích** | Giả thuyết được chọn, kèm mask của vật ở mọi khung và mọi camera | `target_id/B_rig2_m3/<đoạn>.npz`: `masks` (T, 4, 480, 640, nén bit), `chosen`, `hyp_*` |
| **Lưới vật** | Lưới tam giác có màu, dựng từ các khung tĩnh đầu | `eval_obj/<lượt chạy>/<đoạn>_recon.ply` |
| **Pose vật** | T(t): pose 4×4 của lưới trong hệ thế giới. Chuyển động so với ban đầu: ΔT(t) = T(t)·T(0)⁻¹ | `eval_obj/<lượt chạy>/<đoạn>.npz`: `fused` (T, 4, 4), `per_view` (pose của từng camera), `used` |
| **Độ tin cậy** | Điểm khớp bóng hình mỗi khung (`health`); khung mất dấu có pose NaN | `health`, các giá trị NaN trong `fused` |

Đơn vị trong các file là mét. Hệ thế giới là hệ cố định của cảnh, chung với các camera.

### 2.3. Ví dụ xuyên suốt: đoạn "chuột máy tính"

Đoạn `hot3d__P0001_23fa0ee8__3`, thuộc tập dev.

**Đầu vào:**
- 219 khung, khoảng 7,3 s. Trong 1 s đầu chuột nằm yên trên bàn.
- Tay phải cầm chuột, dịch 20,8 cm và xoay 44°.
- Trên bàn có thêm 3 vật nhiễu: tạ 5 lb, điện thoại, cốc trắng.
- Pipeline nhận 4 × 219 ảnh màu, 4 × 219 ảnh độ sâu và chuỗi `"computer mouse"`.

**Đầu ra:**

| Khối | Kết quả trên đoạn này |
|---|---|
| Tay | `J` có kích thước (219, 2, 21, 3). Sai trung vị so với GT là 4,7 mm (tay trái) và 4,9 mm (tay phải), tính trên cả 219 khung |
| Nhận diện | Có 7 giả thuyết. Chọn đúng con chuột vì tay chạm vào nó từ khung 19. Bộ lọc "vật đơn lẻ" giữ gần 100 % mask, tức là không có gì phải cắt. IoU mask trung vị cả đoạn là 0,89 |
| Pose vật | ADD(-S)-rel trung vị 1,2 mm; 0 % khung sai > 20 mm. Nghĩa là các điểm trên chuột lệch trung bình khoảng 1 mm so với vị trí đúng, trong khi chuột đi được khoảng 21 cm |

---

## 3. Pipeline: ba khối

```
4 luồng RGB-D + K + pose camera + tên vật
   │
   ├─► [A] TAY
   │     YOLO + WiLoR trên từng camera
   │       → ghép 4 camera (mv, có lọc "tay ma")
   │       → khớp MANO bằng RGB-D (offline, tối ưu cả đoạn)
   │     ⇒ 2 tay × (21 khớp, 778 đỉnh) mỗi khung, β mỗi tay
   │
   ├─► [B] VẬT ĐÍCH (dùng tay từ [A])
   │     Grounding DINO("tên.") → SAM 2 → giả thuyết 3D
   │       → bỏ ứng viên là tay
   │       → chọn vật bị tay chạm (≥ 3 khung liên tiếp)
   │       → lọc "vật đơn lẻ" bằng độ sâu
   │       → SAM 2 video lan mask ra mọi khung
   │     ⇒ mask vật đích, 4 camera × mọi khung
   │
   └─► [C] POSE VẬT (dùng mask từ [B], mask tay từ [A])
         dựng lưới từ 5 khung tĩnh đầu (có lọc cụm)
           → FoundationPose đăng ký đa camera
           → bám từng khung, ghép 4 camera, kiểm bóng hình
         ⇒ T(t) và ΔT(t) = T(t)·T(0)⁻¹
```

Ba khối chạy theo thứ tự A → B → C, vì B cần tay để biết vật nào bị chạm, còn C cần mask của vật và mask của tay.

### 3.1. Khối A: tư thế hai bàn tay

**Mục tiêu:** vị trí 3D chính xác theo mét của hai bàn tay ở mọi khung, ở dạng lưới MANO.

**Các bước:**

1. **Dò tay và ước lượng trên từng camera.**
   - YOLO (đi kèm WiLoR) tìm hộp bao quanh tay.
   - WiLoR ước lượng tham số MANO và 21 điểm 2D cho mỗi tay.
   - WiLoR được chọn ngày 26/11, sau khi so với HaMeR, RTMPose và MediaPipe.
2. **Ghép 4 camera** (`mv`, trong `eval_hand.mv_hands`):
   - gom các lần dò theo vị trí cổ tay 3D;
   - quyết định trái/phải bằng bỏ phiếu giữa các camera, kết hợp vị trí hai tay ở khung trước;
   - lần dò bị gán nhầm bên thì chạy lại mô hình với đúng bên;
   - chiếu tay 3D sang camera bị sót để dò bù;
   - tam giác hoá từng khớp;
   - loại **"tay ma"** bằng kiểm tra **không gian trống** (`free_gate 0.5`).
3. **Khớp MANO bằng RGB-D** (`fit_mano`, biến thể `pc`, chạy offline). Mỗi tay được tối ưu chung trên cả đoạn:
   - Khởi tạo tư thế ngón θ và hình dáng β từ WiLoR, lấy ở camera thấy tay to nhất. Tay trái lật gương tham số.
   - Xoay và dịch gốc tay bằng Kabsch, khớp vào 21 khớp đã ghép ở bước 2.
   - Tối ưu 300 vòng. 100 vòng đầu chỉ dùng 2D; từ vòng 100 thêm point cloud. Hàm mục tiêu gồm:

     | Thành phần | Ý nghĩa |
     |---|---|
     | E2d | 21 điểm 2D của WiLoR ở các camera phải khớp với hình chiếu của MANO |
     | Epc | các điểm độ sâu D435 quanh tay phải nằm trên mặt MANO (khoảng cách điểm–mặt phẳng). Điểm tay được lấy trong hộp chiếu và cách lưới khởi tạo ≤ 3 cm, **không dùng mask GT** |
     | Prior | θ và β không được xa giá trị WiLoR quá mức |
     | Eacc | phạt gia tốc khớp theo thời gian, để chuyển động mượt |

**Ví dụ lỗi "tay ma" và cách sửa** (lỗi cũ, gặp ngày 27/11 khi thử trên 2 đoạn; **đã sửa**, bộ lọc nằm trong cấu hình chốt; không liên quan tới đoạn "chuột máy tính"):
- Một camera nhận nhầm tay trái thành tay phải. Bước ghép đem lần dò này ghép với tay phải thật ở camera khác.
- Hai tia nhìn "giao nhau" ở một chỗ trống, nên tay ghép ra lệch khoảng 225 mm, kéo dài 28 khung.
- Độ sâu phát hiện ngay điều này: 100 % khớp của tay ma nằm *trước* bề mặt mà camera đo được, tức là camera đang nhìn xuyên qua chỗ đó và ở đó không có gì. Với tay thật, tỉ lệ này là 0 %.
- Cách sửa: loại cặp camera nào có hơn 50 % khớp nằm trong không gian trống.
- Hiệu quả trên 2 đoạn thử, ở bước ghép 4 camera: p95 giảm từ 96,1 mm xuống 12,5 mm; khung sai > 50 mm giảm từ 5,4 % xuống 1,7 %.

**Kết quả** (145 đoạn, khoảng 30 nghìn khung-tay):

| Biến thể | MPJPE trung vị / p95 | Cổ tay |
|---|---|---|
| Chỉ ghép 4 camera (mv) | 8,8 / 25,5 mm | 8,7 mm |
| **+ khớp MANO bằng RGB-D (chốt)** | **5,3 / 16,1 mm** | **3,7 mm** |
| Chốt, tập test | 5,2 / 16,0 mm | 3,6 mm |
| Chốt, tập dev | 5,6 / 16,4 mm | 4,0 mm |

- Tỉ lệ khung có kết quả: 99,8 %.
- Theo số camera thấy tay: 4 camera 4,7 / 10,9 mm; 3 camera 6,1 / 20,7 mm; 2 camera 8,5 / 33,8 mm. Khung chỉ 2 camera thấy tay chiếm 17 %, và 97 % trong số đó là vì tay ra ngoài khung hình.
- **Lưu ý khi ra thực tế:** tay trong sim chính là lưới MANO, nên việc khớp MANO vào point cloud được "đá sân nhà". Bàn tay thật khác MANO, nên mức lợi sẽ nhỏ hơn.

### 3.2. Khối B: nhận diện vật đích

**Mục tiêu:** biết vật nào là vật được tương tác, và có mask của nó ở mọi khung, mọi camera. Khó nhất là khi trên bàn có vật nhiễu **cùng loại**, ví dụ chai tương BBQ đặt cạnh chai ketchup.

**Các bước** (`target_id.py`):

1. **Đề xuất ứng viên theo tên.** Grounding DINO nhận câu `"<tên vật>."` và trả về các hộp kèm **điểm text** trên mỗi camera.
2. **Mask và giả thuyết 3D.** SAM 2 cắt mask cho từng hộp. Mask được chiếu ngược theo độ sâu thành điểm 3D, rồi gom giữa các camera thành **giả thuyết**. Mỗi giả thuyết gồm tâm 3D, điểm text, khoảng 1.000 điểm và số camera thấy.
3. **Bỏ tay** (`--hand_filter`, chỉ bật khi ảnh có tay). Grounding DINO cũng đề xuất bàn tay người, mà tay thì luôn "bị chạm".
   - Ứng viên có hơn 50 % số điểm cách lưới tay dự đoán (kèm cẳng tay) dưới 1 cm thì bị bỏ.
   - Các ứng viên còn lại bị cắt bớt những điểm đó.
4. **Chọn vật bị chạm** (hàm `choose`).
   - "Chạm" nghĩa là có khớp tay dự đoán cách điểm của giả thuyết ≤ 2,5 cm, kéo dài **≥ 3 khung liên tiếp**. Điều kiện 3 khung loại các cái chạm giả do tay lệch 1–2 khung.
   - Trong các giả thuyết bị chạm, lấy giả thuyết bị chạm sớm nhất mà có điểm text ≥ 0,3.
   - Nếu không giả thuyết bị chạm nào đủ điểm text, lấy giả thuyết bị chạm sớm nhất.
   - Nếu không có cái chạm nào, lấy giả thuyết có điểm text cao nhất.
5. **Lọc "vật đơn lẻ" bằng độ sâu** (`--single_obj`, `mask3d.single_object`). Đây là ý của bạn, dựa trên giả định vật đích là một vật duy nhất.
   - Chiếu mask khung đầu của các camera lên 3D.
   - Bỏ các điểm sát mặt bàn (≤ 5 mm), rồi chia cụm theo khoảng cách 1,5 cm.
   - Giữ cụm được nhiều camera thấy nhất.
   - Cắt khỏi mask những pixel thuộc vật khác, và những pixel mặt bàn cách xa hình chiếu đứng của vật (> 2 cm).
   - Vùng thiếu độ sâu (vật tối, mặt bóng) được giữ lại nếu nó liền trong ảnh với phần đã giữ.
6. **Lan mask theo thời gian.**
   - SAM 2 video lan mask ra mọi khung, trên cả 4 camera.
   - Camera nào không dò được vật ở khung đầu thì được bổ sung: chiếu điểm 3D của giả thuyết sang camera đó, lấy hộp bao, rồi nhờ SAM 2 cắt mask.

**Vì sao cần từng bước** (số trên 201 đoạn cũ, trước khi sửa trục):

| Cách chọn | Đúng |
|---|---|
| Chỉ dùng tên | 65,7 % (khi có vật nhiễu cùng loại: 53 %) |
| Tên + tay chạm, luật cũ, ảnh có tay | 82,6 % (hay chọn nhầm chính bàn tay) |
| + bỏ tay 3D + chạm ≥ 3 khung | 90,0 % |
| Rig mới, test 105 đoạn (lượt B) | **96,2 %** [92,4; 99,0] |

**Ví dụ mask dính vật khác, và tác dụng của bước 5** (lỗi của bản cũ, **đã sửa** bằng s2):
- Đoạn `hot3d__P0003_3c64374c__3` (chai sốt ranch, dev). Ở camera 2, mask khung đầu gộp chai đích với một chai nhiễu cùng loại và một cây bút dạ.
- Lưới dựng từ mask này bị "dính" thêm vật khác, nên bộ bám pose chao đảo ngay cả khi chai còn đứng yên.
- Trước khi lọc: 76,7 % khung sai > 20 mm, trung vị 36 mm.
- Sau khi lọc (s2): 0 % khung sai > 20 mm, trung vị 0,7 mm.

**Giới hạn còn lại:**
- Vật đúng phải có mặt trong tập giả thuyết thì mới chọn được. Tỉ lệ này là 97,9 % ở lượt B.
- Grounding DINO đôi khi không đề xuất được vật đúng, ví dụ kính `aria_small`, `dino_toy`, `bottle_mustard`, `carton_milk`. Đây là trần của bộ đề xuất.

### 3.3. Khối C: pose 6DoF của vật, model-free

**Mục tiêu:** pose của vật đích ở mọi khung, so với vị trí ban đầu, khi không có lưới CAD.

**Các bước** (`eval_objpose.py --mesh recon`, `fp_multi.py`):

1. **Dựng lưới vật** từ 5 khung tĩnh đầu.
   - Gộp các điểm có màu nằm trong mask của 4 camera.
   - Lọc cụm (`--recon_filter 1`): chỉ giữ cụm được nhiều camera thấy nhất.
   - Lọc nhiễu, ước lượng pháp tuyến, dựng mặt bằng Poisson (depth 8), cắt phần mật độ thấp, giảm lưới xuống ≤ 30 nghìn mặt.
   - Gốc của lưới đặt ở tâm lưới; hệ của lưới là hệ thế giới ở khung đầu.
   - Mặt đáy chạm bàn thì không camera nào thấy, nên lưới thiếu đáy.
2. **Đăng ký** (ở khung đầu, và mỗi khi mất dấu).
   - FoundationPose cho mỗi camera 5 giả thuyết pose tốt nhất.
   - Từng giả thuyết được chấm trên mọi camera đang thấy vật. Chọn giả thuyết tốt nhất rồi tinh chỉnh chung.
   - Chỉ đăng ký khi có một camera thấy vật ≥ 1.000 pixel, hoặc ít nhất 2 camera thấy ≥ 400 pixel.
3. **Bám mỗi khung.**
   - Dự đoán pose mới theo vận tốc không đổi.
   - Căn tâm theo mask và độ sâu.
   - FoundationPose tinh chỉnh 2 vòng, chạy theo lô cho cả 4 camera.
   - Ghép pose của 4 camera thành một pose, bỏ các pose không hợp lệ.
4. **Kiểm sức khoẻ bằng bóng hình.**
   - Render bóng của lưới theo pose hiện tại, so với mask, bỏ phần bị tay che (mask tay chiếu từ MANO dự đoán).
   - Độ khớp < 0,65 trong 3 khung liên tiếp: đăng ký lại.
   - Độ khớp < 0,8: tinh chỉnh thêm 3 vòng.
5. **Chốt chặn.** Pose nhảy hơn 15 cm trong một khung, hoặc cách tâm rig hơn 1,5 m, thì coi khung đó là mất dấu.
6. **Đầu ra:** ΔT(t) = T(t)·T(0)⁻¹. Độ lệch cố định giữa gốc lưới dựng lại và gốc thật của vật triệt tiêu trong phép này.

**Ví dụ phần đuôi còn lại: cốc gần đối xứng** (lỗi **vẫn còn** trong cấu hình chốt).
- Đoạn `hot3d__P0003_01a10066__1` (cốc trắng, dev).
- Cốc là hình trụ có quai. Khi tay che quai, ảnh gần như không cho biết cốc đã xoay bao nhiêu quanh trục của nó. Bộ bám có thể nhảy sang tư thế "quai ở phía bên kia" mà bóng hình vẫn khớp.
- Kết quả: 33,6 % khung sai > 20 mm với mask dự đoán, và 56,6 % với mask GT. Như vậy mask không phải nguyên nhân; giới hạn nằm ở bộ bám.
- Diễn biến (mask dự đoán, s2):
  - Từ khoảng khung 56, pose bị lật: sai góc tăng từ 4° lên 62°, rồi đứng ở 166–179° tới cuối đoạn. Trục của phép lật gần trục chính của cốc.
  - Trong suốt thời gian đó, điểm khớp bóng hình vẫn ở mức 0,86–0,94, cao hơn ngưỡng đăng ký lại 0,65. Bộ bám vì vậy không bao giờ thử lại.
  - Lý do: cốc lật quanh trục của nó có bóng hình gần như y hệt. Bước kiểm sức khoẻ chỉ so bóng hình, không so màu hay hình dạng quai.

---

## 4. Môi trường kiểm chứng trong sim

### 4.1. Vì sao kiểm chứng trong sim

- **Có đáp án đúng ở mọi khung:** pose vật, lưới tay, mask. Ở rig thật không có những thứ này.
- **Tách được nguyên nhân lỗi:**
  - lượt A (không tay) so với lượt B (có tay) cho biết tay che làm hỏng bao nhiêu;
  - mask GT so với mask dự đoán cho biết khâu nhận diện làm hỏng bao nhiêu.
- **Chạy lại được** toàn bộ khi sửa lỗi.

### 4.2. Dữ liệu

| Mục | Giá trị |
|---|---|
| Nguồn | HOT3D (kính Aria và Quest 3) và ARCTIC. Chỉ lấy vật cứng có texture. TACO bị loại vì lưới không có texture |
| Đoạn đã xuất | 388 |
| Đoạn đặt được lên bàn rig | **145** (HOT3D 143, ARCTIC 2), gồm 33 vật khác nhau |
| Số khung | 17.080; mỗi đoạn 60–300 khung, trung vị 100 khung (khoảng 3,3 s) |
| Chia tập | dev 40, test 105 |

### 4.3. Rig, bàn và cách đặt cảnh (`rig_place.py`)

- **Camera:** 4 D435 đặt đúng vị trí cam1/3/5/7 của rig Pi thật (`rig_pi4.json`).
- **Bàn:** cố định 100 × 60 cm, tâm bàn ở giữa 4 camera. Người có thể đứng ở bất kỳ phía nào.
- **Đặt cảnh:** cảnh HOT3D được xoay quanh trục đứng (bước 30°) và dịch (lưới 5 cm) sao cho vừa bàn.
  - Mặt bàn đặt ở độ cao thật của cảnh gốc, ước lượng từ các vật khác trong cảnh. Chỉ được hạ tối đa 10 cm.
  - Thu bàn nhỏ lại khi cần: 129 đoạn dùng bàn 100 × 60, 16 đoạn dùng bàn nhỏ hơn.
- **Tấm đỡ / cột đỡ:** dựng khi vật nằm yên ở chỗ ngoài mặt bàn (25 đoạn). Sàn nằm ở −75 cm.
- **Cắt đoạn:**
  - tại khung đầu tiên tay lún vào bàn > 1,5 cm hoặc vật lún > 5 mm;
  - hoặc khi vật rời vùng nhìn: lần đầu có ≥ 5 khung liên tiếp mà dưới 2 camera thấy trọn vật.
  - Kết quả: 90 đoạn giữ nguyên, 53 đoạn cắt do rời vùng nhìn, 2 đoạn cắt do xuyên bàn.
- **Kiểm setup:** tay lọt vào bàn 1,5 % khung-tay (sâu trung vị 2 cm, tức là tay tì lên bàn); vật xuyên bàn 0,06 % khung.

### 4.4. Vật nhiễu (`place_distractors.py`)

- Mỗi cảnh có 3 vật HOT3D đứng yên trên bàn, ở tư thế nằm ổn định, cách quỹ đạo của vật đích và tay ít nhất 3 cm.
- Ưu tiên có một vật nhiễu cùng loại với vật đích: 75/145 đoạn có vật như vậy.

### 4.5. Render (`render_isaac.py`, Isaac Sim 6.0.1 RTX)

- Tay là lưới MANO GT, phủ texture da DART (nhiều màu da), gắn thêm cẳng tay và làm mượt pháp tuyến.
- Ánh sáng (dome và đèn chiếu xa) đổi ngẫu nhiên theo đoạn, có seed cố định.
- Mỗi khung, mỗi camera lưu: ảnh màu, ảnh độ sâu, mask từng vật và từng tay.
- Kiểm hình học sau render (`qa_render`): chiếu ngược độ sâu thì cách lưới GT 0,25–0,30 mm, đúng mức lượng tử. Đạt cả 145/145 đoạn.

### 4.6. Hai lượt render: A và B

| Lượt | Trong cảnh | Dùng để |
|---|---|---|
| **A** | Vật đích + 3 vật nhiễu, **không có tay** | Đo mức tốt nhất khi không bị che |
| **B** | Như A, **có thêm tay GT** | Đúng điều kiện thật. **Mọi tiêu chí chấm trên lượt B** |

Hai lượt dùng cùng quỹ đạo và cùng ánh sáng, nên so được theo từng cặp đoạn.

### 4.7. Nhiễu kiểu D435 (`d435.py`)

Nhiễu được áp lên ảnh độ sâu sạch lúc đọc, có seed:
- độ lệch chuẩn theo độ sâu: σ_z = z²·s / (f_d·B), với s = 0,08, B = 50 mm, f_d ≈ 430 px. Đo lại được 3,19 mm ở 0,93 m, lý thuyết là 3,17 mm;
- mất điểm ở mép có độ sâu nhảy lớn và ở góc nhìn xiên;
- lỗ ngẫu nhiên;
- lượng tử 1 mm.

### 4.8. dev và test

- **dev (40 đoạn):** soi lỗi, xem video, chọn cấu hình, chỉnh tham số.
- **test (105 đoạn):** không xem; chạy đúng một lần với cấu hình đã chốt trên dev. Số trên test là ước lượng trung thực cho dữ liệu chưa thấy.
- Hai đoạn test lỡ bị xem khi thiết kế bộ lọc mask đã được chuyển sang dev (01/12).
- **Quy tắc từ nay:** chỉ soi lỗi và chỉnh trên dev.

### 4.9. Sim chưa mô phỏng những gì

Các điểm này cần nhớ khi ra rig thật:
- Hiệu chuẩn camera và đồng bộ thời gian hoàn hảo.
- Không có nhoè chuyển động.
- Tay đúng là lưới MANO.
- Hướng cẳng tay là giả: chỉ kéo dài theo cổ tay, không theo cơ thể người.
- Không render các vật HOT3D khác có trong cảnh gốc.
- Chỉ có vật cứng.

---

## 5. Cách đánh giá

### 5.1. Tay

| Chỉ số | Định nghĩa |
|---|---|
| **MPJPE** | Trung bình khoảng cách của 21 khớp giữa dự đoán và GT, trong hệ thế giới, không căn chỉnh |
| Cổ tay | Sai số riêng của khớp cổ tay, tức sai số vị trí tuyệt đối của bàn tay |
| PVE | Như MPJPE nhưng tính trên 778 đỉnh lưới |
| Tỉ lệ có kết quả | Phần trăm khung-tay có dự đoán |
| > 50 mm | Phần trăm khung-tay hỏng nặng |

**Tập khung chấm:** tay GT hiện ≥ 300 pixel ở ít nhất 2 camera, và không quá 30 % số đỉnh tay nằm trong hộp bàn hay tấm đỡ.

### 5.2. Nhận diện

- **Đúng/sai:** mask được chọn ở khung đầu có trùng vật GT hay không.
- Báo kèm: **GT có trong giả thuyết** (trần của bộ đề xuất) và IoU mask trung vị cả đoạn.

### 5.3. Pose vật: ADD(-S)-rel

Pipeline cần **chuyển động của vật so với lúc đầu**, nên chỉ số đo đúng đại lượng đó:
1. Lấy các điểm trên bề mặt vật ở khung đầu.
2. Dời chúng bằng chuyển động dự đoán ΔT̂(t), và bằng chuyển động thật ΔT(t).
3. **ADD-rel** = khoảng cách trung bình giữa hai bản dời của cùng một điểm.
4. **ADD-S-rel** = khoảng cách trung bình từ mỗi điểm dự đoán tới điểm *gần nhất* của bản thật. Chỉ dùng cho vật **đối xứng hình học**, vì với các vật đó, xoay quanh trục đối xứng không làm vật trông khác đi.
5. **ADD(-S)-rel** (quy ước LINEMOD): vật đối xứng dùng ADD-S, vật còn lại dùng ADD.

**Ví dụ bằng số.** Một cốc hình trụ bán kính 4 cm, cao 10 cm. GT: cốc dịch 20 cm, không xoay.

| Dự đoán | ADD-rel | ADD-S-rel | Kết luận |
|---|---|---|---|
| Dịch 20,1 cm, xoay thêm 10° quanh trục cốc | khoảng 6 mm | khoảng 1 mm | Tốt (≤ 10 mm) |
| Dịch 20,1 cm, xoay 180° (quai sang phía bên kia) | khoảng 72 mm | khoảng 1 mm | Cốc trơn (đối xứng): đúng. Cốc có quai: **khung hỏng** (> 20 mm) |

Vì vậy với cốc có quai, việc bộ bám nhảy 180° bị tính là hỏng. Với lon hay chai trơn thì không.

**Những khung được chấm:**
- **Khung chấm được:** vật cách tâm rig ≤ 0,45 m, và ít nhất 2 camera thấy vật (mask GT ≥ 200 pixel).
- **Khung đang di chuyển:** vật GT đã dịch > 10 mm hoặc xoay > 5° so với khung đầu. Chỉ số chính chỉ tính trên các khung này, vì khung đứng yên thì dễ.
- **Đoạn nhận đúng:** chỉ tính pose vật trên các đoạn mà khối B chọn đúng vật. Ở đoạn nhận sai, bộ bám đang bám một vật khác nên sai số tất nhiên lớn; lỗi đó đã được tính ở chỉ số nhận diện.

**Đọc các con số:**

| Chỉ số | Nghĩa |
|---|---|
| Trung vị | Mức sai điển hình |
| ≤ 10 mm | Phần trăm khung tốt |
| > 20 mm | Phần trăm khung hỏng. Đây là chỉ số dùng để chấm |
| Mất dấu | Phần trăm khung không có pose |

### 5.4. Thống kê

| Thuật ngữ | Nghĩa |
|---|---|
| **p95** | 95 % khung có sai số nhỏ hơn giá trị này. Chỉ số này đo phần đuôi |
| **KTC 95 % bootstrap theo đoạn** | Lấy mẫu lại các *đoạn* (không phải các khung) nhiều lần để ra khoảng tin cậy. Các khung trong cùng một đoạn tương quan với nhau, nên lấy mẫu lại theo khung sẽ cho khoảng hẹp giả tạo |
| **So cặp** | So hai cấu hình trên cùng từng đoạn, rồi lấy trung bình hoặc trung vị của các hiệu. Cách này mạnh hơn so hai con số tổng, vì độ khó riêng của từng đoạn bị triệt tiêu |
| **Điểm %** | Hiệu giữa hai tỉ lệ. Ví dụ 8,5 % xuống 6,7 % là giảm khoảng 1,8 điểm % trên số gộp. Số so cặp −3,5 điểm % là trung bình của các hiệu theo đoạn, nên khác số gộp |
| **Pooled theo khung** | Gộp mọi khung của mọi đoạn rồi tính. Đoạn dài có trọng số lớn hơn |

### 5.5. Tiêu chí giai đoạn 1 (chấm trên lượt B, tập test)

| Tiêu chí | Ngưỡng | Lý do |
|---|---|---|
| Tay: MPJPE trung vị / p95 | ≤ 12 / 25 mm | Ngưỡng G3 trong kế hoạch ban đầu ([01_nhan_thuc_6dof.md](01_nhan_thuc_6dof.md), mục 1) |
| Nhận diện vật đích | ≥ 95 % | Nhận sai thì cả đoạn vô dụng, nên cần rất cao |
| Pose vật: khung > 20 mm (đoạn nhận đúng, khung đang di chuyển) | ≤ 5 % | 20 mm cỡ chiều rộng của một đầu ngón. Sai hơn mức này thì vị trí chạm ở giai đoạn 2 vô nghĩa |
| dev ≈ test | Chênh lệch nằm trong khoảng tin cậy | Kiểm tra không chỉnh quá khớp vào dev |

---

## 6. Kết quả cuối cùng (01/12/2026)

### 6.1. Chấm tiêu chí (lượt B, tập test 105 đoạn chưa xem)

| Tiêu chí | Ngưỡng | Test | Dev | Đạt? |
|---|---|---|---|---|
| Tay MPJPE trung vị / p95 | ≤ 12 / 25 mm | 5,21 / 15,99 mm | 5,63 / 16,36 mm | ✅ |
| Nhận diện | ≥ 95 % | 96,2 % [92,4; 99,0] | 92,5 % | ✅ |
| Pose vật, khung > 20 mm | ≤ 5 % | **6,7 %** | 4,8 % | ❌ vượt ngưỡng một chút |
| dev ≈ test | | Có | | ✅ |

### 6.2. Pose vật chi tiết (test, đoạn nhận đúng, khung đang di chuyển)

| Lượt | Mask | Trung vị | ≤ 10 mm | > 20 mm | Mất dấu |
|---|---|---|---|---|---|
| B | Dự đoán, bản cũ | 1,93 mm | 88,1 % | 8,5 % | 1,3 % |
| B | **Dự đoán, s2 (chốt)** | **1,78 mm** | **90,6 %** | **6,7 %** | **0,1 %** |
| B | GT (cận trên) | 1,68 mm | 90,9 % | 5,3 % | 0,1 % |
| B | GT + lọc lưới | 1,73 mm | 90,2 % | 6,1 % | 0,1 % |
| A | Dự đoán, bản cũ | 1,48 mm | 89,5 % | 8,9 % | 1,4 % |
| A | Dự đoán, s2 | 1,37 mm | 92,2 % | 6,3 % | 0,1 % |
| A | GT | 1,31 mm | 91,7 % | 5,6 % | 0,1 % |

**Đọc bảng:**
- **Bản sửa mask có tác dụng trên dữ liệu chưa thấy.** So cặp s2 với bản cũ, lượt B: −3,5 điểm % [−7,5; −0,0]; tốt hơn ở 8 đoạn, kém hơn ở 4. Mất dấu giảm từ 1,3 % xuống 0,1 %.
- **Mask dự đoán gần ngang mask GT:** 6,7 % so với 5,3–6,1 %. Muốn xuống dưới 5 % thì phải cải thiện bộ bám; sửa mask thêm không giúp được nữa.
- **Phần đuôi tập trung ở vài vật** (lượt B, s2, đoạn nhận đúng, khung đang di chuyển):

  | Tập | Khung > 20 mm | Vật đóng góp nhiều nhất |
  |---|---|---|
  | test | 476 / 7.158 | `puzzle_toy` 59,7 % (6 đoạn); `coffee_pot` 10,3 %; `carton_oj` 9,9 %; kính `aria_small` 5,5 % |
  | dev | 109 / 2.263 | kéo 46,8 % (1 đoạn); cốc trắng 37,6 % (1 đoạn) |

  Cả 6 đoạn `puzzle_toy` đều nằm trong test, nên chưa soi được nguyên nhân trên dev.
- **Tay che ít ảnh hưởng.** So B với A trên cùng mask GT (145 đoạn, lần chạy 30/11): trung vị +0,25 mm; tỉ lệ > 20 mm thay đổi không có ý nghĩa.

### 6.3. Các cấu hình đã thử khi sửa mask (chọn trên dev)

| Mã | Nội dung | Dev, lượt B, > 20 mm |
|---|---|---|
| Bản cũ | Mask Grounded-SAM 2, không lọc | 17,3 % |
| s1 | + lọc "vật đơn lẻ" ở mask khung đầu | 9,3 % |
| **s2** | **s1 + lọc cụm khi dựng lưới** | **5,3 % → chốt** |
| s3 | s2 + kiểm mask mỗi khung theo pose đang bám | 9,9 % → bỏ |

Ở thời điểm chọn cấu hình, tập dev có 38 đoạn. Sau khi chuyển thêm 2 đoạn, dev 40 đoạn với s2 cho 4,8 %.

### 6.4. Số tiếp xúc tay–vật (chỉ tham khảo cho giai đoạn 2)

| Đại lượng | Giá trị |
|---|---|
| Phạm vi | Lượt B, s2, các khung mà đầu ngón tay GT cách vật < 1 cm |
| Sai số khoảng cách đầu ngón – mặt vật | Trung vị 2,8 mm |
| Khung có sai số ≤ 10 mm | 88,2 % (riêng test: 90,3 %) |
| F1 của nhãn "ngón đang chạm" (< 1 cm) | 82,3 % |

Sai số điển hình đến từ tay (khoảng 2,5 mm); phần đuôi đến từ pose vật.

---

## 7. Hành trình: các lỗi lớn và bài học

| Ngày | Phát hiện | Ảnh hưởng | Cách sửa |
|---|---|---|---|
| 26/11 | Đặt pose lên prim tham chiếu USD làm xoá scale 0,001 của 6 asset HOT3D | Vật to gấp 1.000 lần | Tham chiếu asset vào prim con, render lại 36 đoạn. Luôn chạy `qa_render` |
| 26/11 | Đăng ký pose bằng một camera với vật nhỏ ở xa | Pose lật 115° | Đăng ký đa camera: 5 giả thuyết mỗi camera, chấm chéo giữa các camera |
| 26/11 | Tay trần, không có cẳng tay | WiLoR chỉ bắt được 52–63 % số tay | Thêm cẳng tay và làm mượt pháp tuyến: 83 % |
| 26/11 | Tráo tay trái với tay phải khi ghép camera | 55 % số khung sai > 100 mm | Bước ghép `mv`: bỏ phiếu trái/phải, dò lại đúng bên |
| 27/11 | "Tay ma" khi chỉ 2 camera thấy tay | Tay lệch khoảng 225 mm | Lọc theo không gian trống |
| 27/11 | Grounding DINO đề xuất chính bàn tay, và tay luôn "bị chạm" | Nhận diện 82,6 % | Bỏ ứng viên là tay bằng kiểm tra 3D, chạm phải ≥ 3 khung: 90 % |
| 29/11 | **HOT3D Quest dùng trục y hướng lên; bộ đọc coi mọi chuỗi là z-up.** Bạn phát hiện ra khi thấy tay và vật chui xuống bàn | 156/199 đoạn HOT3D được dựng nằm nghiêng | Xoay các đoạn Quest về z-up, xuất lại và chạy lại toàn bộ |
| 29/11 | Mặt đỡ là mặt phẳng vô hạn; bàn lấy vật làm tâm nên trùm lên người | Tay "chìm" trong bàn ở 87/181 đoạn | `rig_place`: bàn rig cố định, xoay và dịch cảnh, cắt đoạn tại khung xuyên bàn đầu tiên |
| 01/12 | Mask khung đầu dính vật khác hoặc dính mặt bàn | Phần đuôi pose vật dày | Lọc "vật đơn lẻ" bằng độ sâu + lọc cụm khi dựng lưới (s2) |
| 01/12 | 2 đoạn test đã bị xem khi thiết kế bộ lọc | Số test mất tính "mù" | Chuyển 2 đoạn đó sang dev. Quy tắc: chỉ soi lỗi trên dev |

**Việc đã làm nhưng không còn là yêu cầu:** chạy 30 fps (G4). Trên RTX 5090 chạy thẳng Windows, dùng CUDA graph cho cả FoundationPose lẫn WiLoR, đã đạt 29,5 fps. Yêu cầu này đã bỏ ngày 30/11. Chi tiết ở docs/02, mục G4.

---

## 8. Hạn chế đã biết và lưu ý khi sang giai đoạn 2

**Giai đoạn 2 nhận được gì:** tay (21 khớp, lưới MANO, β), lưới vật dựng lại, ΔT(t) của vật và điểm `health` mỗi khung. Khung có `health` thấp hoặc mất dấu nên được gắn cờ để giai đoạn 2 bỏ qua hoặc giảm trọng số.

**Hạn chế đã biết:**

| Hạn chế | Ảnh hưởng | Hướng xử lý (song song với giai đoạn 2) |
|---|---|---|
| Bộ bám nhảy sang tư thế sai mà bóng hình vẫn khớp (cốc trắng, kéo trên dev; `puzzle_toy` chiếm 60 % khung hỏng trên test, chưa rõ nguyên nhân) | Gần như toàn bộ 6,7 % khung > 20 mm | Kiểm định kỳ các giả thuyết xoay bằng điểm RGB-D trên 4 camera; dùng chuyển động của tay đang cầm; texture lưới tốt hơn |
| Chỉ số tương đối neo ở khung đầu | Pose khung đầu sai thì hỏng cả đoạn (thường gặp khi tay đã chạm vật ngay từ khung 0) | Kiểm khung neo; chọn khung neo tốt nhất trong đoạn tĩnh |
| Lưới dựng lại thiếu đáy; `filter_points` cắt mất 5 mm đáy vật (lưới cốc ngắn hơn 4 mm) | Sai hình dạng ở đáy, ảnh hưởng tới tiếp xúc ở giai đoạn 2 | Sửa `filter_points`: chỉ dùng mặt bàn khi chia cụm, giữ điểm thấp dưới hình chiếu của vật. Chỉnh trên dev |
| Lưới dựng lại không giữ mặt trong của vật lõm (bát, cốc, đĩa): pháp tuyến bị quay "ra xa tâm" nên mặt trong sai chiều; lưới chỉ phủ 30–46 % mặt trong (phát hiện 01/12, khi lập kế hoạch giai đoạn 2) | Ít ảnh hưởng tới pose, ảnh hưởng nhiều tới vùng chạm | Giai đoạn 2 dùng point cloud có pháp tuyến theo từng camera làm bề mặt chạm (docs/04, mục 3.0) |
| Hướng cẳng tay là giả | Bàn tay đúng, nhưng cẳng tay có thể chúi xuống bàn | Ước lượng vai từ vị trí kính, giải IK hai khúc. Cần render lại |
| Khung chỉ 2 camera thấy tay | MPJPE p95 33,8 mm | Chủ yếu do tay ra ngoài khung hình; chấp nhận và gắn cờ |
| Trần đề xuất của Grounding DINO | Khoảng 2–3 % đoạn không thể nhận đúng | Thêm bộ đề xuất khác nếu cần |
| Khoảng cách sim – thật (mục 4.9) | Số thật sẽ kém hơn sim | Kiểm lại khi có dữ liệu thật |

---

## 9. Thuật ngữ

### 9.1. Dữ liệu và sim

| Thuật ngữ | Nghĩa |
|---|---|
| **Demo** | Một lần người thực hiện tác vụ trước rig 4 camera |
| **Đoạn** (clip) | Một khoảng của demo quanh một lần cầm vật. Tên đoạn có dạng `<bộ dữ liệu>__<chuỗi>__<số>` |
| **Khung** (frame) | Một thời điểm. Mỗi khung có 4 ảnh, một ảnh cho mỗi camera |
| **Khung-tay** | Một tay ở một khung. Một khung có tối đa 2 khung-tay |
| **GT** (ground truth) | Đáp án đúng từ HOT3D/ARCTIC: pose vật, lưới tay MANO, mask render. Chỉ dùng để chấm |
| **HOT3D / ARCTIC** | Hai bộ dữ liệu tay–vật có GT 3D. HOT3D quay bằng kính Aria (trục z hướng lên) và Quest 3 (trục y hướng lên) |
| **Rig** | Giàn 4 camera D435 cố định quanh bàn, đặt theo vị trí cam1/3/5/7 của rig Pi thật |
| **D435** | Camera RGB-D của Intel RealSense. Độ sâu có nhiễu tăng theo bình phương khoảng cách |
| **K, nội tham số** | Ma trận 3×3 chiếu điểm 3D trong hệ camera lên pixel |
| **Pose camera, ngoại tham số** | Ma trận 4×4 vị trí và hướng của camera trong hệ rig |
| **Hệ thế giới / hệ rig** | Hệ toạ độ cố định chung cho các camera và bàn |
| **Isaac Sim** | Phần mềm mô phỏng và render của NVIDIA, dùng để tạo ảnh 4 camera |
| **Lượt A / lượt B** | Render không tay / có tay (mục 4.6) |
| **Vật nhiễu** (distractor) | 3 vật tĩnh thêm vào bàn để thử khâu nhận diện. "Cùng loại" là cùng nhóm với vật đích, ví dụ hai chai tương |
| **`rig_place`** | Bước xoay và dịch cảnh gốc lên bàn rig cố định, thêm tấm đỡ, cắt đoạn tại khung xuyên bàn |
| **Tấm đỡ / cột đỡ** | Khối hộp đỡ vật ở những chỗ vật nằm yên ngoài mặt bàn (trong cảnh gốc vật nằm trên kệ hoặc ghế) |
| **dev / test** | Tập để chỉnh / tập chỉ chạy một lần (mục 4.8) |
| **z-up / y-up** | Trục nào hướng lên trời. HOT3D Quest là y-up; đây là nguồn của lỗi ngày 29/11 |

### 9.2. Tay

| Thuật ngữ | Nghĩa |
|---|---|
| **MANO** | Mô hình tay tham số: tư thế θ (góc 15 khớp + hướng gốc) và hình dáng β (10 số). Sinh ra lưới 778 đỉnh và các khớp |
| **21 khớp** | 16 khớp MANO + 5 đầu ngón, theo thứ tự OpenPose (0 = cổ tay, 4/8/12/16/20 = đầu ngón cái/trỏ/giữa/áp út/út) |
| **WiLoR** | Mô hình dò tay (YOLO) và ước lượng MANO từ một ảnh màu. Giấy phép CC-BY-NC-ND (phi thương mại) |
| **mv** (multi-view) | Bước ghép kết quả WiLoR của 4 camera thành tay 3D |
| **Tam giác hoá** | Tìm điểm 3D từ các điểm 2D của cùng một khớp ở nhiều camera |
| **Tay ma** | Tay 3D giả, sinh ra khi ghép nhầm tay trái ở camera này với tay phải ở camera khác |
| **Không gian trống** (free space) | Vùng giữa camera và bề mặt mà camera đo được. Ở đó không thể có vật hay tay |
| **Khớp MANO bằng RGB-D** (`fit_mano`, biến thể `pc`) | Tối ưu MANO cho khớp điểm 2D và point cloud của tay |
| **Point cloud** | Tập điểm 3D sinh ra khi chiếu ngược ảnh độ sâu |
| **Kabsch** | Thuật toán tìm phép xoay và dịch tốt nhất giữa hai tập điểm tương ứng |

### 9.3. Nhận diện vật

| Thuật ngữ | Nghĩa |
|---|---|
| **Vật đích** | Vật mà người trong demo tương tác |
| **Grounding DINO** | Mô hình nhận câu chữ và ảnh, trả về các hộp chứa vật khớp với câu |
| **Điểm text** | Mức Grounding DINO cho rằng hộp khớp với tên vật |
| **SAM 2** | Mô hình cắt mask từ hộp. Bản video lan mask theo thời gian |
| **Grounded-SAM 2** | Grounding DINO + SAM 2 chạy nối tiếp |
| **Mask** | Ảnh nhị phân đánh dấu pixel thuộc vật |
| **Giả thuyết** (hypothesis) | Một ứng viên vật đích trong 3D, gom từ các camera |
| **GT có trong giả thuyết** | Vật đúng có nằm trong tập ứng viên không. Đây là trần của khâu chọn |
| **Lọc tay** (`--hand_filter`) | Bỏ ứng viên là chính bàn tay hoặc cẳng tay (kiểm 3D theo MANO dự đoán) |
| **Chạm ≥ 3 khung** (`TOUCH_RUN`) | Cái chạm chỉ được tính khi kéo dài ít nhất 3 khung liên tiếp |
| **Lọc "vật đơn lẻ"** (`--single_obj`, `mask3d`) | Dùng độ sâu để giữ đúng một cụm 3D trong mask khung đầu (mục 3.2, bước 5) |
| **IoU** | Diện tích giao chia diện tích hợp giữa mask dự đoán và mask GT; 1 là trùng hoàn toàn |
| **Mask GT / mask dự đoán** | Mask từ renderer (đáp án) / mask từ Grounded-SAM 2 (pipeline) |

### 9.4. Pose vật

| Thuật ngữ | Nghĩa |
|---|---|
| **Pose 6DoF** | Vị trí (3 số) và hướng (3 góc) của vật, viết dưới dạng ma trận 4×4 trong SE(3) |
| **T(t), ΔT(t)** | Pose của vật ở khung t; chuyển động so với khung đầu, ΔT(t) = T(t)·T(0)⁻¹ |
| **Model-free** | Lúc chạy không có lưới CAD của vật; lưới được dựng từ chính demo. Lưới GT chỉ dùng để render và chấm |
| **Lưới dựng lại** (recon mesh) | Lưới vật dựng từ 5 khung tĩnh đầu của 4 camera bằng Poisson |
| **Poisson** | Thuật toán dựng mặt kín từ điểm có pháp tuyến |
| **Lọc cụm khi dựng lưới** (`--recon_filter`) | Chỉ giữ cụm điểm chính trước khi dựng lưới |
| **FoundationPose** | Mô hình ước lượng và bám pose 6DoF từ RGB-D và một lưới vật (2024) |
| **Đăng ký** (registration) | Tìm pose từ đầu, không có pose khung trước |
| **Bám** (tracking) | Tinh chỉnh pose từ pose khung trước |
| **Refine** | Một vòng tinh chỉnh của FoundationPose; dùng 2 vòng mỗi khung |
| **Health / kiểm bóng hình** | Độ khớp giữa bóng render theo pose và mask. Thấp thì đăng ký lại |
| **Mất dấu** | Khung không có pose hợp lệ |
| **Vật đối xứng** | Có phép xoay khác 0 mà vật trông giống hệt. Dò trên lưới GT: lệch < 0,5 % đường kính |
| **Vật gần đối xứng** | Gần như đối xứng, trừ một chi tiết nhỏ (quai cốc, nhãn chai). Bộ bám dễ nhảy sang tư thế xoay sai mà bóng hình vẫn khớp |

### 9.5. Đánh giá

| Thuật ngữ | Nghĩa |
|---|---|
| **MPJPE / PVE** | Sai số trung bình 21 khớp / 778 đỉnh của tay |
| **ADD-rel / ADD-S-rel / ADD(-S)-rel** | Sai số chuyển động của vật (mục 5.3) |
| **Khung đang di chuyển** | Vật GT đã dịch > 10 mm hoặc xoay > 5° so với khung đầu |
| **Đoạn nhận đúng** | Đoạn mà khối B chọn đúng vật |
| **Trung vị / p95** | Mức sai điển hình / mức sai của phần đuôi |
| **> 20 mm** | Tỉ lệ khung hỏng. Đây là chỉ số dùng để chấm pose vật |
| **KTC 95 %** | Khoảng tin cậy, tính bằng bootstrap theo đoạn |
| **So cặp** | So hai cấu hình trên cùng từng đoạn |
| **Điểm %** | Hiệu giữa hai tỉ lệ phần trăm |
| **Cận trên** | Kết quả khi thay một khâu bằng đáp án đúng (ví dụ mask GT). Cho biết khâu đó còn làm mất bao nhiêu |

### 9.6. Mã cấu hình và tên lượt chạy

| Mã | Nghĩa |
|---|---|
| `A_rig2`, `B_rig2` | Render lượt A / B của cảnh rig2 (sau khi sửa trục và dùng `rig_place`) |
| `fit_mano/rig2_v1` | Kết quả tay. `fit:pc` = biến thể khớp 2D + point cloud |
| `target_id/B_rig2` | Nhận diện, bản cũ (không lọc vật đơn lẻ) |
| `target_id/B_rig2_m3` | Nhận diện có `--single_obj` |
| `<lượt>_rig2_recon_pred` | Pose vật với lưới dựng lại và mask dự đoán, bản cũ |
| `..._pred_s1` / `_s2` / `_s3` | Các cấu hình sửa mask (mục 6.3); **s2 là bản chốt** |
| `..._recon_gtm` | Như trên nhưng dùng mask GT (cận trên) |
| `..._recon_gtm_f` | Mask GT + lọc cụm khi dựng lưới (cận trên so được công bằng với s2) |

---

## 10. Bản đồ file và lệnh

**Mã nguồn:** `task_grasp_data/palm/sim/`

| Nhóm | File |
|---|---|
| Chuẩn bị dữ liệu | `select_clips.py`, `export_clips.py` (xoay Quest về z-up), `hot3d_scene_objs.py`, `rig_pi4.py`, `rig_place.py`, `support_geom.py`, `place_distractors.py` |
| Render và kiểm render | `render_isaac.py`, `qa_render.py`, `d435.py` |
| Khối A: tay | `eval_hand.py` (mv), `fit_mano.py` |
| Khối B: nhận diện | `target_id.py`, `mask3d.py`, `pred_masks.py` |
| Khối C: pose vật | `eval_objpose.py`, `fp_multi.py`, `fp_env.py` |
| Tổng hợp | `agg_hand.py`, `agg_tid.py`, `agg_rel.py`, `eval_contact.py` |
| Xem kết quả | `support_viewer.py` (viser, cổng 8097), `viz_rig2_clip.py`, `viz_hand_cases.py` |
| Chuỗi chạy | `run_rig2_pc.sh` (render → tay → nhận diện → vật, dev rồi test); `run_maskfix_dev.sh`, `run_maskfix_dev2.sh`, `run_maskfix_test.sh` (sửa mask) |

**Dữ liệu:** `recordings/task_grasp_data/palm_sim/`

| Thư mục / file | Nội dung |
|---|---|
| `clips_rig2_d3.json` | Danh sách 145 đoạn kèm chia tập, cách đặt bàn, vật nhiễu. Có thêm `_dev.json` / `_test.json` |
| `clips/` | GT đã xuất: pose vật, lưới và 21 khớp của tay |
| `render/{A,B}_rig2/<đoạn>/cam0..3/{rgb,depth,mask}` | Ảnh render; `cams.json` chứa K, pose camera, bàn |
| `fit_mano/rig2_v1/` | Tay: `obs/` (WiLoR + mv), `fit/` (MANO), `summary.json` |
| `target_id/<lượt chạy>/` | Mask vật đích, giả thuyết, `summary.partial.jsonl` |
| `eval_obj/<lượt chạy>/` | Pose vật, lưới dựng lại (`_recon.ply`) |
| `eval_obj/agg_maskfix_{A,B}_{dev,test,all}.json` | Bảng tổng hợp cuối |
| `review/rig2_videos/` | 10 video so sánh để xem bằng mắt |

**Lệnh chạy một khối** (từ `task_grasp_data`, đoạn nằm trong danh sách `--clips`):

```bash
# A: tay (env palm_rt)
python -m palm.sim.fit_mano --data $D --pass B_rig2 --name rig2_v1 --clips $CL --stage all --free_gate 0.5 --variants kp2d,pc
# B: nhận diện (env palm_gsam)
python -m palm.sim.target_id --data $D --pass B_rig2 --name B_rig2_m3 --hands fit_mano/rig2_v1/fit:pc \
    --ws $D/gsam_ws --clips $CL --max_commit_gb 24 --hand_filter --single_obj
# C: pose vật (env palm_fp)
python -m palm.sim.eval_objpose --data $D --pass B_rig2 --name B_rig2_recon_pred_s2 --mesh recon --batched --graph 1 \
    --clips $CL --mask_src target_id/B_rig2_m3 --hand_src fit_mano/rig2_v1/fit:pc --recon_filter 1
```

Mọi bước đều có checkpoint: chạy lại cùng lệnh thì tự tiếp tục từ đoạn chưa xong.
