# Giai đoạn 2: dự đoán vùng chạm của tay trên vật, theo từng khung

Trạng thái: **đề xuất, chờ bạn duyệt** (01/12/2026). Chưa viết code.

Tổng kết giai đoạn 1 ở [03_tong_ket_giai_doan_1.md](03_tong_ket_giai_doan_1.md). Giai đoạn 1 **đóng băng** từ 01/12: không sửa code, không chạy lại; giai đoạn 2 chỉ đọc đầu ra đã có (mục 2.1).

---

## 0. Tóm tắt

- **Bài toán:** ở mỗi khung của demo, từ tay (MANO) và vật (lưới dựng lại + pose) của giai đoạn 1, dự đoán **vùng chạm** của từng ngón tay trên bề mặt vật. Mỗi vùng chạm có một **tâm** (điểm khả năng chạm cao nhất) và lan ra xung quanh theo Gaussian, thành **heatmap**.
- **Biểu diễn:** mỗi (khung, tay, ngón) là một Gaussian trên bề mặt: tâm, pháp tuyến, độ rộng σ, xác suất p. Từ cùng các Gaussian đó tính ra heatmap trên point cloud của vật và trên lưới dựng lại. Độ lan đo theo **đường đi trên bề mặt** (trắc địa), để vết chạm ở viền miệng lan liền sang hai mặt mà không xuyên qua thành (mục 3.4).
- **Bề mặt chính để tính vùng chạm:** point cloud tích luỹ của vật, với **pháp tuyến tính riêng theo từng camera**. Lưới dựng lại của giai đoạn 1 chỉ dùng để hiển thị, vì nó không giữ được mặt trong của vật lõm như bát, cốc (mục 3.0).
- **Thuật toán chiếu:** khoảng cách có dấu từ bề mặt ngón tay tới bề mặt vật (điểm gần nhất + dấu trong/ngoài), có lọc theo pháp tuyến. Vùng lồng vào nhau được tính là chạm. Cách này nối tiếp ContactOpt, TOCH và pipeline tiếp xúc `contactsim` bạn đã làm trước đây.
- **GT:** cùng thuật toán chiếu, áp lên tay GT và lưới vật GT ở pose GT. Tham số của định nghĩa GT được **chốt trước khi chạy**, không chỉnh theo kết quả.
- **Dev/test:** như giai đoạn 1 (40 / 105 đoạn, lượt B). Chỉ soi lỗi và chỉnh trên dev; test chạy một lần.
- **Chạy trên CPU của PC**, mỗi đoạn có checkpoint. Không cần GPU, không đụng Isaac.

---

## 1. Nhận định của bạn, sau khi kiểm tra

Tôi kiểm nhanh trên dev (40 đoạn, cách 3 khung lấy 1, 1.158 khung-tay đang chạm theo GT) và tra tài liệu. Kết quả:

| Nhận định của bạn | Đánh giá | Bằng chứng / điều chỉnh |
|---|---|---|
| Phải dự đoán được vùng chạm kể cả khi tay và vật lồng vào nhau | **Đúng, và cần cho cả GT** | Chính tay GT của HOT3D cũng lồng vào vật: độ lún sâu nhất trung vị **4,1 mm**; 93 % khung-tay đang chạm lún > 2 mm, 43 % lún > 5 mm, 8 % lún > 10 mm. Lý do: ngón tay thật mềm và bẹp xuống khi ấn, còn MANO là lưới cứng. Vì vậy phần lồng vào **phải được hiểu là chạm**, không phải lỗi (ContactOpt cũng cho phép lún 2 mm mà không phạt). Tay dự đoán lún tương tự (trung vị 3,4 mm) |
| GT = lưới vật GT + tay GT, đưa qua cùng thuật toán chiếu | **Đúng trong sim** | Ảnh sim được render từ đúng tay GT và vật GT, nên vùng chạm tính từ hai thứ đó là "sự thật" của cảnh. Ngoài đời thì khác: tay GT của HOT3D có sai số vài mm so với tay người thật |
| Độ chính xác phụ thuộc vào hai GT hơn là thuật toán chiếu | **Đúng một nửa, cần chỉnh** | (1) Thuật toán chiếu **là một phần của định nghĩa GT**: đổi ngưỡng hay σ thì GT đổi theo. Nếu chỉnh tham số trong lúc nhìn kết quả thì có thể "chỉnh thước đo" cho số đẹp lên. Vì vậy tham số của định nghĩa GT phải chốt trước. (2) Phía dự đoán, thuật toán quyết định lỗi của giai đoạn 1 lan sang ra sao. Ví dụ: ở 18,5 % khung-tay đang chạm, tay dự đoán **hở** khỏi vật dự đoán > 4 mm (15,9 % hở > 10 mm, phần lớn do pose vật hỏng hoặc nhận sai vật). Một luật "cách < 4 mm mới là chạm" sẽ bỏ sót toàn bộ những khung đó, còn một luật mềm theo khoảng hở thì cho xác suất giảm dần. Vì vậy cần tách: **định nghĩa GT cố định** và **bộ dự đoán được phép có thêm tham số chống nhiễu**, chỉnh trên dev |
| Điểm chạm cao nhất có xác suất đúng cao nhất, lan ra theo Gaussian | **Đúng, kèm hai điều chỉnh** | (1) Vùng chạm thật là một mảng (đệm ngón rộng 15–20 mm), không phải một điểm. Tâm nên là trọng tâm của vết lún chiếu lên mặt vật, không phải điểm lún sâu nhất (điểm lún sâu nhất hay lệch về mép vết). (2) Gaussian chỉ là "độ nóng", chưa phải xác suất. Muốn gọi là xác suất thì phải **hiệu chỉnh trên dev**: chọn σ và p sao cho điểm có độ nóng 0,7 thật sự nằm trong vùng chạm GT khoảng 70 % số lần |
| Lan trên mesh hoặc trên point cloud | **Phải lan theo bề mặt (trắc địa) trên cả hai** | Đo trên bát và cốc trắng của dev (mục 3.4): lan theo khoảng cách thẳng (Euclid) **rò xuyên thành**; Euclid kèm lọc pháp tuyến hết rò nhưng **cắt đứt ở viền miệng**; chỉ lan trắc địa vừa liền mạch qua viền vừa không rò. Bản đầu của kế hoạch này dùng Euclid + lọc pháp tuyến cho point cloud; đã sửa |
| Phân biệt mặt trong / mặt ngoài của vật thành mỏng | **Được trên point cloud, không đáng tin trên lưới dựng lại** | Thành dày: bát 10 mm, cốc 4–5,5 mm, đĩa 5,6 mm, bình 0,8 mm; điểm D435 lệch mặt thật trung vị 0,9–1,3 mm. Pháp tuyến tính riêng từng camera đúng phía ở 92–100 % điểm mặt ngoài và 78–100 % điểm mặt trong. Lưới dựng lại của giai đoạn 1 chỉ phủ 30–46 % mặt trong (mục 3.0) |
| Chuyển vùng chạm sang point cloud thu từ camera | **Được, nhưng point cloud từng khung thiếu phần lớn vùng chạm** | Chỉ **37 %** điểm của vùng chạm GT được ít nhất một camera thấy, và chỉ 20 % khung-tay thấy được ≥ 50 % vùng chạm. Lý do: chính ngón tay che chỗ nó chạm. Đề xuất hai loại point cloud: (a) **point cloud tích luỹ của vật**, lấy từ các khung tĩnh đầu (chưa bị che) rồi dời theo pose vật, nên phủ gần đủ vùng chạm (trừ đáy); (b) point cloud từng khung, có báo tỉ lệ vùng chạm thấy được |
| Chiếu theo pháp tuyến, hoặc thuật toán phù hợp | **Dùng điểm gần nhất + dấu, pháp tuyến để lọc** | Chiếu theo tia pháp tuyến (kiểu TOCH) dễ sai khi điểm bắt đầu nằm trong vật và ở mép hay chỗ lõm. Điểm gần nhất cho cùng kết quả ở mặt phẳng trơn và ổn định hơn ở mép. Pháp tuyến dùng để (i) chỉ nhận mặt ngón đối diện mặt vật, (ii) chọn đúng mặt khi ngón lún qua vật mỏng. Chiếu theo tia TOCH sẽ được thử như một biến thể trên dev |

Lưu ý về con số: phép kiểm phía dự đoán dùng lưới GT dời theo chuyển động dự đoán (giống `eval_contact` ở giai đoạn 1), nên chưa tính sai số hình dạng của lưới dựng lại. Dấu trong/ngoài lấy theo pháp tuyến của 12 điểm mặt gần nhất. Đây là ước lượng nhanh để lập kế hoạch, không phải kết quả chính thức.

---

## 2. Đầu vào và đầu ra

### 2.1. Đầu vào (đầu ra đóng băng của giai đoạn 1, lượt B)

| Thứ | Nguồn |
|---|---|
| Tay: 2 tay × 778 đỉnh MANO mỗi khung | `fit_mano/rig2_v1/fit/<đoạn>__pc.npz` (`V`) |
| Lưới vật dựng lại | `eval_obj/B_rig2_recon_pred_s2/<đoạn>_recon.ply` |
| Pose vật mỗi khung | `eval_obj/B_rig2_recon_pred_s2/<đoạn>.npz` (`fused`, `health`) |
| Mask vật đích (để lấy point cloud) | `target_id/B_rig2_m3/<đoạn>.npz` |
| Ảnh độ sâu 4 camera, K, pose camera | `render/B_rig2/<đoạn>/`; nhiễu D435 với cùng seed như giai đoạn 1 |

**Đặt bề mặt vật vào khung t:**
- Point cloud tích luỹ được đo ở hệ thế giới tại các khung tĩnh đầu, nên chỉ cần dời bằng chuyển động dự đoán ΔT(t) = F(t)·F(0)⁻¹, với F là `fused`. Không cần thêm thông tin gì.
- Lưới dựng lại (chỉ để hiển thị): file `.ply` lưu lưới đã dời gốc về tâm nhưng không lưu độ dời `c0`. Bước S0 khôi phục `c0` bằng cách khớp tịnh tiến lưới với point cloud các khung tĩnh đầu. Việc này không đổi code hay kết quả của giai đoạn 1.

### 2.2. Đầu ra (mỗi đoạn, mỗi khung)

| Thứ | Nội dung |
|---|---|
| **Gaussian chạm** | Mỗi (tay, vùng tay): xác suất chạm p, tâm c (hệ vật và hệ thế giới), pháp tuyến n, độ rộng σ, độ lún sâu nhất, cờ chất lượng |
| **Heatmap trên point cloud tích luỹ** (chính) | Giá trị 0–1 cho từng điểm, từng ngón và tổng hợp (lưu dạng thưa) |
| **Heatmap trên point cloud từng khung** | Như trên, kèm tỉ lệ vùng chạm thấy được |
| **Heatmap trên lưới dựng lại** (hiển thị) | Chuyển từ point cloud tích luỹ sang đỉnh lưới gần nhất cùng phía pháp tuyến; gắn cờ ở vùng lưới không có điểm đỡ |

12 kênh = 2 tay × (ngón cái, trỏ, giữa, áp út, út, lòng bàn tay). Lòng bàn tay cần cho các kiểu cầm cả bàn tay (cốc, bình).

---

## 3. Phương pháp

### 3.0. Bề mặt vật dùng để tính vùng chạm

Kiểm trên 5 vật thành mỏng / lõm của dev (bát, cốc trắng, cốc hoa văn, đĩa tre, bình), so lưới GT, lưới dựng lại của giai đoạn 1 và point cloud D435 của 5 khung tĩnh đầu. Ảnh mặt cắt: `palm_sim/review/stage2_thanh_mong/mat_cat_diem.png`.

| | Bát | Cốc trắng | Cốc hoa văn | Đĩa | Bình |
|---|---|---|---|---|---|
| Thành dày (GT) | 10 mm | 4,4 mm | 4,0 mm | 5,6 mm | 0,8 mm |
| Mặt trong GT có điểm quan sát cách ≤ 3 mm | 61 % | 81 % | 75 % | 74 % | 91 % |
| Mặt trong GT có lưới dựng lại cách ≤ 3 mm | 33 % | 46 % | 44 % | 30 % | 93 % |
| Pháp tuyến **từng camera** đúng phía: mặt ngoài / mặt trong | 96 / 100 % | 94 / 78 % | 92 / 80 % | 64 / 99 % | 98 / 83 % |
| Pháp tuyến **gộp** kiểu giai đoạn 1 (quay ra xa tâm): ngoài / trong | 96 / 3 % | 99 / 20 % | 99 / 34 % | 62 / 1 % | 98 / 81 % |

**Đọc bảng:**
- **Nguyên lý:** camera chỉ thấy được mặt nào quay về phía nó.
  - Một camera nhìn chéo vào bát thấy hai loại mặt:
    - thành gần là **mặt ngoài**, quay ra ngoài, tức là quay về camera;
    - thành xa và đáy trong (nhìn qua miệng bát) là **mặt trong**, quay vào lòng bát, cũng tức là quay về camera.
  - Ở cả hai trường hợp, pháp tuyến thật (chiều từ vật ra không khí) đều hướng về camera. Vì vậy chỉ cần: tính pháp tuyến từ các pixel lân cận *trong cùng ảnh độ sâu* (tích chéo của hai vector tiếp tuyến theo hàng và theo cột), rồi lật cho nó hướng về camera đó. **Không cần biết điểm là "trong" hay "ngoài".**
  - Kiểm trên một camera nhìn chéo vào bát (dev, khung 0; ảnh `palm_sim/review/stage2_thanh_mong/bat_mot_camera.png`):
    - 44 % pixel của vật là mặt trong;
    - pháp tuyến đúng phía ở 95,1 % pixel mặt ngoài và 99,8 % pixel mặt trong;
    - chiều pháp tuyến (ra xa trục hay vào trục bát) khớp nhãn GT trong/ngoài ở 97 % pixel.
  - Sai còn lại rải rác ở chỗ camera nhìn gần như song song với mặt (góc xiên), nơi pháp tuyến nhiễu.
- **Ở biên nhảy độ sâu** (viền gần che thành xa, độ sâu nhảy từ khoảng 0,75 m lên 0,9 m), hai pixel lân cận nằm trên hai mặt khác nhau nên hướng pháp tuyến kém chính xác. Chiều (về phía camera) vẫn đúng ở 99 % số pixel này. Ngưỡng 1,5 cm với bước 3 px loại 26 % pixel, quá tay; ngưỡng và cách xử lý sẽ chỉnh trên dev.
- **Ghép 4 camera:** cùng một chỗ trên thành, camera phía ngoài cho điểm mặt ngoài, camera phía bên kia (nhìn qua miệng bát) cho điểm mặt trong. Hai lớp điểm cách nhau 4–10 mm nhưng pháp tuyến ngược chiều, nên vẫn tách được: khi chiếu ngón tay và khi lan heatmap, chỉ ghép những điểm có pháp tuyến phù hợp.
- Giai đoạn 1 gộp điểm rồi quay pháp tuyến "ra xa tâm vật". Cách này đúng với mặt ngoài nhưng sai với mặt trong lòng bát/cốc, nên Poisson sinh bọt và hai lớp, và lưới thiếu phần lớn mặt trong. Đây là hạn chế mới tìm ra của giai đoạn 1 (đã đóng băng). Nó ít ảnh hưởng tới pose, nhưng ảnh hưởng nhiều tới vùng chạm.
- Thử nhanh dựng lại bằng Poisson với pháp tuyến từng camera chưa khá hơn (bát 17–19 %, cốc trong / ngoài 48 / 86 %). Dựng lưới thành mỏng cho tốt là việc riêng, không làm trong giai đoạn 2.

**Chốt:**
- Bề mặt chính để tính vùng chạm là **point cloud tích luỹ**: điểm trong mask vật của 4 camera ở các khung tĩnh đầu, nhiễu D435 như giai đoạn 1, pháp tuyến tính theo từng camera.
  - Gộp voxel 1,5 mm **tách theo hướng pháp tuyến**: điểm cùng voxel nhưng pháp tuyến ngược chiều thì giữ thành hai điểm. Nếu trộn chung, hai pháp tuyến ngược chiều triệt tiêu nhau. Điều này quan trọng với thành mỏng hơn nhiễu, như bình 0,8 mm.
- Lưới dựng lại chỉ dùng để hiển thị.
- Vùng chạm GT tính trên lưới GT.

### 3.1. Chia vùng tay

Mỗi đỉnh MANO thuộc một vùng (5 ngón + lòng bàn tay), xác định theo trọng số skinning lớn nhất của MANO, cùng cách chia khớp → phần như `contactsim/hands.py`. Cả hai tay dùng chung chỉ số đỉnh.

### 3.2. Khoảng cách có dấu và chiếu lên mặt vật

Với mỗi đỉnh h của vùng tay k, pháp tuyến n_h:
1. Tìm điểm gần nhất q(h) trên mặt vật, **chỉ trong các điểm có pháp tuyến ngược chiều ngón** (n_h · n_q < 0). Điều kiện này loại mặt bên kia của vật mỏng và loại mu ngón.
2. Khoảng cách có dấu d(h) = ±‖h − q(h)‖; âm nếu h nằm trong vật.
   - Trên lưới GT: dấu xác định bằng **số vòng quấn tổng quát** (generalized winding number). Bài học từ `contactsim`: lấy dấu theo pháp tuyến của một điểm gần nhất thì sai ở mép vật và với lưới hở.
   - Trên point cloud: dấu lấy theo tổng hình chiếu lên pháp tuyến của 12 điểm gần nhất (cách đã dùng cho HOT3D trước đây).
3. Trọng số chạm của đỉnh:
   - GT: w(h) = 1 nếu d(h) ≤ τ, ngược lại 0.
   - Dự đoán: w(h) = 1 nếu d(h) ≤ τ, ngược lại exp(−((d(h) − τ)/τ_g)²), tức là hở càng xa thì xác suất càng giảm.
   - Lún vào vật (d < 0) luôn tính là chạm. Lún sâu hơn D_max thì vẫn tính chạm nhưng gắn cờ.

### 3.3. Từ vết chạm sang Gaussian

Với mỗi vùng tay k:
- **Xác suất:** p_k = max w(h) trên các đỉnh của vùng.
- **Tâm:** c_k = trọng tâm có trọng số w của các điểm chiếu q(h) (chỉ lấy đỉnh có w ≥ 0,5·p_k), rồi chiếu lại lên mặt vật. Pháp tuyến n_k lấy tại c_k.
- **Độ rộng:** σ_k = sqrt(spread_k² + (a_k/2)²), kẹp trong [3; 10] mm (lòng bàn tay ≤ 20 mm).
  - spread_k: độ trải của các điểm chiếu quanh tâm.
  - a_k = sqrt(R_k · lún_k): bán kính vết bẹp kiểu Hertz, với R_k ≈ 8 mm cho đầu ngón, 30 mm cho lòng bàn tay.
  - Đây đúng là công thức của `contactsim/splats.py`.
- **Phía dự đoán:** σ_k,dự đoán = sqrt(σ_k² + σ_u²), trong đó σ_u là độ bất định của giai đoạn 1, hiệu chỉnh trên dev.

### 3.4. Heatmap

Với điểm x trên bề mặt:

h_k(x) = p_k · exp(−g(x, c_k)² / (2σ_k²))

- g là khoảng cách **trắc địa** (đi trên bề mặt), tính bằng Dijkstra trong bán kính 3σ:
  - trên lưới (GT): theo cạnh lưới;
  - trên point cloud: theo đồ thị chỉ nối hai điểm khi chúng cách nhau ≤ 4 mm **và** pháp tuyến lệch nhau < 60°. Hai mặt của một thành mỏng có pháp tuyến ngược chiều nên không được nối với nhau. Ở viền miệng, pháp tuyến xoay dần qua phần bo tròn, nên đồ thị đi liền từ mặt trong sang mặt ngoài.
- **Không lọc theo pháp tuyến của tâm** khi lan. Bản đầu của kế hoạch có điều kiện n_x · n_k > 0, nhưng điều kiện đó cắt đứt vết chạm ở viền miệng, nên đã bỏ.
- Heatmap tổng: H(x) = 1 − ∏_k (1 − h_k(x)), là xác suất có ít nhất một vùng tay chạm x.
- "Điểm chạm cao nhất" của vùng k là c_k, có giá trị p_k.

**Kiểm trên dev, σ = 8 mm** (giá trị là độ nóng trung bình của từng dải điểm):
- Ca 1: tâm ở đỉnh viền miệng; đo ở dải mặt trong và dải mặt ngoài, cách viền 3–12 mm.
- Ca 2: tâm ở mặt ngoài, thấp hơn viền 35 mm; đo ở mặt trong ngay bên kia thành (rò).

| Cách lan | Bát, lưới GT: ca 1 trong / ngoài; ca 2 rò | Bát, point cloud | Cốc trắng, lưới GT | Cốc trắng, point cloud |
|---|---|---|---|---|
| Euclid | 0,36 / 0,57; **rò 0,27** | 0,37 / 0,49; **rò 0,30** | 0,49 / 0,52; **rò 0,43** | 0,52 / 0,50; **rò 0,40** |
| Euclid + lọc pháp tuyến | **0,14** / 0,57; rò 0 | **0,00** / 0,47; rò 0 | 0,24 / 0,52; rò 0 | 0,50 / 0,27; rò 0,07 |
| **Trắc địa** | 0,13 / 0,46; rò 0 | 0,20 / 0,45; rò 0,01 | 0,37 / 0,36; rò 0 | 0,48 / 0,37; rò 0,14 |

- Trắc địa là cách duy nhất vừa lan liền qua viền vừa không rò trên lưới.
- Trên point cloud cốc còn rò 0,14, do pháp tuyến nhiễu ở thành 4–5 mm. Bán kính nối và góc lệch tối đa sẽ được chỉnh trên dev (thuộc bộ dự đoán, không thuộc định nghĩa GT).
- Viền bát dày 10 mm: tâm ở mép ngoài của viền thì lan sang mặt ngoài nhiều hơn mặt trong. Điều này đúng về hình học.

Lưu trữ: các Gaussian là biểu diễn gốc, còn heatmap trên mỗi bề mặt được tính lại từ Gaussian khi cần.

### 3.5. Các biến thể phía dự đoán (chọn trên dev)

| Mã | Nội dung |
|---|---|
| v0 | Giống hệt định nghĩa GT (cứng: hở > τ là không chạm) |
| v1 | + hở mềm (τ_g) + σ_u, hiệu chỉnh trên dev |
| v2 | v1 + làm mượt theo thời gian trong **hệ vật**: khi cầm ổn định, tâm chạm trên vật gần như không đổi, nên lọc trung vị theo cửa sổ vài khung để bớt nhấp nháy và bớt khung pose hỏng lẻ |
| v3 | v1 nhưng chiếu theo tia pháp tuyến kiểu TOCH, để so với điểm gần nhất |

### 3.6. Tham số của định nghĩa GT (chốt trước, không chỉnh theo kết quả)

| Tham số | Giá trị đề xuất | Lý do |
|---|---|---|
| τ (khoảng hở vẫn tính chạm) | 4 mm | Bằng ngưỡng của `contactsim` và pipeline HOT3D trước đây; nằm giữa ContactOpt (1 mm + lún 2 mm), TOCH (±2 mm) và GraspTTA (5 mm khi chấm) |
| D_max (lún sâu tối đa, quá thì gắn cờ) | 15 mm | 90 % khung-tay GT lún ≤ 10 mm |
| Lọc pháp tuyến | n_h · n_q < 0 | Ngón phải đối diện mặt vật |
| σ | Công thức 3.3, kẹp [3; 10] mm, lòng bàn tay 20 mm | Như `contactsim` |
| Ngưỡng "có chạm" khi chấm | p ≥ 0,5 | |

---

## 4. Đánh giá

### 4.1. Khung được chấm

Khung có ít nhất một tay GT cách vật ≤ 3 cm, vật trong vùng làm việc và ít nhất 2 camera thấy vật (như giai đoạn 1). Báo riêng cho:
- tất cả các đoạn, và các đoạn nhận đúng vật;
- nhóm vật thành mỏng / lõm (bát, cốc, bình, đĩa, ấm), tách vùng chạm ở mặt trong, mặt ngoài và viền miệng.

Để so heatmap dự đoán (trên point cloud) với GT (trên lưới GT), giá trị dự đoán tại mỗi đỉnh lưới GT lấy từ điểm point cloud gần nhất có pháp tuyến cùng phía, trong bán kính 5 mm; không có điểm nào thì lấy 0.

### 4.2. Đưa dự đoán và GT về cùng hệ

Vị trí chạm có ý nghĩa nhất là **vị trí trên vật**, nên so trong **hệ vật**:
- Dự đoán: tính trong hệ thế giới từ tay dự đoán và lưới dựng lại ở pose dự đoán, rồi đổi sang hệ vật bằng pose dự đoán. Lưới dựng lại được neo vào hệ vật GT bằng khung đầu, giống cách ADD-rel làm ở giai đoạn 1.
- GT: tính từ tay GT và lưới GT, đổi sang hệ vật bằng pose GT.
- Sai số gồm cả sai số tay, sai số pose vật ở khung đó và sai số hình dạng của lưới dựng lại. Báo kèm sai số trong hệ thế giới.

### 4.3. Chỉ số

| Mã | Chỉ số | Nghĩa |
|---|---|---|
| M1 | Precision / Recall / F1 của "vùng tay k có chạm" | Bắt đúng ngón nào đang chạm |
| M2 | Sai số tâm (mm): trung vị, p90, tỉ lệ ≤ 10 mm, chỉ trên các ngón bắt đúng | Chạm đúng chỗ trên vật. 10 mm ≈ nửa bề rộng đệm ngón |
| M3 | Trên lưới GT: AUROC của heatmap dự đoán đối với vết chạm GT; độ hiệu chỉnh (ECE); soft-IoU giữa hai heatmap | Heatmap có xếp hạng đúng không, và có đúng nghĩa xác suất không |
| M4 | M1–M3 trên point cloud tích luỹ; tỉ lệ vùng chạm thấy được và M3 trên point cloud từng khung | Kết quả trên point cloud |

### 4.4. Tách nguồn lỗi (như `eval_contact` ở giai đoạn 1)

| Tổ hợp | Cho biết |
|---|---|
| Tay dự đoán + vật GT | Lỗi do tay |
| Tay GT + vật dự đoán (lưới dựng lại, pose dự đoán) | Lỗi do vật |
| Tay GT + lưới GT dời theo chuyển động dự đoán | Lỗi do pose, bỏ sai số hình dạng lưới |
| **Pipeline** (tay dự đoán + vật dự đoán) | Kết quả thật |

### 4.5. Tiêu chí đạt giai đoạn 2 (đề xuất; bạn chỉnh trước khi chạy test)

Chấm trên pipeline, tập test, đoạn nhận đúng vật:

| Tiêu chí | Ngưỡng đề xuất |
|---|---|
| M1: F1 phát hiện chạm theo vùng tay | ≥ 80 % |
| M2: sai số tâm trung vị | ≤ 5 mm |
| M2: tỉ lệ sai số tâm ≤ 10 mm | ≥ 85 % |
| M3: độ hiệu chỉnh ECE | ≤ 0,1 |
| dev ≈ test | Chênh lệch nằm trong khoảng tin cậy |

Mốc tham khảo từ giai đoạn 1 (chỉ đầu ngón, ngưỡng 1 cm): sai số khoảng cách trung vị 2,8 mm, F1 82,3 %.

---

## 5. Các bước triển khai

| Bước | Việc | Chạy ở | Kiểm tra / điểm dừng |
|---|---|---|---|
| S0 | Ghi danh sách đầu ra đóng băng của giai đoạn 1; khôi phục `c0` để đặt lưới dựng lại vào hệ thế giới | PC, CPU | Lưới đặt lại trùng point cloud khung đầu (sai lệch ≤ 1 mm) |
| S1 | Module `palm/contact/`: chia vùng tay, khoảng cách có dấu (winding), Gaussian, point cloud tích luỹ có pháp tuyến từng camera, lan trắc địa trên lưới và trên đồ thị point cloud. Viết lại trong `palm/`, **không import hay sửa `contactsim`** (bộ đọc của nó có lỗi trục Quest) | PC | Kiểm thử trên ca tổng hợp: ngón chạm mặt phẳng; lún vào cầu; ngón ấn lên tấm mỏng; hở 2/6/12 mm; **cốc tổng hợp thành 4 mm có viền bo**, ngón đặt trên viền (phải lan liền hai mặt) và ở thành (không được rò); bất biến khi xoay và dịch cả cảnh |
| S2 | Tính GT cho 145 đoạn; viewer để bạn soi GT trên khoảng 10 đoạn dev | PC, CPU | **Điểm dừng: bạn duyệt định nghĩa GT bằng mắt** trước khi làm tiếp |
| S3 | Tính dự đoán v0–v3 trên dev; chấm M1–M4; tách nguồn lỗi; chọn biến thể và hiệu chỉnh σ_u, τ_g | PC, CPU | Báo bảng dev, đề xuất cấu hình |
| S4 | Chạy test một lần với cấu hình chốt | PC, CPU | Chấm theo tiêu chí 4.5 |
| S5 | Viết docs/05, video và viewer so sánh dự đoán với GT | PC | |

- Mỗi đoạn có checkpoint; chạy lại cùng lệnh thì tự tiếp tục.
- Ước lượng: mỗi lần tính trên 145 đoạn khoảng 1–2 giờ CPU. Sẽ đo lại ở S2.
- **Viewer** (viser, cổng 8098): chọn đoạn và khung; lưới dựng lại tô heatmap dự đoán đặt cạnh lưới GT tô heatmap GT; point cloud; hai tay; bật/tắt từng ngón.

---

## 6. Rủi ro và hạn chế đã biết

| Rủi ro | Ảnh hưởng | Cách xử lý |
|---|---|---|
| Pose vật hỏng hoặc nhận sai vật (đuôi 6,7 % của giai đoạn 1) | Vùng chạm sai chỗ hoặc mất | Báo riêng đoạn nhận đúng; dùng `health` của giai đoạn 1 để giảm p; biến thể v2 làm mượt theo thời gian |
| Lưới dựng lại thiếu đáy và bị cắt 5 mm đáy | Chạm ở đáy (ngón đỡ dưới đĩa, dưới cốc) bị lệch hoặc mất | Báo riêng theo vùng trên vật. Không sửa vì giai đoạn 1 đóng băng |
| Tay sim chính là MANO | Kết quả sim lạc quan hơn ngoài đời | Ghi rõ khi báo cáo |
| Định nghĩa GT phụ thuộc τ | Số đổi theo τ | Chốt τ trước; báo thêm độ nhạy với τ = 2 / 4 / 6 mm, chỉ để tham khảo |
| Vật mỏng (kéo, thìa, đĩa, thành bát/cốc) | Lan nhầm sang mặt bên kia | Lan trắc địa; đồ thị point cloud chỉ nối điểm cùng phía pháp tuyến; báo riêng nhóm vật mỏng |
| Lưới dựng lại của giai đoạn 1 thiếu mặt trong của vật lõm (30–46 % phủ) | Không dùng lưới để tính vùng chạm | Dùng point cloud tích luỹ làm bề mặt chính; lưới chỉ để hiển thị |
| Mặt trong bị che ở các khung tĩnh đầu (bát: point cloud chỉ phủ 61 % mặt trong) | Chạm ở chỗ chưa từng thấy sẽ không có điểm đỡ | Gắn cờ "không có bề mặt"; báo tỉ lệ. Có thể bổ sung điểm từ các khung sau (dời ngược bằng pose) nếu cần |

---

## 7. Thuật ngữ mới

| Thuật ngữ | Nghĩa |
|---|---|
| **Vùng chạm** | Phần bề mặt vật mà một vùng tay đang tiếp xúc |
| **Vùng tay** | Một trong 6 phần của bàn tay: 5 ngón và lòng bàn tay |
| **Khoảng cách có dấu** | Khoảng cách từ điểm trên tay tới mặt vật; âm nếu điểm nằm trong vật (lún) |
| **Lún / hở** | Tay lồng vào vật / tay cách mặt vật một khoảng |
| **Số vòng quấn tổng quát** | Cách xác định điểm nằm trong hay ngoài lưới, đúng cả với lưới hở |
| **Khoảng cách trắc địa** | Đường ngắn nhất đi trên bề mặt, không xuyên qua vật |
| **Pháp tuyến theo từng camera** | Pháp tuyến tính từ ảnh độ sâu của riêng một camera, quay về phía camera đó; tách được hai mặt của thành mỏng |
| **Đồ thị point cloud** | Nối hai điểm gần nhau có pháp tuyến gần cùng hướng; khoảng cách trắc địa trên point cloud đi theo đồ thị này |
| **Gaussian chạm** | (tâm, pháp tuyến, σ, p) mô tả một vùng chạm |
| **Heatmap** | Giá trị 0–1 trên từng điểm bề mặt, cho biết khả năng điểm đó bị chạm |
| **Point cloud tích luỹ** | Point cloud vật lấy từ các khung tĩnh đầu, dời theo pose vật; không bị tay che |
| **Hiệu chỉnh xác suất** (calibration), **ECE** | Làm cho giá trị heatmap khớp với tần suất chạm thật; ECE đo độ lệch đó |
| **AUROC** | Khả năng xếp điểm chạm cao hơn điểm không chạm; 1 là hoàn hảo, 0,5 là ngẫu nhiên |
| **Soft-IoU** | Σ min(a, b) / Σ max(a, b) giữa hai heatmap |

---

## 8. Cần bạn chốt trước khi bắt đầu

1. **Định nghĩa GT:** τ = 4 mm, lún luôn tính là chạm, lọc pháp tuyến, có kênh lòng bàn tay. Có đồng ý không?
2. **Bề mặt:** dùng point cloud tích luỹ (pháp tuyến từng camera) làm bề mặt chính, point cloud từng khung làm phụ (có báo phần thấy được), lưới dựng lại chỉ để hiển thị. Có đúng ý bạn không?
3. **Tiêu chí đạt** ở mục 4.5.
4. **Đóng băng giai đoạn 1:** có muốn commit `palm/` hiện tại làm mốc đóng băng không? Tôi chỉ commit khi bạn yêu cầu.

---

## 9. Chạy thử trên dev (01/12/2026)

Theo yêu cầu "chạy thử để kiểm tra kết quả". Các câu hỏi ở mục 8 chưa được chốt, nên dùng giá trị đề xuất. Chưa chạy test.

**Code** (`palm/contact/`):

| File | Nội dung |
|---|---|
| `geom.py` | Pháp tuyến, số vòng quấn, gộp voxel tách theo pháp tuyến, đồ thị bề mặt, heat trắc địa |
| `ops.py` | Toán tử vùng chạm (mục 3.2–3.4) |
| `selftest.py` | 16 ca tổng hợp, đạt hết: hở mềm, lún, tấm mỏng bị ấn xuyên, viền cốc lan liền hai mặt, thành cốc không rò, bất biến xoay + dịch |
| `run_contact.py` | Chạy theo đoạn, có checkpoint, chạy song song bằng `--shard` |
| `agg_contact.py` | Tổng hợp chỉ số |
| `viewer.py` | Viewer viser, cổng 8098 |
| `snapshot.py` | Ảnh tĩnh |

- Nhãn vùng tay lấy từ trọng số skinning MANO (`private_mano/mano_regions.npz`).
- Hai thay đổi nhỏ so với kế hoạch:
  - **Đồ thị lan heat** nối hai điểm khi pháp tuyến lệch < 107° (thay vì 60°), để heat đi được qua cạnh 90° (cạnh hộp, viền phẳng); hai mặt của thành mỏng lệch 180° nên vẫn không được nối.
  - **"Ngược chiều"** khi chiếu ngón tay nghĩa là n_h · n_q < −0,1 (có lề), để tránh kết quả lật do làm tròn ở các mặt vuông góc.
- Lượt dev 40 đoạn chạy 6 tiến trình song song, khoảng 12 phút, không lỗi.

**Kết quả dev, 37 đoạn nhận đúng vật, ngưỡng có chạm p ≥ 0,5** (`contact/dev_v1/agg.json`):

| Tổ hợp | F1 (P / R) | Sai số tâm trung vị / p90 | Tâm ≤ 10 mm | soft-IoU | AUROC | ECE |
|---|---|---|---|---|---|---|
| Pipeline v0 (cứng, như GT) | 86,3 % (79,4 / 94,5) | 6,5 / 25,9 mm | 70,8 % | 0,36 | 0,65 | 0,15 |
| **Pipeline v1** (hở mềm 5 mm, σ_u 5 mm) | **85,1 %** (76,7 / 95,5) | **7,3 / 25,8 mm** | **68,4 %** | 0,32 | 0,65 | 0,18 |
| Chỉ lỗi tay (tay dự đoán + vật GT) | 93,0 % (89,3 / 97,0) | 4,7 / 11,8 mm | 86,3 % | 0,50 | 0,87 | 0,13 |
| Chỉ lỗi vật (tay GT + vật dự đoán) | 85,3 % (76,3 / 96,7) | 5,1 / 19,4 mm | 81,2 % | 0,36 | 0,68 | 0,19 |
| Chỉ do point cloud (tay GT + chuyển động GT + point cloud) | 87,6 % (78,6 / 98,9) | 3,7 / 9,7 mm | 90,4 % | 0,46 | 0,72 | 0,15 |

- **Ngón tay và lòng bàn tay** (pipeline v1):
  - 5 ngón: F1 87,0 % (P 79,9 %).
  - Lòng bàn tay: F1 39,4 % (P 24,6 %; chỉ có 161 lần chạm theo GT).
  - Với lưới GT, lòng bàn tay đạt F1 80,6 %.
- **Vật thành mỏng / lõm** (bát, cốc, bình, đĩa, ấm):
  - Pipeline: F1 ngón 87,9 %, tâm 7,2 mm; p90 47,6 mm do pose cốc hỏng.
  - Chỉ do point cloud: tâm 4,4 mm, 96,2 % tâm ≤ 10 mm. Point cloud tách đúng mặt trong / mặt ngoài.
- **Độ phủ:** point cloud tích luỹ có điểm đỡ cho 78 % vùng chạm GT (vật thành mỏng 62 %). Phần còn lại là chỗ camera chưa thấy ở các khung tĩnh đầu.
- **Tính cả 3 đoạn nhận sai vật** (40 đoạn): pipeline v1 F1 80,8 %.

**Đối chiếu tiêu chí đề xuất** (mục 4.5; đây là số dev, chưa phải test):

| Tiêu chí | Ngưỡng | Dev | Đạt? |
|---|---|---|---|
| F1 | ≥ 80 % | 85,1 % | ✅ |
| Sai số tâm trung vị | ≤ 5 mm | 7,3 mm | ❌ |
| Tâm ≤ 10 mm | ≥ 85 % | 68,4 % | ❌ |
| ECE | ≤ 0,1 | 0,18 | ❌ |

**Nguồn lỗi chính:**
1. **Nhiễu của point cloud làm báo chạm nhầm.**
   - So với mặt GT, 33 % điểm lệch quá 2 mm, và 5 % nhô ra ngoài quá 4 mm.
   - Toán tử lấy điểm gần nhất, nên tay lơ lửng cách mặt thật 4–8 mm vẫn chạm được một điểm nhô. Lòng bàn tay rộng nên bị nặng nhất.
   - Thử làm mịn MLS bán kính 6 mm (chiếu mỗi điểm lên mặt phẳng khớp từ lân cận cùng phía pháp tuyến): điểm nhô ra ngoài > 4 mm giảm từ 4,9 % xuống 1,3 %, > 2 mm giảm từ 19 % xuống 6 %; lệch pháp tuyến trung vị giảm từ 18° xuống 10°.
2. **Phần đuôi của pose vật** (giai đoạn 1): p90 của sai số tâm 19–26 mm.
3. **Độ phủ 78 %:** làm AUROC và soft-IoU thấp.
4. **v1 kém v0 một chút:** σ_u = 5 mm và hở mềm 5 mm là giá trị đoán, chưa hiệu chỉnh.

**Bước tiếp theo đề xuất (chỉnh trên dev):**
- v2 = làm mịn MLS + khoảng cách tới mặt phẳng cục bộ;
- hiệu chỉnh σ_u và τ_g theo độ tin cậy;
- tăng độ phủ bằng điểm của các khung sau (dời ngược theo pose);
- dùng `health` của giai đoạn 1 để giảm p ở khung pose kém.

---

## 10. v2 trên dev (02/12/2026)

Theo yêu cầu "làm tiếp v2 trên dev". Chỉ chỉnh trên dev; test vẫn chưa chạy.

### 10.1. Thay đổi trong code

| Thành phần | Nội dung |
|---|---|
| `geom.mls` | Làm mịn MLS bền vững. Mỗi điểm được chiếu lên mặt phẳng cục bộ dựng từ các láng giềng cùng phía (n_i · n_j ≥ 0,5) trong bán kính 1,5r. Mặt phẳng được ước lượng lặp: vòng 0 dùng trung bình pháp tuyến từng camera; các vòng sau dùng PCA, với trọng số Gauss theo khoảng cách **tiếp tuyến** nhân trọng số Cauchy 2 mm theo phần dư. Tính theo khối để giới hạn RAM: point cloud bát 173 nghìn điểm chạy 30 giây, tối đa 0,65 GB. |
| `ops.project` | Thêm khoảng cách tới **mặt phẳng cục bộ**: trung vị của (h − q_i)·n_i trên ≤ 8 điểm ứng viên. Nếu đỉnh tay lệch ngang quá mép point cloud hơn 1,5 mm thì cộng phần lệch vào. |
| `ops.prep` / `from_prep` | Phép chiếu tính một lần, áp nhiều bộ tham số. |
| `ops.smooth_track` | Làm mượt theo thời gian trong hệ gắn vật bằng trung vị trên cửa sổ ±k khung. Chỉ dùng các khung tin được về phía dự đoán (pose hợp lệ, health ≥ hmin). Khung health thấp lấy giá trị từ khung lân cận. |
| `run_contact` | Thêm tham số `--plane --mls --more --pred --extra --tsm --hmin`. Tính 3 lượt: Gaussian từng khung, rồi làm mượt và bám tâm lại lên bề mặt, rồi heat. `--more` lấy thêm điểm từ khung sau, chi tiết ở mục 10.3. |
| `sweep.py`, `sweep_agg.py` | Quét tham số không tính heat, và tổng hợp theo quy tắc chọn chốt trước. |
| `agg_contact` | Thêm hiệu chỉnh heat bằng Platt: H' = σ(a·logit H + b), khớp trên histogram dev. ECE đánh giá bằng kiểm định chéo 2 phần theo đoạn. |

- Tự kiểm: 24/24 ca đạt (thêm 8 ca cho v2). Trên mặt phẳng nhiễu có 5 % điểm nhô +5 mm:
  - MLS đưa tỉ lệ điểm nhô > 4 mm từ 9,8 % về 0 %; sai số pháp tuyến từ 10,5° xuống 2°.
  - Ngón tay lơ lửng 7 mm bị báo chạm: v1 20/20 lần, v2 0/20 lần.
- Hồi quy: chạy cấu hình v1 bằng code mới (`--pred 0.004,0.005,0.005 --extra v0:0.004,0,0`) trên 2 đoạn cho mọi mảng giống hệt `dev_v1`.

### 10.2. Quét tham số

`contact/sweep_v2/` gồm 40 đoạn, 6 tiến trình, khoảng 15 phút. Không gian quét:
- 5 bề mặt: thô (v1), MLS 4 / 6 / 8 mm, MLS 6 mm + khung sau;
- 2 cách đo: tới điểm gần nhất / tới mặt phẳng cục bộ;
- τ ∈ {2, 3, 4} mm, τ_g ∈ {0; 2,5; 5} mm;
- làm mượt ±{0, 2, 4, 8} khung;
- health tối thiểu ∈ {0; 0,5; 0,8}.

Tổng cộng 1 080 cấu hình dự đoán. Quy tắc chọn, chốt trước khi xem kết quả: ưu tiên số tiêu chí đạt (F1, trung vị tâm, ≤ 10 mm); bằng nhau thì xét tỉ lệ ≤ 10 mm; rồi đến F1. Hàng đối chiếu v1 tính lại từ dữ liệu quét khớp đúng dev_v1 (85,1 % / 7,31 mm / 68,4 %).

**Bề mặt** (trung bình trên các đoạn; các cột từ "Điểm nhô" đến "Sai pháp tuyến" so với mặt GT, chỉ dùng để chẩn đoán):

| Bề mặt | Điểm nhô > 4 mm | \|d\| trung vị | Sai pháp tuyến | Phủ vùng chạm GT (tất cả / thành mỏng) | Chỉ do bề mặt¹: F1 / tâm |
|---|---|---|---|---|---|
| Thô (v1), đo tới điểm | 5,2 % | 1,38 mm | 17,9° | 78,3 / 62,4 % | 87,6 % / 3,70 mm |
| Thô, đo tới mặt phẳng | 5,2 % | 1,38 mm | 17,9° | 78,3 / 62,4 % | 92,5 % / 3,21 mm |
| MLS 6 mm, đo tới mặt phẳng | 1,3 % | 0,44 mm | 8,6° | 75,3 / 54,6 % | 93,2 % / 2,53 mm |
| MLS 8 mm, đo tới mặt phẳng | 1,0 % | 0,43 mm | 7,0° | 74,8 / 53,2 % | 93,4 % / 2,41 mm |
| MLS 6 mm + khung sau, đo tới mặt phẳng | 1,4 % | 0,46 mm | 8,8° | 76,4 / 54,8 % | 93,9 % / 2,66 mm |

¹ Tay GT, chuyển động GT, tham số GT.

- **Khoảng cách tới mặt phẳng cục bộ là cải tiến lớn nhất.** Precision của lòng bàn tay tăng từ 22 % lên 61–75 %.
- **MLS có lợi và có hại.**
  - Có lợi: giảm nhiễu.
  - Có hại 1: giảm độ phủ ở chỗ cong gắt như viền và quai (thành mỏng từ 62 xuống 55 %).
  - Có hại 2: biến các điểm rác (pixel trộn ở chân vật, mask lấn) thành mảng phẳng có pháp tuyến rõ ràng. Phép bỏ phiếu trong/ngoài theo điểm gần nhất vì thế bị lừa; trên 2 đoạn kiểm tra, số ca báo nhầm do "nằm trong vật" tăng từ 14 lên 87 và từ 5 lên 32.
  - Kết quả: với tay dự đoán, point cloud thô cộng khoảng cách tới mặt phẳng cho kết quả tốt nhất.
- **Khung sau** (ICP, mục 10.3) tăng độ phủ ít: từ 75,3 lên 76,4 %. Vùng chạm của cốc nằm ở mặt trong quai và lòng cốc, chỗ 4 camera gần như không thấy ở bất kỳ khung nào. Ketchup tăng từ 10,9 lên 25,9 %, kéo từ 81,9 lên 88,0 %.
- **Làm mượt theo thời gian:** ±8 khung (0,27 giây ở 30 khung/giây) là tốt nhất. ±12 khung tương đương, ±24 khung thì xấu đi.
- **Health:** hầu như không đóng góp (+0,2 điểm), vì các khung pose lệch vài mm vẫn có health 0,94–0,99.
- **Cấu hình được chọn:** point cloud thô, khoảng cách tới mặt phẳng, τ = 2 mm cứng (τ_g = 0), làm mượt ±8 khung, health ≥ 0,8.

### 10.3. Điểm từ khung sau (đã làm, không chọn)

- Đặt thẳng điểm khung sau bằng pose dự đoán là có hại: 16–80 % số điểm lệch quá 4 mm, dù health vẫn 0,94–0,99. Nếu đặt bằng pose GT thì chỉ 3–6 %.
- Cách sửa:
  - **ICP:** dùng ICP điểm–mặt phẳng bền vững, xuất phát từ pose dự đoán, khớp vào mô hình tích luỹ.
  - **Điều kiện nhận khung:** trung vị phần dư ≤ 2 mm, ≥ 70 % điểm khớp, góc hiệu chỉnh ≤ 8°, độ dời tại trọng tâm ≤ 15 mm.
  - **Điều kiện giữ điểm mới:** vùng điểm mới phải có ≥ 2 khung xác nhận và phải nối liền với point cloud tĩnh.
- Kiểm tra trên 5 đoạn:
  - Khung được nhận có sai số ngang mức pose GT.
  - Ở cốc trắng, cả 14 khung bị loại đều là khung xấu: mask sai, hoặc pose lật quanh trục, có dR từ 11° đến 38°.
- Kết luận: tăng được độ phủ thật nhưng ít, và không vào top theo quy tắc chọn. Giữ lại làm tuỳ chọn `--more`.

### 10.4. Kết quả dev_v2 (37 đoạn nhận đúng vật; `contact/dev_v2/agg.json`)

| Tổ hợp | F1 (P / R) | Tâm trung vị / p90 | Tâm ≤ 10 mm | soft-IoU | AUROC | ECE thô → Platt² |
|---|---|---|---|---|---|---|
| Pipeline v1 (để so) | 85,1 % (76,7 / 95,5) | 7,31 / 25,75 mm | 68,4 % | 0,32 | 0,65 | 0,183 → 0,058 |
| **Pipeline v2** (σ_u 3 mm) | **87,8 %** (91,8 / 84,1) | **5,32 / 16,53 mm** | **80,2 %** | **0,38** | 0,66 | **0,119 → 0,088** |
| v2, σ_u 0 / 6 mm | 87,8 % | như trên | như trên | 0,37 / 0,37 | 0,66 | 0,109→0,085 / 0,149→0,094 |
| Chỉ lỗi tay (tay dự đoán, vật GT) | 89,4 % (95,8 / 83,7) | 3,81 / 10,31 mm | 89,5 % | 0,50 | 0,82 | 0,054 |
| Chỉ lỗi vật (tay GT, vật dự đoán) | 90,5 % (92,6 / 88,4) | 3,91 / 14,53 mm | 85,4 % | 0,47 | 0,70 | 0,119 |
| Chỉ do point cloud (tay GT, chuyển động GT) | 92,5 % (88,8 / 96,7) | 3,21 / 7,73 mm | 93,3 % | 0,52 | 0,74 | 0,117 |

² ECE sau hiệu chỉnh Platt, đánh giá bằng kiểm định chéo 2 phần theo đoạn. Tham số khớp trên toàn dev để dùng cho test: **a = 0,288, b = −1,000** (pipeline σ_u 3 mm).

- **Ngón tay / lòng bàn tay:** 5 ngón đạt F1 88,0 %; lòng bàn tay đạt F1 76,9 % (v1 chỉ 39,4 %).
- **Thành mỏng:** F1 91,3 %, tâm 6,04 mm, 75,6 % ≤ 10 mm. p90 là 31 mm do pose cốc bị lật. ECE thô 0,174, sau Platt 0,075.
- **Tính cả 3 đoạn nhận sai vật** (40 đoạn): F1 82,6 %.
- **Đánh đổi:** recall giảm từ 95,5 % xuống 84,1 %, đổi lại precision tăng từ 76,7 % lên 91,8 % và tâm chính xác hơn.

**Đối chiếu tiêu chí đề xuất (dev):**

| Tiêu chí | Ngưỡng | v1 | v2 | Đạt? |
|---|---|---|---|---|
| F1 | ≥ 80 % | 85,1 % | 87,8 % | ✅ |
| Tâm trung vị | ≤ 5 mm | 7,31 mm | 5,32 mm | ❌ (còn thiếu 0,3 mm) |
| Tâm ≤ 10 mm | ≥ 85 % | 68,4 % | 80,2 % | ❌ |
| ECE | ≤ 0,1 | 0,183 | 0,119 thô; 0,088 sau Platt (kiểm định chéo) | ✅ khi có Platt |

### 10.5. Còn lại và bước tiếp theo

- **Lỗi tay và lỗi pose vật cộng dồn.** Mỗi nguồn riêng lẻ đã đạt tiêu chí tâm (3,8 và 3,9 mm; 89 và 85 % ≤ 10 mm), nhưng gộp lại thì còn 5,3 mm và 80 %. Đầu vào giai đoạn 1 đang đóng băng, nên cách còn lại là tinh chỉnh vị trí tay so với vật ngay trong giai đoạn 2:
  - đẩy ngón khỏi lún sâu, kéo ngón đang lơ lửng gần chạm về sát mặt (kiểu ContactOpt / TOCH);
  - dùng tính nhất quán theo thời gian của tay trong hệ vật.
- **Pixel trộn ở mép sâu** vẫn còn trong point cloud thô. Có thể thử lọc mép sâu chặt hơn, hoặc co mask 1–2 px (chỉnh trên dev).
- **Độ phủ khoảng 78 %** là giới hạn do camera không thấy. Muốn hơn, cần dự đoán thêm trên mesh tái tạo ở phần không có điểm.
- **Lệnh chạy test** khi bạn đồng ý (một lần):

  `run_contact --split test --name test_v2 --plane --pred 0.002,0,0.003 --tsm 8 --hmin 0.8 --extra "su0:0.002,0,0;su6:0.002,0,0.006"`

  Báo cả ECE thô và ECE sau Platt (a = 0,288, b = −1,000).

---

## 11. Kết quả test (02/12/2026, chạy một lần)

- **Lệnh:** đúng lệnh ở §10.5, chạy 8 phần song song. Không lỗi.
- **Đầu ra:** `palm_sim/contact/test_v2/`, tổng hợp ở `test_v2/agg.json`.
- **Dữ liệu:** 105 đoạn test, trong đó 101 đoạn nhận đúng vật đích.

| Tổ hợp (cả 105 đoạn) | F1 (P / R) | Tâm trung vị / p90 | Tâm ≤ 10 mm | soft-IoU | AUROC | ECE |
|---|---|---|---|---|---|---|
| **Pipeline v2** | **88,5 %** (93,3 / 84,3) | **6,19 / 27,9 mm** | **71,2 %** | 0,34 | 0,62 | 0,132 thô → **0,087** sau Platt của dev |
| Chỉ lỗi tay (tay dự đoán, vật GT) | 90,8 % (97,0 / 85,3) | 3,92 / 11,1 mm | 88,1 % | 0,51 | 0,82 | 0,059 |
| Chỉ lỗi vật (tay GT, vật dự đoán) | 90,9 % (93,4 / 88,5) | 4,45 / 20,5 mm | 80,6 % | 0,40 | 0,65 | 0,129 |
| Chỉ do point cloud (tay GT, chuyển động GT) | 92,3 % (91,1 / 93,6) | 3,43 / 8,7 mm | 92,8 % | 0,47 | 0,70 | 0,119 |

- **101 đoạn nhận đúng vật:** F1 89,8 %, các chỉ số tâm như trên.
- **Ngón tay và lòng bàn tay:** F1 của 5 ngón là 88,9 %, của lòng bàn tay là 73,0 %.
- **Vật thành mỏng:** F1 88,3 %, tâm 6,15 mm, 68,7 % ≤ 10 mm, p90 40,8 mm.
- **Platt khớp lại trên chính test** (chỉ để tham khảo, không dùng): a = 0,236, b = −1,068. Tham số này gần với tham số của dev, nên hiệu chỉnh chuyển sang test được.

**Đối chiếu tiêu chí:**

| Tiêu chí | Ngưỡng | Dev v2 | Test v2 | Đạt? |
|---|---|---|---|---|
| F1 | ≥ 80 % | 87,8 % | 88,5 % | ✅ |
| Tâm trung vị | ≤ 5 mm | 5,32 mm | 6,19 mm | ❌ |
| Tâm ≤ 10 mm | ≥ 85 % | 80,2 % | 71,2 % | ❌ |
| ECE | ≤ 0,1 | 0,088 (Platt, kiểm định chéo) | 0,087 (Platt của dev) | ✅ |

**Nhận xét:**
- Phát hiện vùng chạm đạt (F1, ECE). Vị trí tâm kém hơn dev: 6,2 mm so với 5,3 mm, và 71 % so với 80 % tâm ≤ 10 mm.
- Mỗi nguồn lỗi riêng lẻ vẫn gần đạt tiêu chí (3,4–4,5 mm). Phần thiếu là do lỗi tay cộng với lỗi pose vật, như ở §10.5. Đuôi lỗi (p90 28 mm) đến từ pose vật, nhất là vật thành mỏng gần đối xứng (p90 41 mm).
- Với giai đoạn 3 (docs/05), sai số tâm này nằm trong khoảng σ_max = 15 mm, nhưng lớn hơn σ_min = 3 mm của các điểm quan trọng nhất.

---

## Tài liệu tham khảo

- GraspTTA (Jiang và cs., ICCV 2021): contact map Ω = 1 − 2·(Sigmoid(2D) − 0,5), D tính bằng cm; khi chấm, coi là chạm nếu < 0,5 cm. https://ar5iv.labs.arxiv.org/html/2104.03304
- ContactOpt (Grady và cs., 2021): DiffContact dùng hình viên nang dọc pháp tuyến vật, chạm = min(c_rad/φ, 1), c_rad = 1 mm, cho phép lún 2 mm mà không phạt; phạt "hở" nặng gấp 3 lần phạt "lún". https://ar5iv.labs.arxiv.org/html/2104.07267
- TOCH (Zhou và cs., ECCV 2022): bắn tia từ mặt vật theo pháp tuyến tới tay, khoảng cách có dấu (âm khi lún); Contact IoU với ngưỡng ±2 mm. https://ar5iv.labs.arxiv.org/html/2205.07982
- Pipeline tiếp xúc trước đây của bạn: `contactsim/geo.py` (khoảng cách có dấu, số vòng quấn), `contactsim/splats.py` (Gaussian chạm, công thức σ).
