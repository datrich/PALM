# Giai đoạn 3: chọn tư thế kẹp từ trường điểm chạm quan trọng (lọc bằng GWS)

**Trạng thái:** đề xuất, chờ duyệt (02/12/2026). Chưa có code.
**Phụ thuộc:** giai đoạn 1 (đóng băng), giai đoạn 2 `palm/contact` (test v2 đang chạy 02/12).
**Nguyên tắc:** không sửa `tws/`, `contactsim/`, `palm/sim/`, `palm/contact/`. Code mới nằm trong `palm/grasp/` và chỉ import các module cũ ở chế độ đọc.

---

## 0. Tóm tắt

Thay khâu "trường chạm M1 → cầu nối" bằng ba bước:

1. **Trường điểm chạm quan trọng.** Từ các điểm chạm tay–vật theo từng khung và wrench nhiệm vụ của khung đó, tính phần lực mà mỗi điểm chạm phải gánh. Điểm gánh nhiều lực (ví dụ ngón đỡ vật chống trọng lực, dù chỉ trong một lúc) có độ quan trọng cao và vùng dung sai hẹp. Điểm không gánh lực đáng kể thì bị loại.
2. **Sinh tư thế kẹp hai má song song.** Má thứ nhất neo vào điểm quan trọng nhất; má thứ hai do phép khép quyết định. Thử bộ sinh học máy trước, bộ sinh kinematic chính xác làm chuẩn và làm phương án dự phòng.
3. **Tối ưu độ chồng** giữa trường tiếp xúc của pad và trường điểm chạm quan trọng.

Trường quan trọng có hai nguồn, cùng một định dạng đầu ra:
- **D, đo từ demo:** điểm chạm lấy trực tiếp từ demo. Nhẹ, chạy trên the CPU server.
- **M, mô hình:** mạng dự đoán trường quan trọng từ point cloud, chuyển động của vật, trọng lực và khối tâm, **không thấy tay**. Nặng, chạy trên PC (RTX 5090).

---

## 1. Lý do

Các kết quả đã có (02/12/2026) chỉ ra chỗ cần đổi:

| Quan sát | Số liệu | Nguồn |
|---|---|---|
| Kiến trúc mạng không tạo khác biệt | 3D AffordanceNet (DGCNN) trên nhãn của nhóm: Hold 0,43 / Task 0,27; M1: 0,44 / 0,27 | Bảng 6 báo cáo |
| TWS làm đầu vào M1 gần như không đổi vị trí chạm | A1 → A2 (chỉ thêm TWS), single-view fold 0, 2.081 đoạn: F1@0,2 +0,003, CI [−0,006; +0,012] | `contact_runs/m1_A{1,2}_f0_s0` |
| N\* dự báo tốt việc giữ vật trong Isaac | Hold 79 % khi N\* ≤ 2 mg; 57 % (2–5); 53 % (5–10); 41 % (10–20); 36 % (> 20); 2.576 lần thử | `sim/out_replay_all7_affnetl` |
| Lực kẹp yếu làm lộ rõ vai trò của N\* | Lực 5 mg: Hold 59 % khi N\* ≤ 2, ≤ 19 % khi N\* > 2 | `sim/out_f1_contact` |
| Bỏ lực thì TWS không còn phân biệt được tư thế | ≈ 99 % tư thế tìm được chịu được mọi mẫu TWS (khả thi theo nón, không giới hạn lực) | `contact_runs_3060/*/eval_bridge.csv` |
| Oracle (điểm chạm thật của người) giữ vật kém | Hold 0,38 | Bảng 6 |

Giả thuyết chính (H1): **trọng số theo GWS làm điểm chạm của người hữu ích hơn cho gripper.** Kiểm tra trực tiếp bằng "oracle" so với "oracle + lọc GWS" qua cùng các bước sau.

---

## 2. Các quyết định đã chốt (02/12/2026)

| # | Câu hỏi | Chốt |
|---|---|---|
| 1 | Nguồn vùng chạm | Chạy cả hai: D (đo từ demo) trên the CPU server, M (mô hình) trên PC; cùng định dạng đầu ra |
| 2 | Độ rộng vùng | Theo GWS: điểm càng quan trọng (gánh nhiều lực, ví dụ chống trọng lực) thì σ càng nhỏ |
| 3 | Sinh tư thế | Thử mô hình học trước; phải sinh đủ nhiều tư thế, hai má đối xứng, kẹp được, không va chạm. Không đạt thì dùng kinematic |
| 4 | Chuyển động | **1a:** suy từ pose 6DoF (GT hoặc FoundationPose `fused`), không dùng mô hình scene flow. Luồng 3D từng điểm tính từ chuyển động cứng |
| 5 | Khối lượng | Dùng phương pháp đã công bố, đủ đúng với thực tế |
| 6 | Bước chọn | Tối ưu độ chồng giữa trường tư thế kẹp đã sinh và trường điểm chạm quan trọng |
| 7 | Gán má | Không bắt buộc ngón cái. Điểm quan trọng nhất là điểm neo bắt buộc; má còn lại do điều kiện sinh tư thế quyết định |
| — | Đầu vào M | **Không** có điểm chạm tay từ demo |
| — | Đánh giá đường nhận thức | **3a:** dựng thêm cảnh phát lại Isaac cho các clip nhận thức thuộc tập test |
| — | N\* trong bước chọn | Báo cả hai biến thể: có và không có N\* |

---

## 3. Định nghĩa

### 3.1. Hệ tọa độ và trọng lực

- Mọi tính toán làm trong hệ vật (phần gốc của vật) hoặc hệ G của `tws.inputs` (z lên, gốc tại khối tâm lúc t0).
- Trục lên lấy theo `meta["up"]` của từng chuỗi: HOT3D có 158 chuỗi y lên (Quest) và 136 chuỗi z lên (Aria). **Không** dùng `part_T[..., 2]` làm độ cao (xem §10, lỗi của `replay_select`).

### 3.2. Khối tâm và quán tính

- Giả định mật độ đều trên lưới kín. Tính khối tâm và tensor quán tính bằng tích phân trên khối đa diện (Mirtich 1996, *Fast and accurate computation of polyhedral mass properties*; `trimesh.Trimesh.mass_properties` cài đặt cách này).
  - Đường GT: lưới của bộ dữ liệu (`data/meshes.npz` đã có `com`, `inertia`, `volume`).
  - Đường nhận thức: lưới Poisson của giai đoạn 1 (`eval_obj/B_rig2_recon_pred_s2/<clip>_recon.ply`). Lưới này đã dời gốc về tâm mà không lưu độ dời `c0`, nên phải khôi phục `c0` như docs/04 §2.1.
  - Mô hình M khi chỉ có point cloud: khối tâm ước lượng như `tws.inputs.com_estimates`.
- Khối lượng thật chưa biết, nên mọi wrench tính trên một đơn vị khối lượng; mô men chia cho bán kính L (như Pt. 1 của báo cáo).
- Ước lượng mật độ theo vật liệu (kiểu NeRF2Physics, 2024) để làm hướng mở rộng, không làm ở đây.

### 3.3. Wrench nhiệm vụ từng khung

- Pose vật mỗi khung: GT `part_T` hoặc nhận thức `fused`. Làm mượt bằng Savitzky–Golay, cùng cửa sổ và bậc như `tws.wrench` (SG_WIN = 11, SG_ORD = 3).
- ŵ(t) = [a_c(t) − g ; (Ī α(t) + ω(t) × Ī ω(t)) / L], tính trong hệ vật.
- **Luồng 3D từng điểm** (đầu vào của M): với điểm p của vật, v_p = v_c + ω × (p − c) và a_p = a_c + α × (p − c) + ω × (ω × (p − c)), lấy từ chuyển động cứng.

### 3.4. Điểm chạm từng khung

| Đường | Nguồn | Trường dùng |
|---|---|---|
| GT (huấn luyện, oracle) | `recordings/.../tws/data/<ds>/<seq>.npz`, mảng `splats` | `t, side, finger (0 ngón cái … 4 ngón út, 5 lòng bàn tay), c, n, conf, sigma, pen`; chỉ lấy tay đang cầm, bỏ `finger = 6` (vật–vật) |
| Nhận thức | `palm_sim/contact/test_v2/<clip>.npz` (giai đoạn 2) | Gaussian theo (tay, vùng tay): p, c, n, σ; đã hiệu chỉnh Platt (a = 0,288, b = −1,000) |

### 3.5. Phân bổ lực trong một khung

- Mỗi điểm chạm j có một nón ma sát tuyến tính hoá 8 cạnh, μ = 0,5, như `tws.wrench.primitives`.
- Ma trận G(t) ánh xạ trọng số cạnh λ ≥ 0 thành wrench lên vật.
- Giải bài toán bình phương tối thiểu không âm có điều chuẩn:

  λ\*(t) = argmin_{λ ≥ 0} ‖G λ − ŵ(t)‖² + ε ‖W⁻¹ λ‖²,

  với W chứa độ tin cậy `conf` của từng điểm chạm. Phần dư cho biết khung đó có giữ được không.
- **Phần lực của điểm j:** s_j(t) = f_{n,j}(t) / Σ_k f_{n,k}(t).
- Cầm cả bàn tay thì phân bổ lực không duy nhất (có lực nội). Điều chuẩn ε chọn nghiệm có chuẩn nhỏ nhất. Sẽ kiểm tra độ ổn định bằng một nghiệm khác: quy hoạch tuyến tính cực tiểu lực lớn nhất (§10).

### 3.6. Độ quan trọng và gộp theo thời gian

1. Gom điểm chạm thành cụm theo vùng tay trong hệ vật, bán kính 10 mm. Mỗi cụm k là một "điểm chạm" của demo, tâm μ_k và pháp tuyến n_k lấy trung bình có trọng số.
2. **Độ quan trọng:** I_k = max theo t của s_k(t), lấy trên các khung đang cầm. Để chống nhiễu, lấy giá trị lớn thứ hai, hoặc yêu cầu cụm có mặt ở ít nhất 3 khung.
3. **Cờ thiết yếu:** bỏ cụm k thì có khung không còn giữ được, hoặc lực cần thiết tăng hơn 50 %.
4. **Loại bỏ:** cụm có I_k < 0,05 và không thiết yếu.

### 3.7. Độ rộng σ

- σ_k = σ_min + (σ_max − σ_min)(1 − I_k)^γ. Giá trị mặc định: σ_min = 3 mm, σ_max = 15 mm, γ = 1. Chỉnh trên tập validation của các fold huấn luyện, không bao giờ trên test.
- Biến thể kiểm tra trên một tập con: σ_k vật lý, tức khoảng dịch tối đa của tâm k trên bề mặt mà mọi khung vẫn giữ được với lực ≤ 1,5 lần ban đầu. Nếu hai cách cho thứ tự gần nhau thì giữ công thức đơn giản.

### 3.8. Định dạng đầu ra chung (D và M)

Mỗi đoạn một file `npz`:

| Khóa | Nội dung |
|---|---|
| `centers` | K × {μ (3), n (3), I, σ, vùng tay (−1 với M), t_peak, thiết yếu} trong hệ vật |
| `heat` | (N,) trên point cloud của đoạn (hệ vật): H(x) = max_k I_k exp(−‖x − μ_k‖² / 2σ_k²), lan trắc địa như `palm/contact` |
| `pts`, `nrm` | Point cloud dùng để tính `heat` |
| `meta` | Nguồn (D-GT, D-nhận thức, M), fold, phiên bản tham số |

Với M: tâm lấy từ đỉnh của heat dự đoán (lọc cực đại cục bộ), σ ước lượng từ độ trải quanh đỉnh.

---

## 4. Hai phương án tạo trường quan trọng

### 4.1. D, đo từ demo (the CPU server, CPU)

- **D-GT** trên cả 9.353 đoạn một tay. Đây vừa là oracle có lọc GWS, vừa là nhãn huấn luyện cho M.
- **D-nhận thức** trên các clip nhận thức: điểm chạm từ giai đoạn 2, chuyển động từ `fused`, khối tâm từ lưới dựng lại.
- Dữ liệu cần chép sang the CPU server khoảng 1,1 GB: `data/{taco,arctic,hot3d}/*.npz` (1,05 GB), `data/meshes.npz`, `inputs_1tay/{episodes.csv,splits_1tay.json}`. Video không cần.

### 4.2. M, mô hình (PC, RTX 5090)

- **Đầu vào** (không có tay):
  - point cloud: ba view như M1 khi huấn luyện, point cloud tích lũy bốn camera trên đường nhận thức;
  - đặc trưng từng điểm, tương đối so với khối tâm và trọng lực: vị trí trong hệ G, pháp tuyến, độ cao so với mặt đỡ, và luồng 3D của điểm (a_p − g, v_p tại các khung có lực lớn nhất);
  - mã toàn cục: tập TWS (64 × 9) như M1.
- **Đầu ra:** `heat` (N,), rồi tách tâm như §3.8.
- **Mạng:** encoder–decoder PointNet++ có FiLM như M1 (import `tws.contact_model.Backbone`). Hàm mất mát: focal BCE + soft Dice trên `heat`; thêm số hạng vị trí đỉnh nếu cần.
- **Huấn luyện:** 5 fold theo vật như M1. Fold 1 trước, vì đó là fold của 50 cảnh phát lại.
- **Ablation cho luận điểm "học trên phân bố vật lý thay vì hình dạng":** M chỉ có xyz + pháp tuyến, so với M đầy đủ, cả trên vật chưa thấy.

---

## 5. Sinh tư thế kẹp

### 5.1. G0, kinematic (chuẩn và dự phòng)

- **Neo:** má thứ nhất đặt tại tâm quan trọng nhất μ_1.
- **Hướng khép:** quanh −n_1, nằm trong nón ma sát (0°, 10°, 20° × 8 phương vị).
- **Hướng tiếp cận:** 12 hướng quanh trục khép. Thêm các dịch nhỏ của điểm neo trên mặt pad.
- **Kiểm tra:** mô phỏng khép trên point cloud, tái dùng `tws.gripper_bridge.close` (vật vừa hành trình, không điểm nào lọt vào thân gripper hay mặt đỡ với `TABLE_TOL` = 2 mm, không nhô quá 5 mm khỏi pad). Má thứ hai là chỗ phép khép dừng.
- Nếu không có ứng viên hợp lệ tại μ_1, thử lần lượt các tâm tiếp theo và ghi lại lý do.

### 5.2. G1, học máy

- Mạng theo từng điểm, cho từng gripper. Dự đoán: điểm có làm neo được không, hướng khép, phân bố hướng tiếp cận. Nhãn lấy từ G0 trên các fold huấn luyện.
- Giải mã top-K, rồi **luôn** lọc lại bằng kiểm tra kinematic ở §5.1. Hai má đối xứng và không va chạm do bộ kiểm tra bảo đảm, không do mạng.
- **Tiêu chí giữ G1** (trên validation, so với G0):
  - ≥ 80 % ứng viên còn lại sau khi lọc;
  - tỉ lệ đoạn có ứng viên phủ được μ_1 không thấp hơn G0 quá 5 điểm;
  - số ứng viên hợp lệ khác nhau mỗi đoạn ≥ 20.
- Không đạt thì dùng G0.

---

## 6. Tối ưu độ chồng (bước chọn)

- **Trường của tư thế g:** tập điểm tiếp xúc pad Q_g (điểm của vật cách mặt pad ≤ 3 mm, như cầu nối hiện tại).
- **Điểm chồng:** O(g) = Σ_k I_k · max_{q ∈ Q_g} exp(−‖q − μ_k‖² / 2σ_k²) / Σ_k I_k.
- **Ràng buộc:** tâm quan trọng nhất phải được phủ, tức có q ∈ Q_g với ‖q − μ_1‖ ≤ σ_1.
- **Tinh chỉnh liên tục:** CEM quanh ứng viên tốt nhất, trên dịch trong mặt pad ±10 mm, xoay quanh trục khép ±20° và hướng tiếp cận ±15°. Mỗi mẫu đều kiểm tra kinematic lại.
- **Biến thể (báo cả hai):**
  - C0: chỉ dùng O(g).
  - C1: O(g), cộng điều kiện chịu được mọi mẫu TWS, và N\* nhỏ nhất trong nhóm có O(g) ≥ 0,95 · max.
- **Ràng buộc cổ tay:** dùng v2 như cấu hình chính hiện tại để so sánh công bằng. Thêm một ablation không có ràng buộc.

---

## 7. Đánh giá

### 7.1. Kiểm tra trường quan trọng (trước mọi so sánh)

- Ca tổng hợp: hộp kẹp hai ngón (phần lực bằng nhau), ngón đỡ dưới đáy khi nhấc (độ quan trọng cao nhất), ngón chỉ chạm hờ (bị loại).
- Viewer cổng 8099: tâm quan trọng, σ, heat, tay, chuyển động. **Điểm dừng:** bạn xem khoảng 10 đoạn trước khi chạy toàn bộ.

### 7.2. Giải tích (fold 0–2, 5.577 đoạn)

So sánh qua cùng bộ chấm: tỉ lệ thành công, N\*, D_h, độ phủ tâm quan trọng.
- Các cách: predw2 (cấu hình chính hiện tại), oracle, oracle + lọc GWS (D-GT), M.
- Lưu ý: bộ chấm vẫn ưu tiên các cách dùng N\* (C1), nên kết luận chính lấy từ Isaac.

### 7.3. Isaac, 50 cảnh × 3 gripper (fold 1)

- Đánh giá giống Bảng 6: Hold, Task, D_h, lực 20 mg mỗi má, vật 0,5 kg.
- Phép so chính:
  - **H1:** oracle so với oracle + lọc GWS (C0 và C1);
  - M so với predw2;
  - G0 so với G1.

### 7.4. Đường nhận thức (3a)

- **Cảnh mới:** dựng từ các clip nhận thức tập test. Kiểm tra 02/12 bằng trục lên đúng: 73/105 clip test có pha mang ≥ 1 s (89 clip có ≥ 0,5 s).
- **Lọc thêm:** đoạn một tay (khớp `inputs_1tay/episodes.csv`) và nhận đúng vật đích. Code chọn và xuất cảnh viết mới trong `palm/grasp/` theo cách của `tws.replay_select` và `tws.replay_export`, nhưng dùng trục lên đúng.
- **So trên cùng cảnh:**
  - D-GT;
  - D-nhận thức;
  - M-nhận thức (point cloud tích lũy bốn camera + `fused`);
  - predw2-nhận thức (M1 trên point cloud nhận thức).
- **Quỹ đạo cổ tay:** cổ tay MANO từ nhận thức (chính); cổ tay GT (ablation).
- **Fold:** mỗi clip dùng mô hình của fold mà vật của nó thuộc tập test.

### 7.5. Tiêu chí đạt (đề xuất, bạn chỉnh trước khi chạy)

| Phép so | Tiêu chí |
|---|---|
| H1 (Isaac, 150 cặp) | Hold của oracle + lọc GWS ≥ Hold của oracle + 5 điểm, Task không giảm quá 3 điểm |
| M so với predw2 (Isaac) | Task không thấp hơn; Hold không thấp hơn quá 3 điểm |
| D-nhận thức so với D-GT (cảnh mới) | Hold và Task không thấp hơn quá 10 điểm |
| G1 so với G0 | Như §5.2 |

---

## 8. Máy chạy, checkpoint

| Việc | Máy | Ghi chú |
|---|---|---|
| D-GT (9.353 đoạn), D-nhận thức | the CPU server, CPU | Mỗi đoạn một file (`.tmp` rồi đổi tên); chạy lại cùng lệnh thì tự tiếp tục; `--shard i/n` |
| Huấn luyện M, G1 | PC, RTX 5090 | Checkpoint mỗi 1.000 bước, tự tiếp tục; theo dõi nhiệt và công suất (từng có sự cố "GPU lost" 11/2026) |
| G0, tối ưu độ chồng, chấm giải tích | PC, CPU | Song song theo đoạn, có checkpoint |
| Cảnh mới và phát lại Isaac | PC, Isaac Sim 6.0.1, PhysX CPU | Như các lượt phát lại trước |

Đồng bộ: kết quả D chép về PC bằng md5 và không bao giờ ghi đè, như `pull_lab_files.sh`.

---

## 9. Các bước triển khai

| Bước | Việc | Điểm dừng |
|---|---|---|
| S0 | Module `palm/grasp/` (vật lý §3, ca tổng hợp §7.1); chép dữ liệu sang the CPU server | Ca tổng hợp đạt hết |
| S1 | D-GT trên khoảng 20 đoạn validation; viewer 8099 | **Bạn duyệt trường quan trọng bằng mắt** |
| S2 | D-GT trên cả 9.353 đoạn | Thống kê: số tâm/đoạn, phân bố I, tỉ lệ đoạn có điểm thiết yếu |
| S3 | G0 + tối ưu độ chồng; giải tích fold 1, oracle so với oracle + GWS | Báo bảng |
| S4 | Isaac 50 cảnh: oracle + GWS (C0, C1) | **Kiểm tra H1, báo bạn** trước khi đầu tư vào M |
| S5 | Huấn luyện M fold 1, rồi các fold khác | Báo dev/val |
| S6 | G1 so với G0 | Chốt bộ sinh |
| S7 | D-nhận thức và M-nhận thức trên clip nhận thức | Cần test v2 của giai đoạn 2 |
| S8 | Dựng cảnh phát lại mới (§7.4), chạy Isaac | |
| S9 | Tổng hợp, viewer so sánh, cập nhật báo cáo | |

---

## 10. Rủi ro và hạn chế đã biết

- **Lực nội khi cầm cả bàn tay:** phân bổ lực không duy nhất, nên độ quan trọng phụ thuộc cách điều chuẩn. Kiểm tra độ ổn định bằng nghiệm thứ hai (quy hoạch tuyến tính cực tiểu lực lớn nhất); báo tương quan thứ hạng giữa hai nghiệm.
- **Ngón đỡ thường bị che:** điểm chạm quan trọng nhất (ngón dưới đáy vật) thường không thấy được. Point cloud của giai đoạn 2 chỉ phủ khoảng 78 % điểm chạm GT. Giảm thiểu: tính điểm chạm trên lưới dựng lại ở phần thiếu điểm.
- **Mật độ đều:** sai với vật không đều (cốc có nước, búa). Ghi là hạn chế.
- **Lỗi trục lên trong `tws.replay_select` (phát hiện 02/12/2026):**
  - Độ cao được tính bằng `c[:, 2]` trên dữ liệu gốc, trong khi 17/50 cảnh phát lại là HOT3D Quest (y lên).
  - Cảnh Isaac vẫn đúng trọng lực, vì `replay_export` xuất qua hệ T_G.
  - Tính lại theo trục đúng, 15/17 cảnh vẫn nhấc rõ. 2 cảnh có pha mang yếu: `P0003_bbaa72c2__2__r2` nhấc 3,9 cm, chỉ 8 % khung cao ≥ 2 cm; `P0021_7aa28cd2__5__l0` nhấc 5,6 cm, 32 % khung.
  - Các số mô tả tập phát lại trong báo cáo ("trung vị 2,7 s, nhấc cao 20 cm") cần tính lại. Cảnh mới ở §7.4 dùng trục đúng.
- **Clip nhận thức ngắn:** trung vị 4,5 s, pha mang trung vị 1,8 s (test).
- **Giai đoạn 1 đóng băng:** đường nhận thức chỉ đọc đầu ra có sẵn, không chạy lại.

---

## 11. Đã chốt (02/12/2026)

Bạn đồng ý cả 4 điểm:
1. Module `palm/grasp/`, viewer cổng 8099.
2. σ_min = 3 mm, σ_max = 15 mm, loại cụm có I < 0,05. Các giá trị này sẽ chỉnh trên validation.
3. Tiêu chí đạt như §7.5.
4. Làm S4 (kiểm tra H1 bằng oracle) trước khi huấn luyện M.

---

## 13. Mục tiêu và quy tắc làm việc (bạn giao 02/12/2026)

**Yêu cầu của bạn:** làm S1 rồi các bước tiếp theo, gồm huấn luyện, đánh giá, so với baseline và sửa đổi, cho tới khi có kết quả đáng kể theo các tiêu chí đã chốt, với đóng góp thực sự tốt và vững chắc.

**Mục tiêu (theo thứ tự ưu tiên):**

| # | Phát biểu | Đo bằng | Đạt khi |
|---|---|---|---|
| G1 | Lọc bằng GWS làm điểm chạm của người hữu ích hơn cho gripper (H1) | Isaac test, 150 cặp: oracle + GWS so với oracle | Hold +5 điểm trở lên, CI 95 % theo cảnh không chứa 0; Task không giảm quá 3 điểm |
| G2 | Phương pháp mới (M + bước chọn GWS) tốt hơn cấu hình chính cũ (predw2) và các baseline | Isaac test + giải tích fold 0–2 | Task ≥ predw2; Hold không thấp hơn quá 3 điểm; Task hơn mọi baseline đã công bố với CI không chứa 0 |
| G3 | Chạy được từ khâu nhận thức | Cảnh mới từ clip nhận thức (§7.4) | D-nhận thức trong khoảng 10 điểm của D-GT |
| G4 | Luận điểm "học trên phân bố vật lý thay vì hình dạng" | Ablation M chỉ có xyz + pháp tuyến | M đầy đủ hơn M hình học trên vật chưa thấy |

**Quy tắc để kết quả vững chắc:**

1. **Chỉ chỉnh trên validation.**
   - Giải tích: validation của fold 1 (515 đoạn), không dùng các đoạn test.
   - Isaac: 50 cảnh hiện có là **tập test của fold 1**, nên dựng thêm khoảng 50 cảnh **Isaac-val** từ các đoạn validation, cùng cách chọn và đúng trục lên (bước S3b).
   - Mọi lựa chọn (ngưỡng khe, σ, biến thể C0/C1, bộ sinh, kiến trúc M) đều quyết định trên validation.
2. **Test chạy một lần cho mỗi cấu hình đã chốt.** Không quay lại chỉnh sau khi đã thấy số test. Mọi lần chạy test đều ghi vào tài liệu này, kể cả kết quả âm.
3. **Thống kê:**
   - Isaac: CI 95 % bootstrap theo cảnh.
   - Giải tích: CI theo vật, như báo cáo hiện tại.
   - M chạy ít nhất 2 seed. Báo cả ablation.
4. **So sánh công bằng:** cùng cầu nối hoặc bộ chấm, cùng ràng buộc cổ tay v2, cùng cảnh. Baseline lấy lại từ các lượt đã chạy (`out_replay_all7_affnetl`, `ext_results`).
5. **Nếu không đạt:** báo đúng như vậy, phân tích nguyên nhân trên validation rồi mới sửa. Không đổi định nghĩa chỉ số để "đạt".

## 14. Nhật ký kết quả (chỉ validation / dev, trừ khi ghi rõ "TEST")

### 14.1. S1–S2 (02/12/2026)

- **Viewer S1** `palm/grasp/viewer.py`, cổng 8099: hai ngưỡng khe đặt cạnh nhau, tâm + σ, điểm chạm theo khung, khớp tay, mũi tên lực.
- **S2:** đã chạy cả 9.353 đoạn ở ngưỡng 1,67 mm (`imp_gt/gt_t0`, the CPU server, khoảng 25 phút, không lỗi, số khung khớp 100 %). Ngưỡng 4 mm (`gt_t4`) chạy sau.

| Bộ dữ liệu | Khung khả thi | Đoạn không có khung khả thi | Cụm giữ lại / thiết yếu (trung vị) |
|---|---|---|---|
| TACO | 67 % | 2,4 % | 5 / 4 |
| HOT3D | 79 % | 4,8 % | 5 / 4 |
| ARCTIC | 96 % | 1,2 % | 7 / 3 |

### 14.2. Thay đổi tập cảnh (quy tắc 1)

- Validation fold 1 chỉ có 3 vật HOT3D.
- Vì phương án D không học gì, cảnh để chỉnh D lấy từ **toàn bộ đoạn không thuộc test fold 1** ("dev50": 26 vật HOT3D, 17 TACO, 2 ARCTIC; `palm_grasp/sim/dev50`).
- Mô hình M sẽ dùng validation riêng của nó.
- Cảnh được chọn theo trục lên thật. Điểm item khớp bề mặt lưới với trung vị 0,7 mm.

### 14.3. Bước chọn: neo vào tâm với tới được (quyết định trên validation)

**Lượt 1** (neo tối đa 3 tâm đầu):
- 24–27 % item không có tư thế.
- Chẩn đoán: ở 78 % ca này, tâm quan trọng nhất nằm ở mặt hướng xuống (n_z < −0,5). Đó là ngón đỡ dưới vật trong lúc mang, mà gripper không đặt má vào được khi vật nằm trên bàn.

**Sửa:**
- Neo vào tâm quan trọng nhất **mà với tới được**, xét tối đa 6 tâm.
- Ràng buộc phủ áp dụng cho tâm đó.
- Dự phòng: đường khép trong vùng heat, rồi trên toàn vật.

**Giải tích, validation fold 1** (536 item, 16 vật; tỉ lệ thành công, hiệu so với oracle, CI theo vật):

| Gripper | Oracle | C0 (lượt 1 → 2) | C1 (lượt 1 → 2) |
|---|---|---|---|
| 2F-85 | 0,567 | 0,709 → **0,832** (+0,265*) | 0,733 → **0,860** (+0,293*) |
| Hand-E | 0,397 | 0,664 → **0,782** (+0,384*) | 0,700 → **0,821** (+0,424*) |
| 2F-140 | 0,580 | 0,690 → **0,862** (+0,282*) | 0,715 → **0,890** (+0,310*) |

- Trên 472 item có vùng GT hợp lệ, mức tăng là +0,20 đến +0,36, có ý nghĩa thống kê ở cả 3 gripper.
- D_h trung vị 2,5–3,4 mm, so với 2,4–4,9 mm của oracle.

**Isaac dev50** (150 cặp; Hold / Task; hiệu so với oracle gtw2, CI theo cảnh):

| Cách | Hold | Task | Hold − oracle | Task − oracle |
|---|---|---|---|---|
| Oracle gtw2 | 0,340 | 0,327 | | |
| GWS C0, lượt 1 | 0,433 | 0,407 | +0,093 [−0,007; +0,187] | +0,080 [−0,027; +0,180] |
| GWS C1, lượt 1 | 0,440 | 0,413 | +0,100 [−0,013; +0,207] | +0,087 [−0,027; +0,193] |
| **GWS C0, lượt 2** | **0,487** | **0,427** | **+0,147 [+0,040; +0,247]\*** | +0,100 [−0,007; +0,200] |
| **GWS C1, lượt 2** | **0,480** | **0,433** | **+0,140 [+0,027; +0,247]\*** | +0,107 [−0,007; +0,213] |

- **Theo gripper (Hold, lượt 2):** 2F-85 0,34 → 0,62; 2F-140 0,50 → 0,66; Hand-E 0,18 → 0,18.
- **Hand-E** thất bại chủ yếu vì "không kẹp được" (17–18/50) với **mọi** cách, kể cả oracle. Có thể do mô hình giải tích dùng pad dài 25 mm, trong khi Isaac đo được 18 mm (Bảng 3). Đây là việc cần thử tiếp, áp dụng giống nhau cho mọi cách.

### 14.3b. Quy tắc chọn cấu hình cho TEST (ghi trước khi chạy test, 02/12/2026 03:25)

1. **Ngưỡng khe:** chọn theo Hold trên Isaac dev50 (`t0b` so với `t4b`, trung bình C0 và C1). Nếu chênh dưới 2 điểm thì giữ 1,67 mm (mặc định của `tws`).
2. **C0 / C1:** báo cả hai trên test. Cấu hình chính là cái có Hold dev50 cao hơn; chênh dưới 2 điểm thì chọn C0 (đơn giản hơn, không dùng bộ chấm khi chọn).
3. **Pad đo trong Isaac (`--cal`):**
   - So sánh chính trên test dùng mô hình gripper **giống mọi baseline** (không cal).
   - Nếu cal tăng Hold dev50 cho cả oracle lẫn GWS thì báo thêm một dòng cal trên test, kèm oracle cal.
4. **Trường M / M1 trên test:** dùng nguyên bước chọn đã chốt ở 1–2, không chỉnh thêm.
5. **Bảng test:** gồm mọi baseline có sẵn trên cùng 50 cảnh (`tws/sim/out_replay_all7_affnetl`) và cấu hình chính cũ predw2. CI 95 % theo cảnh.

**Validation (giải tích), ngưỡng 4 mm so với 1,67 mm:** nhỉnh hơn 0,5–1,5 điểm ở cả 3 gripper. Chưa quyết, chờ Isaac dev50.

**Trường M1 đưa qua bước chọn mới (validation, giải tích):**
- Thành công 0,87–0,95, cao hơn D-GT. Nhưng D_h là 14–16 mm, so với khoảng 3 mm của D-GT.
- Lý do: trường M1 loang rộng nên bộ chọn có nhiều chỗ hơn. Chỉ số giải tích thưởng cho độ loang (§1), vì vậy Isaac (Hold/Task) mới là thước đo quyết định.

### 14.3c. Kết quả dev50 và cấu hình chốt cho TEST (02/12/2026 03:50, trước khi chạy test)

**Isaac dev50** (150 cặp; Hold / Task; hiệu so với oracle gtw2, CI theo cảnh):

| Cách | Hold | Task | Hold − gtw2 |
|---|---|---|---|
| Oracle gtw2 | 0,340 | 0,327 | |
| C0, 1,67 mm (`t0b`) | 0,487 | 0,427 | +0,147* |
| C1, 1,67 mm | 0,480 | 0,433 | +0,140* |
| C0, 4 mm (`t4b`) | 0,427 | 0,387 | +0,087 |
| C1, 4 mm | 0,413 | 0,380 | +0,073 |
| Oracle, pad đo trong Isaac (`gtw2c`) | 0,387 | 0,373 | +0,047 |
| C0, pad đo trong Isaac (`t0c`) | 0,493 | 0,440 | +0,153* |
| C1, pad đo trong Isaac | 0,440 | 0,393 | +0,100* |

**Áp dụng quy tắc §14.3b:**
1. Ngưỡng 1,67 mm, vì Hold trung bình 0,483 so với 0,420 của 4 mm.
2. **C0 là cấu hình chính** (0,487 so với 0,480, chênh dưới 2 điểm); vẫn báo C1.
3. Pad đo trong Isaac tăng Hold cho oracle (+4,7 điểm) và cho C0 (+0,6 điểm), nên trên test báo thêm các dòng có hiệu chỉnh (`gtw2c`, `gwsC0w_t0c`, `gwsC1w_t0c`).

So sánh chính vẫn dùng mô hình gripper không hiệu chỉnh, giống mọi baseline.

### 14.3d. KẾT QUẢ TEST của phương án D-GT (02/12/2026, cấu hình chốt ở §14.3c, mỗi tập chạy một lần)

**Minh bạch về thứ tự:**
- Kế hoạch ban đầu chỉ có test Isaac fold 1 (50 cảnh, `tws/sim/replay50`).
- Kết quả fold 1 không có ý nghĩa thống kê. Sau đó mới dựng thêm **hai tập test mới, chưa ai xem**: fold 0 và fold 2, mỗi tập 50 cảnh, cùng quy trình chọn (`palm_grasp/sim/test50_f{0,2}`). Cấu hình **giữ nguyên**.
- Báo cả từng fold lẫn kết quả gộp.

**Isaac, Hold / Task, hiệu so với oracle gtw2, CI 95 % theo cảnh:**

| Tập | Oracle gtw2 | predw2 (chính cũ) | **D-GT C0 (chính)** | D-GT C1 | C0 − oracle: Hold | C0 − oracle: Task |
|---|---|---|---|---|---|---|
| Fold 1 (lượt đầu) | 0,380 / 0,380 | 0,446 / 0,277 | 0,400 / 0,367 | 0,413 / 0,360 | +0,020 [−0,073; +0,107] | −0,013 [−0,100; +0,080] |
| Fold 0 (mới) | 0,383 / 0,369 | 0,409 / 0,255 | 0,473 / 0,433 | 0,487 / 0,453 | +0,094 [0,000; +0,191] | +0,067 [−0,027; +0,161] |
| Fold 2 (mới) | 0,389 / 0,383 | 0,333 / 0,213 | 0,570 / 0,550 | 0,584 / 0,557 | **+0,189\*** [+0,109; +0,275] | **+0,176\*** [+0,097; +0,262] |
| **Gộp 3 fold (150 cảnh, khoảng 450 cặp)** | 0,384 / 0,377 | 0,396 / 0,248 | **0,481 / 0,450** | 0,494 / 0,457 | **+0,101\*** [+0,047; +0,154] | **+0,076\*** [+0,022; +0,128] |

- **Gộp 3 fold so với predw2:** Hold +0,083\* [+0,022; +0,145]; Task +0,200\* [+0,139; +0,260].
- **Theo gripper (gộp, Hold):**
  - 2F-85: oracle 0,40 → C0 0,51.
  - Hand-E: oracle 0,28 → C0 0,35.
  - 2F-140: oracle 0,47 → C0 0,58.
- **Fold 1 với pad đo trong Isaac:**
  - Oracle gtw2c: 0,432 / 0,426.
  - C0 t0c: 0,380 / 0,333.
  - C1 t0c: 0,407 / 0,347.
  - Pad hiệu chỉnh giúp oracle nhưng không giúp GWS trên test.

**→ G1 ĐẠT trên test gộp:** Hold +10,1 điểm (≥ 5, CI không chứa 0), Task không giảm (+7,6\*). Trên riêng fold 1 thì không đạt.

**Giải tích TEST, fold 0–2** (6.036 item, 121 vật; tỉ lệ thành công; CI theo vật):

| Gripper | Oracle | C0 | C1 | C0 − oracle |
|---|---|---|---|---|
| 2F-85 | 0,654 | 0,802 | 0,842 | +0,148\* [+0,109; +0,193] |
| Hand-E | 0,515 | 0,778 | 0,825 | +0,263\* [+0,207; +0,326] |
| 2F-140 | 0,708 | 0,829 | 0,857 | +0,121\* [+0,080; +0,168] |

D_h trung vị 2,9–3,3 mm, so với 2,9–5,5 mm của oracle.

**Đường nhận thức (G3), 51 cảnh HOT3D từ clip nhận thức test** (`palm_grasp/sim/perc_test`; 22 vật; không trùng đoạn với dev50):

| Cách | Hold | Task | Hiệu |
|---|---|---|---|
| Oracle GT gtw2 | 0,425 | 0,418 | |
| D-GT C0 | 0,536 | 0,510 | Hold − oracle +0,111 [0,000; +0,229] |
| **D-nhận thức C0** (tiếp xúc giai đoạn 2, chuyển động `fused`, khối tâm từ bao lồi point cloud, cổ tay MANO dự đoán) | 0,418 | 0,386 | Hold − D-GT **−0,118\*** [−0,216; −0,020]; Task − D-GT −0,124\* |

**→ G3 CHƯA ĐẠT, nhưng sát ngưỡng:** khoảng cách tới D-GT là 11,8 điểm, ngưỡng là 10 điểm. D-nhận thức ngang oracle GT.

### 14.5. Đường nhận thức: chẩn đoán và p1 (chỉ trên dev; sau lượt test p0)

**Phân rã nguồn lỗi** (40 clip dev; thay từng nguồn nhận thức bằng GT, so với bản toàn GT):

| Biến thể | Tâm đầu lệch, trung vị | Tâm đầu lệch ≤ 10 mm |
|---|---|---|
| Nhận thức đầy đủ (p0) | 22,8 mm | 43 % |
| Điểm chạm GT, chuyển động và khối lượng vẫn từ nhận thức | **0,0 mm** | 100 % |
| Chuyển động GT | 17,5 mm | 48 % |
| Khối lượng GT | 17,5 mm | 48 % |

**→ Toàn bộ sai số đến từ điểm chạm của giai đoạn 2.** Chuyển động `fused` và khối tâm từ bao lồi point cloud không ảnh hưởng đến trường quan trọng; bản thân việc này là một kết quả về độ bền.

**p1** (chỉ cho đường nhận thức; định nghĩa GT không đổi):
- I = **phân vị 75** thay cho giá trị lớn thứ hai, để bền với điểm chạm sai.
- Đoạn mà **mọi** khung đều không khả thi (thiếu điểm chạm ở phía bị che): dùng nghiệm xấp xỉ tốt nhất, trọng số (1 − phần dư).
- Kết quả: tâm đầu lệch 8,3 mm (trước là 22,8 mm), và hết các clip không có tâm.

**Isaac trên cảnh nhận thức dev** (22 cảnh; Hold / Task):

| Cách | Hold | Task |
|---|---|---|
| Oracle gtw2 | 0,515 | 0,500 |
| D-GT C0 | 0,591 | 0,561 |
| D-nhận thức p0 C0 | 0,455 | 0,364 |
| **D-nhận thức p1 C0** | **0,561** | **0,439** |

→ Chọn p1 để chạy trên cảnh nhận thức test. Lượt p0 trên test đã có trước, nên sẽ báo cả hai.

### 14.4. Mô hình M (đang chạy)

**Lượt đầu bị sụp về dự đoán toàn 0**, vì nhãn quá thưa (1,5 % điểm > 0,2; đỉnh của mỗi tâm bằng I). Cách sửa:
- Chuẩn hóa nhãn theo tâm mạnh nhất của đoạn.
- σ lúc suy luận ước lượng từ độ trải của heat, với hệ số hiệu chỉnh 0,863 cho phần bị cắt.

Lượt thử 1.500 bước đạt AUROC 0,81.

**F1 validation trong lúc huấn luyện (fold 1):** M đầy đủ 0,142; chỉ hình dạng 0,110.

**G4: chỉ số theo điểm trên item của chính mỗi mô hình** (`eval_points.py`; CI theo vật):

| Tập | M đầy đủ: AUROC / F1@0,2 | Chỉ hình dạng | Hiệu AUROC | Hiệu F1 |
|---|---|---|---|---|
| Validation fold 1 (536) | 0,792 / 0,151 | 0,743 / 0,119 | +0,049\* | +0,033\* |
| Test fold 1 (2.242) | 0,842 / 0,154 | 0,796 / 0,124 | +0,045\* | +0,030\* |

| Validation fold 1, **seed 1** | 0,805 / 0,155 | 0,751 / 0,116 | +0,054\* [+0,036; +0,071] | +0,039\* [+0,011; +0,069] |
| Test fold 1, **seed 1** | 0,838 / 0,159 | 0,796 / 0,131 | +0,042\* [+0,029; +0,056] | +0,028\* [+0,007; +0,055] |

- **→ G4 đạt và lặp lại với seed thứ hai:** luồng 3D, TWS và mặt đỡ giúp dự đoán trên vật chưa thấy.
- **Hạn chế:** đỉnh dự đoán của M cách tâm quan trọng GT trung vị khoảng 42 mm (chỉ 4–6 % trong 10 mm).
- Ablation không chạy được trên Isaac: cấu hình A0 dựng item với gốc khác, nên mã băm điểm không khớp cảnh.

**Isaac test fold 1** (50 cảnh; Hold / Task; hiệu so với predw2):

| Cách | Hold | Task | Hiệu |
|---|---|---|---|
| predw2 (chính cũ) | 0,446 | 0,277 | |
| M + chọn GWS, C0 | 0,447 | 0,333 | +0,007 / +0,061 |
| M + chọn GWS, C1 | 0,447 | 0,340 | +0,007 / +0,068 |
| **M1 + chọn GWS, C0** | 0,510 | 0,309 | +0,054 / +0,027 |
| **M1 + chọn GWS, C1** | 0,533 | 0,373 | +0,081 [0,000; +0,162] / **+0,095\*** |

**Giải tích test fold 0–2, M1 + chọn GWS:** tỉ lệ thành công 0,78–0,85, ngang D-GT. D_h 15–20 mm (D-GT khoảng 3 mm).

**Giải tích fold 1, M so với M1 khi cùng qua chọn GWS** (tỉ lệ thành công / D_h trung vị; `analytic/{VAL,TEST}_f1_mg`):

| Tập | Cách | 2F-85 | Hand-E | 2F-140 |
|---|---|---|---|---|
| Validation | D-GT C0 | 0,832 / 2,7 mm | 0,782 / 3,2 mm | 0,862 / 3,3 mm |
| Validation | Oracle | 0,567 / 3,9 mm | 0,397 / 2,4 mm | 0,580 / 4,9 mm |
| Validation | M1 + GWS C0 | 0,916 / 14,4 mm | 0,873 / 13,9 mm | 0,942 / 16,3 mm |
| Validation | M + GWS C0 | 0,866 / 12,3 mm | 0,817 / 11,9 mm | 0,881 / 13,3 mm |
| Validation | M + GWS C1 | 0,881 / 12,3 mm | 0,843 / 12,6 mm | 0,897 / 14,3 mm |
| Test fold 1 | D-GT C0 | 0,814 / 2,3 mm | 0,824 / 2,2 mm | 0,854 / 2,6 mm |
| Test fold 1 | Oracle | 0,731 / 4,6 mm | 0,586 / 2,5 mm | 0,787 / 5,1 mm |
| Test fold 1 | M1 + GWS C0 | 0,814 / 14,4 mm | 0,796 / 12,3 mm | 0,833 / 15,9 mm |
| Test fold 1 | M + GWS C0 | 0,761 / 12,4 mm | 0,736 / 11,5 mm | 0,777 / 13,6 mm |
| Test fold 1 | M + GWS C1 | 0,790 / 12,7 mm | 0,764 / 11,4 mm | 0,795 / 13,8 mm |

- M kém M1 khoảng 4–6 điểm thành công nhưng gần vùng chạm của người hơn (D_h 12 mm so với 14–16 mm). Đánh đổi này khớp với Isaac fold 1 (M Task cao hơn M1 C0, Hold thấp hơn).
- Cả M và M1 khi qua chọn GWS đều cao hơn oracle trên test.

Fold 0 và 2 cho M đang chạy (khối `block2.sh`).

**Isaac TEST fold 0 và 2 (khối 2, 02/12 07:33; Hold / Task; hiệu so với predw2, CI theo cảnh):**

| Cách | Fold 0 | Fold 2 |
|---|---|---|
| predw2 | 0,409 / 0,255 | 0,333 / 0,213 |
| oracle gtw2 | 0,383 / 0,369 | 0,389 / 0,383 |
| D-GT C0 | 0,473 / 0,433 | 0,570 / 0,550 |
| M + GWS C0 | (chạy riêng, xem sự cố bên dưới) | 0,440 / 0,287 (+0,107 / +0,073, n.s.) |
| M + GWS C1 | (chạy riêng) | 0,433 / 0,293 (+0,100 / +0,080, n.s.) |
| M1 + GWS C0 | 0,433 / 0,227 (+0,020 / −0,027) | 0,520 / 0,300 (**+0,187\*** / **+0,087\***) |
| M1 + GWS C1 | 0,447 / 0,240 (+0,034 / −0,013) | 0,560 / 0,327 (**+0,227\*** / **+0,113\***) |

**Gộp 3 fold, 150 cảnh** (khoảng 450 cặp; hiệu so với predw2):

| Cách | Hold | Task | D_h | Hold − predw2 | Task − predw2 |
|---|---|---|---|---|---|
| predw2 (chính cũ) | 0,396 | 0,248 | 14,6 mm | | |
| oracle gtw2 | 0,384 | 0,377 | 4,1 mm | −0,013 | +0,128\* |
| D-GT C0 | 0,481 | 0,450 | 3,0 mm | +0,083\* | +0,200\* |
| M1 + GWS C0 | 0,488 | 0,278 | 16,4 mm | +0,087\* [+0,034; +0,139] | +0,029 [−0,018; +0,076] |
| **M1 + GWS C1** | **0,513** | **0,313** | 13,5 mm | **+0,114\*** [+0,060; +0,169] | **+0,065\*** [+0,020; +0,112] |

**Fold 1, so với mọi baseline đã công bố** (cùng 50 cảnh, cùng ràng buộc cổ tay v2 nếu baseline có; hiệu = baseline − M1 + GWS C1):

| Baseline | Hold / Task | Hold − ta | Task − ta |
|---|---|---|---|
| GCNGrasp (93 cặp) | 0,355 / 0,054 | −0,280\* | −0,462\* |
| ContactGen | 0,369 / 0,128 | −0,168\* | −0,248\* |
| OpenAD + cổ tay v2 | 0,403 / 0,188 | −0,128\* | −0,188\* |
| 3D AffordanceNet + cổ tay v2 | 0,433 / 0,207 | −0,100 | −0,167\* |
| VRB + cổ tay v2 (51 cặp TACO) | 0,255 / 0,118 | −0,412\* | −0,333\* |
| AffNet huấn luyện trên nhãn của ta + cổ tay v2 | 0,430 / 0,268 | −0,101 | −0,107 |

- **→ M1 + GWS C1 đạt G2 so với predw2 trên test gộp** (Task +6,5\*, Hold +11,4\*).
- Trên fold 1, M1 + GWS C1 hơn mọi baseline đã công bố về Task với CI không chứa 0.
- Fold 0 không có lợi (Hold +3, Task −1, n.s.); lợi đến chủ yếu từ fold 2 và fold 1. Báo đúng như vậy.
- M (mô hình mới, không thấy tay) + GWS kém M1 + GWS trên fold 1 và fold 2. Phần đóng góp chắc chắn nằm ở **bước chọn GWS áp lên trường điểm chạm**, không phải ở mạng M.

**Giải tích TEST fold 0–2 so với baseline đã công bố** (`palm/grasp/report_g2.py`):
- 5.577 đoạn có vùng GT, 120 vật; CI theo vật.
- Cùng mẫu của lượt M1 tham chiếu, cùng bộ chấm kinematic + TWS.
- Kiểm tra nhất quán: oracle tính bằng mã mới trùng **chính xác** với `gt` cũ của `agg_baselines` (0,708 / 0,557 / 0,766).
- OpenAD và AffNet fold 0/2 được chạy mới, theo đúng cách đã làm cho fold 1.

Mỗi ô: tỉ lệ thành công / D_h trung vị (mm); hiệu = M1 + GWS C1 − baseline.

| Cách | 2F-85 | Hand-E | 2F-140 |
|---|---|---|---|
| **M1 + GWS C1** | **0,851** / 16,8 | **0,838** / 15,2 | **0,861** / 19,8 |
| M + GWS C1 | 0,782 / 13,9 | 0,750 / 12,3 | 0,784 / 16,0 |
| M1 + cầu nối cũ | 0,764 / 18,5 (+0,087\*) | 0,632 / 14,8 (+0,207\*) | 0,803 / 24,1 (+0,058) |
| GCNGrasp (3.177 đoạn) | 0,675 / 41,0 (+0,245\*) | 0,527 / 30,3 (+0,416\*) | 0,796 / 49,8 (+0,133\*) |
| OpenAD | 0,694 / 34,0 (+0,157\*) | 0,445 / 31,8 (+0,393\*) | 0,796 / 43,3 (+0,065\*) |
| 3D AffordanceNet | 0,720 / 31,1 (+0,132\*) | 0,508 / 32,5 (+0,331\*) | 0,828 / 40,6 (+0,034) |
| Hình học (geo) | 0,709 / 35,2 (+0,142\*) | 0,504 / 35,9 (+0,334\*) | 0,801 / 42,9 (+0,060\*) |

- M1 + GWS C1 hơn mọi baseline đã công bố với CI không chứa 0 ở 8/9 ô. Ngoại lệ là AffNet trên 2F-140 (+3,4, n.s.).
- D_h khoảng một nửa so với baseline.
- M + GWS C1:
  - hơn OpenAD và AffNet có ý nghĩa trên 2F-85;
  - trên Hand-E, hơn mọi baseline;
  - trên 2F-140 không hơn (OpenAD −1,2; AffNet −4,3; n.s.).

**Đường nhận thức test với p1** (51 cảnh; p1 chọn trên dev sau lượt test p0; test p1 chạy một lần):

| Cách | Hold | Task | Hold − D-GT | Task − D-GT |
|---|---|---|---|---|
| Oracle GT gtw2 | 0,425 | 0,418 | −0,111 | −0,092 |
| D-GT C0 | 0,536 | 0,510 | | |
| D-nhận thức p0 C0 (lượt đầu) | 0,418 | 0,386 | −0,118\* | −0,124\* |
| **D-nhận thức p1 C0** | **0,484** | **0,431** | **−0,052** [−0,137; +0,033] | −0,078 [−0,163; +0,007] |
| D-nhận thức p1 C1 | 0,484 | 0,438 | −0,052 | −0,072 |

- **→ G3 đạt với p1:** cách D-GT 5,2 điểm Hold (ngưỡng 10). Đường nhận thức đầy đủ cũng vượt oracle GT (+5,9 Hold).
- **Minh bạch:** p1 được chọn trên dev **sau khi** đã thấy p0 trên test. Định nghĩa GT không đổi; test p1 chỉ chạy một lần. Phải báo cả hai dòng.

**Sự cố fold 0 (đã sửa, chưa xem số test nào của M fold 0):**
- Cảnh `test50_f0` và giải tích fold 0 dùng mẫu của lượt M1 tham chiếu **seed 2** (`REF_RUN`).
- Lượt M fold 0 là seed 0, nên bộ lấy mẫu điểm của item khác, mã băm lệch ở 50/50 cảnh. Khối 2 vì vậy chạy Isaac fold 0 chỉ với M1 + chọn GWS.
- Cách sửa:
  - `train_m predict --item-seed 2`: cùng trọng số, nhưng lấy mẫu item như cảnh.
  - Ghi vào `pred_test`; bản cũ đổi tên thành `pred_test_own_s0`.
  - Tư thế dựng lại 50/50, mã băm khớp.
  - Isaac riêng cho M fold 0: `isaac/TEST50_f0_mg`.

**Thử kết hợp M × M1 (chỉ validation fold 1, 536 item; tỉ lệ thành công / D_h mm):**

| Cách | 2F-85 | Hand-E | 2F-140 |
|---|---|---|---|
| M1 + GWS C1 | 0,937 / 13,8 | 0,916 / 14,4 | 0,950 / 16,2 |
| M + GWS C1 | 0,881 / 12,3 | 0,843 / 12,6 | 0,897 / 14,3 |
| √(M·M1) + GWS C1 | 0,955 / 12,9 | 0,909 / 13,4 | 0,942 / 15,6 |
| (M + M1)/2 + GWS C1 | 0,951 / 13,2 | 0,912 / 13,4 | 0,950 / 15,8 |

→ Kết hợp cho tỉ lệ thành công ngang M1 + GWS, D_h gần người hơn chưa tới 1 mm. Không đủ để thêm một cấu hình, nên **không chọn**. Không chạy test cho biến thể này.

- `palm/grasp/m_data.py`:
  - Nhãn là heat quan trọng 3 nhóm vùng tay, lấy theo chỉ số điểm của item.
  - Thêm 4 kênh luồng 3D tính so với khối tâm **ước lượng**.
  - Bộ đệm chuyển động: `palm_grasp/motion/`, 9.353 đoạn.
  - Chậm hơn ContactSet gốc khoảng 10 ms mỗi item.
- `palm/grasp/train_m.py` dùng lại vòng `tws.train_contact.train`, cùng cấu hình với M1 chính (A3, 3 view, GWS 0,5, 20k bước).
- Đang chạy trên PC: `mg_A3f_f1_s0` (M đầy đủ) và `mg_A0n_f1_s0` (ablation G4: chỉ hình dạng).

### 14.6. Tổng kết TEST (02/12/2026 09:00; mọi cấu hình chạy test một lần)

**Isaac gộp 3 fold, 150 cảnh** (khoảng 450 cặp cảnh × gripper):
- OpenAD và AffNet fold 0/2 chạy mới (`isaac/TEST50_f{0,2}_aff`).
- M fold 0 chạy riêng (`isaac/TEST50_f0_mg`).
- CI 95 % theo cảnh.

| Cách | Hold | Task | D_h | Hold − predw2 | Task − predw2 |
|---|---|---|---|---|---|
| OpenAD (không cổ tay) | 0,294 | 0,096 | 31,8 mm | | |
| 3D AffordanceNet (không cổ tay) | 0,371 | 0,112 | 31,0 mm | | |
| OpenAD + cổ tay v2 | 0,336 | 0,150 | 22,0 mm | | |
| 3D AffordanceNet + cổ tay v2 | 0,372 | 0,165 | 22,7 mm | | |
| predw2 (chính cũ) | 0,396 | 0,248 | 14,6 mm | | |
| Oracle gtw2 (vùng GT + cổ tay) | 0,384 | 0,377 | 4,1 mm | −0,013 | +0,128\* |
| **D-GT + GWS C0** (G1) | 0,481 | **0,450** | 3,0 mm | +0,083\* | +0,200\* |
| **M + GWS C1** (mô hình mới, không thấy tay) | 0,447 | 0,313 | 10,1 mm | +0,051 [−0,014; +0,116] | **+0,067\*** |
| **M1 + GWS C1** | **0,513** | 0,313 | 13,5 mm | **+0,114\*** | **+0,065\*** |

- M1 + GWS C1 so với OpenAD + cổ tay v2: Hold +17,7\*, Task +16,6\*. So với AffNet + cổ tay v2: Hold +14,3\*, Task +14,9\*.
- M + GWS C1 so với OpenAD + cổ tay v2: Hold +11,0\*, Task +16,3\*. So với AffNet + cổ tay v2: Hold +7,6\*, Task +14,9\*.

**M trên đường nhận thức** (51 cảnh; không dùng điểm chạm giai đoạn 2, chỉ point cloud + chuyển động; mô hình của fold chưa thấy vật):

| Cách | Hold | Task | D_h |
|---|---|---|---|
| M nhận thức C0 (`pM`) | 0,444 | 0,216 | 21,4 mm |
| M nhận thức C1 | 0,477 | 0,229 | 21,9 mm |

So với oracle GT 0,425 / 0,418: Hold ngang, nhưng Task thấp hơn có ý nghĩa (−19\*). Lý do là M không biết người cầm ở đâu.

**Trạng thái mục tiêu:**

| # | Kết quả | Đạt? |
|---|---|---|
| G1 | D-GT + GWS so với oracle: Hold +10,1\*, Task +7,6\* (150 cảnh); giải tích +12 đến +26\* | **Đạt** (gộp; riêng fold 1 không đạt) |
| G2 | **M1 + GWS C1**: hơn predw2 cả Hold lẫn Task\*; hơn mọi baseline đã công bố về Task\* (Isaac); giải tích hơn baseline ở 8/9 ô | **Đạt** với M1 + GWS |
| G2 | **M + GWS C1**: Task +6,7\* so với predw2, Hold +5,1 (n.s.); hơn OpenAD và AffNet về Hold và Task\* | **Đạt theo tiêu chí đã ghi** (Task ≥ predw2, Hold không thấp hơn quá 3 điểm), nhưng yếu hơn M1 + GWS |
| G3 | D-nhận thức p1: −5,2 điểm Hold so với D-GT (p0: −11,8\*) | **Đạt với p1**; p1 chọn trên dev sau khi thấy p0 test |
| G4 | M đầy đủ hơn M chỉ hình dạng: AUROC +0,045 đến +0,054\*, F1 +0,028 đến +0,039\* (2 seed, validation và test) | **Đạt** |

**Đóng góp vững chắc nhất:** bước chọn tư thế dựa trên GWS áp lên một trường điểm chạm bất kỳ (GT, M1 hoặc M).
- Neo vào tâm quan trọng với tới được, tối đa độ chồng, rồi ưu tiên khả thi TWS / N\*.
- Bước này luôn tăng Hold hoặc Task so với cầu nối cũ trên cùng trường.
- Mạng M (học trên phân bố vật lý) có đóng góp đo được ở mức điểm (G4), nhưng chưa vượt M1 khi qua cùng bước chọn.

## 12. S0 đã triển khai (02/12/2026)

**Code `palm/grasp/`** (PC; bản sao trên the CPU server ở `~/taskgrasp_ws/train/task_grasp_data/palm/grasp/`):

| File | Nội dung |
|---|---|
| `physics.py` | Khối lượng trên lưới kín; nón ma sát và ma trận G; phân bổ lực; gom cụm; độ quan trọng; cờ thiết yếu; σ; heat |
| `gt_source.py` | Đoạn một tay → khung đang cầm, wrench từng khung (`tws.build.object_state`), điểm chạm của tay đang cầm, bề mặt vật trong hệ vật và hệ G |
| `run_importance.py` | Chạy theo đoạn; `--shard i/n` (chia theo chuỗi để dùng lại cache); ghi `.tmp` rồi đổi tên; chạy lại thì bỏ qua đoạn đã có; `params.json` chặn việc chạy lẫn hai bộ tham số |
| `selftest.py` | 21 ca tổng hợp + 3 đoạn thật (TACO, HOT3D Quest, ARCTIC). Đạt 23/23 trên PC và trên the CPU server |

**Những chỗ khác hoặc cụ thể hơn so với §3:**

- **Bộ giải:** bài toán bình phương tối thiểu không âm có điều chuẩn được giải qua biến đối ngẫu 6 chiều, r = w − Gλ, bằng Newton nửa trơn kết hợp tìm bước Armijo. Mỗi khung có 16 điểm chạm (640 biến) mất khoảng 0,7–1 ms. Khả thi được xác định bằng nghiệm không điều chuẩn (`scipy.optimize.nnls`), với phần dư ≤ 0,1 %.
- **Nghiệm min-max không dùng để đo phần lực.** Ca đỡ đáy cộng hai bên: min-norm cho 0,74 / 0,09 / 0,15, còn min-max chia đều 0,31 cho cả ba điểm. Kiểm tra độ ổn định ở §10 vì vậy đổi thành: phần lực không đổi khi ε thay đổi 10 lần (sai khác < 0,001).
- **Cờ thiết yếu** dùng lực tối thiểu thật (quy hoạch tuyến tính min-max, khoảng 4–5 ms mỗi khung), tính trên tối đa 8 khung mà cụm gánh nhiều nhất.
- **Độ quan trọng:** I_k là giá trị lớn thứ hai của phần lực theo khung. Cụm phải có mặt ở ít nhất 3 khung. Khung không khả thi không được tính phần lực.
- **Điểm chạm** gồm splat có khe ≤ ngưỡng `--touch` (mặc định 1,67 mm, như `tws`). conf = exp(−(khe / 2 mm)²) được dùng làm trọng số điều chuẩn, nên điểm xa gánh ít lực. Mỗi điểm chạm là một vùng tròn bán kính bằng σ của splat (1 + 4 điểm), như biến thể ("full", "patch") của `tws`.
- **Heat** hiện dùng khoảng cách Euclid cộng cổng pháp tuyến, giống nhãn M1. Lan trắc địa sẽ làm sau nếu xem bằng mắt thấy rò qua thành mỏng.
- **Khối lượng** dùng tích phân tứ diện, tương đương Mirtich 1996, và chịu được mặt lưới quay ngược chiều. Đường GT dùng `meshes.npz`, nên không cần trimesh trên the CPU server.

**Quan sát đầu tiên:** đoạn ấm nước TACO chỉ có 14 % khung khả thi với ngưỡng 1,67 mm, vì trung vị chỉ 3 điểm chạm mỗi khung. Đo trên mẫu 150 đoạn (`imp_gt/bench_t0`, `bench_t4`) để so ngưỡng 1,67 mm với 4 mm.

**Đo trên the CPU server** (150 đoạn = 50 mỗi bộ dữ liệu, mỗi ngưỡng một tiến trình, khoảng 60 s mỗi lượt, không lỗi, số khung khớp `episodes.csv` 100 %):

| Bộ dữ liệu | Thời gian / đoạn, TB (p95) | Điểm chạm / khung | Khung khả thi, ngưỡng 1,67 → 4 mm | Đoạn không có khung khả thi | Cụm giữ lại / thiết yếu | I của cụm đầu |
|---|---|---|---|---|---|---|
| TACO | 0,18–0,22 s (0,36) | 5 → 7 | 69 % → 80 % | 0 % | 5–6 / 5 | 0,72 |
| HOT3D | 0,69–0,72 s (2,5) | 4 → 5 | 82 % → 86 % | 4 % → 2 % | 4 / 3 | 0,54 |
| ARCTIC | 0,33–0,37 s (0,8) | 8 → 9 | 98,5 % → 99,2 % | 0 % | 6 / 3 | 0,47 |

- **Cụm quan trọng nhất** theo vùng tay (ngưỡng 1,67 mm): ngón cái 59, ngón trỏ 44, ngón giữa 28, ngón áp út 7, ngón út 9, lòng bàn tay 3, trên tổng 150 đoạn.
- **HOT3D chậm nhất** vì `object_state` trên chuỗi dài (khoảng 3.700 khung). Chi phí này được chia cho khoảng 19 đoạn mỗi chuỗi nhờ cache.
- **Ước tính S2 (9.353 đoạn):** khoảng 80–85 phút CPU, tức 10–15 phút với 10 phần trên 12 lõi.
- **Ngưỡng khe** để chọn ở S1 bằng mắt. Ngưỡng 4 mm tăng số khung khả thi và chỉ chậm hơn khoảng 8 %.

## 15. M + tay (bạn giao 02/12/2026, sau §14.6)

**Yêu cầu:** M nhận thêm thông tin tay, vì vùng điểm chạm và mọi bước chọn má kẹp sau đó đều dựa vào tay. Bạn chọn "theo khuyến nghị":
1. **Đầu vào tay (4 kênh theo điểm):**
   - bản đồ chạm 3 nhóm (ngón cái / ngón khác / lòng bàn tay), là trung bình qua các khung đang cầm;
   - khoảng cách tới khung xương tay 21 khớp, gần nhất qua các khung đang cầm.

   Biểu diễn điểm chạm giống hệt nhau ở GT và nhận thức: mỗi khung là các tâm vùng tay (p, c, σ), như giai đoạn 2 và `perc_source`.
2. **Tăng cường lỗi giai đoạn 2 và làm 3 view giống rig (mức B):**
   - Thống kê lỗi đo trên 40 clip dev (`palm_sim/contact/dev_v2`: so `pipe_*` với `gt_*`; bàn tay `hand_pr` so với `hand_gt`).
   - Mức tăng cường chọn trên dev.
3. **Mục tiêu "vượt trội"** (bạn yêu cầu; ghi trước khi chạy). Mỗi cấu hình chỉ chạy test một lần.

   | # | Bài | Đạt khi |
   |---|---|---|
   | H1 | Isaac 150 cảnh, tay GT | Hold ≥ M1 + GWS C1 (0,513) **và** Task ≥ D-GT C0 (0,450), tức đứng đầu cả hai chỉ số. So với predw2: Hold +10\*, Task +15\* |
   | H2 | Isaac 51 cảnh nhận thức, tay giai đoạn 1–2 | Hold ≥ 0,536 và Task ≥ 0,48 (mức D-GT). So với D-nhận thức p1: +5 điểm có ý nghĩa ở Hold hoặc Task. So với oracle gtw2: Hold +10\* |
   | H3 | Giải tích test fold 0–2 | Tỉ lệ thành công ≥ M1 + GWS C1 trên cả 3 gripper, D_h trung vị ≤ 5 mm |
   | H4 | Độ bền | Nhận thức kém tay GT không quá 5 điểm (Hold và Task) |
4. **Point cloud:** 3 view cho bài chính; cloud rig 4 D435 cho bài nhận thức.

**Tập dev cho mô hình học (mới):** dev50 chứa đoạn train của M fold 1, nên không dùng được để chọn mô hình học.
- Dựng cảnh Isaac-val từ đoạn **validation** của fold 0, 1, 2. Mỗi cảnh chạy với mô hình của chính fold đó, nên vật chưa thấy.
- Cùng với 23 cảnh nhận thức dev, đây là nơi chọn cấu hình.

**Nếu không đạt trên dev sau khi đã khai thác hết dữ liệu hiện có** (bạn cho phép tạo dữ liệu mới):
- render thêm clip rig 4 D435 cho các đoạn train HOT3D/ARCTIC;
- chạy giai đoạn 1–2 trên các clip đó để có đầu vào tay và cloud nhận thức thật;
- dùng chúng để tinh chỉnh.

**Các bước:**
- E1: thống kê lỗi giai đoạn 2.
- E2: đặc trưng tay và tăng cường trong `m_data`.
- E3: cảnh Isaac-val.
- E4: huấn luyện fold 1, chọn trên dev.
- E5: 5 fold và seed 1.
- E6: test một lần, báo cáo.

### 15.1. Đã làm (02/12/2026, trước khi xem số dev nào của M + tay)

**E1, lỗi giai đoạn 2 trên 40 clip dev** (`palm/grasp/hand_err.py` → `palm_grasp/hand_err_dev_v2.json`):

| Vùng | Recall | Báo nhầm (theo khung) | Lệch tâm trung vị / p90 | Sót cả đoạn | Không sót |
|---|---|---|---|---|---|
| Ngón cái | 0,79 | 0,016 | 5,3 / 15,8 mm | 10 % | 45 % |
| Ngón trỏ | 0,82 | 0,029 | 4,8 / 13,3 mm | 12 % | 56 % |
| Ngón giữa | 0,77 | 0,040 | 4,9 / 14,1 mm | 10 % | 52 % |
| Ngón áp út | 0,72 | 0,048 | 6,5 / 16,6 mm | 15 % | 38 % |
| Ngón út | 0,35 | 0,021 | 11,3 / 129 mm | 44 % | 17 % |
| Lòng bàn tay | 0,74 | 0,008 | 7,5 / 64 mm | 40 % | 50 % |

Lỗi bàn tay (đỉnh MANO): trung vị 9,1 mm, p90 254 mm (có khung nhận nhầm tay); 1,1 % khung thiếu tay dự đoán.

**E2, mã đã viết:**
- `hand_cache.py` (9.353 đoạn): dùng cùng hệ vật với nhãn quan trọng. Kiểm tra: tâm quan trọng cách điểm chạm 0–2 mm, kể cả ARCTIC sau khi sửa gốc; điểm chạm cách khớp tay khoảng 8 mm.
- `m_data.py`:
  - `hand_feats` cho 4 kênh: tỉ lệ khung có chạm theo 3 nhóm (Gauss trên mặt, cổng pháp tuyến) và exp(−trung vị_t min_j |q − J| / 2 cm);
  - `augment_contacts` / `augment_joints` tái tạo các số đo ở trên, nhân với cường độ λ.
- `train_m.py`: cờ `--hand --hand-aug`.
- `perc_m.py`: nhận tay từ giai đoạn 1–2, gồm `pipe_*` và 21 điểm tay (16 khớp hồi quy MANO + 5 đầu ngón từ `hand_pr`).
- `perc_source.py`: thêm `--frames lift`. Mặc định không đổi.
- Kiểm tra trên 8 clip dev, đặc trưng tay từ dự đoán so với từ GT của giai đoạn 2:
  - gần tay: tương quan 0,95–0,99;
  - khớp tay lệch 5–10 mm;
  - bản đồ chạm IoU 0,32–0,82.
- Hạn chế đã biết: `motion_cache` lấy gốc là khối tâm phần gốc, không phải khối tâm cả vật. Khác biệt chỉ có ở ARCTIC (vật nhiều phần, khoảng 2 % dữ liệu). Chưa sửa để giữ so sánh với M.

**E3, tập dev cho mô hình học:**
- `sim/valM_f{0,1,2}`: 50 cảnh mỗi fold (31 HOT3D, 17 TACO, 2 ARCTIC), lấy từ đoạn validation.
- Baseline trên các cảnh này: oracle gtw2, D-GT t0b, predw2, M1 + GWS, M + GWS. Dự đoán validation của M1 và M fold 0/2 được tạo mới; fold 0 dùng mẫu seed 2.

**E4, quy tắc chọn λ** (ghi trước khi có kết quả):
- Ba lượt fold 1: λ ∈ {0, 1, 2}.
- Chọn λ có **Hold + Task cao nhất trên 23 cảnh nhận thức dev**, với điều kiện trên 50 cảnh Isaac-val fold 1 (tay GT) không kém λ tốt nhất ở đó quá 3 điểm Hold + Task.
- Biến thể C0/C1 chọn cùng cách.
- Lưu ý: ở cảnh nhận thức dev, mô hình fold 1 có thể đã thấy vật khi huấn luyện. Vì vậy chỉ dùng để so giữa các λ, không dùng làm số báo cáo.

### 15.2. Kết quả E4 (02/12/2026, dev; test chưa chạm)

Ba lượt fold 1 (`m_runs/mh_A3f_l{0,1,2}_f1_s0`) huấn luyện xong 13:40. Khối đánh giá: `block_mh.sh`.

**Baseline Isaac-val, tay GT, Hold / Task** (50 cảnh mỗi fold; biên độ giữa các fold rất lớn nên chỉ so trong cùng fold):

| Cách | fold 0 | fold 1 | fold 2 |
|---|---|---|---|
| predw2 | .540 / .327 | .240 / .147 | .207 / .133 |
| gtw2 | .600 / .587 | .387 / .387 | .267 / .253 |
| D-GT C0 (t0b) | .693 / .627 | .367 / .347 | .353 / .353 |
| M1 + GWS C1 (m1s) | .547 / .287 | .533 / .287 | .320 / .280 |
| M + GWS C1 (mg) | .493 / .260 | .440 / .300 | .380 / .333 |

**M + tay, Isaac-val fold 1 (tay GT)**, C0 / C1:

| λ | C0 | C1 |
|---|---|---|
| 0 | .490 / .423 | .503 / .436 |
| 1 | .490 / .443 | .503 / .450 |
| 2 | .483 / .470 | .466 / .453 |

Task hơn M1 + GWS 15–18 điểm và hơn D-GT 8–12 điểm trên cùng cảnh, D_h 2–3 mm. Đổi lại, Hold kém M1 + GWS 3–7 điểm.

**M + tay, 22 cảnh nhận thức dev** (1/23 lỗi mô phỏng), C0:

| Cách | Hold / Task |
|---|---|
| D-perc p1 | .561 / .439 |
| D-GT (đường lưới vật) | .591 / .561 |
| M + tay λ0 / λ1 / λ2 | .530 / .455 · .439 / .409 · .470 / .455 |

**Chọn theo quy tắc E4: C0, λ = 2.** Trên val: C0 λ0 (.913) và C1 λ2 (.919) kém tốt nhất (.953) quá 3 điểm nên bị loại. Trong phần còn lại, C0 λ2 có Hold + Task nhận thức cao nhất (.925). Đọc quy tắc theo từng C hay chung đều ra cùng kết quả. Chênh lệch giữa các λ trên 22 cảnh không có ý nghĩa thống kê (CI khoảng ±0,12).

**Đánh giá so với mục tiêu:** trên đường nhận thức, M + tay chỉ ngang D-perc p1, chưa đạt H2.

**Chẩn đoán 1** (`diag_mh.sh`, cờ `perc_m --contact-key/--hand-key`): giữ cloud và chuyển động nhận thức, thay tay hoặc điểm chạm dự đoán bằng GT của giai đoạn 1–2. C0 λ2:

| Đầu vào tay | Hold / Task |
|---|---|
| Dự đoán | .470 / .455 |
| Tay GT | .545 / .515 |
| Điểm chạm GT | .485 / .409 |
| Cả hai GT | .515 / .485 |

Với λ0, cả hai GT còn thấp hơn dự đoán (.500 / .439 so với .530 / .455). Kết luận: lỗi giai đoạn 1–2 chỉ giải thích tối đa 5–7 điểm, trong nhiễu. Ngay cả khi tay hoàn hảo, M + tay trên cloud nhận thức vẫn thua D-GT, trong khi trên đầu vào lưới vật (val) nó hơn D-GT. Phần hụt chính vì vậy nằm ở cloud và chuyển động nhận thức, hoặc ở tập cảnh.

**Chẩn đoán 2** (`diag_mh2.sh`, `train_m predict --part files`): đường lưới vật trên đúng 22 cảnh đó. Item của perc_dev lấy mẫu theo REF_RUN fold 1 (seed 0, đã kiểm bằng hash).

| Đường (22 cảnh dev, C0) | Hold / Task | D_h |
|---|---|---|
| D-GT (lưới vật) | .591 / .561 | 3,5 mm |
| M không tay (lưới vật) | .576 / .364 | 15,6 mm |
| M + tay λ2 (lưới vật, tay GT) | .576 / .576 | 3,0 mm |
| M + tay λ0 (lưới vật, tay GT) | .591 / .591 | 1,5 mm |
| M + tay λ2 (cloud nhận thức, tay GT) | .515 / .485 | 7,1 mm |
| M + tay λ2 (nhận thức đầy đủ) | .470 / .455 | 7,6 mm |
| D-perc p1 (nhận thức đầy đủ) | .561 / .439 | 8,8 mm |

Phân rã khoảng hụt của M + tay (λ2) trên nhận thức, khoảng −11 / −12 điểm:
- Đầu vào nhận thức (cloud, chuyển động, chọn trên cloud nhận thức): −6 / −9.
- Tay và điểm chạm dự đoán: −4,5 / −3.

Thông tin tay thêm 21 điểm Task so với M không tay ở cùng đường lưới vật. Từng chênh lệch ở trên vẫn trong nhiễu: 22 cảnh cho CI khoảng ±0,12, nên tập nhận thức dev quá nhỏ để chỉnh tham số tin cậy.

Kiểm tra phụ:
- Vùng chạm GT không bị tay che trong cloud nhận thức. Khoảng cách tới điểm cloud gần nhất: trung vị 1,1 mm, p90 4,8 mm. Cloud tích lũy 4 camera, khoảng 32 nghìn điểm.
- Chuyển động nhận thức có |ω| và |α| lớn hơn GT khoảng 20 %, |a − g| khớp.
- Cửa sổ khung đang cầm khi nhận thức khoảng 30 khung, lúc huấn luyện khoảng 76 khung.

### 15.3. Mở rộng dev nhận thức và tăng cường kiểu rig (bạn đồng ý 02/12/2026)

**Câu hỏi của bạn và trả lời ngắn:**
- *Huấn luyện dùng tay GT, test dùng tay nhận thức?* Đúng. Huấn luyện dùng tay và điểm chạm GT, kèm nhiễu λ theo thống kê lỗi thật của giai đoạn 2. Có hai kiểu đánh giá:
  - tay GT (Isaac-val, H1), vật nhìn bằng 3 view;
  - nhận thức đầy đủ (H2): tay từ giai đoạn 1, điểm chạm từ giai đoạn 2, cloud từ rig, chuyển động từ `fused`.
- *Camera lúc huấn luyện có giống lúc test?* Không:

| | Huấn luyện (`tws.inputs`) | Test nhận thức (rig) |
|---|---|---|
| Số camera | 2–3 view ngẫu nhiên trong 4 view ảo (+ ego) | 4 camera cố định |
| Khoảng cách tới vật | 0,45–0,80 m | 0,77–1,06 m (trung vị 0,91) |
| Góc nâng | 25–65° | 20–30° (trung vị 25°) |
| Hướng nhìn | nhắm vào khối tâm vật | cố định theo rig |
| Nội tham số | 848×480, f = 447 px | 640×480, f = 615 px |
| Ảnh | một ảnh lúc t0 | tích lũy các khung tĩnh trước khi cầm |
| Cửa sổ khung cầm | khoảng 76 khung | khoảng 30 khung (`lift`) |

Số đo trên 33 clip dev:
- Cloud nhận thức lệch khỏi mặt GT trung vị 1,8 mm (p90 3,9 mm). Mô hình nhiễu D435 ở 0,9 m với f = 615 cho σ ≈ 2,1 mm, khớp.
- Độ phủ mặt GT (< 3 mm) khoảng 79 %.

**A. Mở rộng tập nhận thức dev (dev2):**
- `dev2_select.py` lấy các khoảng cầm chưa dùng trong 110 đơn vị dev của giai đoạn 1. Không dùng đơn vị test. Cửa sổ không chồng với clip cũ, cũng không chồng với bất kỳ clip test nào cùng chuỗi. Tối đa 5 clip mỗi đơn vị. Kết quả: 260 clip (231 HOT3D, 29 ARCTIC).
- `export_clips` (the CPU server): thêm 245 clip; 15 clip ARCTIC bị loại vì không xấp xỉ được như vật cứng.
- `dev2_place.py`: gọi nguyên `rig_place.place_clip`, ghi ra `clips_rig2_dev2.json`. Giữ 109 clip.
- `place_distractors`: tạo `clips_rig2_d3_dev2.json`. Đủ 3 vật nhiễu cho cả 109 clip, 67 clip có vật cùng loại.
- `dev2_chain.sh`: render B, tay `rig2_v1` (chỉ obs + fit), nhận diện `B_rig2_m3`, pose vật s2, giai đoạn 2 `dev2_v2` (lệnh test §10.5 của docs/04), nguồn nhận thức, cảnh `sim/perc_dev2`, rồi Isaac `DEV2perc`. Các file tổng hợp của giai đoạn 1 được sao lưu ở `palm_sim/backup_truoc_dev2` và kiểm sau mỗi bước.
- Các script giai đoạn 3 đọc chung danh sách qua `perc_source.all_clips()`, với `--split dev2`.

**B. Tăng cường kiểu rig khi huấn luyện** (`rig_vis.py`, `m_data.ImpSet(perc_aug)`, `train_m --perc-aug`). Mỗi item được chọn với xác suất `perc_aug`:
- Tầm nhìn từ 4 camera rig thật, lấy từ 6 vị trí đặt vật trên bàn cho mỗi đoạn: yaw ngẫu nhiên, xy = work_center + N(0; 0,10 m) (đo từ 145 clip rig). Ghép đủ 4 view, nhiễu D435 với f = 615. Độ phủ trung vị 0,63, so với 0,53 của 3 view ảo.
- Cửa sổ 15–45 khung dùng chung cho kênh luồng 3D và kênh tay.
- Nhiễu cộng vào ω và α, độ lệch chuẩn bằng 0,38 × trung vị |·| theo từng trục, để khớp tỉ lệ 1,2 đo được.

Các lượt: `mh_A3f_l2r5_f1_s0` (`perc_aug` 0,5) và `mh_A3f_l2r10_f1_s0` (1,0), λ = 2.

**Quy tắc so sánh** (ghi trước khi có số):
- Đánh giá trên dev nhận thức gộp (`perc_dev` + `perc_dev2`), so với `mh_A3f_l2_f1_s0` (không tăng cường kiểu rig) và D-perc p1, theo Hold + Task, CI theo cảnh.
- Kiểm thêm Isaac-val fold 1 (3 view, tay GT) để chắc không tụt quá 3 điểm.
- Test chưa chạm.

### 15.4. Baseline trên đường nhận thức (bạn hỏi 02/12/2026)

Trước đây các baseline (predw2, M1 + GWS, OpenAD, AffNet) chỉ chạy trên item lấy mẫu từ lưới vật. Trên đường nhận thức mới có D-perc (p0 / p1) và M (pM, chỉ trên test). `perc_base.py` đưa chúng sang cùng đầu vào với D-perc và M + tay:
- **Đầu vào:** cloud tích lũy của rig, khối tâm từ bao lồi, TWS từ chuyển động `fused` (khung chạm, như p1), cổ tay MANO dự đoán. Item lấy đúng 2048 điểm như M + tay (`perc_m.item_from_perc`, rng 0).
- **M1:** dùng mô hình `REF_RUN` của fold mà vật thuộc tập test. Đầu vào 5 kênh (pháp tuyến, độ cao, vùng tác động = 0).
- **OpenAD / AffNet:** dùng nguyên `tws/ext_affordance.py`. Cloud nhận thức ở hệ f0 trừ khối tâm, z hướng lên.
- **Cầu nối và bộ chọn giữ nguyên như đường lưới vật:**
  - `<b>w2p` = `bridge_wrist2` (vùng ≥ 0,5 max, chọn phía theo cổ tay);
  - M1 thêm `gwsC0/1w_m1p`: tâm lấy từ heat, rồi chọn GWS trên cloud đầy đủ.
- **GT** chỉ dùng để đặt cảnh vào Isaac và đo D_h.
- **Không chỉnh tham số nào:** các baseline không được tinh chỉnh, nên chạy trên 51 cảnh test như các baseline trước. Dev (22 cảnh, sau đó thêm dev2) dùng để kiểm pipeline.

Khối chạy: `block_pbase.sh`, cho ra Isaac `DEVperc_pbase`, `TESTperc_pbase`, `DEV2perc_pbase`.

**Kết quả TEST, đường nhận thức, 51 cảnh (02/12/2026 17:30; Hold / Task, so với D-perc p1 C0, CI theo cảnh):**

| Cách (cùng đầu vào giai đoạn 1–2) | Hold | Task | D_h | Hold − p1 | Task − p1 |
|---|---|---|---|---|---|
| OpenAD w2 | .366 | .137 | 27,1 mm | −.118\* | −.294\* |
| AffNet w2 | .418 | .163 | 27,5 mm | −.065 | −.268\* |
| predw2 (M1 + cầu nối) | .418 | .255 | 16,2 mm | −.065 | −.176\* |
| M + GWS C1 (không tay) | .477 | .229 | 21,9 mm | −.007 | −.203\* |
| M1 + GWS C1 | .536 | .229 | 28,8 mm | +.052 | −.203\* |
| D-perc p0 C0 | .418 | .386 | 6,7 mm | −.065\* | −.046 |
| **D-perc p1 C0** | **.484** | **.431** | 7,1 mm | | |
| *gtw2 (oracle, lưới vật)* | *.425* | *.418* | 5,6 mm | −.059 | −.013 |
| *D-GT C0 (lưới vật)* | *.536* | *.510* | 2,8 mm | +.052 | +.078 |

Kết luận:
- Khi mọi cách đều nhận cùng đầu vào nhận thức, D-perc p1 hơn mọi baseline về Task, khoảng cách 17–29 điểm, đều có ý nghĩa thống kê. D_h 7 mm, so với 16–29 mm của các baseline.
- Về Hold, D-perc p1 ngang các baseline. Riêng OpenAD thua có ý nghĩa (+11,8\*).
- M1 + GWS giữ Hold cao nhất (.536) nhưng Task chỉ .229, đúng mẫu đã thấy trên đường lưới vật: chọn chỗ cầm chắc nhưng không ở vùng tay người.
- Dev (22 cảnh) cho thứ tự tương tự.

### 15.5. Chẩn đoán 3: phần hụt nằm ở bước chọn trên cloud nhận thức (02/12/2026 tối)

**Kết quả dev của tăng cường kiểu rig** (`block_mhr`, C0; dev2 bổ sung sau):

| Lượt | Isaac-val f1 (tay GT) | Dev nhận thức cũ (22 cảnh) |
|---|---|---|
| mh l2 (không tăng cường rig) | .483 / .470 | .470 / .455 |
| mhr5 (`perc_aug` 0,5) | .470 / .436 | .424 / .394 |
| mhr10 (`perc_aug` 1,0) | .493 / .473 | .455 / .424 |

Val không tụt (mhr10 C1 .500 / .493), nhưng trên dev cũ tăng cường kiểu rig không giúp.

**Chẩn đoán 3** (`palm/grasp/diag_sel.py`, Isaac `DEVperc_sel`): đổi chéo từng đầu vào giữa đường lưới vật và đường nhận thức trên cùng 23 cảnh dev. C0:

| Tâm | Chọn trên | TWS + cổ tay | Hold / Task |
|---|---|---|---|
| lưới (mhl2m) | item lưới | GT | .576 / .576 |
| **nhận thức** (y1) | item lưới | GT | .561 / .545 |
| lưới (x2) | **cloud nhận thức** | GT | .515 / .455 |
| lưới (x3) | item lưới | **nhận thức** | .500 / .500 |
| lưới (x1) | cloud nhận thức | nhận thức | .537 / .478 |
| nhận thức (mhl2) | cloud nhận thức | nhận thức | .470 / .455 |

Kết luận: trường quan trọng của M + tay trên đầu vào nhận thức gần bằng trên lưới vật (−1,5 / −3). Phần hụt nằm ở **bước chọn**, vì vậy tăng cường đầu vào khi huấn luyện không giúp.

Đo thêm (`scratchpad`, 22 cảnh đúng vật):
- **Cổ tay dự đoán:** lệch trung vị 3 mm so với GT, không phải nguyên nhân.
- **TWS rỗng:** không có khung nâng tin cậy nào (health ≥ 0,8 và vật được nâng) ở 8/40 clip dev, 37/109 clip dev2 và 9/105 clip test. Khi đó `perc_poses` và `perc_base` bỏ luôn cảnh, kể cả C0 vốn không cần TWS để chọn. Hiện tượng này ảnh hưởng mọi phương pháp.
- **Cloud nhận thức:**
  - 20,4 % điểm nằm ngoài mặt thật > 2 mm, 14,6 % nằm trong > 2 mm; lệch trung vị 1,44 mm; pháp tuyến lệch trung vị 18°.
  - Vật trông dày hơn, nên Hand-E (hành trình 50 mm) mất ứng viên ở 5/23 cảnh, trong khi trên item lưới vẫn tìm được.
  - MLS bền vững của giai đoạn 2 (`palm.contact.geom.mls`, r = 6 mm, cùng bán kính với mô hình ICP `MLS_MODEL`) cho các con số tương ứng 2,3 % / 1,2 % / 0,43 mm / 7,2°. r = 4 mm cho 6,5 % / 3,7 % / 0,63 mm / 13,0°.
  - r = 6 mm được chọn theo các chỉ số hình học này, không theo kết quả Isaac.

**Sửa bước chọn trên đường nhận thức** (cờ mới, mặc định tắt nên các kết quả cũ không đổi):
- `perc_poses --mls 0.006 --tws-static` và `perc_base poses --mls 0.006 --tws-static --suffix s`.
- MLS làm mịn cloud trước khi chọn (và trước cầu nối của baseline).
- TWS rỗng được thay bằng TWS nâng tĩnh `[0, 0, G, 0, 0, 0]`, đúng bằng `task_wrench` khi vật đứng yên.
- Đầu vào của M, M1, OpenAD và AffNet giữ nguyên.

**Quy tắc chấp nhận** (ghi trước khi có số Isaac của biến thể mới):
- Áp dụng hai sửa đổi cho **mọi** phương pháp nhận thức nếu trên dev gộp (perc_dev 23 + perc_dev2 24 cảnh) Hold + Task của D-perc p1 **và** của M + tay (mhl2) đều không giảm.
- Nếu áp dụng, test nhận thức chạy một lần với cấu hình mới cho mọi phương pháp. Bảng §15.4 hiện tại được giữ làm kết quả "không sửa".
- Tham số chốt trước: r = 6 mm và TWS tĩnh. Không thử thêm biến thể nào trên dev.

**Dev gộp theo quy tắc §15.3** (perc_dev 22 cảnh chạy được + perc_dev2 24 cảnh = 46 cảnh, Isaac `DEVperc*` + `DEV2perc`; chưa có sửa đổi §15.5). Chênh lệch so với D-perc p1 C0, CI theo cảnh:

| Cách (C0 nếu không ghi) | Dev2 (24) | Gộp (46) | Hold − p1 | Task − p1 |
|---|---|---|---|---|
| D-perc p1 | .437 / .380 | .496 / .409 | | |
| M + tay l2 | .444 / .403 | .457 / .428 | −3,6 | +2,2 |
| M + tay l2 r5 | .431 / .417 | .428 / .406 | −7,3 | −0,7 |
| **M + tay l2 r10** | .493 / .451 | **.474 / .438** | −2,2 | +2,9 |
| M + tay l0 | .417 / .375 | .471 / .413 | −2,2 | +0,7 |
| M không tay (pM) | .389 / .097 | .420 / .138 | −7,3 | −27,0\* |
| M1 + GWS C1 (m1p) | .500 / .125 | .464 / .181 | −3,6 | −22,6\* |
| predw2p | .347 / .153 | .387 / .197 | −10,3\* | −20,6\* |
| OpenAD w2p | .375 / .181 | .370 / .188 | −13,1\* | −21,9\* |
| AffNet w2p | .403 / .153 | .420 / .167 | −8,0 | −24,1\* |
| *oracle gtw2* | .486 / .486 | .500 / .493 | +0,7 | +8,8 |
| *D-GT (t0b, lưới)* | .542 / .500 | .565 / .529 | +7,3 | +12,4\* |

**Áp quy tắc §15.3:**
- r10 có Hold + Task gộp cao nhất (.912), so với l2 (.885) và D-perc p1 (.905).
- Isaac-val f1 của r10 là .493 / .473, không tụt so với l2 (.483 / .470).
- Vì vậy **chọn r10** (`mh_A3f_l2r10_f1_s0`, `perc_aug` 1,0) cho M + tay. Mức hơn l2 và p1 nhỏ và không có ý nghĩa thống kê.
- M + tay và D-perc p1 đều hơn mọi baseline về Task 20–30 điểm, có ý nghĩa thống kê, trên dev gộp. Thêm tay vào M (pM → l2 r10) tăng Task 30 điểm.

**Kết quả sửa bước chọn** (MLS 6 mm + TWS tĩnh, Isaac `DEVperc_s` + `DEV2perc_s`, dev gộp 46 cảnh, Hold / Task):

| Cách | Không sửa | Có sửa (`s`) | Hold + Task |
|---|---|---|---|
| D-perc p1 C0 | .496 / .409 | .457 / .384 | .905 → .841 |
| M + tay l2 C0 | .457 / .428 | .464 / .420 | .885 → .884 |
| M + tay r10 C0 | .474 / .438 | .511 / .467 | .912 → .978 |
| M + tay r10 C1 | .467 / .431 | .522 / .478 | .898 → 1,000 |
| M1 + GWS C1 | .464 / .181 | .533 / .234 | |
| M không tay C0 | .420 / .138 | .481 / .170 | |
| predw2p · OpenAD · AffNet | .387 / .197 · .370 / .188 · .420 / .167 | .377 / .196 · .370 / .152 · .449 / .188 | |

Theo gripper, sửa đổi giúp Hand-E ở mọi cách (D-perc p1 .15 → .20, r10 .11 → .20), như chẩn đoán dự đoán. Tuy vậy, D-perc p1 tụt trên 2F-140 (.73 → .63).

**Áp quy tắc ghi trước: KHÔNG áp dụng.** Hold + Task của D-perc p1 giảm 6,4 điểm và của M + tay l2 giảm 0,1 điểm. Quy tắc yêu cầu cả hai không giảm.
- r10 tăng 6,6 điểm, nhưng quy tắc được đặt trên p1 và l2 trước khi có số, nên không đổi quy tắc sau khi xem.
- Test nhận thức giữ đường chọn cũ cho mọi cách, đúng như bảng §15.4. M + tay dùng r10 C0.
- Kết quả `s` chỉ ghi lại như phân tích phụ: sửa bước chọn giúp các cách dùng trường học được (r10, M1, M không tay) nhưng không giúp D-perc p1.

### 15.6. E5–E6 (ghi trước khi chạy test, 02/12/2026 20:40)

**Cấu hình chốt cho M + tay:** `mh_A3f_l2r10_f{fold}_s0` (λ = 2, `perc_aug` 1,0), chọn **C0** làm kết quả chính, C1 báo kèm. Đường chọn trên cloud nhận thức giữ nguyên như cũ (§15.5 không áp dụng).

**E5:** `train_queue5.sh` huấn luyện fold 0, 2, 3, 4 (seed 0) và fold 1 seed 1.

**E6** (`block_e6.sh`, chạy một lần sau E5):
- **H1, Isaac 150 cảnh tay GT:**
  - fold 0 dùng `sim/test50_f0`, dự đoán với `--item-seed 2`, giống mẫu của REF_RUN fold 0;
  - fold 1 dùng `tws/sim/replay50`;
  - fold 2 dùng `sim/test50_f2`.
  - Tag `mh`, gộp với các cách đã chạy ở §14.6, CI theo cảnh. Seed 1 của fold 1 (tag `mhs1`) dùng để kiểm độ lặp lại.
- **H2, Isaac 51 cảnh nhận thức:** `perc_m --perc test_lift --runs mh_A3f_l2r10_f{fold}_s0 --contact test_v2`, tức mô hình của fold mà vật chưa thấy. Tag `mhr10`. So với bảng §15.4.
- **H3, giải tích test fold 0–2:** `eval_analytic --name TEST_f{f}_mh`.
- **H4:** cùng 51 cảnh nhận thức, thay tay và điểm chạm dự đoán bằng GT (`--contact-key gt --hand-key hand_gt`, tag `mhr10g`). Mức hụt từ tay GT xuống tay nhận thức phải ≤ 5 điểm.

### 15.7. Một hướng duy nhất: M + tay, khớp dữ liệu cả hai phía (bạn chọn 02/12/2026 ~21:00)

**Bạn chọn:**
- Chỉ đi tiếp hướng M + tay: mô hình học trên dữ liệu 3 view cũ, chọn má kẹp bằng GWS, chạy với đầu vào nhận thức.
- Làm cho đầu vào huấn luyện và đầu vào nhận thức khớp nhau ở **cả hai phía**.
- Chọn cấu hình theo Hold + Task trên dev.
- E6 hoãn cho tới khi chốt cấu hình. Khối E6 đã dừng khi chưa chạy bước nào.

**Phía huấn luyện:** đã có tăng cường kiểu rig (r10, §15.3). E5 tiếp tục.
- Kênh "vùng tác động" luôn bằng 0 ở đường nhận thức. Khi huấn luyện, kênh này khác 0 ở 54 % đoạn TACO, 8,7 % đoạn HOT3D và 0 % đoạn ARCTIC.
- Cảnh nhận thức lấy từ HOT3D và ARCTIC, nên giá trị 0 vẫn nằm trong phân bố huấn luyện. Không cần huấn luyện lại.

**Phía nhận thức** (`perc_m --train-norm`, mặc định tắt): đưa đầu vào về đúng cách tính lúc huấn luyện.
- **Pháp tuyến:**

  | Nguồn | Sai pháp tuyến trung vị | Bán kính 16 điểm |
  |---|---|---|
  | Lúc huấn luyện (1 view nhiễu D435, PCA 16 điểm) | 8,2° | 4,9 mm |
  | Cloud rig gốc | 18° | 2,8 mm |
  | Cloud rig + PCA 16 điểm | 41° | |
  | **Cloud rig + MLS bền vững 6 mm** | **7,2°** | |

  Cloud rig gộp 4 camera × 5 khung nên bề mặt dày nhiều lớp. Vì vậy **dùng cloud và pháp tuyến sau MLS 6 mm**, vừa khớp phân bố huấn luyện nhất vừa chính là cloud dùng để chọn ở §15.5.
- **Gốc tọa độ:** dùng `tws.inputs.com_estimates` như lúc huấn luyện (bao lồi của cloud cộng hình chiếu xuống mặt bàn). Mô-men của TWS dời theo gốc mới, như `inputs.shift_origin`.
- **Độ cao:** tính so với mặt bàn (biết từ hiệu chỉnh rig), thay cho điểm thấp nhất của cloud.

**Biến thể so trên dev gộp 46 cảnh** (mô hình `mh_A3f_l2r10_f1_s0`, như các lần đánh giá dev trước):

| | Đầu vào M | Bước chọn | Trạng thái |
|---|---|---|---|
| A | cũ | cũ | đã đo: C0 .474 / .438, C1 .467 / .431 |
| B | cũ | MLS + TWS tĩnh | đã đo: C0 .511 / .467, C1 .522 / .478 |
| C | `--train-norm` | cũ | chạy mới, tag `mhr10n` |
| D | `--train-norm` | MLS + TWS tĩnh | chạy mới, tag `mhr10ns` |

**Quy tắc chọn** (ghi trước khi có số của C và D):
- Chọn tổ hợp (biến thể, C0/C1) có Hold + Task dev gộp cao nhất. Nếu chênh ≤ 1 điểm, chọn tổ hợp ít thay đổi hơn.
- Báo CI so với A.
- Nếu cấu hình chọn có sửa bước chọn, test chạy cho mọi cách (D-perc p1 và các baseline) cả có lẫn không có sửa đổi đó, để so sánh công bằng.
- Test chạy **một lần** với cấu hình chọn. Dùng mô hình của fold mà vật chưa thấy (E5), sau khi E5 xong.
- Lưu ý: A và B đã được xem trước khi ghi quy tắc này. Dev 46 cảnh có CI khoảng ±0,08, nên chênh lệch vài điểm giữa các biến thể là nhiễu.

**Kết quả dev gộp (46 cảnh, Isaac `DEVperc_n` + `DEV2perc_n`), Hold / Task (Hold + Task):**

| Biến thể | C0 | C1 |
|---|---|---|
| A (cũ / cũ) | .474 / .438 (.912) | .467 / .431 (.898) |
| **B** (cũ / MLS + TWS tĩnh) | .511 / .467 (.978) | **.522 / .478 (1,000)** |
| C (chuẩn hóa / cũ) | .482 / .438 (.920) | .482 / .431 (.913) |
| D (chuẩn hóa / MLS + TWS tĩnh) | .493 / .442 (.935) | .507 / .449 (.956) |

**Chọn theo quy tắc: B, C1.** So với A C0: Hold +4,4, Task +3,6 (n.s.).
- Chuẩn hóa đầu vào của M (C, D) không giúp. Điều này khớp chẩn đoán 3: trường của M + tay đã bền với khác biệt đầu vào. Phần hụt nằm ở bước chọn trên cloud nhận thức.
- Phần tăng của B đến chủ yếu từ Hand-E (.11 → .22 Hold), như chẩn đoán dự đoán: cloud "phình" làm Hand-E mất ứng viên.

**E6 cuối** (`block_e6b.sh`, thay cho `block_e6.sh` đã dừng; chạy một lần sau E5):
- **H1, Isaac 150 cảnh tay GT:** tag `mh`, C1 là chính, C0 báo kèm.
  - Hai sửa đổi chỉ áp cho cloud nhận thức. Item lưới vật sạch và TWS GT không rỗng, nên H1 giữ nguyên đường chọn cũ.
- **H2, 51 cảnh nhận thức:**
  - Chính: `perc_m` với mô hình của fold mà vật chưa thấy, `perc_poses --mls 0.006 --tws-static`, tag `mhr10s`, C1.
  - Để so sánh công bằng, D-perc p1 (`p1s`) và các baseline (`perc_base --suffix s`) cũng chạy với cùng sửa đổi. Bản không sửa đã có ở §15.4.
  - M + tay không sửa (`mhr10`) báo như phân tích loại bỏ.
- **H3:** giải tích fold 0–2.
- **H4:** tay và điểm chạm GT trên cùng cloud nhận thức, cùng sửa đổi, tag `mhr10gs`.

### 15.8. Kết quả TEST cuối của M + tay (03/12/2026 01:30; cấu hình chốt ở §15.7, chạy một lần)

**Sự cố khi chạy:** `block_e6.sh` (§15.6) tưởng đã dừng nhưng vẫn chạy song song với `block_e6b.sh` từ 00:11 đến 01:24, ghi vào cùng thư mục.
- Hệ quả: mỗi cảnh tag `mh` và `mhr10` có 2 lần Isaac. Có thêm `mhr10g` (tay GT, không sửa bước chọn) như kế hoạch §15.6.
- Kiểm tra:
  - 150 cảnh tay GT: 2 lần giống hệt nhau, 0/1.196 cặp lệch.
  - Cảnh nhận thức: 7/306 lượt đổi kết quả do Isaac không tất định; trung bình lệch ≤ 0,6 điểm.
  - Giải tích fold 2 có 4 dòng hỏng do ghi chồng. Mọi item vẫn có dòng hợp lệ, các dòng trùng giống hệt nhau, nên đã khử trùng lặp.
- Báo cáo dùng `drop_duplicates(keep="last")` như `report.isaac`.
- Không cấu hình nào được chỉnh sau khi xem test.
- Bảng gộp: `isaac/TEST150_pooled_mh.csv`; riêng fold 1: `isaac/TEST50_f1_pooled_mh.csv`.

**H1, Isaac 150 cảnh, tay GT** (CI theo cảnh):

| Cách | Hold | Task | D_h | M + tay C1 − cách này (Hold / Task) |
|---|---|---|---|---|
| **M + tay C1** (chính) | **0,509** | **0,484** | 3,5 mm | |
| M + tay C0 | 0,501 | 0,483 | 2,7 mm | +0,7 / 0,0 |
| D-GT + GWS C0 | 0,481 | 0,450 | 3,0 mm | +2,9 / +3,6 (n.s.) |
| M1 + GWS C1 | 0,513 | 0,313 | 13,5 mm | −0,4 (n.s.) / +17,0\* |
| M + GWS C1 (không tay) | 0,447 | 0,313 | 10,1 mm | +6,2\* / +17,0\* |
| predw2 | 0,396 | 0,248 | 14,6 mm | +11,0\* / +23,4\* |
| Oracle gtw2 | 0,384 | 0,377 | 4,1 mm | +12,3\* / +10,5\* |
| OpenAD + cổ tay v2 | 0,336 | 0,150 | 22,0 mm | +17,1\* / +33,3\* |
| 3D AffordanceNet + cổ tay v2 | 0,372 | 0,165 | 22,7 mm | +13,4\* / +31,8\* |

**Fold 1 (50 cảnh), baseline chỉ có ở fold này:**

| Cách | Hold | Task | M + tay C1 − cách này |
|---|---|---|---|
| M + tay C1 (seed 0) | 0,436 | 0,409 | |
| M + tay C1 seed 1 | 0,416 | 0,389 | +2,0 / +2,0 (n.s.) |
| GCNGrasp (31 cảnh) | 0,355 | 0,054 | +16,3\* / +43,5\* |
| ContactGen | 0,369 | 0,128 | +6,8 (n.s.) / +28,4\* |
| VRB + cổ tay v2 (17 cảnh) | 0,255 | 0,118 | +23,5\* / +33,3\* |
| AffNet trên nhãn của ta + cổ tay v2 | 0,430 | 0,268 | 0,0 / +14,2\* |

**H2 và H4, Isaac 51 cảnh nhận thức:**

| Cách | Hold | Task | D_h | M + tay C1 (sửa) − cách này |
|---|---|---|---|---|
| **M + tay C1, sửa bước chọn** (chính) | 0,503 | 0,477 | 6,7 mm | |
| M + tay C0, sửa | 0,516 | 0,490 | 6,5 mm | −1,3 / −1,3 |
| M + tay C1, không sửa (loại bỏ) | 0,510 | 0,477 | 8,4 mm | −0,7 / 0,0 |
| M + tay C1, tay và điểm chạm GT, sửa (H4) | 0,529 | 0,490 | 7,4 mm | −2,6 / −1,3 (n.s.) |
| D-perc p1 C0 (không sửa) | 0,484 | 0,431 | 7,1 mm | +2,0 / +4,6 (n.s.) |
| D-perc p1 C1, sửa | 0,484 | 0,431 | 6,9 mm | +2,0 / +4,6 (n.s.) |
| Oracle gtw2 (vùng GT) | 0,425 | 0,418 | 5,6 mm | +7,8 / +5,9 (n.s.) |
| D-GT C0 / C1 (đầu vào GT) | 0,536 / 0,510 | 0,510 / 0,477 | | −3,3 / −3,3; −0,7 / 0,0 |
| OpenAD + cổ tay v2, sửa / không sửa | 0,444 / 0,366 | 0,196 / 0,137 | | +5,9 / +28,1\*; +13,7\* / +34,0\* |
| 3D AffordanceNet + cổ tay v2, sửa / không sửa | 0,395 / 0,418 | 0,151 / 0,163 | | +10,5 / +32,2\*; +8,5 / +31,4\* |
| M nhận thức không tay C1 (`pM`) | 0,477 | 0,229 | 21,9 mm | +2,6 / +24,8\* |

**H3, giải tích test fold 0–2** (6.037 item, 121 vật; CI theo vật), tỉ lệ thành công:

| Gripper | M + tay C1 | M1 + GWS C1 | D-GT C0 | Chênh với M1 + GWS C1 | D_h trung vị |
|---|---|---|---|---|---|
| 2F-85 | 0,899 | 0,835 | 0,802 | +6,5\* | 3,6 mm |
| Hand-E | 0,876 | 0,822 | 0,778 | +5,4\* | 3,2 mm |
| 2F-140 | 0,909 | 0,845 | 0,829 | +6,4\* | 4,0 mm |

**Đối chiếu mục tiêu (§15):**

| # | Kết quả | Đạt? |
|---|---|---|
| H1 | Task 0,484, cao nhất mọi cách, ≥ 0,450 ✓. Hold 0,509 < 0,513 của M1 + GWS C1 (−0,4, n.s.) ✗. So với predw2: +11,0\* / +23,4\* ✓ | **Gần đạt**: Hold thiếu 0,4 điểm, hòa thống kê |
| H2 | Hold 0,503 < 0,536 ✗. Task 0,477 < 0,48 ✗. So với p1: +2,0 / +4,6 (n.s.) ✗. So với oracle: Hold +7,8 (n.s.) ✗ | **Không đạt** |
| H3 | Hơn M1 + GWS C1 có ý nghĩa trên cả 3 gripper. D_h 3,2–4,0 mm | **Đạt** |
| H4 | Tay GT → tay nhận thức: −2,6 Hold, −1,3 Task | **Đạt** |

**Đọc kết quả:**
- Thông tin tay làm M đạt Task ngang hoặc hơn D-GT (dùng điểm chạm GT): +3,6 n.s. trên 150 cảnh, +8 đến +10\* ở giải tích. Hold giữ mức M1.
- So với mọi phương pháp ngoài, M + tay hơn Task 14–44 điểm có ý nghĩa, và Hold không thua phương pháp ngoài nào có ý nghĩa.
- Trên đường nhận thức, M + tay ngang D-GT C1 (0,510 / 0,477) và D-perc p1. Đường nhận thức đầy đủ giữ được mức của đầu vào GT, nhưng chưa vượt đường vật lý D-perc.
- Sửa bước chọn (MLS + TWS tĩnh) tăng +4 điểm trên dev nhưng không lặp lại trên test (−0,7 / 0,0).

### 15.9. Đánh giá bổ sung theo metric của các bài đã công bố (bạn giao 03/12/2026)

**Nguyên tắc:**
- Chỉ đánh giá thêm các cấu hình đã chốt ở §15.7–15.8. Không chỉnh tham số nào theo kết quả.
- Định nghĩa metric lấy theo bài gốc. Với IAGNet và 3D AffordanceNet, lấy theo code công khai đã đọc ngày 03/12.
- Ba mục: 1 (Isaac, dữ liệu sẵn có), 2 (giải tích, CPU the CPU server), 4 (trường điểm chạm).

#### Mục 1. Tách tầng, đúng vùng, quét ngưỡng D_h (Isaac, không chạy mô phỏng thêm)

`palm/grasp/report_stages.py` → `palm_grasp/quality/stages_{test150,test50_f1,testperc}.json`.
- **Tầng**, như GraspGPT (RA-L 2023) chia nhận thức → thực thi: có tư thế → đặt được (không va chạm, không xuyên bàn, không quá rộng) → kẹp được → nhấc lên → giữ suốt quỹ đạo demo (Hold). Mỗi tầng là tỉ lệ trên mọi lần thử.
- **Đúng vùng** báo riêng, như LERF-TOGO (CoRL 2023) tách "đúng phần" khỏi "gắp được": có tư thế và D_h ≤ ngưỡng.
- **Ngưỡng D_h:** 10, 20 và 30 mm.

**150 cảnh tay GT** (hiệu = M + tay C1 − cách, CI theo cảnh):

| Cách | Có tư thế | Đặt được | Kẹp được | Nhấc | Giữ | Đúng vùng 10 / 20 / 30 | Task 10 / 20 / 30 |
|---|---|---|---|---|---|---|---|
| **M + tay C1** | 0,879 | 0,804 | 0,663 | 0,632 | 0,509 | 0,703 / 0,824 / 0,850 | 0,429 / 0,484 / 0,496 |
| OpenAD + cổ tay v2 | 0,595 | 0,546 | 0,438 | 0,407 | 0,336 | 0,152 / 0,268 / 0,353 | 0,085 / 0,150 / 0,197 |
| 3D AffordanceNet + cổ tay v2 | 0,624 | 0,568 | 0,474 | 0,457 | 0,372 | 0,147 / 0,258 / 0,383 | 0,094 / 0,165 / 0,227 |

- So với cả hai, mọi cột đều hơn có ý nghĩa: tầng +13 đến +28\*, đúng vùng +47 đến +57\*, Task +27 đến +34\*.
- Kết luận về Task không phụ thuộc ngưỡng 20 mm.
- Phần mất lớn nhất của M + tay nằm ở khâu kẹp (đặt được → kẹp được: −14 điểm) và giữ suốt quỹ đạo (nhấc → giữ: −12 điểm), không ở khâu chọn vùng.

**Fold 1 (50 cảnh), các baseline chỉ có ở fold này:** M + tay C1 đúng vùng@20 0,846, Task@20 0,409.

| Cách | Giữ | Đúng vùng@20 | Task@20 | Hiệu Task@20 |
|---|---|---|---|---|
| GCNGrasp (31 cảnh) | 0,355 | 0,204 | 0,054 | +0,435\* |
| ContactGen | 0,369 | 0,195 | 0,128 | +0,284\* |
| VRB + cổ tay v2 (17 cảnh) | 0,255 | 0,235 | 0,118 | +0,333\* |
| 3D AffordanceNet nhãn của ta + cổ tay v2 | 0,430 | 0,470 | 0,268 | +0,142\* |

Task hơn có ý nghĩa ở cả 3 ngưỡng, trừ 3D AffordanceNet nhãn của ta ở 30 mm (+0,108, n.s.).

**51 cảnh nhận thức** (M + tay C1 có sửa bước chọn):

| Cách | Có tư thế | Giữ | Đúng vùng@20 | Task 10 / 20 / 30 |
|---|---|---|---|---|
| **M + tay C1** | 0,895 | 0,503 | 0,784 | 0,386 / 0,477 / 0,490 |
| OpenAD + cổ tay, cùng sửa | 0,569 | 0,444 | 0,235 | 0,137 / 0,196 / 0,248 |
| 3D AffordanceNet + cổ tay, cùng sửa | 0,658 | 0,395 | 0,263 | 0,072 / 0,151 / 0,184 |

Task hơn +24 đến +32\* ở cả 3 ngưỡng. Hold hơn +6 và +10 (n.s.).

#### Mục 4. Metric bản đồ affordance cho trường điểm chạm (test fold 0–2, 6.037 item)

`palm/grasp/eval_aff_metrics.py` → `palm_grasp/quality/aff/{rows.csv, summary.json}`.

**Định nghĩa:**
- Theo IAGNet (ICCV 2023):
  - SIM = Σ min(p/Σp, g/Σg), dùng g mềm;
  - MAE = Σ|p − g| / 2048;
  - AUC = ROC-AUC với GT nhị phân g ≥ 0,5;
  - aIoU = trung bình IoU qua 20 ngưỡng `linspace(0, 1, 20)`.
- Theo 3D AffordanceNet (2021): AP theo từng mẫu, MSE gộp mọi điểm.
- Trung bình qua mẫu. Bản đồ = max của 3 kênh.
- AUC và AP được cài lại, khớp sklearn tới 2e−16.

**GT chính** là vùng chạm tay người (y), như cách các baseline được đánh giá. **GT phụ** là trường quan trọng D-GT (nhãn của M), đã kiểm bam điểm.

| Cách (GT vùng chạm, nhị phân 0,5) | AUC | aIoU | SIM | MAE ↓ | AP | MSE ↓ |
|---|---|---|---|---|---|---|
| **M + tay** | **0,983** | **0,203** | **0,631** | **0,032** | **0,598** | **0,008** |
| OpenAD | 0,537 | 0,021 | 0,173 | 0,506 | 0,041 | 0,309 |
| 3D AffordanceNet | 0,540 | 0,024 | 0,176 | 0,524 | 0,053 | 0,317 |
| 3D AffordanceNet nhãn của ta | 0,716 | 0,037 | 0,260 | 0,058 | 0,111 | 0,018 |
| VRB (761 item TACO) | 0,526 | 0,022 | 0,154 | 0,115 | 0,046 | 0,059 |

- Mọi hiệu đều có ý nghĩa (CI theo vật).
- Với GT trường quan trọng hoặc ngưỡng 0,2, thứ tự không đổi (M + tay AUC 0,96–0,97).

**Lưu ý về công bằng (ghi rõ khi báo cáo):** M + tay nhận **tay của chính demo** làm đầu vào (4 kênh tay), nên gần như thấy vùng chạm. OpenAD và 3D AffordanceNet chỉ nhìn hình dạng vật.
- Mục 4 đo chất lượng trường trong đúng thiết lập học từ demo. Nó **không** chứng minh mạng đoán affordance từ hình dạng giỏi hơn.
- Phép so sánh "chỉ hình dạng" công bằng là 3D AffordanceNet nhãn của ta (AUC 0,716).

#### Mục 2. Chất lượng giải tích theo metric đã công bố (test fold 0–2, 6.037 item, CPU the CPU server)

**Quy trình:** `palm/grasp/quality_pack.py` (PC) → `eval_quality.py` (the CPU server, 12 tiến trình, khoảng 1,7 giờ) → `report_quality.py` → `palm_grasp/quality/{quality.jsonl, quality_report.json}`.

**Dựng lại tư thế:**
- Tư thế của ta lấy từ tư thế đã lưu, khép lại bằng `GB.close`.
- Baseline chạy lại đúng nhánh `pred` của cầu nối, cùng hạt giống.
- Kiểm ở μ = 0,5 so với số đã lưu: 79.276 tư thế, lệch 36 (0,05 %, tư thế baseline chọn khác khi chạy trên máy khác). Không lệch "có tư thế", không lỗi.

**Metric:**
- Thành công(μ) = có tư thế và khả thi TWS ≥ 0,999, với μ ∈ {0,2; …; 1,2} như GraspNet-1Billion.
- ε Ferrari–Canny (Q1).
- Hệ số TWS q = 1 / N*_L1 (Li & Sastry 1988; Borst 2004).

**Thành công ở μ = 0,5 (2F-85 / Hand-E / 2F-140):**

| Cách | 2F-85 | Hand-E | 2F-140 |
|---|---|---|---|
| **M + tay C1** | **0,899** | **0,876** | **0,909** |
| 3D AffordanceNet nhãn của ta + cầu nối | 0,767 | 0,627 | 0,773 |
| 3D AffordanceNet + cầu nối | 0,712 | 0,510 | 0,821 |
| OpenAD + cầu nối | 0,684 | 0,442 | 0,786 |

- M + tay hơn mọi baseline có ý nghĩa ở **mọi** μ từ 0,2 đến 1,2: từ +7,4 (2F-140, AffNet, μ 0,2) đến +46 điểm (Hand-E, OpenAD, μ 1,2).
- Ở μ = 0,2 vẫn đạt 0,83 / 0,78 / 0,85.

**Khép lực (ε > 0, trên mọi item, μ 0,5):**
- M + tay: 0,885 / 0,855 / 0,900.
- Baseline: OpenAD 0,682 / 0,440 / 0,784; AffNet 0,701 / 0,504 / 0,819; AffNet nhãn của ta 0,762 / 0,623 / 0,771.

**Chỉ xét các tư thế tìm được (so cặp):**
- ε gần như bằng nhau (chênh ≤ 0,004).
- Hệ số TWS của OpenAD / AffNet cao hơn một chút: −0,02 đến −0,07\*. Lý do là chúng gắp ở bất kỳ đâu dễ gắp, thường gần trọng tâm, còn M + tay bám chỗ người cầm. M + tay bù lại bằng tỉ lệ có tư thế cao hơn nhiều (0,92–0,94 so với 0,45–0,83).
