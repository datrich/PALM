### Ghi chú hot3d (DD gốc / DD + PALM gốc, chạy 14–15/12/2026)

5 task người dùng chọn, demo quay lại bằng 4 D435 rig PALM 30 Hz (`~/hot3d_ws_sim/scripts/09b_render_rig4.py`, chép từ
06b của hocap: tay = lưới MANO HOT3D, ẩn ở khung không có tay). Chỉ số cầm nắm (chấm kiểu PALM, 4 task chấm được; di chuột
không có pha mang nên không chấm): **DD kẹp 0/12; DD + PALM kẹp, nhấc và Hold 3/12 (chỉ cốc trắng), Task 0/12
(D_h 64 mm: giữ cốc ở sai chỗ người cầm).**

- **Đĩa tre (`hot3d_P0001_9c030609_t05_cam_dia_2`)**: chạy bù 15/12 (cài lại `typing_extensions` vào env `manimo-latest`).
  HaMeR yếu ở task này: keypoint 3D hợp lệ 63 % khung, cổ tay lệch GT 28 mm; lịch gripper DD khép 100 % bước. DD khép ở
  bước 5 vào khoảng trống (khép hết hành trình), TCP cách chỗ tay người cầm đĩa 32–33 cm. PALM `found = 0`
  (`khong_tu_the`; `target_id` chọn đúng đĩa ở khung đầu nhưng mask SAM 2 mất khi lan theo video).
- **Rò rỉ dữ liệu PALM:** mô hình M cố định fold 0 (`mh_A3f_l2r10_f0_s0`). Theo `splits_1tay.json` của PALM, chỉ cốc trắng
  (`mug_white`, fold 0) là vật PALM chưa thấy; bình hoa (`vase`, fold 3), bình nước (`flask`, fold 3), đĩa tre (fold 1),
  chuột (fold 3) có trong tập huấn luyện của mô hình này.
- PALM không ra tư thế ở 3/4 task có kết quả: bình hoa, đổ nước (`target_id` chọn NHẦM vật: không phát hiện tay chạm, chỉ
  chọn theo tên), di chuột (`khong_pha_mang`: chuột chỉ trượt trên bàn, nhấc 2 cm; task có 3 lần cầm, người dùng chỉ định chạy).
- Cốc trắng: PALM kẹp, nhấc (49 cm) và giữ cốc suốt pha mang 3/3 (trượt 3,9 mm), nhưng chỗ kẹp cách vùng tay người chạm
  D_h = 64 mm (sai vùng) nên Task 0/3; pose vật nhận thức lệch GT trung vị 17,5 mm / 141° (cốc gần đối xứng trục).
- Vật trong demo HOT3D được nhấc cao (21–62 cm) và dời xa (tới ~1 m): rig PALM nâng dz 0–0,4 m vẫn chỉ thấy đủ tay + vật ở
  46–73 % (khung, camera) với 4/5 task (chuột 100 %). DD: cả 4 task khép hụt ở bước 5, TCP cách vùng tay người chạm 5–39 cm, không lần nào kẹp được.
