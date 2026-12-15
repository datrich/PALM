### Ghi chú hocap (DD gốc / DD + PALM gốc, chạy 14–15/12/2026)

Cả 37 task HO-Cap (mỗi task một lần cầm rồi đặt lại), demo quay lại bằng 4 D435 rig PALM 30 Hz
(`~/hocap_ws_sim/scripts/06b_render_rig4.py`). Mỗi task 3 lần × 2 cách. Code giữ nguyên như bản 14/12 (có sửa chiều trục
kẹp, chưa sửa chỗ trả lại DD). Chỉ số cầm nắm (chấm kiểu PALM, 37 task): **DD kẹp 0/111;
DD + PALM kẹp 47/111, nhấc 34/111, Hold 21/111 (0000, 0002, 0004, 0005, 0008, 0025, 0048; D_h trung vị 1,8 mm), Task
21/111**. 13 lần PALM nhấc mà không đạt Hold: vật trượt 45–51 mm / 42–52° so với thân gripper (0001, 0040) hoặc chỉ lên
1–3 cm rồi rơi (0003, 0011, 0037).

Ngoài ra **26/37 task `init_unreachable`** (robot không tới được `eef_pose[0]`; vẫn chấm theo vật lý): phần lớn vì
điểm kẹp DD ở khung đầu chỉ cao 0–1,4 cm trên mặt bàn với trục tiếp cận gần nằm ngang (tay demo đặt trên bàn, `save_eef_gripper` đặt điểm điều khiển cổ tay − 6,2 cm) → thân 2F-85 chạm bàn; vài task (0012, 0026, 0028,
0029, 0037, 0049) điểm kẹp cao 4–11 cm nhưng lệch tầm với / hướng.

`palm.reach_err_cm` trong `metrics.json` (phần lớn 1–3 cm) đo TRƯỚC bước tiếp cận cuối: 1 bước tiếp cận (8 cm / 6 bước
≈ 1,3 cm) + trễ bám ~0,9 cm. Khi khép xong, TCP lệch T_g 0–0,3 cm ở phần lớn task (cột "TCP lệch T_g khi
khép xong" của `results/hocap/summary.md`).
