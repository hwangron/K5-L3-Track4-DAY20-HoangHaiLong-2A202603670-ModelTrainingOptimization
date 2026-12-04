# Hoàng Hải Long (2A202603670) · Lab N20: Tối ưu huấn luyện YOLO26n trên construction-ppe

## 1. Bài toán và dữ liệu

- **Model:** `yolo26n.pt` (Ultralytics 8.4.226), fine-tune để phát hiện đồ bảo hộ lao động trên công trường.
- **Dữ liệu:** `construction-ppe` của Ultralytics (1.000 ảnh công trường, 12 lớp, license **CC BY 4.0**), tải bằng `tools/prepare_data.py --source construction-ppe`, chia lại **600 train / 200 val / 200 test**. 12 lớp: helmet, gloves, vest, boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots, forklift, no_vest. Mọi run dùng đúng một lần chia: `data_splits_sha256` của train/val trong `run.json` giống hệt nhau ở cả 9 run (train `b460e039...`, val `ed3bc8c6...`); test có sha `2982a75f...` (`runs/ep60_s1/eval_test.json`).
- **Chia để không rò rỉ:** script không để một ảnh nằm ở hai split. Dataset không có mã video/buổi chụp trong tên file nên tôi **không** dùng `--group`; mỗi ảnh là một nhóm. Nếu có ảnh gần trùng cùng buổi chụp thì vẫn có nguy cơ rò rỉ nhẹ, không kiểm được (xem mục 8).
- **Metric chính:** `map50_95` (val). **Metric phụ:** `recall`. Ngoài ra ghi `map50` và `precision`.
- **Người dùng và lỗi đắt:** người giám sát an toàn công trường dùng model để cảnh báo thiếu đồ bảo hộ (các lớp `no_*`). Bỏ sót một người thiếu mũ/găng đắt hơn báo nhầm (báo nhầm nhiều khả năng chỉ tốn một lần kiểm tra lại), nên recall là metric phụ quan trọng. Đây là nhận định của tôi, không phải số đo.

## 2. Baseline

- Cấu hình chung mọi run: `yolo26n.pt`, `epochs=30`, `imgsz=640`, `batch=16`, `optimizer=AdamW`, `lr0=0.002`, `lrf=0.01` (linear), warmup 3 epoch, `weight_decay=0.0005`, `close_mosaic=10` (đọc từ `runs/base_s0/args.yaml`). Thiết bị: Kaggle **Tesla T4**, Python 3.13.16, torch 2.11.0+cu130 (`runs/base_s0/run.json`).
- **LR thật** (cột `lr/pg0` trong `runs/base_s0/results.csv`; repo không có `training.log` nên không có dòng `optimizer:` của thư viện): epoch 1 = 6.49e-4 (warmup), đỉnh 1.85e-3, giảm tuyến tính về **8.6e-5** ở epoch 30. `lr0=0.002` là LR danh nghĩa; LR thực đỉnh thấp hơn một chút vì warmup.
- Kết quả baseline trên val (`eval_val.json`, đánh giá lại trên `best.pt`):

| Run | map50_95 | map50 | precision | recall | Phút (T4) |
|---|---:|---:|---:|---:|---:|
| base_s0 | 0.5175 | 0.7321 | 0.8516 | 0.6754 | 4.46 |
| base_s1 | 0.5146 | 0.7381 | 0.8614 | 0.6825 | 4.73 |
| base_s2 | 0.5203 | 0.7389 | 0.8388 | 0.6915 | 4.54 |

Chênh giữa 3 seed baseline: map50_95 khoảng 0.006, recall khoảng 0.016. Đây là thang nhiễu cần so với mọi cải thiện nhỏ.

- Lệnh chạy lại: xem mục 9 (`python tools/train.py --name base_s0 ...`).

## 3. Chẩn đoán

Dùng `base_s0` (seed 0), chỉ dùng val.

![Đường cong huấn luyện base_s0](runs/base_s0/n20_curves.png)

- **Chưa hội tụ nhẹ, không overfit.** Val loss giảm đơn điệu, thấp nhất ở epoch 30 (val box 1.805 ở ep1 xuống 1.117 ở ep30; val cls 4.413 xuống 0.715). Ở ep30 val box (1.117) còn thấp hơn train box (1.165), chênh cls val-train chỉ 0.034. mAP50-95 tốt nhất ở epoch 30 (cả 3 seed baseline đều tốt nhất ở epoch cuối): ep10 0.4487, ep20 0.5032, ep25 0.5076, ep30 0.5168 (số từ `results.csv`, khác 0.5175 của `eval_val.json` do đánh giá lại). Một phần mức tăng cuối là do LR về 8.6e-5 làm phẳng đường cong, nên phải chạy thật 60 epoch mới biết còn bao nhiêu dư địa.
- **LR không quá cao:** loss giảm đều, không phân kỳ, chỉ vài nhịp nhỏ khi tắt mosaic (epoch 21). **Pipeline không hỏng:** precision 0.85, recall 0.675, ảnh dự đoán khớp nhãn ở nhiều lớp.
- **Lỗi chính là bỏ sót vật nhỏ và lớp hiếm `no_*`, không phải nhầm lớp.** AP50 theo lớp đọc từ legend `runs/base_s0/BoxPR_curve.png` (ảnh này git không theo dõi nên không nộp): Person 0.967, goggles 0.958, vest 0.892, forklift 0.875, helmet 0.837, gloves 0.790, boots 0.779, no_vest 0.688, no_boots 0.656, no_helmet 0.602, no_gloves 0.573, **no_goggle 0.166**. Cả 5 lớp `no_*` đứng cuối, trong khi 7 lớp "có đồ" đều từ 0.779 trở lên. Ma trận nhầm lẫn chuẩn hoá: `no_goggle` thật bị bỏ sót thành nền 0.60, `no_gloves` 0.32, `no_helmet` 0.22 (đọc từ ảnh, gần đúng). Số instance train (đọc từ `runs/base_s0/labels.jpg`, ảnh này cũng không nộp vì bị `.gitignore`): `no_goggle` chỉ 202, `no_vest` 343, trong khi `boots` 1471.

![Ma trận nhầm lẫn chuẩn hoá, base_s0, val](figures/diag_base_s0_confusion_normalized.png)

Hai ảnh val batch 2 của `base_s0` (nhãn thật rồi dự đoán), cùng một lô:

![Nhãn thật](figures/diag_base_s0_val_batch2_labels.jpg)
![Dự đoán](figures/diag_base_s0_val_batch2_pred.jpg)

Trong ảnh: (a) `no_goggle` có nhãn trên mặt người nhưng model không đoán (batch 2, hàng 1 cột 2, hàng 4 cột 2 và 4); (b) cảnh xa/trên cao có người rất nhỏ, model đoán Person/helmet/vest với độ tin cậy 0.3 đến 0.4 hoặc bỏ sót `no_gloves`, `no_boots`; (c) găng, ủng, mặt nhỏ sát nhau bị chồng box; (d) người bị xe nâng/kệ che một phần thì `no_vest`/`no_helmet` bị sót. Phân bố kích thước box dồn về w, h < 0.1 ảnh, tức đa số là vật nhỏ. Giới hạn: chỉ xem 3 batch preview (48 ảnh) và chưa có bảng mAP50-95 theo lớp (`eval_val.json` không lưu).

**Giả thuyết kiểm được:**
- **H1, chưa hội tụ (budget 30 epoch ngắn).** Kiểm bằng `wsd` (LR phẳng rồi decay cuối) và `ep60`. Dự đoán: ep60 hơn base ít nhất +0.005 trên val, đúng chiều ở các seed; sai nếu chênh dưới +0.005.
- **H2, lpft giúp lớp hiếm.** Căn head trước (backbone đóng băng) rồi mới fine-tune toàn bộ có thể giúp các lớp `no_*` ít mẫu. Sai nếu `lpft` chạy đủ vẫn thua base. Quan sát trước: giai đoạn 1 (10 epoch) đạt mAP 0.4601 ở epoch 10, cao hơn base 0.4487 ở epoch 10.
- **H3, ánh sáng/màu (hsv).** Giả thuyết yếu nhất vì lỗi nằm ở vật nhỏ/lớp hiếm chứ không riêng ánh sáng. Sai nếu map50_95 chênh ~0 hoặc recall giảm.

Sau chẩn đoán, `hsv` (H3) được **thay bằng `ep60`** (kiểm H1 trực tiếp). Ba kỹ thuật chính: `wsd`, `lpft`, `ep60`. `hsv_s0` vẫn đã chạy, giữ log và ghi ở mục 4 như kỹ thuật thử và không giúp.

## 4. Thí nghiệm

Metric chính: `map50_95` (val), metric phụ: `recall` (val). Số lấy từ `runs/<run>/eval_val.json` (đánh giá `best.pt`), phút từ `runs/<run>/run.json`. Mỗi kỹ thuật đổi một yếu tố so với `base` cùng seed.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | map50_95 (val) | recall (val) | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | — | — | 0.5175 | 0.6754 | 4.46 | Baseline seed 0. |
| base_s1 | — (seed 1) | — | 0.5146 | 0.6825 | 4.73 | Baseline seed 1. |
| base_s2 | — (seed 2) | — | 0.5203 | 0.6915 | 4.54 | Baseline seed 2. |
| wsd_s0 | `--schedule wsd --decay 0.2` (LR phẳng 0.002 tới ~epoch 24, decay 6 epoch cuối) | H1: LR phẳng rồi decay mạnh giúp khi chưa hội tụ | 0.5171 | 0.6719 | 4.48 | Không giúp ở 30 epoch (-0.0004 map50_95, -0.0035 recall, trong nhiễu). Chậm hơn base trước decay (ep20 0.4862 vs 0.5032) rồi chỉ bắt kịp ở cuối. H1 chưa kiểm chứng được ở 30 epoch. 1 seed. |
| lpft_s0 | `--lpft 10 --freeze-layers 10` (10 epoch freeze backbone, rồi 20 epoch full với LR 0.1x = 2e-4) | H2: căn head trước giúp lớp hiếm | 0.4914 | 0.6309 | ~4.41 | **Thất bại**: -0.0261 map50_95, -0.0445 recall. Giai đoạn 1 nhanh hơn base (0.4601 vs 0.4487 ở ep10) nhưng giai đoạn 2 với LR 2e-4 gần như phẳng (+0.0053 từ epoch tổng 20 đến 30, tức 0.4861 lên 0.4913 trong `runs/lpft_s0/results.csv`; train cls 0.842 vs base 0.681): underfit. Nguyên nhân khả dĩ là LR giai đoạn 2 quá thấp/ngắn; **chưa kiểm** nên chưa kết luận lpft vô dụng. 1 seed. |
| hsv_s0 | `hsv_v=0.6 hsv_s=0.9` (mặc định 0.4 / 0.7) | H3: ánh sáng/màu | 0.5181 | 0.6674 | 4.47 | **Không giúp**: +0.0006 map50_95 (nhiễu), recall -0.0080. Khớp chẩn đoán: lỗi chính là vật nhỏ/lớp hiếm, không phải ánh sáng. Đã thay bằng ep60. 1 seed. |
| ep60_s0 | `epochs=60` (LR linear kéo dài 60 epoch) | H1: chưa hội tụ nên thêm epoch có lợi | 0.5361 | 0.6982 | 8.55 | +0.0186 map50_95, +0.0227 recall so với base_s0. Chi phí 1.92x. Ở epoch 30 ep60_s0 chỉ đạt 0.5040, thấp hơn base 0.5168 (LR còn cao ~1.04e-3). |
| ep60_s1 | `epochs=60` (seed 1) | như trên | 0.5342 | 0.6970 | 8.61 | +0.0196 map50_95, +0.0145 recall so với base_s1. Run chốt (mục 6, 7). |
| ep60_s2 | `epochs=60` (seed 2) | như trên | 0.5302 | 0.6968 | 8.61 | +0.0100 map50_95, +0.0054 recall so với base_s2. |

Ghi chú:
- `runs/lpft_s0_stage1/` chứa 10 epoch giai đoạn 1 (đúng thiết kế `tools/train.py`); `runs/lpft_s0/results.csv` chỉ có 20 epoch giai đoạn 2. Phút 4.41 là số trong `run.json`; tôi chưa kiểm được nó đã cộng cả hai giai đoạn hay chưa (cột `time` của `results.csv`: 74.4 s + 164.0 s = 238.4 s), nên ghi "~".
- `runs/smoke/` (coco8, 3 epoch, 0.57 phút) chỉ thử pipeline, không đưa vào bảng.
- **Chi phí:** tổng 9 run trong bảng = **52.86 phút** GPU T4 (Đợt A 17.82, ep60_s0 8.55, Đợt B 26.49), chưa tính chuẩn bị dữ liệu, đánh giá, hiệu chỉnh ngưỡng, test. `ep60` trung bình 8.59 phút so với base 4.58 phút, khoảng **1.9x**.
- Chỉ `ep60` có 3 seed. `wsd`, `lpft`, `hsv` chỉ có seed 0 nên chỉ là bằng chứng 1 seed.

![So sánh val của base và ep60 theo 3 seed](runs/val_bars.png)

## 5. So sánh công bằng

Ghép cặp 3 seed (0, 1, 2) giữa `base` và `ep60`, trên val, bằng `python tools/compare.py` (lưu ở `runs/compare_base_vs_ep60_val_map50_95.json` và `runs/compare_base_vs_ep60_val_recall.json`):

```
metric: map50_95 (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.5175  B 0.5361  B-A +0.0186
  seed 1:  A 0.5146  B 0.5342  B-A +0.0196
  seed 2:  A 0.5203  B 0.5302  B-A +0.0100
mean B-A +0.0161   [min, max] of 3 paired differences [+0.0100, +0.0196] (too few seeds for a CI)   sign-flip p = 0.250 (smallest possible with n=3: 0.250)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)
```

```
metric: recall (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.6754  B 0.6982  B-A +0.0227
  seed 1:  A 0.6825  B 0.6970  B-A +0.0145
  seed 2:  A 0.6915  B 0.6968  B-A +0.0054
mean B-A +0.0142   [min, max] of 3 paired differences [+0.0054, +0.0227] (too few seeds for a CI)   sign-flip p = 0.250 (smallest possible with n=3: 0.250)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)
```

Baseline: base
Cấu hình chốt: ep60

**Đọc kết quả:**
- **map50_95:** `ep60` hơn `base` ở **3/3 cặp** (+0.0186, +0.0196, +0.0100), trung bình +0.0161, khoảng min-max [+0.0100, +0.0196] **không cắt 0**. **recall:** cũng 3/3 cặp dương (+0.0227, +0.0145, +0.0054), trung bình +0.0142, min-max [+0.0054, +0.0227], không cắt 0. Vậy recall không bị đánh đổi lấy map50_95. Hiệu recall ở seed 2 chỉ +0.0054, nhỏ hơn chênh giữa các seed baseline (~0.016), có thể nằm trong nhiễu.
- **Tin đến đâu:** hướng nhất quán trên 3/3 seed, nhưng với n=3 p lật dấu nhỏ nhất có thể là 0.25 nên **chưa đủ bằng chứng để khẳng định chắc chắn**. Đây là "chưa đủ bằng chứng", không phải "hai cấu hình bằng nhau". Với 3 cặp chỉ có khoảng min-max, không có CI bootstrap (cần từ 5 cặp). Tôi tin ep60 cho cỡ +0.01 đến +0.02 map50_95 ở cấu hình này, và cần thêm seed để khẳng định.
- **Không cùng ngân sách:** `ep60` dùng ~1.9x phút GPU (8.59 vs 4.58). Ở epoch 30, ba run ep60 chỉ đạt 0.5040, 0.5057, 0.5032 (`results.csv`), thấp hơn base ở epoch 30 (0.5168, 0.5134, 0.5190) vì LR còn cao, chưa decay. Lợi ích đến từ train lâu hơn kèm decay dài hơn, không phải một thủ thuật miễn phí. Phép so sánh không tách được "kỹ thuật" khỏi "thêm tính toán" (cần run đối chứng cùng ngân sách, ngoài phạm vi vì phải đổi 2 yếu tố).
- **Có đáng không:** +0.016 map50_95 (~3% tương đối) với 1.9x chi phí; lớp `no_goggle` AP50 vẫn chỉ ~0.17, nên mức cải thiện này không giải quyết lỗi chính ở mục 3.
- **wsd, lpft, hsv** không vào so sánh ghép cặp (chỉ seed 0), nên không có kết luận thắng/thua chắc chắn.

## 6. Ngưỡng

- **Quy tắc:** chọn ngưỡng confidence cho **F1 cao nhất trên val** (`python tools/calibrate.py runs/ep60_s1 --rule f1`, mặc định của đề), vì chưa có mục tiêu recall cụ thể. Chỉ dùng val, không đụng test.
- **Run chốt `ep60_s1`:** chọn trong `ep60_s1`, `ep60_s2` theo map50_95 val cao hơn: 0.53424 (s1) so với 0.53025 (s2) (`runs/ep60_s1/eval_val.json`, `runs/ep60_s2/eval_val.json`; quy tắc này được viết sẵn trong notebook trước khi đo test). `ep60_s0` (val 0.5361, cao hơn) không nằm trong tập chọn vì không có trọng số `.pt` trên Kaggle; run chốt chỉ được chọn trong 2 seed.
- **Kết quả** (`runs/ep60_s1/threshold.json`):

| | conf | precision | recall |
|---|---:|---:|---:|
| Ngưỡng chọn (F1, val) | **0.4404** | 0.9125 | 0.6886 |
| Mặc định thư viện | 0.2503 | 0.8211 | 0.7299 |

![Đường cong theo ngưỡng, ep60_s1, val](runs/ep60_s1/threshold.png)

- So với mặc định 0.25, ngưỡng F1 tăng precision +0.091 và **giảm recall 0.041** (0.7299 xuống 0.6886): ít báo nhầm hơn nhưng bỏ sót nhiều hơn.
- **Khuyến nghị cho người dùng ở mục 1:** nếu ưu tiên giảm cảnh báo giả thì dùng 0.44. Nếu bỏ sót đắt hơn (như mục 1) thì F1 chưa tối ưu; nên chọn ngưỡng thấp hơn (gần 0.25) hoặc chạy `calibrate.py --rule recall --target <mục tiêu>` trên val. Tôi chưa chạy quy tắc recall nên không có số cho trường hợp đó.

## 7. Test (một lần)

- Model chốt `ep60_s1`, ngưỡng chốt 0.4404 (chọn trên val). **Số lượt đo test: 1 lần** (`runs/TEST_LOG.txt` có đúng 1 dòng: `2026-12-04 10:00:48  ep60_s1  threshold=0.4404`). Chỉ có một `eval_test.json` trong `runs/` (`runs/ep60_s1/eval_test.json`, `run`: `ep60_s1`, `threshold`: 0.4404). Không đo base hay seed khác trên test.
- Kết quả (200 ảnh, 12 lớp):

| | map50_95 | map50 | precision | recall |
|---|---:|---:|---:|---:|
| Val (`eval_val.json`, không ngưỡng) | 0.5342 | 0.7635 | 0.8912 | 0.6970 |
| Val tại ngưỡng 0.4404 (`threshold.json`) | — | — | 0.9125 | 0.6886 |
| **Test (1 lần, ngưỡng 0.4404)** | **0.5434** | **0.7620** | **0.9057** | **0.6892** |

- Test **không thấp hơn val**: map50_95 cao hơn 0.0092; precision và recall tại ngưỡng gần trùng val (0.9057 vs 0.9125, 0.6892 vs 0.6886). Chênh nhỏ, nhiều khả năng do 200 ảnh test khác 200 ảnh val và chỉ một phép đo; không suy luận thêm. Hai cột map của val và test không hoàn toàn cùng điều kiện (val không ngưỡng, test ở conf 0.4404). Test không được dùng để chọn bất cứ thứ gì.

## 8. Hạn chế và bước tiếp

- **Ít seed:** chỉ 3 seed cho cặp base vs ep60 (p lật dấu tối thiểu 0.25, không có CI). `wsd`, `lpft`, `hsv` chỉ 1 seed, nên "không giúp" của wsd/hsv và "thua" của lpft chỉ là bằng chứng 1 seed.
- **Run chốt chỉ chọn trong 2 seed** (`ep60_s1`, `ep60_s2`) do `ep60_s0` không có trọng số trên Kaggle. Hai ứng viên chênh val chỉ 0.004, nên chọn s1 gần như tuỳ ý; số test của s1 không đại diện chặt cho cả cấu hình.
- **lpft:** giai đoạn 2 dùng LR 0.1x (2e-4) nên có thể underfit; "lpft thất bại" chỉ đúng với cấu hình này, chưa thử LR giai đoạn 2 cao hơn.
- **So sánh khác ngân sách:** ep60 tốn ~1.9x GPU và ở epoch 30 thấp hơn base; chưa có run đối chứng cùng ngân sách.
- **Dữ liệu:** một nguồn, chỉ 600 ảnh train; val/test 200 ảnh nên lớp hiếm `no_*` rất ít mẫu và nhiễu cao; val đã dùng để chọn kỹ thuật, ngưỡng, run chốt nên số val hơi lạc quan. Chia theo ảnh, không theo nguồn/video, có thể rò rỉ nhẹ. Chưa có bảng mAP50-95 theo lớp (chỉ đọc AP50 từ PR curve).
- **Lỗi chính chưa giải quyết:** `no_goggle` (AP50 ~0.17) và các lớp `no_*` khác; các kỹ thuật trên không nhắm trực tiếp vào lỗi này.
- **Nếu có thêm 20 giờ GPU:** (1) chạy `wsd`, `lpft` đủ 3 đến 5 seed để ghép cặp, (2) thử lpft với LR giai đoạn 2 cao hơn, (3) thêm seed cho base vs ep60 để có CI, (4) run đối chứng cùng ngân sách. **Nếu có thêm 500 ảnh có nhãn:** ưu tiên ảnh `no_goggle`, `no_gloves`, `no_helmet` (vật nhỏ, cảnh xa), vì đây là điểm yếu lớn nhất.

## 9. Cách chạy lại

Thiết bị và phiên bản (đọc từ `runs/*/run.json`): Kaggle, 1x **Tesla T4**, Python 3.13.16, torch 2.11.0+cu130, ultralytics 8.4.226 (`requirements.txt` ghim `ultralytics==8.4.226`). Phân tích local (compare/plots) chạy trên Windows, Python 3.14. Kaggle cần Internet = On. Các lệnh dưới là lời gọi `tools/*.py` có sẵn trong repo; huấn luyện thực tế đã chạy qua notebook Kaggle gọi chính các lệnh này (notebook chỉ là lớp bọc, không nằm trong fork).

```bash
git clone <URL-fork-này> repo && cd repo
pip install -r requirements.txt            # ultralytics==8.4.226; giữ torch có sẵn của Kaggle
python tools/prepare_data.py --source construction-ppe     # chia 600/200/200

COMMON="data=data/construction-ppe/data.yaml model=yolo26n.pt imgsz=640 batch=16 optimizer=AdamW lr0=0.002 device=0 workers=4"

# base và ep60, 3 seed (ep60 chỉ đổi epochs)
for s in 0 1 2; do
  python tools/train.py --name base_s$s $COMMON epochs=30 seed=$s
  python tools/evaluate.py runs/base_s$s --data data/construction-ppe/data.yaml --preview
  python tools/train.py --name ep60_s$s $COMMON epochs=60 seed=$s
  python tools/evaluate.py runs/ep60_s$s --data data/construction-ppe/data.yaml --preview
done

# Kỹ thuật khác (seed 0)
python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 $COMMON epochs=30 seed=0
python tools/train.py --name lpft_s0 --lpft 10 --freeze-layers 10 $COMMON epochs=30 seed=0
python tools/train.py --name hsv_s0 $COMMON epochs=30 seed=0 hsv_v=0.6 hsv_s=0.9
for r in wsd_s0 lpft_s0 hsv_s0; do python tools/evaluate.py runs/$r --data data/construction-ppe/data.yaml; done

# So sánh ghép cặp (đọc eval_val.json) và biểu đồ
python tools/compare.py --a "runs/base_s*" --b "runs/ep60_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/ep60_s*" --metric recall
python tools/plots.py runs/base_s0 runs/base_s1 runs/base_s2 runs/ep60_s0 runs/ep60_s1 runs/ep60_s2 --bars --out runs/val_bars.png
python tools/plots.py runs/base_s0                          # n20_curves.png

# Ngưỡng trên val, rồi test đúng 1 lần cho run chốt (ep60_s1 chọn theo val trong ep60_s1/ep60_s2)
python tools/calibrate.py runs/ep60_s1 --rule f1
python tools/evaluate.py runs/ep60_s1 --data data/construction-ppe/data.yaml --split test --final --reuse

python verify.py
```

Kết quả có thể lệch nhẹ giữa các lần chạy vì GPU không hoàn toàn tất định (cùng seed vẫn có thể chênh vài phần nghìn). Phút GPU phụ thuộc loại GPU và tải của Kaggle.
