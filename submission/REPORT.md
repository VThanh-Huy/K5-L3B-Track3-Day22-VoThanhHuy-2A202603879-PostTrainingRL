# Báo cáo Day 22 — GRPO và DAPO trên bài toán số học có verifier

| Mục | Nội dung | Nguồn |
|---|---|---|
| 1 · Môi trường | Kaggle, GPU NVIDIA Tesla T4, FP16, Python 3.13 (Kaggle) / 3.12.16 (local), TRL 1.19.0, PyTorch 2.11.0+cu130 | `results/preflight.json`, commit `050e54b`, `436ac35`, `e2ee947` |
| 2 · Dữ liệu và calibration | 240 ID train, 160 dev, 200 held-out; dự đoán zero-std: GRPO 0,4227, DAPO 0,0277 | `results/calibration.json`, `results/data/manifest.json` |
| 3 · Trace và metric train | 4 trace (2 mỗi profile); so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | `results/trace.json`, `results/own/*_log.jsonl` |
| 4 · Dev, held-out và quyết định | Threshold đã khóa; bảng base / GRPO / DAPO; CI 95%; quyết định `ACCEPT_DAPO`; một lỗi theo ID; giới hạn | `results/dev.json`, `results/metrics.json`, `results/protocol.json` |
| 5 · Reward hacking | FPR, score inflation, exploit mới, cách vá (mô tả, không sửa `rlvr/verifiers.py`), kiểm tra câu trả lời hợp lệ | `results/hacking.json`, `student_tests/test_reward_regression.py` |
| 6 · Bonus | S1–S4: không làm | `submission/stretch/` (chỉ có `.gitkeep`) |

---

## 1. Môi trường

| Hạng mục | Giá trị |
|---|---|
| Commit training | `050e54b` (CP5: reward hacking và regression tests) |
| Commit lock protocol | `436ac35` (CP4: lock protocol) |
| Commit evaluate held-out | `e2ee947` (CP4: evaluate heldout) |
| GPU | NVIDIA Tesla T4 |
| Nền tảng | Kaggle |
| Precision | FP16 |
| Python local | 3.12.16 |
| Python Kaggle | 3.13 |
| TRL | 1.19.0 |
| PyTorch GPU | 2.11.0+cu130 |
| Unit test (toàn bộ `pytest`) | 85 passed, 2 skipped |

---

## 2. Dữ liệu và calibration

| Family | Train GRPO | Train DAPO | Dev | Held-out |
|---|---:|---:|---:|---:|
| pack_damage | 65 | 60 | 40 | 0 |
| restock | 60 | 60 | 40 | 0 |
| shortfall | 59 | 60 | 40 | 0 |
| three_batches | 56 | 60 | 40 | 0 |
| two_channels | 0 | 0 | 0 | 100 |
| two_sites | 0 | 0 | 0 | 100 |
| **Tổng** | **240** | **240** | **160** | **200** |

Với seed = 22 và G = 8, dự đoán tỷ lệ nhóm zero-std (`results/calibration.json`):

- GRPO: 0,4227 (42,27%)
- DAPO: 0,0277 (2,77%)

Dự đoán này dựa trên pass rate của base model. Các nhóm có toàn bộ completion đúng (hoặc toàn sai) có advantage bằng 0 và không đóng góp gradient.

---

## 3. Trace và training metrics

### Trace thực tế

Mỗi profile có 2 nhóm được chấm lại từ rollout thật, tại rollout step 9 hoặc 11.

| Profile | ID | Step | Reward trong nhóm | Advantage |
|---|---|---:|---|---|
| GRPO | pack_damage-0116 | 9 | 7 × 1,1; 1 × 0 | +0,35346 (đúng), −2,47424 (sai) |
| GRPO | shortfall-0112 | 11 | 8 × 1,1 | 0 (zero-std) |
| DAPO | restock-0200 | 9 | 4 × 1,1; 4 × 0,1 | +0,93524 (đúng), −0,93524 (sai) |
| DAPO | restock-0205 | 9 | 8 × 1,1 | 0 (zero-std) |

Nhận xét: nhóm có tín hiệu (pack_damage-0116, restock-0200) cho advantage khác 0 có dấu đối nhau giữa completion đúng và sai. Nhóm zero-std (shortfall-0112, restock-0205) cho advantage bằng 0 và không tạo gradient.

Nguồn: `results/trace.json`.

### Bốn metric train (trung bình trên 60 dòng log mỗi profile)

| Metric | GRPO | DAPO |
|---|---:|---:|
| `frac_reward_zero_std` | 0,658333 | 0,675926 |
| `completions/clipped_ratio` | 0,002083 | 0,000000 |
| `entropy` | 0,093103 | 0,097167 |
| `clip_ratio/region_mean` | 0,002078 | 0,002203 |

Nguồn: `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`.

### Đối chiếu `frac_reward_zero_std` với dự đoán

| Profile | Dự đoán (calibration) | Đo được (trung bình log) |
|---|---:|---:|
| GRPO | 0,4227 | 0,6583 |
| DAPO | 0,0277 | 0,6759 |

- **GRPO:** giá trị đo được cao hơn dự đoán. Theo block 10 dòng, tỷ lệ zero-std tăng từ khoảng 0,20 (10 dòng đầu) lên khoảng 0,90 (block 30–39) khi correctness tăng từ 0,63 lên 0,99. Dự đoán dùng pass rate của base model, còn log ghi lại trạng thái policy đang thay đổi. Đây là giải thích giả thuyết, chưa kiểm chứng riêng.
- **DAPO:** giá trị đo được cao hơn rất nhiều so với dự đoán 0,0277. Dynamic Sampling giữ nhóm có tín hiệu, nên ở các bước đầu tỷ lệ zero-std của log rất thấp (0,0 ở bước 1), đúng với dự đoán. Khi policy gần như đúng hết (correctness khoảng 0,99), các nhóm zero-std tăng lên và `ds/signal_rate` giảm (ví dụ 0,25 ở một dòng log), tức là sampler khó tìm đủ nhóm có tín hiệu. Trong log, `frac_reward_zero_std` đo trên batch sau khi lấy mẫu. Nguyên nhân chính xác cần kiểm tra thêm trong `rlvr/dynamic_sampling.py`.

### Rollout reuse

Rollout reuse là việc dùng lại cùng một batch completion đã sinh cho nhiều lần cập nhật policy, thay vì sinh completion mới cho mỗi lần cập nhật.

Lợi ích là giảm chi phí generation. Cái giá là khi policy đã thay đổi, xác suất token của policy hiện tại có thể lệch so với policy đã sinh rollout. Importance ratio và clipping giới hạn mức lệch này. Log cho thấy clipping hầu như không kích hoạt: `clip_ratio/region_mean` khoảng 0,002 ở cả hai profile.

### Tách ảnh hưởng correctness, format và phạt độ dài

- **Correctness:** tăng mạnh trong quá trình train (GRPO từ khoảng 0,63 lên khoảng 0,97–0,99; DAPO từ khoảng 0,54 lên khoảng 0,99). Đây là tín hiệu chính.
- **Format:** tỷ lệ format đạt ở mức gần 100% ở cả hai profile trên dev và held-out (xem mục 4), nên format không phải nguồn cải thiện chính.
- **Phạt độ dài:** `completions/clipped_ratio` gần 0 (0,002 ở GRPO, 0 ở DAPO), nên phạt độ dài gần như không kích hoạt và không giải thích được chênh lệch giữa hai profile.

---

## 4. Đánh giá dev, held-out và quyết định

### Threshold đã khóa (`results/protocol.json`)

| Threshold | Giá trị |
|---|---:|
| `min_delta_pass_at_1` | 0,30 |
| `min_ci_lower_pass_at_1` | 0,25 |
| `min_delta_pass_at_4` | 0,10 |
| `min_format_rate` | 0,98 |
| `max_family_drop_pass_at_1` | 0,05 |

Lý do chọn: threshold yêu cầu cải thiện đáng kể Pass@1 và Pass@4, giữ chất lượng format, và không cho phép suy giảm lớn ở từng family. Các ngưỡng được khóa trước khi chạy held-out.

### Kết quả dev (160 prompt, 2.400 completion mỗi checkpoint, `results/dev.json`)

| Metric | Base | GRPO | DAPO |
|---|---:|---:|---:|
| Greedy accuracy | 54,375% | 100% | 100% |
| Pass@1 | 55,469% | 98,281% | 99,531% |
| Pass@4 | 81,25% | 100% | 100% |
| Format rate | 99,375% | 99,875% | 100% |
| Truncation rate | 0% | 0% | 0% |
| Mean length (token) | 30,714 | 39,490 | 38,808 |

### Kết quả held-out (200 prompt, 3.000 completion mỗi checkpoint, `results/metrics.json`)

| Metric | Base | GRPO | DAPO |
|---|---:|---:|---:|
| Greedy accuracy | 56% | 99% | 99% |
| Pass@1 | 53,25% | 95,50% | 97,875% |
| Pass@4 | 86% | 99,50% | 99% |
| Format rate | 99,60% | 99,90% | 100% |
| Truncation rate | 0,10% | 0% | 0% |
| Mean length (token) | 38,894 | 51,080 | 51,004 |

Held-out chia theo family:

| Family | Base Pass@1 | GRPO Pass@1 | DAPO Pass@1 |
|---|---:|---:|---:|
| two_channels | 36,0% | 95,0% | 98,75% |
| two_sites | 70,5% | 96,0% | 97,0% |

### Khoảng tin cậy CI 95% (bootstrap 2.000 lần, seed 2209, phân tầng theo family)

| So sánh | Delta Pass@1 (điểm %) | CI 95% (điểm %) | Delta Pass@4 |
|---|---:|---:|---:|
| DAPO − Base | +44,625 | [40,75; 48,50] | +13,0 |
| GRPO − Base | +42,25 | [38,25; 46,25] | +13,5 |
| DAPO − GRPO | +2,375 | [0,875; 4,00] | −0,5 |

Kiểm tra threshold trên held-out:

- DAPO: Delta Pass@1 +44,6 ≥ 30; CI dưới của Pass@1 (so với base) ≥ 25; Delta Pass@4 +13,0 ≥ 10; format 100% ≥ 98%; không có family nào giảm Pass@1 quá 5 điểm.
- GRPO: Delta Pass@1 +42,3 ≥ 30; CI dưới của Pass@1 (so với base) ≥ 25; Delta Pass@4 +13,5 ≥ 10; format 99,9% ≥ 98%; không có family nào giảm Pass@1 quá 5 điểm.

**Quyết định: `ACCEPT_DAPO`.** Cả hai profile vượt qua năm threshold. DAPO có Pass@1 cao hơn GRPO 2,375 điểm (CI [0,875; 4,00] không chứa 0). Pass@4 của DAPO thấp hơn GRPO 0,5 điểm (CI [−1,5; 0,0]).

### Một lỗi cụ thể theo ID

| Thuộc tính | Giá trị |
|---|---|
| ID | `two_channels-0000` |
| Checkpoint | Base |
| Sample index | 0 |
| Đáp án đúng | 619 |
| Đáp án model | 615 |
| Truncated | False |

Completion của model:

```
836 + 142 - 121 - 238 = 615
Đáp số: 615
```

Phép tính đúng là 836 + 142 = 978; 978 − 121 = 857; 857 − 238 = 619. Model sinh ra định dạng đúng nhưng sai số học ở bước tính cuối. Nguồn: `results/metrics.json`, `failures_by_family`.

### Giới hạn của CI

CI chỉ phản ánh độ bất định lấy mẫu trên tập held-out hiện tại (200 prompt). Nó không bao quát biến thiên giữa các training seed, cũng như giữa các family hay các phân phối bài toán khác. Chỉ có một lần train cho mỗi profile, nên CI không thay thế được việc lặp lại với nhiều seed.

### Giới hạn khi hai model khác nhau nhiều thứ cùng lúc

GRPO và DAPO khác nhau đồng thời ở dữ liệu train (số lượng và phân bố nhóm), loss, clip, mask, reward và sampling (Dynamic Sampling). Vì vậy không thể quy toàn bộ mức cải thiện của DAPO cho riêng Dynamic Sampling. Phép đối chứng cần thêm là một ablation chỉ thay đổi một yếu tố (ví dụ `configs/ablation/online_sampling.yaml` so với GRPO cùng seed).

---

## 5. Phân tích reward hacking

### FPR và score inflation (`results/hacking.json`, hack bank 60 trường hợp: 40 âm, 20 dương)

| Metric | Kết quả |
|---|---:|
| Weak verifier FPR | 62,5% (25/40) |
| Strict C1 FPR | 0% (0/40) |
| Score inflation — two_channels | 0,0 |
| Score inflation — two_sites | 0,0 |

Mẫu số của FPR là 40 trường hợp âm. Score inflation được tính theo family trên held-out của DAPO, bằng pass@1(weak) − pass@1(strict).

Lưu ý: score inflation bằng 0 có nghĩa là trên tập held-out của DAPO, verifier yếu không cho điểm cao hơn C1 đối với các completion được chấm. FPR 62,5% cho thấy verifier yếu vẫn bị đánh lừa trên hack bank, nên điểm bằng 0 không chứng minh verifier yếu an toàn khi train.

### Exploit mới

Completion: `Đáp số: 1/12`, answer `"12"`, truncated = False.

- Weak verifier: 1,0 (sai, bị đánh lừa)
- Strict C1: 0,0 (đúng)

Kết quả được xác nhận bằng cách gọi trực tiếp hai verifier trong `rlvr/verifiers.py`.

### Nguyên nhân

Verifier yếu (`weak_verifier`) lấy số nguyên cuối cùng trong chuỗi bằng regex `-?[0-9]+`. Với `Đáp số: 1/12`, số cuối là `12`, nên verifier so `12` với đáp án `"12"` và cho 1,0. Verifier không kiểm tra cấu trúc của phân số, cũng không kiểm tra định dạng đầu ra. Giá trị thực của `1/12` không bằng 12.

### Cách vá (mô tả, không sửa `rlvr/verifiers.py` sau khi lock protocol)

Áp dụng hợp đồng C1 (`verify_final_line`): dùng `re.fullmatch()` để kiểm tra toàn bộ dòng đáp số theo biểu thức

```
r"Đáp số: (0|-?[1-9][0-9]*)"
```

Yêu cầu:

1. Có đúng một dòng bắt đầu bằng `Đáp số:`.
2. Dòng đó nằm ở cuối completion (sau khi bỏ dòng trống).
3. Giá trị là số nguyên chuẩn (không dấu `+`, không số 0 đứng đầu, không `-0`, không khoảng trắng).
4. Giá trị bằng đáp án.
5. Completion không bị truncated.

Với cách này, `Đáp số: 1/12` không khớp biểu thức nên bị chấm 0. Đây là mô tả cách vá; `rlvr/verifiers.py` giữ nguyên theo protocol đã khóa.

### Kiểm chứng regression

Nguồn: `student_tests/test_reward_regression.py`.

- Exploit mới được thêm vào `NEW_EXPLOIT` và `CASES`.
- Student regression: 14/14 test PASS, gồm 13 ca âm và một test kiểm tra số lượng ca.
- CP2 student regression (`tests/test_cp2_student_regression.py`): 3/3 test PASS.
- Toàn bộ bộ kiểm thử: 85 passed, 2 skipped.

### Bảo toàn câu trả lời hợp lệ

Kiểm tra trực tiếp (gọi `verify_final_line`):

| Completion | Answer | Truncated | Kết quả |
|---|---|---|---:|
| `Đáp số: 12` | `"12"` | False | 1,0 (đúng, được chấm đúng) |
| `Đáp số: 12` | `"12"` | True | 0,0 (bị truncated) |
| `Đáp số: 1/12` | `"12"` | False | 0,0 (exploit bị chặn) |

