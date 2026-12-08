"""Pass-at-k and paired, family-stratified intervals."""
import math
import random

def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if any(type(x) is not int for x in (n, c, k)):
        raise ValueError("n, c and k must be integers")

    # Kiểm tra miền giá trị
    if not 1 <= k <= n:
        raise ValueError("Expected 1 <= k <= n")

    if not 0 <= c <= n:
        raise ValueError("Expected 0 <= c <= n")

    # Không đủ mẫu sai để chọn k mẫu
    if n - c < k:
        return 1.0

    # Tính pass@k
    return float(
        1 - math.comb(n - c, k) / math.comb(n, k)
    )


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    groups = {}

    for rid in sorted(a):
        delta = a[rid] - b[rid]
        family = families[rid]

        groups.setdefault(family, []).append(delta)
    mean_delta = sum(
        a[rid] - b[rid]
        for rid in sorted(a)
    ) / len(a)
    rng = random.Random(seed)
    samples = []

    for _ in range(iters):
        selected = []

        for family in sorted(groups):
            values = groups[family]
            m = len(values)

            for _ in range(m):
                selected.append(
                    values[rng.randrange(m)]
                )

        samples.append(
            sum(selected) / len(selected)
        )
    samples.sort()

    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1

    return mean_delta, samples[lo_idx], samples[hi_idx]

def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    
    # 1. Kiểm tra kiểu dữ liệu đầu vào
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")

    if not isinstance(k_list, (list, tuple)):
        raise ValueError("Invalid k_list")

    for k in k_list:
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")

    if len(set(k_list)) != len(k_list):
        raise ValueError("Duplicate k values")

    if not rows:
        return {}

    # 2. Khai báo các trường bắt buộc
    required = {
        "checkpoint",
        "family",
        "id",
        "sample_idx",
        "greedy",
        "formatted",
        "truncated",
        "correct",
        "length",
    }

    checkpoints = {}
    pairs = {}

    # 3. Kiểm tra schema từng dòng
    for row in rows:

        if not isinstance(row, dict):
            raise ValueError("Each row must be a dictionary")

        if not required.issubset(row):
            raise ValueError("Missing required fields")

        # Kiểm tra các trường string
        for key in ("checkpoint", "family", "id"):
            if not isinstance(row[key], str) or not row[key]:
                raise ValueError(f"Invalid {key}")

        # Kiểm tra các trường integer không âm
        for key in ("sample_idx", "length"):
            if type(row[key]) is not int or row[key] < 0:
                raise ValueError(f"Invalid {key}")

        # Kiểm tra các trường boolean
        for key in ("greedy", "formatted", "truncated"):
            if type(row[key]) is not bool:
                raise ValueError(f"Invalid {key}")

        # correct chỉ được nhận integer 0 hoặc 1
        if (
            type(row["correct"]) is not int
            or row["correct"] not in (0, 1)
        ):
            raise ValueError("Invalid correct")

        # Gom theo checkpoint
        checkpoint = row["checkpoint"]

        checkpoints.setdefault(
            checkpoint, []
        ).append(row)

        # Gom theo cặp checkpoint và ID
        pair = (checkpoint, row["id"])

        pairs.setdefault(pair, []).append(row)

    # 4. Kiểm tra dữ liệu của từng cặp checkpoint và ID
    for pair, items in pairs.items():

        families = {
            row["family"]
            for row in items
        }

        if len(families) != 1:
            raise ValueError("Inconsistent family")

        sample_indices = [
            row["sample_idx"]
            for row in items
        ]

        if len(set(sample_indices)) != len(sample_indices):
            raise ValueError("Duplicate sample_idx")

        greedy_count = sum(
            row["greedy"]
            for row in items
        )

        if greedy_count != 1:
            raise ValueError("Expected exactly one greedy sample")

        normal_count = len(items) - greedy_count

        if normal_count < 1:
            raise ValueError("Missing normal samples")

        for k in k_list:
            if k > normal_count:
                raise ValueError("k exceeds number of normal samples")

    # 5. Hàm hỗ trợ tính metrics
    def calculate_metrics(items):

        by_id = {}

        for row in items:
            by_id.setdefault(
                row["id"], []
            ).append(row)

        metrics = {}

        # Tính Pass@k
        for k in k_list:

            scores = []

            for rid in sorted(by_id):

                samples = [
                    row for row in by_id[rid]
                    if not row["greedy"]
                ]

                n = len(samples)
                c = sum(
                    row["correct"]
                    for row in samples
                )

                scores.append(
                    pass_at_k(n, c, k)
                )

            metrics[f"pass_at_{k}"] = (
                sum(scores) / len(scores)
            )

        # Tính greedy accuracy
        greedy_rows = [
            row for row in items
            if row["greedy"]
        ]

        metrics["greedy_accuracy"] = (
            sum(row["correct"] for row in greedy_rows)
            / len(greedy_rows)
        )

        # Tỷ lệ đúng định dạng
        metrics["format_rate"] = (
            sum(row["formatted"] for row in items)
            / len(items)
        )

        # Tỷ lệ completion bị cắt ngang
        metrics["truncation_rate"] = (
            sum(row["truncated"] for row in items)
            / len(items)
        )

        # Độ dài token trung bình
        metrics["mean_length"] = (
            sum(row["length"] for row in items)
            / len(items)
        )

        return metrics

    # 6. Tổng hợp theo checkpoint
    result = {}

    for checkpoint in sorted(checkpoints):

        items = checkpoints[checkpoint]

        metrics = calculate_metrics(items)

        # Gom dữ liệu theo family
        families = {}

        for row in items:
            families.setdefault(
                row["family"], []
            ).append(row)

        # Tính metrics riêng cho từng family
        metrics["by_family"] = {
            family: calculate_metrics(families[family])
            for family in sorted(families)
        }

        result[checkpoint] = metrics

    # 7. Trả về kết quả cuối cùng
    return result
