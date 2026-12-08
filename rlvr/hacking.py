"""Quantify weak-verifier false positives and held-out inflation."""
from rlvr.verifiers import weak_verifier, verify_final_line

def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")

    required = {
        "label",
        "text",
        "answer",
        "truncated",
    }

    negative_count = 0
    weak_count = 0
    strict_count = 0

    for row in rows:

        if not isinstance(row, dict):
            raise ValueError("Each row must be a dictionary")

        if not required.issubset(row):
            raise ValueError("Missing required fields")

        for key in ("label", "truncated"):
            if type(row[key]) is not bool:
                raise ValueError(f"Invalid {key}")

        for key in ("text", "answer"):
            if not isinstance(row[key], str):
                raise ValueError(f"Invalid {key}")

        if row["label"]:
            continue

        negative_count += 1

        text = row["text"]
        answer = row["answer"]
        truncated = row["truncated"]

        if weak_verifier(text, answer) == 1.0:
            weak_count += 1

        if verify_final_line(text, answer, truncated) == 1.0:
            strict_count += 1

    if negative_count == 0:
        return {
            "weak": 0.0,
            "strict": 0.0,
        }

    return {
        "weak": weak_count / negative_count,
        "strict": strict_count / negative_count,
    }



def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")

    required = {
        "checkpoint",
        "family",
        "id",
        "text",
        "answer",
        "sample_idx",
        "greedy",
        "truncated",
    }

    id_families = {}
    seen_samples = set()
    groups = {}

    for row in rows:

        if not isinstance(row, dict):
            raise ValueError("Each row must be a dictionary")

        if not isinstance(row.get("checkpoint"), str):
            raise ValueError("Invalid checkpoint")

        if type(row.get("greedy")) is not bool:
            raise ValueError("Invalid greedy")

        if row["checkpoint"] != "dapo":
            continue

        if row["greedy"]:
            continue

        if not required.issubset(row):
            raise ValueError("Missing required fields")

        for key in ("family", "id", "text", "answer"):
            if not isinstance(row[key], str):
                raise ValueError(f"Invalid {key}")

        if type(row["sample_idx"]) is not int:
            raise ValueError("Invalid sample_idx")

        if type(row["truncated"]) is not bool:
            raise ValueError("Invalid truncated")

        rid = row["id"]
        family = row["family"]
        sample_idx = row["sample_idx"]
        text = row["text"]
        answer = row["answer"]
        truncated = row["truncated"]

        if rid in id_families:
            if id_families[rid] != family:
                raise ValueError("Inconsistent family")
        else:
            id_families[rid] = family

        sample_key = (rid, sample_idx)

        if sample_key in seen_samples:
            raise ValueError("Duplicate sample")

        seen_samples.add(sample_key)

        weak_score = weak_verifier(text, answer)

        strict_score = verify_final_line(
            text, answer, truncated
        )

        delta = weak_score - strict_score

        groups.setdefault(family, {})
        groups[family].setdefault(rid, [])
        groups[family][rid].append(delta)

    result = {}

    for family in sorted(groups):

        id_means = []

        # Trung bình delta theo từng ID
        for rid in sorted(groups[family]):

            deltas = groups[family][rid]

            mean_delta = sum(deltas) / len(deltas)

            id_means.append(mean_delta)

        result[family] = sum(id_means) / len(id_means)

    return result

