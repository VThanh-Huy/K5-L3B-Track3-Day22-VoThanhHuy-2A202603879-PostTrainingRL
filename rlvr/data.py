"""Split tasks and calibrate offline group sampling."""
import ast
import math
import json
import re
from rlvr.prompting import prompt_hash

def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    
    if not isinstance(expr, str):
        raise TypeError("expr phải là str")
    if not re.fullmatch(r"[0-9+\-*() \t]*", expr):
        raise ValueError(f"Ký tự ngoài miền: {expr!r}")
    normalized = re.sub(r"[0-9]+", lambda m: str(int(m.group())), expr.strip())
    try:
        tree = ast.parse(normalized, mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"Sai cú pháp: {expr!r}") from exc

    def canonical(n: ast.AST) -> str:
        if isinstance(n, ast.Constant) and type(n.value) is int:
            return str(n.value)
        if (isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub)
                and isinstance(n.operand, ast.Constant) and type(n.operand.value) is int
                and n.operand.col_offset == n.col_offset + 1):
            return str(-n.operand.value)
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult)):
            left, right = canonical(n.left), canonical(n.right)
            if isinstance(n.op, ast.Sub):
                return f"({left}-{right})"
            op = "+" if isinstance(n.op, ast.Add) else "*"
            left, right = sorted([left, right])
            return f"({left}{op}{right})"
        raise ValueError(f"Cấu trúc không hỗ trợ: {expr!r}")

    return canonical(tree)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    heldout = set(heldout_families)
    required = ("id", "family", "expr", "prompt", "split")

    candidates = []
    for row in rows:
        if not isinstance(row, dict) or not all(k in row for k in required):
            raise ValueError("Dòng thiếu trường hoặc không phải dict")
        for key in ("id", "family"):
            if not isinstance(row[key], str) or not row[key]:
                raise ValueError(f"Trường {key} phải là str khác rỗng")
        if not isinstance(row["expr"], str):
            raise ValueError("expr phải là str")
        if not isinstance(row["prompt"], list):
            raise ValueError("prompt phải là list")
        if row["split"] not in priority:
            raise ValueError(f"Split không hợp lệ: {row['split']!r}")
        if row["family"] in heldout:
            effective = "heldout"
        elif row["split"] == "heldout":
            raise ValueError(f"Họ {row['family']!r} không thuộc held-out nhưng có split heldout")
        else:
            effective = row["split"]
        canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        candidates.append((row["id"], priority[effective], canonical, effective, row))

    candidates.sort(key=lambda t: (t[0], t[1], t[2]))

    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for rid, _, _, effective, row in candidates:
        ph = prompt_hash(row["prompt"])
        fp = expr_fingerprint(row["expr"])
        if rid in seen_ids or ph in seen_prompts or fp in seen_exprs:
            continue
        seen_ids.add(rid)
        seen_prompts.add(ph)
        seen_exprs.add(fp)
        result[effective].append(dict(row))
    return result

def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise ValueError("p must be a number")

    if not 0 <= p <= 1 or not math.isfinite(p):
        raise ValueError("p must be finite and in [0, 1]")

    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")

    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if type(n) is not int or n < 0:
        raise ValueError("n must be a non-negative integer")

    if type(lo) is not int or type(hi) is not int:
        raise ValueError("lo and hi must be integers")

    if not 0 <= lo <= hi <= 8:
        raise ValueError("Expected 0 <= lo <= hi <= 8")

    if type(per_family) is not bool:
        raise ValueError("per_family must be a boolean")

    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")

    seen_ids = set()

    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dictionary")

        rid = row.get("id")
        family = row.get("family")
        c = row.get("c")

        if not isinstance(rid, str) or not rid:
            raise ValueError("Invalid id")

        if not isinstance(family, str) or not family:
            raise ValueError("Invalid family")

        if type(c) is not int or not 0 <= c <= 8:
            raise ValueError("c must be an integer in [0, 8]")

        if "n" in row:
            if type(row["n"]) is not int or row["n"] != 8:
                raise ValueError("Row n must equal 8")

        if rid in seen_ids:
            raise ValueError("Duplicate id")

        seen_ids.add(rid)

    eligible = [
        row for row in passrates
        if lo <= row["c"] <= hi
    ]

    eligible.sort(
        key=lambda row: (abs(row["c"] - 4), row["id"])
    )

    if len(eligible) < n:
        raise ValueError("Not enough eligible rows")

    if n == 0:
        return []

    if not per_family:
        return [row["id"] for row in eligible[:n]]

    groups = {}

    for row in eligible:
        family = row["family"]
        groups.setdefault(family, []).append(row["id"])

    selected = []
    families = sorted(groups)

    while len(selected) < n:
        for family in families:
            if groups[family]:
                selected.append(groups[family].pop(0))

                if len(selected) == n:
                    return selected

    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")

    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")

    if not isinstance(ids, list):
        raise ValueError("ids must be a list")

    mapping = {}

    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dictionary")

        rid = row.get("id")
        family = row.get("family")
        c = row.get("c")

        if not isinstance(rid, str) or not rid:
            raise ValueError("Invalid id")

        if not isinstance(family, str) or not family:
            raise ValueError("Invalid family")

        if type(c) is not int or not 0 <= c <= 8:
            raise ValueError("c must be an integer in [0, 8]")

        if "n" in row:
            if type(row["n"]) is not int or row["n"] != 8:
                raise ValueError("Row n must equal 8")

        if rid in mapping:
            raise ValueError("Duplicate id in passrates")

        mapping[rid] = c

    seen_ids = set()
    probabilities = []

    for rid in ids:
        if not isinstance(rid, str) or not rid:
            raise ValueError("Invalid requested id")

        if rid in seen_ids:
            raise ValueError("Duplicate requested id")

        if rid not in mapping:
            raise ValueError(f"Unknown id: {rid}")

        seen_ids.add(rid)

        p = mapping[rid] / 8
        probability = zero_std_prob(p, G)

        probabilities.append(probability)

    if not probabilities:
        return 0.0

    # 6. Trả về xác suất trung bình
    return sum(probabilities) / len(probabilities)
