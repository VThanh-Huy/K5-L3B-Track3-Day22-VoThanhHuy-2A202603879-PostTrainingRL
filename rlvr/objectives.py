"""Scalar exercises for grouped policy objectives."""
import math
import statistics

def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số -> ValueError. rewards rỗng -> ([], 0.0).
    # 2. Nếu scale="batch": batch_std = std mẫu (n - 1) của toàn bộ rewards.
    # 3. Với mỗi nhóm G phần tử liên tiếp:
    #        mean_g, std_g = trung bình và std mẫu của nhóm
    #        nếu std (theo scale) <= 1e-8: đếm là nhóm zero-std
    #        mẫu số: group -> std_g + eps, batch -> batch_std + eps, none -> 1
    #        advantage_i = (r_i - mean_g) / mẫu số   (mẫu số = 0 -> 0)
    # 4. return (advantages, số nhóm zero-std / số nhóm)
    if not isinstance(rewards, list):
        raise ValueError("rewards must be a list")

    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")

    if scale not in ("group", "batch", "none"):
        raise ValueError("Invalid scale")

    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or eps < 0
        or not math.isfinite(eps)
    ):
        raise ValueError("Invalid eps")

    if len(rewards) % G != 0:
        raise ValueError("Number of rewards must be divisible by G")

    for reward in rewards:
        if (
            isinstance(reward, bool)
            or not isinstance(reward, (int, float))
            or not math.isfinite(reward)
        ):
            raise ValueError("Invalid reward")

    if not rewards:
        return [], 0.0

    def sample_std(values):
        if len(values) <= 1:
            return 0.0

        return statistics.stdev(values)

    batch_std = (
        sample_std(rewards) if scale == "batch" else 0.0
    )

    advantages = []
    zero_count = 0
    num_groups = len(rewards) // G

    for i in range(0, len(rewards), G):

        group = rewards[i:i + G]

        mean_g = sum(group) / G
        std_g = sample_std(group)

        if scale == "group":
            std = std_g
            denominator = std_g + eps

        elif scale == "batch":
            std = batch_std
            denominator = batch_std + eps

        else:
            std = std_g
            denominator = 1.0

        if std <= 1e-8:
            zero_count += 1

        for reward in group:
            if denominator == 0:
                advantage = 0.0
            else:
                advantage = (reward - mean_g) / denominator

            advantages.append(float(advantage))

    zero_std_ratio = zero_count / num_groups

    return advantages, zero_std_ratio

def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError. eps_high None -> dùng eps_low.
    # 2. clipped = clamp(ratio, 1 - eps_low, 1 + eps_high)
    # 3. return -min(ratio * adv, clipped * adv)
    if eps_high is None:
        eps_high = eps_low

    for value in (ratio, adv, eps_low, eps_high):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError("Invalid numeric value")

    if ratio < 0:
        raise ValueError("ratio must be non-negative")

    if eps_low < 0 or eps_high < 0:
        raise ValueError("Epsilon must be non-negative")

    lower = 1.0 - eps_low
    upper = 1.0 + eps_high
    clipped_ratio = max(lower, min(ratio, upper))
    unclipped_loss = ratio * adv
    clipped_loss = clipped_ratio * adv

    return float(-min(unclipped_loss, clipped_loss))

def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    # Pseudo-code
    # 1. Kiểm tra hình dạng, kiểu, mask chỉ 0/1, loss_type -> ValueError.
    # 2. kept_i = các token loss của completion i có mask = 1
    # 3. grpo: trung bình mỗi completion (rỗng -> 0), rồi trung bình các completion
    #    dapo: tổng mọi token giữ lại / tổng số token giữ lại (0 token -> 0.0)

    # 1. Kiểm tra loại loss
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("Invalid loss_type")

    # 2. Kiểm tra kiểu dữ liệu batch
    if not isinstance(per_token, list):
        raise ValueError("per_token must be a list")

    if not isinstance(mask, list):
        raise ValueError("mask must be a list")

    # 3. Kiểm tra kích thước batch
    if len(per_token) != len(mask):
        raise ValueError("Batch lengths must match")

    kept = []

    # 4. Duyệt từng completion
    for losses, masks in zip(per_token, mask):

        if not isinstance(losses, list):
            raise ValueError("Invalid loss row")

        if not isinstance(masks, list):
            raise ValueError("Invalid mask row")

        if len(losses) != len(masks):
            raise ValueError("Row lengths must match")

        selected = []

        # 5. Kiểm tra từng token và mask
        for loss, m in zip(losses, masks):

            if (
                isinstance(loss, bool)
                or not isinstance(loss, (int, float))
                or not math.isfinite(loss)
            ):
                raise ValueError("Invalid token loss")

            if type(m) is not int or m not in (0, 1):
                raise ValueError("Mask must be integer 0 or 1")

            # Chỉ giữ token có mask bằng 1
            if m == 1:
                selected.append(loss)

        kept.append(selected)

    # 6. Tính GRPO loss
    if loss_type == "grpo":

        completion_means = []

        for row in kept:
            if row:
                mean_loss = sum(row) / len(row)
            else:
                mean_loss = 0.0

            completion_means.append(mean_loss)

        if not completion_means:
            return 0.0

        return float(
            sum(completion_means) / len(completion_means)
        )

    # 7. Tính DAPO loss
    total_loss = sum(sum(row) for row in kept)
    total_tokens = sum(len(row) for row in kept)

    if total_tokens == 0:
        return 0.0

    return float(total_loss / total_tokens)

