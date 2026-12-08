"""Build default GRPO and DAPO trainer configuration."""


def build_profile(name: str, out_dir: str, seed: int = 22) -> dict:
    """Trả dict mới chứa đúng kwargs GRPOConfig, xem slide 80–81.

    name là grpo hoặc dapo, out_dir là str khác rỗng và seed là int
    không âm (không nhận bool). Ngoài miền gây ValueError. Gán output_dir
    và seed theo đối số.

    Khóa hạ tầng chung (batch, sinh, optimizer, logging, template) lấy đúng
    tên và giá trị trong tests/fixtures/cp3/profile_fields.json; giữ
    fp16=False, bf16=False vì runner đặt precision và reward_weights sau.
    Batch sinh mỗi bước phải chia hết cho num_generations.

    Phần bạn tự quyết, mỗi profile đều phải có đủ bốn khóa:
      loss_type                   cách gộp loss của profile, dùng giá trị TRL
                                  khớp với aggregate_loss ở CP2
      epsilon, epsilon_high       cận clip dưới và trên; GRPO clip đối xứng,
                                  DAPO dùng Clip-Higher (slide 61 và bài báo DAPO)
      mask_truncated_completions  bool; DAPO loại completion bị cắt khỏi loss
    Tên trường theo GRPOConfig của TRL 1.19.0.
    """
    # Pseudo-code
    # 1. Kiểm tra name, out_dir, seed -> ValueError.
    # 2. config = bản sao các khóa chung trong tests/fixtures/cp3/profile_fields.json
    # 3. Thêm output_dir, seed, fp16=False, bf16=False.
    # 4. Thêm bốn khóa riêng theo name (loss_type, epsilon, epsilon_high,
    #    mask_truncated_completions) theo những gì bạn hiểu về GRPO và DAPO.

    # 1. Kiểm tra tham số đầu vào
    if name not in ("grpo", "dapo"):
        raise ValueError("Invalid profile name")

    if not isinstance(out_dir, str) or not out_dir:
        raise ValueError("out_dir must be a non-empty string")

    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    # 2. Cấu hình chung cho GRPO và DAPO
    config = {
        "output_dir": out_dir,
        "seed": seed,

        # Training
        "max_steps": 60,
        "learning_rate": 2e-5,
        "optim": "adamw_torch",
        "gradient_checkpointing": True,

        # Batch
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 4,

        # Generation
        "num_generations": 8,
        "num_iterations": 2,
        "max_completion_length": 128,
        "temperature": 0.8,
        "top_p": 1.0,
        "top_k": 0,

        # RL
        "beta": 0.0,
        "scale_rewards": "group",
        "importance_sampling_level": "token",

        # Precision
        "fp16": False,
        "bf16": False,

        # Logging
        "logging_steps": 1,
        "report_to": "none",

        # Infrastructure
        "use_vllm": False,
        "remove_unused_columns": False,

        # Chat template
        "chat_template_kwargs": {
            "enable_thinking": False
        },
    }

    # 3. Kiểm tra batch chia hết cho num_generations
    batch_size = (
        config["per_device_train_batch_size"]
        * config["gradient_accumulation_steps"]
    )

    if batch_size % config["num_generations"] != 0:
        raise ValueError("Batch size must be divisible by G")

    # 4. Cấu hình riêng cho GRPO
    if name == "grpo":
        config.update({
            "loss_type": "grpo",
            "epsilon": 0.2,
            "epsilon_high": 0.2,
            "mask_truncated_completions": False,
        })

    # 5. Cấu hình riêng cho DAPO
    else:
        config.update({
            "loss_type": "dapo",
            "epsilon": 0.2,
            "epsilon_high": 0.28,
            "mask_truncated_completions": True,
        })

    # 6. Trả về cấu hình
    return config

def reward_setup(name: str) -> tuple[list[str], list[float]]:
    """Trả hai list mới gồm tên callback và trọng số, xem slide 64 và 79–81.

    name là grpo hoặc dapo, ngoài miền gây ValueError. Tên callback là tên
    hàm trong rlvr/rewards.py, xếp theo thứ tự khai báo trong tệp đó. GRPO
    chỉ dùng reward kiểm chứng và định dạng; DAPO thêm reward định hình độ
    dài. Trọng số là float, cùng chỉ số với callback, và mọi callback có
    trọng số bằng nhau, 1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra name -> ValueError.
    # 2. names = các callback reward của profile, theo thứ tự trong rlvr/rewards.py
    # 3. return names, [1.0] * len(names)

    # 1. Kiểm tra tên profile
    if name not in ("grpo", "dapo"):
        raise ValueError("Invalid profile name")

    # 2. Reward chung
    names = [
        "correctness_reward",
        "format_reward",
    ]

    # 3. DAPO có thêm phạt độ dài
    if name == "dapo":
        names.append("overlong_penalty")

    # 4. Tất cả reward có trọng số 1.0
    weights = [1.0] * len(names)

    # 5. Trả tên callback và trọng số
    return names, weights

