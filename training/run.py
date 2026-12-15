"""单设备、单样本一步，方便看清指令微调的每个动作。"""
import argparse
import hashlib
import json
import platform
import random
from importlib.metadata import version
from pathlib import Path

from lab import HERE, SYSTEM_PROMPT, datasets, messages

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
REV = "7ae557604adf67be50417f59c2c2f167def9a775"
SEED = 42
MAX_TOKENS = 512
GEN_TOKENS = 160
RATE = 0.0001
LORA = dict(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"])


def prompt_ids(tok, row):
    # 推理时只给题目和 assistant 的开头，绝不拼参考答案。
    return tok.apply_chat_template(messages(row), tokenize=True, add_generation_prompt=True)


def example(tok, row):
    prefix = prompt_ids(tok, row)
    answer = {"role": "assistant", "content": json.dumps(row["target"], ensure_ascii=False)}
    full = tok.apply_chat_template(messages(row) + [answer], tokenize=True, add_generation_prompt=False)
    if not prefix or full[:len(prefix)] != prefix:
        raise ValueError("聊天模板前缀不一致，请重新定位答案边界")
    if len(full) > MAX_TOKENS or len(full) == len(prefix):
        raise ValueError(f"{row['id']} 超长或没有有效答案，先处理样本，不做静默截断")
    # 模型内部负责移动一位来做下一 token 预测。这里只屏蔽提示部分的损失。
    labels = [-100] * len(prefix) + full[len(prefix):]
    return full, labels


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(torch, device, dtype):
    files = ("train.jsonl", "holdout.jsonl", "run.py", "lab.py", "requirements.txt")
    packages = ("torch", "transformers", "peft", "accelerate", "tokenizers", "huggingface-hub")
    return {
        "base": BASE, "revision": REV, "seed": SEED, "python": platform.python_version(),
        "device": device, "dtype": str(dtype), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "versions": {pkg: version(pkg) for pkg in packages},
        "sha256": {name: digest(HERE / name) for name in files},
        "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
    }


def train(torch, model, tok, train_rows, args, info):
    from peft import LoraConfig, TaskType, get_peft_model

    samples = [example(tok, row) for row in train_rows]
    config = LoraConfig(task_type=TaskType.CAUSAL_LM, revision=REV, **LORA)
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=RATE, weight_decay=0.0)
    rng = random.Random(SEED)
    losses = []
    for epoch in range(args.epochs):
        rng.shuffle(samples)
        total = 0.0
        for ids, labels in samples:
            x = torch.tensor([ids], device=info["device"])
            y = torch.tensor([labels], device=info["device"])
            optimizer.zero_grad(set_to_none=True)
            loss = model(input_ids=x, labels=y, use_cache=False).loss
            if not torch.isfinite(loss):
                raise RuntimeError("loss 出现 NaN 或 Inf，停止训练并检查数据和精度")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()
        losses.append(total / len(samples))
        print(f"第 {epoch+1} 轮，逐样本平均训练损失 {losses[-1]:.4f}")
    args.adapter.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(args.adapter, safe_serialization=True, save_embedding_layers=False)
    info.update(epochs=args.epochs, learning_rate=RATE, lora=LORA, train_loss=losses,
                max_tokens=MAX_TOKENS, batch_size=1)
    info["adapter_files"] = {name: digest(args.adapter / name)
                             for name in ("adapter_model.safetensors", "adapter_config.json")}
    (args.adapter / "experiment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("已导出适配器和实验记录", args.adapter)


def check_adapter(path, info):
    old = json.loads((path / "experiment.json").read_text(encoding="utf-8"))
    for key in ("base", "revision", "prompt_sha256"):
        if old[key] != info[key]:
            raise ValueError(f"适配器与当前实验的 {key} 不一致")
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        if old["adapter_files"][name] != digest(path / name):
            raise ValueError(f"{name} 与训练导出记录不一致")
    if old["sha256"]["holdout.jsonl"] != info["sha256"]["holdout.jsonl"]:
        raise ValueError("留出集与训练时不一致，请重建可比的实验")


def predict(torch, model, tok, rows, args, info):
    from transformers import GenerationConfig

    if args.adapter:
        from peft import PeftModel
        check_adapter(args.adapter, info)
        model = PeftModel.from_pretrained(model, str(args.adapter.resolve()), is_trainable=False)
        info["adapter_sha256"] = digest(args.adapter / "adapter_model.safetensors")
    model.eval()
    generation = GenerationConfig(do_sample=False, max_new_tokens=GEN_TOKENS,
                                  pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    lines = []
    with torch.inference_mode():
        for row in rows:
            ids = prompt_ids(tok, row)
            if len(ids) + GEN_TOKENS > MAX_TOKENS:
                raise ValueError(f"{row['id']} 的提示超出本实验的推理预算")
            x = torch.tensor([ids], device=info["device"])
            seq = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                 generation_config=generation)
            # 只取新增的部分，保留模型原样生成的标点、解释和代码围栏。
            raw = tok.decode(seq[0, len(ids):], skip_special_tokens=True)
            lines.append(json.dumps({"id": row["id"], "raw": raw}, ensure_ascii=False))
    info.update(max_new_tokens=GEN_TOKENS, do_sample=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    info["predictions_sha256"] = digest(args.out)
    with Path(str(args.out) + ".meta.json").open("x", encoding="utf-8") as stream:
        json.dump(info, stream, indent=2)
    print("已保存原始预测及实验记录", args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="只读取已缓存的指定模型版本")
    parser.add_argument("--device", choices=["cpu", "cuda"], help="默认检测 CUDA，否则使用 CPU")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect", help="只加载分词器，查看第一条训练样本的监督部分")
    fit = sub.add_parser("train", help="训练并导出 LoRA")
    fit.add_argument("--adapter", type=Path, required=True)
    fit.add_argument("--epochs", type=int, default=2)
    pred = sub.add_parser("predict", help="不传 --adapter 时只评估基座")
    pred.add_argument("--adapter", type=Path)
    pred.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "train" and (args.epochs < 1 or args.adapter.exists()):
        parser.error("epochs 必须为正整数，适配器输出目录必须是新目录")
    if args.cmd == "predict" and (args.out.exists() or Path(str(args.out) + ".meta.json").exists()):
        parser.error("预测文件或元数据已存在，请使用新文件名")

    train_rows, holdout = datasets()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(SEED)
    common = dict(revision=REV, trust_remote_code=False, local_files_only=args.offline)
    tok = AutoTokenizer.from_pretrained(BASE, **common)
    if args.cmd == "inspect":
        ids, labels = example(tok, train_rows[0])
        start = labels.count(-100)
        print(f"共 {len(ids)} 个 token，前 {start} 个只做上下文。以下部分计入损失")
        print(tok.decode(ids[start:], skip_special_tokens=False))
        return
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用，请确认 PyTorch 和驱动或显式选择 --device cpu")
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if bf16 else torch.float32
    print(BASE, REV, device, dtype)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, **common, use_safetensors=True, torch_dtype=dtype
    ).to(device)
    info = manifest(torch, device, dtype)
    if args.cmd == "train":
        train(torch, model, tok, train_rows, args, info)
    else:
        predict(torch, model, tok, holdout, args, info)


if __name__ == "__main__":
    main()
