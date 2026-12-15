"""离线复核随课实测档案。只使用 Python 标准库，不加载权重、不启动服务。"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import wave

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRAIN = ROOT / "training"
DATA = HERE / "results"
sys.dont_write_bytecode = True
sys.path.insert(0, str(TRAIN))
import lab  # training/lab.py 与训练和验收使用同一把评分尺


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=lab.unique_object)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_hash(path, expected):
    actual = sha(path.read_bytes())
    check(actual == expected, f"SHA-256 不符，请检查文件和换行格式：{path.relative_to(ROOT)}")


def manifest():
    seen = set()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8-sig").splitlines():
        digest, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        check(re.fullmatch("[a-f0-9]{64}", digest) and path.is_relative_to(ROOT)
              and path.is_file() and path not in seen, f"清单条目异常或文件缺失：{name}")
        verify_hash(path, digest)
        seen.add(path)
    check({HERE / "verify.py", ROOT / "README.md", DATA / "eval1/scores.json"} <= seen,
          "清单未覆盖本版实测档案，请核对打包版本")
    print(f"文件清单通过，共 {len(seen)} 项。清单外的新增文件不参与比较。")


def grade(title, rows, file):
    check(len(list(lab.records(file))) == len(rows), f"{file.name} 答卷数量不符")
    scores, errors = lab.score(rows, file)
    print(f"  {title}　" + "　".join(f"{k} {v}/{n}" for k, (v, n) in scores.items()))
    return {k: list(pair) for k, pair in scores.items()}, errors


def fit(train, holdout):
    folder = DATA / "fit1"
    exp = read(folder / "lora/experiment.json")
    check(exp["examples"] == len(train) == 15 and exp["holdout"] == len(holdout) == 6
          and exp["epochs"] == len(exp["train_loss"]) == 4
          and exp["steps"] == len(train) * exp["epochs"], "训练数据量或步数不符")
    check(exp["weight_sha256"] == read(HERE / "files.json")["model.safetensors"][1],
          "实验记录与基座文件清单不一致")
    verify_hash(HERE / "train.py", exp["wrapper_sha256"])
    check(exp["prompt_sha256"] == sha(lab.SYSTEM_PROMPT.encode()), "系统提示与训练记录不一致")
    for name in ("train.jsonl", "holdout.jsonl", "lab.py", "run.py", "requirements.txt"):
        verify_hash(TRAIN / name, exp["sha256"][name])
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        verify_hash(folder / "lora" / name, exp["adapter_files"][name])
    profile = read(folder / "profile.json")["sft"]
    check(0 < profile["peak_allocated_mib"] <= profile["peak_reserved_mib"]
          <= exp["physical_mib"] and profile["seconds"] > 0, "训练资源记录异常")
    print(f"训练、提示和适配器哈希通过。SFT {profile['seconds']} 秒。复算 6 题：")
    # 6 题的 Transformers 答卷独立保存；30 题的 vLLM 对照另有 scores.json。
    reference = {"before": [3, 0, 2, 0, 2, 1], "after": [6, 3, 4, 2, 3, 1]}
    for tag, expected in reference.items():
        meta = read(folder / f"{tag}.jsonl.meta.json")
        for key in ("base", "revision", "sha256", "wrapper_sha256", "weight_sha256", "prompt_sha256"):
            check(meta[key] == exp[key], f"{tag} 的 {key} 与训练记录不一致")
        if tag == "after":
            check(meta["adapter_sha256"] == exp["adapter_files"]["adapter_model.safetensors"],
                  "微调答卷所用适配器不符")
        pred = folder / f"{tag}.jsonl"
        verify_hash(pred, meta["predictions_sha256"])
        counts, _ = grade(tag, holdout, pred)
        check([pair[0] for pair in counts.values()] == expected, f"{tag} 复算分数与本版记录不一致")


def evaluate(holdout):
    folder = DATA / "eval1"
    score = read(folder / "scores.json")
    rows = holdout + list(lab.records(HERE / "extra.jsonl"))
    check(len(rows) == len({row["id"] for row in rows}) == score["cases"] == 30, "评测题数或 id 异常")
    for key, values in (("input_sha256", [lab.messages(r) for r in rows]),
                        ("labels_sha256", [r["target"] for r in rows])):
        check(sha(json.dumps(values, ensure_ascii=False).encode()) == score[key], f"评测题库 {key} 不符")
    print("复算 30 题，并核对四组得分和逐题错因：")
    for model in ("base", "ticket-lora"):
        for mode in ("free", "schema"):
            tag = f"{model}-{mode}"
            ref = score["groups"][tag]
            counts, errors = grade(tag, rows, folder / f"{tag}.jsonl")
            check(counts == ref["counts"] and errors == ref["errors"] and not ref["transport_errors"],
                  f"{tag} 评分与 scores.json 不符或有请求失败")
    return score["engine"]


def quantiles(values):
    xs = sorted(values)
    return {f"p{p}": xs[math.ceil(p * len(xs) / 100) - 1] for p in (50, 95, 99)}


def level(model, run, index, targets):
    summary, rows = run["summary"], run["requests"]
    concurrency = 2 ** index
    title = f"{model} 并发 {concurrency}"
    check(concurrency == summary["concurrency"] and len(rows) == summary["planned"] == 24,
          f"{title} 的档位或样本量异常")
    # 本版 192 个请求都完整返回。若有失败，不能丢掉失败样本继续报原成绩。
    for i, r in enumerate(rows):
        label = f"{title} 第 {i + 1} 单"
        check(r["ok"] and r["status"] == 200 and r["done"] and r["finish_reason"] == "stop"
              and not r["error"] and r["model"] == model and r["serial"] == f"{index*24+i+1:08d}"
              and 0 < r["ttft_ms"] <= r["e2e_ms"] and min(r["completion_tokens"], r["prompt_tokens"]) > 0,
              f"{label} 的协议、用量或延迟记录异常")
        target = targets[r["case"]]
        ans = json.loads(r["answer"], object_pairs_hook=lab.unique_object)
        cat = ans["category"] == target["category"]
        handoff = ans["needs_human"] == target["needs_human"]
        check(r["json_valid"] and r["shape_valid"] and lab.valid_shape(ans)
              and (r["category_correct"], r["human_correct"], r["both_correct"]) == (cat, handoff, cat and handoff),
              f"{label} 的预测与判分不一致")

    # seconds 含调度收尾，保留六位小数。逐条偏移量与耗时可独立核对最后完成时刻。
    seconds = summary["seconds"]
    last = max(r["offset_ms"] + r["e2e_ms"] for r in rows) / 1000
    check(abs(seconds - last) < 0.005, f"{title} 的总用时与最后完成时刻不符")
    for key in ("completion_tokens", "prompt_tokens", "json_valid", "shape_valid",
                "category_correct", "human_correct", "both_correct", "ok"):
        check(sum(r[key] for r in rows) == summary[key], f"{title} 的 {key} 汇总不符")
    for key in ("ttft_ms", "e2e_ms"):
        check(quantiles(r[key] for r in rows) == summary[key], f"{title} 的 {key} 分位数不符")
    check(not summary["errors"] and summary["failed"] == 0
          and summary["all_e2e_ms"] == summary["e2e_ms"], f"{title} 的失败或总延迟记录不符")
    rps = round(len(rows) / seconds, 3)
    tps = round(sum(r["completion_tokens"] for r in rows) / seconds, 3)
    check(rps == summary["rps"] and tps == summary["output_tokens_per_s"], f"{title} 的吞吐不符")
    print(f"  {title}　{rps:.3f} 单/秒　{tps:.3f} tokens/s　p95 {summary['e2e_ms']['p95']} ms")


def bench(holdout, version):
    folder = DATA / "bench1"
    targets = {r["id"]: r["target"] for r in holdout}
    samples = []
    print("从逐请求记录复算文本模型压测：")
    for name in ("base", "ticket-lora"):
        report = read(folder / f"{name}.json")
        meta = report["meta"]
        verify_hash(HERE / "bench.py", meta["script_sha256"])
        verify_hash(TRAIN / "lab.py", meta["lab_sha256"])
        verify_hash(TRAIN / "holdout.jsonl", meta["holdout_sha256"])
        check(meta["vllm"] == version and meta["model"] == name and meta["schema"]
              and meta["levels"] == [1, 2, 4, 8] and len(report["runs"]) == 4
              and meta["warmup"] == len(report["warmup"]) == 3 and all(r["ok"] for r in report["warmup"])
              and meta["cases"] == list(targets), f"{name} 的压测配置或预热记录不符")
        for i, run in enumerate(report["runs"]):
            level(name, run, i, targets)
        with (folder / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
            samples.extend(int(r["used_mib"]) for r in csv.DictReader(f))
    check(len(samples) == 241 and min(samples) == max(samples) == 4672, "显存采样与图表不符")
    print("192 单通过，预热另计。整卡显存 241 个采样点均为 4,672 MiB。")


def gateway(version):
    folder = DATA / "gw1"
    report = read(folder / "report.json")
    check(report["backend"] == "real" and report["model"] == "ticket-lora"
          and report["engine"]["version"] == version and report["media"]["device"] == "cpu",
          "网关后端、模型或引擎版本与实验不符")
    voice = report["probes"]["speak"]
    with wave.open(str(folder / "reply.wav"), "rb") as wav:
        rate, n = wav.getframerate(), wav.getnframes()
        seconds = round(n / rate, 3)
        check(rate == voice["rate"] and seconds == voice["audio_seconds"] and n > 0
              and len(wav.readframes(n)) == n * wav.getnchannels() * wav.getsampwidth(),
              "语音格式、时长或数据完整性与报告不符")
    print(f"网关返回音频 {rate} Hz，{seconds} 秒。以下两档仅核对汇总，未保存逐单延迟。")
    for c in (1, 4):
        r = report[f"c{c}"]
        ok = r["counts"]["200"]
        timely = sum(r["matched_in_time_by_case"].values())
        check(r["concurrency_cap"] == c and ok == r["sent"] == r["planned"] == 20
              and round(ok / r["seconds"], 2) == r["successful_rps"] and r["slo_ms"] == 3000
              and timely == (16 if c == 1 else 9) and round(100*timely/ok, 2) == r["matched_in_time_pct"],
              f"网关并发 {c} 计数或时限统计异常")
        print(f"  并发 {c}　3 秒内匹配 {timely}/{ok}　报告 p95 {r['ok_latency_ms']['p95']} ms")


def vision():
    import vlm
    reports = [read(HERE / "vlm.json"), read(DATA / "vlm-replay.json")]
    for record in reports:
        verify_hash(ROOT / "demos/waybill.png", record["image_sha256"])
        raw = record["answer"]
        ids = ["DEMO-001", "SHOP-016"]
        check(record["revision"] == vlm.REV and record["repo"] == vlm.REPO and
              record["weights_sha256"] == vlm.FILES["model.safetensors"][1] and
              re.findall(r"\b[A-Z]+-[0-9]+\b", raw) == ids and
              not record["exact_ordered_ids"] and raw.strip().splitlines() != ids,
              "VLM 权重、编号或格式判分不一致")
    check(reports[0]["answer"] == reports[1]["answer"], "两轮 VLM 输出不同")
    print("两次独立 VLM 推理的输入图片摘要一致，编号均命中，按行格式均未通过。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", action="store_true", help="同时检查根目录 SHA256SUMS 中的文件")
    args = parser.parse_args()
    if args.manifest:
        manifest()
    train, holdout = lab.datasets(TRAIN)
    fit(train, holdout)
    version = evaluate(holdout)
    bench(holdout, version)
    gateway(version)
    vision()
    print("离线核对通过。仅检查档案一致性，未重新训练或推理，也无法证明发布者身份。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError,
            ArithmeticError, EOFError, wave.Error) as exc:
        raise SystemExit(f"核对失败：{exc}") from None
