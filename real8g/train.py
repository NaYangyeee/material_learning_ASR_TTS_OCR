"""复用训练课相同的样本、模板、掩码和 LoRA 实现。显式指定本地已校验的基座。"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "training"))
import run
from lab import datasets
from fetch import FILES, check, REV


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("/base"))
    parser.add_argument("--out", type=Path, default=Path("/out"))
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs 必须为正")
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        parser.error("请提供新的空目录，避免覆盖实验")
    if REV != run.REV or not all(check(args.model/name,info) for name,info in FILES.items()):
        raise RuntimeError("基座快照校验失败")
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
    if not torch.cuda.is_available():
        raise RuntimeError("没有可用的 GPU，停止实验")
    set_seed(run.SEED)
    device="cuda"
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    train, holdout=datasets()
    inputs,labels = run.example(tokenizer, train[0])
    print("第 1 题只监督", tokenizer.decode([x for x in labels if x!=-100]))
    manifest=run.manifest(torch, device, dtype)
    manifest.update(physical_mib=round(torch.cuda.get_device_properties(0).total_memory/1048576,1),
                    compute_capability=list(torch.cuda.get_device_capability()),
                    examples=len(train), steps=len(train)*args.epochs, holdout=len(holdout),
                    weight_sha256=FILES['model.safetensors'][1],
                    wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    print("训练环境", json.dumps(manifest, ensure_ascii=False))
    def load():
        return AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,
              trust_remote_code=False,use_safetensors=True,torch_dtype=dtype).to(device)
    model=load()
    def measured(tag, operation):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        operation()
        torch.cuda.synchronize()
        stat=dict(seconds=round(time.perf_counter()-start,3),
                  peak_allocated_mib=round(torch.cuda.max_memory_allocated()/1048576,2),
                  peak_reserved_mib=round(torch.cuda.max_memory_reserved()/1048576,2))
        print(tag, stat)
        return stat
    adapter=folder/"lora"
    def test(name,lora):
        cfg=SimpleNamespace(adapter=lora,out=folder/(name+".jsonl"))
        run.predict(torch,model,tokenizer,holdout,cfg,dict(manifest))
    before=measured("before",lambda:test("before",None))
    # 先做基线，训练前重置随机数。只有 train.jsonl 参与更新。
    set_seed(run.SEED)
    model.train()
    fit=measured("SFT",lambda:run.train(torch,model,tokenizer,train,SimpleNamespace(
        adapter=adapter,epochs=args.epochs),dict(manifest)))
    # 重新加载干净基座，验证保存落盘的适配器可以恢复。
    del model
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    model=load()
    after=measured("after",lambda:test("after",adapter))
    profile={"before":before,"sft":fit,"after":after}
    (folder/"profile.json").write_text(json.dumps(profile,indent=2)+"\n",encoding="utf-8")
    print("已完成", profile)


if __name__=="__main__":
    main()
