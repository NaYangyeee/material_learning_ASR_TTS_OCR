"""同一 vLLM 服务，固定 6+24 道考试题，对照基座/LoRA × 自由/约束。"""
import argparse
import json
import asyncio
from pathlib import Path
from types import SimpleNamespace
import hashlib
import httpx
import time
from bench import lab, one

HERE=Path(__file__).resolve().parent


def questions():
    train, original=lab.datasets()
    extra=list(lab.records(HERE/"extra.jsonl"))
    all_rows=train+original+extra
    if (len(original)!=6 or len(extra)!=24 or
        len({x['id'] for x in all_rows})!=len(all_rows) or
        len({x['group'] for x in all_rows})!=len(all_rows) or
        len({tuple(x[k] for k in lab.FIELDS) for x in all_rows})!=len(all_rows)
        or not all(lab.valid_shape(x['target']) for x in all_rows)):
        raise ValueError("题库长度、分组、去重或格式错误")
    return original+extra


async def main(a):
    rows=questions()
    a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()):
        raise ValueError("输出目录应为空，请另选目录")
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{a.port}",timeout=120,trust_env=False) as client:
        version=(await client.get('/version')).raise_for_status().json()['version']
        aliases=[x["id"] for x in (await client.get('/v1/models')).raise_for_status().json()["data"]]
        report={"engine":version,"input_sha256":hashlib.sha256(
             json.dumps([lab.messages(r) for r in rows],ensure_ascii=False).encode()).hexdigest(),
             "temperature":0,"max_tokens":160,"concurrency":a.concurrency,"cases":len(rows),
             "labels_sha256":hashlib.sha256(json.dumps([r['target'] for r in rows],ensure_ascii=False).encode()).hexdigest(),
             "groups":{}}
        bad=0
        for mode in ("free", "schema"):
            for model in ("base","ticket-lora"):
                if model not in aliases:
                    raise RuntimeError(f"{model} 没有部署")
                name=f"{model}-{mode}"
                args=SimpleNamespace(model=model,fixed_prompts=True,max_tokens=160,timeout=120,
                    schema=mode=="schema",json_mode="guided_json",no_thinking=False)
                gate=asyncio.Semaphore(a.concurrency)
                start=time.perf_counter()
                async def query(row):
                    async with gate:
                        return await one(client,args,row,name+"-"+row["id"],start)
                results=await asyncio.gather(*(query(r) for r in rows))
                pred=a.out/(name+".jsonl")
                with pred.open("x",encoding="utf-8",newline="\n") as f:
                    for result in results:
                        item={"id":result["case"],"raw":result["answer"] if result["ok"] else ""}
                        if not result["ok"]:
                            bad+=1
                        f.write(json.dumps(item,ensure_ascii=False)+"\n")
                # lab.score 采用严格的 id/raw 协议。故障声明单独写在汇总文件。
                errors={r['case']:r['error'] for r in results if not r['ok']}
                stats,issues=lab.score(rows,pred)
                print(name,stats,"传输或截断",errors,flush=True)
                report["groups"][name]={"counts":stats,"errors":issues,"transport_errors":errors,
                   "tokens":sum((r["completion_tokens"] or 0) for r in results)}
                (a.out/"scores.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf8",newline="\n")
        if bad:
            raise SystemExit(2)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--port',type=int,default=18080)
    p.add_argument('--concurrency',type=int,choices=range(1,9),default=4)
    asyncio.run(main(p.parse_args()))
