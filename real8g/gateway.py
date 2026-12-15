"""同机运行真实网关及客户端。独立临时密钥不落盘，用完自动停网关，不碰 GPU 或媒体服务。"""
import argparse
import base64
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import uuid
import wave
import io
from pathlib import Path
import httpx
import uvicorn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"scripts"))
from client import payload, headers


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model-port",type=int,default=18765)
    p.add_argument("--model",default="ticket-lora",choices=("ticket-lora","base"))
    p.add_argument("--requests",type=int,default=20)
    a=p.parse_args()
    if not 10<=a.requests<=200:
        p.error("请求数应为 10–200")
    a.out.mkdir(exist_ok=True,parents=True)
    if any(a.out.iterdir()):
        p.error("请另选一个新的结果目录")
    os.environ.update(BACKEND="real",MAX_INFLIGHT="4",REQUEST_TIMEOUT_S="60",
                      API_KEY=secrets.token_hex(32),PYTHONDONTWRITEBYTECODE="1",
                      LLM_BASE_URL=f"http://127.0.0.1:{a.model_port}/v1",
                      LLM_MODEL=a.model,LLM_JSON_MODE="guided_json")
    for name,model in (("ASR","whisper-tiny"),("VLM","rapidocr"),("TTS","windows-speech")):
        os.environ[name+"_BASE_URL"]="http://127.0.0.1:18081/v1"
        os.environ[name+"_MODEL"]=model
    for name in ("ASR","VLM","TTS","LLM"):
        os.environ.pop(name+"_API_KEY",None)
    os.environ["TTS_VOICE"]="zh"
    cpu="http://127.0.0.1:18081"
    with httpx.Client(trust_env=False,timeout=75) as client:
        def get(url):return client.get(url).raise_for_status().json()
        report={"backend":"real","model":a.model,"media":get(cpu+"/health"),
                "engine":get(f"http://127.0.0.1:{a.model_port}/version"),
                "before":get(cpu+"/stats"),"probes":{}}
        names=[m["id"] for m in get(os.environ["LLM_BASE_URL"]+"/models")["data"]]
        if a.model not in names or report["media"]["device"]!="cpu":
            raise RuntimeError("请确认媒体服务和 vLLM 已就绪")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            port=sock.getsockname()[1]
            url=f"http://127.0.0.1:{port}"
            srv=uvicorn.Server(uvicorn.Config("app.main:app",access_log=False,log_level="error"))
            th=threading.Thread(target=srv.run,kwargs={"sockets":[sock]},daemon=True)
            th.start()
            try:
                for _ in range(200):
                    if srv.started:break
                    time.sleep(.05)
                if not srv.started:raise RuntimeError("网关未就绪")
                for case in ["text","media","speak","refund","conflict"]:
                    t=time.perf_counter()
                    res=client.post(url+"/v1/tickets",headers=headers(uuid.uuid4().hex),json=payload(case))
                    ans=res.raise_for_status().json()
                    duration=round((time.perf_counter()-t)*1000,2)
                    ans.pop("ticket_id")
                    raw=ans.pop("audio_b64")
                    if raw:
                        audio=base64.b64decode(raw,validate=True)
                        with wave.open(io.BytesIO(audio)) as f:
                            ans['audio_seconds']=round(f.getnframes()/f.getframerate(),3)
                            ans["rate"]=f.getframerate()
                        (a.out/"reply.wav").write_bytes(audio)
                    report["probes"][case]={"ms":duration,**ans}
                    print(case,report["probes"][case],flush=True)
                report["pre_load"]=get(cpu+"/stats")
                # 只预探上面五种单，接下来的混合流量不再额外预热。
                for c in (1,4):
                    cmd=[sys.executable,str(ROOT/"scripts"/"load.py"),"--port",str(port),
                         "--case","mixed","-n",str(a.requests),"-c",str(c),"--warmup","0",
                         "--slo-ms","3000","--timeout","70"]
                    result=subprocess.run(cmd,text=True,capture_output=True,check=True)
                    report[f"c{c}"]=json.loads(result.stdout)
                    print(result.stdout,flush=True)
                    report[f"c{c}_stats"]=get(cpu+"/stats")
                report["metrics"]=client.get(url+"/metrics",headers=headers("report")).raise_for_status().text
                (a.out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf8",newline="\n")
            finally:
                srv.should_exit=True
                th.join(timeout=15)

if __name__=="__main__":
    main()
