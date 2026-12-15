"""下载指定提交的公开文件，仅在大小及摘要匹配时写入模型目录。"""
import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

REV = '7ae557604adf67be50417f59c2c2f167def9a775'
ROOT = f"https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/{REV}/"
FILES = json.loads(Path(__file__).with_name("files.json").read_text(encoding="utf-8"))


def check(p, info):
    size, digest = info
    if not p.is_file() or p.stat().st_size != size:
        return False
    h = hashlib.sha256() if len(digest) == 64 else hashlib.sha1(f"blob {size}\0".encode())
    with p.open('rb') as f:
        for data in iter(lambda:f.read(2097152), b''):
            h.update(data)
    return h.hexdigest() == digest


def fetch(folder,name,mirror):
    p = folder / name
    info=FILES[name]
    if p.exists():
        if not check(p,info):
            raise ValueError(f"{p} 校验不符。请换一个新目录。")
        print("OK",name,flush=True)
        return
    tmp=p.with_suffix(p.suffix+".partial")
    for attempt in range(6):
        try:
            pos=tmp.stat().st_size if tmp.exists() else 0
            if pos>=info[0]:
                pos=0
            url=ROOT+name+("?download=true" if attempt%2==0 else "")
            if mirror:
                url="https://www.modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct/resolve/master/"+name
            headers={"Range":f"bytes={pos}-"} if pos else {}
            with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=120) as r:
                if r.status==206 and not r.headers.get("Content-Range","").startswith(f"bytes {pos}-"):
                    raise ValueError("下载范围不符")
                mode="ab" if pos and r.status==206 else "wb"
                with tmp.open(mode) as f:
                    print("GET",name,mode,r.status,r.headers.get("Content-Length"),flush=True)
                    while block:=r.read(1048576):
                        f.write(block)
                        if f.tell()>info[0]:
                            raise ValueError("下载长度超限")
                        if f.tell()%(64*1048576)==0:
                            print(name, f.tell()//1048576,"MiB",flush=True)
            if not check(tmp,info):
                raise ValueError(f"{name} 文件或摘要不完整，当前 {tmp.stat().st_size} 字节")
            tmp.rename(p)
            print("OK",name,flush=True)
            return
        except (OSError,ValueError) as err:
            print(type(err).__name__,str(err)[:90],flush=True)
            if attempt==5:
                raise
            time.sleep(2+attempt)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("models/qwen05"))
    parser.add_argument("--modelscope", action="store_true", help="使用 ModelScope，仍按相同版本的哈希验收")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        # 可以先从另一来源取得部分文件，已通过校验的文件自动复用。
        list(pool.map(lambda n:fetch(args.out,n,args.modelscope),sorted(FILES,key=lambda n:-FILES[n][0])))
    print("校验完成",REV)
