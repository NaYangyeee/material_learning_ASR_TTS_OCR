"""按约 500 ms 采集整卡指标，执行同目录流式实测。所有时间使用 UTC。"""
import argparse
import csv
import datetime
from pathlib import Path
import subprocess
import sys

def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    arg, command = parser.parse_known_args()
    arg.csv.parent.mkdir(parents=True,exist_ok=True)
    with arg.csv.open("x",newline="",encoding="utf-8") as output:
        w=csv.writer(output,lineterminator="\n")
        w.writerow(["utc","used_mib","util_pct","watts","temp_c"])
        meter = subprocess.Popen(["nvidia-smi","-i","0","--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu",
                 "--format=csv,noheader,nounits","-lms","500"],stdout=subprocess.PIPE,text=True)
        try:
            proc=subprocess.Popen([sys.executable,"-u",str(Path(__file__).with_name("bench.py")),*command])
            for s in meter.stdout:
                row=[v.strip() for v in s.split(",")]
                if len(row)==4 and row[0].isdigit():
                    w.writerow([datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds"),*row])
                    output.flush()
                if proc.poll() is not None:
                    break
            code=proc.wait()
        finally:
            meter.terminate()
            meter.wait()
        if code or arg.csv.stat().st_size<60:
            raise SystemExit(code or 3)

if __name__=="__main__":
    run()
