"""只读工具调用的最小完整例子。标准库即可。所有数据均为虚构。"""
from dataclasses import dataclass
import json
import re


@dataclass(frozen=True)
class Session:
    tenant: str
    user: str


# 线上从鉴权上下文取得 Session，数据层要强制约束 tenant 与 user。
DATA = {("shop-A", "user-7", "DEMO-001"): {"status": "已到上海分拨中心", "source": "虚构记录 #37"}}


def propose(turn, fault):
    """模拟大模型。替换真实模型时仍应只允许固定的动作集合。"""
    if fault == "bad":
        return '{"tool":"refund","args":{"amount":10}}'
    if turn and fault != "loop":
        return '{"tool":"finish","args":{}}'
    return '{"tool":"track","args":{"waybill":"DEMO-001"}}'


def run(session, fault="ok"):
    observed = None
    seen = set()
    for step in range(3):  # 再加总时限、单工具时限和 token 预算，才能连真实服务
        action = json.loads(propose(step, fault))
        print("模型建议", action)
        if not isinstance(action, dict) or set(action) != {"tool", "args"}:
            return "转人工，格式异常"
        op, args = action["tool"], action["args"]
        if op == "finish" and args == {} and observed:
            return f"模拟查询结果为{observed['status']}，依据为{observed['source']}。"
        if op != "track" or not isinstance(args, dict) or set(args) != {"waybill"}:
            return "转人工，工具不在允许范围"
        code = args["waybill"]
        if not isinstance(code, str) or not re.fullmatch(r"DEMO-[0-9]{3}", code):
            return "转人工，单号格式异常"
        if code in seen:
            return "转人工，重复调用"
        seen.add(code)
        observed = DATA.get((session.tenant, session.user, code))
        if not observed:
            return "未找到可访问的记录，请核对单号"
        print("工具返回", observed)
    return "转人工，耗尽步数"


if __name__ == "__main__":
    for case, tenant in [("ok", "shop-A"), ("bad", "shop-A"), ("loop", "shop-A"), ("ok", "shop-B")]:
        print(f"\n场景 {case} / {tenant}")
        print(run(Session(tenant, "user-7"), case))
