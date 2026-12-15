"""运行 python reliability/demo.py。只使用本机临时文件，退出时自动清理。"""

import multiprocessing as mp
import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import ticket_store as store
else:
    import ticket_store as store


REQUEST = {"text": "我的包裹到哪里了？", "speak": False}
DECISION = {"category": "logistics", "needs_human": False, "reply": "请在订单详情里查看物流轨迹。"}
KEY = "create-ticket/demo-001"


def check(value, message):
    if not value:
        raise AssertionError(message)


def read(path, query):
    with closing(sqlite3.connect(path)) as db:
        return db.execute(query).fetchall()


def initialize_worker(gate):
    global start_line
    start_line = gate


def submit_once(path):
    start_line.wait(timeout=30)  # 确保 4 个独立进程都到达起跑线。
    saved, created = store.submit(path, "A", KEY, REQUEST, DECISION)
    return os.getpid(), saved, created


def exercise(producer, consumer):
    store.initialize(producer, consumer)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=4, mp_context=ctx, initializer=initialize_worker, initargs=(ctx.Barrier(4),)
    ) as pool:
        rows = list(pool.map(submit_once, [producer] * 4))
    check(len({pid for pid, _, _ in rows}) == 4, "未实际使用四个进程")
    check(sum(created for _, _, created in rows) == 1, "发生重复创建")
    first = rows[0][1]
    check(all(result == first for _, result, _ in rows), "重试拿到的结果不一致")
    check(read(producer, "SELECT count(*) FROM ticket") == [(1,)], "工单数异常")
    check(read(producer, "SELECT count(*) FROM outbox") == [(1,)], "事件数异常")
    print("1  四个进程同时提交 → 一条工单，一条待发事件，四次结果相同")

    replay, created = store.submit(producer, "A", KEY, {"speak": False, "text": REQUEST["text"]},
                                   {**DECISION, "reply": "此次生成的草稿不同"})
    check(not created and replay == first, "重放应返回首次提交的结果")
    try:
        store.submit(producer, "A", KEY, {"text": "请求已改变"}, DECISION)
    except store.Conflict:
        print("2  同键重试 → 返回旧结果。改动输入 → 冲突，映射为 HTTP 409")
    else:
        raise AssertionError("未识别同键不同内容")

    try:
        store.submit(producer, "B", KEY, REQUEST, DECISION, fail_after_insert=True)
    except store.SimulatedCrash:
        check(read(producer, "SELECT tenant FROM ticket") == [("A",)], "存在孤立工单")
        check(read(producer, "SELECT tenant FROM outbox") == [("A",)], "存在孤立事件")
        print("3  在写工单和写事件之间注入异常 → 两项都没有落库")
    else:
        raise AssertionError("未触发故障")

    # 模拟时钟使用秒。用整数跳过等待，便于稳定复现。
    a = store.claim(producer, now=100)
    check(a and a.attempt == 1, "第一次领取失败")
    check(store.finish(producer, a, now=100, acknowledged=False), "发送失败未登记")
    check(store.claim(producer, now=101) is None, "退避期间不应重发")
    b = store.claim(producer, now=102)
    check(b and b.attempt == 2 and b.event == a.event, "应当重投原事件")
    print("4  第一次投递失败 → 等待两秒后重试，事件编号保持不变")

    check(store.consume(consumer, b.event), "消费库应完成一次更新")
    # 这里故意跳过 finish，模拟消费成功后 ACK 在途中丢失。
    check(store.claim(producer, now=131) is None, "租约期内重复领取")
    c = store.claim(producer, now=132)
    check(c and c.attempt == 3 and c.event == b.event, "租约到期后应该重投")
    check(not store.finish(producer, b, now=133, acknowledged=True), "过期确认不应生效")
    check(not store.consume(consumer, c.event), "重复事件产生了业务副作用")
    check(store.finish(producer, c, now=133, acknowledged=True), "未确认重投结果")
    check(store.claim(producer, now=999) is None, "已确认事件被再次领取")
    check(read(consumer, "SELECT * FROM summary") == [("A", 1)], "计数不是 1")
    print("5  消费成功却丢失 ACK → 租约超时重送，旧 ACK 失效，业务只计一次")

    second, created = store.submit(producer, "B", KEY, REQUEST, DECISION)
    check(created and second["ticket_id"] != first["ticket_id"], "租户之间错误共用结果")
    d = store.claim(producer, now=1000)
    check(d and d.event.tenant == "B" and store.consume(consumer, d.event), "租户 B 消费失败")
    check(store.finish(producer, d, now=1001, acknowledged=True), "租户 B 确认失败")
    check(read(consumer, "SELECT * FROM summary ORDER BY tenant") == [("A", 1), ("B", 1)],
          "租户统计不独立")
    print("6  另一租户使用相同业务键重试 → 独立创建，A 和 B 各计一次")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="ticket-outbox-") as folder:
        exercise(Path(folder) / "producer.db", Path(folder) / "consumer.db")
    print("全部检查通过，两个临时数据库已清理。")
