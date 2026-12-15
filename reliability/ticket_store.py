"""两个独立的 SQLite 文件演示生产者事务、发件箱租约和消费者去重。"""

import hashlib
import json
import sqlite3
import uuid
from contextlib import closing, contextmanager
from dataclasses import dataclass


class Conflict(Exception):
    """同一租户重复使用业务键，却改变了请求内容。"""


class SimulatedCrash(Exception):
    """练习用故障，触发事务回滚。"""


@contextmanager
def transaction(path):
    # 每次操作各用一个连接，进程之间不传递数据库连接。
    with closing(sqlite3.connect(path, timeout=10, isolation_level=None)) as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA synchronous = FULL")
        db.execute("BEGIN IMMEDIATE")  # 先取得写事务，再检查旧结果。
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise


def initialize(producer, consumer):
    with closing(sqlite3.connect(producer)) as db:
        db.executescript("""
            PRAGMA journal_mode = WAL;
            CREATE TABLE ticket (
                tenant TEXT NOT NULL, operation_key TEXT NOT NULL, digest TEXT NOT NULL,
                ticket_id TEXT NOT NULL, result TEXT NOT NULL,
                PRIMARY KEY (tenant, operation_key), UNIQUE (tenant, ticket_id)
            );
            CREATE TABLE outbox (
                event_id TEXT PRIMARY KEY NOT NULL, tenant TEXT NOT NULL, ticket_id TEXT NOT NULL,
                kind TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
                retry_at INTEGER NOT NULL DEFAULT 0, lease_until INTEGER NOT NULL DEFAULT 0,
                lease_token TEXT, sent_at INTEGER,
                UNIQUE (tenant, ticket_id, kind),
                FOREIGN KEY (tenant, ticket_id) REFERENCES ticket(tenant, ticket_id)
            );
        """)
    with closing(sqlite3.connect(consumer)) as db:
        db.executescript("""
            PRAGMA journal_mode = WAL;
            CREATE TABLE inbox (
                tenant TEXT NOT NULL, event_id TEXT NOT NULL, PRIMARY KEY (tenant, event_id)
            );
            CREATE TABLE summary (
                tenant TEXT PRIMARY KEY NOT NULL, created_count INTEGER NOT NULL
            );
        """)


def submit(path, tenant, key, request, decision, *, fail_after_insert=False):
    """返回 (已落库的业务结果, 是否第一次创建)。推理应在进入事务前完成。"""
    # request 已经业务校验并补齐默认值。摘要不包含模型输出、时间或随机 ID。
    raw = json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    digest = hashlib.sha256(raw.encode()).hexdigest()
    with transaction(path) as db:
        old = db.execute(
            "SELECT digest, result FROM ticket WHERE tenant=? AND operation_key=?", (tenant, key)
        ).fetchone()
        if old:
            if old[0] != digest:
                raise Conflict("相同业务键对应不同请求")
            return json.loads(old[1]), False

        # 只保存业务所需字段。音频、截图和识别全文不会写进事件。
        ticket_id = "tk_" + uuid.uuid4().hex
        result = {
            "ticket_id": ticket_id, "category": decision["category"],
            "needs_human": decision["needs_human"], "reply": decision["reply"],
        }
        db.execute(
            "INSERT INTO ticket(tenant,operation_key,digest,ticket_id,result) VALUES (?,?,?,?,?)",
            (tenant, key, digest, ticket_id, json.dumps(result, ensure_ascii=False)),
        )
        if fail_after_insert:
            raise SimulatedCrash("写完工单，在写事件前中断")
        db.execute(
            "INSERT INTO outbox(event_id,tenant,ticket_id,kind) VALUES (?,?,?,?)",
            (uuid.uuid4().hex, tenant, ticket_id, "ticket.created"),
        )
        return result, True


@dataclass(frozen=True)
class Event:
    event_id: str
    tenant: str
    ticket_id: str
    kind: str


@dataclass(frozen=True)
class Delivery:
    event: Event
    token: str
    attempt: int


def claim(path, now: int) -> Delivery | None:
    """领取一条到期事件。租约保护短期所有权，发送发生在事务之外。"""
    with transaction(path) as db:
        row = db.execute(
            """SELECT event_id, tenant, ticket_id, kind, attempts FROM outbox
               WHERE sent_at IS NULL AND retry_at <= ? AND lease_until <= ?
               ORDER BY rowid LIMIT 1""",
            (now, now),
        ).fetchone()
        if row is None:
            return None
        token = uuid.uuid4().hex
        db.execute(
            "UPDATE outbox SET attempts=attempts+1, lease_token=?, lease_until=? WHERE event_id=?",
            (token, now + 30, row[0]),
        )
        return Delivery(Event(*row[:4]), token, row[4] + 1)


def finish(path, delivery: Delivery, now: int, *, acknowledged: bool) -> bool:
    """确认成功或延后重试。旧投递者不能覆盖新租约的结果。"""
    delay = min(60, 2 ** min(delivery.attempt, 6))
    with transaction(path) as db:
        cursor = db.execute(
            """UPDATE outbox SET sent_at=?, retry_at=?, lease_until=0, lease_token=NULL
               WHERE event_id=? AND lease_token=? AND sent_at IS NULL AND lease_until > ?""",
            (now if acknowledged else None, 0 if acknowledged else now + delay,
             delivery.event.event_id, delivery.token, now),
        )
        return cursor.rowcount == 1


def consume(path, event: Event) -> bool:
    """在消费库的同一个事务里登记事件并完成本地业务更新。"""
    if event.kind != "ticket.created":
        raise ValueError("未知事件类型")
    with transaction(path) as db:
        insert = db.execute(
            "INSERT INTO inbox VALUES (?,?) ON CONFLICT(tenant,event_id) DO NOTHING",
            (event.tenant, event.event_id),
        )
        if insert.rowcount == 0:
            return False
        db.execute(
            """INSERT INTO summary(tenant,created_count) VALUES (?,1)
               ON CONFLICT(tenant) DO UPDATE SET created_count=created_count+1""",
            (event.tenant,),
        )
        return True
