# -*- coding: utf-8 -*-
"""日志：文本日志 + 调用记录（JSONL + SQLite，脱敏，绝不落完整密钥/正文）。

v1.2 新增：
- circuit_events 表：熔断 OPEN / 恢复事件（供「Circuit OPEN 次数」等指标聚合；与状态持久化无关）；
- paid_fallback_count()：自动付费降级消耗计数（Cost Guard 用）；
- metrics_summary()：/metrics/summary 与 ops_report.py 的聚合查询。
"""
from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_SCRUB_PATTERNS = (
    (re.compile(r"(sk-[A-Za-z0-9_\-]{4})[A-Za-z0-9_\-]+"), r"\1***"),
    (re.compile(r"\b(ghp_|gho_|xox[baprs]-)[A-Za-z0-9_\-]{6,}\b", re.I), r"\1***"),
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9_\-\.=+/]{8,}"), r"\1***"),
    (re.compile(r"(?i)((?:api[_-]?key|access[_-]?token|secret|password)\s*[:=]\s*[\"']?)[^\s\"',;]{6,}"), r"\1***"),
    (re.compile(r"(?i)(Cookie\s*:\s*)[^\r\n]{6,}"), r"\1***"),
)


def scrub(text: Any) -> str:
    if text is None:
        return ""
    out = str(text)
    for pat, repl in _SCRUB_PATTERNS:
        out = pat.sub(repl, out)
    return out


def _cache_tokens(usage: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    """从上游 usage 里取「前缀缓存命中 / 未命中」token 数。

    上游字段名不统一（实测 2026-10-21）：
    - DeepSeek 系：`prompt_cache_hit_tokens` / `prompt_cache_miss_tokens`
    - OpenAI/Anthropic 兼容层：`prompt_tokens_details.cached_tokens`（只有命中数）
    - 8788 WorkBuddy 代理：两套都给（`cached_tokens` / `cache_read_input_tokens` 也在）

    返回 (hit, miss)；拿不到就是 None（**不伪造 0**——0 与"上游没报"是两回事）。
    """
    if not isinstance(usage, dict) or not usage:
        return None, None
    hit = usage.get("prompt_cache_hit_tokens")
    if hit is None:
        hit = usage.get("cache_read_input_tokens")
    if hit is None:
        det = usage.get("prompt_tokens_details")
        if isinstance(det, dict):
            hit = det.get("cached_tokens")
    miss = usage.get("prompt_cache_miss_tokens")
    if miss is None:
        miss = usage.get("cache_creation_input_tokens")
    try:
        hit_i = int(hit) if hit is not None else None
    except (TypeError, ValueError):
        hit_i = None
    try:
        miss_i = int(miss) if miss is not None else None
    except (TypeError, ValueError):
        miss_i = None
    # 只有命中数没有未命中数时，miss 用 prompt_tokens - hit 推算（两者都有才推）
    if miss_i is None and hit_i is not None:
        pt = usage.get("prompt_tokens")
        try:
            if pt is not None:
                miss_i = max(0, int(pt) - hit_i)
        except (TypeError, ValueError):
            miss_i = None
    return hit_i, miss_i


def setup_logging(log_dir: Path, level: str = "INFO",
                  console_level: str = "WARNING") -> logging.Logger:
    """文件日志记 level（默认 INFO 全量）；控制台只显示 console_level（默认 WARNING）。

    控制台闸门的用途：8890 由守护/start.bat 以独立控制台窗口常驻，INFO 级 trace
    （每请求一行 + 每 60s 健康巡检）会把窗口刷满；把控制台抬到 WARNING 后，
    窗口只在真正异常时才输出，且一次异常一行——排查更醒目。
    文件 router.log 仍是全量，/health、calls.db、watchdog.log 全部口径不变。
    console_level="INFO" 可还原为旧行为（控制台全量）。
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("ai-router")
    logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    logger.propagate = False
    if logger.handlers:
        return logger
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = RotatingFileHandler(log_dir / "router.log", maxBytes=5 * 1024 * 1024,
                             backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    sh.setLevel(getattr(logging, str(console_level).upper(), logging.WARNING))
    logger.addHandler(sh)
    return logger


class CallDB:
    """SQLite 调用记录（logs/calls.db）。

    字段：request_id / timestamp / requested_model / resolved_model / provider / latency_ms /
    status / stream / fallback_used / retry_count / error_type / prompt_tokens /
    completion_tokens / credit（按真实可取得者记录）。
    禁止落盘：完整 API Key / Token / Cookie / Authorization / prompt 正文。
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._ok = False
        try:
            with self._conn() as c:
                c.execute(
                    "CREATE TABLE IF NOT EXISTS calls("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT,"
                    "request_id TEXT, ts TEXT, ts_unix REAL,"
                    "requested_model TEXT, resolved_model TEXT, provider TEXT,"
                    "latency_ms INTEGER, status TEXT, stream INTEGER,"
                    "fallback_used INTEGER, retry_count INTEGER, error_type TEXT,"
                    "prompt_tokens INTEGER, completion_tokens INTEGER, total_tokens INTEGER,"
                    "credit REAL, alias TEXT, chain_tried TEXT,"
                    "task_type TEXT, role TEXT, complexity INTEGER, estimated_cost REAL)")
                c.execute("CREATE INDEX IF NOT EXISTS idx_calls_ts ON calls(ts_unix)")
                # v1.3：存量库增量迁移（不删数据；重复执行安全）
                for col, typ in (("task_type", "TEXT"), ("role", "TEXT"),
                                 ("complexity", "INTEGER"), ("estimated_cost", "REAL"),
                                 # v1.6：前缀缓存命中观测（DeepSeek 等上游会回传
                                 # prompt_cache_hit_tokens / prompt_cache_miss_tokens，
                 # 之前只在响应里透传、没落库 → 命中率完全不可见）
                                 ("cache_hit_tokens", "INTEGER"),
                                 ("cache_miss_tokens", "INTEGER"),
                                 ("cache_hit_rate", "REAL"),
                                 # v1.7：首 token 延迟（TTFB）——之前只在 usage.jsonl 里，
                                 # calls.db 只有端到端 latency_ms，导致"用总时长分析首 token 延迟"
                                 # 会得出错误结论（decode 稀释了 prefill 占比）
                                 ("ttfb_ms", "INTEGER")):
                    try:
                        c.execute(f"ALTER TABLE calls ADD COLUMN {col} {typ}")
                    except Exception:  # noqa: BLE001
                        pass
                c.execute(
                    "CREATE TABLE IF NOT EXISTS circuit_events("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT,"
                    "ts TEXT, ts_unix REAL, provider TEXT, event TEXT, detail TEXT)")
                c.execute("CREATE INDEX IF NOT EXISTS idx_ce_ts ON circuit_events(ts_unix)")
                # v1.3：按模型×任务类型的增量统计（避免每次全表扫描）
                c.execute(
                    "CREATE TABLE IF NOT EXISTS model_stats("
                    "model TEXT NOT NULL, task_type TEXT NOT NULL DEFAULT '',"
                    "request_count INTEGER NOT NULL DEFAULT 0,"
                    "success_count INTEGER NOT NULL DEFAULT 0,"
                    "success_rate REAL, sum_latency_ms INTEGER NOT NULL DEFAULT 0,"
                    "avg_latency_ms INTEGER, p95_latency_ms INTEGER,"
                    "sum_cost REAL NOT NULL DEFAULT 0, cost_n INTEGER NOT NULL DEFAULT 0,"
                    "avg_cost REAL, last_updated TEXT,"
                    "PRIMARY KEY(model, task_type))")
                # v1.3：Arena 对比记录（quality_score 一律 NULL——无自动裁判，不伪造）
                c.execute(
                    "CREATE TABLE IF NOT EXISTS arena_results("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT,"
                    "ts TEXT, ts_unix REAL, request_id TEXT, task_type TEXT,"
                    "primary_model TEXT, alt_model TEXT, primary_ok INTEGER, alt_ok INTEGER,"
                    "primary_latency_ms INTEGER, alt_latency_ms INTEGER,"
                    "primary_cost REAL, alt_cost REAL, quality_score REAL, detail TEXT)")
            self._ok = True
        except Exception:
            self._ok = False

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.path), timeout=5.0)
        con.execute("PRAGMA busy_timeout=5000")
        return con

    def write(self, rec: Dict[str, Any]) -> None:
        if not self._ok:
            return
        try:
            usage = rec.get("usage") if isinstance(rec.get("usage"), dict) else {}
            err = rec.get("error") if isinstance(rec.get("error"), dict) else {}
            chain = rec.get("chain_tried") or []
            # v1.6：前缀缓存命中（上游字段名不统一，按优先级取）
            hit, miss = _cache_tokens(usage)
            tot = (hit or 0) + (miss or 0)
            hit_rate = (float(hit) / tot) if (hit is not None and miss is not None and tot > 0) else None
            row = (
                rec.get("request_id"), rec.get("ts"), time.time(),
                rec.get("model_requested"), rec.get("model_used"), rec.get("provider_used"),
                rec.get("latency_ms"), rec.get("status"),
                1 if rec.get("stream") else 0,
                1 if rec.get("fallback_used") else 0,
                int(rec.get("retry_count") or 0),
                rec.get("error_type") or err.get("code"),
                usage.get("prompt_tokens"), usage.get("completion_tokens"),
                usage.get("total_tokens"), usage.get("credit"),
                rec.get("alias"), json.dumps(chain, ensure_ascii=False),
            )
            with self._conn() as c:
                try:
                    c.execute(
                        "INSERT INTO calls(request_id, ts, ts_unix, requested_model, resolved_model,"
                        " provider, latency_ms, status, stream, fallback_used, retry_count, error_type,"
                        " prompt_tokens, completion_tokens, total_tokens, credit, alias, chain_tried,"
                        " task_type, role, complexity, estimated_cost,"
                        " cache_hit_tokens, cache_miss_tokens, cache_hit_rate, ttfb_ms)"
                        " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        row + (rec.get("task_type"), rec.get("role"),
                               (int(rec["complexity"]) if rec.get("complexity") is not None else None),
                               rec.get("estimated_cost"),
                               hit, miss, hit_rate, rec.get("ttfb_ms")))
                except Exception:
                    # 兜底：极端情况下（迁移未完成）退回旧 18 列写入
                    c.execute(
                        "INSERT INTO calls(request_id, ts, ts_unix, requested_model, resolved_model,"
                        " provider, latency_ms, status, stream, fallback_used, retry_count, error_type,"
                        " prompt_tokens, completion_tokens, total_tokens, credit, alias, chain_tried)"
                        " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", row)
            self.bump_model_stats(rec)
        except Exception:
            pass

    # ---------------- v1.3：model_stats 增量聚合 ----------------
    def bump_model_stats(self, rec: Dict[str, Any]) -> None:
        """每次调用后增量 UPSERT（不做全表扫描）：整体行 (model,'') + 按任务类型行。"""
        if not self._ok:
            return
        model = rec.get("model_used") or rec.get("resolved_model")
        provider = str(rec.get("provider_used") or "")
        if not model:
            return
        # 统计键与 model_profiles / 调度层查询保持同一口径：provider/model
        model_key = f"{provider}/{model}" if provider else str(model)
        ok = 1 if rec.get("status") == "ok" else 0
        try:
            lat = int(rec.get("latency_ms") or 0)
        except Exception:
            lat = 0
        cost = rec.get("estimated_cost")
        cost_v = float(cost) if isinstance(cost, (int, float)) else None
        task = str(rec.get("task_type") or "")
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        pairs = [(model_key, "")] + ([(model_key, task)] if task else [])
        try:
            with self._conn() as c:
                for m, t in pairs:
                    c.execute(
                        "INSERT INTO model_stats(model, task_type, request_count, success_count,"
                        " success_rate, sum_latency_ms, avg_latency_ms, sum_cost, cost_n, avg_cost, last_updated)"
                        " VALUES(?,?,1,?,?,?,?,?,?,?,?)"
                        " ON CONFLICT(model, task_type) DO UPDATE SET"
                        " request_count=request_count+1,"
                        " success_count=success_count+excluded.success_count,"
                        " success_rate=CAST(success_count+excluded.success_count AS REAL)/(request_count+1),"
                        " avg_latency_ms=CAST((sum_latency_ms+excluded.sum_latency_ms)/(request_count+1) AS INTEGER),"
                        " sum_latency_ms=sum_latency_ms+excluded.sum_latency_ms,"
                        " sum_cost=sum_cost+excluded.sum_cost,"
                        " cost_n=cost_n+excluded.cost_n,"
                        " avg_cost=CASE WHEN cost_n+excluded.cost_n>0"
                        "   THEN (sum_cost+excluded.sum_cost)/(cost_n+excluded.cost_n) ELSE NULL END,"
                        " last_updated=excluded.last_updated",
                        (m, t, ok, (ok / 1.0),
                         lat, lat,
                         0.0 if cost_v is None else cost_v,
                         0 if cost_v is None else 1,
                         cost_v, now))
        except Exception:
            pass

    def model_stats_get(self, model: str, task_type: str = "") -> Optional[Dict[str, Any]]:
        if not self._ok:
            return None
        try:
            with self._conn() as c:
                row = c.execute(
                    "SELECT model, task_type, request_count, success_count, success_rate,"
                    " avg_latency_ms, p95_latency_ms, avg_cost, last_updated"
                    " FROM model_stats WHERE model=? AND task_type=?",
                    (model, task_type or "")).fetchone()
            if not row:
                return None
            keys = ("model", "task_type", "request_count", "success_count", "success_rate",
                    "avg_latency_ms", "p95_latency_ms", "avg_cost", "last_updated")
            return dict(zip(keys, row))
        except Exception:
            return None

    def model_stats_all(self, limit: int = 200) -> List[Dict[str, Any]]:
        if not self._ok:
            return []
        out: List[Dict[str, Any]] = []
        try:
            with self._conn() as c:
                rows = c.execute(
                    "SELECT model, task_type, request_count, success_count, success_rate,"
                    " avg_latency_ms, p95_latency_ms, avg_cost, last_updated"
                    " FROM model_stats ORDER BY request_count DESC LIMIT ?", (int(limit),)).fetchall()
            keys = ("model", "task_type", "request_count", "success_count", "success_rate",
                    "avg_latency_ms", "p95_latency_ms", "avg_cost", "last_updated")
            out = [dict(zip(keys, r)) for r in rows]
        except Exception:
            pass
        return out

    def p95_refresh(self, per_model_limit: int = 500) -> int:
        """按模型回算 p95（有界窗口，供 /router/stats 调用；非每请求路径）。"""
        if not self._ok:
            return 0
        n = 0
        try:
            with self._conn() as c:
                models = [r[0] for r in c.execute("SELECT DISTINCT model FROM model_stats")]
                for m in models:
                    if "/" in m:
                        pv, mm = m.split("/", 1)
                        rows = c.execute(
                            "SELECT latency_ms FROM calls WHERE resolved_model=? AND provider=?"
                            " AND latency_ms IS NOT NULL ORDER BY id DESC LIMIT ?",
                            (mm, pv, int(per_model_limit)))
                    else:
                        rows = c.execute(
                            "SELECT latency_ms FROM calls WHERE resolved_model=? AND latency_ms IS NOT NULL"
                            " ORDER BY id DESC LIMIT ?", (m, int(per_model_limit)))
                    lat = [r[0] for r in rows]
                    if not lat:
                        continue
                    lat.sort()
                    idx = min(len(lat) - 1, max(0, int(math.ceil(len(lat) * 0.95)) - 1))
                    c.execute("UPDATE model_stats SET p95_latency_ms=?, last_updated=? WHERE model=?",
                              (int(lat[idx]), time.strftime("%Y-%m-%d %H:%M:%S"), m))
                    n += 1
        except Exception:
            return n
        return n

    def record_arena(self, rec: Dict[str, Any]) -> None:
        if not self._ok:
            return
        try:
            with self._conn() as c:
                c.execute(
                    "INSERT INTO arena_results(ts, ts_unix, request_id, task_type, primary_model,"
                    " alt_model, primary_ok, alt_ok, primary_latency_ms, alt_latency_ms,"
                    " primary_cost, alt_cost, quality_score, detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (rec.get("ts") or time.strftime("%Y-%m-%d %H:%M:%S"), time.time(),
                     rec.get("request_id"), rec.get("task_type"),
                     rec.get("primary_model"), rec.get("alt_model"),
                     int(bool(rec.get("primary_ok"))), int(bool(rec.get("alt_ok"))),
                     rec.get("primary_latency_ms"), rec.get("alt_latency_ms"),
                     rec.get("primary_cost"), rec.get("alt_cost"),
                     None,  # quality_score 恒 NULL：无自动裁判，禁止伪造
                     str(rec.get("detail") or "")[:500]))
        except Exception:
            pass

    # ---------------- v1.2：熔断事件 / 成本护栏 / 指标聚合 ----------------
    def record_circuit_event(self, provider: str, event: str, detail: str = "") -> None:
        if not self._ok:
            return
        try:
            with self._conn() as c:
                c.execute("INSERT INTO circuit_events(ts, ts_unix, provider, event, detail)"
                          " VALUES(?,?,?,?,?)",
                          (time.strftime("%Y-%m-%d %H:%M:%S"), time.time(),
                           str(provider), str(event), str(detail)[:300]))
        except Exception:
            pass

    def paid_fallback_count(self, since_unix: float, paid: List[str] | None = None,
                            exempt: List[str] | None = None) -> int:
        """窗口内「自动付费降级」消耗次数（付费 Provider 出现在尝试链且非显式请求）。

        口径：fallback_used=1 且 chain_tried 含 "付费provider/…"；排除被护栏拦截的记录
        （error_type=PAID_FALLBACK_BUDGET_EXCEEDED，未消耗上游）；排除 exempt 别名（如 smart）。
        """
        if not self._ok:
            return 0
        paid = paid or ["deepseek"]
        exempt = exempt or ["smart"]
        try:
            with self._conn() as c:
                q = ["SELECT COUNT(*) FROM calls WHERE ts_unix>=? AND fallback_used=1"]
                args: List[Any] = [float(since_unix)]
                q.append("AND (" + " OR ".join("chain_tried LIKE ?" for _ in paid) + ")")
                args += ['%"' + p + '/%' for p in paid]
                q.append("AND COALESCE(error_type,'')!='PAID_FALLBACK_BUDGET_EXCEEDED'")
                if exempt:
                    q.append("AND COALESCE(alias,'') NOT IN (" + ",".join("?" for _ in exempt) + ")")
                    args += exempt
                return int(c.execute(" ".join(q), args).fetchone()[0])
        except Exception:
            return 0

    def circuit_open_count(self, since_unix: float) -> int:
        if not self._ok:
            return 0
        try:
            with self._conn() as c:
                return int(c.execute(
                    "SELECT COUNT(*) FROM circuit_events WHERE ts_unix>=? AND event='open'",
                    (float(since_unix),)).fetchone()[0])
        except Exception:
            return 0

    def metrics_summary(self, since_unix: float) -> Dict[str, Any]:
        """聚合指标（供 /metrics/summary 与 ops_report.py）。不读正文，仅元数据。"""
        out: Dict[str, Any] = {
            "requests": 0, "success": 0, "failed": 0,
            "providers": {}, "fallback": {"count": 0, "rate": 0.0},
            "models": {}, "latency": {"avg_ms": None, "p95_ms": None},
            "error_types": [], "circuit_opens": 0,
            "paid_fallback": {"count": 0, "blocked": 0},
            # v1.6：前缀缓存命中观测（命中 token / 未命中 token / 命中率）
            "cache": {"hit_tokens": 0, "miss_tokens": 0, "hit_rate": None, "reported": 0},
            # v1.7：首 token 延迟（TTFB）分位 —— 与 latency_ms（端到端）分开看
            "ttfb_ms": None,
        }
        if not self._ok:
            return out
        try:
            with self._conn() as c:
                since = float(since_unix)
                total = int(c.execute("SELECT COUNT(*) FROM calls WHERE ts_unix>=?",
                                      (since,)).fetchone()[0])
                ok = int(c.execute("SELECT COUNT(*) FROM calls WHERE ts_unix>=? AND status='ok'",
                                   (since,)).fetchone()[0])
                out["requests"], out["success"], out["failed"] = total, ok, total - ok
                for name, cnt in c.execute(
                        "SELECT COALESCE(provider,'(unrouted)'), COUNT(*) FROM calls"
                        " WHERE ts_unix>=? GROUP BY COALESCE(provider,'(unrouted)')", (since,)):
                    out["providers"][name] = int(cnt)
                for mdl, cnt in c.execute(
                        "SELECT COALESCE(requested_model,'(none)'), COUNT(*) FROM calls"
                        " WHERE ts_unix>=? GROUP BY COALESCE(requested_model,'(none)')"
                        " ORDER BY COUNT(*) DESC", (since,)):
                    out["models"][mdl] = int(cnt)
                fb = int(c.execute("SELECT COUNT(*) FROM calls WHERE ts_unix>=? AND fallback_used=1",
                                   (since,)).fetchone()[0])
                out["fallback"] = {"count": fb, "rate": round(fb / total, 4) if total else 0.0}
                # v1.6：前缀缓存命中聚合（只有上游报了缓存信息的请求才计入）
                try:
                    row = c.execute(
                        "SELECT COUNT(*), SUM(COALESCE(cache_hit_tokens,0)),"
                        " SUM(COALESCE(cache_miss_tokens,0)) FROM calls"
                        " WHERE ts_unix>=? AND cache_hit_tokens IS NOT NULL", (since,)).fetchone()
                    rep, hsum, msum = int(row[0] or 0), int(row[1] or 0), int(row[2] or 0)
                    tot_c = hsum + msum
                    out["cache"] = {
                        "hit_tokens": hsum, "miss_tokens": msum,
                        "hit_rate": (round(hsum / tot_c, 4) if tot_c else None),
                        "reported": rep,
                    }
                except Exception:  # noqa: BLE001 —— 迁移未完成时不影响其它指标
                    pass
                # v1.7：首 token 延迟（TTFB）分位 —— 与端到端 latency_ms 分开看。
                # 端到端时长里 decode 占大头，会把 prefill 占比稀释掉；
                # 只有 TTFB 才能回答"首 token 慢不慢"。
                try:
                    tt = sorted(r[0] for r in c.execute(
                        "SELECT ttfb_ms FROM calls WHERE ts_unix>=? AND ttfb_ms IS NOT NULL"
                        " AND ttfb_ms > 0", (since,)))
                    if tt:
                        def _pct(p: float) -> int:
                            return tt[min(len(tt) - 1, max(0, int(math.ceil(len(tt) * p)) - 1))]
                        out["ttfb_ms"] = {
                            "p50": _pct(0.50), "p90": _pct(0.90), "p95": _pct(0.95),
                            "p99": _pct(0.99), "max": tt[-1], "avg": int(sum(tt) / len(tt)),
                            "n": len(tt),
                        }
                except Exception:  # noqa: BLE001
                    pass
                lat = [r[0] for r in c.execute(
                    "SELECT latency_ms FROM calls WHERE ts_unix>=? AND latency_ms IS NOT NULL",
                    (since,))]
                if lat:
                    lat.sort()
                    idx = min(len(lat) - 1, max(0, int(math.ceil(len(lat) * 0.95)) - 1))
                    out["latency"] = {"avg_ms": int(sum(lat) / len(lat)), "p95_ms": int(lat[idx])}
                for et, cnt in c.execute(
                        "SELECT COALESCE(error_type,'(none)'), COUNT(*) FROM calls"
                        " WHERE ts_unix>=? AND status!='ok' GROUP BY COALESCE(error_type,'(none)')"
                        " ORDER BY COUNT(*) DESC LIMIT 5", (since,)):
                    out["error_types"].append({"type": et, "count": int(cnt)})
                out["circuit_opens"] = self.circuit_open_count(since)
                blocked = int(c.execute(
                    "SELECT COUNT(*) FROM calls WHERE ts_unix>=?"
                    " AND error_type='PAID_FALLBACK_BUDGET_EXCEEDED'", (since,)).fetchone()[0])
                out["paid_fallback"] = {"count": self.paid_fallback_count(since), "blocked": blocked}
        except Exception:
            pass
        return out


class UsageLog:
    """调用记录：一行一请求（JSONL）+ 结构化落库（SQLite）。"""

    def __init__(self, log_dir: Path, sqlite_enabled: bool = True) -> None:
        self.dir = log_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.db: "CallDB | None" = CallDB(self.dir / "calls.db") if sqlite_enabled else None

    def write(self, record: Dict[str, Any]) -> None:
        try:
            rec = dict(record)
            rec["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
            line = scrub(json.dumps(rec, ensure_ascii=False))
            with self._lock:
                with open(self.dir / "usage.jsonl", "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            if self.db is not None:
                self.db.write(rec)
        except Exception:
            pass
