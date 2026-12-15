# -*- coding: utf-8 -*-
"""v1.3 多模型智能调度：单元测试（纯本地：无网络、无外部服务）。

覆盖：TaskClassifier / 评分组件 / Scheduler.select / CallDB 统计与迁移 / Engine.resolve_route。

运行：
  cd <项目根> && PYTHONUTF8=1 .venv/Scripts/python.exe scripts/testkit/test_scheduler_unit.py
"""
from __future__ import annotations

import asyncio
import os
import sqlite3
import sys
import tempfile
import unittest
from logging import getLogger
from pathlib import Path
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ.setdefault("AI_ROUTER_CONFIG", os.path.join(ROOT, "tests", "test-config-scheduler.yaml"))

from app.scheduler import (  # noqa: E402
    Assessment, DEFAULT_ROLE_MAP, Scheduler, ability_match, classify_request, cost_score,
    effective_weights, final_score, health_score, history_score, latency_score, load_score,
)
from app.ulog import CallDB  # noqa: E402
from app.config import load_config  # noqa: E402
from app.core import Engine  # noqa: E402

LOG = getLogger("test-scheduler")


def msg(text: str) -> dict:
    return {"messages": [{"role": "user", "content": text}]}


class TestClassifier(unittest.TestCase):
    """规则分类器：四类规范场景 + 结构信号。"""

    def test_testcase1_rewrite(self):
        a = classify_request(msg("把下面一句话改得更专业：今天天气不错"))
        self.assertEqual(a.task_type, "rewrite")

    def test_testcase2_batch_classification(self):
        a = classify_request(msg("把1000条商品名称分类"))
        self.assertEqual(a.task_type, "classification")
        self.assertGreaterEqual(a.cost_sensitivity, 6)

    def test_testcase3_coding(self):
        a = classify_request(msg("分析这段Python程序为什么发生死锁```def f(): pass```"))
        self.assertIn(a.task_type, ("coding", "debugging"))

    def test_testcase4_reasoning(self):
        a = classify_request(msg("分析一个多Agent系统的架构问题并给出改造方案"))
        self.assertIn(a.task_type, ("reasoning", "planning"))

    def test_explicit_hint_wins(self):
        a = classify_request(msg("你好"), hint="coding")
        self.assertEqual(a.task_type, "coding")
        self.assertTrue(any("显式指定" in r for r in a.reasons))

    def test_tools_signal(self):
        body = {"messages": [{"role": "user", "content": "帮我看下"}],
                "tools": [{"type": "function", "function": {"name": "f"}}]}
        a = classify_request(body)
        self.assertEqual(a.task_type, "tool_call")

    def test_long_context(self):
        body = msg("继续" * 30000)
        a = classify_request(body)
        self.assertEqual(a.task_type, "long_context")
        self.assertGreaterEqual(a.context_level, 8)

    def test_dimensions_in_range(self):
        for txt in ("你好", "分析…", "翻译 this", "把1000条商品名称分类"):
            a = classify_request(msg(txt))
            for v in (a.complexity, a.coding_level, a.reasoning_level, a.context_level,
                      a.cost_sensitivity, a.latency_sensitivity, a.reliability_requirement):
                self.assertTrue(1 <= v <= 10, msg=txt)


    def test_system_prompt_not_polluting(self):
        """回归：Agent 调用携带超大 system 提示词/工具描述时，分类不被污染。"""
        body = {
            "model": "router-auto",
            "messages": [
                {"role": "system", "content": (
                    "你是智能助手，可用 python 写脚本、处理 Excel 表格、SQL 查询、爬虫、"
                    "代码审查、批量分类商品、对账、付款、审计、财务核销。") * 40},
                {"role": "user", "content": "把这句话改得更专业：今天天气不错，适合出去玩"},
            ],
            "tools": [{"type": "function", "function": {"name": "terminal", "parameters": {}}}],
        }
        a = classify_request(body)
        self.assertNotEqual(a.task_type, "coding")   # 不得被系统正文里的"代码/脚本"带偏
        self.assertIn(a.task_type, ("rewrite", "tool_call"))
        self.assertEqual(DEFAULT_ROLE_MAP.get(a.task_type, "fast"), "fast")

    def test_memory_context_not_polluting(self):
        """回归：Hermes 注入到 user 消息尾部的 <memory-context> 不得污染任务分类。"""
        body = {
            "model": "router-auto",
            "messages": [
                {"role": "user", "content": (
                    "帮我看看今天有什么待办事项\n\n"
                    "<memory-context>\n<supermemory-context>\n"
                    "- Fixed preset_alias bug and reviewed python code script in sqlite.\n"
                    "</supermemory-context>\n</memory-context>"
                )},
            ],
            "tools": [{"type": "function", "function": {"name": "todo_list", "parameters": {}}}],
        }
        a = classify_request(body)
        self.assertNotIn(a.task_type, ("debugging", "coding"))
        self.assertEqual(DEFAULT_ROLE_MAP.get(a.task_type, "fast"), "fast")

    def test_multiturn_old_topic_not_sticky(self):
        """回归：多轮对话中前几轮是排障/写代码，新轮次（>=15字）切到日常改写时不应粘滞在 coder。"""
        body = {
            "model": "router-auto",
            "messages": [
                {"role": "user", "content": "这段 python 脚本报错 traceback 死锁了帮我排查 bug"},
                {"role": "assistant", "content": "已修复"},
                {"role": "user", "content": "把下面这段给品牌方的通知措辞改得更专业正式一点"},
            ],
        }
        a = classify_request(body)
        self.assertEqual(a.task_type, "rewrite")

    def test_review_task_classification(self):
        """回归：复核/交叉验证/验算类指令自动归入 review 档位。"""
        a = classify_request(msg("帮我复核一下这份核销对账结果并做交叉验证"))
        self.assertEqual(a.task_type, "review")
        self.assertEqual(DEFAULT_ROLE_MAP.get(a.task_type), "review")


class TestScoringComponents(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.sch = Scheduler(self.cfg, LOG)
        self.gpt = self.sch.profiles["gpt/gpt-codex"]
        self.wb = self.sch.profiles["workbuddy/deepseek-v4.1-flash"]
        self.ds = self.sch.profiles["deepseek/deepseek-flash"]

    def test_ability_coding_prefers_gpt(self):
        a = Assessment(task_type="coding", coding_level=8, reasoning_level=8)
        self.assertGreater(ability_match(self.gpt, a), ability_match(self.wb, a))

    def test_ability_extract_prefers_workbuddy(self):
        a = Assessment(task_type="extract", context_level=4)
        self.assertGreater(ability_match(self.wb, a), ability_match(self.gpt, a))

    def test_history_smoothing(self):
        self.assertAlmostEqual(history_score(None), 0.75)
        good = history_score({"request_count": 20, "success_count": 20})
        bad = history_score({"request_count": 20, "success_count": 2})
        self.assertGreater(good, 0.75)
        self.assertLess(bad, 0.75)

    def test_cost_score(self):
        self.assertAlmostEqual(cost_score({"cost_level": 1}), 1.0)
        self.assertAlmostEqual(cost_score({"cost_level": 10}), 0.0)
        self.assertAlmostEqual(cost_score({"cost_level": 5}), 1 - 4 / 9, places=5)

    def test_latency_score(self):
        self.assertGreater(latency_score({"speed_level": 9}, None),
                           latency_score({"speed_level": 4}, None))
        fast_stats = latency_score({"speed_level": 5}, {"avg_latency_ms": 1000})
        slow_stats = latency_score({"speed_level": 5}, {"avg_latency_ms": 30000})
        self.assertGreater(fast_stats, slow_stats)

    def test_health_score(self):
        self.assertEqual(health_score("ok", "closed"), 1.0)
        self.assertEqual(health_score("ok", "open"), 0.0)
        self.assertAlmostEqual(health_score("ok", "half_open"), 0.4)
        self.assertLess(health_score("down", "closed"), health_score("unknown", "closed"))
        self.assertLess(health_score("ok", "closed", consecutive_failures=3), 0.9)

    def test_load_score(self):
        self.assertEqual(load_score(0), 1.0)
        self.assertGreater(load_score(0), load_score(5))

    def test_weights_default_and_override(self):
        a = Assessment(task_type="coding", complexity=6)
        w = effective_weights("coding", (self.cfg["router"]["scoring"]["weights"]), a, modulate=False)
        self.assertAlmostEqual(sum(w.values()), 1.0, places=5)
        self.assertGreater(w["ability"], w["cost"])
        wb = effective_weights("data_processing", (self.cfg["router"]["scoring"]["weights"]),
                               Assessment(task_type="data_processing", cost_sensitivity=8), modulate=False)
        self.assertGreater(wb["cost"], w["cost"])

    def test_final_score_math(self):
        comps = {"ability": 0.9, "history": 0.8, "latency": 0.5, "cost": 1.0, "health": 1.0, "load": 1.0}
        w = {"ability": 0.4, "history": 0.2, "latency": 0.15, "cost": 0.1, "health": 0.1, "load": 0.05}
        expect = 0.4 * 0.9 + 0.2 * 0.8 + 0.15 * 0.5 + 0.1 * 1.0 + 0.1 * 1.0 + 0.05 * 1.0
        self.assertAlmostEqual(final_score(comps, w), expect, places=6)


class TestSchedulerSelect(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.sch = Scheduler(self.cfg, LOG)
        self.eng = SimpleNamespace(usage=None, circuits=None, health_monitor=None, _inflight={})
        self.sch.bind(self.eng)

    def test_auto_routing_roles(self):
        cases = [
            ("分析这段Python程序为什么发生死锁", "coder", "gpt/"),
            ("把1000条商品名称分类", "cheap", "workbuddy/"),
            ("把下面一句话改得更专业", "fast", "workbuddy/"),
            ("分析一个多Agent系统的架构问题并给出改造方案", "brain", "gpt/"),
        ]
        for text, role, prefix in cases:
            plan = self.sch.select(msg(text), "router-auto", None)
            self.assertTrue(plan["handled"], msg=text)
            self.assertIsNone(plan["error"], msg=text)
            self.assertEqual(plan["role"], role, msg=text)
            self.assertTrue(plan["selected"].startswith(prefix), msg=f"{text} -> {plan['selected']}")

    def test_routing_role_override(self):
        body = msg("说个笑话")
        body["routing"] = {"role": "brain"}
        plan = self.sch.select(body, "router-auto", None)
        self.assertEqual(plan["role"], "brain")
        self.assertTrue(plan["selected"].startswith("gpt/"))

    def test_virtual_role_model(self):
        plan = self.sch.select(msg("说个笑话"), "router-cheap", None)
        self.assertEqual(plan["role"], "cheap")

    def test_unknown_role(self):
        plan = self.sch.select(msg("hi"), "router-auto", None) if False else \
            self.sch.select(msg("hi"), "router-nosuch", None)
        self.assertIsNotNone(plan["error"])
        self.assertEqual(plan["error"]["code"], "unknown_role")

    def test_tools_excludes_gpt(self):
        body = msg("写个函数处理数据")
        body["tools"] = [{"type": "function", "function": {"name": "f"}}]
        plan = self.sch.select(body, "router-coder", None)
        self.assertNotIn("gpt/gpt-codex", plan["hops"])
        self.assertTrue(any("tools" in r for r in plan["reasons"]))

    def test_json_excludes_gpt(self):
        body = msg("把这段内容整理成结构化 JSON")
        body["response_format"] = {"type": "json_object"}
        plan = self.sch.select(body, "router-coder", None)
        self.assertNotIn("gpt/gpt-codex", plan["hops"])
        self.assertTrue(any("response_format" in r for r in plan["reasons"]))

    def test_debug_payload(self):
        plan = self.sch.select(msg("分析这段Python程序为什么发生死锁"), "router-auto", None)
        d = self.sch.build_debug(plan, "router-auto")
        for k in ("task_type", "complexity", "selected_role", "selected_model",
                  "candidate_scores", "reason", "weights"):
            self.assertIn(k, d)

    def test_estimate_cost(self):
        u = {"prompt_tokens": 1000, "completion_tokens": 500}
        self.assertEqual(self.sch.estimate_cost("workbuddy/deepseek-v4.1-flash", u), 0.0)
        self.assertIsNone(self.sch.estimate_cost("deepseek/deepseek-flash", u))  # 单价未配置 → None
        self.assertIsNone(self.sch.estimate_cost("no/such", u))

    def test_disabled_profile_excluded(self):
        self.sch.profiles["gpt/gpt-codex"]["enabled"] = False
        plan = self.sch.select(msg("分析这段Python程序为什么发生死锁"), "router-coder", None)
        self.assertNotIn("gpt/gpt-codex", plan["hops"])
        self.assertTrue(plan["selected"].startswith("workbuddy/"))


class TestCallDB(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="airouter-test-", ignore_cleanup_errors=True)
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def _db(self):
        return CallDB(Path(os.path.join(self.dir, "calls.db")))

    def _rec(self, model="workbuddy/deepseek-v4.1-flash", status="ok", task="coding", lat=1200, cost=0.0):
        return {"request_id": "r1", "ts": "2026-09-25 13:00:00", "model_requested": "router-auto",
                "model_used": model.split("/", 1)[1], "provider_used": model.split("/", 1)[0],
                "chain_tried": [model], "attempts": 1, "latency_ms": lat, "status": status,
                "stream": False, "fallback_used": False, "retry_count": 0,
                "task_type": task, "role": "coder", "complexity": 6, "estimated_cost": cost,
                "alias": None, "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}

    def test_write_and_stats(self):
        db = self._db()
        self.assertTrue(db._ok)
        db.write(self._rec())
        db.write(self._rec(status="ok"))
        db.write(self._rec(status="error", lat=800))
        s = db.model_stats_get("workbuddy/deepseek-v4.1-flash")
        self.assertEqual(s["request_count"], 3)
        self.assertEqual(s["success_count"], 2)
        self.assertAlmostEqual(s["success_rate"], 2 / 3, places=3)
        st = db.model_stats_get("workbuddy/deepseek-v4.1-flash", "coding")
        self.assertEqual(st["request_count"], 3)
        # calls 表新列已写入
        with sqlite3.connect(os.path.join(self.dir, "calls.db")) as c:
            row = c.execute("SELECT task_type, role, complexity, estimated_cost FROM calls LIMIT 1").fetchone()
        self.assertEqual(row[0], "coding")
        self.assertEqual(row[2], 6)

    def test_p95_and_arena(self):
        db = self._db()
        for i in range(10):
            db.write(self._rec(lat=100 * (i + 1)))
        n = db.p95_refresh()
        self.assertGreaterEqual(n, 1)
        s = db.model_stats_get("workbuddy/deepseek-v4.1-flash")
        self.assertIsNotNone(s["p95_latency_ms"])
        self.assertGreaterEqual(s["p95_latency_ms"], 900)
        db.record_arena({"request_id": "r1", "primary_model": "workbuddy/x", "alt_model": "gpt/y",
                         "primary_ok": True, "alt_ok": True, "task_type": "coding"})
        with sqlite3.connect(os.path.join(self.dir, "calls.db")) as c:
            row = c.execute("SELECT quality_score FROM arena_results LIMIT 1").fetchone()
        self.assertIsNone(row[0])  # 不伪造质量分：恒 NULL

    def test_migration_from_legacy_schema(self):
        # 先造一个旧版 18 列 schema 的库，再走 v1.3 迁移路径
        legacy = sqlite3.connect(os.path.join(self.dir, "calls.db"))
        legacy.execute(
            "CREATE TABLE calls(id INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT, ts TEXT, ts_unix REAL,"
            " requested_model TEXT, resolved_model TEXT, provider TEXT, latency_ms INTEGER, status TEXT,"
            " stream INTEGER, fallback_used INTEGER, retry_count INTEGER, error_type TEXT,"
            " prompt_tokens INTEGER, completion_tokens INTEGER, total_tokens INTEGER, credit REAL,"
            " alias TEXT, chain_tried TEXT)")
        legacy.execute("INSERT INTO calls(request_id, ts, resolved_model, status) VALUES('old','t','m','ok')")
        legacy.commit()
        legacy.close()
        db = self._db()
        db.write(self._rec())
        with sqlite3.connect(os.path.join(self.dir, "calls.db")) as c:
            total = c.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
            cols = [r[1] for r in c.execute("PRAGMA table_info(calls)")]
        self.assertEqual(total, 2)  # 旧数据保留 + 新写入
        for col in ("task_type", "role", "complexity", "estimated_cost"):
            self.assertIn(col, cols)


class FakeCircuits:
    def __init__(self, states=None):
        self.states = states or {}

    def snapshot(self):
        return self.states


class TestEngineResolveRoute(unittest.TestCase):
    """Engine.resolve_route：旧路径不变 + 新路径接入 + strict_mode。"""

    def setUp(self):
        self.cfg = load_config()
        self.cfg.setdefault("providers", {})
        self.usage = SimpleNamespace(db=None)
        self.engine = Engine(self.cfg, LOG, self.usage)

    def tearDown(self):
        try:
            asyncio.run(self.engine.client.aclose())
        except Exception:  # noqa: BLE001
            pass
        asyncio.set_event_loop(None)

    def test_legacy_path_unchanged(self):
        legacy = self.engine.resolve("fast-free")
        routed = self.engine.resolve_route({"model": "fast-free", "messages": []})
        self.assertEqual([f"{h.provider}/{h.model}" for h in routed["hops"]],
                         [f"{h.provider}/{h.model}" for h in legacy["hops"]])
        self.assertIsNone(routed["role"])
        self.assertIsNotNone(routed["task_type"])  # 分类元数据附带（统计用）

    def test_router_auto(self):
        routed = self.engine.resolve_route({"model": "router-auto", "messages": [
            {"role": "user", "content": "分析这段Python程序为什么发生死锁"}]})
        hops = [f"{h.provider}/{h.model}" for h in routed["hops"]]
        self.assertEqual(hops[0], "gpt/gpt-codex")
        self.assertEqual(routed["role"], "coder")
        self.assertIsNotNone(routed["debug"])

    def test_routing_model_override(self):
        routed = self.engine.resolve_route({"model": "fast-free",
                                            "routing": {"model": "deepseek/deepseek-flash"},
                                            "messages": [{"role": "user", "content": "hi"}]})
        hops = [f"{h.provider}/{h.model}" for h in routed["hops"]]
        self.assertEqual(hops, ["deepseek/deepseek-flash"])

    def test_strict_mode_circuit_open_fails(self):
        self.cfg["router"]["strict_mode"] = True
        engine = Engine(self.cfg, LOG, self.usage)
        engine.circuits = FakeCircuits({"gpt": {"state": "open"}})
        routed = engine.resolve_route({"model": "fast-free",
                                       "routing": {"model": "gpt/gpt-codex"},
                                       "messages": [{"role": "user", "content": "hi"}]})
        self.assertIsNotNone(routed["error"])
        self.assertEqual(routed["error"]["code"], "circuit_open_strict")
        asyncio.run(engine.client.aclose())

    def test_unknown_router_error_passthrough(self):
        routed = self.engine.resolve_route({"model": "router-nope", "messages": []})
        # router-nope 不是合法虚拟模型：走旧解析 → unknown
        self.assertTrue(routed["unknown"])

    def test_resolve_route_never_raises(self):
        for bad in ({"model": "router-auto", "messages": "not-a-list"}, {"model": None},
                    {"model": "router-coder", "routing": "not-a-dict", "messages": []}):
            routed = self.engine.resolve_route(bad)
            self.assertIn("hops", routed)


ABIL = {"reasoning": 9, "coding": 8, "writing": 8, "extract": 8, "tool_use": 8, "long_context": 8}
PIN_CFG = {
    "router": {"enabled": True},
    "model_profiles": {
        # 付费旗舰：能力同档但成本高、速度慢（打分会输给免费，pin 必须能压住）
        "zai/glm-5.3": {"abilities": dict(ABIL), "cost_level": 5, "speed_level": 5,
                        "supports_tools": True, "supports_json": True, "enabled": True},
        "workbuddy/step-5-preview": {"abilities": dict(ABIL), "cost_level": 1, "speed_level": 9,
                                     "supports_tools": True, "supports_json": False, "enabled": True},
    },
    "roles": {
        "brain": {"pin_primary": True, "primary": "zai/glm-5.3",
                  "fallback": ["workbuddy/step-5-preview"]},
        "fast": {"primary": "workbuddy/step-5-preview", "fallback": ["zai/glm-5.3"]},
    },
}

PIN_CFG_GPT = {
    "router": {"enabled": True},
    "model_profiles": {
        # 被协议排除的首选（无 tools 通道）
        "gpt/gpt-codex": {"abilities": dict(ABIL, reasoning=10), "cost_level": 3, "speed_level": 5,
                          "supports_tools": False, "supports_json": False, "enabled": True},
        "zai/glm-5.3": {"abilities": dict(ABIL), "cost_level": 5, "speed_level": 5,
                        "supports_tools": True, "supports_json": True, "enabled": True},
    },
    "roles": {
        "brain": {"pin_primary": True, "primary": "gpt/gpt-codex",
                  "fallback": ["zai/glm-5.3"]},
    },
}


class _FakeCircuits:
    def __init__(self, open_states):
        self._s = open_states

    def snapshot(self):
        return self._s


class _FakeEngineOpen:
    circuits = None  # 占位，实例级赋值

    def __init__(self):
        self.circuits = _FakeCircuits({"zai": {"state": "open"}})


class TestPinPrimary(unittest.TestCase):
    """v1.5.1：pin_primary —— 质量优先角色锁定配置顺序首选；打分只排降级链。"""

    def test_pin_locks_paid_flagship_over_scoring_winner(self):
        s = Scheduler(PIN_CFG)
        plan = s.select(msg("分析投券ROI测算方案要点"), "router-brain")
        # 无 pin 时免费 step-5 会靠 cost/speed 胜出；pin 后必须锁付费旗舰
        self.assertEqual(plan["selected"], "zai/glm-5.3")
        self.assertEqual(plan["hops"][0], "zai/glm-5.3")
        self.assertIn("workbuddy/step-5-preview", plan["hops"])
        self.assertTrue(any("pin_primary" in r for r in plan["reasons"]))

    def test_pin_falls_to_next_when_primary_excluded_by_protocol(self):
        s = Scheduler(PIN_CFG_GPT)
        # 带 tools：gpt-codex 被协议排除 → pin 顺位落到 zai/glm-5.3
        body = {"messages": [{"role": "user", "content": "分析方案"}],
                "tools": [{"type": "function", "function": {"name": "t", "parameters": {}}}]}
        plan = s.select(body, "router-brain")
        self.assertEqual(plan["selected"], "zai/glm-5.3")
        # 无 tools：gpt-codex 可上场 → pin 锁 gpt（订阅内 0 边际成本）
        plan2 = s.select(msg("分析方案"), "router-brain")
        self.assertEqual(plan2["selected"], "gpt/gpt-codex")

    def test_no_pin_keeps_score_behavior(self):
        s = Scheduler(PIN_CFG)
        plan = s.select(msg("改写下这句话"), "router-fast")
        # fast 未开 pin：免费高速模型按评分胜出（性价比行为不变）
        self.assertEqual(plan["selected"], "workbuddy/step-5-preview")
        self.assertFalse(any("pin_primary" in r for r in plan["reasons"]))

    def test_pin_skipped_when_provider_circuit_open(self):
        s = Scheduler(PIN_CFG)
        s.engine = _FakeEngineOpen()
        plan = s.select(msg("分析投券ROI测算方案要点"), "router-brain")
        # 首选 provider 熔断 → 放弃锁定，回评分序（免费模型接管）
        self.assertEqual(plan["selected"], "workbuddy/step-5-preview")
        self.assertTrue(any("pin 跳过首选" in r for r in plan["reasons"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
