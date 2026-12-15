# -*- coding: utf-8 -*-
"""v1.4 Jev 档位判断：单元/集成测试（不碰生产 8890，不走真实网络）

覆盖：
  1. 规则不确定时是否问 Jev（mode=weak）
  2. 规则确定时是否【不】问 Jev（省延迟）
  3. mode=always 是否每条都问
  4. 显式 routing.role / router-<role> 是否【不】被覆盖（显式意图优先）
  5. enabled=false / mode=off 是否完全不调用
  6. Jev 超时 / 报错 / HTTP 非 200 / 非法档位 / 低置信 → 是否静默回落规则档位
  7. 出境 state 是否脱敏（证件/银行卡/电话/邮箱/wxid 抹掉，数量词保留）
  8. 档位覆盖是否真的改变选中模型

用例消息的两个基准（均由实测确定，避免"断言恒真"的假通过）：
  NEUTRAL = 够长（> min_chars=12）但【无关键词命中】→ 规则不确定 → 应问 Jev
  CODING  = 关键词命中且领先（top=8 second=3）→ 规则确定 → 不应问 Jev

踩坑记录：初版用例拿「你好」当"规则不确定"样本，但它只有 2 字，被 advisor 的
min_chars=12 挡在发请求之前 → 6 个用例假失败。「短消息不问 Jev」是正确行为，
错的是用例本身。

运行：.venv\\Scripts\\python.exe scripts\\testkit\\test_jev_role.py
"""
import asyncio
import os
import sys
import unittest

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)

import yaml  # noqa: E402

from app.core import Engine  # noqa: E402
from app.jev_role import JevRoleAdvisor, mask_pii, user_snippet, build_questions  # noqa: E402
from app.scheduler import classify_request  # noqa: E402

NEUTRAL = "今天天气还不错呢适合出去走走"              # 14 字，kw_top=0 → 规则不确定
CODING = "写个python脚本把出货明细按条码汇总成Excel"    # kw_top=8 second=3 → 规则确定


class _Log:
    def __init__(self):
        self.warnings = []

    def info(self, *a, **k):
        pass

    def warning(self, *a, **k):
        self.warnings.append(a)

    def error(self, *a, **k):
        pass


class _Usage:
    db = None

    def write(self, *a, **k):
        pass


class FakeResp:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


def jev_ok(choice, conf=1.0, cost=1.8e-05):
    return {"model": "typesafe/jev-1.13-20260917",
            "answers": {"role": {"type": "choice", "choice": choice,
                                 "probabilities": {choice: conf}, "confidence": conf}},
            "usage": {"input_tokens": 400, "output_tokens": 40, "cost": cost},
            "provider": "TypeSafe"}


class FakeClient:
    """替身：记录出站请求，返回预设结果或抛异常。绝不走网络。"""

    def __init__(self, resp=None, status=200, exc=None):
        self.calls = []
        self._resp = resp
        self._status = status
        self._exc = exc

    async def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        if self._exc:
            raise self._exc
        return FakeResp(self._status, self._resp)

    async def aclose(self):
        pass


def load_cfg():
    with open(os.path.join(PROJ, "tests", "test-config-scheduler.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def build(mode="weak", resp=None, status=200, exc=None, enabled=True):
    cfg = load_cfg()
    cfg["router"]["classifier"]["jev"]["mode"] = mode
    cfg["router"]["classifier"]["jev"]["enabled"] = enabled
    # 关键：清空 log_file。否则单测会通过真实配置把留痕写进
    # logs/jev_router.jsonl（生产判断日志），污染真实数据。
    cfg["router"]["classifier"]["jev"]["log_file"] = ""
    cfg["router"]["classifier"]["jev"]["api_key"] = "test-mock-key"
    log = _Log()
    eng = Engine(cfg, log, _Usage())
    cli = FakeClient(resp=resp, status=status, exc=exc)
    eng.client = cli
    return eng, cli, log


def route(eng, body):
    return asyncio.run(eng.resolve_route_async(body))


def msg(text, **extra):
    b = {"model": "router-auto", "messages": [{"role": "user", "content": text}]}
    b.update(extra)
    return b


class TestPrerequisites(unittest.TestCase):
    """先钉住用例基准，防止后续改动让断言退化成恒真。"""

    def test_neutral_is_rule_unsure(self):
        a = classify_request({"messages": [{"role": "user", "content": NEUTRAL}]})
        self.assertEqual(a.kw_top, 0, "NEUTRAL 不应命中任何关键词")
        self.assertFalse(a.rule_confident(2), "NEUTRAL 应判为规则不确定")
        self.assertGreaterEqual(len(NEUTRAL), 12, "NEUTRAL 必须超过 min_chars")

    def test_coding_is_rule_sure(self):
        a = classify_request({"messages": [{"role": "user", "content": CODING}]})
        self.assertTrue(a.rule_confident(2), "CODING 应判为规则确定")


class TestJevTrigger(unittest.TestCase):
    """触发条件：该问才问，不该问绝不多花 630ms。"""

    def test_weak_asks_jev_when_rule_unsure(self):
        eng, cli, _ = build(resp=jev_ok("brain"))
        out = route(eng, msg(NEUTRAL))
        self.assertEqual(len(cli.calls), 1, "规则不确定时应调用 Jev")
        self.assertEqual(out["role"], "brain", "Jev 档位应生效")
        self.assertEqual(out["plan"]["override"], "jev")

    def test_weak_skips_jev_when_rule_sure(self):
        eng, cli, _ = build(resp=jev_ok("brain"))
        out = route(eng, msg(CODING))
        self.assertEqual(len(cli.calls), 0, "规则确定时不应调用 Jev（省延迟）")
        self.assertEqual(out["role"], "coder")

    def test_always_asks_even_when_rule_sure(self):
        eng, cli, _ = build(mode="always", resp=jev_ok("brain"))
        out = route(eng, msg(CODING))
        self.assertEqual(len(cli.calls), 1, "mode=always 应每条都问")
        self.assertEqual(out["role"], "brain")

    def test_explicit_routing_role_not_overridden(self):
        eng, cli, _ = build(resp=jev_ok("brain"))
        out = route(eng, msg(NEUTRAL, routing={"role": "cheap"}))
        self.assertEqual(len(cli.calls), 0, "显式 routing.role 不应触发 Jev")
        self.assertEqual(out["role"], "cheap", "显式档位优先，不得被 Jev 覆盖")

    def test_router_role_model_not_overridden(self):
        eng, cli, _ = build(resp=jev_ok("brain"))
        out = route(eng, {"model": "router-cheap",
                          "messages": [{"role": "user", "content": NEUTRAL}]})
        self.assertEqual(len(cli.calls), 0, "router-<role> 显式档位不应触发 Jev")
        self.assertEqual(out["role"], "cheap")

    def test_disabled_never_calls(self):
        eng, cli, _ = build(resp=jev_ok("brain"), enabled=False)
        route(eng, msg(NEUTRAL))
        self.assertEqual(len(cli.calls), 0, "未启用时不得调用 Jev")

    def test_mode_off_never_calls(self):
        eng, cli, _ = build(mode="off", resp=jev_ok("brain"))
        route(eng, msg(NEUTRAL))
        self.assertEqual(len(cli.calls), 0)

    def test_non_router_model_not_asked(self):
        eng, cli, _ = build(resp=jev_ok("brain"))
        out = route(eng, {"model": "fast-free",
                          "messages": [{"role": "user", "content": NEUTRAL}]})
        self.assertEqual(len(cli.calls), 0, "非 router-auto 请求不应触发 Jev")
        self.assertEqual(out["alias"], "fast-free")

    def test_short_message_skipped(self):
        eng, cli, _ = build(resp=jev_ok("brain"))
        out = route(eng, msg("在"))
        self.assertEqual(len(cli.calls), 0, "用户消息过短应跳过（min_chars）")
        self.assertEqual(out["role"], "fast")


class TestJevFallback(unittest.TestCase):
    """回落纪律：任何异常都不得影响路由，也不得阻断请求。"""

    def _route_and_assert(self, eng, cli):
        out = route(eng, msg(NEUTRAL))
        self.assertEqual(len(cli.calls), 1, "应确实尝试过调用 Jev")
        self.assertTrue(out["hops"], "回落路径仍必须产出可用 hop")
        self.assertEqual(out["role"], "fast", "Jev 不可用时应回落规则档位 fast")
        return out

    def test_timeout_falls_back(self):
        eng, cli, _ = build(resp=None, exc=TimeoutError("read timeout"))
        self._route_and_assert(eng, cli)

    def test_network_error_falls_back(self):
        eng, cli, _ = build(resp=None, exc=ConnectionError("connection refused"))
        self._route_and_assert(eng, cli)

    def test_http_500_falls_back(self):
        eng, cli, _ = build(status=500, resp={"error": "boom"})
        self._route_and_assert(eng, cli)

    def test_http_401_falls_back(self):
        eng, cli, _ = build(status=401, resp={"error": "no auth"})
        self._route_and_assert(eng, cli)

    def test_empty_answers_falls_back(self):
        eng, cli, _ = build(resp={})          # 无 answers 字段
        self._route_and_assert(eng, cli)

    def test_invalid_choice_falls_back(self):
        eng, cli, _ = build(resp=jev_ok("nonexistent_role"))
        self._route_and_assert(eng, cli)

    def test_low_confidence_falls_back(self):
        eng, cli, _ = build(resp=jev_ok("brain", conf=0.3))
        self._route_and_assert(eng, cli)

    def test_low_confidence_boundary_accepted(self):
        eng, cli, _ = build(resp=jev_ok("brain", conf=0.61))
        out = route(eng, msg(NEUTRAL))
        self.assertEqual(len(cli.calls), 1)
        self.assertEqual(out["role"], "brain", "刚好高于阈值应采纳")

    def test_fallback_never_raises(self):
        """最恶劣情况：Jev 抛未知异常，路由仍必须返回（不得把异常漏给调用方）。"""
        eng, cli, log = build(resp=None, exc=RuntimeError("unexpected"))
        out = route(eng, msg(NEUTRAL))
        self.assertTrue(out["hops"])


class TestJevMasking(unittest.TestCase):
    """出境脱敏：抹直接标识，保留数量词（数量词是档位判断信号）。"""

    def test_mask_direct_identifiers(self):
        t = ("联系张大超 13812345678，身份证 440101199001011234，"
             "卡号 6222021234567890123，邮箱 a.b@c.com，wxid_abc123")
        m, hits = mask_pii(t)
        for bad in ("13812345678", "440101199001011234", "6222021234567890123",
                    "a.b@c.com", "wxid_abc123"):
            self.assertNotIn(bad, m, "直接标识必须被抹掉：%s" % bad)
        self.assertTrue(hits, "应记录命中统计")
        self.assertIn("张大超", m, "人名不抹（非本模块职责，且保留有助判断）")

    def test_mask_keeps_quantities(self):
        """数量词必须保留：抹掉会让「2万条 → 走 cheap」这个判断失效。"""
        for t in ("把这批2万条销售记录逐条结构化", "处理这500个SKU的价格数据",
                  "帮我处理1000条商品"):
            m, _ = mask_pii(t)
            self.assertEqual(m, t, "数量词不应被脱敏：%s" % t)

    def test_outbound_state_is_masked(self):
        eng, cli, _ = build(resp=jev_ok("cheap"))
        route(eng, msg("帮我把客户张大超13812345678的1万条订单汇总一下"))
        self.assertEqual(len(cli.calls), 1)
        state = cli.calls[0]["json"]["state"]
        self.assertNotIn("13812345678", state, "出站 state 不得含明文电话")
        self.assertIn("1万条", state, "出站 state 应保留数量词")

    def test_state_is_capped(self):
        eng, cli, _ = build(resp=jev_ok("fast"))
        route(eng, msg("填充内容" * 2000))
        state = cli.calls[0]["json"]["state"]
        self.assertLessEqual(len(state), 1300, "出境 state 应受 max_state_chars 约束")

    def test_outbound_headers_have_auth(self):
        eng, cli, _ = build(resp=jev_ok("fast"))
        route(eng, msg(NEUTRAL))
        h = cli.calls[0]["headers"]
        self.assertTrue(str(h.get("Authorization", "")).startswith("Bearer "),
                        "出站应带 Bearer 鉴权头")

    def test_question_shape_is_valid(self):
        """choice 的 criteria 必须是对象（数组会 400），且只问 1 个问题。"""
        q = build_questions({"brain": {"description": "复杂推理"},
                             "fast": {"description": "简单问答"}}, ["brain", "fast"])
        self.assertEqual(list(q.keys()), ["role"])
        self.assertIsInstance(q["role"]["criteria"], dict)
        self.assertEqual(set(q["role"]["criteria"]), {"brain", "fast"})


class TestJevEffect(unittest.TestCase):
    """档位覆盖必须真的改变选中模型（否则等于没接）。"""

    def test_override_changes_selected_model(self):
        eng, cli, _ = build(resp=jev_ok("brain"))
        out = route(eng, msg(NEUTRAL))
        self.assertEqual(out["role"], "brain")
        self.assertEqual(out["hops"][0].provider, "gpt", "brain 档主选 gpt/gpt-codex")

    def test_override_to_coder_routes_to_coder(self):
        eng, cli, _ = build(resp=jev_ok("coder"))
        out = route(eng, msg(NEUTRAL))
        self.assertEqual(out["role"], "coder")

    def test_override_to_cheap_routes_to_cheap(self):
        eng, cli, _ = build(resp=jev_ok("cheap"))
        out = route(eng, msg(NEUTRAL))
        self.assertEqual(out["role"], "cheap")

    def test_jev_info_exposed_in_debug(self):
        eng, cli, _ = build(resp=jev_ok("cheap"))
        out = route(eng, msg(NEUTRAL))
        dbg = out.get("debug") or {}
        jev = dbg.get("jev")
        self.assertIsNotNone(jev, "debug 应暴露 Jev 判断信息（可核验）")
        self.assertEqual(jev.get("role"), "cheap")
        self.assertIn("rule_role", jev, "应记录规则原判档位（便于对照）")

    def test_rule_kw_scores_exposed(self):
        eng, cli, _ = build(resp=jev_ok("fast"))
        out = route(eng, msg(NEUTRAL))
        dbg = out.get("debug") or {}
        self.assertEqual((dbg.get("rule_keyword_scores") or {}).get("top"), 0)
        self.assertEqual(dbg.get("role_source"), "jev")

    def test_role_source_is_jev_also_when_jev_confirms_rule(self):
        """Jev 判成与规则相同档位时，role_source 仍须是 jev，不能退回 auto。

        否则 debug 会出现"Jev 明明看过、却显示没人问过"的假象，
        排查时无法判断一次路由到底有没有走判断层。
        """
        eng, cli, _ = build(resp=jev_ok("fast"))
        out = route(eng, msg(NEUTRAL))
        dbg = out.get("debug") or {}
        self.assertEqual(dbg.get("selected_role"), "fast")
        self.assertEqual(dbg.get("role_source"), "jev", "确认分支也要记 jev")
        self.assertEqual((dbg.get("jev") or {}).get("role"), "fast")
        self.assertTrue(any("确认" in r for r in (dbg.get("reason") or [])),
                        "原因里应能区分「Jev 确认」与「Jev 覆盖」")


class TestAdvisorDirect(unittest.TestCase):
    """advisor 自身行为（不经 Engine）。"""

    def _adv(self):
        return JevRoleAdvisor({"mode": "weak",
                               "api_key": "test-mock-key",
                               "log_file": ""}, _Log())

    def test_bad_choice_reported_as_fallback(self):
        adv = self._adv()
        cli = FakeClient(resp={"answers": {"role": {"choice": "NOPE", "confidence": 1}}})
        info = asyncio.run(adv.decide(
            cli, {"messages": [{"role": "user", "content": NEUTRAL}]},
            {"brain": {"description": "推理"}}, "fast"))
        self.assertIsNotNone(info, "有效 HTTP 响应应返回 info（哪怕档位非法）")
        self.assertIsNone(info["role"])
        self.assertTrue(info["fell_back"])

    def test_low_confidence_zeroes_role(self):
        adv = self._adv()
        cli = FakeClient(resp=jev_ok("brain", conf=0.2))
        info = asyncio.run(adv.decide(
            cli, {"messages": [{"role": "user", "content": NEUTRAL}]},
            {"brain": {"description": "推理"}, "fast": {"description": "简单"}}, "fast"))
        self.assertIsNone(info["role"])
        self.assertTrue(info["fell_back"])

    def test_user_snippet_uses_user_messages_only(self):
        body = {"messages": [
            {"role": "system", "content": "SYSTEM-SHOULD-NOT-APPEAR" * 10},
            {"role": "user", "content": "用户正文甲"},
            {"role": "assistant", "content": "回复乙"},
            {"role": "user", "content": "用户正文丙"},
        ]}
        s = user_snippet(body)
        self.assertNotIn("SYSTEM-SHOULD-NOT-APPEAR", s, "system 提示词不得进入判断 state")
        self.assertNotIn("回复乙", s, "assistant 消息不得进入判断 state")
        self.assertIn("用户正文甲", s)
        self.assertIn("用户正文丙", s)

    def test_no_key_disables_advisor(self):
        adv = JevRoleAdvisor({"mode": "weak", "api_key_file": "C:/nonexistent/.env"}, _Log())
        self.assertFalse(adv.enabled(), "取不到密钥应视为不可用")


if __name__ == "__main__":
    unittest.main(verbosity=2)
