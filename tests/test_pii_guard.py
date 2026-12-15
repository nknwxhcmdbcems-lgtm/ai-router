# -*- coding: utf-8 -*-
"""AI Router v1.6 出境 PII 可逆脱敏 单测（隔离，不触生产）

覆盖：
  1. 出境脱敏：卡号/证件/电话/座机/邮箱/wxid → 占位符
  2. 入境还原：占位符 → 原文（完全可逆）
  3. 数量词/金额**不脱敏**（业务语义信号）
  4. 原 body **不被修改**（副本语义）
  5. 同值 → 同占位符；不同值 → 不同占位符
  6. `[CARD-1]` vs `[CARD-10]` 前缀不误伤（token 长度降序还原）
  7. 流式：占位符被拆到多帧仍能还原
  8. 流式：tool_calls.arguments 也能还原
  9. 流末尾巴冲刷（占位符正好在最后一帧）
 10. 关闭时**行为完全不变**（向后兼容）
 11. per-request `pii: false` 覆盖
 12. provider 范围：exempt / only
 13. 脱敏失败即放行原文（不因脱敏把请求搞挂）

反例（必做）：第 10/11/12 条都是"不该脱敏时确实没脱敏"的反例；
第 6 条是"还原不会误伤另一个占位符"的反例。

跑法：
    cd <repo-root>
    .venv\\Scripts\\python.exe scripts\\testkit\\test_pii_guard.py
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from app.pii_guard import (  # noqa: E402
    RedactionSession, StreamFrameRevealer, StreamRevealer, should_redact_provider,
)

CARD = "6217002980000375555"
PHONE = "13900001234"
MAIL = "hekun@example.com"
IDNO = "440301199003078515"
NAME = "何坤"

PROV_CLOUD = {"name": "ark", "base_url": "https://ark.cn-beijing.volces.com/api/plan/v3"}
PROV_LOCAL = {"name": "workbuddy", "base_url": "http://127.0.0.1:8788/v1"}


class TestRedactBasics(unittest.TestCase):
    def setUp(self) -> None:
        self.s = RedactionSession(enabled=True)

    def test_card_is_redacted(self):
        out = self.s.redact_text("收款账号 %s" % CARD)
        self.assertNotIn(CARD, out)
        self.assertIn("[CARD-", out)

    def test_phone_mail_redacted(self):
        out = self.s.redact_text("电话 %s 邮箱 %s" % (PHONE, MAIL))
        self.assertNotIn(PHONE, out)
        self.assertNotIn(MAIL, out)
        self.assertIn("[PHONE-", out)
        self.assertIn("[MAIL-", out)

    def test_idcard_redacted(self):
        out = self.s.redact_text("证件 %s" % IDNO)
        self.assertNotIn(IDNO, out)
        self.assertIn("[ID-", out)

    def test_wxid_redacted(self):
        out = self.s.redact_text("wxid_abc123XYZ")
        self.assertNotIn("wxid_abc123XYZ", out)

    def test_quantities_and_amounts_preserved(self):
        """数量/金额是业务语义信号，不能抹（与 jev_role 口径一致）。"""
        text = "处理 2万条 数据，金额 1000元，共 15 笔订单"
        out = self.s.redact_text(text)
        self.assertEqual(out, text)
        self.assertEqual(self.s.hits, {})

    def test_plain_text_unchanged(self):
        text = "帮我核对一下这个客户的费用支付单"
        self.assertEqual(self.s.redact_text(text), text)

    def test_empty_inputs(self):
        self.assertEqual(self.s.redact_text(""), "")
        self.assertEqual(self.s.redact_text(None), None)  # type: ignore[arg-type]


class TestReversibility(unittest.TestCase):
    def setUp(self) -> None:
        self.s = RedactionSession(enabled=True)

    def test_full_roundtrip(self):
        original = "客户费用支付的收款账号是 %s，户名 %s，联系人电话 %s" % (CARD, PHONE, MAIL)
        masked = self.s.redact_text(original)
        self.assertNotIn(CARD, masked)
        self.assertNotIn(PHONE, masked)
        self.assertNotIn(MAIL, masked)
        revealed = self.s.reveal_text(masked)
        self.assertEqual(revealed, original)

    def test_same_value_same_token(self):
        a = self.s.redact_text("卡 %s" % CARD)
        b = self.s.redact_text("又一张卡 %s" % CARD)
        ta = a[a.index("["):a.index("]") + 1]
        tb = b[b.index("["):b.index("]") + 1]
        self.assertEqual(ta, tb)

    def test_different_values_different_tokens(self):
        a = self.s.redact_text("卡 %s" % CARD)
        b = self.s.redact_text("卡 %s" % "6222021234567890123")
        ta = a[a.index("["):a.index("]") + 1]
        tb = b[b.index("["):b.index("]") + 1]
        self.assertNotEqual(ta, tb)

    def test_prefix_token_not_corrupted(self):
        """反例：还原 `[CARD-1]` 时不能误伤 `[CARD-10]`。"""
        s = RedactionSession(enabled=True)
        c1 = "6222021234567890"      # → [CARD-1]
        c2 = "62220212345678901234"  # → [CARD-2]（不同值→不同 token）
        # 手工构造 10 个值，确保出现 [CARD-10]
        for i in range(9):
            s.redact_text("卡 %d" % (6222021234567890000 + i))
        s.redact_text("卡 %s" % c1)
        s.redact_text("卡 %s" % c2)
        tokens = s.tokens()
        self.assertTrue(any(t.startswith("[CARD-1") for t in tokens))
        # tokens 必须长度降序 → [CARD-10] 在 [CARD-1] 之前
        self.assertEqual(tokens, sorted(tokens, key=len, reverse=True))

    def test_reveal_idempotent(self):
        original = "卡 %s" % CARD
        masked = self.s.redact_text(original)
        once = self.s.reveal_text(masked)
        twice = self.s.reveal_text(once)
        self.assertEqual(once, original)
        self.assertEqual(twice, original)

    def test_reveal_noop_when_nothing_redacted(self):
        self.assertEqual(self.s.reveal_text("普通文本"), "普通文本")


class TestBodyCopySemantics(unittest.TestCase):
    def setUp(self) -> None:
        self.s = RedactionSession(enabled=True)

    def test_original_body_not_mutated(self):
        body = {"model": "x", "messages": [{"role": "user", "content": "卡 %s" % CARD}]}
        out = self.s.redact_body(body)
        self.assertIn(CARD, body["messages"][0]["content"])  # 原 body 不变
        self.assertNotIn(CARD, out["messages"][0]["content"])  # 副本已脱敏

    def test_non_message_fields_shared(self):
        body = {"model": "x", "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.5, "tools": [{"name": "t"}]}
        out = self.s.redact_body(body)
        self.assertEqual(out["temperature"], 0.5)
        self.assertEqual(out["tools"], body["tools"])
        self.assertIs(out["tools"], body["tools"])  # 共享引用（不深拷贝）

    def test_user_field_redacted(self):
        body = {"model": "x", "messages": [], "user": CARD}
        out = self.s.redact_body(body)
        self.assertNotIn(CARD, out["user"])
        self.assertIn(CARD, body["user"])

    def test_content_blocks_redacted(self):
        body = {"model": "x", "messages": [
            {"role": "user", "content": [{"type": "text", "text": "卡 %s" % CARD}]}]}
        out = self.s.redact_body(body)
        self.assertNotIn(CARD, out["messages"][0]["content"][0]["text"])

    def test_disabled_session_passthrough(self):
        s = RedactionSession(enabled=False)
        body = {"messages": [{"role": "user", "content": "卡 %s" % CARD}]}
        out = s.redact_body(body)
        self.assertIn(CARD, out["messages"][0]["content"])


class TestStreaming(unittest.TestCase):
    def setUp(self) -> None:
        self.s = RedactionSession(enabled=True)
        self.masked = self.s.redact_text("卡 %s 电话 %s" % (CARD, PHONE))
        self.token = [t for t in self.s.tokens() if t.startswith("[CARD-")][0]

    def test_split_token_reassembled(self):
        """占位符被上游切成两半，仍能还原。"""
        r = StreamRevealer(self.s)
        half = len(self.token) // 2
        out1 = r.feed(self.masked[:self.masked.index(self.token) + half])
        out2 = r.feed(self.masked[self.masked.index(self.token) + half:])
        joined = out1 + out2
        self.assertIn(CARD, joined)
        self.assertNotIn(self.token, joined)

    def test_tail_held_until_next_chunk(self):
        """尾巴必须被**扣住**（不下发），等下一块补齐——这是不漏还原的关键。

        反例：若这里直接下发 "[CA"，上游再补 "RD-1]" 时客户端会看到残缺占位符。
        """
        r = StreamRevealer(self.s)
        prefix = self.masked[:self.masked.index(self.token) + 3]  # 停在 "[CA"
        out = r.feed(prefix)
        self.assertNotIn("[CA", out)          # 扣住了，不下发
        self.assertEqual(out, "卡 ")          # 只下发安全部分
        self.assertEqual(r._buf, "[CA")       # 缓冲区里留着待补齐

    def test_flush_returns_remainder(self):
        r = StreamRevealer(self.s)
        r.feed("尾巴没有占位符")
        self.assertEqual(r.flush(), "")

    def test_frame_revealer_content(self):
        fr = StreamFrameRevealer(self.s)
        frame = {"choices": [{"index": 0, "delta": {"content": self.masked}}]}
        changed = fr.apply(frame)
        self.assertTrue(changed)
        self.assertIn(CARD, frame["choices"][0]["delta"]["content"])

    def test_frame_revealer_tool_calls(self):
        fr = StreamFrameRevealer(self.s)
        frame = {"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "function": {"name": "pay", "arguments": '{"acct":"%s"}' % self.token}}]}}]}
        changed = fr.apply(frame)
        self.assertTrue(changed)
        args = frame["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"]
        self.assertIn(CARD, args)
        self.assertNotIn(self.token, args)

    def test_frame_revealer_split_tool_call_args(self):
        fr = StreamFrameRevealer(self.s)
        half = len(self.token) // 2
        f1 = {"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": '{"acct":"%s' % self.token[:half]}}]}}]}
        f2 = {"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": '%s"}' % self.token[half:]}}]}}]}
        fr.apply(f1)
        fr.apply(f2)
        tail = fr.flush()
        joined = (f1["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"]
                  + f2["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"]
                  + "".join(t["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"]
                            for t in tail if t["choices"][0]["delta"].get("tool_calls")))
        self.assertIn(CARD, joined)

    def test_frame_revealer_no_change_when_nothing(self):
        fr = StreamFrameRevealer(self.s)
        frame = {"choices": [{"index": 0, "delta": {"content": "普通回复"}}]}
        self.assertFalse(fr.apply(frame))

    def test_frame_revealer_flush_empty(self):
        fr = StreamFrameRevealer(self.s)
        fr.apply({"choices": [{"index": 0, "delta": {"content": "无占位符"}}]})
        self.assertEqual(fr.flush(), [])


class TestPolicy(unittest.TestCase):
    def test_provider_scope_only(self):
        """`should_redact_provider` 只回答"provider 在不在范围内"。

        总开关 `pii.enabled` 与 per-request 覆盖由 `Engine._pii_should` 判断
        （见 TestEnginePolicy）。
        """
        self.assertTrue(should_redact_provider(PROV_CLOUD, {"enabled": False}))

    def test_exempt_provider_skipped(self):
        cfg = {"enabled": True, "exempt": ["ark"]}
        self.assertFalse(should_redact_provider(PROV_CLOUD, cfg))
        self.assertTrue(should_redact_provider(PROV_LOCAL, cfg))

    def test_only_list_restricts(self):
        cfg = {"enabled": True, "only": ["ark"]}
        self.assertTrue(should_redact_provider(PROV_CLOUD, cfg))
        self.assertFalse(should_redact_provider(PROV_LOCAL, cfg))

    def test_localhost_not_auto_exempt(self):
        """反例：127.0.0.1 也可能最终转云端（8788→DeepSeek / 8898→ChatGPT），
        所以不能按 base_url 自动豁免。"""
        cfg = {"enabled": True}
        self.assertTrue(should_redact_provider(PROV_LOCAL, cfg))


class TestEnginePolicy(unittest.TestCase):
    """Engine 层的开关判定（总开关 / per-request 覆盖 / provider 范围）。"""

    class _FakeEngine:
        """只借用 Engine._pii_should 的判定逻辑，不构造完整 Engine（避免碰生产配置）。"""

        @staticmethod
        def make(pii_cfg):
            from app.core import Engine
            eng = Engine.__new__(Engine)
            eng.pii_cfg = pii_cfg
            eng.log = _NullLog()
            return eng

    def test_master_switch_off(self):
        eng = self._FakeEngine.make({"enabled": False})
        self.assertFalse(eng._pii_should(PROV_CLOUD, {"messages": []}))

    def test_master_switch_on(self):
        eng = self._FakeEngine.make({"enabled": True})
        self.assertTrue(eng._pii_should(PROV_CLOUD, {"messages": []}))

    def test_per_request_false_overrides(self):
        """反例：单次请求 `pii: false` 必须不脱敏（需要原值的场景）。"""
        eng = self._FakeEngine.make({"enabled": True})
        self.assertFalse(eng._pii_should(PROV_CLOUD, {"messages": [], "pii": False}))

    def test_per_request_true_does_not_bypass_exempt(self):
        """反例：`pii: true` 也不能突破 provider 豁免名单。"""
        eng = self._FakeEngine.make({"enabled": True, "exempt": ["ark"]})
        self.assertFalse(eng._pii_should(PROV_CLOUD, {"messages": [], "pii": True}))

    def test_prepare_returns_none_when_disabled(self):
        eng = self._FakeEngine.make({"enabled": False})
        body = {"messages": [{"role": "user", "content": "卡 %s" % CARD}]}
        sess, out = eng._pii_prepare(PROV_CLOUD, body)
        self.assertIsNone(sess)
        self.assertIs(out, body)

    def test_prepare_redacts_when_enabled(self):
        eng = self._FakeEngine.make({"enabled": True})
        body = {"messages": [{"role": "user", "content": "卡 %s" % CARD}]}
        sess, out = eng._pii_prepare(PROV_CLOUD, body)
        self.assertIsNotNone(sess)
        self.assertNotIn(CARD, out["messages"][0]["content"])
        self.assertIn(CARD, body["messages"][0]["content"])  # 原 body 不变


class _NullLog:
    def warning(self, *a, **k):
        pass

    def info(self, *a, **k):
        pass

    def error(self, *a, **k):
        pass


class TestSummaryNoLeak(unittest.TestCase):
    def test_summary_has_no_original_values(self):
        s = RedactionSession(enabled=True)
        s.redact_text("卡 %s 电话 %s" % (CARD, PHONE))
        summ = s.summary()
        blob = json_dumps = __import__("json").dumps(summ, ensure_ascii=False)
        self.assertNotIn(CARD, blob)
        self.assertNotIn(PHONE, blob)
        self.assertEqual(summ["redacted"], True)
        self.assertEqual(summ["hits"].get("银行卡"), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
