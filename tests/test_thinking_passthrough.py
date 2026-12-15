# -*- coding: utf-8 -*-
"""AI Router v1.7.1 思考控制参数透传单测（隔离，不触上游）

背景：KEEP_FIELDS 是白名单，`thinking` / `reasoning_effort` 原本被**静默丢弃**。
实测（官方 deepseek-flash 吃 20 行中文表格）：
  默认            → 11.98s，completion 3709（reasoning 占 3185），正文被挤占截断
  thinking=disabled → 2.22s，completion 627（reasoning 0），正文完整
但 zai/glm-5.3 明确拒收 `thinking`（400「该模型始终思考，不支持关闭思考」），
所以必须**按 provider 名单**放行，不能全局白名单。

跑法：
    cd <repo-root>
    .venv\\Scripts\\python.exe scripts\\testkit\\test_thinking_passthrough.py
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from app.core import Engine  # noqa: E402


def make_engine() -> Engine:
    cfg = {
        "providers": {},
        "roles": {},
        "model_profiles": {},
        "router": {"enabled": False},
    }
    # Engine 需要 log / usage；这里给最小替身，不落盘、不碰生产。
    class _NullLog:
        def info(self, *a, **k): pass
        def warning(self, *a, **k): pass
        def error(self, *a, **k): pass
        def debug(self, *a, **k): pass
    class _NullUsage:
        def write(self, *a, **k): pass
    return Engine(cfg, _NullLog(), _NullUsage())


class TestThinkingPassthrough(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng = make_engine()

    def build(self, prov_name, body, stream=False):
        prov = {"name": prov_name, "base_url": "http://x/v1"}
        return self.eng._build_payload(body, "m", stream=stream, prov=prov)

    # ---- 正例：支持的 provider 收下 thinking ----
    def test_thinking_passthrough_for_supported(self):
        for p in ("deepseek", "workbuddy", "ark", "agnes", "minimax",
                  "openrouter", "opencode-bridge"):
            with self.subTest(provider=p):
                out = self.build(p, {"messages": [], "thinking": {"type": "disabled"}})
                self.assertEqual(out.get("thinking"), {"type": "disabled"})

    def test_thinking_enabled_passthrough(self):
        out = self.build("deepseek", {"messages": [], "thinking": {"type": "enabled"}})
        self.assertEqual(out.get("thinking"), {"type": "enabled"})

    # ---- 反例：拒收 thinking 的 provider 必须拦下（否则 400 打断整条链路）----
    def test_zai_blocks_thinking(self):
        """反例：zai 拒收 thinking —— 透传会导致 400，整条请求挂掉。"""
        out = self.build("zai", {"messages": [], "thinking": {"type": "disabled"}})
        self.assertNotIn("thinking", out)

    def test_zai_still_gets_reasoning_effort(self):
        """zai 不支持关思考，但支持 low/high/max —— reasoning_effort 仍要放行。"""
        out = self.build("zai", {"messages": [], "reasoning_effort": "low"})
        self.assertEqual(out.get("reasoning_effort"), "low")

    # ---- 反例：非法值不能透传（会 400）----
    def test_invalid_thinking_type_dropped(self):
        for bad in ({"type": "off"}, {"type": "none"}, {}, {"foo": 1}, "disabled", None, 123):
            with self.subTest(value=bad):
                out = self.build("deepseek", {"messages": [], "thinking": bad})
                self.assertNotIn("thinking", out)

    def test_invalid_reasoning_effort_dropped(self):
        for bad in ("extreme", "LOWISH", "", "none", 1, None):
            with self.subTest(value=bad):
                out = self.build("deepseek", {"messages": [], "reasoning_effort": bad})
                self.assertNotIn("reasoning_effort", out)

    def test_reasoning_effort_case_normalized(self):
        out = self.build("deepseek", {"messages": [], "reasoning_effort": "LOW"})
        self.assertEqual(out.get("reasoning_effort"), "low")

    # ---- 反例：未知 provider 不放行（保守默认）----
    def test_unknown_provider_blocks_thinking(self):
        out = self.build("some-new-provider", {"messages": [], "thinking": {"type": "disabled"}})
        self.assertNotIn("thinking", out)

    def test_missing_prov_is_safe(self):
        """prov 缺失时不能炸，也不能乱放行。"""
        out = self.eng._build_payload({"messages": [], "thinking": {"type": "disabled"}}, "m", stream=False)
        self.assertNotIn("thinking", out)

    # ---- 反例：其它字段不受影响 ----
    def test_no_thinking_key_means_no_param(self):
        out = self.build("deepseek", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertNotIn("thinking", out)
        self.assertNotIn("reasoning_effort", out)

    def test_existing_fields_still_pass(self):
        out = self.build("deepseek", {"messages": [], "max_tokens": 100, "temperature": 0.5,
                                      "thinking": {"type": "disabled"}})
        self.assertEqual(out.get("max_tokens"), 100)
        self.assertEqual(out.get("temperature"), 0.5)
        self.assertEqual(out.get("thinking"), {"type": "disabled"})

    def test_stream_options_unaffected(self):
        out = self.build("deepseek", {"messages": []}, stream=True)
        self.assertTrue(out.get("stream"))
        self.assertEqual(out.get("stream_options"), {"include_usage": True})


if __name__ == "__main__":
    unittest.main(verbosity=2)
