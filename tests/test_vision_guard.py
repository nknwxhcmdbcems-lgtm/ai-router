# -*- coding: utf-8 -*-
"""AI Router v1.7 多模态（图片输入）能力单测（隔离，不触生产）

覆盖：
  1. `has_image_content` 识别各种图片形态（OpenAI 标准 / 兼容层 / data URL）
  2. 纯文本请求**不能**被误判为带图（反例：正文里出现 "png" 字样不算图）
  3. 选路过滤：带图请求只走 supports_vision=true 的候选
  4. 无可用视觉模型 → 报 no_vision_model（4xx）而非把请求丢给纯文本模型
  5. role 覆盖：带图 → vision 角色；显式 routing.role / router-<role> 不被覆盖
  6. 非带图请求行为**完全不变**（向后兼容，反例）

跑法：
    cd <repo-root>
    .venv\\Scripts\\python.exe scripts\\testkit\\test_vision_guard.py
"""
from __future__ import annotations

import base64
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from app.vision_guard import (  # noqa: E402
    has_image_content, vision_candidates, vision_error_message,
)

PNG_B64 = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
           "AAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


def img_msg(url=PNG_B64, text="这张图里有什么？"):
    return {"role": "user", "content": [
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {"url": url}},
    ]}


class TestDetectImage(unittest.TestCase):
    def test_openai_standard(self):
        self.assertTrue(has_image_content({"messages": [img_msg()]}))

    def test_multiple_messages(self):
        body = {"messages": [{"role": "user", "content": "先看这个"},
                             img_msg()]}
        self.assertTrue(has_image_content(body))

    def test_compat_layer_source_field(self):
        body = {"messages": [{"role": "user", "content": [
            {"type": "input_image", "source": {"url": PNG_B64}}]}]}
        self.assertTrue(has_image_content(body))

    def test_url_part_without_type(self):
        body = {"messages": [{"role": "user", "content": [
            {"url": "https://x.test/a.jpg"}]}]}
        self.assertTrue(has_image_content(body))

    def test_plain_text_not_image(self):
        """反例：纯文本不能被误判。"""
        self.assertFalse(has_image_content({"messages": [{"role": "user", "content": "你好"}]}))
        self.assertFalse(has_image_content({"messages": [{"role": "user", "content": "帮我看下 png 文件"}]}))

    def test_empty_and_none(self):
        self.assertFalse(has_image_content({}))
        self.assertFalse(has_image_content({"messages": []}))
        self.assertFalse(has_image_content(None))  # type: ignore[arg-type]
        self.assertFalse(has_image_content({"messages": "not a list"}))

    def test_text_block_only(self):
        body = {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "只有文字"}]}]}
        self.assertFalse(has_image_content(body))


class TestPolicyHelpers(unittest.TestCase):
    def test_vision_candidates(self):
        profiles = {"a/b": {"supports_vision": True}, "c/d": {},
                    "e/f": {"supports_vision": False}}
        self.assertEqual(vision_candidates(profiles, ["a/b", "c/d", "e/f"]), ["a/b"])

    def test_error_message_lists_available(self):
        msg = vision_error_message(["x/y"])
        self.assertIn("x/y", msg)
        self.assertIn("supports_vision", msg)


class TestSchedulerRouting(unittest.TestCase):
    """调度层行为（用真实 Scheduler + 内存配置，不读生产 config.yaml）。"""

    @classmethod
    def setUpClass(cls):
        from app.scheduler import Scheduler
        cfg = {
            "router": {"enabled": True, "model_prefix": "router", "scoring": {"enabled": False}},
            "roles": {
                "fast": {"primary": "plain/fast",
                         "fallback": ["plain/backup"]},
                "vision": {"primary": "vis/primary",
                           "fallback": ["vis/backup", "plain/fast"]},
            },
            "model_profiles": {
                "plain/fast": {"abilities": {}, "supports_tools": True,
                               "supports_json": True, "enabled": True},
                "plain/backup": {"abilities": {}, "supports_tools": True,
                                 "supports_json": True, "enabled": True},
                "vis/primary": {"abilities": {}, "supports_tools": True,
                                "supports_json": True, "supports_vision": True, "enabled": True},
                "vis/backup": {"abilities": {}, "supports_tools": True,
                               "supports_json": True, "supports_vision": True, "enabled": True},
            },
        }
        cls.sch = Scheduler(cfg)

    def test_image_request_goes_to_vision_role(self):
        plan = self.sch.select({"messages": [img_msg()]}, "router-auto")
        self.assertEqual(plan.get("role"), "vision")
        self.assertEqual(plan.get("override"), "vision")
        self.assertTrue(plan.get("needs_vision"))

    def test_image_request_picks_vision_model(self):
        plan = self.sch.select({"messages": [img_msg()]}, "router-auto")
        self.assertTrue(str(plan.get("selected") or "").startswith("vis/"))

    def test_plain_request_unchanged(self):
        """反例：纯文本请求行为完全不变（走 fast 档，不是 vision）。"""
        plan = self.sch.select({"messages": [{"role": "user", "content": "你好"}]}, "router-auto")
        self.assertEqual(plan.get("role"), "fast")
        self.assertNotEqual(plan.get("override"), "vision")

    def test_explicit_role_not_overridden(self):
        """反例：显式 routing.role 不被带图覆盖。"""
        plan = self.sch.select({"messages": [img_msg()], "routing": {"role": "fast"}}, "router-auto")
        self.assertEqual(plan.get("role"), "fast")
        self.assertEqual(plan.get("override"), "role")

    def test_explicit_virtual_model_not_overridden(self):
        """反例：router-fast 显式指定也不被覆盖。"""
        plan = self.sch.select({"messages": [img_msg()]}, "router-fast")
        self.assertEqual(plan.get("role"), "fast")
        self.assertEqual(plan.get("override"), "router-model")

    def test_no_vision_model_gives_clear_error(self):
        """反例：没有可用视觉模型 → 报 no_vision_model（400），不是把图丢给纯文本模型。"""
        from app.scheduler import Scheduler
        cfg = {
            "router": {"enabled": True, "model_prefix": "router", "scoring": {"enabled": False}},
            "roles": {"fast": {"primary": "plain/fast", "fallback": []}},
            "model_profiles": {"plain/fast": {"abilities": {}, "supports_tools": True,
                                              "supports_json": True, "enabled": True}},
        }
        sch = Scheduler(cfg)
        plan = sch.select({"messages": [img_msg()]}, "router-auto")
        err = plan.get("error") or {}
        self.assertEqual(err.get("code"), "no_vision_model")
        self.assertEqual(err.get("http"), 400)
        # 纯文本模型确实被排除了（reasons 里有排除记录）
        self.assertTrue(any("不支持图片输入" in r for r in plan.get("reasons") or []))


class TestJevDoesNotOverrideVision(unittest.TestCase):
    """回归（2026-10-21 生产实测发现）：Jev 不得覆盖 vision 档位。

    背景：Jev 判断的是**文本**任务类型（chat/coding/…），它看不到图片。
    生产实测里 Jev 判成 "chat" → 覆盖了 vision → 带图请求落到纯文本档，
    模型答不出图里的数字。vision 是结构硬信号，优先级必须高于 Jev。
    """

    @classmethod
    def setUpClass(cls):
        from app.scheduler import Scheduler
        cfg = {
            "router": {"enabled": True, "model_prefix": "router", "scoring": {"enabled": False}},
            "roles": {
                "fast": {"primary": "plain/fast", "fallback": []},
                "vision": {"primary": "vis/primary", "fallback": []},
            },
            "model_profiles": {
                "plain/fast": {"abilities": {}, "supports_tools": True,
                               "supports_json": True, "enabled": True},
                "vis/primary": {"abilities": {}, "supports_tools": True,
                                "supports_json": True, "supports_vision": True, "enabled": True},
            },
        }
        cls.sch = Scheduler(cfg)

    def test_jev_cannot_override_vision(self):
        """反例：Jev 判成 fast 也不能把带图请求打回纯文本档。"""
        plan = self.sch.select({"messages": [img_msg()]}, "router-auto",
                                jev_role="fast", jev_info={"role": "fast"})
        self.assertEqual(plan.get("role"), "vision")
        self.assertEqual(plan.get("override"), "vision")
        self.assertTrue(str(plan.get("selected") or "").startswith("vis/"))

    def test_jev_confirming_vision_keeps_vision(self):
        """Jev 恰好也判 vision → 仍是 vision（不该被改写）。"""
        plan = self.sch.select({"messages": [img_msg()]}, "router-auto",
                                jev_role="vision", jev_info={"role": "vision"})
        self.assertEqual(plan.get("role"), "vision")

    def test_jev_still_overrides_text_request(self):
        """反例：纯文本请求 Jev 覆盖依然生效（不能把 vision 修复做成"禁用 Jev"）。"""
        plan = self.sch.select({"messages": [{"role": "user", "content": "用一句话说明快消品渠道。"}]},
                                "router-auto", jev_role="vision", jev_info={"role": "vision"})
        self.assertEqual(plan.get("override"), "jev")
        self.assertEqual(plan.get("role"), "vision")

    def test_explicit_role_still_wins_over_vision(self):
        """反例：显式 routing.role 仍优先于带图自动切换（v1.7 原设计不变）。"""
        plan = self.sch.select({"messages": [img_msg()], "routing": {"role": "fast"}}, "router-auto")
        self.assertEqual(plan.get("role"), "fast")
        self.assertEqual(plan.get("override"), "role")


if __name__ == "__main__":
    unittest.main(verbosity=2)
