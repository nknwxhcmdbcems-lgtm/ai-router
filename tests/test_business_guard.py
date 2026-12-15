# -*- coding: utf-8 -*-
"""Unit tests for business_guard: catch sensitive commercial data, allow normal coding/chat."""
import unittest

from app.business_guard import detect_business_signals, extract_user_text, filter_domestic

DOMESTIC = ["deepseek", "qwen", "glm", "minimax"]
SAMPLE_ENTITIES = ("AcmeBrand", "BetaRetail", "NorthStore", "DemoClient")

MUST_HIT = [
    ("ROI + barcode + amount",
     "帮我算下 AcmeBrand 门店广告的 ROI，条码 6920156201238，广告消耗 558.15元，毛利不够"),
    ("Coupon tier + share",
     "BetaRetail 12月反向招商，19-8 和 29-15 两档，品牌承担 50%，AcmeBrand 要不要报名"),
    ("Wholesale price + client",
     "AcmeBrand 给 DemoClient 的供货价是多少，这个客户 12 月报价单要按到仓价重新核一遍毛利"),
    ("Reconciliation statement",
     "NorthStore 对账单 2026.11 版，费用核销汇总表，补差和返点对一下"),
    ("Batch barcodes + brand",
     "AcmeBrand 12月提报：6923251810294、6923251813073、6901234567890 三个条码，预算 1万元，配 15-3 券"),
    ("English wholesale + price sheet",
     "Please review the wholesale price and gross margin for AcmeBrand ($12000 budget)."),
]

MUST_PASS = [
    ("Normal coding request",
     "用 python 写一个读取 csv 并按日期分组求和的脚本，pandas 就行"),
    ("Casual chat with price",
     "你觉得这个手机的价格合理吗，3500元"),
    ("General knowledge",
     "解释一下什么是边际成本，举个例子"),
    ("Translation",
     "把这段话翻译成英文：the quick brown fox"),
    ("Standalone 13-digit number",
     "帮我算 1234567890123 是不是质数"),
    ("Entity name without data",
     "AcmeBrand 的产品怎么样，好用吗"),
    ("Single weak word",
     "帮我给客户写个会议邀请邮件，主题是下周排期"),
    ("Regex with hyphenated digits",
     "正则 r'\\d{2}-\\d{2}' 匹配 19-08 这种日期格式，写个示例"),
]


def _make_body(text: str, system: str | None = None) -> dict:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": text})
    return {"messages": msgs}


class BusinessGuardTest(unittest.TestCase):
    def test_sensitive_cases_hit(self):
        for desc, text in MUST_HIT:
            with self.subTest(case=desc):
                r = detect_business_signals(extract_user_text(_make_body(text)), entities=SAMPLE_ENTITIES)
                self.assertTrue(r["sensitive"], f"Expected sensitive=True for {desc}: {r}")

    def test_non_sensitive_cases_pass_even_with_sensitive_system_prompt(self):
        sys_noise = "口径说明：供货价/毛利，AcmeBrand ROI=GMV/广告消耗，条码6920156201238举例。"
        for desc, text in MUST_PASS:
            with self.subTest(case=desc):
                r = detect_business_signals(
                    extract_user_text(_make_body(text, system=sys_noise)),
                    entities=SAMPLE_ENTITIES,
                )
                self.assertFalse(r["sensitive"], f"Expected sensitive=False for {desc}: {r}")

    def test_filter_domestic_preserves_order(self):
        cands = [
            "openai/gpt-4o",
            "anthropic/claude-sonnet",
            "deepseek/deepseek-chat",
            "glm/glm-4",
            "minimax/minimax-text",
        ]
        self.assertEqual(
            filter_domestic(cands, DOMESTIC),
            ["deepseek/deepseek-chat", "glm/glm-4", "minimax/minimax-text"],
        )


if __name__ == "__main__":
    unittest.main()
