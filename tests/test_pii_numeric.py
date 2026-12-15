"""Hermes 表格经过路由后，金额必须可复算，联系人仍要掩码。"""
import copy
import json
import unittest
from decimal import Decimal

from app.pii_guard import RedactionSession


class TestToolDecimals(unittest.TestCase):
    def redact(self, content, role="tool"):
        session = RedactionSession()
        body = {"messages": [{"role": role, "content": content}]}
        result = session.redact_body(body)["messages"][0]["content"]
        self.assertEqual(body["messages"][0]["content"], content)
        self.assertEqual(session.reveal_obj(copy.deepcopy(result)), content)
        return result, session

    def test_terminal_table_preserves_exact_digits(self):
        text = ("row|Q_subsidy|U_quantity|W_amount|codes\n"
                "2|0.48|1596|766.080000000001|1\n"
                "5|0.475000000000001|-|0|2\n"
                "8|0.025|6859|171.475|1\n"
                "11|0.015|84987|1274.805|1")
        for content in (text, json.dumps({"output": text, "exit_code": 0})):
            with self.subTest(escaped=content != text):
                result, session = self.redact(content)
                self.assertEqual(result, content)
                self.assertFalse(session.redacted_any)
                rows = result if content == text else json.loads(result)["output"]
                values = [Decimal(r.split("|")[3]) for r in rows.splitlines()[1:]]
                self.assertEqual(sum(values), Decimal("2212.360000000001"))

    def test_column_order_sign_delimiters_and_blocks(self):
        for sep in ("|", "\t", ","):
            text = sep.join(["行号", "需补差金额", "品牌方补贴", "出货数量"]) + "\r\n"
            text += sep.join(["7", "-46.02000000001", "0.13000000001", "3.0500000001"])
            blocks = [{"type": "text", "text": text}]
            result, session = self.redact(blocks)
            self.assertEqual(result, blocks)
            self.assertEqual(session.summary()["fields"], 0)

    def test_numbers_remain_masked_beside_amount(self):
        land = "010" + "2" * 8
        mobile = "139" + "4" * 8
        text = ("row|amount|contact|backup\n"
                f"9|123.02000000001|{land}|{mobile}\n"
                f"10|{land}|1.{mobile}|86.{mobile}\n"
                f"11|0.02000000001|{land}|{mobile}")
        result, session = self.redact(text)
        self.assertIn("123.02000000001", result)
        self.assertIn("0.02000000001", result)
        self.assertEqual(session.summary()["hits"], {"电话": 4, "座机": 3})
        self.assertNotIn(mobile, result)
        self.assertNotIn(land, result)
        self.assertIn("[LAND-1]", result)
        self.assertIn("[PHONE-1]", result)

    def test_no_blanket_dot_or_table_exception(self):
        tail = "02000000001"
        for text, role in [
            ("1." + tail, "tool"),
            ("row|contact\n1|86." + tail, "tool"),
            ("row|amount\n1|12." + tail, "user"),
            ("row|amount\n1|12." + tail, "assistant"),
            ("row|amount\n1|12." + tail + "转分机", "tool"),
            ("row|amount\n1|12.010-22222222", "tool"),
            ("row|amount\n1|12.010 22222222", "tool"),
            ("row|amount\n1|12." + tail + "|extra", "tool"),
            ("row|amount\n1|4\n\n1|12." + tail, "tool"),
            ("row|amount\n1|4\nrow|电话\n2|12." + tail, "tool"),
        ]:
            with self.subTest(body=text, role=role):
                result, session = self.redact(text, role)
                self.assertIn("[LAND-", result)
                self.assertTrue(session.redacted_any)

    def test_long_identifier_rules_are_not_exempted(self):
        for length in (16, 18, 19):
            result, _ = self.redact("row|amount\n2|12." + "7" * length)
            self.assertNotIn("7" * length, result)

    def test_json_first_and_last_columns_keep_offsets(self):
        for sep in ("|", "\t", ","):
            with self.subTest(sep=sep):
                text = sep.join(["price", "amount"]) + "\n"
                text += sep.join(["0.13000000001", "766.080000000001"])
                envelope = json.dumps({"output": text, "exit_code": 0})
                self.assertEqual(self.redact(envelope)[0], envelope)

    def test_markdown_alignment_and_missing_value(self):
        text = ("| 行号 | 金额（元） |\n|:--|---:|\n"
                "| 2 | 未填 |\n| 3 | 766.080000000001 |")
        self.assertEqual(self.redact(text)[0], text)

    def test_same_digits_in_phone_and_decimal_remain_distinct(self):
        tail = "020" + "2" * 8
        text = f"row|amount|contact\n1|77.{tail}|{tail}"
        result, session = self.redact(text)
        self.assertEqual(result, f"row|amount|contact\n1|77.{tail}|[LAND-1]")
        self.assertEqual(session.summary()["hits"], {"座机": 1})

    def test_malformed_tool_json_still_masks_contacts(self):
        text = '{"output": "row|amount\\n2|766.080000000001\\nTel 010' + '2' * 8
        self.assertIn("Tel [LAND-", self.redact(text)[0])
