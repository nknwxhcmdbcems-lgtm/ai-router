# -*- coding: utf-8 -*-
"""Security regression tests covering secret redaction, strict YAML keys, and file secret resolution."""
import tempfile
import unittest
from pathlib import Path

from app.config import ConfigError, load_config, load_yaml_strict, resolve_secret
from app.jev_role import mask_pii
from app.ulog import scrub


class SecurityFixesTest(unittest.TestCase):
    def test_duplicate_yaml_key_rejected(self):
        bad_yaml = """
providers:
  demo:
    enabled: false
    enabled: true
"""
        with self.assertRaises(ConfigError) as ctx:
            load_yaml_strict(bad_yaml)
        self.assertIn("Duplicate YAML key", str(ctx.exception))

    def test_missing_api_key_file_raises_instead_of_returning_path(self):
        with self.assertRaises(ConfigError):
            resolve_secret("/nonexistent/path/secret.json", "apiKey")

    def test_load_config_rejects_missing_api_key_file(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.yaml"
            cfg_path.write_text(
                "providers:\n  demo:\n    base_url: http://127.0.0.1:9999/v1\n    api_key_file: ./missing.json\n",
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError):
                load_config(cfg_path)

    def test_scrub_redacts_multiple_secret_formats(self):
        samples = [
            ("sk-1234567890abcdef1234", "sk-1234***"),
            ("Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9", "Bearer ***"),
            ("token=ghp_1234567890abcdef123456", "ghp_***"),
            ("api_key=my_super_secret_value_123", "api_key=***"),
            ("Cookie: session_id=abc123def456", "Cookie: ***"),
        ]
        for raw, expected_substr in samples:
            with self.subTest(raw=raw):
                cleaned = scrub(raw)
                self.assertIn(expected_substr, cleaned)
                self.assertNotIn("abcdef1234", cleaned)
                self.assertNotIn("my_super_secret_value_123", cleaned)
                self.assertNotIn("abc123def456", cleaned)

    def test_jev_mask_pii_redacts_credentials(self):
        text = "Debug this header: Authorization: Bearer secret_token_987654321 and api_key=topsecret999"
        masked, hits = mask_pii(text)
        self.assertNotIn("secret_token_987654321", masked)
        self.assertNotIn("topsecret999", masked)
        self.assertGreaterEqual(hits.get("密钥", 0), 2)


if __name__ == "__main__":
    unittest.main()
