# -*- coding: utf-8 -*-
"""Jev 档位判断（v1.4）：把「该走哪个模型档位」这一判断交给 Jev 判断层。

设计要点
--------
- **只做档位判断**，不替代规则分类器：规则仍产出 task_type 与 8 维评估，Jev 只回答 role。
- **异步、有界、可失败**：调用方 await；超时/异常/低置信一律回退规则档位，绝不阻塞请求。
- **显式意图优先**：仅在自动档位分支（router-auto）生效；routing.role / router-<role> 不受影响。
- **出境前脱敏**：Jev 在 TypeSafe（美国）。只发用户消息片段的精简文本，
  并抹掉证件/银行卡/电话/邮箱/wxid 等直接标识；**保留数量词**（“2万条”是档位判断的关键信号）。
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

# Outbound redaction: strip credentials & direct PII while preserving numeric quantities
_PII_RULES: List[Tuple[str, "re.Pattern[str]"]] = [
    ("密钥", re.compile(r"(?i)Bearer\s+[A-Za-z0-9_\-\.=+/]{8,}")),
    ("密钥", re.compile(r"(?i)\b(?:sk-[A-Za-z0-9_\-]{12,}|ghp_[A-Za-z0-9]{12,}|gho_[A-Za-z0-9]{12,}|xox[baprs]-[A-Za-z0-9\-]{10,})\b")),
    ("密钥", re.compile(r"(?i)(?:api[_-]?key|access[_-]?token|password|secret)\s*[:=]\s*[^\s,;\"']{6,}")),
    ("密钥", re.compile(r"(?i)Cookie\s*:\s*[^\r\n]{6,}")),
    ("证件号", re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")),
    ("银行卡", re.compile(r"(?<!\d)\d{16,19}(?!\d)")),
    ("电话", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")),
    ("座机", re.compile(r"(?<!\d)0\d{2,3}[- ]?\d{7,8}(?!\d)")),
    ("邮箱", re.compile(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+")),
    ("wxid", re.compile(r"wxid_[0-9a-zA-Z_\-]+")),
]

ROLE_INSTRUCTIONS = "这条请求应该交给哪一档模型处理？"


def mask_pii(text: str) -> Tuple[str, Dict[str, int]]:
    """抹掉直接个人标识（出境前）。返回 (脱敏文本, 命中统计)。"""
    if not isinstance(text, str) or not text:
        return text, {}
    out = text
    hits: Dict[str, int] = {}
    for tag, pat in _PII_RULES:
        out, n = pat.subn("[" + tag + "]", out)
        if n:
            hits[tag] = hits.get(tag, 0) + n
    return out, hits


_INJECTED_BLOCK_RE = re.compile(
    r"<memory-context>[\s\S]*?</memory-context>"
    r"|<supermemory-context>[\s\S]*?</supermemory-context>"
    r"|<system-reminder>[\s\S]*?</system-reminder>"
    r"|\[OUT-OF-BAND USER MESSAGE[^\]]*\]|\[/OUT-OF-BAND USER MESSAGE\]",
    re.I,
)


def strip_injected_context(text: str) -> str:
    """剥离 Hermes 等宿主注入到 user 消息尾部的记忆/提醒块，只保留用户真实输入。"""
    if not isinstance(text, str) or not text:
        return ""
    return _INJECTED_BLOCK_RE.sub("", text).strip()


def user_snippet(body: Dict[str, Any], max_msgs: int = 4, cap: int = 1200) -> str:
    """取用户消息（最近 max_msgs 条）拼成判断用 state。

    与规则分类器的扫描域保持一致：只看用户所写内容（剥离 <memory-context> 等宿主注入块），
    避免 Hermes 等 Agent 的超大 system 提示词/工具描述/历史召回记忆污染判断。
    """
    msgs = body.get("messages") or []
    picked: List[str] = []
    for m in reversed(msgs):
        if not isinstance(m, dict):
            continue
        if str(m.get("role")) != "user":
            continue
        c = m.get("content")
        if isinstance(c, list):
            c = "".join(str(x.get("text") or "") if isinstance(x, dict) else str(x) for x in c)
        cleaned = strip_injected_context(str(c or ""))
        if cleaned:
            picked.append(cleaned)
        if len(picked) >= max_msgs:
            break
    txt = "\n".join(reversed(picked)).strip()
    if len(txt) > cap:
        head = txt[: cap // 3]
        txt = head + "\n" + txt[-(cap - cap // 3):]
    return txt


def build_questions(roles: Dict[str, Dict[str, Any]], names: List[str]) -> Dict[str, Any]:
    """构造 Jev choice 问题：criteria = {role: description}（description 给 Jev 语义线索）。

    choice 的 criteria 必须是对象（数组会 400）；问题只 1 个、文案压短
    （问得多 + 文案长会触发 invalid_union）。
    """
    crit: Dict[str, str] = {}
    for n in names:
        desc = str((roles.get(n) or {}).get("description") or "").strip().replace("（", "(").replace("）", ")")
        crit[n] = desc[:40] or n
    return {"role": {"type": "choice", "instructions": ROLE_INSTRUCTIONS, "criteria": crit}}


class JevRoleAdvisor:
    """Jev 档位顾问：持配置与密钥，提供一次有界的档位判断。"""

    def __init__(self, cfg: Dict[str, Any], log=None) -> None:
        c = cfg or {}
        self.log = log
        self.url = str(c.get("url") or "https://openrouter.ai/api/alpha/decisions")
        self.model = str(c.get("model") or "typesafe/jev-1.13")
        self.mode = str(c.get("mode") or "weak").lower()
        self.timeout_ms = int(c.get("timeout_ms") or 1500)
        self.confidence_min = float(c.get("confidence_min") or 0.6)
        self.score_margin = int(c.get("score_margin") or 2)
        self.min_chars = int(c.get("min_chars") or 12)
        self.max_state_chars = int(c.get("max_state_chars") or 1200)
        self.roles: List[str] = [str(x) for x in (c.get("roles") or ["brain", "fast", "cheap", "coder"])]
        self._key_file = str(c.get("api_key_file") or "")
        self._key_name = str(c.get("api_key_file_key") or "OPENROUTER_API_KEY")
        self._key: Optional[str] = str(c.get("api_key") or "").strip() or None
        self._log_file = str(c.get("log_file") or "")

    # ---------------- 密钥 ----------------
    def api_key(self) -> str:
        if self._key:
            return self._key
        try:
            with open(os.path.expanduser(self._key_file), encoding="utf-8", errors="ignore") as fh:
                txt = fh.read()
            m = re.search(r"^\s*%s\s*=\s*[\"']?([A-Za-z0-9\-_]+)" % re.escape(self._key_name), txt, re.M)
            if m:
                self._key = m.group(1)
        except Exception:  # noqa: BLE001
            self._key = None
        return self._key or ""

    def enabled(self) -> bool:
        return self.mode in ("weak", "always", "auto") and bool(self.api_key())

    # ---------------- 留痕 ----------------
    def _write_log(self, entry: Dict[str, Any]) -> None:
        """调用留痕（JSONL）。失败不影响主流程。"""
        if not self._log_file:
            return
        try:
            d = os.path.dirname(self._log_file)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(self._log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001
            pass

    def _log_pick(self, **kw: Any) -> None:
        entry = {"ts": time.strftime("%Y-%m-%d %H:%M:%S")}
        entry.update(kw)
        self._write_log(entry)

    # ---------------- 判断 ----------------
    async def decide(self, client: Any, body: Dict[str, Any],
                     roles: Dict[str, Dict[str, Any]], rule_role: str) -> Optional[Dict[str, Any]]:
        """问 Jev 该走哪个档位。

        返回 {role, confidence, ms, cost, rule_role, changed, masked, fell_back} 或 None（不可用）。
        任何失败都返回 None（调用方静默沿用规则档位），并留痕。
        """
        if not self.enabled():
            return None
        raw = user_snippet(body, cap=self.max_state_chars)
        if len(raw) < self.min_chars:
            self._log_pick(ok=False, skip="too_short", n_chars=len(raw), rule_role=rule_role)
            return None
        state, hits = mask_pii(raw)
        questions = build_questions(roles, self.roles)
        payload = {"model": self.model, "state": state, "questions": questions}
        t0 = time.time()
        try:
            r = await client.post(self.url, json=payload,
                                  headers={"Authorization": "Bearer " + self.api_key(),
                                           "Content-Type": "application/json"},
                                  timeout=max(0.2, self.timeout_ms / 1000.0))
            ms = int((time.time() - t0) * 1000)
            if int(getattr(r, "status_code", 0)) != 200:
                self._log_pick(ok=False, error="HTTP %s" % getattr(r, "status_code", "?"),
                               ms=ms, rule_role=rule_role)
                return None
            data = r.json()
        except Exception as e:  # noqa: BLE001  （超时/网络/解析：一律回退，不阻塞）
            self._log_pick(ok=False, error="%s: %s" % (type(e).__name__, str(e)[:120]),
                           ms=int((time.time() - t0) * 1000), rule_role=rule_role)
            return None
        ans = (data.get("answers") or {}).get("role") or {}
        pick = ans.get("choice")
        conf = ans.get("confidence")
        usage = data.get("usage") or {}
        out = {"role": pick if pick in self.roles else None, "confidence": conf,
               "ms": ms, "cost": usage.get("cost"), "rule_role": rule_role,
               "masked": hits, "fell_back": False, "probabilities": ans.get("probabilities")}
        if not out["role"]:
            out["fell_back"] = True
            self._log_pick(ok=False, error="bad_choice", choice=pick, ms=ms, rule_role=rule_role)
            return out
        try:
            if conf is not None and float(conf) < self.confidence_min:
                out["fell_back"] = True
                out["role"] = None
        except Exception:  # noqa: BLE001
            pass
        out["changed"] = bool(out["role"]) and out["role"] != rule_role
        self._log_pick(ok=not out["fell_back"], role=pick, conf=conf, ms=ms,
                       cost=out["cost"], rule_role=rule_role, used=out["role"],
                       masked=hits or None, n_chars=len(raw))
        return out
