# -*- coding: utf-8 -*-
"""Sensitive business-data routing guard (business_guard).

Detects commercially sensitive prompts (pricing structures, margins, reconciliation
statements, batch product barcodes, promotional budgets, or user-configured domain
entities) and restricts candidate models to configured trusted/domestic providers
(`business_guard.domestic_providers`).

Design principles:
1. Low false-positive rate: a single generic word (e.g., "price" or "customer")
   does not trigger the guard; requires a strong commercial term + context or >=3 signals.
2. User-text only: ignores system prompts / tool schemas.
3. Pure & fail-open: never mutates content, never logs raw text, and never crashes requests.
4. Configurable entities: no hardcoded company/client names; supply custom entities
   via `entities` parameter or `set_custom_entities(...)`.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Strong commercial terms indicating pricing, margin, settlement, or internal campaigns
_STRONG_TERMS: Tuple[str, ...] = (
    "毛利", "毛利率", "供货价", "拿货价", "出厂价", "到仓价", "到店价", "成本价",
    "进货价", "结算价", "供价", "底价", "报价单", "价格体系", "控价",
    "核销率", "核销数据", "核销对账", "费用核销", "可抵扣费用", "对账单",
    "补差", "返点", "返利", "费比",
    "投券规划", "券档位", "品牌承担", "活动提报表", "反向招商",
    "wholesale price", "gross margin", "rebate settlement", "price sheet",
)

# Weak terms that require corroborating signals
_WEAK_TERMS: Tuple[str, ...] = (
    "价格", "报价", "成本", "利润", "ROI", "roi",
    "券", "补贴", "预算", "费用", "活动", "提报",
    "客户", "门店", "渠道", "品牌方",
    "条码", "UPC", "upc", "EAN", "ean", "SKU", "sku",
    "采购订单", "发货", "补货",
)

# User-configurable domain entities (brand/client names); intentionally empty by default
_BIZ_ENTITIES: Tuple[str, ...] = ()

# Isolated 13-digit EAN/UPC product barcodes
_UPC_RE = re.compile(r"(?<!\d)\d{13}(?!\d)")
# Coupon tiers such as 19-8, 29-15
_COUPON_TIER_RE = re.compile(r"(?<!\d)(?:\d{1,3})-(\d{1,2})(?!\d)")
# Monetary amounts such as 1.2万, 3500元, ¥12.5, $500
_MONEY_RE = re.compile(r"(?:\d+(?:\.\d+)?\s*(?:万元|元|万|块))|(?:[¥$]\s*\d+(?:\.\d+)?)")


def set_custom_entities(entities: Iterable[str]) -> None:
    """Configure custom sensitive brand/client entity names at runtime."""
    global _BIZ_ENTITIES
    _BIZ_ENTITIES = tuple(str(e).strip() for e in (entities or ()) if str(e).strip())


def extract_user_text(body: Any, char_limit: int = 20000) -> str:
    """Extract user/tool text from an OpenAI-compatible request body (excludes system/assistant)."""
    if not isinstance(body, dict):
        return ""
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        u = body.get("input")
        return u if isinstance(u, str) else ""
    parts: List[str] = []
    total = 0
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "user")
        if role not in ("user", "tool"):
            continue
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
            total += len(c)
        elif isinstance(c, list):
            for b in c:
                if isinstance(b, dict):
                    t = b.get("text")
                    if isinstance(t, str):
                        parts.append(t)
                        total += len(t)
        if total >= char_limit:
            break
    return "\n".join(parts)[:char_limit]


def detect_business_signals(text: str, *, entities: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Scan text for commercial sensitivity signals (pure function)."""
    empty = {"sensitive": False, "signals": [], "strong_hits": [], "upc_count": 0, "score": 0}
    if not isinstance(text, str) or not text:
        return empty
    try:
        signals: List[str] = []
        strong_hits: List[str] = []
        score = 0
        lowered = text.lower()

        for term in _STRONG_TERMS:
            if term in text or (term.isascii() and term.lower() in lowered):
                signals.append("strong_term:" + term)
                if len(strong_hits) < 8:
                    strong_hits.append(term)
                score += 1

        upcs = _UPC_RE.findall(text)
        upc_n = len(upcs)
        if upc_n >= 1:
            signals.append("upc")
            score += 1
        if upc_n >= 3:
            signals.append("upc_batch")
            score += 1

        active_entities = tuple(entities) if entities is not None else _BIZ_ENTITIES
        ent_hits = [e for e in active_entities if e and e in text]
        if ent_hits:
            signals.append("biz_entity")
            score += 1

        weak_hits = [w for w in _WEAK_TERMS if w in text]
        if len(set(weak_hits)) >= 2:
            signals.append("weak_terms")
            score += 1

        has_tier = bool(_COUPON_TIER_RE.search(text))
        has_money = bool(_MONEY_RE.search(text))
        if has_tier:
            signals.append("coupon_tier")
            score += 1
        if has_money and (ent_hits or weak_hits or strong_hits):
            signals.append("money_in_biz")
            score += 1

        contextual = bool(ent_hits) or upc_n >= 1 or has_tier or has_money or len(set(weak_hits)) >= 2
        if strong_hits and contextual:
            sensitive = True
        elif score >= 3:
            sensitive = True
        elif upc_n >= 3 and ent_hits:
            sensitive = True
        else:
            sensitive = False

        return {
            "sensitive": sensitive,
            "signals": sorted(set(signals)),
            "strong_hits": strong_hits,
            "upc_count": upc_n,
            "score": score,
        }
    except Exception:  # noqa: BLE001
        return empty


def inspect_body(body: Any, *, entities: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Inspect an OpenAI-compatible request body for sensitive business signals."""
    text = extract_user_text(body)
    res = detect_business_signals(text, entities=entities)
    res["text_chars"] = len(text)
    return res


def is_domestic_profile(profile_key: str, domestic: set) -> bool:
    """Return True if a 'provider/model' key belongs to a trusted/domestic provider."""
    prov = str(profile_key).split("/", 1)[0] if "/" in str(profile_key) else str(profile_key)
    return prov in domestic


def filter_domestic(candidate_keys: List[str], domestic_providers: List[str]) -> List[str]:
    """Filter candidate 'provider/model' keys down to trusted/domestic providers in order."""
    dom = {str(x) for x in (domestic_providers or [])}
    return [k for k in candidate_keys if is_domestic_profile(k, dom)]
