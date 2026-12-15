# -*- coding: utf-8 -*-
"""v1.7：多模态（图片输入）能力标记与协议过滤

背景
----
DeepSeek V4.1 Flash **原生多模态**（官方 `deepseek-flash` 能直接吃图，实测 2026-10-21）；
但 Router 的 `model_profiles` 里**没有任何模型标记是否支持视觉**，
也没有在选路时按"请求里有没有图片"过滤候选 —— 结果是：

- 带图的请求可能被路由到**纯文本**模型（workbuddy/deepseek-v4.1-flash、gpt/gpt-codex…）
  → 上游直接 400，报错信息对调用方毫无指向性；
- 就算路由对了，视觉模型也常常因为"能力评分不够"被纯文本模型压下去。

本模块提供：
1. `has_image_content(body)` —— 识别请求里是否含图片（OpenAI 兼容两种形态）
2. `supports_vision` 画像字段 —— 显式声明模型能否吃图
3. 选路过滤 —— 带图请求只走 `supports_vision: true` 的候选

设计原则
--------
- **不猜**：只有画像里显式写 `supports_vision: true` 才算能吃图。
  没写 = 不知道 = 不走（宁可明确报错，也不要静默发给不能吃图的上游）。
- **可回退**：带图请求若没有可用视觉候选，返回可读的 4xx（含"哪些模型能吃图"），
  而不是把请求丢给纯文本模型换一句 400。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

# OpenAI 兼容里表示"这段内容里有图"的关键字
_IMAGE_PART_TYPES = ("image_url", "image", "input_image", "image_file", "photo")
# 部分中转/兼容层把图片塞在 url 字段里
_IMAGE_URL_HINTS = ("data:image/", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")


def _part_is_image(part: Any) -> bool:
    """判断 content 数组里的一个 part 是否是图片。"""
    if not isinstance(part, dict):
        return False
    ptype = str(part.get("type") or "").lower()
    if ptype in _IMAGE_PART_TYPES:
        return True
    if ptype == "image_url" or ptype == "input_image":
        return True
    # 兼容层：{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
    for k in ("image_url", "source", "image"):
        v = part.get(k)
        if isinstance(v, dict):
            u = str(v.get("url") or v.get("data") or "").lower()
            if any(h in u for h in _IMAGE_URL_HINTS):
                return True
        elif isinstance(v, str) and any(h in v.lower() for h in _IMAGE_URL_HINTS):
            return True
    # 兜底：type 缺失但带 url 且像图片
    u = str(part.get("url") or "").lower()
    return bool(u) and any(h in u for h in _IMAGE_URL_HINTS)


def has_image_content(body: Any) -> bool:
    """请求体里是否含图片内容。

    支持两种形态：
    - OpenAI 标准：`messages[].content` 是数组，其中有 `{"type":"image_url",...}`
    - 简化形态：`messages[].content` 是字符串但整段像 data:image/…（少见）
    """
    if not isinstance(body, dict):
        return False
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        return False
    for m in msgs:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if _part_is_image(p):
                    return True
        elif isinstance(c, str):
            low = c.lower()
            if any(h in low for h in _IMAGE_URL_HINTS) and len(c) > 64:
                return True
    return False


def vision_candidates(profiles: Dict[str, Any], keys: List[str]) -> List[str]:
    """从候选里挑出支持视觉的（`supports_vision` 显式为 true）。"""
    out = []
    for k in keys:
        prof = profiles.get(k) or {}
        if prof.get("supports_vision") is True:
            out.append(k)
    return out


def vision_error_message(available: Optional[List[str]] = None) -> str:
    """带图请求但没有可用视觉模型时的可读报错。"""
    msg = ("本请求包含图片，但当前没有支持视觉输入的模型可用。"
           "请为 model_profiles 中具备多模态能力的模型设置 supports_vision: true，"
           "或改用纯文本请求。")
    if available:
        msg += f" 当前可吃图的模型：{', '.join(available)}"
    return msg
