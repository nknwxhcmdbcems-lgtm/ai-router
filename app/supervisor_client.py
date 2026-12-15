# -*- coding: utf-8 -*-
"""Supervisor 客户端（v0.3 单一生命周期入口）。

规则（规格 §19 / 本项目铁律）：
- ai-router 不得直接 taskkill 8898，也不得直接执行 gpt-plus-gateway 的 start.bat；
- 8898（smart 上游）不可用时，只能"请求"Supervisor（127.0.0.1:8897）代为启动/重启；
- 所有请求必带 source=ai-router + reason（如 smart_upstream_unavailable）；
- 带全局限速 + 全异常吞掉只记日志：绝不影响路由主流程。

由 core.py Engine 的失败路径与健康巡检在检测到 8898 不可用时调用。
"""
from __future__ import annotations

import asyncio
import json
import time
import urllib.request
from typing import Optional, Tuple

_DEFAULT_BASE = "http://127.0.0.1:8897"
_DEFAULT_MIN_INTERVAL = 60.0
_last_request_ts = 0.0


def _sync_call(method: str, url: str, payload: Optional[dict] = None, timeout: float = 6.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode("utf-8", "replace")
    try:
        return r.status, json.loads(body)
    except Exception:  # noqa: BLE001
        return r.status, {"raw": body[:200]}


async def request_start(reason: str = "smart_upstream_unavailable",
                        base_url: Optional[str] = None,
                        min_interval: float = _DEFAULT_MIN_INTERVAL,
                        log=None) -> bool:
    """请求 Supervisor 启动 8898（fire-and-forget 语义；全局窗口限速）。"""
    global _last_request_ts
    now = time.time()
    if now - _last_request_ts < float(min_interval):
        if log:
            log.info("supervisor: 限速跳过（%.0fs 内已请求过）", float(min_interval))
        return False
    _last_request_ts = now
    url = (base_url or _DEFAULT_BASE).rstrip("/") + "/supervisor/start"
    payload = {"source": "ai-router", "reason": reason}
    try:
        st, data = await asyncio.to_thread(_sync_call, "POST", url, payload)
        if log:
            log.info("supervisor: 已请求启动 8898（reason=%s）→ %s", reason,
                     (data or {}).get("state") or data)
        return st == 200
    except Exception as e:  # noqa: BLE001
        if log:
            log.warning("supervisor: 请求失败（%s: %s）", type(e).__name__, e)
        return False


async def get_status(base_url: Optional[str] = None) -> Optional[dict]:
    """读取 Supervisor 状态（只读诊断用；失败返回 None）。"""
    url = (base_url or _DEFAULT_BASE).rstrip("/") + "/supervisor/status"
    try:
        st, data = await asyncio.to_thread(_sync_call, "GET", url)
        return data if st == 200 else None
    except Exception:  # noqa: BLE001
        return None
