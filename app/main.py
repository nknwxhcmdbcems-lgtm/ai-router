# -*- coding: utf-8 -*-
"""AI Router — FastAPI 入口。

端点：
    GET  /health                 → 富健康检查（gateway + providers[状态/延迟/熔断] + 兼容旧格式平铺字段）
    GET  /providers              → 各 Provider 状态/模型/延迟/错误次数/Circuit 状态
    GET  /provider_status        → （保留）各 Provider 详细状态
    GET  /metrics/summary        → 轻量运营指标（period=1h|24h|7d；SQLite 聚合）
    GET  /v1/models              → 别名 + provider/model 清单
    POST /v1/chat/completions    → 统一入口（fast-free / free / deepseek-flash / smart / fallback）
    POST /v1/admin/shutdown      → 仅本机，优雅停服
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import __version__
from .config import PROJ, load_config
from .core import CircuitManager, Engine, HealthMonitor
from .pii_guard import StreamFrameRevealer
from .ulog import UsageLog, scrub, setup_logging

# v1.7：缓存预热用的稳定前缀。
# 上游按「前缀」命中缓存，system 段越稳定、复用越多，命中率越高。
#
# 关键约束：实测上游最小可缓存 prompt 是 256 token，缓存按 128 token 分块。
# 低于这个线预热必然 miss（之前 47 token / 163 token 两版都验证过：hit 恒为 0）。
# 现在 ~280 token，安全高于阈值；这段文本必须长期不变——
# 变了等于换了前缀，预热就失去意义。
WARMUP_SYSTEM = (
    "You are a helpful assistant serving instant-retail operations. "
    "Answer concisely and accurately, and prefer concrete numbers over vague statements.\n"
    "Operating principles:\n"
    "1. When a number is available in the provided data, quote it exactly, including units, "
    "time ranges, and the definition of the metric.\n"
    "2. When a number is not available, say so plainly instead of estimating; state which source "
    "or action would be needed to obtain it.\n"
    "3. Distinguish clearly between verified facts, reasonable inferences, and open questions.\n"
    "4. Prefer a short, structured answer over a long narrative; use lists only when the content "
    "is genuinely enumerable.\n"
    "5. Respect the user's language, and keep the tone professional, direct, and free of filler.\n"
    "6. When the user mentions a specific brand, store, channel, SKU, coupon, or settlement period, "
    "treat those as precise entities and never paraphrase their identifiers.\n"
    "7. If a request spans several data sources, reconcile them explicitly and note any conflicts "
    "rather than silently choosing one.\n"
    "Additional standing guidance:\n"
    "- Prefer tables when comparing more than three items.\n"
    "- Flag any figure that is estimated or projected rather than actual.\n"
    "- When quoting a monetary amount, always state the currency.\n"
    "- If two sources disagree, present both and name the more authoritative one.\n"
    "- Keep units attached to every quantity; do not drop the unit for brevity.\n"
    "- When a date range is given, restate it in the answer so the scope is unambiguous.\n"
)


def _err(message: str, code: str = "router_error", status: int = 502) -> JSONResponse:
    return JSONResponse(status_code=status,
                        content={"error": {"message": scrub(str(message)),
                                           "type": "router_error", "code": code}})


def _meta_headers(meta: Dict[str, Any]) -> Dict[str, str]:
    h = {
        "X-Router-Provider": str(meta.get("provider_used") or ""),
        "X-Router-Model": str(meta.get("model_used") or ""),
        "X-Router-Attempts": str(meta.get("attempts") or ""),
        "X-Router-Fallback": "true" if meta.get("fallback_used") else "false",
    }
    if meta.get("latency_ms") is not None:
        h["X-Router-Latency-Ms"] = str(meta["latency_ms"])
    return h


def _est_cost(rt_, meta: Dict[str, Any], usage: Any) -> Any:
    """v1.3：流式记录用的成本估算（单价未配置 → None，不给假数字）。"""
    try:
        sch = getattr(rt_.engine, "scheduler", None)
        if sch is None or not meta.get("provider_used"):
            return None
        return sch.estimate_cost(f"{meta.get('provider_used')}/{meta.get('model_used')}", usage)
    except Exception:  # noqa: BLE001
        return None


class Runtime:
    def __init__(self) -> None:
        self.cfg: Dict[str, Any] = {}
        self.log = None
        self.usage = None
        self.engine: Engine = None  # type: ignore[assignment]
        self.health: HealthMonitor = None  # type: ignore[assignment]
        self.circuits: CircuitManager = None  # type: ignore[assignment]
        self.log_dir: Path = PROJ / "logs"
        self.started_at = 0.0
        self.server = None


def build_runtime(cfg: Dict[str, Any]) -> Runtime:
    rt = Runtime()
    rt.cfg = cfg
    dir_cfg = str((cfg.get("logging") or {}).get("dir") or "logs")
    log_dir = Path(dir_cfg)
    if not log_dir.is_absolute():
        log_dir = PROJ / log_dir
    rt.log_dir = log_dir
    # 控制台闸门：默认只显示 WARNING+（窗口不再被 INFO trace 刷屏）；文件日志仍 INFO 全量。
    # config.yaml → logging.console_level: "INFO" 可还原为旧行为。
    console_level = str((cfg.get("logging") or {}).get("console_level") or "WARNING")
    rt.log = setup_logging(log_dir, console_level=console_level)
    sqlite_on = bool((cfg.get("logging") or {}).get("sqlite", True))
    rt.usage = UsageLog(log_dir, sqlite_enabled=sqlite_on)
    rt.engine = Engine(cfg, rt.log, rt.usage)
    rt.circuits = CircuitManager(rt.engine)
    rt.engine.circuits = rt.circuits
    rt.health = HealthMonitor(rt.engine)
    rt.engine.health_monitor = rt.health   # v1.3：调度层评分 health 项数据源
    rt.started_at = time.time()
    return rt


def _set_console_title(title: str) -> None:
    """把托管控制台窗口标题改成 title（失败静默：无控制台/畸形句柄不影响服务）。"""
    try:
        import ctypes

        ctypes.windll.kernel32.SetConsoleTitleW(str(title))
    except Exception:  # noqa: BLE001
        pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    rt: Runtime = app.state.rt
    srv = rt.cfg.get("server") or {}
    _set_console_title("AI Router (8890)")
    rt.log.info("=" * 56)
    rt.log.info("AI Router v%s 启动 | http://%s:%s", __version__, srv.get("host"), srv.get("port"))
    for name, prov in rt.engine.providers.items():
        key_state = "就位" if (prov.get("_secret") or prov.get("type") == "codex_gateway") else "缺失"
        rt.log.info("  provider=%-10s type=%-14s key=%s model=%s  retry=%d",
                    name, prov.get("type"), key_state, prov.get("default_model"),
                    rt.engine._max_retries(prov))
    rt.log.info("  aliases: %s", ", ".join(sorted(rt.engine.aliases)) or "(无)")
    c = rt.cfg.get("circuit") or {}
    rt.log.info("  circuit breaker: enabled=%s threshold=%s cooldown=%ss probe=%ss",
                c.get("enabled", True), c.get("threshold", 3), c.get("cooldown_sec", 30),
                c.get("probe_interval_sec", 10))
    health_task = asyncio.create_task(rt.health.loop())
    circuit_task = asyncio.create_task(rt.circuits.loop())
    yield
    for t in (health_task, circuit_task):
        t.cancel()
    for t in (health_task, circuit_task):
        try:
            await t
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass
    await rt.engine.client.aclose()
    rt.log.info("AI Router 关闭")


def create_app(cfg: Dict[str, Any] | None = None) -> FastAPI:
    cfg = cfg or load_config()
    rt = build_runtime(cfg)
    app = FastAPI(title="AI Router", version=__version__, lifespan=lifespan)
    app.state.rt = rt

    @app.get("/health")
    async def health() -> JSONResponse:
        await rt.health.refresh(force=False)
        snap = rt.health.snapshot()
        det = rt.health.details()
        circ = rt.circuits.snapshot()
        providers: Dict[str, Any] = {}
        for name in rt.engine.providers:
            d = det.get(name) or {}
            c = circ.get(name) or {}
            st = str(d.get("status") or "unknown")
            providers[name] = {
                "status": "healthy" if st == "ok" else st,
                "model": d.get("default_model"),
                "latency_ms": d.get("latency_ms"),
                "circuit": c.get("state"),
                "errors": c.get("total_failures"),
            }
        srv = rt.cfg.get("server") or {}
        body: Dict[str, Any] = {
            "status": "ok" if all(v == "ok" for v in snap.values()) else "degraded",
            "gateway": {
                "name": "ai-router",
                "version": __version__,
                "base_url": f"http://{srv.get('host')}:{srv.get('port')}/v1",
                "uptime_sec": int(time.time() - rt.started_at),
            },
            "providers": providers,
        }
        body["cost_guard"] = rt.engine.cost_guard_status()  # v1.2：付费降级额度状态
        body.update(snap)  # 兼容旧格式：{"workbuddy": "ok", ...}
        return JSONResponse(content=body)

    @app.get("/providers")
    async def providers() -> JSONResponse:
        await rt.health.refresh(force=False)
        det = rt.health.details()
        circ = rt.circuits.snapshot()
        out = []
        for name, prov in rt.engine.providers.items():
            d = det.get(name) or {}
            c = circ.get(name) or {}
            out.append({
                "provider": name,
                "label": prov.get("label"),
                "type": prov.get("type"),
                "base_url": prov.get("base_url"),
                "default_model": prov.get("default_model"),
                "has_key": bool(prov.get("_secret")) or prov.get("type") == "codex_gateway",
                "status": d.get("status"),
                "latency_ms": d.get("latency_ms"),
                "errors": c.get("total_failures"),
                "circuit": c.get("state"),
                "consecutive_failures": c.get("consecutive_failures"),
                "cooldown_sec": c.get("cooldown_sec"),
                "last_error": c.get("last_error"),
                "last_check": d.get("last_check"),
            })
        return JSONResponse(content={"providers": out})

    @app.get("/provider_status")
    async def provider_status() -> JSONResponse:
        await rt.health.refresh(force=False)
        return JSONResponse(content=rt.health.details())

    @app.get("/v1/models")
    async def models() -> JSONResponse:
        data = []
        for alias in sorted(rt.engine.aliases):
            a = rt.engine.aliases[alias] or {}
            hops = [x for x in ([a.get("primary")] + list(a.get("fallback") or [])) if x]
            data.append({"id": alias, "object": "model", "owned_by": "ai-router",
                         "description": a.get("description") or "", "routes_to": hops})
        for name, prov in rt.engine.providers.items():
            for m in (prov.get("models") or [prov.get("default_model")]):
                if m:
                    data.append({"id": f"{name}/{m}", "object": "model", "owned_by": name})
        # v1.3：智能调度虚拟模型（router-auto / router-<role>）
        sch = getattr(rt.engine, "scheduler", None)
        if sch is not None and sch.enabled:
            for vm in sch.virtual_models():
                data.append({"id": vm, "object": "model", "owned_by": "ai-router",
                             "description": "智能调度虚拟模型（自动分类→角色→评分选择）"})
        return JSONResponse(content={"object": "list", "data": data})

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        try:
            body = await request.json()
        except Exception:
            return _err("请求体必须是合法 JSON", "bad_request", 400)
        if not isinstance(body, dict):
            return _err("请求体必须是 JSON 对象", "bad_request", 400)
        model = str(body.get("model") or "").strip()
        if not model:
            return _err("缺少 model 字段（推荐: fast-free / smart / fallback）", "bad_request", 400)
        if not body.get("messages"):
            return _err("缺少 messages 字段", "bad_request", 400)

        if body.get("stream"):
            return await _stream(rt, body, hint=request.headers.get("x-task-type"))

        hint = request.headers.get("x-task-type")
        want_debug = str(request.headers.get("x-router-debug") or "").lower() in ("1", "true", "yes") \
            or bool(body.get("router_debug"))
        res = await rt.engine.run_chat(body, ctx={"task_type_hint": hint})
        if not res.ok:
            e = res.error or {}
            return _err(e.get("message") or "上游失败", e.get("code") or "upstream_error",
                        int(e.get("http") or 502))
        msg = res.message or {"role": "assistant", "content": res.content or ""}
        env: Dict[str, Any] = {
            "id": "chatcmpl-" + res.request_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": res.requested_model,
            "choices": [{"index": 0, "message": msg, "finish_reason": res.finish_reason or "stop"}],
        }
        if res.usage:
            env["usage"] = res.usage
        env["x_router"] = {"provider": res.provider_used, "model": res.model_used,
                           "attempts": res.attempts, "fallback_used": res.fallback_used,
                           "latency_ms": res.latency_ms, "skipped": res.skipped}
        # v1.3：调度层观测（task_type/role/complexity/成本；debug 仅显式请求时返回）
        if res.task_type or res.role:
            env["x_router"].update({"task_type": res.task_type, "role": res.role,
                                    "complexity": res.complexity})
        if res.estimated_cost is not None:
            env["x_router"]["estimated_cost"] = res.estimated_cost
        if want_debug and res.debug:
            env["router_debug"] = res.debug
        headers = _meta_headers({
            "provider_used": res.provider_used, "model_used": res.model_used,
            "attempts": res.attempts, "fallback_used": res.fallback_used,
            "latency_ms": res.latency_ms})
        if res.role:
            headers["X-Router-Role"] = str(res.role)
        if res.task_type:
            headers["X-Router-Task-Type"] = str(res.task_type)
        return JSONResponse(content=env, headers=headers)

    async def _stream(rt_: Runtime, body: Dict[str, Any], hint=None):
        client_wants_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        opened = await rt_.engine.open_stream(body, ctx={"task_type_hint": hint})
        if opened.get("error"):
            e = opened["error"]
            return _err(e.get("message") or "上游失败", e.get("code") or "upstream_error",
                        int(e.get("http") or 502))
        meta = opened["meta"]

        if opened["kind"] == "codex":
            payload = opened["payload"]
            content = payload.get("content") or ""
            usage = payload.get("usage")

            async def gen_codex():
                t0 = time.perf_counter()
                done = False
                base = {"id": "chatcmpl-" + str(meta.get("request_id")),
                        "object": "chat.completion.chunk", "created": int(time.time()),
                        "model": body.get("model")}
                try:
                    yield "data: " + json.dumps({**base, "choices": [
                        {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
                        ensure_ascii=False) + "\n\n"
                    step = 48
                    for i in range(0, len(content), step):
                        yield "data: " + json.dumps({**base, "choices": [
                            {"index": 0, "delta": {"content": content[i:i + step]},
                             "finish_reason": None}]}, ensure_ascii=False) + "\n\n"
                        await asyncio.sleep(0.02)
                    yield "data: " + json.dumps({**base, "choices": [
                        {"index": 0, "delta": {}, "finish_reason": "stop"}]}, ensure_ascii=False) + "\n\n"
                    yield "data: [DONE]\n\n"
                    done = True
                finally:
                    rt_.usage.write({
                        "request_id": meta.get("request_id"), "model_requested": meta.get("requested_model"),
                        "alias": meta.get("alias"), "provider_used": meta.get("provider_used"),
                        "model_used": meta.get("model_used"), "chain_tried": meta.get("chain"),
                        "circuit_skips": meta.get("skipped"),
                        "attempts": meta.get("attempts"),
                        "retry_count": max(0, int(meta.get("attempts") or 1) - 1),
                        "fallback_used": meta.get("fallback_used"),
                        "latency_ms": int((time.perf_counter() - t0) * 1000),
                        "status": "ok" if done else "error", "stream": "emulated(codex)",
                        "usage": usage,
                        "task_type": meta.get("task_type"), "role": meta.get("role"),
                        "estimated_cost": _est_cost(rt_, meta, usage),
                        "error_type": None if done else "client_abort",
                        "error": None if done else {"code": "client_abort", "message": "流被中断"},
                    })

            headers = _meta_headers({**meta, "latency_ms": None})
            headers["X-Router-Stream"] = "emulated"
            if meta.get("role"):
                headers["X-Router-Role"] = str(meta["role"])
            if meta.get("task_type"):
                headers["X-Router-Task-Type"] = str(meta["task_type"])
            return StreamingResponse(gen_codex(), media_type="text/event-stream", headers=headers)

        resp = opened["resp"]
        # v1.6：出境 PII 可逆脱敏——响应侧按帧还原占位符
        pii_sess = opened.get("pii_session")
        frame_revealer = StreamFrameRevealer(pii_sess) if pii_sess is not None else None

        async def gen_openai():
            frames = 0
            usage = None
            ttfb_ms = None
            err_text = None
            try:
                async for line in resp.aiter_lines():
                    if ttfb_ms is None and line.startswith("data:"):
                        ttfb_ms = int(time.perf_counter() * 1000.0 - meta["start_ms"])
                    if line.startswith("data:"):
                        ds = line[5:].strip()
                        if ds and ds != "[DONE]":
                            try:
                                j = json.loads(ds)
                            except Exception:
                                j = None
                            if isinstance(j, dict):
                                frames += 1
                                if j.get("usage"):
                                    usage = j["usage"]
                                if (not j.get("choices")) and j.get("usage") and not client_wants_usage:
                                    continue  # 仅为采集 usage 注入的尾块：客户端未请求则不透传
                                if frame_revealer is not None and frame_revealer.apply(j):
                                    # 还原后重新序列化下发
                                    line = "data: " + json.dumps(j, ensure_ascii=False)
                    yield line + "\n"
                # 流末：冲掉被扣住的尾巴（占位符被拆到最后一帧的情况）
                if frame_revealer is not None:
                    for tail_frame in frame_revealer.flush():
                        yield "data: " + json.dumps(tail_frame, ensure_ascii=False) + "\n"
            except Exception as e:  # noqa: BLE001
                err_text = scrub(f"{type(e).__name__}: {e}")
                raise
            finally:
                try:
                    await resp.aclose()
                except Exception:
                    pass
                rt_.usage.write({
                    "request_id": meta.get("request_id"), "model_requested": meta.get("requested_model"),
                    "alias": meta.get("alias"), "provider_used": meta.get("provider_used"),
                    "model_used": meta.get("model_used"), "chain_tried": meta.get("chain"),
                    "circuit_skips": meta.get("skipped"),
                    "attempts": meta.get("attempts"),
                    "retry_count": max(0, int(meta.get("attempts") or 1) - 1),
                    "fallback_used": meta.get("fallback_used"),
                    "latency_ms": int(time.perf_counter() * 1000.0 - meta["start_ms"]),
                    "ttfb_ms": ttfb_ms, "frames": frames,
                    "status": "error" if err_text else "ok", "stream": True, "usage": usage,
                    "task_type": meta.get("task_type"), "role": meta.get("role"),
                    "estimated_cost": _est_cost(rt_, meta, usage),
                    "error_type": "stream_error" if err_text else None,
                    "error": ({"code": "stream_error", "message": err_text} if err_text else None),
                })

        _sh = _meta_headers({**meta, "latency_ms": None})
        if meta.get("role"):
            _sh["X-Router-Role"] = str(meta["role"])
        if meta.get("task_type"):
            _sh["X-Router-Task-Type"] = str(meta["task_type"])
        return StreamingResponse(gen_openai(), media_type="text/event-stream", headers=_sh)

    # ---------------- v1.3：调度层管理接口 ----------------
    @app.get("/router/status")
    async def router_status() -> JSONResponse:
        """调度层总览：角色→候选模型 / Provider 健康 / 熔断状态。"""
        sch = getattr(rt.engine, "scheduler", None)
        if sch is None or not sch.enabled:
            return JSONResponse(content={"status": "disabled", "enabled": False})
        await rt.health.refresh(force=False)
        cs = rt.circuits.snapshot()
        roles = {}
        for name, spec in sch.roles.items():
            cands = list(spec.get("candidates") or [])
            roles[name] = {"primary": cands[0] if cands else None, "candidates": cands,
                           "description": spec.get("description") or ""}
        providers = {}
        for name in rt.engine.providers:
            d = rt.health.states.get(name) or {}
            c = cs.get(name) or {}
            providers[name] = {"health": d.get("status", "unknown"),
                               "circuit": c.get("state", "closed")}
        return JSONResponse(content={
            "status": "ok", "enabled": True, "version": __version__,
            "strict_mode": sch.strict_mode, "scoring_enabled": sch.scoring_enabled,
            "models": sch.virtual_models(), "roles": roles, "providers": providers})

    @app.get("/router/models")
    async def router_models() -> JSONResponse:
        """模型画像（能力/成本/速度/协议/启用）+ 缩略统计。"""
        sch = getattr(rt.engine, "scheduler", None)
        if sch is None or not sch.enabled:
            return JSONResponse(content={"status": "disabled", "data": []})
        db = getattr(rt.usage, "db", None)
        out = []
        for key, prof in sch.profiles.items():
            stats = db.model_stats_get(key, "") if db is not None else None
            out.append({"model": key, "enabled": prof.get("enabled", True),
                        "abilities": prof.get("abilities"), "cost_level": prof.get("cost_level"),
                        "speed_level": prof.get("speed_level"),
                        "context_window": prof.get("context_window"),
                        "supports_tools": prof.get("supports_tools"),
                        "pricing": prof.get("pricing") or {}, "stats": stats})
        return JSONResponse(content={"status": "ok", "data": out})

    @app.get("/router/roles")
    async def router_roles() -> JSONResponse:
        """角色配置与 task_type→role 映射。"""
        sch = getattr(rt.engine, "scheduler", None)
        if sch is None or not sch.enabled:
            return JSONResponse(content={"status": "disabled", "roles": {}})
        return JSONResponse(content={"status": "ok",
                                     "roles": {k: {"description": v.get("description") or "",
                                                   "candidates": v.get("candidates") or []}
                                               for k, v in sch.roles.items()},
                                     "role_map": sch.role_map})

    @app.get("/router/stats")
    async def router_stats() -> JSONResponse:
        """按模型×任务类型的增量统计（含 p95 回算与成本口径说明）。"""
        sch = getattr(rt.engine, "scheduler", None)
        db = getattr(rt.usage, "db", None)
        if sch is None or db is None:
            return JSONResponse(content={"status": "disabled", "data": []})
        db.p95_refresh()
        rows = db.model_stats_all()
        return JSONResponse(content={
            "status": "ok", "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "note": "estimated_cost 按配置单价估算，单价 null 不计入；quality_score 暂无（Arena 未启用）",
            "data": rows})

    @app.get("/metrics/summary")
    async def metrics_summary(period: str = "24h") -> JSONResponse:
        """轻量运营指标（SQLite 聚合，不做 Dashboard）。period=1h|24h|7d。"""
        windows = {"1h": 3600, "24h": 86400, "7d": 7 * 86400}
        if period not in windows:
            return _err(f"period 仅支持 1h / 24h / 7d（收到 {period!r}）", "bad_period", 400)
        since = time.time() - windows[period]
        db = getattr(rt.usage, "db", None)
        data = db.metrics_summary(since) if db is not None else {}
        body: Dict[str, Any] = {
            "period": period,
            "since": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(since)),
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        body.update(data)
        return JSONResponse(content=body)

    @app.post("/v1/admin/cache/warmup")
    async def cache_warmup(request: Request):
        """缓存预热：用稳定的 system 前缀打一次极短请求，把前缀缓存打热。

        背景：上游按前缀命中缓存，稳定的 system 段（角色设定 + 工具定义）命中率最高，
        但进程重启/长空档会让缓存过期。预热把「首个真实请求」的首 token 延迟降下来。

        只读+消耗极小（max_tokens=1），但仍会真实打到上游，所以限制为管理员本机调用。
        """
        host = (request.client.host if request.client else "") or ""
        if host not in ("127.0.0.1", "::1"):
            return _err("仅允许本机调用", "forbidden", 403)
        token = str((cfg.get("security") or {}).get("admin_token") or "")
        if token and request.headers.get("x-admin-token") != token:
            return _err("admin_token 不匹配", "forbidden", 403)

        try:
            payload = await request.json()
        except Exception:  # noqa: BLE001
            payload = {}

        # 预热用的前缀。两种来源：
        #   a) payload["prefix"] —— 调用方给一段真实前缀（比如 Hermes 自己的 system 段）。
        #      这是最有用的形态：预热的就是线上真正要复用的那段前缀。
        #   b) WARMUP_SYSTEM —— 内置的稳定前缀，作为无参数调用时的保底。
        prefix = payload.get("prefix")
        if isinstance(prefix, str) and prefix.strip():
            use_prefix = prefix
            prefix_source = "caller"
        else:
            use_prefix = WARMUP_SYSTEM
            prefix_source = "builtin"

        models = payload.get("models") or []
        if isinstance(models, str):
            models = [models]
        if not models:
            # 默认预热：免费且启用的主力模型（workbuddy 系），别去动付费档
            sch = getattr(rt.engine, "scheduler", None)
            profs = getattr(sch, "profiles", {}) if sch is not None else {}
            models = [k for k, p in profs.items()
                      if p.get("enabled", True) and str(k).startswith("workbuddy/")]
        if not models:
            return _err("未指定 models，且未取到可用的免费模型列表", "no_models", 400)

        # 预热前缀必须超过上游最小可缓存长度。
        # 实测（workbuddy/codebuddy 上游）：缓存按 128 token 分块，
        # prompt < 256 token 一律不命中 —— 预热就是空转。
        # 这里按 ~4.8 字符/token 粗估（英文混合文本实测口径），留出余量取 300。
        _approx_tokens = len(use_prefix) / 4.8
        if _approx_tokens < 300:
            return _err(
                f"预热前缀过短（约 {_approx_tokens:.0f} token < 300），"
                "低于上游最小可缓存长度（实测 256 token / 128 token 分块），"
                "预热不会命中；请换一个更长的前缀",
                "prefix_too_short", 400)

        results = []
        for m in models[:8]:  # 一次最多预热 8 个，避免把上游打满
            t0 = time.perf_counter()
            try:
                r = await rt.engine.run_chat({
                    "model": str(m),
                    "messages": [{"role": "system", "content": use_prefix},
                                 {"role": "user", "content": "ping"}],
                    "max_tokens": 1, "stream": False,
                })
                hit = ((r.usage or {}).get("prompt_cache_hit_tokens")
                       or (r.usage or {}).get("cached_tokens") or 0)
                results.append({
                    "model": str(m), "ok": bool(r.ok),
                    "latency_ms": int((time.perf_counter() - t0) * 1000),
                    "cache_hit_tokens": hit,
                    "error": (r.error or {}).get("code") if r.error else None,
                })
            except Exception as e:  # noqa: BLE001
                results.append({"model": str(m), "ok": False,
                                "error": f"{type(e).__name__}: {str(e)[:120]}"})
        return JSONResponse(content={
            "warmed": len(results), "prefix_source": prefix_source,
            "prefix_chars": len(use_prefix), "results": results})

    @app.post("/v1/admin/shutdown")
    async def shutdown(request: Request):
        host = (request.client.host if request.client else "") or ""
        if host not in ("127.0.0.1", "::1"):
            return _err("仅允许本机调用", "forbidden", 403)
        token = str((cfg.get("security") or {}).get("admin_token") or "")
        if token and request.headers.get("x-admin-token") != token:
            return _err("admin_token 不匹配", "forbidden", 403)
        rt.log.info("收到关闭请求，退出中…")
        if rt.server is not None:
            rt.server.should_exit = True
        return JSONResponse(content={"status": "shutting_down"})

    return app


def main() -> None:
    cfg = load_config()
    srv = cfg.get("server") or {}
    host = str(srv.get("host") or "127.0.0.1")
    port = int(srv.get("port") or 8890)
    app = create_app(cfg)
    rt: Runtime = app.state.rt
    logs = rt.log_dir
    logs.mkdir(parents=True, exist_ok=True)
    pidfile = logs / "router.pid"
    try:
        pidfile.write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        pass
    config = uvicorn.Config(app, host=host, port=port, log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    rt.server = server
    try:
        server.run()
    finally:
        try:
            pidfile.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    main()
