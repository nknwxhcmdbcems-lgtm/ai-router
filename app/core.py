# -*- coding: utf-8 -*-
"""AI Router 核心：Provider 调用、别名路由、重试/降级、健康探测、Provider 独立熔断。"""
from __future__ import annotations

import asyncio
import random
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import httpx

from .scheduler import Scheduler, arena_enabled, run_arena_duel
from .jev_role import JevRoleAdvisor
from .pii_guard import RedactionSession, StreamRevealer, should_redact_provider
from .ulog import scrub

KEEP_FIELDS = ("messages", "temperature", "top_p", "max_tokens", "stop",
               "presence_penalty", "frequency_penalty", "tools", "tool_choice",
               "response_format", "seed", "user", "n")

# v1.7.1：思考控制参数透传。
#
# 背景：KEEP_FIELDS 是白名单，没列的字段会被**静默丢弃**——客户端传了
# `thinking: {type:"disabled"}` 或 `reasoning_effort` 也不会到上游。
# 后果实测（2026-10-21，官方 deepseek-flash 吃 20 行中文表格）：
#   默认（思考开启）→ 11.98s，completion 3709 其中 **reasoning 占 3185**，
#                        真正给正文的只剩 ~524 token，表格被截断；
#   thinking=disabled → 2.22s，completion 627，**reasoning 0**，正文 1160 字符完整。
# 即：思考在 OCR/长表格这类"照抄"任务上既慢又挤占输出预算。
#
# ⚠️ 但**不是所有 provider 都吃这两个参数**（逐个实测 2026-10-21）：
#   zai/glm-5.3 → 400「该模型始终思考，不支持关闭思考；请使用 low、high 或 max」
#   其余（ark/agnes/minimax/deepseek/openrouter/opencode-bridge/workbuddy）都接受
# 所以按 provider 名单放行，不做全局白名单。
THINKING_PARAM_PROVIDERS = {
    "ark", "agnes", "minimax", "deepseek", "openrouter",
    "opencode-bridge", "workbuddy",
}
# 这些 provider 明确拒收 `thinking`（reasoning_effort 它们都收，所以单独放行）
THINKING_BLOCKED_PROVIDERS = {
    "zai",
}
# reasoning_effort 的合法取值（直接透传客户端的值，不做映射）
REASONING_EFFORT_VALUES = ("minimal", "low", "medium", "high", "max")


class RouterError(Exception):
    def __init__(self, message: str, *, code: str = "upstream_error", retryable: bool = False,
                 http: int = 502):
        super().__init__(message)
        self.message = scrub(str(message))[:600]
        self.code = code
        self.retryable = retryable
        self.http = http


@dataclass
class Hop:
    provider: str
    model: str


@dataclass
class RouteResult:
    ok: bool
    request_id: str
    requested_model: str
    alias: Optional[str]
    chain: List[str]
    provider_used: Optional[str] = None
    model_used: Optional[str] = None
    fallback_used: bool = False
    attempts: int = 0
    latency_ms: int = 0
    content: Optional[str] = None
    message: Optional[Dict[str, Any]] = None
    usage: Optional[Dict[str, Any]] = None
    finish_reason: Optional[str] = None
    upstream_id: Optional[str] = None
    error: Optional[Dict[str, Any]] = None
    skipped: List[str] = field(default_factory=list)
    # ---- v1.3：调度层附加字段（默认 None；旧路径不填，行为不变）----
    task_type: Optional[str] = None
    role: Optional[str] = None
    complexity: Optional[int] = None
    estimated_cost: Optional[float] = None
    debug: Optional[Dict[str, Any]] = None


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


class HealthMonitor:
    """Provider 健康探测（/health 的简单映射 + /provider_status 的详情）。"""

    def __init__(self, engine: "Engine") -> None:
        self.engine = engine
        self.log = engine.log
        self.cache_sec = float(engine.timeouts.get("health_cache_sec", 30))
        self.interval_sec = float(engine.timeouts.get("health_interval_sec", 60))
        self.probe_sec = float(engine.timeouts.get("health_probe_sec", 8))
        self.states: Dict[str, Dict[str, Any]] = {
            name: {"status": "unknown", "last_check": None, "latency_ms": None,
                   "last_error": None, "consecutive_failures": 0, "_ts": 0.0}
            for name in engine.providers
        }
        self._lock = asyncio.Lock()

    async def _probe_one(self, name: str) -> None:
        prov = self.engine.providers.get(name) or {}
        spec = prov.get("health") or {}
        url = spec.get("url")
        st = self.states[name]
        if not url:
            st.update(status="unknown", last_error="未配置 health.url", _ts=time.time())
            return
        headers = {}
        if spec.get("auth") and prov.get("_secret"):
            headers["Authorization"] = "Bearer " + str(prov.get("_secret"))
        t0 = _now_ms()
        try:
            r = await self.engine.client.get(url, headers=headers, timeout=self.probe_sec)
            accept = set(spec.get("accept_status") or [])
            ok = (200 <= r.status_code < 300) or (r.status_code in accept)
            st.update(latency_ms=int(_now_ms() - t0), last_check=time.strftime("%Y-%m-%d %H:%M:%S"),
                      _ts=time.time())
            if ok:
                if st["status"] != "ok":
                    self.log.info("health: %s -> ok", name)
                st.update(status="ok", last_error=None, consecutive_failures=0)
                self.engine.note_upstream_ok(name)
            else:
                if st["status"] != "down":
                    self.log.warning("health: %s -> down (HTTP %s)", name, r.status_code)
                st.update(status="down", last_error=f"HTTP {r.status_code}",
                          consecutive_failures=st["consecutive_failures"] + 1)
        except Exception as e:
            st.update(latency_ms=int(_now_ms() - t0), last_check=time.strftime("%Y-%m-%d %H:%M:%S"),
                      _ts=time.time())
            if st["status"] != "down":
                self.log.warning("health: %s -> down (%s)", name, type(e).__name__)
            st.update(status="down", last_error=scrub(f"{type(e).__name__}: {e}")[:200],
                      consecutive_failures=st["consecutive_failures"] + 1)
            # v0.3：smart 上游持续不可达才请求 Supervisor 恢复（禁直接杀/启）；
            # 短暂重启窗口（stop→start 间隙）不误触发：需连续 down ≥ probe_grace_sec。
            try:
                sup_cfg = self.engine.cfg.get("supervisor") or {}
                self.engine.note_upstream_failure(name, float(sup_cfg.get("probe_grace_sec") or 90))
            except Exception:  # noqa: BLE001
                pass

    async def refresh(self, force: bool = False) -> None:
        async with self._lock:
            now = time.time()
            jobs = [self._probe_one(n) for n, st in self.states.items()
                    if force or (now - float(st.get("_ts") or 0)) > self.cache_sec]
            if jobs:
                await asyncio.gather(*jobs, return_exceptions=True)

    def snapshot(self) -> Dict[str, str]:
        return {name: str(st["status"]) for name, st in self.states.items()}

    def details(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for name, st in self.states.items():
            prov = self.engine.providers.get(name) or {}
            out[name] = {
                "status": st["status"],
                "type": prov.get("type"),
                "label": prov.get("label"),
                "base_url": prov.get("base_url"),
                "default_model": prov.get("default_model"),
                "has_key": bool(prov.get("_secret")) or prov.get("type") == "codex_gateway",
                "last_check": st.get("last_check"),
                "latency_ms": st.get("latency_ms"),
                "consecutive_failures": st.get("consecutive_failures"),
                "last_error": st.get("last_error"),
            }
        return out

    async def loop(self) -> None:
        while True:
            try:
                await self.refresh(force=True)
            except Exception as e:  # noqa: BLE001
                self.log.warning("health loop: %s", e)
            await asyncio.sleep(max(15.0, self.interval_sec))


class CircuitBreaker:
    """单个 Provider 的独立熔断器：CLOSED →(连续失败≥阈值) OPEN →(冷却) HALF_OPEN →(探测) CLOSED/OPEN。"""

    def __init__(self, name: str, cfg: Dict[str, Any], log, sink=None) -> None:
        self.name = name
        self.log = log
        self.sink = sink  # v1.2：熔断事件回调（provider, event, detail）
        c = cfg or {}
        self.enabled = bool(c.get("enabled", True))
        self.threshold = max(1, int(c.get("threshold", 3)))
        self.base_cooldown = max(1.0, float(c.get("cooldown_sec", 30)))
        self.max_cooldown = max(self.base_cooldown, float(c.get("max_cooldown_sec", 300)))
        self.state = "closed"
        self.consecutive_failures = 0
        self.total_failures = 0
        self.total_trips = 0
        self.cooldown_sec = self.base_cooldown
        self.opened_at = 0.0
        self.last_error: Optional[str] = None
        self.last_failure_at: Optional[str] = None

    def before(self) -> Tuple[bool, str]:
        """请求放行判断：仅 CLOSED 放行；OPEN/HALF_OPEN 跳过（恢复探测由后台循环负责）。"""
        if not self.enabled:
            return True, ""
        if self.state == "closed":
            return True, ""
        return False, f"circuit_{self.state}"

    def record_success(self) -> None:
        if not self.enabled:
            return
        was = self.state
        self.state = "closed"
        self.consecutive_failures = 0
        self.cooldown_sec = self.base_cooldown
        self.opened_at = 0.0
        if was != "closed":
            self.log.info("circuit: %s -> CLOSED（已恢复）", self.name)
            if self.sink is not None:
                try:
                    self.sink(self.name, "recovered", f"was={was}")
                except Exception:  # noqa: BLE001
                    pass

    def record_failure(self, reason: str) -> None:
        if not self.enabled:
            return
        self.consecutive_failures += 1
        self.total_failures += 1
        self.last_error = str(reason)[:200]
        self.last_failure_at = time.strftime("%Y-%m-%d %H:%M:%S")
        if self.state == "half_open":
            self.cooldown_sec = min(self.cooldown_sec * 2.0, self.max_cooldown)
            self._open()
            return
        if self.state == "closed" and self.consecutive_failures >= self.threshold:
            self.cooldown_sec = self.base_cooldown
            self._open()

    def _open(self) -> None:
        self.state = "open"
        self.opened_at = time.time()
        self.total_trips += 1
        self.log.warning("circuit: %s -> OPEN（连续失败 %d，冷却 %.0fs，最近错误: %s）",
                         self.name, self.consecutive_failures, self.cooldown_sec, self.last_error)
        if self.sink is not None:
            try:
                self.sink(self.name, "open",
                          f"连续失败 {self.consecutive_failures}，冷却 {self.cooldown_sec:.0f}s：{self.last_error}")
            except Exception:  # noqa: BLE001
                pass

    def due_for_probe(self) -> bool:
        return (self.enabled and self.state == "open"
                and (time.time() - self.opened_at) >= self.cooldown_sec)

    def begin_probe(self) -> None:
        self.state = "half_open"

    def snapshot(self) -> Dict[str, Any]:
        return {
            "state": self.state,
            "enabled": self.enabled,
            "threshold": self.threshold,
            "consecutive_failures": self.consecutive_failures,
            "total_failures": self.total_failures,
            "total_trips": self.total_trips,
            "cooldown_sec": round(self.cooldown_sec, 1),
            "opened_at": (time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.opened_at))
                          if self.opened_at else None),
            "last_error": self.last_error,
            "last_failure_at": self.last_failure_at,
        }


class CircuitManager:
    """全部 Provider 的熔断器集合 + 后台探测循环（互不影响）。"""

    COUNTABLE = {"timeout", "connect_error", "upstream_retryable", "provider_auth", "bad_upstream"}

    def __init__(self, engine: "Engine") -> None:
        self.engine = engine
        self.log = engine.log
        c = engine.cfg.get("circuit") or {}
        self.interval = max(2.0, float(c.get("probe_interval_sec", 10)))
        self.probe_timeout = max(1.0, float(c.get("probe_timeout_sec", 5)))
        self.breakers: Dict[str, CircuitBreaker] = {
            name: CircuitBreaker(name, c, engine.log, sink=self._sink) for name in engine.providers}

    def _sink(self, provider: str, event: str, detail: str = "") -> None:
        """熔断事件落 SQLite（circuit_events；供指标聚合，与熔断状态持久化无关）。"""
        try:
            db = getattr(self.engine.usage, "db", None)
            if db is not None:
                db.record_circuit_event(provider, event, detail)
        except Exception:  # noqa: BLE001
            pass

    def before(self, name: str) -> Tuple[bool, str]:
        b = self.breakers.get(name)
        return b.before() if b else (True, "")

    def record_success(self, name: str) -> None:
        b = self.breakers.get(name)
        if b:
            b.record_success()

    def record_failure(self, name: str, err: "RouterError") -> None:
        b = self.breakers.get(name)
        if b and err is not None and err.code in self.COUNTABLE:
            b.record_failure(f"{err.code}: {err.message}")

    def snapshot(self) -> Dict[str, Any]:
        return {name: b.snapshot() for name, b in self.breakers.items()}

    async def loop(self) -> None:
        while True:
            try:
                for name, b in self.breakers.items():
                    if b.due_for_probe():
                        b.begin_probe()
                        self.log.info("circuit: %s -> HALF_OPEN（冷却结束，健康探测…）", name)
                        ok, detail = await self.engine.probe_provider(name, self.probe_timeout)
                        if ok:
                            b.record_success()
                            self.log.info("circuit: %s 探测成功（%s）", name, detail)
                        else:
                            b.record_failure(f"probe_failed: {detail}")
                            self.log.warning("circuit: %s 探测失败（%s），保持 OPEN", name, detail)
            except Exception as e:  # noqa: BLE001
                self.log.warning("circuit loop: %s", e)
            await asyncio.sleep(self.interval)


class Engine:
    def __init__(self, cfg: Dict[str, Any], log, usage) -> None:
        self.cfg = cfg
        self.log = log
        self.usage = usage
        self.providers: Dict[str, Dict[str, Any]] = cfg.get("providers") or {}
        self.aliases: Dict[str, Dict[str, Any]] = cfg.get("aliases") or {}
        self.timeouts: Dict[str, Any] = cfg.get("timeouts") or {}
        # v1.6：出境 PII 可逆脱敏（借鉴 magpie 网关中间件机制）
        self.pii_cfg: Dict[str, Any] = cfg.get("pii") or {}
        retry_cfg = cfg.get("retry") or {}
        self.max_retries = max(0, int(retry_cfg.get("max_retries", 2)))
        backoff = retry_cfg.get("backoff_sec") or [1, 2]
        self.backoff = [max(0.0, float(x)) for x in backoff] or [1.0]
        # v0.3 §31/§32：调用者标注 + 请求链追踪（事件钩子对全部上游请求生效）
        self.client = httpx.AsyncClient(
            headers={"User-Agent": "ai-router/1.1", "X-Caller": "ai-router"},
            event_hooks={"request": [self._on_upstream_request]})
        self.circuits: Optional[CircuitManager] = None  # 由 main.build_runtime 注入
        self._down_since: Dict[str, float] = {}   # v0.3：持续不可用计时（宽限期内不请求恢复）
        # v1.2 P0-2：Paid Fallback 成本护栏（按请求次数硬限制；费用口径不估算）
        cg = cfg.get("cost_guard") or {}
        self.cost_guard: Dict[str, Any] = {
            "enabled": bool(cg.get("paid_fallback_enabled", False)),
            "paid_providers": [str(x) for x in (cg.get("paid_providers") or ["deepseek"])],
            "exempt_aliases": [str(x) for x in (cg.get("exempt_aliases") or ["smart"])],
            "hour_limit": int(cg.get("max_paid_fallback_requests_per_hour") or 0),
            "day_limit": int(cg.get("max_paid_fallback_requests_per_day") or 0),
        }
        # v1.3：多模型智能调度（roles/model_profiles/router 全部来自配置；异常一律回退旧路径）
        self.scheduler = Scheduler(cfg, log)
        self.scheduler.bind(self)
        # v1.4：Jev 档位判断（可选；未启用/无密钥 → None，路由行为与 v1.3 完全一致）
        self.jev_advisor: Optional[JevRoleAdvisor] = None
        try:
            _jv = ((cfg.get("router") or {}).get("classifier") or {}).get("jev") or {}
            if isinstance(_jv, dict) and _jv.get("enabled"):
                adv = JevRoleAdvisor(_jv, log)
                if adv.api_key():
                    self.jev_advisor = adv
                    log.info("Jev 档位判断已启用 | mode=%s roles=%s", adv.mode, ",".join(adv.roles))
                else:
                    log.warning("Jev 档位判断已启用但取不到 API Key（%s），本项已禁用",
                                _jv.get("api_key_file"))
        except Exception as e:  # noqa: BLE001
            log.warning("Jev 档位判断初始化失败，本项已禁用: %s", e)
        self._inflight: Dict[str, int] = {}   # v1.3：在途请求计数（评分 load 项用）
        self.health_monitor = None            # v1.3：由 main.build_runtime 注入（评分 health 项用）

    # ---------------- v0.3：追踪 与 Supervisor 恢复 ----------------
    async def _on_upstream_request(self, request: "httpx.Request") -> None:
        """为每个上游请求注入 X-Request-ID 并落一行 trace（8890/8898 日志可对账）。"""
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:24]
        request.headers["X-Request-ID"] = rid
        try:
            self.log.info("trace: -> %s (X-Request-ID=%s)", request.url, rid)
        except Exception:  # noqa: BLE001
            pass

    def is_supervised_upstream(self, name: str) -> bool:
        """判断该 provider 是否指向由 Supervisor 管理的网关（8898）。"""
        sup = self.cfg.get("supervisor") or {}
        if not sup.get("enabled", True):
            return False
        gb = str(sup.get("gateway_base") or "http://127.0.0.1:8898")
        gb = gb.replace("http://", "").replace("https://", "").rstrip("/")
        if not gb:
            return False
        return gb in str((self.providers.get(name) or {}).get("base_url") or "")

    def maybe_request_recovery(self, name: str, reason: str = "smart_upstream_unavailable") -> None:
        """8898 不可用的统一处置：只"请求" Supervisor（禁止直接 taskkill / 直接 start.bat）。"""
        if not self.is_supervised_upstream(name):
            return
        sup = self.cfg.get("supervisor") or {}
        try:
            from . import supervisor_client
            asyncio.get_running_loop()  # 无事件循环则跳过（只记录）
            asyncio.ensure_future(supervisor_client.request_start(
                reason=reason, base_url=sup.get("base_url"),
                min_interval=float(sup.get("min_interval_sec") or 60),
                log=self.log))
        except Exception as e:  # noqa: BLE001
            self.log.warning("supervisor recovery request skipped: %s", e)

    def note_upstream_failure(self, name: str, grace_sec: float,
                              reason: str = "smart_upstream_unavailable") -> None:
        """记录 smart 上游失败起点；持续不可用 ≥ grace 才真正请求 Supervisor 恢复。

        避免正常重启窗口（stop→start 间隙，数十秒）被误判为"需要外部拉起"；
        真正持续故障（≥grace）仍会请求恢复——仅当该 provider 指向 8898 才生效。
        """
        if not self.is_supervised_upstream(name):
            return
        try:
            if name not in self._down_since:
                self._down_since[name] = time.time()
            if time.time() - self._down_since[name] >= max(0.0, float(grace_sec)):
                self.maybe_request_recovery(name, reason=reason)
        except Exception as e:  # noqa: BLE001
            self.log.warning("note_upstream_failure: %s", e)

    def note_upstream_ok(self, name: str) -> None:
        """上游恢复可用 → 清除持续不可用计时。"""
        self._down_since.pop(name, None)

    # ---------------- 路由解析 ----------------
    def _parse_hop(self, s: Optional[str]) -> Optional[Hop]:
        if not s or "/" not in str(s):
            return None
        p, m = str(s).split("/", 1)
        p, m = p.strip(), m.strip()
        if p not in self.providers or not m:
            return None
        return Hop(p, m)

    def resolve(self, model: str) -> Dict[str, Any]:
        model = (model or "").strip()
        if model in self.aliases:
            a = self.aliases.get(model) or {}
            hops: List[Hop] = []
            for hs in [a.get("primary")] + list(a.get("fallback") or []):
                h = self._parse_hop(hs)
                if h and not any(x.provider == h.provider and x.model == h.model for x in hops):
                    hops.append(h)
            return {"alias": model, "hops": hops, "unknown": not hops}
        if "/" in model:
            p, m = model.split("/", 1)
            if p.strip() in self.providers and m.strip():
                return {"alias": None, "hops": [Hop(p.strip(), m.strip())], "unknown": False}
            return {"alias": None, "hops": [], "unknown": True}
        for name, prov in self.providers.items():
            if model and (model == prov.get("default_model") or model in (prov.get("models") or [])):
                return {"alias": None, "hops": [Hop(name, model)], "unknown": False}
        return {"alias": None, "hops": [], "unknown": True}

    # ---------------- v1.3：调度层路由（router-* / routing 覆盖；异常必回退旧路径） ----------------
    def resolve_route(self, body: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """路由解析统一入口（v1.3）：
        - 旧路径（普通别名 / provider/model）：行为与 resolve() 完全一致，仅附带分类元数据；
        - 新路径：router-* 虚拟模型 或 请求体 routing.{role|model} 覆盖 → 调度层评分选择；
        - 任何异常：回退 resolve()（旧行为），绝不让调度层拖垮请求。
        """
        ctx = ctx or {}
        requested = str(body.get("model") or "").strip()
        out: Dict[str, Any] = {"alias": None, "hops": [], "unknown": False, "plan": None,
                               "task_type": None, "role": None, "complexity": None,
                               "debug": None, "error": None}
        sch = getattr(self, "scheduler", None)
        routing = body.get("routing") if isinstance(body.get("routing"), dict) else {}
        try:
            use_router = bool(sch and sch.enabled and
                              (sch.is_router_model(requested) or routing.get("role")
                               or routing.get("model")))
            if use_router:
                hint = (str(routing.get("task_type")) if routing.get("task_type") else None) \
                    or ctx.get("task_type_hint")
                if routing.get("model"):
                    # 显式指定模型（优先级最高）：沿旧解析取其链；strict_mode 下熔断直接失败
                    target = str(routing.get("model"))
                    legacy = self.resolve(target)
                    out.update(alias=legacy.get("alias"), hops=legacy.get("hops") or [],
                               unknown=legacy.get("unknown") or not legacy.get("hops"))
                    try:
                        a = sch.classify(body, hint=hint)
                        out.update(task_type=a.task_type, complexity=a.complexity)
                    except Exception:  # noqa: BLE001
                        pass
                    if sch.strict_mode and out["hops"]:
                        prov = out["hops"][0].provider
                        try:
                            cs = self.circuits.snapshot() if self.circuits else {}
                            if str((cs.get(prov) or {}).get("state")) == "open":
                                out["error"] = {
                                    "code": "circuit_open_strict", "http": 503,
                                    "message": f"指定模型「{target}」的 Provider「{prov}」熔断中；"
                                               f"strict_mode=true 直接返回失败"}
                        except Exception:  # noqa: BLE001
                            pass
                    return out
                plan = sch.select(body, requested, hint=hint,
                                  jev_role=ctx.get("jev_role"), jev_info=ctx.get("jev_info"))
                out["plan"] = plan
                out.update(task_type=plan.get("task_type"), role=plan.get("role"))
                a = plan.get("assessment") or {}
                out["complexity"] = a.get("complexity")
                if plan.get("handled") and not plan.get("error"):
                    out["debug"] = sch.build_debug(plan, requested)
                if plan.get("error"):
                    out["error"] = plan["error"]
                    out["hops"] = []
                    return out
                hops: List[Hop] = []
                for h in plan.get("hops") or []:
                    hp = self._parse_hop(h)
                    if hp:
                        hops.append(hp)
                out["hops"] = hops
                out["unknown"] = not hops
                return out
            # ---- 旧路径（行为不变；仅记录分类，供统计/学习）----
            legacy = self.resolve(requested)
            out.update(alias=legacy.get("alias"), hops=legacy.get("hops") or [],
                       unknown=legacy.get("unknown"))
            if sch and sch.enabled:
                try:
                    a = sch.classify(body, hint=ctx.get("task_type_hint"))
                    out.update(task_type=a.task_type, complexity=a.complexity)
                except Exception:  # noqa: BLE001
                    pass
            return out
        except Exception as e:  # noqa: BLE001
            self.log.warning("resolve_route 调度层异常，回退旧路由: %s", e)
            legacy = self.resolve(requested)
            out.update(alias=legacy.get("alias"), hops=legacy.get("hops") or [],
                       unknown=legacy.get("unknown"), plan=None, debug=None, error=None)
            return out

    async def resolve_route_async(self, body: Dict[str, Any],
                                  ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """路由解析（异步版）：需要时先问 Jev 该走哪个档位，再走同步 resolve_route。

        - 仅对 `router-auto` 生效（显式 routing.role / routing.model / router-<role> 一律不覆盖）；
        - 仅当调度器判定「规则不确定」（mode=weak）或 mode=always；
        - Jev 超时/失败/低置信 → 不带 jev_role，静默回落规则档位（已在 advisor 内留痕）。
        """
        ctx = dict(ctx or {})
        sch = getattr(self, "scheduler", None)
        adv = getattr(self, "jev_advisor", None)
        try:
            routing = body.get("routing") if isinstance(body.get("routing"), dict) else {}
            requested = str(body.get("model") or "").strip()
            auto_only = bool(sch and requested == "%s-auto" % sch.model_prefix)
            if (adv is not None and sch is not None and sch.jev_enabled and auto_only
                    and not routing.get("role") and not routing.get("model")):
                hint = (str(routing.get("task_type")) if routing.get("task_type") else None) \
                    or ctx.get("task_type_hint")
                a = sch.classify(body, hint=hint)
                if sch.jev_should_ask(body, a, hint=hint):
                    rule_role = sch.role_map.get(a.task_type) or "fast"
                    info = await adv.decide(self.client, body, sch.roles, rule_role)
                    if info:
                        ctx["jev_info"] = {k: info.get(k) for k in
                                           ("role", "confidence", "ms", "cost", "rule_role",
                                            "changed", "fell_back", "masked")}
                        if info.get("role"):
                            ctx["jev_role"] = info["role"]
        except Exception as e:  # noqa: BLE001
            self.log.warning("Jev 档位判断异常，回落规则档位: %s", e)
        return self.resolve_route(body, ctx)

    # ---------------- 调用工具 ----------------
    def _timeout(self, prov: Dict[str, Any]) -> httpx.Timeout:
        t = float(prov.get("timeout_sec") or self.timeouts.get("default_sec", 120))
        return httpx.Timeout(t, connect=10.0)

    def _max_retries(self, prov: Dict[str, Any]) -> int:
        spec = prov.get("retry") or {}
        if "max_retries" in spec:
            return max(0, int(spec["max_retries"]))
        return self.max_retries

    # ---------------- v1.6：出境 PII 可逆脱敏 ----------------
    def _pii_should(self, prov: Dict[str, Any], body: Dict[str, Any]) -> bool:
        """本次请求是否对该 provider 做出境脱敏。

        - `pii.enabled` 总开关
        - `body["pii"]` per-request 覆盖（False = 本次不脱敏，需要原值的场景用）
        - `pii.exempt` / `pii.only` 控制 provider 范围
        """
        pii = self.pii_cfg or {}
        if not pii.get("enabled"):
            return False
        ov = body.get("pii") if isinstance(body, dict) else None
        if isinstance(ov, bool) and not ov:
            return False
        return should_redact_provider(prov, pii)

    def _pii_prepare(self, prov: Dict[str, Any], body: Dict[str, Any]
                     ) -> Tuple[Optional[RedactionSession], Dict[str, Any]]:
        """返回 (session, 出境用 body 副本)。不脱敏时 session=None、body 原样。"""
        if not self._pii_should(prov, body):
            return None, body
        try:
            session = RedactionSession(enabled=True)
            return session, session.redact_body(body)
        except Exception as e:  # noqa: BLE001 —— 脱敏失败一律放行原文
            self.log.warning("PII 脱敏初始化失败，本次放行原文: %s", scrub(str(e))[:120])
            return None, body

    # ---------------- v1.3：Paid Fallback Cost Guard ----------------
    def paid_fallback_block(self, provider_name: str, hop_idx: int, alias: Optional[str]) -> str:
        """自动付费降级额度检查：返回空串放行；非空为拦截原因（PAID_FALLBACK_BUDGET_EXCEEDED）。

        规则：仅拦截「降级链里出现的付费 Provider」（hop_idx>0）；显式请求（smart / fallback /
        provider/model 直连）不受限。计数口径 = 请求次数（不估算费用）。
        """
        cg = self.cost_guard
        if not cg.get("enabled"):
            return ""
        if hop_idx <= 0 or provider_name not in cg["paid_providers"]:
            return ""
        if alias and alias in cg["exempt_aliases"]:
            return ""
        db = getattr(self.usage, "db", None)
        if db is None:
            return ""
        now = time.time()
        used_h = db.paid_fallback_count(now - 3600, cg["paid_providers"], cg["exempt_aliases"])
        used_d = db.paid_fallback_count(now - 86400, cg["paid_providers"], cg["exempt_aliases"])
        if cg["hour_limit"] and used_h >= cg["hour_limit"]:
            return (f"近1小时自动付费降级已用 {used_h}/{cg['hour_limit']} 次，"
                    f"已达上限，暂停至额度窗口恢复（显式调用 fallback/smart 不受限）")
        if cg["day_limit"] and used_d >= cg["day_limit"]:
            return (f"近24小时自动付费降级已用 {used_d}/{cg['day_limit']} 次，"
                    f"已达上限，暂停至额度窗口恢复（显式调用 fallback/smart 不受限）")
        return ""

    def cost_guard_status(self) -> Dict[str, Any]:
        cg = self.cost_guard
        st: Dict[str, Any] = {
            "enabled": cg.get("enabled"),
            "paid_providers": cg.get("paid_providers"),
            "exempt_aliases": cg.get("exempt_aliases"),
            "hour_limit": cg.get("hour_limit"), "day_limit": cg.get("day_limit"),
        }
        db = getattr(self.usage, "db", None)
        if cg.get("enabled") and db is not None:
            now = time.time()
            st["used_last_hour"] = db.paid_fallback_count(now - 3600, cg["paid_providers"],
                                                          cg["exempt_aliases"])
            st["used_last_day"] = db.paid_fallback_count(now - 86400, cg["paid_providers"],
                                                         cg["exempt_aliases"])
        return st

    def _headers(self, prov: Dict[str, Any]) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if prov.get("_secret"):
            h["Authorization"] = "Bearer " + str(prov["_secret"])
        return h

    def _build_payload(self, body: Dict[str, Any], model: str, stream: bool,
                       prov: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        payload = {k: body[k] for k in KEEP_FIELDS if k in body}
        payload["model"] = model
        # v1.7.1：按 provider 放行思考控制参数（见 THINKING_PARAM_PROVIDERS 注释）
        pname = str((prov or {}).get("name") or "")
        if pname in THINKING_PARAM_PROVIDERS and pname not in THINKING_BLOCKED_PROVIDERS:
            th = body.get("thinking")
            if isinstance(th, dict) and th.get("type") in ("enabled", "disabled"):
                payload["thinking"] = {"type": th["type"]}
        eff = body.get("reasoning_effort")
        if isinstance(eff, str) and eff.lower() in REASONING_EFFORT_VALUES:
            payload["reasoning_effort"] = eff.lower()
        if stream:
            payload["stream"] = True
            if body.get("stream_options"):
                payload["stream_options"] = body["stream_options"]
            else:
                payload["stream_options"] = {"include_usage": True}
        return payload

    def _classify_http(self, prov: Dict[str, Any], status: int, text: str) -> RouterError:
        name = prov.get("name") or "?"
        snippet = scrub((text or "")[:300]).replace("\n", " ")
        if status in (400, 404, 422):
            return RouterError(f"[{name}] HTTP {status}: {snippet}", code="bad_request",
                               retryable=False, http=400)
        if status in (401, 402, 403):
            return RouterError(f"[{name}] HTTP {status}: {snippet}", code="provider_auth",
                               retryable=False, http=502)
        if status == 429 or status >= 500:
            return RouterError(f"[{name}] HTTP {status}: {snippet}", code="upstream_retryable",
                               retryable=True, http=502)
        return RouterError(f"[{name}] HTTP {status}: {snippet}", code="upstream_error",
                           retryable=False, http=502)

    async def probe_provider(self, name: str, timeout: float = 5.0) -> Tuple[bool, str]:
        """轻量健康探测（GET health.url），供熔断器 HALF_OPEN 恢复判定。"""
        prov = self.providers.get(name) or {}
        spec = prov.get("health") or {}
        url = spec.get("url")
        if not url:
            return False, "未配置 health.url"
        headers: Dict[str, str] = {}
        if spec.get("auth") and prov.get("_secret"):
            headers["Authorization"] = "Bearer " + str(prov["_secret"])
        try:
            r = await self.client.get(url, headers=headers, timeout=timeout)
            accept = set(spec.get("accept_status") or [])
            ok = (200 <= r.status_code < 300) or (r.status_code in accept)
            return ok, f"HTTP {r.status_code}"
        except Exception as e:  # noqa: BLE001
            return False, scrub(f"{type(e).__name__}: {e}")[:150]

    async def _call_openai_json(self, prov: Dict[str, Any], model: str, body: Dict[str, Any]) -> Dict[str, Any]:
        url = str(prov["base_url"]).rstrip("/") + "/chat/completions"
        payload = self._build_payload(body, model, stream=False, prov=prov)
        try:
            r = await self.client.post(url, json=payload, headers=self._headers(prov),
                                       timeout=self._timeout(prov))
        except httpx.TimeoutException as e:
            raise RouterError(f"[{prov['name']}] 超时({type(e).__name__})", code="timeout",
                              retryable=True) from e
        except httpx.HTTPError as e:
            raise RouterError(f"[{prov['name']}] 连接失败({type(e).__name__})", code="connect_error",
                              retryable=True) from e
        if r.status_code != 200:
            raise self._classify_http(prov, r.status_code, r.text)
        try:
            return r.json()
        except Exception as e:
            raise RouterError(f"[{prov['name']}] 响应不是 JSON", code="bad_upstream",
                              retryable=True) from e

    def _flatten_messages(self, messages: List[Dict[str, Any]]) -> str:
        system_parts, convo = [], []
        for m in messages:
            role = str(m.get("role") or "user")
            content = m.get("content")
            if isinstance(content, list):
                content = "".join(str(x.get("text") or "") if isinstance(x, dict) else str(x)
                                  for x in content)
            content = str(content or "")
            if role == "system":
                system_parts.append(content)
            else:
                label = {"user": "用户", "assistant": "助手", "tool": "工具结果",
                         "function": "工具结果"}.get(role, role)
                convo.append(f"[{label}] {content}")
        task = ""
        if system_parts:
            task += "【系统设定】\n" + "\n".join(system_parts) + "\n\n"
        task += "以下是对话记录：\n" + "\n".join(convo)
        task += ("\n\n请直接输出「助手」对最后一条用户消息的回复内容本身；"
                 "不要解释任务、不要复述对话、不要调用工具。")
        return task

    async def _call_codex_json(self, prov: Dict[str, Any], model: str, body: Dict[str, Any]) -> Dict[str, Any]:
        task = self._flatten_messages(body.get("messages") or [])
        url = str(prov["base_url"]).rstrip("/") + "/v1/agent/run"
        t = float(prov.get("timeout_sec") or 600)
        payload = {"task": task, "timeout": int(t), "wait": True,
                   "metadata": {"source_agent": "ai-router"}}
        try:
            r = await self.client.post(url, json=payload,
                                       headers={"Content-Type": "application/json"},
                                       timeout=httpx.Timeout(t + 30.0, connect=10.0))
        except httpx.TimeoutException as e:
            raise RouterError(f"[{prov['name']}] 超时", code="timeout", retryable=False) from e
        except httpx.HTTPError as e:
            raise RouterError(f"[{prov['name']}] 连接失败({type(e).__name__})", code="connect_error",
                              retryable=True) from e
        if r.status_code != 200:
            raise self._classify_http(prov, r.status_code, r.text)
        try:
            j = r.json()
        except Exception as e:
            raise RouterError(f"[{prov['name']}] 响应不是 JSON", code="bad_upstream",
                              retryable=True) from e
        status = j.get("status")
        if status != "success":
            err = j.get("error") or {}
            raise RouterError(f"[{prov['name']}] codex_{status}: {scrub(str(err.get('message') or status))[:200]}",
                              code="codex_" + str(status), retryable=False, http=502)
        output = j.get("output") or ""
        _u = j.get("usage")
        if isinstance(_u, dict) and "total" in _u:
            _t = _u.get("total") or {}
            _u = {k: v for k, v in {"prompt_tokens": _t.get("inputTokens"),
                                   "completion_tokens": _t.get("outputTokens"),
                                   "total_tokens": _t.get("totalTokens"),
                                   "cached_input_tokens": _t.get("cachedInputTokens")}.items() if v is not None}
        return {"id": j.get("request_id"), "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": output},
                             "finish_reason": "stop"}],
                "usage": _u}

    async def _dispatch(self, prov: Dict[str, Any], model: str, body: Dict[str, Any]) -> Dict[str, Any]:
        # v1.6：出境前脱敏（可逆）——本次 hop 独立 session，失败重试不串味
        session, body_out = self._pii_prepare(prov, body)
        if prov.get("type") == "codex_gateway":
            data = await self._call_codex_json(prov, model, body_out)
        else:
            data = await self._call_openai_json(prov, model, body_out)
        if session is not None:
            # 入境还原：占位符 → 原文（失败不影响正常返回）
            try:
                session.reveal_obj(data)
            except Exception:  # noqa: BLE001
                pass
        return data

    async def _dispatch_counted(self, prov: Dict[str, Any], model: str,
                                body: Dict[str, Any]) -> Dict[str, Any]:
        """v1.3：包一层在途计数（评分 load 项用），异常/取消均保证归还。"""
        name = str(prov.get("name") or "")
        self._inflight[name] = self._inflight.get(name, 0) + 1
        try:
            return await self._dispatch(prov, model, body)
        finally:
            self._inflight[name] = max(0, self._inflight.get(name, 0) - 1)

    # ---------------- 主流程（非流式） ----------------
    async def run_chat(self, body: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None) -> RouteResult:
        requested = str(body.get("model") or "")
        route = await self.resolve_route_async(body, ctx)
        rid = uuid.uuid4().hex[:24]
        t0 = _now_ms()
        tried: List[str] = []
        skipped: List[str] = []
        if route.get("error"):
            err = route["error"] or {}
            res = RouteResult(ok=False, request_id=rid, requested_model=requested,
                              alias=route.get("alias"), chain=[], latency_ms=0,
                              task_type=route.get("task_type"), role=route.get("role"),
                              complexity=route.get("complexity"),
                              error={"code": err.get("code") or "router_error",
                                     "http": int(err.get("http") or 502),
                                     "message": err.get("message") or "调度层错误"})
            self._log(res, status="error")
            return res
        if route.get("unknown") or not route.get("hops"):
            res = RouteResult(ok=False, request_id=rid, requested_model=requested,
                              alias=route.get("alias"), chain=[], latency_ms=0,
                              task_type=route.get("task_type"), role=route.get("role"),
                              complexity=route.get("complexity"),
                              error={"code": "unknown_model", "http": 404,
                                     "message": f"未知模型/别名「{requested}」。可用: "
                                                f"{', '.join(sorted(self.aliases))} 或 provider/model"})
            self._log(res, status="error")
            return res
        hops: List[Hop] = route["hops"]
        primary_key = f"{hops[0].provider}/{hops[0].model}"
        last_err: Optional[RouterError] = None
        for hop_idx, hop in enumerate(hops):
            prov = self.providers.get(hop.provider)
            if not prov:
                continue
            allowed, reason = (self.circuits.before(hop.provider) if self.circuits else (True, ""))
            if not allowed:
                self.log.warning("hop=%s 跳过（%s）", hop.provider, reason)
                skipped.append(f"{hop.provider}/{hop.model}#{reason}")
                last_err = RouterError(f"[{hop.provider}] 熔断中（{reason}），本次跳过",
                                       code="circuit_open", retryable=False, http=502)
                continue
            guard_msg = self.paid_fallback_block(hop.provider, hop_idx, route.get("alias"))
            if guard_msg:
                self.log.warning("hop=%s 自动付费降级被拦截：%s", hop.provider, guard_msg)
                skipped.append(f"{hop.provider}/{hop.model}#paid_fallback_budget_exceeded")
                last_err = RouterError(f"[{hop.provider}] PAID_FALLBACK_BUDGET_EXCEEDED: {guard_msg}",
                                       code="PAID_FALLBACK_BUDGET_EXCEEDED", retryable=False, http=429)
                continue
            tries = 1 + self._max_retries(prov)
            hop_outcome: Optional[RouterError] = None
            for i in range(tries):
                tried.append(f"{hop.provider}/{hop.model}")
                try:
                    data = await self._dispatch_counted(prov, hop.model, body)
                    choice = (data.get("choices") or [{}])[0]
                    message = choice.get("message") or {}
                    content = message.get("content")
                    if isinstance(content, list):
                        content = "".join(str(x.get("text") or "") if isinstance(x, dict) else str(x)
                                          for x in content)
                    res = RouteResult(
                        ok=True, request_id=rid, requested_model=requested, alias=route.get("alias"),
                        chain=list(tried), provider_used=hop.provider, model_used=hop.model,
                        fallback_used=(f"{hop.provider}/{hop.model}" != primary_key),
                        attempts=len(tried), latency_ms=int(_now_ms() - t0),
                        content=content,
                        message=message or {"role": "assistant", "content": content or ""},
                        usage=data.get("usage") or None,
                        finish_reason=choice.get("finish_reason") or "stop",
                        upstream_id=data.get("id"),
                        skipped=list(skipped),
                        task_type=route.get("task_type"), role=route.get("role"),
                        complexity=route.get("complexity"), debug=route.get("debug"))
                    if self.circuits:
                        self.circuits.record_success(hop.provider)
                    # v1.3：成本估算（单价未配置 → None，不给假数字）
                    try:
                        if getattr(self, "scheduler", None):
                            res.estimated_cost = self.scheduler.estimate_cost(
                                f"{hop.provider}/{hop.model}", res.usage)
                    except Exception:  # noqa: BLE001
                        res.estimated_cost = None
                    self._log(res, status="ok")
                    # v1.3：Arena 低频对比（默认关；仅非流式成功样本）
                    try:
                        _ar_on, _ar_rate = arena_enabled(self.cfg)
                        if _ar_on and _ar_rate > 0 and route.get("plan") \
                                and random.random() < _ar_rate:
                            asyncio.create_task(run_arena_duel(self, res, body, route))
                    except Exception:  # noqa: BLE001
                        pass
                    return res
                except RouterError as e:
                    last_err = e
                    hop_outcome = e
                    self.log.warning("hop=%s try=%d 失败: %s", hop.provider, i + 1, e.message)
                    if e.code in ("connect_error", "timeout"):
                        self.note_upstream_failure(  # v0.3：持续失败才请求 Supervisor
                            hop.provider,
                            float((self.cfg.get("supervisor") or {}).get("failure_grace_sec") or 20))
                    if e.retryable and i < tries - 1:
                        await asyncio.sleep(self.backoff[min(i, len(self.backoff) - 1)])
                        continue
                    break
                except Exception as e:  # noqa: BLE001
                    last_err = RouterError(f"[{hop.provider}] {type(e).__name__}: {e}",
                                           code="internal", retryable=True)
                    hop_outcome = last_err
                    self.log.warning("hop=%s 未预期异常: %s", hop.provider, e)
                    if i < tries - 1:
                        await asyncio.sleep(self.backoff[min(i, len(self.backoff) - 1)])
                        continue
                    break
            if hop_outcome is not None and self.circuits:
                self.circuits.record_failure(hop.provider, hop_outcome)
        res = RouteResult(ok=False, request_id=rid, requested_model=requested,
                          alias=route.get("alias"), chain=list(tried), attempts=len(tried),
                          latency_ms=int(_now_ms() - t0),
                          fallback_used=(len({t.split("/")[0] for t in tried}) > 1),
                          skipped=list(skipped),
                          task_type=route.get("task_type"), role=route.get("role"),
                          complexity=route.get("complexity"), debug=route.get("debug"),
                          error={"code": (last_err.code if last_err else "all_failed"),
                                 "http": (last_err.http if last_err else 502),
                                 "message": (last_err.message if last_err else "所有上游均失败")})
        self._log(res, status="error")
        return res

    # ---------------- 主流程（流式） ----------------
    async def open_stream(self, body: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """尝试各 hop 直到上游流成功打开。
        返回 {kind: 'openai'|'codex', resp|payload, meta} 或 {error: {...}}。
        """
        requested = str(body.get("model") or "")
        route = await self.resolve_route_async(body, ctx)
        rid = uuid.uuid4().hex[:24]
        if route.get("error"):
            err = route["error"] or {}
            return {"error": {"code": err.get("code") or "router_error",
                              "http": int(err.get("http") or 502),
                              "message": err.get("message") or "调度层错误",
                              "chain": [], "skipped": []}}
        if route.get("unknown") or not route.get("hops"):
            return {"error": {"code": "unknown_model", "http": 404,
                              "message": f"未知模型/别名「{requested}」。可用: "
                                         f"{', '.join(sorted(self.aliases))} 或 provider/model"}}
        hops: List[Hop] = route["hops"]
        primary_key = f"{hops[0].provider}/{hops[0].model}"
        tried: List[str] = []
        skipped: List[str] = []
        t0 = _now_ms()
        last_err: Optional[RouterError] = None
        for hop_idx, hop in enumerate(hops):
            prov = self.providers.get(hop.provider)
            if not prov:
                continue
            allowed, reason = (self.circuits.before(hop.provider) if self.circuits else (True, ""))
            if not allowed:
                self.log.warning("stream hop=%s 跳过（%s）", hop.provider, reason)
                skipped.append(f"{hop.provider}/{hop.model}#{reason}")
                last_err = RouterError(f"[{hop.provider}] 熔断中（{reason}），本次跳过",
                                       code="circuit_open", retryable=False, http=502)
                continue
            guard_msg = self.paid_fallback_block(hop.provider, hop_idx, route.get("alias"))
            if guard_msg:
                self.log.warning("stream hop=%s 自动付费降级被拦截：%s", hop.provider, guard_msg)
                skipped.append(f"{hop.provider}/{hop.model}#paid_fallback_budget_exceeded")
                last_err = RouterError(f"[{hop.provider}] PAID_FALLBACK_BUDGET_EXCEEDED: {guard_msg}",
                                       code="PAID_FALLBACK_BUDGET_EXCEEDED", retryable=False, http=429)
                continue
            tries = 1 + self._max_retries(prov)
            hop_outcome: Optional[RouterError] = None
            for i in range(tries):
                tried.append(f"{hop.provider}/{hop.model}")
                meta = {"request_id": rid, "requested_model": requested, "alias": route.get("alias"),
                        "chain": list(tried), "skipped": list(skipped),
                        "provider_used": hop.provider, "model_used": hop.model,
                        "fallback_used": (f"{hop.provider}/{hop.model}" != primary_key),
                        "attempts": len(tried), "start_ms": t0,
                        "task_type": route.get("task_type"), "role": route.get("role")}
                try:
                    if prov.get("type") == "codex_gateway":
                        # v1.6：出境前脱敏（可逆），回来后还原
                        pii_sess, body_out = self._pii_prepare(prov, body)
                        data = await self._call_codex_json(prov, hop.model, body_out)
                        choice = (data.get("choices") or [{}])[0]
                        content = (choice.get("message") or {}).get("content") or ""
                        if pii_sess is not None:
                            try:
                                content = pii_sess.reveal_text(content)
                            except Exception:  # noqa: BLE001
                                pass
                        if self.circuits:
                            self.circuits.record_success(hop.provider)
                        return {"kind": "codex", "payload": {"content": content,
                                                             "usage": data.get("usage")},
                                "meta": {**meta, "usage": data.get("usage")}}
                    url = str(prov["base_url"]).rstrip("/") + "/chat/completions"
                    # v1.6：出境前脱敏（可逆）——响应侧由 main.py 按帧还原
                    pii_sess, body_out = self._pii_prepare(prov, body)
                    payload = self._build_payload(body_out, hop.model, stream=True, prov=prov)
                    req = self.client.build_request("POST", url, json=payload,
                                                    headers=self._headers(prov),
                                                    timeout=self._timeout(prov))
                    try:
                        _pn = str(prov.get("name"))
                        self._inflight[_pn] = self._inflight.get(_pn, 0) + 1
                        try:
                            resp = await self.client.send(req, stream=True)
                        finally:
                            self._inflight[_pn] = max(0, self._inflight.get(_pn, 0) - 1)
                    except httpx.TimeoutException as e:
                        raise RouterError(f"[{prov['name']}] 超时({type(e).__name__})",
                                          code="timeout", retryable=True) from e
                    except httpx.HTTPError as e:
                        raise RouterError(f"[{prov['name']}] 连接失败({type(e).__name__})",
                                          code="connect_error", retryable=True) from e
                    if resp.status_code != 200:
                        text = (await resp.aread()).decode("utf-8", "replace")
                        await resp.aclose()
                        raise self._classify_http(prov, resp.status_code, text)
                    if self.circuits:
                        self.circuits.record_success(hop.provider)
                    return {"kind": "openai", "resp": resp, "meta": meta,
                            "pii_session": pii_sess}
                except RouterError as e:
                    last_err = e
                    hop_outcome = e
                    self.log.warning("stream hop=%s try=%d 失败: %s", hop.provider, i + 1, e.message)
                    if e.code in ("connect_error", "timeout"):
                        self.note_upstream_failure(  # v0.3：持续失败才请求 Supervisor
                            hop.provider,
                            float((self.cfg.get("supervisor") or {}).get("failure_grace_sec") or 20))
                    if e.retryable and i < tries - 1:
                        await asyncio.sleep(self.backoff[min(i, len(self.backoff) - 1)])
                        continue
                    break
                except Exception as e:  # noqa: BLE001
                    last_err = RouterError(f"[{hop.provider}] {type(e).__name__}: {e}",
                                           code="internal", retryable=True)
                    hop_outcome = last_err
                    self.log.warning("stream hop=%s 未预期异常: %s", hop.provider, e)
                    if i < tries - 1:
                        await asyncio.sleep(self.backoff[min(i, len(self.backoff) - 1)])
                        continue
                    break
            if hop_outcome is not None and self.circuits:
                self.circuits.record_failure(hop.provider, hop_outcome)
        return {"error": {"code": (last_err.code if last_err else "all_failed"),
                          "http": (last_err.http if last_err else 502),
                          "message": (last_err.message if last_err else "所有上游均失败"),
                          "chain": tried, "skipped": skipped}}

    # ---------------- 日志 ----------------
    def _log(self, res: RouteResult, status: str) -> None:
        self.usage.write({
            "request_id": res.request_id, "model_requested": res.requested_model,
            "alias": res.alias, "provider_used": res.provider_used, "model_used": res.model_used,
            "chain_tried": res.chain, "circuit_skips": res.skipped,
            "attempts": res.attempts, "retry_count": max(0, res.attempts - 1),
            "fallback_used": res.fallback_used,
            "latency_ms": res.latency_ms, "status": status, "stream": False,
            "error_type": (res.error or {}).get("code"),
            "usage": res.usage, "error": res.error,
            # v1.3：调度层附加（旧字段不变）
            "task_type": res.task_type, "role": res.role,
            "complexity": res.complexity, "estimated_cost": res.estimated_cost,
        })
