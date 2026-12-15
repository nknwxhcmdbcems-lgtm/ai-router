# -*- coding: utf-8 -*-
"""多模型智能调度层（v1.3）：Task Classifier（纯规则） + Model Profile 评分 + 角色解析。

设计约束（与 docs/多模型智能调度-P0审查与实施方案.md 一致）：
- add-only：本模块只在新入口（router-* 虚拟模型 / routing 覆盖）被使用；旧别名路径不受影响；
- 纯规则：不做任何 LLM 调用，Router 本身必须轻量；分类器与评分器均为纯函数，可独立单测；
- 配置先行：模型画像(model_profiles) / 角色(roles) / 权重(router.scoring) / role_map 全部来自 config.yaml，
  业务代码不硬编码任何具体模型名；
- 兜底安全：任何异常由调用方（Engine.resolve_route）捕获后回退旧路径，绝不让新功能拖垮老请求。

对外接口：
- classify_request(body, hint=None, overrides=None) -> Assessment         # 纯函数：任务分类 + 8 维评估
- ability_match / history_score / latency_score / cost_score /
  health_score / load_score / effective_weights / final_score              # 纯函数：评分组件
- Scheduler(cfg)      # 配置装载（profiles / roles / router 段）
- Scheduler.bind(engine)
- Scheduler.is_router_model(model) / virtual_models()
- Scheduler.select(body, model, hint=None) -> RoutePlan(dict)             # 编排：分类 → 角色 → 评分 → 排序
"""
from __future__ import annotations

import math
import random
import re
import time
from dataclasses import dataclass, field, asdict, replace
from typing import Any, Dict, List, Optional, Tuple

from .vision_guard import has_image_content, vision_candidates, vision_error_message
from .business_guard import inspect_body as biz_inspect_body
from .business_guard import filter_domestic as biz_filter_domestic

# ---------------------------------------------------------------------------
# 常量与默认表（全部为"任务类型/角色"词汇，不涉及具体模型名——模型名只从配置来）
# ---------------------------------------------------------------------------

TASK_TYPES = ("chat", "rewrite", "summary", "extract", "classification", "translation",
              "data_processing", "coding", "debugging", "planning", "reasoning", "research",
              "agent_decision", "tool_call", "long_context", "review")

# 关键词表：type -> {关键词: 权重}（小写匹配；中英文皆可）
TASK_KEYWORDS: Dict[str, Dict[str, int]] = {
    "debugging": {"报错": 3, "traceback": 3, "异常": 2, "调试": 3, "debug": 3, "bug": 3,
                  "死锁": 3, "崩溃": 3, "排查": 2, "error": 2, "exception": 3,
                  "为什么失败": 3, "失败原因": 3, "修复": 2, "定位问题": 3, "为什么": 1, "失败": 1},
    "coding": {"代码": 3, "函数": 2, "脚本": 3, "程序": 2, "python": 3, "sql": 3, "正则": 3,
               "算法": 2, "重构": 3, "实现一个": 2, "写个": 2, "写一个": 2, "api": 1,
               "单元测试": 3, "爬虫": 2, "code": 2, "接口": 1, "javascript": 3, "java": 2},
    "rewrite": {"改写": 3, "润色": 3, "更专业": 3, "更正式": 2, "换一种说法": 3, "重写": 2,
                "rewrite": 3, "措辞": 2, "改得": 3, "优化一下这段": 3},
    "summary": {"摘要": 3, "总结": 3, "汇总": 2, "概括": 3, "提炼": 2, "tldr": 3,
                "summarize": 3, "要点": 1, "简单说": 2},
    "extract": {"提取": 3, "抽取": 3, "抽出": 2, "结构化": 2, "解析": 2, "extract": 3,
                "parse": 2, "列出所有": 2, "里有哪些": 1},
    "classification": {"分类": 3, "归类": 3, "打标签": 3, "标签": 2, "classify": 3, "类别": 2},
    "translation": {"翻译": 3, "translate": 3, "译成": 3, "中译英": 3, "英译中": 3,
                    "用英文写": 2, "用中文写": 2},
    "data_processing": {"excel": 3, "表格": 2, "csv": 3, "数据清洗": 3, "去重": 3, "批量": 2,
                        "逐条": 2, "每条": 1, "pandas": 3, "透视": 2, "数据处理": 3, "数据": 1},
    "planning": {"方案": 3, "计划": 2, "规划": 3, "步骤": 2, "路线图": 3, "roadmap": 3,
                 "实施": 1, "怎么落地": 2},
    "reasoning": {"分析": 2, "推理": 3, "权衡": 3, "论证": 3, "利弊": 3, "评估": 2, "比较": 1,
                  "原理": 2, "架构": 2, "为什么": 1},
    "research": {"调研": 3, "查找": 2, "搜集": 3, "搜索": 2, "资料": 2, "research": 3, "了解一下": 1},
    "agent_decision": {"决策": 3, "判断": 2, "优先": 2, "取舍": 3, "选择哪个": 3, "筛选": 2,
                       "挑选": 2, "打分": 2, "评分": 2},
    "review": {"复核": 3, "交叉验证": 3, "验算": 3, "挑错": 3, "查错": 3, "二次审核": 3,
               "审阅": 3, "code review": 3},
}

# 同分时的优先级（靠前先取）
TYPE_PRECEDENCE = ("review", "debugging", "translation", "summary", "extract", "classification", "rewrite",
                   "data_processing", "coding", "planning", "reasoning", "research", "agent_decision")

# 各任务类型的"基础档位"（1-10），用于生成 8 维评估
BASE_COMPLEXITY = {"chat": 2, "rewrite": 3, "summary": 3, "translation": 3, "extract": 4,
                   "classification": 3, "data_processing": 5, "tool_call": 4, "agent_decision": 6,
                   "planning": 6, "reasoning": 7, "research": 6, "coding": 6, "debugging": 8,
                   "long_context": 7, "review": 7}
BASE_CODING = {"coding": 8, "debugging": 9, "data_processing": 4, "tool_call": 4, "agent_decision": 5,
               "planning": 4, "reasoning": 4, "research": 3, "review": 5}
BASE_REASONING = {"reasoning": 9, "planning": 8, "debugging": 8, "agent_decision": 7, "research": 6,
                  "coding": 6, "data_processing": 4, "tool_call": 4, "review": 8}
BASE_COST_SENS = {"data_processing": 8, "translation": 7, "extract": 7, "classification": 6,
                  "summary": 5, "rewrite": 5, "chat": 4, "tool_call": 4, "research": 5,
                  "coding": 3, "debugging": 3, "reasoning": 2, "planning": 3, "long_context": 5,
                  "agent_decision": 3, "review": 3}
BASE_LATENCY_SENS = {"chat": 6, "rewrite": 6, "translation": 6, "summary": 4, "extract": 4,
                     "classification": 3, "data_processing": 2, "coding": 3, "debugging": 3,
                     "reasoning": 2, "planning": 2, "research": 2, "tool_call": 4,
                     "long_context": 3, "agent_decision": 3, "review": 3}

# task_type → role 的默认映射（可由配置 router.role_map 覆盖；角色名本身也来自配置）
DEFAULT_ROLE_MAP = {"coding": "coder", "debugging": "coder", "tool_call": "fast",
                    "reasoning": "brain", "planning": "brain", "research": "brain",
                    "agent_decision": "brain", "long_context": "brain",
                    "data_processing": "cheap", "classification": "cheap",
                    "extract": "fast", "translation": "fast", "summary": "fast",
                    "rewrite": "fast", "chat": "fast", "review": "review"}

# 评分默认权重（可被 router.scoring.weights.default / 按任务类型覆盖）
DEFAULT_WEIGHTS = {"ability": 0.40, "history": 0.20, "latency": 0.15,
                   "cost": 0.10, "health": 0.10, "load": 0.05}

# 能力匹配表：task_type -> [(ability_key, weight)]
ABILITY_MAP = {
    "chat": [("writing", 0.6), ("reasoning", 0.4)],
    "rewrite": [("writing", 0.7), ("reasoning", 0.3)],
    "summary": [("writing", 0.6), ("extract", 0.4)],
    "extract": [("extract", 0.8), ("reasoning", 0.2)],
    "classification": [("extract", 0.6), ("reasoning", 0.4)],
    "translation": [("writing", 0.8), ("reasoning", 0.2)],
    "data_processing": [("extract", 0.5), ("coding", 0.3), ("reasoning", 0.2)],
    "coding": [("coding", 0.7), ("reasoning", 0.3)],
    "debugging": [("coding", 0.6), ("reasoning", 0.4)],
    "planning": [("reasoning", 0.8), ("writing", 0.2)],
    "reasoning": [("reasoning", 0.9), ("coding", 0.1)],
    "research": [("reasoning", 0.5), ("writing", 0.3), ("long_context", 0.2)],
    "agent_decision": [("reasoning", 0.7), ("tool_use", 0.3)],
    "tool_call": [("tool_use", 0.8), ("reasoning", 0.2)],
    "long_context": [("long_context", 0.7), ("reasoning", 0.3)],
    "review": [("reasoning", 0.7), ("writing", 0.3)],
}

ABILITY_KEYS = ("reasoning", "coding", "writing", "extract", "tool_use", "long_context")

_HISTORY_PRIOR = 0.75     # 无历史数据时的中性先验
_HISTORY_ALPHA = 4.0      # 拉普拉斯平滑系数
_LATENCY_CEILING_MS = 60000.0   # 延迟归一化上界（默认；可配 scoring.latency_ceiling_ms）


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


# ---------------------------------------------------------------------------
# 评估结果
# ---------------------------------------------------------------------------

@dataclass
class Assessment:
    task_type: str = "chat"
    complexity: int = 2
    coding_level: int = 2
    reasoning_level: int = 3
    context_level: int = 2
    cost_sensitivity: int = 4
    latency_sensitivity: int = 5
    reliability_requirement: int = 5
    # v1.4：规则关键词得分（判断「规则是否确定」用；默认 0 表示无关键词命中）
    kw_top: int = 0
    kw_second: int = 0
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def rule_confident(self, margin: int = 2) -> bool:
        """规则是否给出确定信号：无命中 → 不确定；前二得分差 ≤ margin → 不确定。"""
        if self.kw_top <= 0:
            return False
        return (self.kw_top - self.kw_second) > margin


def _texts_of(body: Dict[str, Any]) -> Tuple[str, int, int, int]:
    """返回（全文本小写、消息条数、CJK 估算 token 数、系统提示长度）。"""
    msgs = body.get("messages") or []
    parts: List[str] = []
    sys_len = 0
    for m in msgs:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, list):
            c = "".join(str(x.get("text") or "") if isinstance(x, dict) else str(x) for x in c)
        c = str(c or "")
        if str(m.get("role")) == "system":
            sys_len += len(c)
        parts.append(c)
    text = "\n".join(parts)
    lower = text.lower()
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = max(0, len(text) - cjk)
    est_tokens = int(cjk + other / 3.5)   # 粗略：CJK≈1 token/字，ASCII≈3.5 字符/token
    return lower, len(msgs), est_tokens, sys_len


_INJECTED_BLOCK_RE = re.compile(
    r"<memory-context>[\s\S]*?</memory-context>"
    r"|<supermemory-context>[\s\S]*?</supermemory-context>"
    r"|<system-reminder>[\s\S]*?</system-reminder>"
    r"|\[OUT-OF-BAND USER MESSAGE[^\]]*\]|\[/OUT-OF-BAND USER MESSAGE\]",
    re.I,
)


def _clean_user_content(text: str) -> str:
    """剥离 Hermes 等宿主追加到 user 消息尾部的召回记忆/提醒块，防止记忆里的历史技术词污染分类。"""
    if not isinstance(text, str) or not text:
        return ""
    return _INJECTED_BLOCK_RE.sub("", text).strip()


def _latest_user_len(body: Dict[str, Any]) -> int:
    msgs = body.get("messages") or []
    for m in reversed(msgs):
        if isinstance(m, dict) and str(m.get("role")) == "user":
            c = m.get("content")
            if isinstance(c, list):
                c = "".join(str(x.get("text") or "") if isinstance(x, dict) else str(x) for x in c)
            return len(_clean_user_content(str(c or "")))
    return 0


def _user_scan_text(body: Dict[str, Any], max_msgs: int = 4, cap: int = 12000) -> str:
    """关键词扫描专用文本：只取【用户消息】（剥离 <memory-context> 等宿主注入块）。

    优先只看最新一条用户消息，防止多轮会话中前几轮的旧话题（如排查报错）把当前新指令带偏；
    仅当最新用户消息为短确认/追问（< 15 字，如"好，继续"）时才向上回溯最近 max_msgs 条以继承上下文。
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
        cleaned = _clean_user_content(str(c or ""))
        if not cleaned:
            continue
        picked.append(cleaned)
        if len(picked) == 1 and len(cleaned) >= 15:
            break
        if len(picked) >= max_msgs:
            break
    txt = "\n".join(reversed(picked))
    if not txt:
        return ""
    if len(txt) <= cap:
        return txt.lower()
    head = txt[: cap // 3]
    return (head + "\n" + txt[-(cap - cap // 3):]).lower()


def classify_request(body: Dict[str, Any], hint: Optional[str] = None,
                     overrides: Optional[Dict[str, Any]] = None) -> Assessment:
    """纯规则任务分类 + 8 维评估（1-10）。不做任何模型调用。

    - hint：显式任务类型（X-Task-Type / metadata.task_type / routing.task_type）优先；
    - overrides：router.classifier 配置覆盖（阈值/词表增量），默认空。
    """
    ov = overrides or {}
    reason: List[str] = []
    lower, n_msgs, est_tokens, sys_len = _texts_of(body)
    scan = _user_scan_text(body) or lower   # 关键词扫描域：用户消息优先，回退全文
    tools = body.get("tools") or body.get("functions")
    resp_fmt = body.get("response_format") or {}
    resp_type = str((resp_fmt or {}).get("type") or "")

    # 1) 任务类型：显式 hint > 关键词打分 > 结构信号
    task_type = ""
    hits_detail: List[str] = []
    kw_top = 0
    kw_second = 0
    if hint and hint in TASK_TYPES:
        task_type = hint
        reason.append(f"task={hint}（显式指定）")
    if not task_type:
        scores: Dict[str, int] = {}
        kws = dict(TASK_KEYWORDS)
        for t, extra in (ov.get("extra_keywords") or {}).items():
            kws.setdefault(t, {}).update(extra or {})
        for t, table in kws.items():
            s = 0
            for kw, w in table.items():
                if kw in scan:
                    s += w
            if s:
                scores[t] = s
        if scores:
            ordered = sorted(scores.values(), reverse=True)
            kw_top = int(ordered[0])
            kw_second = int(ordered[1]) if len(ordered) > 1 else 0
            best = ordered[0]
            cands = [t for t, s in scores.items() if s == best]
            task_type = next((t for t in TYPE_PRECEDENCE if t in cands), cands[0])
            for t in cands:
                if t == task_type:
                    hit_kws = [kw for kw in kws[t] if kw in scan][:4]
                    hits_detail = [f"{kw}×{kws[t][kw]}" for kw in hit_kws]
    if not task_type:
        if tools:
            task_type = "tool_call"
            reason.append("task=tool_call（携带 tools 且无文本信号）")
        else:
            task_type = "chat"
            reason.append("task=chat（默认）")
    if hits_detail:
        reason.append("task=%s（命中：%s）" % (task_type, ", ".join(hits_detail)))

    # 结构信号补充
    if tools and task_type in ("chat", "rewrite", "summary", "translation"):
        task_type = "tool_call"
        reason.append("task→tool_call（tools 存在）")
    if resp_type in ("json_object", "json_schema") and task_type in ("chat", "rewrite"):
        task_type = "extract"
        reason.append("task→extract（要求结构化输出）")
    ctx_th = int((ov.get("long_context_tokens") or 24000))
    if est_tokens >= ctx_th and task_type in ("chat", "summary", "translation", "rewrite"):
        task_type = "long_context"
        reason.append(f"task→long_context（估算 {est_tokens} tokens）")

    # 2) 八维评估
    complexity = BASE_COMPLEXITY.get(task_type, 3)
    if est_tokens > 12000:
        complexity += 3
    elif est_tokens > 4000:
        complexity += 2
    elif est_tokens > 1000:
        complexity += 1
    if tools:
        complexity += 1
    qmarks = scan.count("?") + scan.count("？")
    if qmarks >= 3:
        complexity += 1
    if sys_len >= 1000:
        complexity += 1
    complexity = int(_clamp(complexity, 1, 10))

    coding_level = BASE_CODING.get(task_type, 2)
    if "```" in scan:
        coding_level += 2
    if task_type in ("coding", "debugging") and ("函数" in scan or "代码" in scan or "脚本" in scan):
        coding_level += 1
    coding_level = int(_clamp(coding_level, 1, 10))

    reasoning_level = BASE_REASONING.get(task_type, 3)
    if complexity >= 8:
        reasoning_level += 1
    reasoning_level = int(_clamp(reasoning_level, 1, 10))

    if est_tokens < 500:
        context_level = 2
    elif est_tokens < 2000:
        context_level = 4
    elif est_tokens < 6000:
        context_level = 6
    elif est_tokens < 24000:
        context_level = 8
    else:
        context_level = 10
    if n_msgs >= 8:
        context_level = int(_clamp(context_level + 1, 1, 10))

    cost_sens = BASE_COST_SENS.get(task_type, 4)
    if any(k in scan for k in ("批量", "1000条", "全部", "逐条", "遍历", "所有商品", "大批量")):
        cost_sens = max(cost_sens, 7)
    if est_tokens > 8000:
        cost_sens = min(10, cost_sens + 2)
    cost_sens = int(_clamp(cost_sens, 1, 10))

    latency_sens = BASE_LATENCY_SENS.get(task_type, 5)
    if _latest_user_len(body) < 60 and not tools:
        latency_sens += 1
    latency_sens = int(_clamp(latency_sens, 1, 10))

    reliability = 5
    if task_type in ("coding", "debugging"):
        reliability = 7
    if task_type in ("reasoning", "planning", "agent_decision"):
        reliability = 8
    if task_type == "debugging" and complexity >= 8:
        reliability = 9
    if tools:
        reliability = max(reliability, 7)
    if any(k in scan for k in ("生产", "上线", "发布", "付款", "对账", "审计", "财务", "关键", "不可逆")):
        reliability = 9
    reliability = int(_clamp(reliability, 1, 10))

    return Assessment(task_type=task_type, complexity=complexity, coding_level=coding_level,
                      reasoning_level=reasoning_level, context_level=context_level,
                      cost_sensitivity=cost_sens, latency_sensitivity=latency_sens,
                      reliability_requirement=reliability, kw_top=kw_top, kw_second=kw_second,
                      reasons=reason)


# ---------------------------------------------------------------------------
# 评分组件（纯函数）
# ---------------------------------------------------------------------------

def ability_match(prof: Dict[str, Any], a: Assessment) -> float:
    """能力匹配度 0-1：按任务类型加权组合画像能力；高代码/高推理/长上下文任务额外掺入对应能力。"""
    abilities = prof.get("abilities") or {}
    mapping = ABILITY_MAP.get(a.task_type) or ABILITY_MAP["chat"]
    base = sum(w * float(abilities.get(k, 5)) / 10.0 for k, w in mapping)
    extra: List[Tuple[str, float]] = []
    if a.coding_level >= 7:
        extra.append(("coding", 0.25))
    if a.reasoning_level >= 7:
        extra.append(("reasoning", 0.25))
    if a.context_level >= 8:
        extra.append(("long_context", 0.25))
    if extra:
        tot = sum(w for _, w in extra)
        ex = sum(w * float(abilities.get(k, 5)) / 10.0 for k, w in extra) / tot
        base = 0.7 * base + 0.3 * ex
    return _clamp(base, 0.0, 1.0)


def history_score(stats: Optional[Dict[str, Any]], prior: float = _HISTORY_PRIOR,
                  alpha: float = _HISTORY_ALPHA) -> float:
    """历史成功率 0-1（拉普拉斯平滑；无数据显示中性先验，不伪造）。"""
    if not stats:
        return prior
    n = int(stats.get("request_count") or 0)
    s = int(stats.get("success_count") or 0)
    if n <= 0:
        return prior
    return _clamp((s + prior * alpha) / (n + alpha), 0.0, 1.0)


def latency_score(prof: Dict[str, Any], stats: Optional[Dict[str, Any]],
                  ceiling_ms: float = _LATENCY_CEILING_MS) -> float:
    """延迟表现 0-1：静态 speed_level 与实测均值各半（无实测时用静态）。"""
    base = float(prof.get("speed_level", 5)) / 10.0
    avg = None
    if stats:
        avg = stats.get("avg_latency_ms")
    if avg:
        meas = _clamp(1.0 - float(avg) / max(1000.0, float(ceiling_ms)), 0.0, 1.0)
        return _clamp(0.5 * base + 0.5 * meas, 0.0, 1.0)
    return _clamp(base, 0.0, 1.0)


def cost_score(prof: Dict[str, Any]) -> float:
    """成本优势 0-1：cost_level 1（免费/极廉）→1.0，10（贵）→0.0。"""
    lv = float(prof.get("cost_level", 5))
    return _clamp(1.0 - (lv - 1.0) / 9.0, 0.0, 1.0)


def health_score(health_status: Optional[str], circuit_state: Optional[str],
                 consecutive_failures: int = 0) -> float:
    """健康度 0-1：熔断 OPEN=0 / HALF_OPEN=0.4；健康 down=0.15 / unknown=0.7 / ok=1.0。"""
    if circuit_state == "open":
        return 0.0
    c = 0.4 if circuit_state == "half_open" else 1.0
    st = str(health_status or "unknown")
    h = {"ok": 1.0, "unknown": 0.7, "down": 0.15}.get(st, 0.7)
    if st == "ok" and int(consecutive_failures or 0) >= 2:
        h = 0.8
    return _clamp(h * c, 0.0, 1.0)


def load_score(inflight: int, soft_cap: float = 3.0) -> float:
    """负载 0-1：当前在途请求越少越高（1/(1+n/cap)）。"""
    return _clamp(1.0 / (1.0 + max(0, int(inflight)) / max(1.0, float(soft_cap))), 0.0, 1.0)


def effective_weights(task_type: str, cfg_weights: Optional[Dict[str, Any]],
                      a: Assessment, modulate: bool = True) -> Dict[str, float]:
    """计算生效权重：default ← 按任务类型覆盖 ← 评估敏感度调制（中性=5，高敏感放大对应项）→ 归一化。"""
    w = dict(DEFAULT_WEIGHTS)
    cw = (cfg_weights or {})
    w.update(cw.get("default") or {})
    w.update(cw.get(task_type) or {})
    if modulate:
        factors = {
            "cost": 0.5 + a.cost_sensitivity / 10.0,
            "latency": 0.5 + a.latency_sensitivity / 10.0,
            "history": 0.5 + a.reliability_requirement / 10.0,
            "health": 0.5 + a.reliability_requirement / 10.0,
            "ability": 0.5 + a.complexity / 10.0,
        }
        for k, f in factors.items():
            if k in w:
                w[k] = float(w[k]) * f
    tot = sum(float(v) for v in w.values()) or 1.0
    return {k: float(v) / tot for k, v in w.items()}


def final_score(components: Dict[str, float], weights: Dict[str, float]) -> float:
    return round(sum(float(weights.get(k, 0.0)) * float(components.get(k, 0.0)) for k in weights), 6)


# ---------------------------------------------------------------------------
# Scheduler：装载配置 + 编排选择
# ---------------------------------------------------------------------------

class Scheduler:
    """配置驱动的调度器。engine 绑定后可读运行时（熔断/健康/统计/在途）。"""

    def __init__(self, cfg: Dict[str, Any], log=None) -> None:
        self.cfg = cfg or {}
        self.log = log
        self.engine = None
        rc = self.cfg.get("router") or {}
        self.enabled = bool(rc.get("enabled", True))
        self.model_prefix = str(rc.get("model_prefix") or "router")
        self.strict_mode = bool(rc.get("strict_mode", False))
        sc = rc.get("scoring") or {}
        self.scoring_enabled = bool(sc.get("enabled", True))
        self.weights_cfg: Dict[str, Any] = sc.get("weights") or {}
        self.modulate = bool(sc.get("modulate_by_sensitivity", True))
        self.latency_ceiling = float(sc.get("latency_ceiling_ms") or _LATENCY_CEILING_MS)
        self.history_prior = float(sc.get("history_prior") or _HISTORY_PRIOR)
        self.history_alpha = float(sc.get("history_alpha") or _HISTORY_ALPHA)
        self.load_soft_cap = float(sc.get("load_soft_cap") or 3.0)
        cl = rc.get("classifier") or {}
        self.classifier_overrides = cl if isinstance(cl, dict) else {}
        # v1.8：业务敏感数据守卫（命中价格/毛利/核销/条码等业务数据 → 只走境内 provider）
        _bg = rc.get("business_guard") if isinstance(rc, dict) else None
        self.biz_enabled = bool((_bg or {}).get("enabled", False))
        self.biz_domestic = [str(x) for x in
                             ((_bg or {}).get("domestic_providers")
                              or ["ark", "minimax", "zai", "deepseek"])]
        # v1.4：Jev 档位判断（可选；默认关；异常/低置信一律回退规则档位）
        _jv = self.classifier_overrides.get("jev") if isinstance(self.classifier_overrides, dict) else None
        self.jev_cfg: Dict[str, Any] = dict(_jv) if isinstance(_jv, dict) else {}
        self.jev_enabled = bool(self.jev_cfg.get("enabled", False))
        self.jev_mode = str(self.jev_cfg.get("mode") or "weak").lower()
        self.jev_margin = int(self.jev_cfg.get("score_margin") or 2)
        self.jev_roles: List[str] = [str(x) for x in
                                     (self.jev_cfg.get("roles") or ["brain", "fast", "cheap", "coder"])]
        self.role_map: Dict[str, str] = dict(DEFAULT_ROLE_MAP)
        self.role_map.update({str(k): str(v) for k, v in (rc.get("role_map") or {}).items()})
        self.profiles: Dict[str, Dict[str, Any]] = {}
        for key, prof in (self.cfg.get("model_profiles") or {}).items():
            p = dict(prof or {})
            p.setdefault("abilities", {k: 5 for k in ABILITY_KEYS})
            for k in ABILITY_KEYS:
                p["abilities"].setdefault(k, 5)
            p.setdefault("cost_level", 5)
            p.setdefault("speed_level", 5)
            p.setdefault("enabled", True)
            self.profiles[str(key)] = p
        self.roles: Dict[str, Dict[str, Any]] = {}
        for name, spec in (self.cfg.get("roles") or {}).items():
            s = dict(spec or {})
            cands: List[str] = []
            for x in [s.get("primary")] + list(s.get("fallback") or []):
                if x and x not in cands:
                    cands.append(str(x))
            self.roles[str(name)] = {
                "description": s.get("description") or "",
                "candidates": cands,
                # v1.5.1：pin_primary —— 质量优先角色可锁定「配置顺序中第一个通过协议过滤的候选」
                # 为首选（打分器仍照算，仅用于降级排序与 debug），provider 熔断时自动放弃锁定。
                "pin_primary": bool(s.get("pin_primary")),
            }
        self._stats_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._stats_cache_sec = float(sc.get("stats_cache_sec") or 30.0)

    # ---------------- 绑定引擎（运行时数据源） ----------------
    def bind(self, engine) -> None:
        self.engine = engine

    # ---------------- 便捷入口 ----------------
    def classify(self, body: Dict[str, Any], hint: Optional[str] = None) -> Assessment:
        return classify_request(body, hint=hint, overrides=self.classifier_overrides)

    # ---------------- 成本估算（单价未配置 → None，不伪造） ----------------
    def estimate_cost(self, model_key: str, usage: Optional[Dict[str, Any]]) -> Optional[float]:
        prof = self.profiles.get(str(model_key)) or {}
        pr = prof.get("pricing") or {}
        ip, op = pr.get("input_per_1m"), pr.get("output_per_1m")
        if ip is None or op is None:
            return None
        try:
            pt = float((usage or {}).get("prompt_tokens") or 0)
            ct = float((usage or {}).get("completion_tokens") or 0)
            return round(pt / 1e6 * float(ip) + ct / 1e6 * float(op), 8)
        except Exception:  # noqa: BLE001
            return None

    # ---------------- 对外名清单 ----------------
    def virtual_models(self) -> List[str]:
        if not self.enabled:
            return []
        return [f"{self.model_prefix}-auto"] + [f"{self.model_prefix}-{r}" for r in self.roles]

    def is_router_model(self, model: str) -> bool:
        m = str(model or "")
        if not self.enabled or not m.startswith(self.model_prefix + "-"):
            return False
        tail = m[len(self.model_prefix) + 1:]
        return tail == "auto" or tail in self.roles

    # ---------------- 运行时数据读取 ----------------
    def _stats_for(self, model_key: str, task_type: str) -> Dict[str, Any]:
        """读 model_stats（带进程内缓存；优先 (model,task_type) 样本，不足回落 (model,'')）。"""
        now = time.time()
        cache_key = f"{model_key}|{task_type}"
        hit = self._stats_cache.get(cache_key)
        if hit and now - hit[0] < self._stats_cache_sec:
            return hit[1]
        out: Dict[str, Any] = {}
        try:
            db = getattr(getattr(self.engine, "usage", None), "db", None)
            if db is not None:
                per_task = db.model_stats_get(model_key, task_type)
                overall = db.model_stats_get(model_key, "")
                if per_task and int(per_task.get("request_count") or 0) >= 3:
                    out = dict(per_task)
                elif overall:
                    out = dict(overall)
        except Exception:  # noqa: BLE001
            out = {}
        self._stats_cache[cache_key] = (now, out)
        return out

    def _health_for(self, provider: str) -> Tuple[str, str, int]:
        st, circuit, consec = "unknown", "closed", 0
        try:
            hm = getattr(self.engine, "health_monitor", None)
            if hm is not None:
                d = hm.states.get(provider) or {}
                st = str(d.get("status") or "unknown")
        except Exception:  # noqa: BLE001
            pass
        try:
            cs = self.engine.circuits.snapshot() if self.engine and self.engine.circuits else {}
            c = cs.get(provider) or {}
            circuit = str(c.get("state") or "closed")
            consec = int(c.get("consecutive_failures") or 0)
        except Exception:  # noqa: BLE001
            pass
        return st, circuit, consec

    def _inflight_for(self, provider: str) -> int:
        try:
            return int((getattr(self.engine, "_inflight", {}) or {}).get(provider, 0))
        except Exception:  # noqa: BLE001
            return 0

    # ---------------- 编排 ----------------
    def _candidate_keys(self, role: str) -> List[str]:
        spec = self.roles.get(role) or {}
        return list(spec.get("candidates") or [])

    def _align_assessment_for_role(self, a: Assessment, role: str) -> Assessment:
        """当 role 由显式指令或 Jev 覆盖（与规则 task_type 默认 role 不一致）时，
        将候选评分所用的维度对齐到目标 role，避免 brain/coder 被 chat 的高延迟权重带偏。"""
        if self.role_map.get(a.task_type) == role:
            return a
        if role == "brain":
            return replace(a, task_type="reasoning",
                           complexity=max(a.complexity, 7),
                           reasoning_level=max(a.reasoning_level, 9),
                           cost_sensitivity=min(a.cost_sensitivity, 2),
                           latency_sensitivity=min(a.latency_sensitivity, 2))
        if role == "coder":
            return replace(a, task_type="coding",
                           complexity=max(a.complexity, 6),
                           coding_level=max(a.coding_level, 8),
                           cost_sensitivity=min(a.cost_sensitivity, 3),
                           latency_sensitivity=min(a.latency_sensitivity, 3))
        if role == "cheap":
            return replace(a, task_type="data_processing",
                           cost_sensitivity=max(a.cost_sensitivity, 8),
                           latency_sensitivity=min(a.latency_sensitivity, 2))
        if role == "review":
            return replace(a, task_type="review",
                           complexity=max(a.complexity, 7),
                           reasoning_level=max(a.reasoning_level, 8),
                           cost_sensitivity=min(a.cost_sensitivity, 3),
                           latency_sensitivity=min(a.latency_sensitivity, 3))
        if role == "vision":
            # vision 岗的任务本质是「把图/表/发票读成文字」= extract，不是 chat。
            # 缺这一段时 vision 按 chat 维度打分（writing 0.6 + reasoning 0.4），
            # 识图能力（extract）权重为 0 —— 实测表现为 Gemini（extract=9）在 vision 岗
            # 被 zai/minimax（extract=7~8）压住，能力差异完全没兑现（2026-11-23 实测）。
            # extract 维度权重为 extract 0.8 + reasoning 0.2，且 latency 敏感度压低
            # （识图任务等的是整体完成，不是首字），cost 敏感度压低（识图质量优先于省）。
            return replace(a, task_type="extract",
                           complexity=max(a.complexity, 5),
                           cost_sensitivity=min(a.cost_sensitivity, 4),
                           latency_sensitivity=min(a.latency_sensitivity, 4))
        return a

    def _provider_of(self, key: str) -> str:
        return key.split("/", 1)[0] if "/" in key else ""

    def score_candidate(self, key: str, a: Assessment, weights: Dict[str, float]
                        ) -> Tuple[float, Dict[str, float], List[str]]:
        """返回（总分, 六项分, 理由）。异常模型在排序时靠后（health 分低），执行层仍会跳过。"""
        prof = self.profiles.get(key)
        notes: List[str] = []
        if prof is None:
            prof = {"abilities": {k: 5 for k in ABILITY_KEYS}, "cost_level": 5, "speed_level": 5}
            notes.append("profile=默认(未配置)")
        provider = self._provider_of(key)
        stats = self._stats_for(key, a.task_type)
        h_st, circuit, consec = self._health_for(provider)
        inflight = self._inflight_for(provider)
        comp = {
            "ability": ability_match(prof, a),
            "history": history_score(stats, self.history_prior, self.history_alpha),
            "latency": latency_score(prof, stats, self.latency_ceiling),
            "cost": cost_score(prof),
            "health": health_score(h_st, circuit, consec),
            "load": load_score(inflight, self.load_soft_cap),
        }
        total = final_score(comp, weights)
        detail = " ".join(f"{k}={comp[k]:.2f}" for k in ("ability", "history", "latency", "cost", "health", "load"))
        notes.append(f"{key}: {total:.3f}（{detail}）")
        return total, comp, notes

    # ---------------- v1.4：Jev 档位判断（只决定 role，不改其他维度） ----------------
    def jev_should_ask(self, body: Dict[str, Any], a: Assessment,
                       hint: Optional[str] = None) -> bool:
        """是否该问 Jev。

        - 只在自动档位分支生效：调用方显式给了 task_type（hint）时尊重显式意图，不覆盖；
        - mode=always/auto：每条都问；mode=weak：仅当规则信号不确定（无关键词命中或前二接近）。
        """
        if not (self.jev_enabled and self.jev_roles):
            return False
        if hint:
            return False
        if self.jev_mode in ("always", "auto"):
            return True
        if self.jev_mode == "weak":
            return not a.rule_confident(self.jev_margin)
        return False

    def select(self, body: Dict[str, Any], model: str, hint: Optional[str] = None,
               jev_role: Optional[str] = None,
               jev_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """主入口：分类 → 角色 → 候选评分 → 排序。

        model 为 "router-auto" / "router-<role>"；body.routing 内可有 role/model/task_type 覆盖。
        返回 plan dict（由 core.resolve_route 负责转成 hops + 错误处理）。
        """
        routing = body.get("routing") if isinstance(body.get("routing"), dict) else {}
        out: Dict[str, Any] = {"handled": False, "error": None, "role": None, "task_type": None,
                               "assessment": None, "candidate_scores": {}, "hops": [],
                               "selected": None, "reasons": [], "override": None,
                               "strict_fail": False, "weights": {}, "jev": None}
        if not self.enabled:
            return out
        if hint is None:
            hint = (routing.get("task_type") if isinstance(routing, dict) else None) \
                or ((body.get("metadata") or {}).get("task_type"))
        # 任务分类（forced role 也分类，供权重/统计用）
        try:
            a = classify_request(body, hint=hint, overrides=self.classifier_overrides)
        except Exception as e:  # noqa: BLE001
            if self.log:
                self.log.warning("scheduler classify 异常，回退默认评估: %s", e)
            a = Assessment()
        out["assessment"] = a.to_dict()
        out["task_type"] = a.task_type
        out["reasons"].extend(a.reasons)

        # 角色决定：routing.role > router-<role> > role_map（含 override 记录）
        role: Optional[str] = None
        m = str(model or "")
        if isinstance(routing, dict) and routing.get("role"):
            role = str(routing.get("role"))
            out["override"] = "role"
            out["reasons"].append(f"role={role}（请求 routing.role 指定）")
        elif str(m).startswith(self.model_prefix + "-") and m != f"{self.model_prefix}-auto":
            role = m[len(self.model_prefix) + 1:]
            out["override"] = "router-model"
            out["reasons"].append(f"role={role}（虚拟模型 {m}）")
        else:
            role = self.role_map.get(a.task_type) or "fast"
            out["override"] = "auto"
            out["reasons"].append(f"role={role}（task_type={a.task_type} 映射）")
            # v1.7：带图请求 → 走 vision 角色（图片存在是**结构硬信号**，
            # 比关键词分类可靠；仅覆盖"自动"分支，显式 routing.role / router-<role> 不动）
            _wants_vision = has_image_content(body) and "vision" in self.roles
            if _wants_vision:
                role = "vision"
                out["override"] = "vision"
                out["reasons"].append("role→vision（请求含图片，走多模态档位）")
            # v1.4：Jev 档位判断只改写自动分支；显式 routing.role / router-<role> 不受影响
            if jev_info is not None:
                out["jev"] = jev_info
            # ⚠️ v1.7 修复：**Jev 不得覆盖 vision 档位**。
            # Jev 判断的是"文本任务类型"（chat/coding/…），它看不到图片；
            # 让它覆盖会把带图请求打回纯文本档 → 图被丢弃/答非所问。
            # vision 是结构硬信号，优先级高于 Jev 的文本档位判断。
            if jev_role and jev_role in self.roles:
                if _wants_vision:
                    out["reasons"].append(
                        f"role=vision（请求含图片，忽略 Jev 档位 {jev_role}：Jev 判文本类型，看不到图）")
                    if jev_role != role:
                        out["override"] = "vision"
                elif jev_role != role:
                    out["reasons"].append(f"role→{jev_role}（Jev 判断层覆盖规则档位 {role}）")
                else:
                    out["reasons"].append(f"role={role}（Jev 判断层确认）")
                # 覆盖与确认都要记 jev：档位来源确实是 Jev 判断层。
                # 只写覆盖分支会让 debug.role_source 在"确认"时误报 auto（测试抓到过）。
                if not _wants_vision:
                    out["override"] = "jev"
                    role = jev_role

        if role not in self.roles:
            out["error"] = {"code": "unknown_role", "http": 404,
                            "message": f"未知角色「{role}」。可用: {', '.join(sorted(self.roles))}"}
            return out
        cands = self._candidate_keys(role)
        if not cands:
            out["error"] = {"code": "empty_role", "http": 503,
                            "message": f"角色「{role}」未配置候选模型"}
            return out
        # v1.8：业务敏感数据守卫 —— 命中价格/毛利/核销/批量条码等业务数据时，
        # 候选只保留境内 provider（防价格体系经境外免费池出境）。
        # 作用于所有 router 角色（含显式 router-<role>，因为是数据出境边界而非档位偏好）。
        biz_info = None
        if self.biz_enabled and body.get("business_guard") is not False:
            try:
                biz_info = biz_inspect_body(body)
            except Exception as e:  # noqa: BLE001 —— 守卫异常不阻塞
                if self.log:
                    self.log.warning("business_guard 检测异常，按非敏感放行: %s", e)
                biz_info = None
            if biz_info and biz_info.get("sensitive"):
                sensitive_reason = "text"
            elif biz_info and has_image_content(body) and "biz_entity" in (biz_info.get("signals") or []):
                # 图片本身无法做文本扫描；若同请求/会话用户文本里出现了具体品牌或客户实体，
                # 该图大概率是业务截图（价格表/核销截图/门店后台），一并限境内。
                biz_info["sensitive"] = True
                sensitive_reason = "image_with_biz_entity"
            else:
                sensitive_reason = None
            if biz_info and biz_info.get("sensitive"):
                domestic_cands = biz_filter_domestic(cands, self.biz_domestic)
                out["business_guard"] = {
                    "sensitive": True,
                    "trigger": sensitive_reason,
                    "signals": biz_info.get("signals"),
                    "strong_hits": biz_info.get("strong_hits"),
                    "upc_count": biz_info.get("upc_count"),
                    "domestic_providers": list(self.biz_domestic),
                    "excluded": [c for c in cands if c not in domestic_cands],
                }
                out["reasons"].append(
                    "business_guard：检测到业务敏感数据（%s；%s），候选限定境内通道 %s；排除 %s"
                    % (sensitive_reason,
                       ", ".join(biz_info.get("strong_hits") or biz_info.get("signals") or [])[:80],
                       "/".join(self.biz_domestic),
                       ", ".join(c for c in cands if c not in domestic_cands)))
                cands = domestic_cands
                if not cands:
                    out["error"] = {
                        "code": "no_domestic_model", "http": 503,
                        "message": f"角色「{role}」中没有境内 provider 候选可处理业务敏感请求；"
                                   f"请在该角色 fallback 中加入 {'/'.join(self.biz_domestic)} 的模型。"}
                    return out
        out["role"] = role
        out["handled"] = True

        # 候选评分与排序（若 role 由显式指令或 Jev 覆盖，将评分画像对齐到目标 role）
        scoring_a = self._align_assessment_for_role(a, role)
        weights = effective_weights(scoring_a.task_type, self.weights_cfg, scoring_a, self.modulate)
        out["weights"] = {k: round(v, 4) for k, v in weights.items()}
        req_fmt = str((body.get("response_format") or {}).get("type") or "")
        # v1.7：带图请求只走支持视觉的候选（否则上游 400，报错无指向性）
        needs_vision = has_image_content(body)
        if needs_vision:
            out["needs_vision"] = True
        scored: List[Tuple[float, int, str, Dict[str, float]]] = []
        for idx, key in enumerate(cands):
            prof = self.profiles.get(key) or {}
            if prof.get("enabled") is False or prof.get("enabled") == "false":
                out["reasons"].append(f"{key}: 已在模型画像中禁用，跳过")
                continue
            if body.get("tools") and prof.get("supports_tools") is False:
                out["reasons"].append(f"{key}: 不支持 tools（协议限制），本请求排除")
                continue
            if req_fmt in ("json_object", "json_schema") and prof.get("supports_json") is False:
                out["reasons"].append(f"{key}: 不支持 response_format（协议限制），本请求排除")
                continue
            if needs_vision and prof.get("supports_vision") is not True:
                out["reasons"].append(f"{key}: 不支持图片输入（协议限制），本请求排除")
                continue
            total, comp, notes = self.score_candidate(key, scoring_a, weights)
            scored.append((total, idx, key, comp))
            out["candidate_scores"][key] = round(total, 4)
            if self.log:
                for n in notes:
                    out["reasons"].append(n)
        if not scored:
            if needs_vision:
                # v1.7：带图但没有可吃图的模型 → 明确报 4xx + 列出可用的视觉模型
                out["error"] = {"code": "no_vision_model", "http": 400,
                                "message": vision_error_message(
                                    vision_candidates(self.profiles, cands))}
            else:
                out["error"] = {"code": "no_candidate", "http": 503,
                                "message": f"角色「{role}」候选全部不可用（禁用/协议限制/缺配置）"}
            return out
        if self.scoring_enabled:
            scored.sort(key=lambda x: (-x[0], x[1]))   # 分数降序；同分按配置顺序
        # v1.5.1 pin_primary（质量优先）：锁定本角色配置顺序中第一个通过协议过滤的候选为首选，
        # 其余按评分降序作降级链。provider 熔断 → 放弃锁定回评分序（防把单子钉死在不健康上游）。
        pin_on = bool((self.roles.get(role) or {}).get("pin_primary"))
        if pin_on and scored:
            cfg_order = {k: i for i, k in enumerate(cands)}
            pinned_entry = min(scored, key=lambda x: cfg_order.get(x[2], 1 << 30))
            pinned = pinned_entry[2]
            prov = self._provider_of(pinned)
            circuit_open = False
            try:
                cs = self.engine.circuits.snapshot() if self.engine and self.engine.circuits else {}
                circuit_open = str((cs.get(prov) or {}).get("state")) == "open"
            except Exception:  # noqa: BLE001
                circuit_open = False
            if circuit_open:
                out["reasons"].append(f"pin 跳过首选 {pinned}（provider {prov} 熔断中，回评分序）")
            else:
                others = [x for x in scored if x[2] != pinned]
                # 2026-11-02：pin 后其余严格按角色 YAML 配置顺序降级（不再按评分重排），
                # 否则 brain 会在 CPA 失败后先打高分付费 GLM，拖慢落到 WorkBuddy。
                others.sort(key=lambda x: cfg_order.get(x[2], 1 << 30))
                scored = [pinned_entry] + others
                out["reasons"].append(f"selected={pinned}（pin_primary 锁定角色首选，其余按配置序降级）")
        selected = scored[0][2]
        out["selected"] = selected
        out["hops"] = [k for _, _, k, _ in scored]
        out["reasons"].append(f"selected={selected}（评分优先；候选顺序: {', '.join(out['hops'])}）")

        # strict_mode：显式指定（routing.model）且其 Provider 熔断 → 直接失败（不做自动降级）
        if self.strict_mode and routing.get("model"):
            provider = self._provider_of(str(routing.get("model")))
            try:
                cs = self.engine.circuits.snapshot() if self.engine and self.engine.circuits else {}
                if str((cs.get(provider) or {}).get("state")) == "open":
                    out["strict_fail"] = True
                    out["error"] = {"code": "circuit_open_strict", "http": 503,
                                    "message": f"指定模型 {routing.get('model')} 的 Provider「{provider}」"
                                               f"熔断中；strict_mode=true 直接返回失败"}
            except Exception:  # noqa: BLE001
                pass
        return out

    # ---------------- Debug 载荷 ----------------
    def build_debug(self, plan: Dict[str, Any], model: str) -> Dict[str, Any]:
        a = plan.get("assessment") or {}
        return {
            "requested_model": model,
            "task_type": plan.get("task_type"),
            "complexity": a.get("complexity"),
            "dimensions": {k: a.get(k) for k in
                           ("coding_level", "reasoning_level", "context_level", "cost_sensitivity",
                            "latency_sensitivity", "reliability_requirement")},
            "selected_role": plan.get("role"),
            "role_source": plan.get("override"),
            "rule_keyword_scores": {"top": a.get("kw_top"), "second": a.get("kw_second")},
            "jev": plan.get("jev"),
            "business_guard": plan.get("business_guard"),
            "selected_model": plan.get("selected"),
            "candidate_order": plan.get("hops") or [],
            "candidate_scores": plan.get("candidate_scores") or {},
            "weights": plan.get("weights") or {},
            "reason": plan.get("reasons") or [],
        }


def arena_enabled(cfg: Dict[str, Any]) -> Tuple[bool, float]:
    """Arena 开关与采样率（默认关；quality 不伪造，仅客观指标对比）。"""
    ar = (cfg.get("router") or {}).get("arena") or {}
    return bool(ar.get("enabled", False)), float(ar.get("sample_rate") or 0.0)


def arena_pick(plan: Dict[str, Any], rng: Optional[random.Random] = None) -> Optional[str]:
    """从候选里挑一个"次优"模型用于对比（排除已选）。"""
    hops = [h for h in (plan.get("hops") or []) if h != plan.get("selected")]
    if not hops:
        return None
    r = rng or random
    return hops[0] if r.random() < 0.5 else hops[min(1, len(hops) - 1)]


async def run_arena_duel(engine, primary_res, body: Dict[str, Any], route: Dict[str, Any]) -> None:
    """Arena 低频对比：把同一请求再发给一个候选模型（异步、绝不影响主链路）。

    - 默认不启用（router.arena.enabled=false）；启用后按 sample_rate 采样；
    - 只记录客观指标（成功/时延/token/估算成本）；quality_score 恒 NULL（无自动裁判，禁止伪造）；
    - 对比调用不占熔断、不写 model_stats（避免污染主指标），只写 arena_results 表。
    """
    try:
        plan = route.get("plan") or {}
        hops = [h for h in (plan.get("hops") or []) if h != plan.get("selected")]
        if not hops or "/" not in str(hops[0]):
            return
        alt_key = str(hops[0])
        p_name, p_model = alt_key.split("/", 1)
        prov = (getattr(engine, "providers", {}) or {}).get(p_name)
        if not prov:
            return
        t0 = time.perf_counter()
        ok = False
        usage = None
        detail = ""
        try:
            data = await engine._dispatch(prov, p_model, body)  # noqa: SLF001（同包内部对比调用）
            ok = True
            usage = data.get("usage") or None
        except Exception as e:  # noqa: BLE001
            detail = f"{type(e).__name__}: {e}"
        lat = int((time.perf_counter() - t0) * 1000)
        cost = None
        try:
            sch = getattr(engine, "scheduler", None)
            if sch is not None:
                cost = sch.estimate_cost(alt_key, usage)
        except Exception:  # noqa: BLE001
            pass
        db = getattr(getattr(engine, "usage", None), "db", None)
        if db is not None:
            db.record_arena({
                "request_id": getattr(primary_res, "request_id", None),
                "task_type": (plan.get("task_type") or None),
                "primary_model": f"{primary_res.provider_used}/{primary_res.model_used}",
                "alt_model": alt_key,
                "primary_ok": bool(primary_res.ok),
                "alt_ok": ok,
                "primary_latency_ms": getattr(primary_res, "latency_ms", None),
                "alt_latency_ms": lat,
                "primary_cost": getattr(primary_res, "estimated_cost", None),
                "alt_cost": cost,
                "detail": detail})
    except Exception:  # noqa: BLE001
        pass
