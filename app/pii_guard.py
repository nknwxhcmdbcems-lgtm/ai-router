# -*- coding: utf-8 -*-
"""v1.6：出境 PII 可逆脱敏（借鉴 magpie 网关中间件的 onRequest/onResponse 机制）

背景
----
magpie（yetone/magpie）的网关中间件能做到：请求发往 provider **之前**改写 body，
响应回来**之后**还原。已实测该机制在 magpie 上有效（见 skill `magpie-local-gateway`）。

本机 ai-router 原有脱敏只在 **Jev 档位判断** 这一条链路上（`jev_role.mask_pii`），
且是**不可逆标签替换**（`[银行卡]`），无法还原。主模型调用（`core.py` 的
`_call_openai_json` / `_call_codex_json`）**原文直发云端 provider**。

本模块提供**可逆**脱敏：
- 出境：原文 → 确定性占位符（`[CARD-1]`），并把映射记在**请求级** session 里
- 入境：占位符 → 原文，还原给调用方（Hermes / 业务 Agent）

关键设计
--------
1. **映射只活在请求生命周期内**（随 session 对象走），不落盘、不进日志、不进 calls.db。
   与 magpie 的差别：magpie 把登录凭据复制到 `~/.config/magpie/logins.json`，
   本模块不复制任何凭据。
2. **按 provider 开关**：`pii.exempt` 名单豁免；`pii.only` 非空则只对名单内脱敏。
   注意——**127.0.0.1 并不等于数据不出网**：本机 8788（WorkBuddy）、
   8898（Codex 网关）都是本地代理但最终转云端，所以默认**不按 base_url 自动豁免**。
3. **不脱敏数量词**（沿用 `jev_role._PII_RULES` 的口径）：金额/条数是业务语义信号。
4. **占位符可预测**：模型看到 `[CARD-1]` 仍能理解"这里有个卡号"，
   响应回来后还原为原值，模型与调用方都不丢信息。
5. **失败即放行**：任何异常都退回原文直发，绝不因为脱敏把请求搞挂。
"""
from __future__ import annotations

import json
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

# 出境脱敏规则：只抹直接标识，不动数量/金额（数量词是业务语义信号）
# 与 jev_role._PII_RULES 同源，避免两处口径漂移。
_PII_RULES: List[Tuple[str, "re.Pattern[str]"]] = [
    ("证件号", re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")),
    ("银行卡", re.compile(r"(?<!\d)\d{16,19}(?!\d)")),
    ("电话", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")),
    ("座机", re.compile(r"(?<!\d)0\d{2,3}[- ]?\d{7,8}(?!\d)")),
    ("邮箱", re.compile(r"[\w.+\-]+@[\w\-]+\.[\w\-]+")),
    ("wxid", re.compile(r"wxid_[0-9a-zA-Z_\-]+")),
]

# 占位符类型：英文短码（避免中文占位符在某些上游 tokenizer 里被拆坏）
_TAG2CODE = {
    "证件号": "ID",
    "银行卡": "CARD",
    "电话": "PHONE",
    "座机": "LAND",
    "邮箱": "MAIL",
    "wxid": "WXID",
}


# 工具财务表中的小数尾数可能恰好符合电话格式。只识别有表头的数值列，
# 不能把任意点号后的号码放行（例如通讯录中的“1.电话号码”）。
_VALUE_HEADER = re.compile(
    r"(?:[A-Z]{1,3}_)?(?:amount|price|subsidy|qty|quantity|rebate|cost|total|"
    r"金额|需补差金额|补差金额|品牌方补贴|补贴|出货数量|数量|单价|出货价|出厂价|最终成本)"
    r"(?:[（(]元[）)])?", re.I,
)
_VALUE_CELL = re.compile(
    r"(?:[+-]?[0-9]{1,15}(?:\.([0-9]+))?|:?-{2,}:?|[-—/]|未填|缺失|N/A|null)?", re.I
)
_PHONE_FRACTION = re.compile(r"[0-9]\.[01][0-9]{9,11}(?![0-9])")
_TOOL_STRING = re.compile(r'"(?:output|stdout|text)"\s*:\s*"')


def _table_view(text: str) -> tuple[str, int]:
    """取终端输出字段的原始区间，保留转义换行和制表符占用的宽度。"""
    field = _TOOL_STRING.search(text) if text.lstrip().startswith("{") else None
    if not field:
        return text, 0
    offset = field.end()
    try:
        _, end = json.decoder.scanstring(text, offset)
    except ValueError:
        return "", 0
    raw = text[offset:end - 1]
    return raw.replace("\\r", "  ").replace("\\n", " \n").replace("\\t", " \t"), offset


def _numeric_fractions(text: str) -> set[tuple[int, int]]:
    """返回数值列的小数部分区间。定位时保留 JSON 转义字符的宽度。"""
    if not _PHONE_FRACTION.search(text):
        return set()
    view, offset = _table_view(text)
    spans: set[tuple[int, int]] = set()
    columns: set[int] = set()
    width = 0
    sep = ""
    for line in view.splitlines(keepends=True):
        start = offset
        offset += len(line)
        delimiter = next((d for d in ("|", "\t", ",") if d in line), "")
        if not delimiter:
            columns.clear()
            continue
        cells = line.split(delimiter)
        if columns and delimiter == sep and len(cells) == width:
            row_spans = []
            for i, cell in enumerate(cells):
                if i in columns:
                    value = _VALUE_CELL.fullmatch(cell.strip())
                    if not value:
                        break
                    if value.group(1) and 10 <= len(value.group(1)) <= 12:
                        end = start + len(cell.rstrip())
                        row_spans.append((end - len(value.group(1)), end))
                start += len(cell) + 1
            else:
                spans.update(row_spans)
                continue
        sep, width = delimiter, len(cells)
        columns = {i for i, name in enumerate(cells) if _VALUE_HEADER.fullmatch(name.strip())}
    return spans


class RedactionSession:
    """一次请求内的可逆脱敏上下文。

    线程安全：同一 session 可能被流式响应的多个回调触碰。
    """

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._map: Dict[str, str] = {}          # 占位符 -> 原文
        self._rev: Dict[str, str] = {}          # 原文 -> 占位符（保证同值同占位符）
        self._counters: Dict[str, int] = {}
        self._lock = threading.Lock()
        self.hits: Dict[str, int] = {}         # 命中统计（只计数，不落原文）
        self.redacted_any = False

    # ---------- 出境 ----------
    def _token_for(self, tag: str, original: str) -> str:
        with self._lock:
            existing = self._rev.get(original)
            if existing:
                return existing
            code = _TAG2CODE.get(tag, "PII")
            n = self._counters.get(code, 0) + 1
            self._counters[code] = n
            token = "[%s-%d]" % (code, n)
            self._map[token] = original
            self._rev[original] = token
            return token

    def redact_text(self, text: str, *, tool_output: bool = False) -> str:
        """原文 -> 占位符（可逆）。"""
        if not self.enabled or not isinstance(text, str) or not text:
            return text
        out = text
        for tag, pat in _PII_RULES:
            # 上一轮替换可能改变偏移。按当前字符串定位，不按号码值豁免。
            keep = _numeric_fractions(out) if tool_output and tag in {"电话", "座机"} else set()

            def _sub(m: "re.Match[str]") -> str:
                if m.span() in keep:
                    return m.group(0)
                tok = self._token_for(tag, m.group(0))
                with self._lock:
                    self.hits[tag] = self.hits.get(tag, 0) + 1
                return tok
            out = pat.sub(_sub, out)
        if out != text:
            self.redacted_any = True
        return out

    def redact_body(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """返回**脱敏后的副本**（原 body 不被修改）。

        只复制会被改动的部分（messages / user），其余字段共享引用——
        避免大 body 深拷贝带来的耗时。任何异常都退回原 body（放行原文）。
        """
        if not self.enabled or not isinstance(body, dict):
            return body
        try:
            new = dict(body)
            msgs = body.get("messages")
            if isinstance(msgs, list):
                new_msgs: List[Any] = []
                for m in msgs:
                    if not isinstance(m, dict):
                        new_msgs.append(m)
                        continue
                    m2 = dict(m)
                    tool_output = m2.get("role") in ("tool", "function")
                    c = m2.get("content")
                    if isinstance(c, str):
                        m2["content"] = self.redact_text(c, tool_output=tool_output)
                    elif isinstance(c, list):
                        blocks: List[Any] = []
                        for b in c:
                            if isinstance(b, dict):
                                b2 = dict(b)
                                if isinstance(b2.get("text"), str):
                                    b2["text"] = self.redact_text(b2["text"], tool_output=tool_output)
                                blocks.append(b2)
                            else:
                                blocks.append(b)
                        m2["content"] = blocks
                    new_msgs.append(m2)
                new["messages"] = new_msgs
            u = new.get("user")
            if isinstance(u, str):
                new["user"] = self.redact_text(u)
            return new
        except Exception:  # noqa: BLE001 —— 脱敏失败一律放行原文
            return body

    # ---------- 入境 ----------
    def tokens(self) -> List[str]:
        """占位符列表（按长度降序，避免 `[CARD-1]` 误伤 `[CARD-10]`）。"""
        with self._lock:
            return sorted(self._map.keys(), key=len, reverse=True)

    def reveal_text(self, text: str) -> str:
        """占位符 -> 原文（还原）。"""
        if not isinstance(text, str) or not text:
            return text
        if not self._map:
            return text
        out = text
        for token in self.tokens():
            if token in out:
                out = out.replace(token, self._map[token])
        return out

    def reveal_obj(self, obj: Any) -> Any:
        if isinstance(obj, str):
            return self.reveal_text(obj)
        if isinstance(obj, list):
            for i, v in enumerate(obj):
                obj[i] = self.reveal_obj(v)
            return obj
        if isinstance(obj, dict):
            for k, v in list(obj.items()):
                obj[k] = self.reveal_obj(v)
            return obj
        return obj

    def summary(self) -> Dict[str, Any]:
        """留痕用：只有计数和类型，绝不含原文。"""
        return {
            "enabled": self.enabled,
            "redacted": self.redacted_any,
            "hits": dict(self.hits),
            "fields": len(self._map),
        }


class StreamRevealer:
    """流式响应还原器：处理占位符被拆到多个 chunk 的情况。

    模型回显的 `[CARD-1]` 可能被上游切成 `[CAR` + `D-1]` 两个 SSE 块，
    逐块做字符串替换会漏还原。这里扣住"可能是占位符前缀"的尾巴，
    等下一块补齐再还原。
    """

    def __init__(self, session: RedactionSession) -> None:
        self.session = session
        self._buf = ""

    def feed(self, text: str) -> str:
        """喂入一段增量文本，返回**可以安全下发**的部分（尾巴被扣住）。"""
        if not isinstance(text, str) or not text:
            return text
        buf = self._buf + text
        hold = self._hold_len(buf)
        if hold:
            out, self._buf = buf[:-hold], buf[-hold:]
        else:
            out, self._buf = buf, ""
        return self.session.reveal_text(out)

    def flush(self) -> str:
        """流结束，冲掉剩余缓冲（此时不再有后续块可补齐）。"""
        out, self._buf = self._buf, ""
        return self.session.reveal_text(out)

    def _hold_len(self, buf: str) -> int:
        """buf 末尾有多少字符可能是某个占位符的真前缀（需要扣住等待）。"""
        best = 0
        for token in self.session.tokens():
            maxlen = min(len(token) - 1, len(buf))
            for L in range(maxlen, 0, -1):
                if buf.endswith(token[:L]):
                    if L > best:
                        best = L
                    break
        return best


class StreamFrameRevealer:
    """按 SSE 帧还原流式响应里的占位符。

    两个必须处理的细节：
    1. **占位符被拆到多帧**：模型回显的 `[CARD-1]` 可能被上游切成 `[CAR` + `D-1]`，
       逐帧做字符串替换会漏还原 → 用 `StreamRevealer` 扣住"可能是占位符前缀"的尾巴。
    2. **tool_calls 参数**：`delta.tool_calls[].function.arguments` 也是字符串流，
       同样要还原（否则工具会拿到 `[CARD-1]` 而不是真值）。每个 tool_call 独立缓冲。
    """

    def __init__(self, session: RedactionSession) -> None:
        self.session = session
        self._revealers: Dict[str, StreamRevealer] = {}
        self._tc_meta: Dict[str, int] = {}

    def _revealer(self, key: str) -> StreamRevealer:
        r = self._revealers.get(key)
        if r is None:
            r = StreamRevealer(self.session)
            self._revealers[key] = r
        return r

    def apply(self, frame: Dict[str, Any]) -> bool:
        """就地还原一帧；返回是否发生过改动。"""
        changed = False
        for choice in (frame.get("choices") or []):
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                continue
            c = delta.get("content")
            if isinstance(c, str) and c:
                out = self._revealer("content").feed(c)
                if out != c:
                    delta["content"] = out
                    changed = True
            for pos, tc in enumerate(delta.get("tool_calls") or []):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function")
                if not isinstance(fn, dict):
                    continue
                a = fn.get("arguments")
                if isinstance(a, str) and a:
                    tcidx = tc.get("index")
                    tcidx = pos if not isinstance(tcidx, int) else tcidx
                    key = "tc:%d:%d" % (tcidx, pos)
                    self._tc_meta[key] = tcidx
                    out = self._revealer(key).feed(a)
                    if out != a:
                        fn["arguments"] = out
                        changed = True
        return changed

    def flush(self) -> List[Dict[str, Any]]:
        """流末：把扣住的尾巴作为额外的帧产出（否则客户端会丢掉尾巴文本）。"""
        frames: List[Dict[str, Any]] = []
        content = self._revealers.get("content")
        if content is not None:
            tail = content.flush()
            if tail:
                frames.append({"choices": [{"index": 0, "delta": {"content": tail}}]})
        for key, r in list(self._revealers.items()):
            if key == "content":
                continue
            tail = r.flush()
            if tail:
                frames.append({"choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": self._tc_meta.get(key, 0),
                     "function": {"arguments": tail}}]}}]})
        return frames


def should_redact_provider(prov: Dict[str, Any], cfg_pii: Dict[str, Any]) -> bool:
    """判断某个 provider 是否**在脱敏范围内**。

    - `pii.exempt` 名单内 → 豁免
    - `pii.only` 非空 → 只对名单内生效
    - 其余按默认（生效）

    注意：**不按 base_url 是否 127.0.0.1 自动豁免**——本机 8788（WorkBuddy）、
    8898（Codex 网关）都是本地代理但最终把数据转到了云端。

    总开关（`pii.enabled`）与 per-request 覆盖（`body["pii"]`）由调用方判断，
    本函数只回答"这个 provider 在不在范围内"。
    """
    name = str(prov.get("name") or "")
    exempt = {str(x) for x in (cfg_pii.get("exempt") or [])}
    only = {str(x) for x in (cfg_pii.get("only") or [])}
    if name in exempt:
        return False
    if only:
        return name in only
    return True
