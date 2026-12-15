# -*- coding: utf-8 -*-
"""AI Router 测试辅助：可切换模式的模拟上游（OpenAI 兼容）。

用途：TEST6/7（上游 429 / 超时等）与熔断恢复测试。模式通过 state JSON 文件随时切换，
无需重启本进程。每个响应后关闭连接（防 keep-alive 复用污染——历史实测坑）。

用法：
    python mock_upstream.py --port 9911 --state <state.json> --hits <hits.jsonl>

模式（state 文件内容 {"mode": "..."}）：
    ok / 429 / 500 / 401 / hang / destroy / truncate

端点：
    POST /v1/chat/completions   按模式响应（stream=true 时返回 SSE）
    GET  /health                200 {"status":"ok"}
    GET  /v1/models             模型列表
    GET  /_hits                 已收到 chat 请求数 + 当前模式
    GET  /_mode                 当前模式
"""
from __future__ import annotations

import argparse
import json
import socket
import struct
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ARGS = None
HITS = {"n": 0}


def current_mode() -> str:
    try:
        with open(ARGS.state, encoding="utf-8") as f:
            return str(json.load(f).get("mode", "ok"))
    except Exception:
        return "ok"


def record_hit(path: str) -> None:
    try:
        with open(ARGS.hits, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.time(), "path": path, "mode": current_mode(),
                                "port": ARGS.port}) + "\n")
    except Exception:
        pass


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # noqa: A003
        pass

    def _drain(self) -> bytes:
        raw = b""
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n:
                raw = self.rfile.read(n)
            elif "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
                chunks = []
                while True:
                    line = self.rfile.readline()
                    if not line:
                        break
                    size = int((line.strip().split(b";")[0] or b"0"), 16)
                    chunks.append(self.rfile.read(size))
                    self.rfile.read(2)
                    if size == 0:
                        break
                raw = b"".join(chunks)
        except Exception:
            pass
        return raw

    def _json(self, code: int, obj) -> None:
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(b)
        except Exception:
            pass
        self.close_connection = True

    def _sse_chat(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        mid = f"mock-{ARGS.port}"
        frames = [
            {"id": mid, "object": "chat.completion.chunk", "model": "deepseek-v4.1-flash",
             "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
            {"id": mid, "object": "chat.completion.chunk", "model": "deepseek-v4.1-flash",
             "choices": [{"index": 0, "delta": {"content": f"MOCK-STREAM-P{ARGS.port}"}, "finish_reason": None}]},
            {"id": mid, "object": "chat.completion.chunk", "model": "deepseek-v4.1-flash",
             "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        try:
            for fr in frames:
                self.wfile.write(b"data: " + json.dumps(fr, ensure_ascii=False).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except Exception:
            pass
        self.close_connection = True

    def do_GET(self):  # noqa: N802
        if self.path.startswith("/_hits"):
            self._json(200, {"hits": HITS["n"], "mode": current_mode(), "port": ARGS.port})
        elif self.path.startswith("/_mode"):
            self._json(200, {"mode": current_mode()})
        elif self.path.startswith("/v1/models"):
            self._json(200, {"object": "list", "data": [
                {"id": "deepseek-v4.1-flash", "object": "model", "owned_by": "mock"}]})
        else:
            self._json(200, {"status": "ok", "mock": True, "port": ARGS.port})

    def do_POST(self):  # noqa: N802
        raw = self._drain()
        is_chat = self.path.startswith("/v1/chat/completions")
        if is_chat:
            HITS["n"] += 1
        record_hit(self.path)
        m = current_mode()
        if m == "429":
            self._json(429, {"error": {"message": "mock upstream rate limit (429)"}})
            return
        if m == "500":
            self._json(500, {"error": {"message": "mock upstream internal error (500)"}})
            return
        if m == "401":
            self._json(401, {"error": {"message": "mock upstream unauthorized (401)"}})
            return
        if m == "hang":
            time.sleep(25)
            self.close_connection = True
            return
        if m == "destroy":
            try:
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                                           struct.pack("ii", 1, 0))
                self.connection.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                self.connection.close()
            except Exception:
                pass
            return
        if m == "truncate":
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", "9000")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n')
                self.wfile.flush()
            except Exception:
                pass
            self.close_connection = True
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            return
        # ok 模式
        stream = False
        try:
            stream = bool(json.loads(raw.decode("utf-8", "replace")).get("stream"))
        except Exception:
            pass
        if is_chat and stream:
            self._sse_chat()
            return
        self._json(200, {
            "id": f"mock-{ARGS.port}", "object": "chat.completion",
            "model": "deepseek-v4.1-flash",
            "choices": [{"index": 0, "message": {"role": "assistant",
                                                 "content": f"MOCK-OK-P{ARGS.port}"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
        })


def main() -> None:
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9911)
    ap.add_argument("--state", default="mock-state.json")
    ap.add_argument("--hits", default="mock-hits.jsonl")
    ARGS = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", ARGS.port), H)
    print(f"mock upstream on 127.0.0.1:{ARGS.port} (state={ARGS.state})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
