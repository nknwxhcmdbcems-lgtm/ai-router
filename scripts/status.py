# -*- coding: utf-8 -*-
"""查看 AI Router 状态：健康 + Provider 明细 + 最近调用。"""
import json
import sys
import urllib.request
from pathlib import Path

import yaml

PROJ = Path(__file__).resolve().parent.parent
cfg = yaml.safe_load((PROJ / "config.yaml").read_text(encoding="utf-8"))
PORT = int((cfg.get("server") or {}).get("port") or 8890)
BASE = f"http://127.0.0.1:{PORT}"


def get(path: str, timeout: int = 10):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    try:
        h = get("/health")
    except Exception as e:
        print(f"AI Router not running ({BASE}): {type(e).__name__}")
        return 1
    print("=== /health ===")
    print(json.dumps(h, ensure_ascii=False, indent=2))
    try:
        ps = get("/provider_status")
        print("=== providers ===")
        for name, st in ps.items():
            print(f"  {name:<10} {str(st.get('status')):<7} lat={st.get('latency_ms')}ms "
                  f"fails={st.get('consecutive_failures')} err={st.get('last_error')}")
    except Exception as e:
        print("provider_status failed:", e)
    usage = PROJ / "logs" / "usage.jsonl"
    if usage.exists():
        lines = usage.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-5:]
        print("=== last calls ===")
        for l in lines:
            try:
                j = json.loads(l)
                print(f"  {j.get('ts')} {j.get('model_requested')} -> {j.get('provider_used')}/{j.get('model_used')} "
                      f"{j.get('latency_ms')}ms status={j.get('status')} fb={j.get('fallback_used')}")
            except Exception:
                print("  ", l[:120])
    return 0


if __name__ == "__main__":
    sys.exit(main())
