# -*- coding: utf-8 -*-
"""等待 AI Router 就绪（start.bat 调用）。"""
import sys
import time
import urllib.request
from pathlib import Path

import yaml

PROJ = Path(__file__).resolve().parent.parent
cfg = yaml.safe_load((PROJ / "config.yaml").read_text(encoding="utf-8"))
PORT = int((cfg.get("server") or {}).get("port") or 8890)

for i in range(60):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
            if r.status == 200:
                print(f"AI Router ready: http://127.0.0.1:{PORT}  ({i * 0.5:.1f}s)")
                sys.exit(0)
    except Exception:
        pass
    time.sleep(0.5)
print("Timeout: AI Router not ready. Check logs/router.log")
sys.exit(1)
