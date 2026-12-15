# -*- coding: utf-8 -*-
"""停止 AI Router：优先优雅停服（/v1/admin/shutdown），兜底按 pidfile 强杀。"""
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

PROJ = Path(__file__).resolve().parent.parent
cfg = yaml.safe_load((PROJ / "config.yaml").read_text(encoding="utf-8"))
PORT = int((cfg.get("server") or {}).get("port") or 8890)
BASE = f"http://127.0.0.1:{PORT}"


def port_open() -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def main() -> int:
    if not port_open():
        print(f"AI Router not running (port {PORT} closed)")
        return 0
    try:
        req = urllib.request.Request(BASE + "/v1/admin/shutdown", method="POST")
        with urllib.request.urlopen(req, timeout=10) as r:
            print("graceful shutdown sent:", r.status)
    except Exception as e:
        print("graceful shutdown failed:", type(e).__name__, e)
    for _ in range(24):
        if not port_open():
            print("AI Router stopped OK")
            return 0
        time.sleep(0.5)
    pf = PROJ / "logs" / "router.pid"
    if pf.exists():
        try:
            pid = int(pf.read_text(encoding="utf-8").strip())
            subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
            time.sleep(1.0)
            if not port_open():
                print(f"force stopped (taskkill PID {pid})")
                return 0
        except Exception as e:
            print("taskkill failed:", e)
    print("WARN: port still occupied; check logs/router.pid")
    return 1


if __name__ == "__main__":
    sys.exit(main())
