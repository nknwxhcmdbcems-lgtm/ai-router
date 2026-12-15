# -*- coding: utf-8 -*-
"""运营观察报告（P1-3）：从 logs/calls.db 直接回答「过去 N 小时」清单。

用法：
    .venv\\Scripts\\python.exe scripts\\ops_report.py [--hours 24] [--db 路径]

输出项：总请求数 / WorkBuddy 请求数与成功率 / fallback 数与占比 / GPT / DeepSeek 官方 /
        平均延迟 / P95 / 错误类型 Top / Circuit OPEN 次数 / Paid fallback 次数（含被拦截数）。
数据只含元数据，不含 prompt 正文与任何敏感信息。
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

from app.ulog import CallDB  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="AI Router 运营报告（SQLite）")
    ap.add_argument("--hours", type=float, default=24.0, help="统计窗口（小时），默认 24")
    ap.add_argument("--db", default=None, help="calls.db 路径（默认 logs/calls.db）")
    a = ap.parse_args()

    db_path = Path(a.db) if a.db else PROJ / "logs" / "calls.db"
    if not db_path.exists():
        print(f"[ERROR] 找不到数据库：{db_path}")
        sys.exit(1)

    since = time.time() - a.hours * 3600
    m = CallDB(db_path).metrics_summary(since)
    con = sqlite3.connect(str(db_path))

    since_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(since))
    print(f"== AI Router 运营报告（过去 {a.hours:g} 小时，自 {since_str}）==")
    print(f"总请求数            : {m['requests']}")
    row = con.execute(
        "SELECT COUNT(*), SUM(CASE WHEN status='ok' THEN 1 ELSE 0 END) FROM calls"
        " WHERE ts_unix>=? AND provider='workbuddy'", (since,)).fetchone()
    wb_n, wb_ok = int(row[0] or 0), int(row[1] or 0)
    print(f"WorkBuddy 请求数    : {wb_n}")
    if wb_n:
        print(f"WorkBuddy 成功率    : {wb_ok / wb_n * 100:.1f}% ({wb_ok}/{wb_n})")
    else:
        print("WorkBuddy 成功率    : -（窗口内无请求）")
    print(f"fallback 数         : {m['fallback']['count']}（占全部请求 {m['fallback']['rate']:.2%}）")
    print(f"GPT 请求数          : {m['providers'].get('gpt', 0)}")
    print(f"DeepSeek 官方请求数 : {m['providers'].get('deepseek', 0)}")
    lat = m["latency"]
    print(f"平均延迟            : {lat['avg_ms']} ms" if lat["avg_ms"] is not None else "平均延迟            : -")
    print(f"P95 延迟            : {lat['p95_ms']} ms" if lat["p95_ms"] is not None else "P95 延迟            : -")
    if m["error_types"]:
        print("错误类型 Top        : " + "; ".join(f"{x['type']}×{x['count']}" for x in m["error_types"]))
    else:
        print("错误类型 Top        : 无")
    print(f"Circuit OPEN 次数   : {m['circuit_opens']}")
    pf = m["paid_fallback"]
    print(f"Paid fallback 次数  : {pf['count']}（其中被成本护栏拦截 {pf['blocked']} 次）")
    print("")
    print(f"[口径] 数据源：{db_path.name}（仅元数据，不含正文）。Paid fallback = 自动降级链命中"
          f" deepseek/ 且非显式请求（smart/fallback 直连不计）。")
    con.close()


if __name__ == "__main__":
    main()
