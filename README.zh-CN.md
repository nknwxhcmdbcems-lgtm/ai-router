# AI Router · 本地统一 OpenAI 兼容模型路由网关

[English](README.md) | 简体中文

面向本机多 Agent 与自动化脚本的轻量级 OpenAI 兼容统一入口（默认监听 `127.0.0.1:8890`）。集中管理多模型路由、重试降级、**Provider 独立熔断**、**付费降级成本护栏**、**PII 与商业敏感数据守卫**以及 SQLite 运营观测。

## 核心特性

- **Provider 独立熔断**：按上游独立统计连续失败（超时 / 429 / 5xx / 断连），达到阈值自动熔断跳过，后台定时半开探活自动恢复。
- **付费降级成本护栏**：按小时/天硬性限制“自动降级打到付费上游”的请求次数，超限立即返回 `429 PAID_FALLBACK_BUDGET_EXCEEDED`（零额外消耗），显式指定的付费别名仍正常放行。
- **智能多模型调度**：提供 `router-auto`、`router-coder`、`router-brain`、`router-fast` 虚拟模型，按任务类型与 6 因子评分自动择优。
- **隐私与业务安全守卫**：
  - `app/pii_guard.py`：外发前对手机号、证件号、银行卡、邮箱、密钥等做可逆脱敏；
  - `app/business_guard.py`：可配置商业敏感数据守卫，命中报价/毛利/条码/自定义实体时自动收窄到受信任/本地模型。
- **配置与日志安全加固**：
  - 严格拒绝 YAML 重复键（防止静默覆盖）；
  - `api_key_file` 缺失时直接报 `ConfigError`，绝不把文件路径当密钥发出；
  - 日志与错误出口多模式密钥脱敏（`sk-*`、`ghp_*`、`Bearer`、`api_key=`、`Cookie:`）。

## 快速开始

```bash
git clone https://github.com/nknwxhcmdbcems-lgtm/ai-router.git
cd ai-router

python -m venv .venv
pip install -e .

cp config.example.yaml config.yaml
# 设置你的环境变量（OPENAI_API_KEY / DEEPSEEK_API_KEY 等）
python -m app.main
```

## 运行测试

```bash
python -m unittest discover -s tests -t . -v
```

## 许可证

[MIT](LICENSE)
