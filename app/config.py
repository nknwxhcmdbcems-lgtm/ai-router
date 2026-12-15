# -*- coding: utf-8 -*-
"""Configuration loader: config.yaml + secret resolution (env / local file reference).

Priority: explicit load_config(path) > AI_ROUTER_CONFIG env var > <project>/config.yaml.
Security guarantees:
- Rejects duplicate YAML keys explicitly (prevents silent overrides).
- Never falls back to treating a missing api_key_file path as a literal secret.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

PROJ = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJ / "config.yaml"


class ConfigError(RuntimeError):
    pass


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate mapping keys instead of silently overwriting."""


def _construct_mapping_no_duplicates(loader: _UniqueKeySafeLoader, node: yaml.MappingNode, deep: bool = False):
    mapping: Dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            mark = getattr(key_node, "start_mark", None)
            loc = f" (line {mark.line + 1})" if mark else ""
            raise ConfigError(f"Duplicate YAML key '{key}'{loc}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping_no_duplicates,
)


def load_yaml_strict(text: str) -> Dict[str, Any]:
    try:
        data = yaml.load(text, Loader=_UniqueKeySafeLoader)
    except ConfigError:
        raise
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML syntax: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError("Top-level configuration must be a YAML mapping")
    return data


def resolve_config_path(path: Optional[Path] = None) -> Path:
    if path is not None:
        p = Path(path)
        return p if p.is_absolute() else (PROJ / p)
    env = os.environ.get("AI_ROUTER_CONFIG", "").strip()
    if env:
        p = Path(env)
        return p if p.is_absolute() else (PROJ / p)
    return CONFIG_PATH


def _read_env_file(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def resolve_secret(ref: str, key: Optional[str] = None, *, base_dir: Optional[Path] = None,
                   strict_file: bool = True) -> str:
    """Resolve secret from an env reference or local file.

    Supported formats:
    - "env:NAME"         -> read environment variable NAME
    - "/path/to/xx.json" -> read JSON file and extract `key` (default: "apiKey")
    - "/path/to/xx.env"  -> read KEY=VALUE file and extract `key`

    Security: When `strict_file=True` (default), a missing or unreadable file raises
    ConfigError rather than returning the file path itself as a literal secret.
    """
    if not ref:
        return ""
    ref = str(ref).strip()
    if ref.startswith("env:"):
        return os.environ.get(ref[4:], "").strip()

    p = Path(ref)
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p

    if p.exists() and p.is_file():
        if p.suffix.lower() == ".json":
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception as exc:
                if strict_file:
                    raise ConfigError(f"Failed to parse JSON secret file: {p}") from exc
                return ""
            return str(data.get(key or "apiKey") or "").strip()
        try:
            envd = _read_env_file(p)
        except OSError as exc:
            if strict_file:
                raise ConfigError(f"Failed to read env secret file: {p}") from exc
            return ""
        return str(envd.get(key or "", "") or "").strip()

    if strict_file:
        raise ConfigError(f"Secret file not found: {p}")
    return ""


def load_config(path: Optional[Path] = None) -> Dict[str, Any]:
    p = resolve_config_path(path)
    if not p.exists():
        raise ConfigError(f"Missing configuration file: {p}")
    cfg = load_yaml_strict(p.read_text(encoding="utf-8"))

    for name, prov in (cfg.get("providers") or {}).items():
        prov = prov or {}
        secret = ""
        key_env = str(prov.get("api_key_env") or "").strip()
        if key_env and os.environ.get(key_env):
            secret = os.environ.get(key_env, "").strip()
        if not secret and prov.get("api_key_file"):
            secret = resolve_secret(
                str(prov["api_key_file"]),
                str(prov.get("api_key_file_key") or "apiKey"),
                base_dir=p.parent,
                strict_file=True,
            )
        if not secret and prov.get("api_key"):
            secret = str(prov["api_key"]).strip()
        prov["_secret"] = secret  # memory-only; never persisted or logged
        prov["name"] = name
        cfg["providers"][name] = prov
    return cfg
