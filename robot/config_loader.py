"""分层加载 robot/config.yaml（+ 可选的 config.yaml.local 覆盖）。

deep-merge 语义：dict 递归合并，其余类型（含 list / null）整体替换。
config.yaml.local 用于机器相关的本地覆盖（server IP 等），不提交仓库。
"""

from __future__ import annotations

import copy
import pathlib

import yaml

ROBOT_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_CONFIG = ROBOT_DIR / "config.yaml"
LOCAL_CONFIG = ROBOT_DIR / "config.yaml.local"


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(config_path: str | pathlib.Path | None = None) -> dict:
    """加载默认配置并合并本地覆盖（若存在）。返回完整配置 dict。"""
    path = pathlib.Path(config_path) if config_path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    if LOCAL_CONFIG.exists():
        with open(LOCAL_CONFIG, encoding="utf-8") as f:
            local = yaml.safe_load(f) or {}
        config = _deep_merge(config, local)
    return config


def get_task_config(config: dict, task_name: str) -> dict:
    """返回某个任务的完整配置：{common: ..., 任务特有键平铺}。"""
    tasks = config.get("tasks") or {}
    if task_name not in tasks:
        raise KeyError(f"任务 {task_name!r} 不在配置中，可选: {sorted(tasks)}")
    task = copy.deepcopy(tasks[task_name])
    return {"task_name": task_name, "common": config.get("common") or {}, **task}
