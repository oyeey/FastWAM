#!/bin/bash
# 真机回合启动脚本：激活 conda 环境后，选择/指定任务启动 robot/run_episode.py
# 机型见 robot/config.yaml 的 common.robot.robot_model（tienyi2.5 使用 tienyi25_robot.py）。
#
# 用法:
#   bash run_episode.sh                              # 交互选择任务 + 是否启用 teleop
#   bash run_episode.sh <任务名>                      # 直接启动该任务（teleop 取配置默认，可用 --teleop/--no-teleop 覆盖）
#   bash run_episode.sh <任务名> --max-episodes 3     # 额外参数透传给 run_episode.py
#
# 任务列表取自 robot/config.yaml 的 tasks（含 config.yaml.local 合并结果）。

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

# ---------- 激活 conda 环境（rl 环境仅机器人平台有） ----------
CONDA_SH=""
if command -v conda >/dev/null 2>&1; then
    CONDA_SH="$(conda info --base)/etc/profile.d/conda.sh"
else
    for p in "$HOME/miniconda3" "$HOME/anaconda3" /opt/conda /opt/miniconda3; do
        if [[ -f "$p/etc/profile.d/conda.sh" ]]; then
            CONDA_SH="$p/etc/profile.d/conda.sh"
            break
        fi
    done
fi
if [[ -n "$CONDA_SH" && -f "$CONDA_SH" ]]; then
    source "$CONDA_SH"
    if ! conda activate rl; then
        echo "[error] conda 环境 'rl' 不存在（仅机器人平台有）。请确认在机器人控制机上运行。" >&2
        exit 1
    fi
else
    echo "[warn] 未找到 conda，跳过 rl 环境激活（仅机器人平台需要）" >&2
fi

PYTHON=python   # 激活 rl 后即为该环境的 python
unset http_proxy
unset https_proxy

# ---------- 从 robot/config.yaml 读取任务列表 ----------
mapfile -t TASKS < <($PYTHON -c "
import sys; sys.path.insert(0, 'robot')
import config_loader
[print(t) for t in config_loader.load_config().get('tasks') or {}]
")
if [[ ${#TASKS[@]} -eq 0 ]]; then
    echo "robot/config.yaml 中没有配置任何任务" >&2
    exit 1
fi

# ---------- 读取 teleop 配置默认值（common.robot.teleop，含 config.yaml.local 合并结果） ----------
TELEOP_DEFAULT=$($PYTHON -c "
import sys; sys.path.insert(0, 'robot')
import config_loader
print('1' if (config_loader.load_config().get('common') or {}).get('robot', {}).get('teleop') else '0')
")

print_tasks() {
    local i
    for i in "${!TASKS[@]}"; do
        printf "  %d) %s\n" "$((i + 1))" "${TASKS[$i]}"
    done
}

# ---------- 解析任务：命令行指定或交互选择 ----------
if [[ $# -ge 1 ]]; then
    TASK_NAME="$1"; shift
    valid=0
    for t in "${TASKS[@]}"; do
        [[ "$t" == "$TASK_NAME" ]] && valid=1 && break
    done
    if [[ $valid -eq 0 ]]; then
        echo "任务 '$TASK_NAME' 不在 robot/config.yaml 中，可用任务:" >&2
        print_tasks >&2
        exit 1
    fi
else
    echo "请选择要启动的任务:"
    print_tasks
    while true; do
        read -rp "输入编号或任务名: " choice || { echo; exit 1; }
        if [[ "$choice" =~ ^[0-9]+$ ]] && (( choice >= 1 && choice <= ${#TASKS[@]} )); then
            TASK_NAME="${TASKS[$((choice - 1))]}"
            break
        fi
        for t in "${TASKS[@]}"; do
            if [[ "$t" == "$choice" ]]; then
                TASK_NAME="$choice"
                break 2
            fi
        done
        echo "无效输入: '$choice'，请重新输入" >&2
    done

    # ---------- 交互选择是否启用同构臂 teleop（回车取配置默认值） ----------
    if [[ "$TELEOP_DEFAULT" == "1" ]]; then
        read -rp "是否启用同构臂 teleop？[Y/n]: " teleop_choice || { echo; exit 1; }
        case "$teleop_choice" in
            [nN]*) TELEOP_FLAG="--no-teleop" ;;
            *) TELEOP_FLAG="--teleop" ;;
        esac
    else
        read -rp "是否启用同构臂 teleop？[y/N]: " teleop_choice || { echo; exit 1; }
        case "$teleop_choice" in
            [yY]*) TELEOP_FLAG="--teleop" ;;
            *) TELEOP_FLAG="--no-teleop" ;;
        esac
    fi
fi

echo "启动任务: ${TASK_NAME}${TELEOP_FLAG:+ | ${TELEOP_FLAG#--}}"
echo "+ $PYTHON robot/run_episode.py --task-name ${TASK_NAME} ${TELEOP_FLAG:+$TELEOP_FLAG }$*"
exec $PYTHON robot/run_episode.py --task-name "$TASK_NAME" ${TELEOP_FLAG:+"$TELEOP_FLAG"} "$@"
