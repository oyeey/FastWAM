#!/bin/bash
# 真机回合启动脚本：激活 conda 环境后，选择/指定任务启动 robot/run_episode.py
#
# 用法:
#   bash run_episode.sh                              # 交互选择任务 + 机型 + 是否启用 teleop
#   bash run_episode.sh <任务名>                      # 直接启动该任务（机型、teleop 取配置默认）
#   bash run_episode.sh <任务名> --robot-model tienyi2.5 --teleop   # 指定机型并启用同构臂
#   bash run_episode.sh <任务名> --max-episodes 3     # 额外参数透传给 run_episode.py
#
# 机型（默认取 robot/config.yaml 的 common.robot.robot_model）:
#   tienyi2.0 -> robot/tienyi_robot.py（xrocs）；teleop: 主臂 A 键接管/交还
#   tienyi2.5 -> robot/tienyi25_robot.py（zmq_bridge）；teleop: h 上电对齐，A 键接管/交还
#
# 任务列表取自 robot/config.yaml 的 tasks（含 config.yaml.local 合并结果）。

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

# ---------- 激活 conda 环境（真机优先 rl；本机 mock 可回退 fastwam） ----------
CONDA_SH=""
if command -v conda >/dev/null 2>&1; then
    CONDA_SH="$(conda info --base)/etc/profile.d/conda.sh"
else
    for p in "$HOME/miniconda3" "$HOME/anaconda3" /opt/conda /opt/miniconda3 /media/miniconda; do
        if [[ -f "$p/etc/profile.d/conda.sh" ]]; then
            CONDA_SH="$p/etc/profile.d/conda.sh"
            break
        fi
    done
fi
if [[ -n "$CONDA_SH" && -f "$CONDA_SH" ]]; then
    source "$CONDA_SH"
    if conda activate rl >/dev/null 2>&1; then
        :
    elif conda activate fastwam >/dev/null 2>&1; then
        echo "[warn] 未找到 conda 环境 'rl'，已回退到 fastwam（仅适合 mock/本机验证）" >&2
    else
        echo "[error] 无法激活 conda 环境 'rl' 或 'fastwam'。" >&2
        exit 1
    fi
else
    echo "[warn] 未找到 conda，跳过环境激活" >&2
fi

PYTHON=python
# 机器人与推理 server 均为内网直连，避免 websocket 走代理
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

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

TELEOP_DEFAULT=$($PYTHON -c "
import sys; sys.path.insert(0, 'robot')
import config_loader
print('1' if (config_loader.load_config().get('common') or {}).get('robot', {}).get('teleop') else '0')
")

ROBOT_MODELS=(tienyi2.0 tienyi2.5)
ROBOT_MODEL=$($PYTHON -c "
import sys; sys.path.insert(0, 'robot')
import config_loader
print((config_loader.load_config().get('common') or {}).get('robot', {}).get('robot_model') or 'tienyi2.0')
")

print_tasks() {
    local i
    for i in "${!TASKS[@]}"; do
        printf "  %d) %s\n" "$((i + 1))" "${TASKS[$i]}"
    done
}

# ---------- 取出 --robot-model，其余参数原样透传 ----------
MODEL_GIVEN=0
TELEOP_GIVEN=0
ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --robot-model)
            [[ $# -ge 2 ]] || { echo "[error] --robot-model 缺少取值（${ROBOT_MODELS[*]}）" >&2; exit 1; }
            ROBOT_MODEL="$2"; MODEL_GIVEN=1; shift 2 ;;
        --robot-model=*)
            ROBOT_MODEL="${1#*=}"; MODEL_GIVEN=1; shift ;;
        --teleop|--no-teleop)
            TELEOP_GIVEN=1; ARGS+=("$1"); shift ;;
        *)
            ARGS+=("$1"); shift ;;
    esac
done
set -- ${ARGS[@]+"${ARGS[@]}"}

if [[ " ${ROBOT_MODELS[*]} " != *" $ROBOT_MODEL "* ]]; then
    echo "[error] 未知机型 '$ROBOT_MODEL'，可选: ${ROBOT_MODELS[*]}" >&2
    exit 1
fi

TELEOP_FLAG=""
if [[ $# -ge 1 && "$1" != -* ]]; then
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

    if [[ $MODEL_GIVEN -eq 0 ]]; then
        echo "请选择机型:"
        echo "  1) tienyi2.0  (tienyi_robot)"
        echo "  2) tienyi2.5  (tienyi25_robot)"
        while true; do
            read -rp "输入编号或机型 [默认 ${ROBOT_MODEL}]: " model_choice || { echo; exit 1; }
            case "$model_choice" in
                "") break ;;
                1|tienyi2.0) ROBOT_MODEL="tienyi2.0"; break ;;
                2|tienyi2.5) ROBOT_MODEL="tienyi2.5"; break ;;
                *) echo "无效输入: '$model_choice'，请重新输入" >&2 ;;
            esac
        done
    fi

    if [[ $TELEOP_GIVEN -eq 1 ]]; then
        :   # 命令行已指定，随其余参数透传
    elif [[ "$TELEOP_DEFAULT" == "1" ]]; then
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

CMD=("$PYTHON" robot/run_episode.py --task-name "$TASK_NAME" --robot-model "$ROBOT_MODEL"
     ${TELEOP_FLAG:+"$TELEOP_FLAG"} "$@")
echo "启动任务: ${TASK_NAME} | 机型: ${ROBOT_MODEL}${TELEOP_FLAG:+ | ${TELEOP_FLAG#--}}"
echo "+ ${CMD[*]}"
exec "${CMD[@]}"
