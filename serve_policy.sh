#!/bin/bash
# serve_policy.sh — 启动 FastWAM 推理 policy server（websocket，协议对齐 OpenPI）
#
# 用法:
#   bash serve_policy.sh                              # 交互选择任务/run/权重 step/端口/显卡
#   bash serve_policy.sh <ckpt.pt|run_dir> [port] [serve_policy.py 额外参数]
#
# 示例:
#   bash serve_policy.sh runs/insert_chip_into_baseboard/2026-12-24_15-40-19
#   CUDA_VISIBLE_DEVICES=1 bash serve_policy.sh runs/.../checkpoints/weights/step_002500.pt 50052
#
# 客户端连接: robot/rtc_client.py --policy-host <本机IP> --policy-port <port>
# 或: bash run_episode.sh <任务名>

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"
PYTHON="${FASTWAM_PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
    if [[ -x /media/miniconda/envs/fastwam/bin/python ]]; then
        PYTHON=/media/miniconda/envs/fastwam/bin/python
    else
        PYTHON=python
    fi
fi

resolve_run_dir() {
    local path="$1"
    if [[ -f "$path" && "$path" == *.pt ]]; then
        # .../runs/<task>/<run_id>/checkpoints/weights/step_xxx.pt
        local weights_dir
        weights_dir="$(cd "$(dirname "$path")" && pwd)"
        if [[ "$(basename "$weights_dir")" == "weights" ]]; then
            echo "$(cd "$weights_dir/../.." && pwd)"
            return 0
        fi
        echo "$(cd "$(dirname "$path")" && pwd)"
        return 0
    fi
    if [[ -d "$path" ]]; then
        echo "$(cd "$path" && pwd)"
        return 0
    fi
    return 1
}

list_ckpts() {
    local weights_dir="$1/checkpoints/weights"
    if [[ ! -d "$weights_dir" ]]; then
        return 1
    fi
    find "$weights_dir" -maxdepth 1 -name 'step_*.pt' | sort -V
}

latest_ckpt() {
    list_ckpts "$1" | tail -n1
}

# ---------- 解析 checkpoint/端口/显卡：命令行指定或交互选择 ----------
if [[ $# -ge 1 ]]; then
    INPUT_PATH="${1%/}"; shift
    PORT="${1:-50051}"; [[ $# -gt 0 ]] && shift || true
else
    TASKS=(); CKPT_LINES=()
    while IFS= read -r d; do
        task="$(basename "$(dirname "$d")")"
        CKPT_LINES+=("$task|$d")
        seen=0
        for t in "${TASKS[@]}"; do [[ "$t" == "$task" ]] && seen=1 && break; done
        [[ $seen -eq 0 ]] && TASKS+=("$task")
    done < <(find runs -mindepth 2 -maxdepth 2 -type d | sort -V)
    if [[ ${#TASKS[@]} -eq 0 ]]; then
        echo "runs/ 下没有找到任何训练输出" >&2
        exit 1
    fi

    echo "请选择任务:"
    for i in "${!TASKS[@]}"; do printf "  %d) %s\n" "$((i + 1))" "${TASKS[$i]}"; done
    while true; do
        read -rp "输入编号或任务名: " choice || { echo; exit 1; }
        if [[ "$choice" =~ ^[0-9]+$ ]] && (( choice >= 1 && choice <= ${#TASKS[@]} )); then
            TASK_NAME="${TASKS[$((choice - 1))]}"
            break
        fi
        for t in "${TASKS[@]}"; do
            [[ "$t" == "$choice" ]] && TASK_NAME="$choice" && break 2
        done
        echo "无效输入: '$choice'，请重新输入" >&2
    done

    CKPTS=()
    for line in "${CKPT_LINES[@]}"; do
        [[ "${line%%|*}" == "$TASK_NAME" ]] && CKPTS+=("${line#*|}")
    done
    echo "任务 '$TASK_NAME' 的可用 run:"
    for i in "${!CKPTS[@]}"; do printf "  %d) %s\n" "$((i + 1))" "${CKPTS[$i]#runs/}"; done
    while true; do
        read -rp "选择 run（编号）: " choice || { echo; exit 1; }
        if [[ "$choice" =~ ^[0-9]+$ ]] && (( choice >= 1 && choice <= ${#CKPTS[@]} )); then
            INPUT_PATH="${CKPTS[$((choice - 1))]}"
            mapfile -t WEIGHTS < <(list_ckpts "$INPUT_PATH")
            [[ ${#WEIGHTS[@]} -gt 0 ]] && break
            echo "该 run 还没有保存权重，请选择其他 run" >&2
            continue
        fi
        echo "无效输入: '$choice'，请重新输入" >&2
    done

    echo "可用权重:"
    for i in "${!WEIGHTS[@]}"; do
        printf "  %d) %s  (%s)\n" "$((i + 1))" "$(basename "${WEIGHTS[$i]}" .pt)" "$(date -r "${WEIGHTS[$i]}" '+%m-%d %H:%M')"
    done
    while true; do
        read -rp "选择权重（编号或 step 数，如 30000；回车默认最新）: " choice || { echo; exit 1; }
        if [[ -z "$choice" ]]; then
            INPUT_PATH="${WEIGHTS[$((${#WEIGHTS[@]} - 1))]}"
            break
        fi
        if [[ "$choice" =~ ^[0-9]+$ ]]; then
            choice=$((10#$choice))
            if (( choice >= 1 && choice <= ${#WEIGHTS[@]} )); then
                INPUT_PATH="${WEIGHTS[$((choice - 1))]}"
                break
            fi
            for w in "${WEIGHTS[@]}"; do
                step="$(basename "$w" .pt)"; step="${step#step_}"
                if [[ "$step" =~ ^[0-9]+$ ]] && (( 10#$step == choice )); then
                    INPUT_PATH="$w"
                    break 2
                fi
            done
        fi
        echo "无效输入: '$choice'，请重新输入" >&2
    done

    read -rp "监听端口（回车默认 50051）: " PORT || { echo; exit 1; }
    PORT="${PORT:-50051}"

    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/  /' || true
    fi
    read -rp "用哪张卡（GPU id，回车默认 ${GPU_ID}）: " gpu_choice || { echo; exit 1; }
    GPU_ID="${gpu_choice:-$GPU_ID}"
fi

if ! RUN_DIR="$(resolve_run_dir "$INPUT_PATH")"; then
    echo "checkpoint 路径无效: $INPUT_PATH" >&2
    exit 1
fi

if [[ -f "$INPUT_PATH" && "$INPUT_PATH" == *.pt ]]; then
    CKPT_PATH="$(cd "$(dirname "$INPUT_PATH")" && pwd)/$(basename "$INPUT_PATH")"
else
    CKPT_PATH="$(latest_ckpt "$RUN_DIR" || true)"
fi
STATS_PATH="$RUN_DIR/dataset_stats.json"
RUN_CONFIG="$RUN_DIR/config.yaml"
TIENYI_TASK="$(basename "$(dirname "$RUN_DIR")")"
if [[ "$TIENYI_TASK" == "runs" || "$TIENYI_TASK" == "." ]]; then
    TIENYI_TASK="$(basename "$RUN_DIR")"
fi

if [[ -z "${CKPT_PATH}" || ! -f "$CKPT_PATH" ]]; then
    echo "找不到 .pt 权重。请确认训练已保存 checkpoints/weights/step_*.pt: $RUN_DIR" >&2
    exit 1
fi
if [[ ! -f "$STATS_PATH" ]]; then
    echo "找不到 dataset_stats.json: $STATS_PATH" >&2
    exit 1
fi
if [[ ! -f "$RUN_CONFIG" ]]; then
    echo "找不到训练配置 config.yaml: $RUN_CONFIG" >&2
    exit 1
fi
NUM_FRAMES="$("$PYTHON" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["data"]["train"]["num_frames"])' "$RUN_CONFIG")"
if ! [[ "$PORT" =~ ^[0-9]+$ ]] || (( PORT < 1024 || PORT > 65535 )); then
    echo "端口无效: $PORT"
    exit 1
fi

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONUNBUFFERED=1
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-$REPO_ROOT/checkpoints}"

LOG_DIR="${REPO_ROOT}/log"
mkdir -p "$LOG_DIR"
EXP_NAME="$(basename "$RUN_DIR")"
CKPT_STEP="$(basename "$CKPT_PATH" .pt)"
LOG_FILE="${LOG_DIR}/serve_policy_${TIENYI_TASK}_${EXP_NAME}_${CKPT_STEP}_p${PORT}_$(date +%Y%m%d_%H%M%S).log"

PY_PID=""
pid_alive() {
    [[ -d "/proc/$1" ]] && [[ "$(awk '{print $3}' "/proc/$1/stat" 2>/dev/null)" != "Z" ]]
}
cleanup() {
    if [[ -z "$PY_PID" ]]; then
        exit 130
    fi
    echo ""
    echo "收到停止信号，正在关闭 policy server (pid $PY_PID)..."
    kill -TERM "$PY_PID" 2>/dev/null || true
    for _ in $(seq 6); do
        pid_alive "$PY_PID" || return 0
        sleep 0.5
    done
    echo "policy server 未响应 SIGTERM，强制结束..."
    kill -KILL "$PY_PID" 2>/dev/null || true
}
trap cleanup INT TERM

{
    echo "==> checkpoint : $CKPT_PATH"
    echo "==> stats      : $STATS_PATH"
    echo "==> run config : $RUN_CONFIG"
    echo "==> num_frames : $NUM_FRAMES（每次输出 $((NUM_FRAMES - 1)) 步动作）"
    echo "==> tienyi_task: $TIENYI_TASK"
    echo "==> listen     : 0.0.0.0:$PORT (GPU $GPU_ID)"
    echo "==> log        : $LOG_FILE"
    echo "==> 客户端     : bash run_episode.sh $TIENYI_TASK"
} 2>&1 | tee "$LOG_FILE"

"$PYTHON" scripts/serve_policy.py \
    --ckpt "$CKPT_PATH" \
    --dataset-stats "$STATS_PATH" \
    --run-config "$RUN_CONFIG" \
    --port "$PORT" \
    "$@" > >(tee -a "$LOG_FILE") 2>&1 &
PY_PID=$!
wait "$PY_PID"
trap - INT TERM
