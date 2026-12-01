#!/usr/bin/env bash
set -euo pipefail

gpu_request=${1:-auto}
startup_seconds=${CAPX_A800_STARTUP_SECONDS:-1200}
image_limit=${3:-4}
max_model_len=${4:-${CAPX_A800_MAX_MODEL_LEN:-65536}}
if (( $# > 4 )) || [[ $gpu_request != auto && ! $gpu_request =~ ^[0-9]+$ ]] ||
    [[ $image_limit != 2 && $image_limit != 4 ]] ||
    [[ ! $startup_seconds =~ ^[1-9][0-9]*$ ]] || [[ ! $max_model_len =~ ^[1-9][0-9]*$ ]]; then
    printf 'Usage: bash start_a800.sh [auto|GPU] [A800_BASE] [2|4] [MAX_MODEL_LEN]\n' >&2
    exit 2
fi
base=$(cd -- "${2:-${CAPX_A800_BASE:-$HOME}}" && pwd -P)

export WORK_DIR=$base/pear_official_runtime
toolchain_env=$WORK_DIR/envs/server
model=$base/models/Qwen3.8-27B
runtime=$base/capx-runtime
server_env=$runtime/qwen27b-vllm029
if [[ ! -x $server_env/bin/python || ! -x $server_env/bin/vllm ]]; then
    printf 'Install the TRON2 Qwen vLLM 0.29 environment at %s first.\n' "$server_env" >&2
    exit 1
fi
"$server_env/bin/python" -I -B -c '
from importlib.metadata import version

installed = version("vllm").split("+", 1)[0]
if installed != "0.29.0":
    raise SystemExit(f"TRON2 Qwen requires vLLM 0.29.0, found {installed}.")
'
test -f "$model/model.safetensors.index.json"
mkdir -p "$runtime"

idle_gpu() {
    local memory total used compute
    memory=$(nvidia-smi -i "$1" --query-gpu=memory.total,memory.used --format=csv,noheader,nounits) || return 1
    IFS=, read -r total used <<< "$memory"
    compute=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader) || return 1
    [[ $total -ge 78000 && $used -lt 256 && -z $compute ]]
}

gpu=$gpu_request
if [[ $gpu == auto ]]; then
    gpu=
    indexes=$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits)
    while read -r candidate; do
        if idle_gpu "$candidate"; then gpu=$candidate; break; fi
    done <<< "$indexes"
fi
if [[ -z $gpu ]] || ! idle_gpu "$gpu"; then
    printf 'No requested idle GPU with at least 78,000 MiB available for Qwen3.8-27B.\n' >&2
    exit 1
fi

port=${CAPX_A800_PORT:-}
if [[ -z $port ]]; then
    port=$("$server_env/bin/python" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
fi
if [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
    printf 'CAPX_A800_PORT must be in 1–65535.\n' >&2
    exit 2
fi

cache=${CAPX_A800_CACHE_DIR:-$runtime/qwen27b-vllm029-cache}
mkdir -p -- "$cache"
test -w "$cache"

run_dir=$(mktemp -d "$runtime/qwen27b-mm-mtp.XXXXXXXX")
export LOCAL_DIR=$cache
export TMPDIR=$run_dir/tmp
export VLLM_RPC_BASE_PATH=/tmp
export XDG_CACHE_HOME=$LOCAL_DIR/xdg TORCH_HOME=$LOCAL_DIR/torch
export HF_HOME=$WORK_DIR/cache/hf PYTHONPYCACHEPREFIX=$LOCAL_DIR/pycache
mkdir -p "$TMPDIR"
compat=$("$server_env/bin/python" -c 'import json,os; print(json.load(open(os.environ["WORK_DIR"]+"/runtime.json"))["cuda_compat_dir"])')
export LD_LIBRARY_PATH="$compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_ENABLE_CUDA_COMPATIBILITY=1 VLLM_CUDA_COMPATIBILITY_PATH=$compat
source "$WORK_DIR/src/pear/scripts/gpu_process_variables.sh" "$toolchain_env" >&2
export PATH="$server_env/bin:$PATH" VIRTUAL_ENV="$server_env" PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
export CUDA_VISIBLE_DEVICES=$gpu CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_PLUGINS=
export CC=/usr/bin/clang-12 CXX=/usr/bin/clang++-12
export VLLM_USE_V2_MODEL_RUNNER=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_GDN_DECODE_KERNEL=cuda
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=backend:native,expandable_segments:False
unset PYTORCH_CUDA_ALLOC_CONF PEAR_DEPLOY_KERNELS PEAR_ROLLOUT_KERNELS CAPX_GDN_FUSED_MTP
export CAPX_QWEN27B_OWNER=$run_dir

listener=$(ss -H -ltn "sport = :$port")
if ! idle_gpu "$gpu" || [[ -n $listener ]]; then
    printf 'A800 GPU %s or port %s became occupied during setup.\n' "$gpu" "$port" >&2
    exit 1
fi

pid=
cleanup_failed_start() {
    local status=$?
    if [[ $status -ne 0 && -n $pid ]] && grep -zFxq "CAPX_QWEN27B_OWNER=$run_dir" "/proc/$pid/environ" 2>/dev/null; then
        kill -TERM "$pid" 2>/dev/null || true
        printf 'Stopped owned startup PID %s. See %s/server.log.\n' "$pid" "$run_dir" >&2
    fi
}
trap cleanup_failed_start EXIT
trap 'exit 143' TERM HUP
trap 'exit 130' INT

setsid nohup "$server_env/bin/python" "$server_env/bin/vllm" serve "$model" \
    --host 127.0.0.1 --port "$port" --served-model-name Qwen/Qwen3.8-27B \
    --dtype bfloat16 --tensor-parallel-size 1 --generation-config vllm \
    --reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking":false}' \
    --limit-mm-per-prompt "{\"image\":{\"count\":$image_limit,\"width\":640,\"height\":480},\"video\":0}" \
    --attention-backend FLASHINFER --compilation-config '{"cudagraph_mode":"PIECEWISE"}' \
    --speculative-config '{"method":"mtp","num_speculative_tokens":5}' \
    --gpu-memory-utilization 0.83 --max-model-len "$max_model_len" \
    --max-num-seqs 1 --max-num-batched-tokens 8192 \
    >"$run_dir/server.log" 2>&1 </dev/null &
pid=$!
printf '%s\n' "$pid" >"$run_dir/server.pid"
printf 'Waiting for A800 FlashInfer + MTP5 on GPU %s with a %s-token context. Log %s/server.log\n' \
    "$gpu" "$max_model_len" "$run_dir" >&2

deadline=$((SECONDS + startup_seconds))
while (( SECONDS < deadline )); do
    if ! kill -0 "$pid" 2>/dev/null || [[ $(ps -o stat= -p "$pid") == Z* ]]; then break; fi
    if [[ $(ss -H -ltnp "sport = :$port") == *"pid=$pid,"* ]] &&
        curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1 &&
        curl --noproxy '*' -fsS --max-time 3 "http://127.0.0.1:$port/v1/models" 2>/dev/null |
            "$server_env/bin/python" -c '
import json, sys
context = int(sys.argv[1])
models = json.load(sys.stdin)["data"]
sys.exit(not any(m["id"] == "Qwen/Qwen3.8-27B" and m.get("max_model_len") == context for m in models))
' "$max_model_len" 2>/dev/null; then
        if ! grep -Fq 'decode_backend=flashinfer-native' "$run_dir/server.log"; then
            printf 'A800 vLLM did not select native FlashInfer decoding. See %s/server.log\n' "$run_dir" >&2
            exit 1
        fi
        printf 'RUN_DIR=%s PID=%s PORT=%s GPU=%s\n' "$run_dir" "$pid" "$port" "$gpu"
        exit 0
    fi
    sleep 2
done
printf 'A800 vLLM did not become healthy within %s seconds.\n' "$startup_seconds" >&2
tail -n 24 "$run_dir/server.log" >&2
exit 1
