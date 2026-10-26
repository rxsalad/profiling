#!/bin/bash
# 启动(重启)带 torch profiler 的 vLLM server.
# 用法: [GPU=0] [PORT=8000] ./00_serve.sh <tag> '<profiler-config 追加的 JSON 字段, 如 "torch_profiler_with_stack":false>' [vllm 额外参数...]
# trace 输出到 /vllm-workspace/vp/traces/<tag>, 日志 /vllm-workspace/vp/serve-<tag>.log
# 只会先停掉"同一个端口"上的旧 server(默认 8000);同一容器里别人在其他端口/GPU 上跑的 server 不受影响.
GPU=${GPU:-0}; PORT=${PORT:-8000}
TAG=$1; EXTRA=$2; shift 2
pkill -f "vllm serve .*--port $PORT( |\$)" ; sleep 5
mkdir -p /vllm-workspace/vp/traces/$TAG
CFG="{\"profiler\":\"torch\",\"torch_profiler_dir\":\"/vllm-workspace/vp/traces/$TAG\"${EXTRA:+,$EXTRA}}"
CUDA_VISIBLE_DEVICES=$GPU nohup setsid vllm serve Qwen/Qwen3-8B --port $PORT --max-model-len 8192 \
  --profiler-config "$CFG" "$@" > /vllm-workspace/vp/serve-$TAG.log 2>&1 < /dev/null &
until curl -sf localhost:$PORT/health >/dev/null; do sleep 3; done
echo "server ready: $TAG  gpu=$GPU port=$PORT  cfg=$CFG  args=$*"
