#!/bin/bash
# 并发扫描: 对每个并发度 C, 等 C 个请求进入稳态 decode 后抓 20 个 step, 解析并在 traces/<tag>/ 下存档 C<N>.pt.trace.json.gz.
# 用法: [GPU=1] [PORT=8001] ./05_sweep_concurrency.sh <tag> [C 列表, 默认 "1 16 64 128 256"]
#   所有 C 统一用 prompt 512 / 输出 512. 每行输出: C, step 类型, n, wall(ms), busy%, 空洞(µs), 各类 kernel 占比, 每步 GEMM/Attention/KV 写入耗时(ms)
cd /vllm-workspace/vllm-lab
TAG=${1:-qwen3-8b-sweep}; [ $# -gt 0 ] && shift; CS=${*:-1 16 64 128 256}
export VLLM_PORT=${PORT:-8000}
./00_serve.sh $TAG '"torch_profiler_with_stack":false,"max_iterations":20,"ignore_frontend":true' > /dev/null
DIR=/vllm-workspace/vp/traces/$TAG
for C in $CS; do
  python3 03_concurrent_decode.py $C 512 512 > /dev/null
  f=$(ls -t $DIR/rank0*.pt.trace.json.gz | head -1)
  cp "$f" $DIR/C$C.pt.trace.json.gz
  python3 02_analyze_trace.py "$f" --row | grep '^ROW' | sed "s/^ROW/C=$C/"
done
