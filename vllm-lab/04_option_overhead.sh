#!/bin/bash
# §6 profiler 选项开销 (注: 本版本 0.19.2rc1 没有 torch_profiler_activities 字段, 传入会校验失败): 每种配置重启 server, 抓同样的 1 个请求(1000 in / 64 out), 对比 trace 体积、stop 耗时、请求变慢程度
cd /vllm-workspace/vllm-lab
declare -A CFG=(
  [a_default]=''
  [b_nostack]='"torch_profiler_with_stack":false'
  [c_all]='"torch_profiler_record_shapes":true,"torch_profiler_with_memory":true,"torch_profiler_with_flops":true'
)
for k in a_default b_nostack c_all; do
  ./00_serve.sh opt_$k "${CFG[$k]}" > /dev/null
  echo "=== $k   cfg: ${CFG[$k]:-<defaults: stack=on>}"
  python3 01_profile_basic.py 1000 64 | grep -E "warmup|request|stop" | tail -3 | tr '\n' ' '; echo
  ls -l /vllm-workspace/vp/traces/opt_$k/rank0*.gz | awk '{printf "trace.gz = %.1f MB\n", $5/1e6}'
done
