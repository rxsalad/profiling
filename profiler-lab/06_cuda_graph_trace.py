"""实验 7: profiling CUDA Graph 时, 两侧的粒度 —— CPU 塌缩, GPU 仍是 kernel 级。

配套 pytorch-profiling.md 4.5 节。两个对照:
  1. capture 期间 profile: cpu_op 都在(录制时 CPU 代码真实执行),
     但 GPU 侧没有 kernel(不真正执行)
  2. replay 期间 profile: 只剩一次 cudaGraphLaunch, cpu_op 为 0,
     但 kernel 逐个可见 —— 丢失的不是 kernel, 是"归属"(External id 配对)
"""
import json
import os
import tempfile

import torch
from torch.profiler import profile, ProfilerActivity

dev = "cuda"
model = torch.nn.Sequential(
    torch.nn.Linear(512, 512), torch.nn.ReLU(),
    torch.nn.Linear(512, 512),
).to(dev)
x = torch.randn(64, 512, device=dev)


def stats(p):
    f = tempfile.mktemp(suffix=".json")
    p.export_chrome_trace(f)
    d = json.load(open(f))
    os.unlink(f)
    X = [e for e in d["traceEvents"] if e.get("ph") == "X"]
    return ([e for e in X if e.get("cat") == "cpu_op"],
            [e for e in X if e.get("cat") == "kernel"],
            [e for e in X if e.get("name") == "cudaGraphLaunch"])


# 预热
for _ in range(5):
    model(x)
torch.cuda.synchronize()
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3):
        model(x)
torch.cuda.current_stream().wait_stream(s)

# ---------- 1. capture 期间 profile ----------
# 预期: CPU 算子事件都在(录制时 CPU 代码真实执行,只是发射被记录);
# 模型的 kernel 不执行(GPU 侧只剩 capture 机制自己的小 kernel)。
g = torch.cuda.CUDAGraph()
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p1:
    with torch.cuda.graph(g):
        model(x)
    torch.cuda.synchronize()

cpu_ops, kernels, gl = stats(p1)
print("========== 1. capture 期间 profile(对照 pytorch-profiling §4.5) ==========")
print(f"cpu_op={len(cpu_ops)}, kernel={len(kernels)}, cudaGraphLaunch={len(gl)}")
print("→ CPU 代码真实执行(算子事件都在); 模型的 kernel 不真正执行")
print(f"  (出现的 {len(kernels)} 个小 kernel 来自 capture 机制自身, "
      f"模板参数与模型的 kernel 不同)")

# ---------- 2. replay 期间 profile ----------
# 预期: cpu_op 归零(只剩一次 cudaGraphLaunch), 但 kernel 逐个可见 ——
# GPU 侧仍是 kernel 粒度; 丢的是归属(kernel 没有 External id 可配对算子)。
g.replay()
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p2:
    g.replay()
    torch.cuda.synchronize()

cpu_ops, kernels, gl = stats(p2)
ka = kernels[0].get("args", {}) if kernels else {}
print("========== 2. replay 期间 profile(对照 pytorch-profiling §4.5) ==========")
print(f"cpu_op={len(cpu_ops)}, kernel={len(kernels)}, cudaGraphLaunch={len(gl)}")
print(f"kernel 细节完整: 名字={kernels[0]['name'][:40]}...")
print(f"kernel args 有 External id: {'External id' in ka}, "
      f"有 correlation: {'correlation' in ka}")
print("→ GPU 侧仍是 kernel 粒度(名字/时长/occupancy 都在);")
print("  丢的是归属: 没有 External id 配对算子, 只认得'这次图启动'")
