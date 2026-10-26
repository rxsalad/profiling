"""实验 2(对照文档 §1): 普通路径 vs graph replay —— 手续消失, kernel 不变。

用 profiler 数事件(不是测耗时; 耗时要测就去干净进程, 见 01_submit_cost.py):
  普通路径: 10 次 forward → 190 个算子事件 + 80 次 launch + 80 个 kernel
  graph:    10 次 replay → 0 个算子事件 + 10 次图启动 + 80 个 kernel
kernel 数 80 = 80 —— GPU 的活没变、没合并, 消失的是 CPU 侧手续。
cpu_op = 0 的原因: replay 不执行算子调用(不走 Python/ATen 链, 直接
cudaGraphLaunch), profiler 的 dispatcher 钩子零触发 —— 手续不是被隐藏,
是不再发生(capture 时做过一次, 产出烤进了图节点)。详见 ../graph.md §1。
"""
import json
import os
import tempfile

import torch
from torch.profiler import profile, ProfilerActivity

dev = "cuda"


def trace_stats(p):
    """从 profile 里提取计数(导出成 trace 再数, trace 就是普通 JSON)。"""
    f = tempfile.mktemp(suffix=".json")
    p.export_chrome_trace(f)
    d = json.load(open(f))
    os.unlink(f)
    evs = [e for e in d["traceEvents"] if e.get("ph") == "X"]
    return {
        "cpu_op": sum(1 for e in evs if e.get("cat") == "cpu_op"),
        "launch": sum(1 for e in evs
                      if e.get("cat") in ("cuda_runtime", "cuda_driver")
                      and "Launch" in e.get("name", "")),
        "graph_launch": sum(1 for e in evs if e.get("name") == "cudaGraphLaunch"),
        "kernels": [e for e in evs if e.get("cat") == "kernel"],
    }


# 5 层 MLP: 每次 forward 8 个 kernel(3 GEMM + cuBLASLt epilogue + 2 relu 相关)
# 输入 64x512 的张量，输出 64x512 的张量
model = torch.nn.Sequential(
    torch.nn.Linear(512, 512), torch.nn.ReLU(),
    torch.nn.Linear(512, 512), torch.nn.ReLU(),
    torch.nn.Linear(512, 512),
).to(dev)
x = torch.randn(64, 512, device=dev)

# 预热①: 交一次性税 —— 让下面 p1 的测量窗口从稳态开始。
# 5 是保险值: 实测本模型第 2 次即稳态(239.7ms → 199µs → ~140µs 平坦),
# 判据与完整论证见 ../graph.md §3
for _ in range(5):
    model(x)
torch.cuda.synchronize() # 等待所有 CUDA 操作完成，因为很多操作是异步的

# ---------- 侧一: 普通路径(测量窗口: 10 次取平均, 不是预热) ----------
# 测量10次 forward 的事件，记录 CPU 和 CUDA 活动
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p1:
    for _ in range(10):
        model(x)
    torch.cuda.synchronize()

# ---------- 侧二: capture 后 replay ----------
# 预热②: 侧流预热 —— 硬要求是"预热必须在 capture 之前"(库的 lazy init
# 不能撞进录制, 不预热实测 capture 直接作废); "侧流"是保险: 多流/跨流
# 张量的 workload 里, 分配器跨流复用要在录制前完成 event 记账(录制期间
# 不能插 event)。单流简单模型当前流预热也能过, 详见 ../graph.md §3 深挖
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream()) # 侧流等待当前流此前提交的工作
with torch.cuda.stream(s):   # 侧流预热： 预先执行模型，准备好内存管理、计算库和执行环境，降低正式捕获时出问题的风险。
    for _ in range(3):
        model(x)
torch.cuda.current_stream().wait_stream(s) #当前流等待侧流此前提交的工作

# 先在侧流上预热，在当前线程捕获 Graph
# 在GPU创建数据结构，返回句柄
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):   # capture: 录下整段发射序列, 不真正执行
    model(x)

# 预热③: launch 预热 —— 首次 cudaGraphLaunch 可能含"图上传到显存",
# 先在测量窗口外跑掉。1 次就够, 2 是保险
for _ in range(2):
    g.replay()
torch.cuda.synchronize()

# 测量窗口: 10 次取平均(与侧一同一样本数, 才能对照)
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p2:
    for _ in range(10):
        g.replay()          # 一次调用, 整张图提交
    torch.cuda.synchronize()

a, b = trace_stats(p1), trace_stats(p2)
print("========== 2. 普通路径 vs graph replay: 各 10 次 forward(对照文档 §1) ==========")
print(f"{'':<12}{'cpu_op事件':>10}{'launch调用':>10}{'kernel数':>9}")
print(f"{'普通':<12}{a['cpu_op']:>10}{a['launch']:>10}{len(a['kernels']):>9}")
print(f"{'CUDA Graph':<12}{b['cpu_op']:>10}{b['launch']:>10}"
      f"{len(b['kernels']):>9}   (launch 全部是 cudaGraphLaunch={b['graph_launch']})")
print("→ kernel 数不变: GPU 的活没变、没合并; 变的是 CPU 侧手续全部消失")
