"""实验 3(对照文档 §4): 两分支依赖图 —— 没有边的分支, GPU 并行调度。

capture 一张"两条分支各 4 个矩阵乘"的图: 两支互不依赖(没有边),
每支内部同一条 stream(链式边)。replay 时 GPU 硬件调度器沿边触发:
有边就等(每支内部串行), 没边就并行(两支时间重叠)。

顺带演示 record_function 标注区间在分析里的用法:
"空窗/重叠底下压着的 CPU 区间是谁"就是靠它读出来的。
"""
from collections import defaultdict

import torch
from torch.profiler import profile, ProfilerActivity

dev = "cuda"
a = torch.randn(2048, 2048, device=dev)
s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()

# 预热(两条流都要热)
s1.wait_stream(torch.cuda.current_stream())
s2.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s1):
    for _ in range(3):
        torch.mm(a, a)
with torch.cuda.stream(s2):
    for _ in range(3):
        torch.mm(a, a)
torch.cuda.current_stream().wait_stream(s1)
torch.cuda.current_stream().wait_stream(s2)

# capture: 两条互不依赖的分支, 每支 4 个 mm
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    # 依赖关系全靠 stream 顺序照抄: 同一条 stream = 链式边,
    # 跨 stream 等待 = 汇合边(见文档 §4)
    s1.wait_stream(torch.cuda.current_stream())
    s2.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s1):
        for _ in range(4):
            torch.mm(a, a)
    with torch.cuda.stream(s2):
        for _ in range(4):
            torch.mm(a, a)
    torch.cuda.current_stream().wait_stream(s1)
    torch.cuda.current_stream().wait_stream(s2)

for _ in range(3):
    g.replay()              # 先跑热
torch.cuda.synchronize()

# 抓 5 次 replay 的 trace, 分析两支 stream 上 kernel 的时间重叠
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()

import json
import os
import tempfile
f = tempfile.mktemp(suffix=".json")
p.export_chrome_trace(f)
d = json.load(open(f))
os.unlink(f)
kernels = [e for e in d["traceEvents"]
           if e.get("cat") == "kernel" and e.get("ph") == "X"]

bystream = defaultdict(list)
for e in kernels:
    bystream[e["tid"]].append(e)

print("========== 3. 两分支图 replay ×5(对照文档 §4) ==========")
print(f"共 {len(kernels)} 个 kernel, 分布在 {len(bystream)} 条 stream(tid)上:")
for tid, evs in sorted(bystream.items()):
    print(f"  tid={tid}: {len(evs)} 个 kernel")

tids = sorted(bystream)
if len(tids) == 2:
    A, B = bystream[tids[0]], bystream[tids[1]]
    # 时间重叠 = 两个 kernel 的区间相交 = GPU 在并行执行无依赖的两支
    pair = [(u, v) for u in A for v in B
            if u["ts"] < v["ts"] + v["dur"] and v["ts"] < u["ts"] + u["dur"]]
    print(f"两支 stream 上时间重叠的 kernel 对: {len(pair)}")
    if pair:
        u, v = pair[0]
        print(f"例: [{u['ts']:.0f} ~ {u['ts']+u['dur']:.0f}] 与 "
              f"[{v['ts']:.0f} ~ {v['ts']+v['dur']:.0f}] (us) 并行执行")
    print("→ DAG 里没有边的两支, GPU 硬件调度器并行触发; 每支内部有链式边, 串行")
