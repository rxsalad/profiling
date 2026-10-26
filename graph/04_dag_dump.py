"""实验 4(对照文档 §4): DAG 是真实的数据结构 —— dump 出来看。

capture 产出 host 侧 cudaGraph_t(拓扑), instantiate 转成 device 侧
cudaGraphExec_t(可执行形态, 驻留显存)。torch 默认 capture 完销毁 host 侧
拓扑, 想 dump/拿原始句柄要传 keep_graph=True。

本实验录一张三步图: b = a*2 → mm → sum, dump 出节点(预烤的发射记录:
kernel 函数名/句柄/launch 配置)和边(依赖链 mul → gemm → reduce)。
"""
import re

import torch

dev = "cuda"
a = torch.randn(256, 256, device=dev)

# 预热
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3):
        b = a * 2
        c = torch.mm(b, b)
        d = c.sum()
torch.cuda.current_stream().wait_stream(s)

# keep_graph=True: 保留 host 侧拓扑, 才能 dump/拿原始句柄(默认用完即弃)
g = torch.cuda.CUDAGraph(keep_graph=True)
with torch.cuda.graph(g):
    b = a * 2            # kernel 1: elementwise mul
    c = torch.mm(b, b)   # kernel 2: GEMM
    d = c.sum()          # kernel 3: reduce
g.replay()
torch.cuda.synchronize()

print("========== 4. DAG 是真实的数据结构(对照文档 §4) ==========")
print(f"host 侧   cudaGraph_t      = {g.raw_cuda_graph():#x}")
print(f"device 侧 cudaGraphExec_t  = {g.raw_cuda_graph_exec():#x}")
g.debug_dump("graph.dot")   # DAG 落成 DOT 文件(graphviz 可直接渲染)

print("dump 出的 graph.dot 内容(节点 = 预烤的发射记录, 边 = 依赖):")
for line in open("graph.dot"):
    line = line.strip()
    if " -> " in line:   # 边
        print(f"  边:   {line.split('\"')[1]} -> {line.split('\"')[3]}")
    elif "topoId" in line:   # 节点行(DOT 的 label 是多行的, kernel 名在 topoId 行)
        m = re.search(r"topoId: \d+\) \| ([^|]+)", line)
        if m:
            print(f"  节点: {m.group(1).strip()[:70]}")
print("→ 节点里存好了 kernel 函数名/句柄和 launch 配置, 依赖链 mul → gemm → reduce")
