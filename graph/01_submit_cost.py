"""实验 1(对照文档 §5): CPU 侧提交成本 —— 普通路径 O(N), graph replay O(1)。

普通路径: 每个 kernel 由 CPU 逐个发射, 提交耗时随 kernel 数线性增长。
graph replay: 一次调用递整张图, 提交耗时与图大小无关。

注意: 本脚本全程不用 torch.profiler —— 同一进程用过 profiler 之后,
CUPTI 的钩子会让后续 graph launch 带上每节点开销(实测 N=500 时从
~4µs 恶化到 ~227µs), 数字就不干净了。独立运行天然满足"干净进程"。
"""
import time

import torch

dev = "cuda"
a = torch.randn(64, 1024, device=dev)


def ops(x, n):          # n 个 elementwise kernel
    for _ in range(n):
        x = x * 1.0001 + 0.001
    return x


# 预热: lazy init / autotune 等一次性开销不能进 capture(见文档 §3)
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    ops(a, 10)
torch.cuda.current_stream().wait_stream(s)
torch.cuda.synchronize()

print("========== 1. CPU 侧提交成本 vs 图内 kernel 数(对照文档 §5) ==========")
print(f"{'kernel数':>8} {'普通路径CPU提交':>14} {'graph replay CPU提交':>18}")
for N in (10, 100, 500):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ops(a, N)
    for _ in range(3):
        g.replay()   # 首次 launch 可能含图上传到显存, 先跑热
    torch.cuda.synchronize()

    # 普通路径: CPU 逐个发射 N 个 kernel(只测提交, 不等 GPU 算完)
    t0 = time.perf_counter()
    for _ in range(50):
        ops(a, N)
    t_normal = (time.perf_counter() - t0) / 50
    # 排空队列再测 graph 提交: 否则普通路径压着的几万个未执行 kernel
    # 会让 graph launch 被反压, 测到的是排队时间, 不是提交成本
    torch.cuda.synchronize()

    # graph 路径: 一次调用递整张图
    t0 = time.perf_counter()
    for _ in range(50):
        g.replay()
    t_graph = (time.perf_counter() - t0) / 50
    torch.cuda.synchronize()

    print(f"{N:>8d} {t_normal*1e6:>11.0f} us {t_graph*1e6:>15.1f} us")

print("→ 普通路径随 kernel 数线性增长(每 kernel ~13us); "
      "replay 恒定(~3-5us), 与图大小无关")
