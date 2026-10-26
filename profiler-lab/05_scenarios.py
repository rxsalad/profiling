"""实验 5: 算子执行形态对照 —— cpu_op 事件的两副面孔。(需要 GPU)

同一个形状的矩阵乘 (512x2048 @ 2048x2048), 同一脚本里 CPU/GPU 各跑一遍,
直接对照(实测数字都写进了文档):

  CPU 张量: aten::mm 事件耗时 = 计算本身(CPU 真的在算, ~12.8ms/次)
  GPU 张量: aten::mm 事件耗时只是发射手续(CPU self ~19µs/次),
            计算是 GPU 轨道上 ~80µs 的 kernel

结论: 一次调用落在哪种执行场景(张量在哪个设备),决定了 cpu_op 事件
数字的含义 —— 读任何数字前先问"在算还是在喂"(文档 1.2 形态表)。
"""
import torch
from torch.profiler import profile, ProfilerActivity

a = torch.randn(512, 2048)
b = torch.randn(2048, 2048)

# ---------- 侧一: CPU 张量 ----------
# 预热: 第一次 mm 有 ~180ms 的一次性税(代码加载/handle/autotune,文档 4.1),
# 混进统计会把均值拉爆。
for _ in range(3):
    torch.mm(a, b)

with profile(activities=[ProfilerActivity.CPU]) as prof:   # CPU 张量, 无 CUDA 事件
    for _ in range(10):
        c = torch.mm(a, b)   # 纯 CPU 计算: 事件耗时 ≈ 12.8ms/次,就是计算本身
        t = c.t()            # 元数据操作: 只改 stride 记录,不算数,~µs 级

# CPU total 排序: 第一行应是 aten::mm,它的 Self CPU ≈ 全部耗时(没有 GPU 可依赖)
print("========== 实验 5: 执行形态对照(对照文档 §1.2) ==========")
print("========== CPU 张量 ==========")
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=5))

# ---------- 侧二: GPU 张量(同一个形状) ----------
assert torch.cuda.is_available(), "本实验设计在 GPU 环境运行"
ga, gb = a.cuda(), b.cuda()
for _ in range(3):            # 同样先预热
    torch.mm(ga, gb)
torch.cuda.synchronize()

# GPU 张量要两个 activity 都开: CPU 侧记发射手续, CUDA 侧记 kernel
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(10):
        gc = torch.mm(ga, gb)   # 异步发射: CPU 侧只剩 ~19µs 手续
        gt = gc.t()             # 元数据: 作用于 GPU 张量也不发射 kernel
    torch.cuda.synchronize()    # 退出前排空,右边界干净

# 按 cuda_time_total 排序 → 看计算到底花了多久:
# aten::mm 的 Self CUDA(~80µs/次)才是计算; cuLaunchKernelEx 单独成行
print("========== GPU 张量(同一个形状) ==========")
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=5))
