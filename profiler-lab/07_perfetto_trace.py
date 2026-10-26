"""实验 7: 最小 trace —— 30 秒在 Perfetto 看懂(对照文档 §2.1)。

产物: trace-07.json,浏览器打开 https://ui.perfetto.dev 把文件拖进去。

故意做得极小: 3 个 step × 2 个 kernel, 没有任何干扰, 让你第一眼就能看清:
  1. CPU 轨道: step-1/2/3 三个命名区间(record_function), 包着算子小方块
  2. GPU 轨道: 每个 step 两个 kernel 方块(GEMM + relu)
  3. 异步: GPU 的 kernel 比 CPU 的算子"晚一拍" —— 发射完 CPU 就走了
  4. 标注镜像: GPU 轨道上也有 step-N 区间, 不用切回 CPU 轨道就能对上号
  5. 鼠标点任何方块: 下方 Details 面板显示这条事件的详情(名字/时长/args)
"""
import torch
from torch.profiler import profile, ProfilerActivity, record_function

assert torch.cuda.is_available(), "在 GPU pod 里跑(见文档第 5 章)"
dev = "cuda"

# 一个矩阵乘 + 一个 relu: 每 step 就 2 个 kernel, trace 干净
w = torch.randn(256, 256, device=dev)
x = torch.randn(64, 256, device=dev)

# 预热: 一次性税在镜头外(见文档 4.1)
for _ in range(3):
    y = torch.relu(x @ w)
torch.cuda.synchronize()

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for i in range(3):
        with record_function(f"step-{i+1}"):   # 命名区间, Perfetto 里可折叠
            y = x @ w           # kernel 1: GEMM
            y = torch.relu(y)  # kernel 2: relu
    torch.cuda.synchronize()    # 在飞的 kernel 跑完, 右边界干净

prof.export_chrome_trace("trace-07.json")

print("========== 实验 7: 最小 trace(对照文档 §2.1) ==========")
print("trace-07.json 已生成 —— 打开 https://ui.perfetto.dev,把文件拖进去。")
print("按 w/s 放大缩小,鼠标点方块看详情。看什么:")
print("  1. CPU 轨道: step-1/2/3 命名区间,包着 matmul/relu 算子方块")
print("  2. GPU 轨道: 每 step 两个 kernel 方块")
print("  3. 异步: GPU 方块整体比 CPU 算子晚一拍(发射完 CPU 就走了)")
print("  4. GPU 轨道上也有 step-N 镜像区间 —— 两轨对号")
print("  5. 点任意方块: 下方 Details 面板 = 这条事件的全部字段")
print("(完整观察指南: 三个泳道分组/三个现象/两个动手验证, 见文档 §2.1)")
