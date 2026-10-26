"""实验 1: 基础 —— 谁最热。

torch.profiler 的最小用法,两个产物:
  1. key_averages() 聚合表: 按算子名合并所有事件,回答"总共谁最热"
  2. Chrome Trace: 时间轴视图,回答"谁先谁后、怎么嵌套"

本脚本本地 CPU 就能跑(GPU 版见实验 4/5)。
配套文档 pytorch-profiling.md 实验 1(实测输出都写进了文档)。
"""
import torch
from torch.profiler import profile, ProfilerActivity

# 两层 MLP: 结构简单到可以从事件数反推 —— 每次 forward 应产生
# 2 个 aten::linear(壳)、2 个 aten::addmm(真正做矩阵乘)、1 个 aten::relu。
# 下面表格的 "# of Calls" 列可以验证: linear=20 ↔ 10 次 × 2 层。
model = torch.nn.Sequential(
    torch.nn.Linear(512, 1024),
    torch.nn.ReLU(),
    torch.nn.Linear(1024, 512),
)
x = torch.randn(64, 512)

# activities 决定记哪一侧:
#   ProfilerActivity.CPU  → CPU 算子事件(cpu_op),任何环境都能用
#   ProfilerActivity.CUDA → GPU 事件(kernel/memcpy),有 GPU 才写
# 两个都写才算"完整画像";漏写 CUDA 是常见坑(文档常见坑第 2 条)。
with profile(activities=[ProfilerActivity.CPU]) as prof:
    for _ in range(10):        # 跑 10 次: 单次的偶发抖动会被平均掉
        model(x)

print("========== 实验 1: 基础——谁最热(对照文档 §1.3) ==========")
# 产物一: 聚合表。每一行 = 同名事件的合计(一条 vs 一类,文档 2.3):
#   Self CPU   = 自身耗时,不含子算子 → 先看这列,找真正干活的算子
#   CPU total  = 含全部子算子       → 看某一族合计占比(高 total/低 self = 壳)
#   # of Calls = 事件条数           → 用来对结构,不看快慢也有信息量
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=15))

# 产物二: Chrome Trace(普通 JSON,可直接用 Python 读)。
# 拖到 ui.perfetto.dev 打开: 每个小方块 = 一条事件;
# 嵌套关系 = aten::linear 区间里包着 addmm/t/copy_ 的区间。
# 推理框架内置 profiler 落盘的就是同一种格式。
prof.export_chrome_trace("trace-01.json")
