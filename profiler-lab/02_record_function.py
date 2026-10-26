"""实验 2: 阶段标注 —— 一步之内各占多少。

record_function("名字") 在 trace 里产生一个命名区间(cat=user_annotation),
机制和算子事件完全一样(dispatcher 里的 RecordFunction),只是名字由你起。
推理框架源码大量用它标注阶段(如 @record_function("Sampler"))——
读任何框架的 trace,第一步就是认出这类命名区间。

配套文档 pytorch-profiling.md 实验 2。
"""
import torch
from torch.profiler import profile, ProfilerActivity, record_function

model = torch.nn.Sequential(
    torch.nn.Linear(512, 1024),
    torch.nn.ReLU(),
    torch.nn.Linear(1024, 512),
)


def engine_step(batch):
    """模仿一个推理引擎的 step: 调度/计算/采样三个阶段分别打标。"""
    # 阶段 1: 模拟 scheduler / batch 组装 —— CPU 侧开销。
    # 在 GPU 部署里,这类"CPU 喂不上"的开销正是 GPU 空窗的元凶(见实验 4)。
    with record_function("Batch-Assembly"):
        batch = batch * 1.0001 + 0.001
    # 阶段 2: 前向计算
    with record_function("Forward"):
        out = model(batch)
    # 阶段 3: 模拟采样(argmax 在真实引擎里也常被单独标注)
    with record_function("Sampler"):
        out = out.argmax(dim=-1)
    return out


x = torch.randn(64, 512)

with profile(activities=[ProfilerActivity.CPU]) as prof:
    for _ in range(5):        # 5 个 step → 表格里每个区间行 # of Calls = 5
        engine_step(x)

print("========== 实验 2: 阶段标注(对照文档 §4.2) ==========")
# 聚合表里会多出三个自定义区间行,和算子行混在同一张表里:
#   - 区间的 CPU total 覆盖它下面包着的所有算子
#   - "这一步里调度/计算/采样各占多少"不用打开时间轴就能读
# 本地 CPU 上 Batch-Assembly 占大头(元素乘加慢);pod 上则是 Forward 大头
# —— 谁主导由环境决定,机制不变。两份实测都写在文档里。
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=12))

# 时间轴上: 三个区间按 step 重复出现、区间里嵌套着 aten 算子,
# Perfetto 里可折叠 —— 这就是读真实服务 trace 时的样子。
prof.export_chrome_trace("trace-02.json")
