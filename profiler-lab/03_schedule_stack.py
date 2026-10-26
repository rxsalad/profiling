"""实验 3: schedule 按步抓取 + with_stack 看 Python 栈。

两个主题:
  1. schedule(wait/warmup/active/repeat): 只抓"稳定运行中的某几步",
     跳过头几步的一次性开销(lazy init / autotune)—— 生产环境
     "抓 N 个 step 再落盘"的标准姿势(文档 4.3)
  2. with_stack: 记录 Python 调用栈,可用性因构建而异 ——
     本实验末尾有检测逻辑,两种失效方式的实测见文档实验 3

配套文档 pytorch-profiling.md 实验 3。
"""
import torch
from torch.profiler import profile, ProfilerActivity, schedule

model = torch.nn.Sequential(
    torch.nn.Linear(512, 1024),
    torch.nn.ReLU(),
    torch.nn.Linear(1024, 512),
)

x = torch.randn(64, 512)

# with_stack=True 让 profiler 记录 Python 调用栈:
#   - 在 trace 里体现为 python_function 事件(Perfetto 里可折叠的 Python 栈)
#   - 配合 export_stacks() 可按"源码调用路径"聚合耗时
# 注意: 两者的可用性都取决于构建。验证 Python tracer 是否工作,看 trace 里
# 有没有 cat=python_function 的事件;export_stacks 还额外依赖算子事件上的
# "Call stack" 参数,缺了它落盘就是空的(见文档实验 3 的实测)。
#
# schedule 状态机的含义:
#   wait=1    第 1 轮完全不抓(profiler 初始化的一次性成本走完)
#   warmup=1  第 2 轮开启记录但丢弃(头几步的数据不代表稳态)
#   active=3  第 3-5 轮正式记录
#   repeat=1  整个循环只跑一轮;active 结束时触发 on_trace_ready
with profile(
    activities=[ProfilerActivity.CPU],
    schedule=schedule(wait=1, warmup=1, active=3, repeat=1),
    # on_trace_ready: active 窗口结束时的回调,这里用来落盘 trace。
    # p.step_num 是"已经走过的步数"(含 wait/warmup),落盘文件名带它,
    # 一份文件 = 一个完整的 active 窗口。
    on_trace_ready=lambda p: p.export_chrome_trace(
        f"trace-03-step{p.step_num}.json"),
    with_stack=True,
) as prof:
    # 跑 5 轮: wait 跳过第 1 轮, warmup 第 2 轮, 第 3-5 轮被记录。
    # 每轮循环要手动调 prof.step() 告诉 schedule "一轮结束了" —— 忘了调
    # 的话状态机不走,什么都抓不到(常见坑)。
    # (推理框架里这个调用点就插在 engine 的 step 循环里)
    for _ in range(5):
        model(x)
        prof.step()

# export_stacks: 按 Python 调用栈聚合,能定位到源码行。
import os
prof.export_stacks("stacks-03.txt", "self_cpu_time_total")
if os.path.getsize("stacks-03.txt") == 0:
    print("注意: stacks-03.txt 为空 —— export_stacks 依赖算子事件上的"
          "'Call stack' 参数,该参数是否生成因构建而异。")
    print("      此时 Python 栈未必丢了: 打开 trace 文件搜 python_function,")
    print("      有则说明 Python tracer 工作正常,Perfetto 里能看到完整调用栈,")
    print("      只是按栈聚合落盘这一步不可用。")

# 落盘结果: 应只有一份 trace-03-step5.json(5 = 1 wait + 1 warmup + 3 active),
# 里面只有第 3-5 轮的事件 —— 头两轮被 schedule 过滤掉了。
print("========== 实验 3: schedule 按步抓取(对照文档 §4.3) ==========")
print("落盘的 trace 文件:")
import glob
for f in sorted(glob.glob("trace-03-step*.json")):
    print("  ", f)
print("栈聚合已写到 stacks-03.txt")
