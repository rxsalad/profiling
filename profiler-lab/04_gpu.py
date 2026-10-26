"""实验 4: GPU —— kernel、空闲 gap、同步点。(需要 GPU,在 pod 里跑)

三个观察目标,分别对应文档的三个机制点:
  1. 聚合表出现 CUDA 时间列 → 按 kernel 找最热(文档 2.3)
  2. GPU 流时间轴上的空闲 gap → CPU 卡住,GPU 无 kernel 可跑(文档 2.4)
  3. cudaDeviceSynchronize 事件 → .item() 的隐式同步,CPU 干等(文档 2.4)

配套文档 pytorch-profiling.md 实验 4(实测输出都写进了文档)。
"""
import time
import torch
from torch.profiler import profile, ProfilerActivity, record_function

assert torch.cuda.is_available(), "需要在 GPU pod 里跑"
dev = "cuda"

# 模型搬到 GPU: 从此每个 aten 算子事件只是"发射手续"(~µs 级),
# 真正的计算是 GPU 轨道上独立的 kernel 事件(文档 2.4 形态表)。
model = torch.nn.Sequential(
    torch.nn.Linear(2048, 2048),
    torch.nn.ReLU(),
    torch.nn.Linear(2048, 1024),
).to(dev)
x = torch.randn(512, 2048, device=dev)


def step(i):
    # 每 3 步插入 2ms 纯 CPU 停顿(不发起任何 kernel),模拟调度开销。
    # GPU 是异步的: kernel 发完 CPU 就继续走 → 这 2ms 里 GPU 流上没有任何
    # kernel 可跑 → trace 的 GPU 轨道上每 3 步出现一段 ~2ms 空窗,
    # 空窗正对着 CPU 轨道上的 CPU-Stall 区间(这就是 gap 分析的读法)。
    if i % 3 == 0:
        with record_function("CPU-Stall"):
            time.sleep(0.002)
    with record_function("Forward"):
        out = model(x)
        # .item() = 把 GPU 上的结果取回 CPU = 隐式同步:
        # 先 cudaDeviceSynchronize 排干队列、再 D2H 拷贝,CPU 全程停在原地。
        # trace 特征: aten::item 区间下面一个 cudaDeviceSynchronize 事件,
        # 对应 CPU 调用栈一段"什么都没干还在等"的空窗。
        loss = out.sum().item()
    return loss


# 预热 = 提前交掉"一次性税"(文档 4.1): 第一次调用要 ~180ms 量级 ——
# kernel 代码加载、cuBLAS handle、workspace 分配、autotune...不预热会
# 把稳态统计拉爆(均值的遮蔽性,文档 2.3)。
for i in range(5):
    step(i)
torch.cuda.synchronize()      # 确保预热全部落地,再开始抓

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for i in range(10):
        step(i)
    # 退出前同步: 否则在飞的 kernel 会截断在 trace 右边界(文档 4.1)
    torch.cuda.synchronize()

print("========== 实验 4: GPU——kernel、空闲 gap、同步点(对照文档 §1.2) ==========")
# 按 cuda_time_total 排序 → 最热的 kernel 在最上面。
# 读表时注意 aten::addmm 一行: Self CPU(µs 级)是发射手续,
# Self CUDA(ms 级)才是计算 —— 同一行两个数字,含义完全不同(文档 2.4)。
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
prof.export_chrome_trace("trace-04-gpu.json")
print("\ntrace 已写到 trace-04-gpu.json —— 拖到 ui.perfetto.dev:")
print("  * GPU(CUDA stream)行: 每隔 3 步一段约 2ms 的空窗 = CPU-Stall")
print("  * aten::item 附近: cudaDeviceSynchronize 事件 = 隐式同步")
