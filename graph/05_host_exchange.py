"""实验 5(对照文档 §7): 图与 Host 的边界 —— 可以搬(异步), 不能等(同步)。

  异步拷贝(pinned + non_blocking) → 录成 memcpy 节点, 每次 replay 重新读
  同步操作(.item() 结果回 CPU)    → capture 直接拒绝

故意失败的 capture 在最后(它会把 torch 分配器状态留坏, 之后同进程的
任何新分配都可能报错 —— 独立运行时进程随即结束, 天然不受影响)。
"""
import torch

dev = "cuda"
# pinned host buffer: 作为图的"输入口", 地址固定(pageable 内存的"异步"
# 拷贝会内部偷偷同步, 录不进去)
host_buf = torch.zeros(4).pin_memory()

# 预热
for _ in range(3):
    t = host_buf.to(dev, non_blocking=True)
    y = (t * 2).sum()
torch.cuda.synchronize()

# capture: 图内含 异步H2D拷贝 + kernel 链
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    t = host_buf.to(dev, non_blocking=True)   # 异步 H2D: 录成 memcpy 节点
    y = (t * 2).sum()                          # kernel 链


def run(x):
    """CPU 只写这块固定地址, 图自己把数据搬上去。"""
    host_buf.copy_(torch.tensor(x))
    g.replay()
    torch.cuda.synchronize()
    return y.item()                    # 结果在图外读


r1 = run([1., 2, 3, 4])
r2 = run([10., 20, 30, 40])
print("========== 5. 图与 Host 的数据交换(对照文档 §7) ==========")
print(f"输入 [1,2,3,4]*2 求和    = {r1}")
print(f"输入 [10,20,30,40]*2 求和 = {r2}  ← memcpy 节点每次 replay 重新读 host buffer")

# 反例: 同步操作(结果回 CPU)进 capture —— 会被拒绝
try:
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        t = host_buf.to(dev, non_blocking=True)
        v = (t * 2).sum().item()     # 同步: 结果要回 CPU, CPU 必须原地等
    print("capture 竟然成功?!")
except Exception as e:
    print(f"capture 中放 .item() 被拒绝: {type(e).__name__} ({str(e)[:60]}...)")
print("→ 图内可以有异步拷贝节点(H2D/D2H); 不能有与 CPU 的同步操作")
