# CUDA Graph 入门:一次下单,整桌菜

背景:GPU 上每个 kernel 都要 CPU 走一遍"发射手续"(检查参数、选算法、
调 launch),一次几微秒。kernel 又小又碎时,手续占比很高——**GPU 大量时间
在等下一单**。CUDA Graph 就是治这个的:把 N 次发射折叠成 1 次。

配套实验在 `graph/` 目录,每个实验一个**独立脚本**,文中所有数字都是实测
(8 × B300 SXM6,torch 2.11.0+cu130,Python 3.12)。

环境准备(仓库根目录执行;已有 pod 可跳过第一步):

```bash
# 1. 部署实验 pod
kubectl apply -f n-server.yaml
kubectl scale statefulset server --replicas=1
kubectl wait --for=condition=Ready pod/server-0

# 2. 拷代码进 pod + 登录
kubectl exec server-0 -- mkdir -p /vllm-workspace/graph
tar -C graph -cf - . | kubectl exec -i server-0 -- tar -xf - -C /vllm-workspace/graph
kubectl exec -it server-0 -- bash
```

**怎么用这份文档(边读边跑)**:每节标题下的 `〔脚本名〕` 指向对应的实验,
实验输出的标题里印着文档章节号——双向可导航。读到哪节,就单独跑哪个脚本:

```bash
cd /vllm-workspace/graph
python3 01_submit_cost.py         # §5  CPU 提交成本 O(1)
python3 02_cpu_events.py          # §1  手续消失, kernel 不变
python3 03_branches_parallel.py   # §4  无依赖分支并行
python3 04_dag_dump.py           # §4  DAG 数据结构本体
python3 05_host_exchange.py       # §7  图与 Host 的边界
```

---

## 1. 解决什么问题:上菜慢,不是因为做饭慢

> 〔02_cpu_events.py〕本节的实测表就是它的输出

想象一个餐厅:后厨(GPU)做一道菜很快,但每道菜都要服务员(CPU)跑去后厨
下单——报菜名、交代忌口、确认灶台。一桌 8 道菜,服务员跑 8 趟,**后厨经常
做完一道闲着,等下一单**。

CUDA Graph 的做法:**把整桌菜写成一张菜单,一次性递进后厨**。之后后厨照单
自己做,服务员不用再一趟趟跑。

实测对照(5 层 MLP 跑 10 次 forward,实验 02):

| | CPU 侧手续 | 下单次数 | GPU 执行的 kernel |
|---|---|---|---|
| 普通路径 | 190 个算子事件 | 80 次 | **80 个** |
| CUDA Graph | **0 个** | 10 次(全为图启动) | **80 个** |

注意最后一列:**菜一道没少,也没有合并成一道大菜**。一个常见误解是
"把 N 个算子整合成一个大的 GPU 操作"——不是。GPU 上照样跑 80 个独立的
kernel;消失的是 CPU 那 190 步手续和 79 次下单。**省的是点菜的时间,
不是做饭的时间。**

**为什么 cpu_op 是 0:手续不是被隐藏,是不再发生。** 算子事件来自
PyTorch dispatcher 里的 profiler 钩子——只有"算子调用真实执行"才有记录。
普通路径每次 forward 走完整的 Python → ATen 链(19 次算子调用,10 次 forward
= 190 条);replay 直接调 `cudaGraphLaunch` 把烤好的图递给 GPU,**一次算子
调用都不发生**,钩子零触发。那 190 次手续去哪了?capture 期间真实做过
一次——它的产出(每个 kernel 的函数、参数、launch 配置)被烤进了图节点
(§4);之后每次 replay 用的都是烤好的记录,不再重做"选算法、填参数、调
launch"。三个数字连起来读:**cpu_op 190→0** = 手续没发生(用烤好的记录);
**launch 80→10** = 发射收敛成每图一次;**kernel 80=80** = GPU 的活没变。

## 2. 机制:排练 → 剧本 → 演出

```
capture      排练+录像: 预热后,在"录制模式"下把 forward 跑一遍。
             不真正执行,只录下"发哪些 kernel、按什么依赖顺序"
instantiate  把录像转成剧本(设备端可直接执行的形态)
replay       照剧本演: 一次调用,整张图提交给 GPU
```

最小代码就这么三步:

```python
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):   # capture: 录制
    model(x)                # 不真正执行,只记录
g.replay()                  # 之后每次"跑这个模型" = 一次调用
```

两个容易混淆的维度:capture 在**同一个 Python 线程**里执行(录制时 CPU 代码
真实跑);但流上换到了 **torch 内部侧流**(CUDA 不允许在默认流上捕获)——
线程没换,流换了。

两件事后续展开:真实可跑的版本要加三重预热(下一节);录下来的到底是什么
(§4)。

## 3. 完整可跑的套路:三重预热

> 〔02_cpu_events.py〕它的完整代码就是本节的套路

上面三步直接跑会翻车——第一次调用附带一堆**一次性税**:kernel 代码加载、
cuBLAS handle 创建、workspace 分配、算法选择(autotune)、分配器建池。实测
第一次 `aten::mm` 的 CPU 侧耗时 **180ms**,第二次只剩 **74µs**,差 2400 倍。
这些混进录制,轻则被拒、重则被烤进图里每步重放,所以必须提前交掉。完整套路
(和实验 02 的代码一字不差):

```python
# 预热①: 交一次性税 —— 让 capture 和测量都从稳态开始
for _ in range(5):
    model(x)
torch.cuda.synchronize()

# 预热②: 侧流预热 —— 硬要求是"预热必须在 capture 之前"(库的 lazy init
# 要在镜头外完成, 不预热实测 capture 直接作废); "侧流"是保险: 多流/跨流
# 张量的 workload 里, 分配器跨流复用需要在录制前完成 event 记账
# (录制期间不能插 event)。详见下方"预热②深挖"
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3):
        model(x)
torch.cuda.current_stream().wait_stream(s)

# 录制: 上下文里跑一遍, 这段发射序列被固化成图
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    model(x)

# 预热③: launch 预热 —— 首次 cudaGraphLaunch 可能含"图上传到显存",
# 先在正式使用/测量之外跑掉
for _ in range(2):
    g.replay()
torch.cuda.synchronize()

# 之后每次"跑这个模型" = 一次调用
g.replay()
```

这段代码里有**三个预热循环 + 一个使用循环**,角色各不相同:

| 循环 | 角色 | 次数怎么来的 |
|---|---|---|
| 预热① `model(x)` × 5 | **交一次性税**,让一切从稳态开始 | 实测 2 次即稳态,5 = 保险 |
| 预热② 侧流 `model(x)` × 3 | **让 capture 安全**(见下方深挖) | torch 官方示例用 3 |
| 预热③ `g.replay()` × 2 | **launch 预热**(首次可能含图上传) | 1 次就够,2 = 保险 |
| 使用 `g.replay()` | 真正的执行/测量 | — |

**预热②深挖:硬要求 vs 保险。** 三种做法实测(同一个模型):

| 预热方式 | capture 结果 |
|---|---|
| 不预热(任何流) | ❌ `CUBLAS_STATUS_NOT_INITIALIZED` → `cudaErrorStreamCaptureInvalidated`,capture 作废 |
| **当前流**预热 × 5 | ✅ 成功(单流简单模型) |
| **侧流**预热 × 3 | ✅ 成功(官方套路) |

**硬要求只有一条:预热必须发生在 capture 之前**——库的 lazy init(cuBLAS
handle 等,按线程创建、不按流)必须在镜头外完成,不预热 capture 直接作废。
**"侧流"是保险**:单流、张量不跨流的简单 workload,当前流预热也能过(分配器
的跨流记账根本不触发);但 workload 里有多条 stream、张量跨流使用时,内存块
跨流复用需要 event 记账,而录制期间不能插 event——在非默认流上预热,让内存
块的"流历史"提前匹配捕获条件。跟官方套路走,就不用判断自己属不属于简单场景。

**热几次才够(预热①)?** "5 次"是保险值,不是精确数。实测(同一模型连跑
5 次,每次迭代单独标注):

| 迭代 | CPU 耗时 | 说明 |
|---|---|---|
| 第 1 次 | 239.7 ms | 交全部税 |
| 第 2 次 | 199 µs | 残留余温 |
| 第 3–5 次 | ~140 µs | **完全平坦——稳态** |

这个模型 **2 次就到稳态**,多出的 3 次是保险。保险的理由:有些税不在第 1 次
触发——算法选择按 shape 触发(走到新分支/新形状才交)、某些库第 2、3 次才
lazy init、torch.compile 要多轮编译。预热次数的性质是"**至少**":多热几次
几乎免费(µs 级),少热可能翻车。**原则性判据是"预热到稳态"——相邻迭代的
耗时不再下降**;想知道自己的 workload 需要几次,就像上表那样单标测一遍。

**常见一问:"kernel 代码是不是每次 launch 都要发送?"** 不是,只送一次
(lazy module loading):kernel 的机器码(cubin)第一次被用到时才由驱动从
主机内存搬进显存,之后**常驻**(直到 module 卸载,不会因显存压力被逐出;若
只有 PTX 还要现场 JIT 编译,编译结果同样缓存)。以后每次 launch 送的只是
"工单":函数句柄 + grid/block + 参数(几十字节),**不含代码**。实测对照:

| | CPU 耗时 | 区间内的 CUDA 调用 |
|---|---|---|
| 第 1 次 `mm` | 181.7 ms | 90 个(模块加载、autotune、workspace…) |
| 第 2 次 `mm` | 0.1 ms | **只剩 1 个 `cuLaunchKernelEx`** |

一个容易混淆的点:每次执行时 SM 会从显存取 kernel 指令进指令缓存——那是
GPU 芯片内部行为(类似 CPU 的 L1i),不是主机→GPU 传输。

一个调试坑:**capture 中途失败会毒化分配器**——比如不小心录进了同步操作
(§7),之后任何新分配都可能报 `Offset increment outside graph capture`。
一次失败的 capture 之后,别指望同进程继续正常分配,重跑进程最省事(实验 05
独立成进程运行,天然规避)。

## 4. 录下来的到底是什么:一张 DAG

> 〔03_branches_parallel.py、04_dag_dump.py〕03 = 无依赖分支的并行调度;
> 04 = DAG 数据结构本体(dump)

capture 录下来的是一张**依赖图(DAG)**:节点 = 一次 kernel 执行,边 = 谁必须
等谁。

```
        ┌─ k1 → k2 → k3 → k4 ─┐
   ────┤                       ├──── 汇合 ──→ 后续
        └─ k5 → k6 → k7 → k8 ─┘
```

**边是谁定的**:不是 GPU 猜的,是录制时从 stream 顺序照抄——同一条
stream 上的先后,录成"必须等前一个";跨 stream 的等待,录成"汇合"。你
录制时顺序是对的,图把正确顺序原样固化。

**"输出 → 输入"怎么保证**:一条边 + 一个固定地址。node_0 的输出和
node_1 的输入是**同一块显存地址**(地址预烤在图里),边保证 node_1 等
node_0 完成,kernel 边界本身就是内存可见性屏障(前一个写完的数,对后一个
必然可见——和 stream 语义一致)。图不需要"检查数据",顺序对了数据就对。

**replay 时谁在协调**:GPU 的**硬件调度器**。它盯着每个节点的"前置完成
信号",前置齐了立刻启动下一个 kernel,全程不找 CPU。kernel 之间的间隔从
几微秒(CPU 发射路径)压到亚微秒。实测(实验 03):录一张"两条分支各 4 个
矩阵乘"的图——两支互不依赖,每支内部有先后。replay 5 次共 40 个 kernel,
**两支的 kernel 有 35 对在时间上重叠**(并行执行),每支内部 4 个老老实实
串行。有边就等,没边就并行——"照图执行"就是这个意思。

**这张图是真实存在的数据结构,可以打印出来看**(实验 04)。建立的时机和位置:

| 时机 | 建立什么 | 在哪 |
|---|---|---|
| `with` 块内(录制中) | `cudaGraph_t`:**host 侧拓扑**,节点和边逐条攒出来 | 主机内存 |
| `__exit__`(capture_end 自动 instantiate) | `cudaGraphExec_t`:**可执行形态**,预烤的发射记录 + 依赖,上传进显存 | **GPU 显存** |
| `with` 块内(附带) | **私有内存池**:录制期间分配的张量,地址固定 | GPU 显存 |

真正干活的是 GPU 侧那份——replay 时硬件调度器照着它走。两个佐证:

1. torch 默认 `keep_graph=False`:capture 结束就把 host 侧拓扑**销毁**
   (施工图纸用完即弃,干活的是 device 侧那份)
2. 首次 `cudaGraphLaunch` 可能还含"图上传到显存"——预热③存在的理由之一

想看 host 侧拓扑,得特意传 `keep_graph=True`:

```python
g = torch.cuda.CUDAGraph(keep_graph=True)
with torch.cuda.graph(g):
    b = a * 2
    c = torch.mm(b, b)
    d = c.sum()
g.debug_dump("graph.dot")   # DAG 落成 DOT 文件
```

dump 出来,每个节点是一条**预烤好的发射记录**——kernel 函数名、函数句柄、
launch 配置(grid/block 维度)都填好存在图里:

```
节点: vectorized_elementwise_kernel<...MulFunctor...>   ← b = a * 2
节点: cutlass3x_sm100_simt_sgemm_...                    ← mm
节点: reduce_kernel<...sum_functor...>                  ← sum
边:   node_0 -> node_1 -> node_2                        ← 正是三步的依赖链
```

节点参数既然预烤在图里,**改参数不需要重录**:CUDA 提供按节点 patch 参数
的接口(`cudaGraphExecKernelNodeSetParams`),配合固定地址的 pinned buffer
(§7),这是"换输入不重录"的两条底层通道。

## 5. replay 时 CPU 递一次剧本号:O(1)

> 〔01_submit_cost.py〕本节的表就是它的输出

replay 时 CPU 做的不是"把 kernel 列表再念一遍",而是**一次
`cudaGraphLaunch` 调用 + 图的句柄**——像"按 7 号剧本上菜"。关键性质:
**这一次调用的工作量,与图里有多少 kernel 无关**。

实测(实验 01,同一循环体分别用普通路径和 graph 各提交 50 次):

| 图内 kernel 数 | 普通路径 CPU 提交 | graph replay CPU 提交 |
|---:|---:|---:|
| 10 | 138 µs | **3.2 µs** |
| 100 | 1,326 µs | **3.3 µs** |
| 500 | 6,585 µs | **4.4 µs** |

普通路径随 kernel 数**线性增长**(每 kernel ~13µs);replay 几乎**恒定**。
这就是 O(N) → O(1):500 个 kernel 的工作,从"CPU 填 500 张工单"变成
"递一次剧本号",省了约 1500 倍的 CPU 时间。

那一次调用做了什么:

```
cudaGraphLaunch(exec, stream)
  → 驱动做点常数工作(校验/记账,µs 级)
  → 往 GPU 的工作队列写一条指向"设备端那张图"的命令
  → 返回。CPU 完事
```

没有任何参数填写工作——500 个节点的 kernel 函数、参数、launch 配置在
instantiate 时就预烤在显存里的图上了(§4 dump 出来的那些)。

**测这个数的两个坑**(实验 01 的脚本注释里都有,独立运行时天然规避):

1. **反压**:普通路径测完,GPU 队列里还压着几万个没执行完的 kernel,接着
   测 graph 提交,测到的是排队时间。**测前先 `torch.cuda.synchronize()`
   排空队列**
2. **profiler 的钩子**:同一进程里用过 `torch.profiler` 之后(哪怕上下文
   已退出),后续 graph launch 会带上**每节点**开销——实测 N=500 时从
   ~4µs 恶化到 ~227µs。**测 replay 成本要在没用过 profiler 的干净进程测**
   (实验 01 独立成脚本、全程不用 profiler,天然满足)

## 6. 剧本是一次性的

> 〔04_dag_dump.py〕无专属实验——重看它的 dump,想想换 batch/shape 时,
> 哪些"预烤"在节点里的字段会失效

图在 capture 那一刻焊死:kernel 序列、分支结构、**每个张量的内存地址**
(录制期间的张量分配进**私有内存池**,地址就此固定;replay 不重新执行你的
Python 代码,只会把新数据写进同一块地址)。

- **换菜单 = 重录**:batch/shape 变了,kernel 就变了,需要另一张图。所以
  推理框架按 batch size 分档(1/2/4/8/...),每档录一张,请求凑整到最近
  的档
- **"看一眼结果再决定下一步"进不了图**:图里没有"尝一口再放盐"的节点
  (数据依赖的控制流)。CUDA 12.4+ 加了条件节点来补这个洞,但 PyTorch
  层面的用法依然是纯静态图
- 任何想在 step 中途"插一手"的逻辑都会破坏整段录制——尤其是下一节说的
  同步

在 trace 里识别它:开了 CUDA Graph 的服务,profile 出来的片段上算子事件
大片消失、每步只剩一个 `cudaGraphLaunch`,GPU 轨道上 kernel 照常排布。
读到这种 trace 不要奇怪:不是 profiler 坏了,是 CPU 的戏份被拿掉了。

## 7. 和 CPU 的关系:可以搬数据,不能等结果

> 〔05_host_exchange.py〕本节的实测表就是它的输出

"图不能涉及与 Host 交换数据"——这话只对一半。精确的分界是:**图内可以
异步地搬,不能同步地等**。

实测(实验 05):

| 尝试 | 结果 |
|---|---|
| 录制时放**异步** H2D 拷贝(pinned 内存 + `non_blocking=True`) | ✅ 录成拷贝节点;换输入后 replay,输出从 20 变 200——**每次 replay 都重新读 host buffer** |
| 录制时放 `.item()`(要拿结果回 CPU) | ❌ 直接被拒绝:`cudaErrorStreamCapture...` |

为什么分界在"同步"?异步拷贝是 stream 上的一种普通操作,GPU 的搬运引擎
自己能完成,不需要 CPU 在场,所以能录;而"同步"的本质是**CPU 必须站在
原地等结果**——这和图"提交后 CPU 离场也能跑完"的模型直接矛盾。

工程上的完整数据流:

```
输入: CPU 写固定的 pinned buffer ──→ 图内拷贝节点搬上 GPU ──→ kernel 链
输出: 结果留在 GPU 固定地址 ──→ 图外、需要时再搬回 CPU
```

约束都是"**固定**":host 侧地址固定(所以必须 pinned——普通内存的"异步"
拷贝内部会偷偷同步,录不进去),device 侧地址在私有池里固定。

这也解释了推理框架的一个设计选择:**采样、argmax、选 token 全部在 GPU
上做完**,每步只把最终选中的 token id 传回来(小拷贝,还常常攒着和下一步
一起搬)。每步都要"结果回 CPU 看一眼再决定"的流程,和 CUDA Graph 天然
相克——一处同步,整段录制失效。读 trace 时,decode loop 里看到小的
H2D/D2H 拷贝但**没有** `cudaDeviceSynchronize`,就是框架在小心维持
"图内无同步"这条线。

> 完整性注:CUDA 其实有"host 节点"(`cudaGraphAddHostNode`,执行到该节点
> 时回调一个 CPU 函数),但它不能用 stream capture 录制,PyTorch 层面也
> 接触不到。对 PyTorch 用户,图内与 CPU 的交互就只有异步拷贝这一种。

## 8. 动手实验(每个实验一个独立脚本)

`graph/` 目录五个脚本,每个独立可运行(`cd /vllm-workspace/graph` 后逐个跑):

| 脚本 | 验证 | 核心现象 |
|---|---|---|
| `01_submit_cost.py` | §5 | replay 恒定 ~3-5µs vs 普通路径线性 ~13µs/kernel |
| `02_cpu_events.py` | §1、§3 | 算子事件 190→0、launch 80→10,**kernel 80=80** |
| `03_branches_parallel.py` | §4 | 两支 kernel **35 对时间重叠**,每支内部串行 |
| `04_dag_dump.py` | §4、§6(思考) | dump 出 3 节点 + 2 边的 DOT,两个原始句柄 |
| `05_host_exchange.py` | §7 | 异步拷贝 20→200,`.item()` 被 capture 拒绝 |

两个坑的规避(独立运行天然满足,合在一个进程跑才要小心):
01 要在没用过 profiler 的干净进程跑;05 的故意失败 capture 会毒化分配器,
之后同进程别再分配。

各脚本实测输出:

```
========== 1. CPU 侧提交成本 vs 图内 kernel 数(对照文档 §5) ==========
 kernel数      普通路径CPU提交 graph replay CPU提交
      10         138 us             3.2 us
     100        1326 us             3.3 us
     500        6585 us             4.4 us
→ 普通路径随 kernel 数线性增长(每 kernel ~13us); replay 恒定(~3-5us), 与图大小无关

========== 2. 普通路径 vs graph replay: 各 10 次 forward(对照文档 §1) ==========
              cpu_op事件  launch调用  kernel数
普通                 190        80       80
CUDA Graph             0        10       80   (launch 全部是 cudaGraphLaunch=10)
→ kernel 数不变: GPU 的活没变、没合并; 变的是 CPU 侧手续全部消失

========== 3. 两分支图 replay ×5(对照文档 §4) ==========
共 40 个 kernel, 分布在 2 条 stream(tid)上: 每支 20 个
两支 stream 上时间重叠的 kernel 对: 35
例: [...] 与 [...] (us) 并行执行
→ DAG 里没有边的两支, GPU 硬件调度器并行触发; 每支内部有链式边, 串行

========== 4. DAG 是真实的数据结构(对照文档 §4) ==========
host 侧   cudaGraph_t      = 0x...(每次运行不同)
device 侧 cudaGraphExec_t  = 0x...(每次运行不同)
dump 出的 graph.dot 内容(节点 = 预烤的发射记录, 边 = 依赖):
  节点: _ZN2at6native29vectorized_elementwise_kernel<...MulFunctor...
  节点: cutlass3x_sm100_simt_sgemm_f32_...
  节点: _ZN2at6native13reduce_kernel<...sum_functor...
  边:   graph_1_node_0 -> graph_1_node_1
  边:   graph_1_node_1 -> graph_1_node_2
→ 节点里存好了 kernel 函数名/句柄和 launch 配置, 依赖链 mul → gemm → reduce

========== 5. 图与 Host 的数据交换(对照文档 §7) ==========
输入 [1,2,3,4]*2 求和    = 20.0
输入 [10,20,30,40]*2 求和 = 200.0  ← memcpy 节点每次 replay 重新读 host buffer
capture 中放 .item() 被拒绝: AcceleratorError (CUDA error: ...)
→ 图内可以有异步拷贝节点(H2D/D2H); 不能有与 CPU 的同步操作
```

观察点:

1. **01 的 3.2 → 4.4µs**:普通路径线性增长,replay 恒定——CPU 的工作
   O(N) → O(1)
2. **02 的 kernel 数 80 = 80**:没有合并、没有少算,消失的是 CPU 侧 190 个
   算子事件和 70 次 launch
3. **03 的 35 对重叠**:并行性来自图里的边,不是来自 CPU 提交时刻;两支内部
   因链式边保持串行
4. **04 的 dump**:三个节点、两条边,就是 `b=a*2 → mm → sum` 的原样固化;
   两个原始句柄就是 §4 说的两份数据结构
5. **05 的 20 → 200**:异步拷贝节点每次 replay 重新读 pinned buffer——"换
   输入"不需要重录,写固定的 host 地址就行
