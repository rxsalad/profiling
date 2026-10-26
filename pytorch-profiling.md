# PyTorch Profiling 入门:核心概念、原理与动手实验

`torch.profiler` 回答的是**"时间花在了哪"**:哪个算子/kernel 最热、一个 step
里各阶段占多少、GPU 什么时候在闲着、以及闲着的锅是谁的。它回答不了"单个
kernel 内部为什么慢"(寄存器压力、occupancy、带宽)——那要下探到 Nsight
Compute;kernel 之间的时空关系和 CPU 侧调度,才是它的领地。

配套实验在 `profiler-lab/`(pod 里在 `/vllm-workspace/profiler-lab/`),
**全部在 GPU pod 里运行,文中所有数字都是实测**(环境部署见第 5 章)。

**怎么用这份文档(边读边跑)**:概念小节标题下的 `〔脚本名〕` 指向对应实验,
实验输出的标题里印着文档章节号——双向可导航:

```bash
cd /vllm-workspace/profiler-lab
python3 01_basic.py            # §1.3 Self/Total 读表
python3 02_record_function.py  # §4.2 阶段标注
python3 03_schedule_stack.py   # §4.3 schedule
python3 05_scenarios.py        # §1.2 执行形态对照
python3 06_cuda_graph_trace.py # §4.5 CUDA Graph 的 trace 粒度
python3 07_perfetto_trace.py   # §2.1 最小 trace,30 秒看懂 Perfetto
```

阅读路径:第 1 章建立核心概念,第 2 章先看产物(trace 文件长什么样),第 3 章
再讲机制(事件从哪来),第 4 章怎么抓,第 5 章动手,第 6 章避坑。

---

## 1. 核心概念:一次算子调用

读任何数字之前,先搞清楚记录的对象是什么、它当时在哪种场景下执行。

### 1.1 算子是什么

Python 层的每个张量操作往下都落到 C++ 的 **ATen** 层,trace 里记的就是 ATen
算子的每次调用(`aten::` 是其命名空间)。ATen = **"A Tensor library"**,
PyTorch 的 C++ 张量核心库,洋葱结构:

```
torch.*   Python 层(你调的 API)
torch::   C++ 的 torch 库(libtorch)
aten::    ATen —— 张量和算子本体住在这
c10::     底层基础设施(TensorImpl、dispatcher、存储)
```

同一个算子两套实现(`xxx_cpu`/`xxx_cuda`)、按设备分派,正是 ATen 的设计
(1.2 节展开)。读 trace 撞见陌生前缀也是命名空间语义:`c10::`/`at::` 是
底层设施,`prim::` 是 TorchScript 原语,其余(`fbgemm::` 等)是扩展库注册的
自定义算子——同样会被 profiler 记到。

高层调用会**分解**成底层算子:

```
model(x)                # Python: nn.Sequential
└─ aten::linear         # 壳:总耗时高、自身耗时低
   ├─ aten::t          # 元数据:只改 stride 记录,不算数
   └─ aten::addmm      # 真正做矩阵乘的算子
      └─ aten::copy_ ...
```

壳是 ATen 的分层设计——全能入口转包给具体实现:`matmul`→`mm`、
`linear`→`addmm`、`relu`→`clamp_min`(实测数字见 2.1)。

其中 `aten::view`/`aten::t`/`aten::as_strided` 这类**元数据算子**只改
TensorImpl 的 shape/stride 记录,不发生任何计算,作用于 GPU 张量时也不发射
kernel。读 trace 时要识别它们,别把时间归因到它们头上。

**"事件"就是 profiler 流水账上的一条**,只记三件事:谁(算子名)、什么时候
开始(`ts`)、持续多久(`dur`)——不记输入输出、不记代码。**一次调用 =
一条事件**:10 次 forward 产生 220 条(每次 forward 22 次算子调用,实验 1
实测)。整份 trace 就是事件流:Perfetto 时间轴上每个小方块是一条事件,
聚合表/时间轴这两种工具只是把这本账"算总账"或"画出来"(2.3)。

### 1.2 执行形态:CPU 实现,还是 CPU 协同 GPU

> 〔05_scenarios.py、07_perfetto_trace.py〕形态表的实测来自两者(05 的表格、
> 07 的 trace 时间线)

**场景不是算子的属性,而是每次调用的分派结果**——dispatcher 看输入张量在哪个
设备,选 CPU 实现还是 CUDA 实现(同一个 `aten::add`,两套实现都有)。场景不同,
`cpu_op` 事件的耗时**含义完全不同**:

| 场景 | 形态 | `cpu_op` 事件耗时 = | GPU 事件 | 实测(见实验) |
|---|---|---|---|---|
| CPU 张量 | 纯 CPU 计算 | **计算本身** | 无 | `aten::mm` 12.8ms/次(实验 5) |
| 任意张量 | 元数据 | 改 shape/stride 记录 | 无 | `aten::t` ~35µs(实验 5) |
| GPU 张量 | 异步发射 | 发射手续(检查/选算法/launch) | 稍后的 kernel | `aten::mm` ~19µs self + kernel 79.5µs(实验 5) |
| GPU 张量 | 同步等待 | 发射 + **CPU 干等结果回来** | kernel + D2H | `.item()` → `cudaDeviceSynchronize`(机制见下) |

- **CPU 张量**:那 12.8ms 里 CPU 真的在算
- **GPU 张量(异步)**:事件耗时只是发射手续。CUDA 是异步执行,发射完 CPU
  就继续走,所以 CPU 轨道上的算子区间和 GPU 轨道上的 kernel 区段**本来就不该
  重合**。kernel 小而碎的场景(小 batch 推理等),每次发射的固定开销占比升高,
  GPU 容易被饿着——这正是 CUDA Graph 的存在理由:把 N 次算子发射折叠成一次
  graph replay,trace 上大片 `cpu_op` 消失,只剩一个 `cudaGraphLaunch`
  (机制与实测见 `graph.md`;profiling 此类服务时两侧的粒度见 4.5)
- **GPU 张量(同步)**:唯一让 CPU 和 GPU **互相等**的形态。`.item()`/`.cpu()`
  这类"结果必须回 host"的操作,先 `cudaDeviceSynchronize` 排空队列、再 D2H
  拷贝,CPU 全程停在原地——流水线里只要有一处,两边都要停下来等

### 1.3 Self 与 Total

> 〔01_basic.py〕本节的实测就是它的输出

profiler 开启后,每次算子分发会创建一个 `RecordFunction` 压入线程本地栈
(机制见 3.2),**嵌套关系天然来自这个栈**。因此:

- **`Self CPU` = 自身时长 − 所有直接子事件时长**
- **`CPU total` = 自身 + 全部后代**

实验 1 的实测:`aten::linear` self 只有 0.02% 而 total 有 79.45%——高 total/
低 self 说明它是壳,活都在下层算子里。读表时先看 self 找真正干活的算子,再看
total 找"这一族合计"的占比。

### 1.4 读数总纲

> 〔07_perfetto_trace.py〕本节总纲的实证:step-3 全长 42.7µs,GPU 只干了 15.6µs

- **"这个数是在算,还是在喂?"**——看任何 `cpu_op` 耗时之前先回答这一句
- **GPU 轨道回答"算得快不快",CPU 轨道回答"喂得快不快"**——GPU 利用率问题,
  多数在 CPU 侧找到元凶(trace-07 的 step-3 就是活例,见上面标记)

## 2. trace 长什么样:先看产物

### 2.1 文件本体:拿 trace-07.json 逐层拆开

> 〔07_perfetto_trace.py〕本节的标本就是它的产物——3 个 step × 2 个
> kernel 的最小 trace(25KB),任何编辑器/`python -m json.tool` 都能打开;
> 第一次打开 Perfetto 也是它(拖进 ui.perfetto.dev)

**第一层:整个文件是一个 JSON 对象。** 真正的内容全在 `traceEvents` 数组里,
其余顶层键是环境信息(`deviceProperties`、CUDA 版本、`trace_id`……),不参与
渲染:

```json
{"schemaVersion": ..., "deviceProperties": {...}, "traceEvents": [ ... ]}
```

**第二层:数组里每个元素是一条事件。** 主体是"完成事件"(`ph:"X"`,
有起止区间)——trace-07.json 里真实的一条:

```json
{"ph": "X", "cat": "user_annotation", "name": "step-3",
 "pid": 114162, "tid": 114162, "ts": 2098071138077.5, "dur": 42.7, "args": {...}}
```

| 字段 | 含义 | Perfetto 里对应什么 |
|---|---|---|
| `name` | 谁 | 方块上的字 |
| `cat` | 事件类别 | 落哪条泳道、什么颜色 |
| `ph` | 事件类型,`X` = 完成事件(有起止区间) | 一个方块 |
| `ts` / `dur` | 开始时间 / 时长(µs) | 方块的位置和长短 |
| `pid` / `tid` | 进程 / 线程;GPU 事件 pid=0、tid=stream 号 | 哪条泳道 |
| `args` | 附加字段 | 点方块后的 Details 面板 |

除了 `X`,文件里还有三种少量事件:`ph:"M"` **元数据**(给泳道起名,如
`{"name": "process_name", "args": {"name": "python3"}}`);`ph:"s"/"f"`
**流事件**(cat=`ac2g`,成对出现、共享一个 id)——Perfetto 把它们画成
**CPU → GPU 的箭头**,顺着箭头能从 kernel 追回发起它的 CPU 时刻。

**第三层:拿一个 step 把整条链走一遍。** step-3 区间内部共 42.7µs,
事件按时间排(实测,节选):

| cat | name | 相对开始 | dur |
|---|---|---:|---:|
| cpu_op | `aten::matmul`(壳) | +4.6µs | 19.0µs |
| cpu_op | `aten::mm`(真正发射 GEMM) | +5.1µs | 18.1µs |
| cuda_driver | `cuLaunchKernelEx` | +15.7µs | 6.1µs |
| **kernel** | cutlass GEMM | **+24.0µs** | 6.5µs |
| cpu_op | `aten::relu` → `clamp_min` | +25.8µs | 12.1µs |
| cuda_runtime | `cudaLaunchKernel` | +30.4µs | 5.8µs |
| **kernel** | relu 的 elementwise | **+37.9µs** | 1.6µs |

读懂这张表 = 读懂 Perfetto 时间轴:CPU 算子 → launch 调用 → **kernel 在约
8µs 后出现在 GPU 轨道**(异步:发射完 CPU 就去干下一步了,所以第二个发射
与第一个 kernel 的执行**重叠**)。

表里两个"壳"顺带解释(第一行的 `matmul`、第五行的 `relu`):**壳 = 自己不
干活、只负责转包的算子**。`matmul` 检查完形状就转手调用 `mm`——两个事件
嵌套,`mm`(18.1µs)几乎填满 `matmul`(19.0µs)的区间,所以 `matmul` 的
**self 只有 ~0.9µs**;`relu` 同理转手给 `clamp_min`(12.1µs 包 10.4µs)。
Perfetto 里放大就是"方块套方块":外框比内框多出的一小圈 = 壳自身的开销。
**读 trace 的习惯:看到高耗时先点开看里面包着谁——self 才是干活的**(1.3)。

**Perfetto 做的事就这么多**:按 (pid,tid) 分泳道,按 ts/dur 摆方块,按 cat
上色分组,s/f 连箭头,点击展示 args——没有魔法。

**打开 trace-07.json 之后的观察指南**。界面从上到下三个泳道分组:

| 你看到的分组 | 是什么 | 里面有什么 |
|---|---|---|
| `spans <编号>` | 总览条(无分析价值) | 一条 "PyTorch Profiler" 横条,横跨整个抓取窗口;编号是 Perfetto 给这个伪进程分配的内部 id |
| `python3 <pid>` | **CPU 侧**:真实 Python 进程 | `cpu_op`/`user_annotation`/`cuda_runtime` 事件 |
| `python3 0` | **GPU 侧**:Kineto 造的伪进程(pid=0) | `kernel`/`gpu_user_annotation`;泳道名 "stream N" 的 N 就是 CUDA stream 号 |

(Kineto 还给 pid 1–15 注册了 "python3" 名字,没有事件的空组 Perfetto 不显示。)

每条泳道里应看到:

- **CPU 泳道**:三个 `step-N` 大块(标注,颜色区别于算子),块内嵌着
  `aten::matmul` 包 `aten::mm`、`aten::relu` 包 `clamp_min` 的小方块,块旁
  一条细的 `cudaLaunchKernel`;step-1 附近可能有一条 `Activity Buffer
  Request`(profiler 自己的开销,忽略)
- **GPU 泳道**:6 个 kernel 方块(每 step 两个:cutlass GEMM + relu 的
  elementwise),外加 3 个 `step-N` 镜像区间包着各自 step 的 kernel

放大看(快捷键 `w`/`s` 缩放,拖动平移)应看出的三个现象:

1. **kernel 比算子晚一拍**:CPU 发射 `aten::mm` → 约 8µs 后 kernel 才出现在
   GPU 泳道(异步,1.2 的直接视觉证据)
2. **发射与执行重叠**:CPU 发射 relu 时,GEMM kernel 还在 GPU 上跑——发射完
   CPU 就走人了
3. **step-3 的长度对比**:CPU 侧全长 42.7µs、GPU 侧镜像只有 15.6µs——CPU
   大部分时间在办手续,GPU 只干了 15.6µs 的活

两个动手验证:

- **点 CPU 的 `aten::mm`,再点 GPU 的 cutlass kernel**:Details 面板里两者的
  `External id` 相同——2.2 的"关联配对"亲眼可见
- **顺着箭头看**:CPU 泳道的 launch 方块到 GPU 泳道的 kernel 之间有连线
  (`ac2g` 流事件),一条箭头 = 一次"发射 → 执行"

**动手 30 秒**(读这种文件不需要任何工具):

```python
import json
evs = json.load(open("trace-07.json"))["traceEvents"]
print([e["name"][:40] for e in evs if e.get("cat") == "kernel"])  # GPU 上 6 个 kernel
```

### 2.2 解剖:trace-07.json 里都有什么

> 〔07_perfetto_trace.py〕和 2.1 同一个标本——25KB 数一遍每一类

把 trace-07.json 的 34 条完成事件按 `cat` 数一遍:

| cat | 含义 | 数量 | 轨道 |
|---|---|---|---|
| `cpu_op` | aten 算子 | 12 | 进程 114162 / 线程 114162 |
| `user_annotation` | record_function 标注 | 3 | 同 CPU 轨道 |
| `cuda_runtime` / `cuda_driver` | `cudaLaunchKernel` 等 API 调用 | 5 + 3 | 同 CPU 轨道 |
| `kernel` | GPU 上执行的 kernel | 6 | **pid=0, tid=7**(stream 7) |
| `gpu_user_annotation` | CPU 标注在 GPU 轨道上的**镜像** | 3 | GPU 轨道 |
| `overhead` | profiler 自身的开销(缓冲请求) | 1 | CPU 轨道 |

(还有 1 条 `cat=Trace` 的全局汇总事件。这个最小负载没有数据拷贝——有
H2D/D2H 的负载还会多一类 `gpu_memcpy`。)

**发射 API 是"谁家的 kernel"的指纹**(上表 runtime/driver 两行的展开)。
实测对应——trace-07.json 里 3 个 step 的发射两两配对:

| 发射调用 | cat | 发射的 kernel | 上游 |
|---|---|---|---|
| `cuLaunchKernelEx` × 3 | cuda_driver | cutlass GEMM | `aten::mm` → **cuBLAS(库)** |
| `cudaLaunchKernel` × 3 | cuda_runtime | `at::native::vectorized_elementwise` | `aten::clamp_min` → **PyTorch 自家** |

为什么会这样——**发射 API 不是算子的属性,是发射者的选择**:PyTorch 自家
kernel 走 **Runtime API**(`kernel<<<grid,block>>>` 语法的编译产物就是
`cudaLaunchKernel`,cudart 帮忙管 context/module,简单可移植);cuBLAS 直接
走 **Driver API**(`cuLaunchKernelEx`,绕开封装直接对话驱动,且 Ex 能携带
扩展 launch 属性——如 thread block cluster,新版架构的 GEMM 常用)。而
Runtime 本来就是 Driver 的**包装层**——所有发射最终都走驱动,cat 的差异
只表示"调用者站在哪一层喊的话"。读 trace 的组合指纹:

| cat | kernel 名特征 | 判断 |
|---|---|---|
| cuda_driver | `cutlass...`/`cublas...`/`ncclDevKernel` | 库 kernel(BLAS/通信) |
| cuda_runtime | `at::native::...` | PyTorch 自家 kernel |
| cuda_runtime | 名字带 `Synchronize` | 同步点,CPU 在等 |

三个值得注意的结构:

1. **轨道组织**:CPU 事件挂在真实进程/线程号下;所有 GPU 事件统一挂在
   pid=0 下,`tid` 是 CUDA stream 号(这里是 stream 7)。多 stream 并行时在
   Perfetto 里就是多条 GPU 轨道
2. **关联配对**:`aten::mm`(cpu_op)和它的 kernel 共享同一个 `External id`
   ——实测 `aten::mm` 的 3 个 id(3/8/13)都在 kernel 的 id 集合里,顺着 id
   能从 GPU 轨道上的 kernel 追回发起它的算子
3. **标注镜像**:step-3 在 CPU 轨道 dur=42.7µs(整个 step,含发射手续),
   Kineto 还会算出它发起的 kernel 在 GPU 上的首尾跨度,生成 dur=15.6µs 的
   镜像区间投到 GPU 轨道——GPU 轨道上不用切回 CPU 轨道就能看到"这段 kernel
   属于 step-3",还能直接读出"GPU 只干了 15.6µs"

### 2.3 两类视角:聚合表与时间轴

- **聚合视角**(`key_averages().table()`):所有事件按名字合并,回答"总共谁
  最热、调用多少次"。代价是丢掉时间信息——**什么时候空转、阶段先后、同步
  点在哪,聚合表一概看不到**
- **一行表格 = 一类事件的合计**:`aten::addmm` 那行代表它全部 20 条事件,
  "# of Calls=20" 是条数、"CPU time avg" 是均值。要意识到均值的遮蔽性:
  某一次特别慢、其他都很快,平均后看不出来——想看得去 trace 里逐条看
- **时间轴视角**(Chrome trace + Perfetto):回答"谁先谁后、哪里空着、空窗
  底下是谁"。gap 分析、阶段占比分析只能在这里做
- 实用顺序:先用聚合表找热点算子,再打开 trace 看它的时空分布

## 3. 原理:事件从哪里来

看过了产物,现在讲机制——这些事件是谁、在哪一层记下来的。

### 3.1 三层结构,各管什么

```
┌─ torch.profiler (Python) ────────────────────────────────┐
│  profile() 上下文、schedule 状态机、record_function 标注  │
└──────────────────────┬───────────────────────────────────┘
                       ▼
┌─ libkineto (C++) ────────────────────────────────────────┐
│  采集 CPU 事件、驱动 CUPTI、时钟对齐、关联配对、          │
│  统一成 Chrome Trace 格式                                 │
└───────┬────────────────────────────┬─────────────────────┘
        ▼                            ▼
   CPU 侧事件                    GPU 侧事件
   (PyTorch 自己埋点)           (CUPTI 等后端)
   dispatcher/RecordFunction     Activity API
```

- **上层 API** 只管什么时候开/停(schedule)、打什么标注(record_function)、
  结果给谁(表格 / trace 文件)
- **Kineto 是枢纽**:CPU 事件它自己记,GPU 事件它通过 CUPTI 拿,最后把两个
  时钟域的事件拼到一条时间轴上。四件事:① 采集 CPU 区间(3.2);② 拉取 GPU
  活动(3.3);③ 事后加工(时钟对齐 + launch↔kernel 配对 + 标注投影——
  2.2 的 `External id` 和镜像就是它做的);④ 输出 Chrome Trace 并喂给上层
  做聚合
- profiler 未开启时,所有埋点走快速检查直接返回,**近零开销**——生产服务里
  可以常态部署、按需开启

关于 Kineto 的三个事实:

1. **独立开源项目**(PyTorch 组织下的 `kineto` 仓库),随 PyTorch 一起编译进
   wheel——不同构建裁掉/保留的东西不同,实验 3 实测到两种:一个 CPU-only
   wheel 里 `with_stack` 完全不生效(无 `python_function` 事件);pod 的构建
   里 Python 栈正常但 `export_stacks` 落盘为空
2. **异步缓冲是它的设计核心**:CPU 事件走实时回调(微秒级开销),GPU 活动
   先进 CUPTI 自己的 buffer、停止时统一 flush——这解释了 4.4 节"GPU 侧开销
   极低"和常见坑里"退出前要 `synchronize()`"两件事
3. **生态是通的**:TensorBoard 的 PyTorch Profiler 插件、HTA(Holistic
   Trace Analysis,多 trace 对比分析)消费的都是同一份 Chrome Trace

### 3.2 CPU 侧:dispatcher 里的 RecordFunction

所有 `aten::` 算子经过 **dispatcher** 分发。profiler 开启后,每次分发创建一个
`RecordFunction` 对象压入**线程本地栈**:算子开始 → push,结束 → pop(1.3 的
嵌套和 Self/Total 由此而来)。`record_function("Forward")` 走同一机制,只是
事件类别是 `user_annotation`。

`with_stack=True` 另外启用 **Python tracer**,把 Python 调用栈变成
`python_function` 事件;它的可用性因构建而异(实验 3 有两种失效方式的实测)。

### 3.3 GPU 侧:CUPTI 与异步事件

GPU 事件全部来自 **CUPTI Activity API**(CUDA 官方 profiling 接口):

- CUDA 执行是**异步**的:CPU 侧只记录"发起"(`cudaLaunchKernel`,微秒级),
  kernel 真正执行在之后的 GPU 时钟上——这就是 1.2 里"两段不重合是正常的"
  和 2.1 里"kernel 晚 8µs 出现"的机制根源
- activity 记录(kernel、memcpy、memset、runtime/driver 调用)先写进 CUPTI
  自己的缓冲区,停止时统一 flush,**不占用执行路径上的时间**
- **时钟对齐**:CPU 事件用 CPU 时钟打戳,GPU 事件用 GPU 时钟打戳,Kineto
  停止时把两者对齐。对齐有微秒级误差——本仓库实测出现过 kernel 时间戳比
  对应 launch 调用还早 13µs 的情况。**结论:跨 CPU/GPU 轨道不要解读微秒级
  的先后关系,毫秒级才可靠**
- **CPU ↔ GPU 关联**:CUPTI 给每对"runtime 调用 → kernel"发一个 correlation
  id,PyTorch 透出为事件的 `External id`——实测 `aten::mm` 与其 kernel 的
  External id 完全对上(2.2)
- NCCL 通信在 CUPTI 眼里也是 kernel(名字带 `ncclDevKernel`),和计算 kernel
  混排在同一条 GPU 时间轴上,通信占比可以直接量化

## 4. 怎么抓

### 4.1 基本用法

```python
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    run_steps()
    torch.cuda.synchronize()   # 在飞的 kernel 跑完,trace 右边界才干净
```

三件必做的事:**抓 GPU 事件要写上 `ProfilerActivity.CUDA`**(只写 CPU 时 GPU
时间列为 0);**先预热再抓**(手动跑几步或用 schedule);**退出前
`synchronize()`**。其他常用参数:`record_shapes`(按输入 shape 聚合)、
`with_stack`(Python 栈,可用性因构建而异)。

**预热在做的事比直觉多**。常见直觉是"把 kernel 代码搬到 GPU 存好"——这确实
发生(lazy module loading:kernel 二进制第一次被用到时才从主机内存搬进显存),
但只是一小块。实测第一次 `aten::mm` 的 CPU 侧耗时 **180ms**,第二次 **74µs**,
差 2400 倍——第一次的区间下压着 **90 个一次性 CUDA 调用**:

| 一次性开销(只该发生一次) | 实测看到的调用 |
|---|---|
| kernel 代码加载 | `cudaGetSymbolAddress`、`cudaFuncSetAttribute` |
| cuBLAS/cuDNN 建 handle | (180ms 的大头) |
| workspace 分配 | `cudaMalloc` / `cudaFree` |
| 算法选择/autotune | 一串 `cudaOccupancy*` 查询 |
| torch 分配器建池、context 初始化 | torch/驱动侧 |

所以预热 = **把所有"只该发生一次"的税提前交掉**,kernel 代码搬运只是税单上
的一行。不预热的后果:profiling 时一次性开销污染稳态统计(2.3 均值遮蔽性的
极端版——180ms 混进来,均值直接报废);CUDA Graph capture 时这些调用混进
录制,轻则被拒、重则被当正片每步重放(见 `graph.md` 第 3 节)。

**热多少次才够?** "5 次"是惯例保险值,不是精确数。实测(同一模型连跑 5 次,
用 `record_function` 给每次迭代单独打标):

| 迭代 | CPU 耗时 | 说明 |
|---|---|---|
| 第 1 次 | 239.7 ms | 交全部税(代码加载、handle、autotune、cudaMalloc…) |
| 第 2 次 | 199 µs | 残留余温 |
| 第 3–5 次 | ~140 µs | **完全平坦——稳态** |

这个模型 **2 次就到稳态**,多出的 3 次是保险。保险的理由:有些税不在第 1 次
触发——算法选择按 shape 触发(走到新分支/新形状才交)、某些库第 2、3 次才
lazy init、torch.compile 要多轮编译。预热次数的性质是"**至少**":多热几次
几乎免费(µs 级),少热可能翻车。

**原则性的判据是"预热到稳态"——相邻迭代的耗时不再下降。** 生产推理框架就是
这么做的:起来后空跑若干步,等每步耗时稳定,才开始 capture / 放流量。要精确
知道自己的 workload 需要几次,就像上表那样把每次迭代单独标出来测一遍(30 秒
的事),把"5"换成实测值。

### 4.2 record_function:阶段标注

> 〔02_record_function.py〕本节的实测就是它的输出

```python
with record_function("Forward"):
    out = model(batch)
```

一个标注就是 trace 里一个可折叠的命名区间(机制同 3.2)。推理框架源码里大量
用它标注阶段——读任何框架的 trace,先认出这类命名区间,阶段占比分析就有了
抓手(实验 2)。

### 4.3 schedule:对齐"步"抓取

> 〔03_schedule_stack.py〕验证本节的机制

```python
schedule(wait=1, warmup=1, active=3, repeat=1)
```

状态机由 `prof.step()` 驱动——每次调用表示"一步结束",状态机决定当前这步
记不记:

- **wait**:空转。CUPTI 注册回调、分配缓冲都有一次性成本,先走完
- **warmup**:开启记录但**丢弃**。lazy init、autotune、缓冲区增长都发生在
  头几步,这时段的数据不代表稳态
- **active**:正式记录,结束时触发 `on_trace_ready` 落盘一份 trace
- **repeat**:整个循环可重复多次

推理服务"抓 N 个 step 再落盘"用的就是这套机制:把 `prof.step()` 插在引擎的
step 循环里,`on_trace_ready` 在第 N 步边界落盘并自动停止,保证 trace 恰好是
整数个 step、不掺杂启停噪声(实验 3)。

### 4.4 开销与生产使用

- CPU 埋点每个算子亚微秒级开销;GPU 侧(CUPTI)开销主要在 launch 路径上,
  也是微秒级
- profiling 期间吞吐略降(通常个位数百分比),短窗口抓取完全可接受;
  **不要无限期开着**——长跑 trace 文件无界增长,聚合也变慢
- 生产实践:常态关闭,压测或排障时按需触发,限定 step 数,抓完即停

### 4.5 抓 CUDA Graph 的 trace:两侧粒度不同

> 〔06_cuda_graph_trace.py〕本节的表就是它的输出

服务开了 CUDA Graph 之后,profile 出来的东西分两侧看(2 层 MLP 的图,
一次 capture/replay):

| 抓哪里 | CPU 算子事件 | GPU kernel 事件 |
|---|---|---|
| capture 期间 | **都在**(录制时 CPU 代码真实执行) | 模型 kernel 不执行(只剩 capture 机制自己的 2 个小 kernel) |
| replay 期间 | **0 个**,只剩一次 `cudaGraphLaunch` | **逐个可见**(名字/时长/occupancy 完整,实测 5 个) |

所以"GPU 算子的 profiling 只能看到整个 DAG 一个粒度"只对了一半:
**CPU 侧**确实塌缩成图启动粒度;**GPU 侧**仍是 kernel 粒度。真正丢失的是
**归属**:replay 的 kernel 事件没有 `External id`(正常路径下它把 kernel
配对回 `aten::mm`,见 3.3),只有一个 `correlation` 指向那次图启动——
你知道 kernel 属于哪次 replay,不知道它对应哪个算子、哪个阶段;
`record_function` 的 GPU 镜像标注(`gpu_user_annotation`,见 2.2)也一并
消失。

工作流推论:

| 想要什么 | 从哪抓 |
|---|---|
| kernel 级耗时(谁最热) | replay 的 trace 就行 |
| 算子/阶段级归因(谁调的它) | replay 里没有——抓 capture 阶段,或关掉 graph 跑一遍,与 replay trace 对照 |

(CUDA Graph 本身的机制与实测见 `graph.md`。)

## 5. 动手实验

### 环境:部署与登录

所有实验统一在 GPU pod 里跑(8 × NVIDIA B300 SXM6,torch 2.11.0+cu130,
Python 3.12):

```bash
kubectl apply -f n-server.yaml
kubectl scale statefulset server --replicas=1     # 只要一个实验 pod
kubectl wait --for=condition=Ready pod/server-0   # 等就绪

# 拷贝实验代码进 pod(拷到 /vllm-workspace/profiler-lab)
tar -C profiler-lab -cf - . | kubectl exec -i server-0 -- \
    tar -xf - -C /vllm-workspace/profiler-lab

kubectl exec -it server-0 -- bash    # 登录 pod
cd /vllm-workspace/profiler-lab
python3 01_basic.py                  # 逐个运行,trace 落在当前目录
```

环境注记:pod 能看到 224 个 CPU 核,torch 默认把 intra-op 线程开满——小矩阵
的 CPU 算子耗时里,线程同步开销占了不小比例。**算子耗时是环境属性(线程数/
频率),实验结论要从结构里读,不要把数字搬到别的环境**。

实验编号与脚本文件名一致(01、02、03、05 各有独立小节;06、07 分别由 4.5、
2.1 的〔脚本〕标记引用,不在此列)。

### 实验 1:基础——谁最热(`01_basic.py`)

对一个两层 MLP forward 10 次抓取,pod 实测输出(节选):

```
Name               Self CPU %   CPU total %   # of Calls
aten::linear          0.02%        79.45%           20
aten::addmm          55.32%        79.37%           20
aten::copy_          24.04%        24.04%           20
aten::relu            0.02%        20.55%           10
aten::clamp_min      20.53%        20.53%           10
```

观察点:① 20 次 `addmm` 对应 10 次 forward × 2 层 Linear,结构对不对一眼可见;
② `linear` self 只有 0.02% 但 total 有 79.45%——高 total/低 self 说明它是壳,
真正的活在下层算子里(见 1.3)。

### 实验 2:阶段标注——一步之内各占多少(`02_record_function.py`)

用 `record_function("Batch-Assembly"/"Forward"/"Sampler")` 模仿一个推理引擎的
step(调度/计算/采样),pod 实测输出(节选):

```
Name               Self CPU %   CPU total %   # of Calls
Forward              0.26%        99.21%           5
Batch-Assembly       0.10%         0.43%           5
Sampler              0.08%         0.36%           5
```

观察点:聚合表里直接出现了自定义区间行,"这一步里调度/计算/采样各占多少"
不需要读时间轴就能回答——本例 Forward 计算占 99%,调度和采样合计不足 1%。

### 实验 3:schedule 按步抓取(`03_schedule_stack.py`)

`wait=1, warmup=1, active=3` 跑 5 轮:落盘的 trace 只含稳定后的 3 轮
(`trace-03-step5.json` 一份文件 = 一个完整的 active 窗口),验证 4.3 的机制。

`with_stack=True` 在 pod 里的实测,顺带演示"可用性因构建而异":

- **Python 栈事件正常**:trace 里有 205 个 `cat=python_function` 的区间事件
  (`03_schedule_stack.py(51): <module>` → `torch/profiler/profiler.py(894):
  step` → ...),Perfetto 里可以展开完整的 Python 调用栈
- **但 `export_stacks()` 落盘为空**:它依赖算子事件上的 `Call stack` 参数,
  这个构建没生成——读 `torch/autograd/profiler_util.py` 的 `export_stacks`
  实现可确认:只写 `evt.stack` 非空的事件
- 对照:本地 2.14 CPU-only wheel 是**连 `python_function` 事件都没有**。两种
  构建、两种失效方式,结论相同——**用之前先验**:抓一份 trace 搜
  `python_function`,有则 Python tracer 正常,栈在时间轴上看;没有则
  `with_stack` 整个不生效

### 实验 5:执行形态对照——`cpu_op` 事件的两副面孔(`05_scenarios.py`)

同一个形状的矩阵乘(512×2048 @ 2048×2048),同一脚本里分别用 CPU 张量和
GPU 张量各跑一遍,直接对照:

```
========== CPU 张量 ==========
Name        Self CPU    CPU time avg   # of Calls
aten::mm    128.282ms     12.829ms          10
aten::t     174.301us     34.542us          10

========== GPU 张量(同一个形状) ==========
Name               Self CPU    Self CUDA   CUDA time avg   # of Calls
aten::mm            185.778us   795.479us    87.541us           10
cuLaunchKernelEx     79.005us       0           0                10
aten::t              21.725us       0           0                10
```

观察点:

1. **CPU 张量**:`aten::mm` 每次 **12.8ms**,事件耗时 = 计算本身
2. **GPU 张量**:`aten::mm` 每次 CPU 侧只剩 **~19µs self**(发射手续,表里连
   `cuLaunchKernelEx` 都单独成行,7.9µs/次),计算是 GPU 轨道上 ~79.5µs 的
   kernel——**一次调用落在哪种执行场景,决定了 `cpu_op` 事件数字的含义**
   (见 1.2 的形态表)
3. **`aten::t` 两侧都只有几十 µs**:元数据形态,无 kernel、无计算

## 6. 常见坑

- **`with_stack`/`export_stacks` 的可用性因构建而异**(见实验 3 的实测):
  本地 CPU wheel 连 `python_function` 事件都没有;pod 的构建有 Python 栈
  事件、但 `export_stacks` 仍落盘为空。验证方式:抓一份 trace 搜
  `python_function`
- **抓 GPU 事件别忘了 `ProfilerActivity.CUDA`**,只写 CPU 时 GPU 时间列为 0
- **退出 profile 前先 `torch.cuda.synchronize()`**,否则在飞的 kernel 会截断
  在 trace 右边界
- **先预热再抓**(几轮不记或手动跑几步),把 lazy init / autotune 滤掉
- **不要无限期开着**:trace 文件无界增长,聚合也变慢;限定 step 数,抓完即停
- trace 文件可能很大(尤其多进程多卡),`row_limit` 控制表格、按需 `export`
- **跨 CPU/GPU 轨道不要解读微秒级的先后关系**(时钟对齐误差,见 3.3),
  毫秒级才可靠
