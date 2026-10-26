# vLLM Profiling 实验:抓 trace、读 trace、实测

vLLM 的 profiling 回答两个问题:**一个 engine step 的时间花在哪**(GEMM?attention?CPU 调度?),
以及 **GPU 有没有在闲着**。本文聚焦实验本身:profiler 怎么接进 vLLM、怎么抓、怎么读,以及在 Qwen3-8B 上的实测。

- **原理另文讲**:engine step 是什么、prefill 和 decode 为什么能放进同一个 step、attention 怎么处理两类请求,见 [step.md](step.md)。
  本文 §1 只给出读 trace 必需的一页版。
- 底层工具是 [pytorch-profiling.md](pytorch-profiling.md) 讲的 `torch.profiler` + CUPTI;CUDA Graph 对 trace 的影响见 [graph.md](graph.md)。
- 配套脚本在 `vllm-lab/`(pod 里在 `/vllm-workspace/vllm-lab/`)。

**约定**:带"实测"的数字来自本环境的 trace;"推导/估算"是用实测数据和模型尺寸算出来的;"推测"没有验证;
标"未实测"的内容只来自官方文档或源码。

| | |
|---|---|
| 硬件 | 1 × B300 SXM6(TP=1) |
| 软件 | vLLM 0.19.2rc1.dev134+cu130,torch 2.11.0+cu130 |
| 模型 | Qwen/Qwen3-8B,bf16;36 层,hidden 4096,32 个 Q head / 8 个 KV head |
| 配置 | `--max-model-len 8192`,`max_num_batched_tokens=8192`,chunked prefill 默认开,attention 后端 FlashInfer |
| 位置 | nuc 上 K8S 的 `server-0` pod(`n-server.yaml`) |

## 先看结论

| 问题 | 实测答案 | 详见 |
|---|---|---|
| prefill 与 decode 一步多久 | 3922-token prefill **43.5 ms**;decode **约 4.3 ms/步**,GPU 忙碌率约 97% | §5.1 |
| 并发变大,瓶颈怎么变 | C 从 1 到 256:GEMM 每步 2.94→3.93 ms(几乎不变),attention 每步 0.28→3.16 ms,占比 7%→39% | §5.2 |
| decode 受什么限制 | **memory-bound(显存带宽受限)**:GEMM 时间不随 batch 涨,大 GEMM 隐含带宽 4~6.5 TB/s,roofline 下限约为实测的一半 | §5.2 |
| CUDA Graph 值多少 | decode step:graph 3.86 ms,eager 15.58 ms(**4×**),eager 下 GPU 只有 26% 在忙 | §5.3 |
| profiler 选项的代价 | `with_stack` 是体积和 stop 耗时的大头:关掉后 trace 3.4→1.0 MB,stop 4.4→2.5 s | §5.4 |
| 最容易踩的坑 | prefix cache 让 prefill 消失;start/stop 之间没 step 得到空 trace | §6 |

## profiling 能提供什么(总览)

vLLM profiling = 在一个窗口内(§3.4),给 GPU worker 装一台"录像机":记录每个 engine step、每个 kernel、每次 CPU 调用的**发生时间和耗时**。
在此基础上,能回答下面这些问题:

| 你想知道 | 提供的数据 | 怎么得到 | 本文 |
|---|---|---|---|
| 窗口里有哪些 step、各是什么类型、各多久 | `execute_context_<prefill 请求数>(<token 数>)_generation_<decode 请求数>(<token 数>)` 标注,每个 step 一条,含起止时间 | trace + `02_analyze_trace.py` | §4、§5.1 |
| step 的时间花在哪类 kernel 上 | 每个 kernel 的名字、调用次数、总时间、平均时间;按 GEMM / Attention / Triton 融合 / KV 写入等归类 | 汇总表 `profiler_out_0.txt`;trace | §4.2、§5.1、§5.2 |
| GPU 有没有在闲着 | GPU busy%(step 窗口内 kernel 累计时长 / wall)、step 之间的空洞 | trace + `02_analyze_trace.py` | §5.1、§5.3 |
| CPU 是不是瓶颈 | `cudaLaunchKernel` / `cudaGraphLaunch` 次数、`cudaEventSynchronize` 等待、`cpu_op` 事件数 | 汇总表;trace | §5.3 |
| 是哪个 PyTorch 算子 / 哪行代码 / 什么 shape | 算子名(`aten::mm`)、Python 调用栈、张量 shape、显存、FLOPs | 可选开关 `with_stack` / `record_shapes` / `with_memory` / `with_flops`(§3.3) | §5.4(只测了体积开销) |
| 能不能从次数反推模型结构 | kernel 调用次数 = 层数 × 步数(36 × 31 = 1116 等) | 汇总表 | §4.2 |
| 实测离理论值有多远 | 隐含带宽(权重字节 ÷ kernel 时间)、roofline 下限与实测之比 | 汇总表 + 模型尺寸 + HBM 带宽 | §5.1、§5.2 |
| 某个优化有没有用 | 同一个窗口在优化前后的 kernel 构成与 step 耗时对比 | 两次抓取对比 | §5.3(CUDA Graph vs eager) |

**产物**:`rank<N>.*.pt.trace.json.gz`(每个 kernel / CPU 调用的明细,用 Perfetto 打开或脚本解析)、`profiler_out_<N>.txt`(按名字聚合的汇总表)、
`*.async_llm.*.pt.trace.json.gz`(API server 进程的 CPU trace,本文关了 stack 后基本为空)。换成 nsys 则是 `.nsys-rep`(§2.4,未实测)。

**它提供不了的**:
- **kernel 内部为什么慢**(寄存器、occupancy、访存模式):要换 Nsight Compute。
- **准确的性能数字**:profiler 本身有开销(§5.4 单请求慢 5~13%),benchmark 请关掉 profiler,或用 nsys / `vllm bench serve`。
- **按请求精确归因**:窗口里是这块 GPU 上发生的一切,多个请求共享 kernel;只能借 step 标注反推(§3.4)。
- **线上长期监控**:开销大、文件大;线上用 Prometheus 指标。
- **本文没覆盖的**:多卡通信(NCCL)的 kernel、MoE、混合 step 的实测、`record_shapes` / `with_memory` / `with_flops` 的实际输出内容(只测了它们对体积和耗时的影响)、nsys。

## 快速上手

```bash
cd /vllm-workspace/vllm-lab
./00_serve.sh qwen3-8b-nostack '"torch_profiler_with_stack":false'   # 起 server(带 profiler)
#   第一个参数是 tag:trace 落在 /vllm-workspace/vp/traces/<tag>/,日志是 /vllm-workspace/vp/serve-<tag>.log
#   GPU=<n> PORT=<p> 可指定 GPU 和端口;只会先停掉同一端口上的旧 server(默认 8000)
python3 01_profile_basic.py 4000 16        # §5.1 抓一次 trace(4000 in / 16 out)
python3 02_analyze_trace.py /vllm-workspace/vp/traces/qwen3-8b-nostack/rank0.*.pt.trace.json.gz   # §4.4 解析
python3 03_concurrent_decode.py 64         # §5.2 并发 decode(server 需带 max_iterations,见 §5.2)
GPU=1 PORT=8001 ./05_sweep_concurrency.sh qwen3-8b-sweep   # §5.2 并发扫描(自带 server,统一条件)
./04_option_overhead.sh                    # §5.4 profiler 选项开销
```

## 1. 读 trace 必备的 step 知识(一页版)

**engine step** 是 vLLM 引擎主循环的一圈:`schedule()` 调度 → `execute_model()` GPU forward → `sample_tokens()` 采样 →
`update_from_output()` 回写。profiler 里 `execute_context_*` 标注框住的是 forward 和采样,即**一个 step 的 GPU 部分**。
吞吐、延迟、profiler 的抓取范围,全都以 step 为刻度(详见 [step.md](step.md) §1)。

**标注格式**——读 trace 的第一件事,就是认出每个 step 是什么类型:

```
execute_context_<prefill 请求数>(<prefill token 数>)_generation_<decode 请求数>(<decode token 数>)
execute_context_1(3922)_generation_0(0)      1 个请求 prefill 3922 个 token(纯 prefill)
execute_context_0(0)_generation_64(64)       64 个请求各 decode 1 个 token(纯 decode)
execute_context_1(512)_generation_30(30)     混合 step:30 个 decode + 一块 512 的 prefill(举例,本文未抓到)
```

**两类 step 在 trace 里的样子**(数字是 §5 的实测):

| | 纯 prefill | 纯 decode |
|---|---|---|
| 这一步新算的 token | 几千(整个 prompt 或一块) | 每个请求 1 个 |
| 要读的历史 KV | 0(或前缀命中的部分) | 整个上下文 |
| 瓶颈 | 算力(GEMM 大矩阵乘) | 显存带宽(读权重 + 读 KV) |
| 单步耗时 | 43.5 ms(3922 token) | 3.9 ms(C=1)~ 8.1 ms(C=256),上下文约 530;C=1、上下文约 3 900 时 4.3 ms |
| attention kernel | `fmhaSm103a…PagedKvCausalP16Var` | `fmhaSm100f…PagedKvCausalP16Mul` |

**为什么能放进同一个 step**(结论,推导见 [step.md](step.md) §3、§4):

1. 调度器眼里没有"阶段":每个请求只是"让已算的 token 数追上总 token 数",prefill 和 decode 只是追赶的差距不同。
2. 逐 token 的算子(GEMM、FFN、norm)对所有请求的 token 拼成的序列**一次算完**,权重只读一遍——这是融合的主要收益。
3. attention 是唯一要区分请求的算子,靠元数据切回各请求;FlashInfer 后端把 decode 和 prefill 分成**两路 kernel**,共享同一个 KV cache。

**术语**:TTFT(首 token 时间)≈ prefill step 时长;TPOT(token 间隔)≈ decode step 时长;
chunked prefill = 长 prompt 切成多块、一块占一个 step。

## 2. profiler 的原理

### 2.1 三种工具,各管一段

| 工具 | 开销 | 看什么 | 本文 |
|---|---|---|---|
| **torch profiler** | 中等 | 算子 + kernel + 时间线,可带 stack/shape/memory | 实测 |
| **nsys**(`profiler: cuda`) | 低 | kernel 时间线、NVTX 标注、CUDA Graph 节点 | 读了源码,**未实测**(pod 里没有 nsys);简介见 §2.4 |
| **Triton Proton** | — | Triton kernel 归因 | 仅引用官方文档 |

官方文档的建议:torch profiler 信息丰富但**不适合测性能数字**,benchmark 用 nsys 这类低开销工具;
profiling 是给开发者用的,线上服务不要开。torch profiler 的事件来源(CPU 侧 RecordFunction、GPU 侧 CUPTI)见
[pytorch-profiling.md](pytorch-profiling.md) 第 3 章。

### 2.2 vLLM 怎么把 profiler 嵌进去

读 `vllm/config/profiler.py`、`vllm/profiler/wrapper.py`(0.19.2rc1)得到:

```
POST /start_profile     (entrypoints/serve/profile/api_router.py;官方文档称仅配置 --profiler-config 时才注册)
        │  engine client 转发
        ▼
各个 worker 进程:WorkerProfiler(抽象基类)
   ├─ TorchProfilerWrapper   profiler = "torch"  → torch.profiler.profile(...)
   └─ CudaProfilerWrapper    profiler = "cuda"   → cudaProfilerStart/Stop + NVTX range
```

### 2.3 五个机制

1. **每个 worker 每个 step 调一次 `step()`**:`delay_iterations`(推迟多少个 step 再开始)和
   `max_iterations`(抓多少个 step 后自动停)都靠这个计数。**这里的 iteration 就是 step.md §1.2 的 step**——
   不是请求数,也不是秒。`max_iterations=20` 抓的就是 20 个 step,抓到什么类型取决于那 20 步恰好是什么,
   所以 §5.2 要先等所有请求进入稳态 decode 再开抓。
2. **自动停 ≠ 收尾完成**:到 `max_iterations` 后 profiler 自己停了,但状态仍是 active,**仍需调 `/stop_profile`**。
3. **`warmup_iterations` / `wait_iterations` / `active_iterations`** 会构造 `torch.profiler.schedule`,
   把 profiler 自己的 warmup(跑但丢弃数据)放进来,避开 JIT/编译噪声。
4. **标注**:`annotate_context_manager` 在 torch 模式是 `torch.profiler.record_function`,
   在 cuda 模式是 `torch.cuda.nvtx.range`——同一套代码,两种工具各自看得见。`execute_context_*` 就是这么来的。
5. **产物**:每个 rank 一个 `rank<N>.<时间戳>.pt.trace.json.gz`;`torch_profiler_dump_cuda_time_total`
   (默认开)时,stop 还会写一张按 `self_cuda_time_total` 排序的汇总表 `profiler_out_<rank>.txt`,rank 0 同时打印到日志。
   另有 `<host>_<pid>.async_llm.*.trace.json.gz`,是 API server 进程(前端)的 CPU trace。

### 2.4 nsys(Nsight Systems)简介

**nsys 是什么**:NVIDIA 的系统级时间线 profiler,输出 `.nsys-rep`,用 Nsight Systems GUI 打开,或用命令行 `nsys stats` 看汇总。
它把 CPU 线程、CUDA API 调用、GPU 上的 kernel / memcpy、NVTX 标注放在**同一条时间线**上(这部分是通用知识)。
和 torch profiler 的分工:

| | torch profiler | nsys |
|---|---|---|
| 开销 | 中等(§5.4 实测单请求慢 5~13%) | 低,官方文档推荐用它测性能 |
| 擅长 | 算子名(`aten::mm` 等)、Python 调用栈、张量 shape、显存;trace 可编程解析 | 全局时间线、CPU 与 GPU 的重叠关系、多进程 / 多卡通信(NCCL)、NVTX 区间 |
| 输出 | `.pt.trace.json.gz`,Perfetto 打开 | `.nsys-rep`,Nsight Systems GUI 打开 |
| 本文 | 全部实验 | **未实测**(pod 里没有 `nsys`) |

**vLLM 里怎么接**(`CudaProfilerWrapper`,源码已核对):`profiler = "cuda"` 时,`/start_profile` 和 `/stop_profile` 对应
`cudaProfilerStart()` / `cudaProfilerStop()`,step 的标注用 `torch.cuda.nvtx.range`(torch 模式下是 `record_function`)。
所以 nsys 要用 `--capture-range=cudaProfilerApi` 让它**只在 start/stop 之间采集**;NVTX 区间会出现在时间线上
(推测名字与本文的 `execute_context_*` 一致,没有验证)。

**按官方文档的用法**(以下命令组合来自官方文档的描述,**未实际运行**):

```bash
# server:nsys 包住 vllm serve;spawn 方式官方文档推荐(fork 不推荐)
VLLM_WORKER_MULTIPROC_METHOD=spawn \
nsys profile -o vllm-nsys --trace-fork-before-exec=true --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end repeat \
  vllm serve Qwen/Qwen3-8B --profiler-config.profiler cuda
# 之后照常 curl /start_profile ... /stop_profile;repeat 表示每次 start/stop 生成一份报告

# 离线:在脚本前面加 nsys profile(同样带 --trace-fork-before-exec=true --cuda-graph-trace=node)

nsys stats vllm-nsys*.nsys-rep      # 命令行汇总,含 CUDA GPU kernel summary;或用 GUI 看时间线
```

要点:
- **`--cuda-graph-trace=node`**:默认 CUDA Graph 会被当成一个整体;加上它才能看到图里每个 kernel
  (torch profiler 在本文的实验里不需要这个,直接就能看到,见 step.md §5.2)。
- 采集范围由 `/start_profile` ~ `/stop_profile` 控制,所以 §3 的"先 warmup、再 start、抓少量 step"的做法同样适用。
- 本环境要用得先装 nsys(pod 里没有;安装方式没有验证)。

**什么时候该用 nsys 而不是 torch profiler**:要看**不被 profiler 扰动的真实时间线**(例如核对 §5.3 里 eager 模式的倍数中 profiler 自己占了多少)、
**多卡通信与计算的重叠**(TP / EP 下 NCCL kernel 在哪、有没有被盖住)、**CPU 线程之间的等待**。
要看**具体是哪个 `aten::` 算子、哪行 Python 调用栈、张量 shape**,还是 torch profiler。

## 3. 怎么抓

### 3.1 启动 server

```bash
vllm serve Qwen/Qwen3-8B \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"/vllm-workspace/vp/traces/qwen3-8b-nostack","torch_profiler_with_stack":false}'
```

`--profiler-config` 需要 vLLM ≥ 0.13。nsys 模式用 `--profiler-config.profiler cuda`,并按官方文档设
`VLLM_WORKER_MULTIPROC_METHOD=spawn`、用 `nsys profile --capture-range=cudaProfilerApi ...` 包住 `vllm serve`(未实测,详见 §2.4)。

**trace 落在哪:`torch_profiler_dir` 指定的目录。** 上面这条命令跑完一次抓取,会得到(本文所有实验都是这样落盘的):

```
/vllm-workspace/vp/traces/qwen3-8b-nostack/
├── rank0.<时间戳>.pt.trace.json.gz                    worker 的 trace(每个 rank 一个)
├── profiler_out_0.txt                                 stop 时写出的 CUDA 时间汇总表(默认开)
└── <主机名>_<pid>.async_llm.<时间戳>.pt.trace.json.gz   API server 进程的 CPU trace
```

- **文件在 stop 时才写出**:`/start_profile` 之后目录里还没有东西,要等 `/stop_profile` 返回(或到 `max_iterations` 自动停)。
- 目录不存在会被自动创建(torch 的 trace handler 负责);`00_serve.sh` 里仍加了 `mkdir -p`。
- **相对路径会被转成绝对路径**(源码对 `torch_profiler_dir` 做了 `abspath` + `expanduser`),按 `vllm serve` 启动时的当前目录解析,建议直接写绝对路径。
- 多卡时所有 rank 写同一个目录,文件名带 rank(并行配置下还会带 dp/tp 之类的标签)。
- **目录在 pod 的容器文件系统里,不在 nuc 上**:`n-server.yaml` 里只有 HF 缓存(hostPath)和 `/dev/shm` 是挂载卷,
  `/vllm-workspace` 不是,所以 **pod 重建后 trace 会丢**(根据 yaml 的推断,没有专门测试重建)。
  重要的 trace 要及时拷出来——本文是用 `kubectl exec ... tar` 拷回 nuc 的 `vllm-lab/traces/`;
  要长期保留也可以把 `torch_profiler_dir` 指到持久卷。官方文档称支持 `gs://`、`s3://` 这类 URI 路径,
  但源码里汇总表 `profiler_out_*.txt` 遇到 URI 路径会跳过写入,URI 的情况没有实测。

### 3.2 配置字段(0.19.2rc1 实际支持的)

| 字段 | 默认 | 作用 |
|---|---|---|
| `torch_profiler_dir` | — | 必填,trace 输出目录 |
| `torch_profiler_with_stack` | **true** | 记录调用栈;**trace 体积的大头**(§5.4) |
| `torch_profiler_record_shapes` / `_with_memory` / `_with_flops` | false | 张量形状 / 显存 / FLOPs |
| `torch_profiler_use_gzip` | true | 输出 `.gz` |
| `torch_profiler_dump_cuda_time_total` | true | stop 时写汇总表 |
| `delay_iterations` / `max_iterations` | 0 / 0(不限) | 推迟 / 限制抓取的 step 数 |
| `warmup_iterations` / `active_iterations` / `wait_iterations` | 0 / 5 / 0 | torch schedule |
| `ignore_frontend` | false | 不抓 API server 进程;用 delay/max 时建议开,否则前端 trace 会抓全程 |

### 3.3 抓取流程:warmup → start → 请求 → stop

```bash
curl -X POST localhost:8000/start_profile
# ... 发少量请求 ...
curl -X POST localhost:8000/stop_profile     # 必须调用,且要等它返回
```

- `01_profile_basic.py` 固化了这个流程:先 3 次请求 warmup(预热每个 shape),再 start → 1 个请求 → stop。
- 要抓**稳态 decode**,用 `03_concurrent_decode.py`:先让 C 个请求全部进入 running,再 start,
  配合 `max_iterations` 只抓固定的 20 个 step。

### 3.4 抓取窗口:一个时间区间,或固定的几个 step

**profile 记录的是一个窗口内发生的一切。** 窗口默认是 `/start_profile` 到 `/stop_profile` 之间;也可以用 step 数限定(见下)。
窗口里有两种粒度的数据:

| 粒度 | 文件 | 内容 |
|---|---|---|
| 每一次调用 | `rank0.*.pt.trace.json.gz` | 每个 kernel 一条事件:名字、起始时间、耗时、所在 stream。本文一份 trace 里有 15 422 个 kernel 事件 |
| 聚合统计 | `profiler_out_0.txt` | 按 kernel 名聚合:调用次数、总时间、平均时间、占比(例如 `nvjet_…192x8…` 1116 次、共 39.2 ms、平均 35.2 µs) |

要"某个窗口内所有 kernel 的调用次数和时间",直接看聚合表;要自己统计(只看某个 step、某类 kernel),就解析 trace(`02_analyze_trace.py`)。

需要注意:

1. **窗口里是这块 GPU 上发生的一切,不是某个请求。** 多个请求并发时,它们的 kernel 混在一起;混合 step 里多个请求共享同一批 kernel,没法精确拆开。
   要按请求归因,只能借助 step 标注(`execute_context_*` 里有请求数和 token 数)反推。
2. **汇总表只列前 100 行**:源码里用的是 `key_averages().table(sort_by=...)` 的默认行数上限 100,调用次数很少的 kernel 可能不在表里;完整数据在 trace 的 JSON 里。
3. **汇总表是整个窗口的聚合,看不到先后顺序**;哪个 step、哪一层,要看 trace。
4. **每块 GPU(每个 rank)各自一份**,多卡时互不合并;本文是单卡,只有 `rank0`。
5. **窗口边界上的 kernel 可能不完整**(start 时已在跑的、stop 时还没结束的),所以要从 step 边界开始、并先 warmup。
6. **不只有 kernel**:同一个窗口里还有 CPU 算子(`aten::` 等)、CUDA runtime 调用、memcpy、memset 和 step 标注;读汇总表要分清 kernel 行和 CPU 行。
7. **CUDA Graph 里的 kernel 也算**:torch profiler 在 graph replay 下仍能记到每个 kernel,只是 CPU 侧没有对应的逐算子事件(step.md §5.2)。

**只抓固定的几个 step**——本文的并发实验就是这样做的。在 server 启动时配置(0.19.2rc1 里是启动配置项,不是请求参数):

```bash
./00_serve.sh qwen3-8b-graph '"torch_profiler_with_stack":false,"max_iterations":20,"ignore_frontend":true'
```

- `max_iterations=20`:抓满 20 个 step 后 profiler **自动停止**;`delay_iterations=N`:`/start_profile` 之后先跳过 N 个 step 再开始。
- `ignore_frontend=true`:不抓 API server 进程。源码注释说明:前端的 profiling 不按 step 计数,不加的话会一直抓到 stop,开销大。
- **到了 `max_iterations` 也必须调 `/stop_profile`**:自动停只是停止采集,状态仍是 active,需要 stop 来收尾落盘(§6 第 5 条)。
- **iteration 就是 engine step**(step.md §1.2),所以 `max_iterations=20` 抓到什么,取决于那 20 步恰好是什么类型。想抓稳态 decode,
  要先让请求都进入 running 再 start(`03_concurrent_decode.py` 用轮询 `/metrics` 的 `vllm:num_requests_running` / `vllm:num_requests_waiting` 做到这一点)。
- **step 数太少会得到空 trace**:start 和 stop 之间一个 step 都没有,得到的是 1.4 KB 的空文件(§6 第 3 条)。
- 另有 `warmup_iterations` / `wait_iterations` / `active_iterations`:只有 warmup 或 wait 大于 0 时才会构造 `torch.profiler.schedule`——
  wait 期间 profiler 完全关闭(零开销),warmup 期间在跑但数据丢弃(避开 JIT / 编译噪声),active 是真正记录的 step 数(默认 5)。这部分只读了源码,没有实测。

**为什么一般只抓几个 step**:trace 体积随 step 数线性增长(一个请求约 64 个 step 就有 1~3 MB,stop 要花几秒到几分钟);
profiler 本身有开销,抓得越久扰动越大;同类 step 的行为高度相似(稳态 decode 的 20 个 step 每步耗时只在 4.1~4.4 ms 之间浮动),抓更多信息增量很小。
通常的做法:先 warmup,再抓十几到几十个 step,足够看清一类 step 的构成。

## 4. 怎么读 trace:先聚合,再下钻

### 4.1 读图四步

1. **看标注,认出每个 step 的类型**(step.md §1.4):prefill、decode、还是混合?
2. **看 step 时长**:同类型 step 是否稳定?有没有异常长的?
3. **看 GPU busy% 和 step 间空洞**:busy% 低、空洞大 ⇒ CPU 拖后腿(step.md §5);busy% 高 ⇒ 瓶颈在 GPU 上,往下看 kernel。
4. **看 kernel 分类占比**:GEMM(读权重/算力)、Attention(读 KV)、Triton 融合、通信……对照 step.md §3.2、§3.3 判断瓶颈属于哪一种。

### 4.2 汇总表(`profiler_out_0.txt`)

下表摘自最早那次实验(1000-token prompt、31 个 decode step,即 §6 第 1 条的 prefix-cache 命中那次):

```
execute_context_0(0)_generation_1(1)   Self CUDA 121.867ms   101.09%   31 次
nvjet_sm103_tst_192x8_...              Self CUDA  38.529ms    31.96%   1116 次
nvjet_sm103_tst_64x8_..._splitK_TNT    Self CUDA  29.276ms    24.28%   2232 次
fmhaSm100fKernel_...PagedKvCausal      Self CUDA   9.315ms     7.73%   1116 次
```

- **第一行 101% 是标注本身**,不是 kernel:`gpu_user_annotation` 的窗口覆盖了窗口内所有 kernel,会和 kernel 行重复计数。读占比时跳过 `execute_context_*` 行。
- `nvjet_*`(cuBLASLt GEMM)、`fmha*`(attention)、`triton_*`(vLLM 编译出的融合 norm/激活/rope)是 Qwen3-8B 的三大类。
- **用调用次数反推结构**(36 层、共 32 个 step 的那份表):`1116 = 36 × 31`(只在 decode step 里出现的 kernel),`1152 = 36 × 32`(每个 step 每层一次,如 RMSNorm 融合、KV 写入),
  `32` = 每个 step 一次(lm_head、`argmax`、`_compute_slot_mapping_kernel`),`2264 = 2232 + 32`(splitK GEMM 与各自的归约 kernel 成对出现)。
- **同一个 kernel 名可能出现两行**(如 `triton_poi_fused_mul_silu_slice_1`,一行 1152 次、一行 36 次):前者是 kernel 行(汇总所有 step),
  后者是 CPU 算子行(prefill 里 eager 执行的 Triton launcher,其 CUDA 时间是挂在它名下的 kernel 时间)。两行不要相加。
- **CPU 行能看出的现象**:`cudaEventSynchronize` 的 Self CPU 占比高,说明 CPU 在等 GPU(GPU 是瓶颈);`cudaLaunchKernel` 只出现在 prefill 那个 eager 的 step,
  `aten::mm` 的次数 = prefill 的 144 个层内 GEMM + 32 次 lm_head,decode step 是 CUDA Graph replay,没有逐算子的 CPU 事件;
  `Pregraph bytecode`、`## Call CompiledFxGraph…`、`AOTDispatcher …` 是 torch.compile 的运行时标记。

### 4.3 Perfetto

`.json.gz` 直接拖进 <https://ui.perfetto.dev/>,不用解压。看三层:GPU stream 上的 `execute_context_*`
标注条 → 条内的 kernel → CPU 线程上的 `cudaGraphLaunch` / 算子。`vllm-lab/traces/` 有代表性的 trace(§5.5)。

### 4.4 解析脚本 `02_analyze_trace.py`

stdlib 写的,无额外依赖,把 §4.1 的四步自动化,输出三块:

1. **按 step 类型聚合**:`wall`(标注时长)、`busy%`(窗口内 kernel 累计时长 / wall)、kernel 数;
2. **step 之间的 GPU 空洞**:相邻两个 step 标注之间的间隔;
3. **kernel 类别占比**:GEMM / Attention / KV 写入 / Triton fused / Memcpy ……(按 kernel 名关键字归类)。

加 `--row` 额外输出一行 TSV(最常见的 step 类型的 wall、busy、空洞、各类占比和每步耗时),`05_sweep_concurrency.sh` 靠它汇总。

**自己写分类时的一个坑**:`reshape_and_cache_flash_kernel`(写 KV cache)的名字里含 `flash`,
必须在判断 Attention 之前先匹配 `reshape_and_cache`,否则 KV 写入会被算进 Attention(约高估 2 个百分点)。

## 5. 实测

### 5.1 一个 prefill + 若干 decode(`01_profile_basic.py 4000 16`)

**设置**:server 带 `torch_profiler_with_stack=false`;脚本先用 3 个随机 prompt warmup,再 `start_profile` → 1 个请求(prompt ≈ 4000 token,
输出 16 token)→ `stop_profile`。标注显示这个请求的 prefill 是 3922 个 token(随机数串换算成 token 的数量略有出入)。
产物是 `traces/t1_prefill4000_decode15.gz`;下面的 step 汇总由 `02_analyze_trace.py` 得到,逐 step 的 kernel 拆解来自对同一份 trace 的进一步统计。

**总览**:这个请求共 16 个 step = 1 个 prefill + 15 个 decode(step.md §1.4)。

| step 类型 | 次数 | wall | GPU busy | kernel 数 |
|---|---|---|---|---|
| `context_1(3922)_generation_0`(prefill) | 1 | **43.5 ms** | 93.9% | 426 |
| `context_0_generation_1`(decode) | 15 | **4.33 ms**(4.1~4.4) | 96.9% | 491 |

- 请求端到端 0.117 s(脚本计时),step 的 GPU 时间合计 ≈ 43.5 + 15 × 4.33 ≈ 108 ms,所以约 92% 是 GPU 在算,
  剩下约 9 ms 是 HTTP、tokenize、detokenize 等前后端开销(推导)。
- decode step 之间的 GPU 空洞中位数 **0.031 ms**(最大 0.037 ms),约占一个 step 的 0.7%;prefill 到第一个 decode 之间也没有明显断档。
- 整段 trace 的 kernel 时间占比:GEMM 75.4%、Attention 11.3%、Triton 融合 10.1%、KV 写入 2.2%。

下面把两类 step 分别拆开看(decode 取第 5 个 step 为例)。

#### A. prefill step(43.5 ms):算力受限,GEMM 是主角

| 类别 | kernel 数 | 时间 | 占 wall |
|---|---|---|---|
| GEMM | 146 | 31.1 ms | 71.6% |
| Attention | 36 | 4.58 ms | 10.5% |
| Triton 融合(norm / SiLU×mul 等) | 181 | 4.25 ms | 9.8% |
| KV 写入 | 36 | 0.80 ms | 1.8% |
| 其余(elementwise、memcpy) | 27 | 0.07 ms | 0.2% |
| GPU 空闲(kernel 之间的缝) | — | 2.7 ms | 6.1% |

每层有 4 个 GEMM(36 层 × 4 = 144,另有 lm_head 等)。模型每层的权重矩阵(由 `config.json` 推导):
QKV `4096×6144`、o_proj `4096×4096`、gate_up `4096×24576`、down `12288×4096`,36 层合计 **6.95 B** 参数。
prefill 的 3922 个 token 过一遍,计算量 ≈ 2 × 6.95 B × 3922 ≈ **54.5 TFLOP**;GEMM kernel 总时长 31.1 ms,
折合约 **1.75 PFLOP/s**——量级上已是算力受限的区间(没有查 B300 的官方峰值,不做"利用率百分之几"的判断)。

**把 kernel 对应到具体的投影(推导)**:四个 GEMM 的计算量比是 gate_up : down : QKV : o_proj ≈ 6 : 3 : 1.5 : 1。
如果各 kernel 效率相近,单次耗时应约 443 : 221 : 110 : 74 µs。实测:

| kernel(prefill) | 次数/步 | 平均 | 对应(推导) |
|---|---|---|---|
| `nvjet_…128x256…` | 36 | 443 µs | gate_up |
| `nvjet_…256x224…` | 72 | 151 µs | down 与 o_proj 共用同一个 kernel(两者平均 (221+74)/2 ≈ 148 µs ✓) |
| `nvjet_…128x192…` | 36 | 114.5 µs | QKV |

Attention 是 `fmhaSm103a…PagedKvCausalP16Var…`,36 次、每次约 127 µs,占 4.58 ms(10.5%)。
整个 prefill 吞吐约 **90 000 token/s**(单请求,只算 GPU 时间)。

#### B. decode step(4.33 ms):带宽受限,权重读取是主角

| 类别 | kernel 数 | 时间 | 占 wall |
|---|---|---|---|
| GEMM | 218 | 3.14 ms | 72.4% |
| Attention | 36 | 0.484 ms | 11.2% |
| Triton 融合 | 181 | 0.426 ms | 9.8% |
| KV 写入 | 36 | 0.103 ms | 2.4% |
| 其余 | 20 | 0.05 ms | 1.1% |
| GPU 空闲 | — | 0.13 ms | 3.1% |

**decode 和 prefill 用的是完全不同的 GEMM kernel**(cuBLASLt 按 M 的大小选实现):prefill 是 `128x256`、`256x224` 这类大 tile,
decode 是 `192x8`、`64x8` 这类 M 方向只有 8 的小 tile。decode 每层的 4 个 GEMM,按**一层内 kernel 的先后顺序**可以认出:

| kernel(decode) | 次数/步 | 平均 | 对应 | 权重大小 | 隐含带宽(推导) |
|---|---|---|---|---|---|
| `nvjet_…64x8_64x16_4x1_v_bz_TNT` | 36 | 11.9 µs | QKV(在写 KV 和 attention 之前) | 50 MB | ≈ 4.2 TB/s |
| `nvjet_…192x8…_TNT` | 36 | 35.6 µs | gate_up(最大) | 201 MB | ≈ 5.7 TB/s |
| `nvjet_…64x8_64x16…splitK_TNT` | 72 | 14.1 µs | o_proj(attention 之后)与 down,各一次 | 34 MB + 101 MB | ≈ 4.8 TB/s |
| `cublasLt::splitKreduce_kernel` | 73 | 3.0 µs | 上面两个 splitK GEMM 的归约 | — | — |
| `nvjet_…192x8…splitK_TNT` | 1 | 192 µs | lm_head(每个 step 一次) | 1.25 GB | ≈ 6.5 TB/s |

- "隐含带宽" = 权重字节数 ÷ kernel 时间,没有计入激活的读写;大 GEMM 能到 4~6.5 TB/s,
  接近显存峰值(按 8 TB/s 估,峰值是手填的),说明 decode 的 GEMM 确实是在"读权重",也说明 kernel 实现得不错。
- 一层的 kernel 顺序(从 trace 里读到,decode):QKV GEMM → 两个 Triton 融合 kernel(推测是 q/k 的 norm 与 RoPE,没有核对)→
  `reshape_and_cache_flash`(写 KV,2.5 µs)→ `fmha`(attention,约 13.4 µs)→ o_proj GEMM + splitK 归约 → 融合的 add+RMSNorm → FFN……
  这与 step.md §2.1 的 ①~⑩ 一致。
- **decode 的 GEMM 下限**:每步要读的权重 = 层内 6.95 B × 2 B + lm_head 1.25 GB ≈ 15.1 GB(embedding 表只读一行,不计),
  按 8 TB/s ≈ 1.9 ms;实测 C=1 时 GEMM ≈ 2.94 ms/步(含归约和 lm_head,§5.2),约为下限的 64%。只用来判断"量级对不对"。
- **attention 反而没跑满带宽**:这个请求上下文约 3 930 token,每层每个 token 的 KV = 2 × 8 × 128 × 2 B = 4 096 B,
  一层要读约 16 MB,而 attention kernel 用了 13.4 µs,折合只有约 **1.2 TB/s**——远低于 GEMM 的 4~6 TB/s(推导)。
  单请求时只有 8 个 KV head 可并行,看起来是并行度不够(推测,没有核对 kernel 的划分)。这也是 §5.2 里 batch 变大后 attention 才变得显著的原因之一。

#### 这一节说明了什么

1. **一个 step 的 GPU 时间可以拆成"逐层 4 个 GEMM + 1 个 attention + 几个小 kernel"**,并且能用调用次数(36、72、144 …)和 kernel 顺序反推到具体算子。
2. **prefill 是算力受限**(GEMM 约 1.75 PFLOP/s),**decode 是带宽受限**(GEMM 读权重约 4~6.5 TB/s),两者用不同的 GEMM kernel。
3. **CPU 调度基本被盖住**:decode step 之间空洞只有约 30 µs,GPU busy 约 97%;端到端里 GPU 约占 92%。
4. 这里只有 C=1。并发变大后 GEMM 几乎不变、attention 增长(§5.2)。

### 5.2 并发 decode:瓶颈如何随 batch 迁移(`05_sweep_concurrency.sh`)

**复现**(一条命令,自带 server;所有并发度统一条件):

```bash
GPU=1 PORT=8001 ./05_sweep_concurrency.sh qwen3-8b-sweep 1 16 64 128 256
```

每个并发度 C:先用同样的并发度 warmup 2 轮,轮询 `/metrics` 等 C 个请求全部 running,再抓 20 个 decode step
(`max_iterations=20`);prompt 512、输出 512,故上下文约 520~540。server 带 `with_stack=false`、`ignore_frontend=true`。
各 C 的 trace 存档在 `traces/sweep/`。

| 并发 C | step wall | GPU busy | step 间空洞 | GEMM(每步 / 占比) | Attention(每步 / 占比) | 隐含吞吐¹ |
|---|---|---|---|---|---|---|
| 1 | 3.86 ms | 97.0% | 31 µs | 2.94 ms / 78.1% | 0.28 ms / 7.4% | 259 tok/s |
| 16 | 4.16 ms | 95.7% | 37 µs | 3.05 ms / 75.8% | 0.41 ms / 10.2% | 3 850 tok/s |
| 64 | 4.99 ms | 96.7% | 62 µs | 3.26 ms / 66.2% | 1.02 ms / 20.8% | 12 800 tok/s |
| 128 | 5.85 ms | 97.4% | 99 µs | 3.38 ms / 58.1% | 1.73 ms / 29.7% | 21 900 tok/s |
| 256 | 8.06 ms | 97.2% | 179 µs | 3.93 ms / 49.0% | 3.16 ms / 39.4% | 31 800 tok/s |

¹ = C / step wall,**只是 GPU 侧上限**,不含 prefill、调度、detokenize,别当 benchmark 用。
另外 KV 写入每步约 0.09 → 0.12 ms(占 1.5%~2.5%),Triton 融合占 7%~10%,未列入表中。

读法(原理见 step.md §3.2、§3.3):

- **GEMM 每步绝对时间几乎不变**(2.94 ms → 3.93 ms,只涨 1.34 倍,而计算量涨了 256 倍):decode 的 GEMM 在读权重,
  batch 变大只是把读来的权重多用几遍,所以**吞吐近似随 C 线性涨**(C 涨 256 倍,隐含吞吐涨约 123 倍)。
- **Attention 每步从 0.28 ms 涨到 3.16 ms**(11.3 倍),占比从 7.4% 涨到 39.4%:它读每个请求的 KV,成本正比于 batch × 上下文。
  C=256 时 attention(3.16 ms)已接近 GEMM(3.93 ms)。
- step 间空洞随 C 涨(31 → 179 µs):每步 CPU 侧的调度/输入准备随 batch 增长,但 C=256 也只占 step 的 2.2%;GPU busy 始终在 95.7%~97.4%。

#### 用 roofline 估算验证:decode 是 memory-bound

> **结论先行:decode 是 memory-bound(受显存带宽限制),不是 compute-bound。** 它的时间由"每步必须从 HBM 读多少字节"决定,
> 而不是"要做多少次乘加"。这一小节用模型尺寸和 HBM 带宽估算出 decode 每步的时间下限,再与实测对照。

**估算公式**(roofline 式,给的是**下限**):

```
step 时间 ≳ ( 权重字节 + KV 读取字节 ) / HBM 带宽

权重字节  = 参数量 × 每参数字节数      (所有层的权重 + lm_head;embedding 表只读一行,不计)
KV 读取   = 并发数 C × 上下文长度 × 每 token 的 KV 大小
```

Qwen3-8B(bf16)代入:权重 = 层内 6.95 B × 2 B + lm_head 1.25 GB ≈ **15.1 GB**;
每 token 的 KV = 36 层 × 2 × 8 个 KV head × 128 × 2 B = **144 KiB**(step.md §2.2);
HBM 带宽按 **8 TB/s** 估(手填的峰值,没有查 B300 的官方规格)。上下文取约 530 token(与上面的实验一致):

| 并发 C | 权重 | KV 读取 | 估算下限 | 实测 step | 下限 / 实测 |
|---|---|---|---|---|---|
| 1 | 15.1 GB | 0.08 GB | 1.9 ms | 3.86 ms | 49% |
| 16 | 15.1 GB | 1.25 GB | 2.0 ms | 4.16 ms | 49% |
| 64 | 15.1 GB | 5.0 GB | 2.5 ms | 4.99 ms | 50% |
| 128 | 15.1 GB | 10.0 GB | 3.1 ms | 5.85 ms | 54% |
| 256 | 15.1 GB | 20.0 GB | 4.4 ms | 8.06 ms | 54% |

**为什么说这是 memory-bound 的证据**(前三条是实测,后三条是推导):

1. **GEMM 时间几乎不随 batch 变。** C 涨 256 倍、计算量涨 256 倍,GEMM 每步只从 2.94 ms 涨到 3.93 ms(1.34 倍)。
   如果受算力限制,时间应当近似正比于计算量。时间不涨,说明瓶颈是"读权重"。
2. **大 GEMM 的隐含带宽接近显存峰值**(§5.1):gate_up 约 5.7 TB/s,lm_head 约 6.5 TB/s(8 TB/s 为估算峰值)。
3. **随 C 增大,KV 读取从可忽略涨到比权重还大**,step 时间跟着涨,趋势与估算下限一致(估算下限 1.9 → 4.4 ms,实测 3.86 → 8.06 ms)。
4. **attention 的隐含 KV 读取带宽随 batch 上升(推导)**:attention 每步要读的 KV 字节数 ÷ attention 每步耗时:

   | C | 1 | 16 | 64 | 128 | 256 |
   |---|---|---|---|---|---|
   | 隐含 KV 带宽 | 0.28 TB/s | 3.0 TB/s | 4.9 TB/s | 5.8 TB/s | 6.3 TB/s |

   大 batch 时 attention 也接近显存带宽(也是 memory-bound);C=1 时只有 0.28 TB/s,远没跑满——KV 只有约 78 MB,
   每层 attention 约 8 µs 的耗时更像是固定开销与并行度不足(推测),这也是 C 小时 attention 占比很低的原因。
5. **算术强度太低(推导)**:一次 GEMM 对 M 个 token,计算量 ≈ 2·M·P、读的权重 ≈ 2·P 字节,算术强度 ≈ M FLOP/字节。
   decode 的 M 就是并发数,远低于 GPU 的"算力/带宽比"(几百 FLOP/字节)。
6. **反过来看 prefill**:同一个模型的 prefill(M ≈ 3922)GEMM 达到约 1.75 PFLOP/s,是算力受限,而且用的是完全不同的 GEMM kernel(§5.1)。
   同样的权重,M 小就受带宽限制,M 大就受算力限制,这就是 prefill 与 decode 的本质差别(step.md §3.2)。

**怎么用这个估算**:实测约是下限的 2 倍(下限/实测 ≈ 49%~54%)。这个"差"来自:实际带宽达不到峰值(§5.1 实测 4~6.5 TB/s,约为 8 TB/s 的 50%~80%)、
norm / RoPE / SiLU 等 Triton 融合 kernel(7%~10%)、KV 写入与采样、step 间的小空洞(1%~3%),以及小 batch 时 attention 跑不满带宽。
所以更实用的用法是:**算出下限,乘一个经验系数(本次约 1.5~2)当预期值**;实测远超这个范围,才值得进一步 profile。

**什么时候会不再 memory-bound(估算)**:GEMM 的"读权重时间 = 计算时间"的交叉点在 M ≈ 算力 ÷ 带宽。
用本文实测的 prefill 算力(约 1.75 PFLOP/s)和 8 TB/s 估:M ≈ 1.75e15 / 8e12 ≈ **200 个 token 左右**。
C=256 时 GEMM 的计算量约 3.9 TFLOP,折合约 2.2 ms,小于读字节的 4.4 ms,所以本文最大并发仍是带宽受限;
但再往上,就不能只用带宽估了。这个交叉点用的两个数都是实测或手填的,不是官方规格。

**估算会失效的情形**:prefill(要用 `2 × 参数量 × token 数 ÷ 算力` 估);MoE(每步只读被激活专家的权重,取决于 batch 覆盖了多少专家);
多卡 TP(权重和 KV 按 TP 分摊,但要加通信);KV 量化、投机解码、前缀缓存(改变"每步读多少字节"或"每步出多少 token")。

### 5.3 CUDA Graph vs eager(`--enforce-eager`)

复现:`./00_serve.sh qwen3-8b-eager '"torch_profiler_with_stack":false,"max_iterations":20,"ignore_frontend":true' --enforce-eager`,
再跑 `03_concurrent_decode.py 1 512 512` 和 `... 64 512 512`。graph 一行取自 §5.2 的扫描,eager 一行来自更早的一次独立运行(同样的 512/512、20 个 step)。

| | C | step wall | GPU busy | step 间空洞 | CPU 侧 |
|---|---|---|---|---|---|
| CUDA Graph | 1 | **3.86 ms** | 97.0% | 31 µs | 一次 graph launch |
| eager | 1 | **15.58 ms**(4.0×) | **26.0%** | 597 µs | 约 267 次 `cudaLaunchKernel` + 73 次 `cudaLaunchKernelExC` / step |
| CUDA Graph | 64 | 4.99 ms | 96.7% | 62 µs | — |
| eager | 64 | 16.26 ms(3.3×) | 31.5% | 1331 µs | — |

eager 下 **GPU 74% 的时间在等 CPU 逐个下单**。`cpu_op` 事件数也说明问题:eager 20 个 step 有 58 200 个
(≈ 2 900/step),graph 模式 16 个 step 总共才 4 125 个。
注意:profiler 本身会放大 eager 下的 CPU 开销,所以这里的 4× 是**带 profiler 时**的倍数,不能直接当线上加速比。

### 5.4 profiler 选项的开销(`04_option_overhead.sh`)

每种配置重启 server,抓同一个请求(1000 in / 64 out)。请求耗时对比的是同配置下 warmup 最后一次请求(0.259 s)与被抓的请求。

| 配置 | trace.gz | `/stop_profile` 耗时 | 被抓请求耗时 |
|---|---|---|---|
| 默认(stack **开**) | 3.4 MB(+前端 0.57 MB) | 4.4 s | 0.294 s(+13%) |
| `with_stack=false` | **1.0 MB** | **2.5 s** | 0.271 s(+5%) |
| 默认 + shapes + memory + flops | 3.4 MB | 4.7 s | 0.290 s(+12%) |

- **`with_stack` 是体积和 stop 耗时的最大贡献者**:关掉后 trace 缩到约 1/3.4,stop 快近一半。不需要 Python 调用栈时先关它。
- 第三行是在默认(stack 开)基础上叠加的,只能说"叠加 shapes/memory/flops 几乎没再增加体积,stop 多 0.3 s";
  **没有单独测"stack 关 + shapes 开"**。
- 每组只测一次、请求只有几十 ms,百分比有抖动,看量级即可。
- 官方文档提到的 `torch_profiler_activities`(只抓 CUDA 以减小体积)本版本**不存在**:传入会在 pydantic 校验处报 `Unexpected keyword argument`(§6)。

### 5.5 产物清单

`vllm-lab/traces/`(nuc 上,可直接用 Perfetto 打开):

| 文件 | 内容 |
|---|---|
| `t1_prefill4000_decode15.gz` | §5.1:一次 3922-token prefill + 15 个 decode |
| `t1_profiler_out_0.txt` | §5.1 同次实验的汇总表(`stop` 时写出) |
| `sweep/C{1,16,64,128,256}.pt.trace.json.gz` | §5.2:CUDA Graph,各并发度各 20 个稳态 decode step |
| `t3_eager_C1.gz` | §5.3:eager,单请求 20 个 decode step |
| `t4_opt_default_withstack.gz` | §5.4:默认配置(stack 开)的 trace,3.4 MB |

---

## 6. 常见坑(本次都踩到或验证了)

1. **prefix cache 让 prefill 消失**:第一次实验用 1000 个 `hello ` 当 prompt,warmup 三次后 prefix cache 全命中,
   被抓的 step 是 `execute_context_1(9)`——只算了 9 个 token。**做 prefill 实验必须每次请求用不同 prompt**(或关 `--enable-prefix-caching`)。
2. **别用数字串凑 token 数**:Qwen 的 tokenizer 逐位切分数字,5 位随机数 ≈ 6 token 而不是 2 个。
   按 2 估算会得到约 12 000 token,超过 `max-model-len` 直接 HTTP 400。
3. **start 和 stop 之间没有 step = 空 trace**:C=64 第一次实验固定 sleep 了一段时间,请求在 sleep 期间就跑完了,
   start 紧接 stop,得到一个 1.4 KB 的空 trace。现在改成轮询 `/metrics` 的
   `vllm:num_requests_running/waiting`,确认进入稳态再抓。
4. **不 warmup 会抓到一次性开销**:第一个请求(0.63 s)比之后(0.13 s)慢约 5 倍,是一次性开销(没有逐项拆分);
   warmup 要用**同样的并发度与 shape**,让对应的 shape 都跑过。
5. **`max_iterations` 到了也要调 `/stop_profile`**,否则状态仍是 active;stop 会 flush 所有文件,要等它返回
   (§5.4 里 2.5~4.7 s,大 trace 可能是分钟级)。
6. **文档与版本不一致**:官方 latest 文档里的 `torch_profiler_activities`、`/start_profile` 请求体里的
   `delay_iterations` / `max_iterations` / `profile_prefix`,在 0.19.2rc1 里都没有——这版的 `/start_profile`
   不收请求体,delay/max 是启动时的配置项;汇总表文件名也是 `profiler_out_<rank>.txt`(新版是 `rank0.profiler_out.txt`)。
   **以实际运行版本的 `vllm/config/profiler.py` 为准。**
7. **汇总表里 `execute_context_*` 行的 CUDA 占比 >100%**:标注窗口与 kernel 重叠,读占比时要跳过。
8. **带 profiler 的耗时不能当性能数字**(§5.4:单请求就慢 5~13%)。要性能数字请关掉 profiler,或改用 nsys。
9. **trace 在容器里,pod 重建会丢**:`torch_profiler_dir` 默认写在容器文件系统上(`n-server.yaml` 没有为它挂卷),抓完要及时拷出来(§3.1)。
10. **`00_serve.sh` 会先停掉同一端口上的旧 server**(`pkill -f "vllm serve .*--port <PORT>"`,默认 8000):
    同一个容器里如果别人的 server 也跑在这个端口上会被一起停掉;要和别人的 server 并存,用 `GPU=<n> PORT=<p>` 换一块 GPU 和一个端口。
11. **kernel 分类的匹配顺序**:`reshape_and_cache_flash` 含 `flash`,要先于 Attention 的关键字匹配,否则 KV 写入会被算进 Attention(§4.4)。

---

## 7. 没做的事 / 下一步

- **混合 step**:本文只抓了纯 prefill 和纯 decode。验证 step.md §4 的办法:先让几十个请求稳定 decode,再插入一个长 prompt,
  抓几个 `context_1(…)_generation_N(N)` 的 step,看耗时与 kernel 构成(特别是 attention 是否每层两次 kernel launch)。
- **nsys**:pod 里没有 `nsys`,`profiler: cuda` 路径只读了源码。
- **多卡**:本文全是 TP=1,没有通信 kernel(NCCL)。`sn-tp8.yaml` 可以起 TP=8,trace 会多出 allreduce 和每个 rank 一份文件(文件名带 tp/dp 标签)。
- **MoE / 大模型**:节点 HF 缓存里有 DeepSeek-V3,可对照看 MoE 的 expert GEMM、dispatch/combine 通信。
- **投机解码**:`num_tokens_with_spec` 字段说明调度器为它预留了位置,让 decode 一步也能验证多个 token;本文没开。
- **eager 对比**只测了 C=1 和 C=64;`record_shapes` 等选项只测了开销,没有查看输出内容。

## 8. 参考

- vLLM 官方 Profiling 文档:<https://docs.vllm.ai/en/latest/contributing/profiling/>
- AMD:[Profiling Llama-4 inference with vLLM](https://rocm.docs.amd.com/projects/ai-developer-hub/en/v5.0/notebooks/gpu_dev_optimize/llama4_profiling_vllm.html)
- Perfetto UI:<https://ui.perfetto.dev/>
- 源码(pod 内 0.19.2rc1):`vllm/v1/engine/core.py`、`vllm/v1/core/sched/scheduler.py`、`vllm/v1/attention/backend.py`、
  `vllm/config/profiler.py`、`vllm/profiler/wrapper.py`、`vllm/entrypoints/serve/profile/api_router.py`
- 模型参数:`Qwen/Qwen3-8B` 的 `config.json`(36 层、hidden 4096、FFN 12288、32/8 个 Q/KV head、head_dim 128)
- 同目录:[step.md](step.md)(原理)、[pytorch-profiling.md](pytorch-profiling.md)、[graph.md](graph.md)
