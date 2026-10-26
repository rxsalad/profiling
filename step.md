# vLLM 的 engine step:prefill 和 decode 如何放进同一个 step

vLLM 把所有请求的工作切成一个个 **engine step**:每步调度一次、GPU 做一次 forward、采样一次。
一个 step 里可以同时有正在 prefill 的请求和正在 decode 的请求——它们的形状差得很远
(一个一步算几千个 token,一个一步只算 1 个 token;读 KV 的量相差几个数量级),
却能被**同一次 forward 统一处理**。本文讲清楚这是怎么做到的。

全文用同一个例子:**请求 P** 是新来的 prompt,3 个 token,还没有 KV;**请求 D** 在 decode,cache 里已有 100 个 KV,
这一步的输入是它上一步采样出的 1 个 token。它们被放进同一个 step:

```
P(3 个新 token,0 个历史 KV)     D(1 个新 token,100 个历史 KV)
        └────── 拼成 4 行 ──────┘
  逐 token 的算子(QKV 投影、FFN、norm…) → 对 [4, ·] 一次矩阵乘完成        ← 真正的融合
  attention                              → 按请求切开,decode 路 / prefill 路各一个 kernel,共享 KV cache
  最后                                   → 每个请求取最后一行去采样 → 产出 2 个新 token
```

**阅读路径**

| 章 | 回答的问题 |
|---|---|
| §1 | step 是什么?一个请求怎么被一圈一圈推进? |
| §2 | 一个 step 的 forward 里,GPU 对 token 做了什么?KV cache 是什么? |
| §3 | prefill 和 decode 到底有什么区别?为什么瓶颈不同? |
| §4 | 它们怎么被放进同一个 step、同一次 forward?(调度、拼接、逐层走读、矩阵计算、attention 两路 kernel) |
| §5 | CPU 和 GPU 怎么重叠?CUDA Graph 省了什么? |

怎么抓 trace、怎么读、实测数据见 [vllm-profiling.md](vllm-profiling.md)(本文引用的实测数字都来自那里)。
profiler 底层见 [pytorch-profiling.md](pytorch-profiling.md),CUDA Graph 见 [graph.md](graph.md)。

| | |
|---|---|
| 版本 | vLLM 0.19.2rc1.dev134+cu130,torch 2.11.0+cu130;源码结论都针对这个版本 |
| 模型 | Qwen/Qwen3-8B,bf16;36 层,hidden 4096,FFN 12288,32 个 Q head / 8 个 KV head,head_dim 128 |
| 配置 | 1 × B300,TP=1,`max_num_batched_tokens=8192`,chunked prefill 默认开,attention 后端 FlashInfer |

**依据的说明**:"源码"来自读 pod 内 vLLM 源码,"实测"来自 trace,"推导/估算"是算出来的,"概括"是对实现的归纳、没有逐行核对。

---

## 1. 请求与 engine step

### 1.1 全景

```
客户端 ──HTTP──▶ API server 进程(tokenize、detokenize、前端)
                      │
                      ▼
                EngineCore 进程:Scheduler(调度)+ Executor
                      │  每个 step 把"本步要算的 token"发给 worker
                      ▼
                Worker 进程(每张 GPU 一个):跑模型 forward、采样
```

(进程划分是对 vLLM V1 架构的概括;trace 目录里 `async_llm` 文件对应 API server 进程,`rank0` 文件对应 worker。)

### 1.2 一圈:engine step

`vllm/v1/engine/core.py` 的 `EngineCore.step()`(源码,已核对):

```
step():
  scheduler_output = scheduler.schedule()              ① 调度:这一步算哪些请求、各算多少 token
  future = executor.execute_model(scheduler_output)    ② forward:worker 跑一遍模型
  model_output = executor.sample_tokens(...)           ③ 采样:每个请求在最后一个位置出 1 个新 token
  scheduler.update_from_output(...)                    ④ 回写:追加 token、判断结束、释放 KV block
```

①④ 在 CPU,②③ 在 GPU。profiler 里的 `execute_context_*` 标注框住的是 ②③,即**一个 step 的 GPU 部分**。
吞吐、延迟、profiler 的抓取范围,全都以 step 为刻度。

### 1.3 为什么以 step 为单位:continuous batching

早期推理系统以**请求**为单位:凑一批、整批跑完、再接下一批,短请求要等长请求,GPU 在等。
vLLM 以 **step** 为单位:每个 step 开始前调度器都重新决定 batch 里有谁——新请求随时插进来,
刚结束的请求当场退出。所以**同一个 step 里,不同请求可以处在完全不同的阶段**。

### 1.4 一个请求的一生

用 [vllm-profiling.md](vllm-profiling.md) §5.1 的实测请求(prompt 3922 token,输出 16 token):

```
step 1    execute_context_1(3922)_generation_0(0)   prefill 一步吃完 3922 token,采样出第 1 个 token   43.5 ms
step 2    execute_context_0(0)_generation_1(1)      decode,出第 2 个 token                              4.3 ms
 ...
step 16   execute_context_0(0)_generation_1(1)      decode,出第 16 个 token,请求结束                    4.3 ms
```

- **16 个输出 token = 1 个 prefill step + 15 个 decode step**:prefill 的最后一个位置就会采样出第 1 个 token。
- **TTFT ≈ prefill step 时长**(加排队与前端开销),**TPOT ≈ decode step 时长**。4.3 ms/步 ⇒ 单请求约 230 token/s。
- 并发时,一个 step 同时推进很多请求:C=64 的标注是 `execute_context_0(0)_generation_64(64)`,
  **一个 step(4.99 ms)推进 64 个请求**——step 只从 3.86 ms 涨到 4.99 ms,产出却是 64 倍。

标注格式(读 trace 的第一件事,就是认出每个 step 是什么类型):

```
execute_context_<prefill 请求数>(<prefill token 数>)_generation_<decode 请求数>(<decode token 数>)
```

---

## 2. 一个 step 的 forward 里到底算什么

要理解 prefill 和 decode 为什么能放进同一次 forward,得先看清一层 Transformer 对 token 做什么。

### 2.1 一层的流程:哪些是"逐 token"的,哪些要看别的 token

设这一步有 M 个新 token(来自若干请求),隐藏维度 H,则每一层:

```
x: [M, H]
 ├─ ① RMSNorm                                     逐 token
 ├─ ② QKV 投影(GEMM:[M,H] × W)                  逐 token
 ├─ ③ RoPE(按每个 token 自己的位置旋转)          逐 token
 ├─ ④ 把新 token 的 k、v 写进 KV cache             逐 token(各写各的位置)
 ├─ ⑤ attention:q 去读 cache 里的 K、V            ★ 唯一需要"看别的 token"的算子
 ├─ ⑥ o_proj(GEMM)                               逐 token
 ├─ ⑦ 残差加 → ⑧ RMSNorm                          逐 token
 ├─ ⑨ FFN:gate/up GEMM → SiLU×mul → down GEMM     逐 token
 └─ ⑩ 残差加                                       逐 token
```

**"逐 token"的含义**:输出的每一行只依赖输入的对应那一行和权重,行与行之间没有关系。
所以 M 行放一起做一次 GEMM,与分成几组各做一次,**结果完全相同**——但权重只需要从显存读一遍。
这是 batching 提高效率的数学基础。

**attention(⑤)是唯一的例外**:一个 query 要和"该请求从头到现在"的所有 K、V 做点积。
而且**只在同一个请求内部**交互,请求之间互不可见。

### 2.2 KV cache:为什么要存,存什么

attention 里,第 t 个 token 要用到前面所有 token 的 K、V。如果每步都把前面的 token 重新算一遍,
代价随长度平方增长。KV cache 的做法:**每个 token 的 k、v 只算一次、写进 cache,之后的 step 直接读**。

- 每层、每个 token 存一份 K 和一份 V。**Qwen3-8B 每个 token 的 KV 大小(推导)**:
  36 层 × 2(K 和 V)× 8 个 KV head × 128 × 2 字节(bf16)= **147 456 B = 144 KiB**。
  一个 520 token 的上下文约 77 MB,256 个并发请求约 20 GB——比模型权重(≈16 GB)还大。
- 存放在**分页**的 block 里(PagedAttention),每个请求有一张 block 表,所以 KV 不要求物理连续。
- **每个 step 对每个新 token 做两件事**:④ 把它的 k、v **写**进 cache;⑤ attention 从 cache **读**该请求的全部历史 K、V。
  trace 里都能看到:`reshape_and_cache_flash_kernel`(写,每步 36 次,每层 1 次)和
  `unified_attention_with_output` → `fmha…PagedKvCausal`(读,每步 36 次)。

---

## 3. prefill 与 decode:同一件事的两个极端

### 3.1 调度器眼里没有"阶段"

`Scheduler.schedule()` 里有一段注释(源码原文):

> There's no "decoding phase" nor "prefill phase" in the scheduler. Each request just has the
> `num_computed_tokens` and `num_tokens_with_spec`. At each step, the scheduler tries to assign
> tokens to the requests so that each request's `num_computed_tokens` can catch up its
> `num_tokens_with_spec`.

每个请求只有两个数:`num_tokens`(prompt + 已生成的,一共多少 token)和 `num_computed_tokens`
(其中已算过、KV 已写入 cache 的有多少)。每个 step,调度器给请求分配 `num_new_tokens`,让后者去追前者:

| | 差距 | 这步分到的 token | 输入是什么 |
|---|---|---|---|
| 新来的长 prompt | 还差几千 | 一块,受预算限制 | prompt 的 token,全部已知,可并行 |
| 正在生成的请求 | 差 1 | 1 个 | 上一步刚采样出的那个 token,要等上一步采样完才知道 |

所以"prefill"和"decode"只是**同一个动作在不同差距下的叫法**。decode 每步只能前进 1 个 token,
是因为下一个 token 的值要等这一步采样完才知道(串行依赖);prompt 的 token 全部已知,所以能一步并行算完。

> **常见误解**:"prefill 先算 KV,decode 的 KV 已经存在,所以没法放一起"。
> 实际上 decode 的**历史** token 的 KV 在 cache 里,但这一步的**新 token 的 KV 还没算**——
> decode 每步也在写新 KV(KV cache 就是这样逐步增长的),和 prefill 走的是同一条路径(§2.2)。
> 反过来,prefill 也可能"已有 KV":前缀缓存命中的部分、chunked prefill 之前的块,都在 cache 里。

### 3.2 瓶颈不同:新算的 token 数 vs 要读的历史 KV

区分两者的不是"KV 有没有",而是**这一步新算多少 token、要读多少数据**:

| | 这一步新算的 token | 要读的历史 KV | 结果 |
|---|---|---|---|
| prefill(首块) | 几千 | 0 | 算得多、读得少,**算力受限**(compute-bound) |
| decode | 1 | 整个上下文 | 算得少、读得多,**显存带宽受限**(memory-bound) |
| 前缀命中的 prefill | 少 | 命中的部分 | 介于两者之间 |

前缀命中就是 vllm-profiling.md 第一次实验的 `execute_context_1(9)`:1000 个 token 里只算了 9 个新的,其余从 cache 读。

**为什么 decode 受带宽限制(推导)**:一次 GEMM 对 M 个 token,计算量 ≈ 2·M·P(P 为参数量),
要从显存读的权重 ≈ 2·P 字节(bf16),所以**算术强度 ≈ M FLOP/字节**。GPU 的算力/带宽比一般在几百
FLOP/字节量级(我没查 B300 的精确规格),M 远小于它时,算力用不满,时间由"读权重"决定。
decode 的 M 就是并发请求数,单请求 M=1;prefill 的 M 是几千,才进入算力受限区。

这解释了 vllm-profiling.md §5.2 的实测:并发从 1 涨到 256,GEMM 每步时间只从 2.94 ms 涨到 3.93 ms——M=256 时算术强度仍不高,
几乎还在"读权重"的时间里;而权重读一遍服务了 256 个 token,所以吞吐近似线性涨。
定量的 roofline 估算与实测对照见 vllm-profiling.md §5.2("用 roofline 估算验证:decode 是 memory-bound")。

### 3.3 attention 的读取量随 batch 线性增长

GEMM 读的是权重,和 batch 无关;**attention 读的是每个请求自己的 KV,所以随 batch × 上下文线性增长**。
估算 vllm-profiling.md §5.2 的 C=256(上下文约 530 token):KV 读取量 ≈ 530 × 144 KiB × 256 ≈ **20 GB/步**,
按 8 TB/s 显存带宽(手填的峰值)需要约 2.5 ms;实测 attention 是 3.16 ms/步,折合隐含 KV 读取带宽约 6.3 TB/s,量级吻合;随 batch 增大,这个隐含带宽从 C=1 的 0.28 TB/s 一路升到 6.3 TB/s
(vllm-profiling.md §5.2)。(C=1 时 attention 每步 0.28 ms,KV 只有约 78 MB,按同样的峰值只需 0.01 ms;每层约 8 µs 更像是固定开销与并行度不足,
这是推断,没有单独验证。)

结论:**batch 小时盯权重读取(GEMM),batch 大时盯 KV 读取(attention)。**

---

## 4. 混合 step:它们怎么被放进同一次 forward

有了前面的铺垫,融合是自然的结果:调度器不分阶段(§3.1),forward 里只有 attention 需要区分请求(§2.1)。
下面用 P、D 的例子,一步步走完。

### 4.1 调度与拼接

调度器给 P 分到 3 个 token,给 D 分到 1 个 token。所有请求的新 token **首尾相接,拼成一条一维序列**,
再附一份 per-batch 元数据 `CommonAttentionMetadata`(源码字段):

```
token 序列:   [ p0 p1 p2 | d0 ]          共 M = 4 个 token
位置:          0  1  2     100            每个 token 在各自请求里的位置
query_start_loc = [0, 3, 4]              P 的 token 在 [0,3),D 的在 [3,4)
seq_lens        = [3, 101]               算完这步后各请求的 KV 总长(D:100 历史 + 自己 1 个)
max_query_len   = 3                      这批里最长的 query
```

逐 token 的算子直接对整条序列算;attention 用元数据把序列切回各个请求,并通过 block table 找到各自的 KV。

### 4.2 逐层走读

每一层(对应 §2.1 的编号):

- **①②**:4 行一起做 RMSNorm 和 QKV 投影(一次 GEMM,M=4),得到 q、k、v 各 4 行。
- **③ RoPE**:按每个 token **自己的位置**旋转——p0/p1/p2 用 0/1/2,d0 用 100。同一次 GEMM 里的 token 位置可以完全不同。
- **④ 写 cache**:4 个 token 的 k、v 按 `slot_mapping` 写进各自请求的 block。写完:P 有 3 个 KV,D 有 101 个。
- **⑤ attention**:按请求分别算,请求之间互相看不到对方的 KV(矩阵怎么算见 §4.4,kernel 怎么分见 §4.5)。
  写 cache 发生在 attention **之前**,所以 P 的 attention 读得到自己刚写入的新 KV。
- **⑥~⑩**:o_proj、残差、norm、FFN 的 gate/up/down——全是 M=4 的 GEMM 或逐元素运算,4 行一起做,权重只读一遍。

**最后一步只取每个请求的最后一个位置去采样**:所有层算完得 `[4, H]` 的隐藏状态;
P 取 p2 那一行(采样出 P 的第 1 个输出 token,p0/p1 的输出丢弃),D 取 d0 那一行(采样出下一个 token),
这一步产出 2 个新 token。下一个 step,P 变成 decode 请求:cache 里有 3 个 KV,输入是刚采样的那个 token;D 的 cache 里有 101 个。

### 4.3 逐 token 的部分:真正的一个大矩阵乘

以 QKV 投影为例(hidden=4096,32 个 Q head + 8 个 K head + 8 个 V head,每个 128 维,共 48×128=6144):

```
X [4, 4096]  ×  W_qkv [4096, 6144]  =  [4, 6144]  →  拆成 q [4,32,128]、k [4,8,128]、v [4,8,128]
 ↑ 4 行 = p0 p1 p2 d0
```

P 和 D 的 token 在同一个矩阵的不同行里,一次乘完,权重只读一遍。o_proj 和 FFN 的三个 GEMM 同理。
**这是融合的主要收益**:decode 的 token"蹭"在 prefill 后面,共用同一次权重读取。

### 4.4 attention 的矩阵计算:为什么不能拼成一个大矩阵乘

**语义层:一条统一的因果规则。** 设请求 r 本步有 `q_len` 个新 token,算完后 KV 总长为 `seq_len`
(元数据里正好有这两个量)。第 j 个新 token(从 0 数)的绝对位置是 `seq_len − q_len + j`,
它能看到该请求所有位置 ≤ 自己的 key。三类情形只是这条规则的不同参数:

| 情形 | q_len 与 seq_len | 效果 |
|---|---|---|
| 从头 prefill(P) | `q_len = seq_len = 3` | 标准下三角因果 mask |
| decode(D) | `q_len = 1`,`seq_len = 101` | 位置是 100,看到全部 101 个 key,mask 退化成"全可见" |
| 带历史的 prefill 块(前缀命中、chunked 的第二块) | `q_len < seq_len` | 历史部分全可见,块内因果 |

所以从**语义**上说,prefill 和 decode 是同一个 attention,差别只在 `q_len` 和 `seq_len` 的比例。

**矩阵层:每个"请求 × head"是一个独立的小矩阵乘。** 数学是 `O = softmax(Q·Kᵀ/√d + mask)·V`,
对每个请求、每个 head 单独做。取其中一个 head(d=128):

```
请求 P(3 个 query,3 个 key):                    请求 D(1 个 query,101 个 key):
  Q_P [3,128] × K_Pᵀ [128,3] = S [3,3]           Q_D [1,128] × K_Dᵀ [128,101] = S [1,101]
  S 上三角置 -inf(因果 mask)                     无需 mask
  softmax 按行 → P [3,3]                          softmax → P [1,101]
  P [3,3] × V_P [3,128] = O [3,128]               P [1,101] × V_D [101,128] = O [1,128]

          k0  k1  k2                               q(d0) → k0 … k99(历史,从 cache 读)+ k100(自己,④刚写入)
     q0   ✓                                        共 101 个 (q,k) 对
     q1   ✓   ✓
     q2   ✓   ✓   ✓      共 6 个有效 (q,k) 对
```

两个矩阵乘的形状完全不同(3×3 对 1×101),**不能拼成一个稠密矩阵**:要拼就得补零到相同形状,白白多算,
还会算到不该看到的位置。

**那怎么"一起"算:把它们当成一批大小不一的小任务**(varlen / ragged batch;这是这类 kernel 的通用思路,没有读这两个 kernel 的内部实现):

- q 按 `query_start_loc` 紧凑打包成 `[4, 32, 128]`,**不补零**。
- K、V 在分页 cache 里,kernel 靠 block table 找到每个请求的 KV 在哪些 block。
  假设 block_size = 16(举例),D 的 101 个 KV 占 7 个 block,P 的 3 个占 1 个。
- 每个"请求 × head"(或再按 query 切块)是一个独立任务,分给 GPU 上不同的线程块并行执行;线程块之间不通信,各算各的 `S → softmax → O`。
- 任务内部分块处理 KV(FlashAttention 一类做法):读一块 K、V,算这一块的分数,在线更新 softmax 的最大值和分母,再读下一块——
  不需要存下完整的 S,所以 KV 长度不影响所需的片上存储。

两个请求的任务量天差地别:P 每个 head 只有一个 3×3 的小任务,D 每个 head 要沿着 101 个(真实场景是几千个)key 做一长串累加。

**GQA 的一个细节**:这个模型 Q head 有 32 个、KV head 只有 8 个,每 4 个 Q head 共用 1 组 K、V。对 decode 来说,
这 4 个 query 可以和同一份 K(101×128)一起算,成为 `[4,128] × [128,101]`,同一份 KV 读一次服务 4 个 head。
这是 GQA 的通用优化,没有核对这两个 kernel 是否这样实现。

### 4.5 实现:backend 把 attention 拆成两路 kernel

两类任务的形状和并行方式不同——prefill 的 query 多,可以沿 query 维切块并行,KV 块被许多 query 复用;
decode 只有 1 个 query,每个 KV 字节只用一次(纯读带宽),并行度只能靠沿 KV 维切分。
高效的 kernel 不是同一个。本次运行的后端是 **FlashInfer**(server 日志:`Using FLASHINFER attention backend`),源码是这样处理的:

1. model runner 先把 batch **重排**:`decode → short_extend → long_extend → prefill`
   (`reorder_batch_to_split_decodes_and_prefills`,顺序写在 `split_decodes_and_prefills` 的文档里)。
2. backend 的 metadata builder 调 `split_decodes_and_prefills` 找到边界,得到 `num_decodes` / `num_prefills`,
   并为两部分各建一套 wrapper:`BatchDecodeWithPagedKVCacheWrapper` 和 `BatchPrefillWithPagedKVCacheWrapper`
   (另有 `trtllm_batch_decode_with_kv_cache` / `trtllm_batch_context_with_kv_cache` 两条路径)。
3. 因此**一层的 attention 是:同一份 KV cache、同一条拼接的 q/k/v 序列,切成 decode 段和 prefill 段,各调一次 kernel,结果写回输出的对应行**。
   q_len 不超过阈值(FlashInfer 这里默认 1)的请求走 decode 路径,其余走 prefill 路径。

所以**混合 step 的 attention 每层是 2 次 kernel launch,而不是 1 次**(这是按源码结构的推断,没有抓混合 step 验证)。
GEMM、FFN 等逐 token 算子仍然整条序列一次完成——**融合主要发生在 GEMM 上,attention 是"两路并行、共享 cache"**。

**trace 证据**(vllm-profiling.md §5.1 的 `t1_prefill4000_decode15.gz`):

| step 类型 | attention kernel | 次数 |
|---|---|---|
| 纯 prefill(1 步) | `fmhaSm103aKernel_…PagedKvCausalP16Var…` | 36(每层 1 次) |
| 纯 decode(15 步) | `fmhaSm100fKernel_…PagedKvCausalP16Mul…` | 540(= 36 × 15) |

两者名字里都带 `PagedKvCausal`(分页 KV + 因果),但是**两个不同的 kernel 变体**,和"按 prefill / decode 分两路"一致
(名字后缀的具体含义没有查)。

### 4.6 chunked prefill 与代价

- **预算**:每个 step 的 token 总量受 `max_num_batched_tokens` 限制(我们的 server 是 8192)。
- **chunked prefill**(默认开启):prompt 比预算长就切成多块,**一块占一个 step**,剩余预算可以分给 decode 请求。
  例如 20 000 token 的 prompt、预算 8192,占 3 个 step(按预算算出来的,未实测)。
  第二块读得到第一块在上一个 step 里写入的 KV(对应 §4.4 表里"带历史的 prefill 块")。
- **代价**:GEMM 共享,attention 不省——P 算它的因果注意力,D 读它的全部 KV,两部分耗时叠加,这个 step 因此变长。
  同一 step 里的 decode 请求要等 prefill 那块算完才出 token,所以长 prompt 加入时其他请求的 TPOT 会短暂变差。
  切小块限制了单个 step 被拖长的程度,代价是这个 prompt 自己的 TTFT 变长(占更多个 step)。

---

## 5. CPU 与 GPU:step 之间的空洞和 CUDA Graph

### 5.1 step 之间 GPU 是否空闲

一个 step 的 ①④ 在 CPU,②③ 在 GPU。如果 CPU 要等 GPU 算完才开始调度下一步,GPU 就会在两个 step 之间空等。
源码里有 `step_with_batch_queue`:队列没满时优先调度下一批,让 CPU 和 GPU 流水。
实测相邻 decode step 之间的 GPU 空洞只有约 30 µs(C=1),与这种重叠一致;eager 模式涨到约 600 µs。
(我没有从日志确认本次运行是否启用了 async scheduling,这里只陈述测量结果。)

### 5.2 CUDA Graph:省的是"下单",不是"做饭"

一个 decode step 有约 491 个 kernel(≈ 36 层 × 13.6)。eager 下 CPU 要逐个 launch(实测约 267 次 `cudaLaunchKernel` + 73 次
`cudaLaunchKernelExC`/步),GPU 在等;CUDA Graph 把整个 step 录成一张图,**一次 `cudaGraphLaunch` 提交**。
GPU 上执行的 kernel 一个没少(见 [graph.md](graph.md)),消失的是 CPU 的提交开销。

**graph 下 trace 的形态**(实测):torch profiler 在 graph replay 下**仍能看到每个 kernel**(CUPTI 在 GPU 侧记录图节点),
但 CPU 侧没有逐算子的 `cudaLaunchKernel` 洪流,只有一次 graph launch。vllm-profiling.md §5.3 给出 graph 与 eager 的实测对比。

---

## 6. 小结

| 问题 | 答案 | 章节 |
|---|---|---|
| engine step 是什么 | 引擎主循环一圈:调度 → forward → 采样 → 回写;吞吐、延迟、profiler 都按 step 计 | §1 |
| KV cache 存什么、每步做什么 | 每层每个 token 的 K、V;每个新 token 先**写**自己的 KV,attention 再**读**该请求的全部 KV | §2.2 |
| prefill 和 decode 区别在哪 | 调度器眼里没有区别,都是"让 `num_computed_tokens` 追上 `num_tokens`";差别在这步新算的 token 数(几千 vs 1)和要读的历史 KV | §3.1 |
| 为什么 decode 受带宽限制 | GEMM 算术强度 ≈ M FLOP/字节(M = 这步 token 数),M 小则时间由读权重决定;attention 读 KV 随 batch × 上下文线性增长 | §3.2、§3.3 |
| 怎么放进同一次 forward | 逐 token 算子(GEMM、FFN、norm)对拼接序列一次完成;attention 靠元数据切回各请求,遵循同一条因果规则 | §4.1~§4.4 |
| attention 的 kernel 怎么分 | FlashInfer 后端按 decode / prefill 分两路 kernel,共享 KV cache | §4.5 |
| 长 prompt 的代价 | step 变长,同 step 的 decode 请求 TPOT 变差;chunked prefill 限制单步长度,代价是自己的 TTFT 变长 | §4.6 |
| 为什么 GPU 基本不空 | CPU 调度与上一步的 GPU 计算重叠;CUDA Graph 把一步的 ~491 个 kernel 一次提交 | §5 |

## 7. 没验证的部分

- **混合 step 没有实测**:trace 里只抓了纯 prefill 和纯 decode。"混合 step 的 attention 每层 2 次 kernel launch"是按源码结构推断的;
  验证办法见 [vllm-profiling.md](vllm-profiling.md) §7。
- RoPE 按位置、`slot_mapping`、只对每个请求最后一个位置采样、attention kernel 内部的并行策略(线程块划分、沿 KV 切分、GQA 分组),是对实现的概括,没有逐行核对。
- 是否启用了 async scheduling 没有从日志确认;§5.1 只陈述测量到的 step 间空洞。
- 投机解码(`num_tokens_with_spec`)、多卡 TP、MoE 没有涉及。

## 8. 参考

- 源码(pod 内 0.19.2rc1):`vllm/v1/engine/core.py`、`vllm/v1/core/sched/scheduler.py`、`vllm/v1/attention/backend.py`、
  `vllm/v1/attention/backends/flashinfer.py`、`vllm/v1/attention/backends/utils.py`(`split_decodes_and_prefills`)、`vllm/v1/worker/gpu_model_runner.py`
- 模型参数:`Qwen/Qwen3-8B` 的 `config.json`
- 同目录:[vllm-profiling.md](vllm-profiling.md)(实验)、[pytorch-profiling.md](pytorch-profiling.md)、[graph.md](graph.md)
