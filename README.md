# profiling

Hands-on notes and experiments on **GPU profiling for LLM inference**: how `torch.profiler` works, what CUDA Graph really saves,
how vLLM packs prefill and decode into one engine step, and how to capture and read a vLLM profile.

Every number in the documents comes from a measurement on real hardware (1–8 × B300 SXM6 on Kubernetes). Derived or estimated numbers are labeled as such,
and anything that was not run is marked "not tested".

> **Language note:** the four documents below are written in Chinese. This README is the English entry point.

## What's inside

| Document | Topic | Companion code |
|---|---|---|
| [`pytorch-profiling.md`](pytorch-profiling.md) | PyTorch profiling primer: operators, self vs. total time, how trace events are produced (RecordFunction on the CPU, CUPTI on the GPU), how to capture, how to read a Perfetto trace | [`profiler-lab/`](profiler-lab) |
| [`graph.md`](graph.md) | CUDA Graph primer: what is recorded, why CPU launch cost becomes O(1), the DAG, limits of graphs | [`graph/`](graph) |
| [`step.md`](step.md) | The vLLM **engine step**: why prefill and decode can share one forward pass: scheduling, token concatenation, a layer-by-layer walkthrough, attention math, the two attention kernels, chunked prefill | — |
| [`vllm-profiling.md`](vllm-profiling.md) | vLLM profiling in practice: what it provides, how to capture a window or a fixed number of steps, how to read traces, and measurements on Qwen3-8B | [`vllm-lab/`](vllm-lab) |

**Suggested reading order**

- New to profiling: `pytorch-profiling.md` → `graph.md` → `step.md` → `vllm-profiling.md`.
- Only interested in vLLM: `step.md` (principles) → `vllm-profiling.md` (experiments).

## Headline findings

Measured with vLLM 0.19.2rc1 on one B300, Qwen3-8B (bf16), TP=1. Details and caveats are in [`vllm-profiling.md`](vllm-profiling.md).

- **One request = 1 prefill step + N−1 decode steps.** A 3922-token prefill takes **43.5 ms**; a decode step takes **about 4.3 ms** with GPU busy ≈ 97 %.
- **Decode is memory-bound.** From concurrency 1 to 256, GEMM time per step barely moves (2.94 → 3.93 ms) while compute grows 256×; a roofline lower bound
  (weights + KV bytes ÷ HBM bandwidth) is about half of the measured step time. Prefill, by contrast, runs GEMMs at ~1.75 PFLOP/s, i.e. compute-bound.
- **The bottleneck migrates with batch size.** Attention per step grows from 0.28 ms to 3.16 ms (7 % → 39 % of the step) as concurrency rises, because it reads each request's KV cache.
- **CUDA Graph matters.** A decode step takes 3.86 ms with CUDA Graph vs 15.58 ms in eager mode (4×, measured under the profiler), and the GPU is only 26 % busy in eager mode.
- **Profiler options are not free.** `torch_profiler_with_stack` dominates trace size and `/stop_profile` time: turning it off shrinks a trace from 3.4 MB to 1.0 MB.
- **Prefill and decode share one forward pass.** The scheduler has no notion of phases; token-wise ops (GEMM, FFN, norm) run once over the concatenated tokens, while attention is split
  into a decode kernel and a prefill kernel that share the same KV cache.

## Environment

| | |
|---|---|
| GPU | NVIDIA B300 SXM6 (8 per node) |
| Software | torch 2.11.0+cu130, Python 3.12, vLLM 0.19.2rc1.dev134 (`vllm/vllm-openai:cu130-nightly`) |
| Model | Qwen/Qwen3-8B (bf16) |
| Platform | Kubernetes; experiments run inside a GPU pod |

vLLM-specific statements (config fields, endpoints, file names, source references) apply to this version. Newer vLLM releases differ in places
(for example `torch_profiler_activities`, and request-body parameters for `/start_profile`); see the pitfalls section of `vllm-profiling.md`.

## Quick start

All experiments run inside a GPU pod. The manifest [`n-server.yaml`](n-server.yaml) creates a StatefulSet `server` with one pod that requests 8 GPUs and 8 RDMA
interfaces; it is specific to the cluster used here, so adapt the node selector, tolerations and `rdma/*` resources to yours (the profiling experiments only need GPUs).

```bash
# 1. Deploy the experiment pod
kubectl apply -f n-server.yaml
kubectl scale statefulset server --replicas=1
kubectl wait --for=condition=Ready pod/server-0

# 2. Copy a lab into the pod and log in (repeat for the lab you need)
kubectl exec server-0 -- mkdir -p /vllm-workspace/vllm-lab
tar -C vllm-lab -cf - . | kubectl exec -i server-0 -- tar -xf - -C /vllm-workspace/vllm-lab
kubectl exec -it server-0 -- bash

# 3. Run the vLLM experiments (inside the pod)
cd /vllm-workspace/vllm-lab
./00_serve.sh qwen3-8b-nostack '"torch_profiler_with_stack":false'   # start a server with the torch profiler
python3 01_profile_basic.py 4000 16                                   # capture 1 prefill + decode steps
python3 02_analyze_trace.py /vllm-workspace/vp/traces/qwen3-8b-nostack/rank0.*.pt.trace.json.gz
GPU=1 PORT=8001 ./05_sweep_concurrency.sh qwen3-8b-sweep              # concurrency sweep on a separate GPU/port
```

`00_serve.sh` accepts `GPU=<n>` and `PORT=<p>` and only stops a previous server on the *same* port (default 8000), so it can coexist with other servers in the pod.
Traces are written inside the container (not to a volume); copy anything you want to keep out of the pod.

## Repository layout

```
.
├── pytorch-profiling.md      PyTorch profiling primer              (Chinese)
├── graph.md                  CUDA Graph primer                     (Chinese)
├── step.md                   vLLM engine step                      (Chinese)
├── vllm-profiling.md         vLLM profiling in practice            (Chinese)
├── n-server.yaml             experiment pod: 1 pod, 8 GPUs, vllm/vllm-openai image
├── sn-tp8.yaml               StatefulSet + Services for a TP=8 vLLM server (not used by the experiments here)
├── profiler-lab/             7 scripts + sample traces for pytorch-profiling.md
├── graph/                    5 standalone scripts for graph.md
└── vllm-lab/
    ├── 00_serve.sh               start/restart a vLLM server with the profiler (GPU/PORT aware)
    ├── 01_profile_basic.py       warm up, capture one request (1 prefill + decode steps)
    ├── 02_analyze_trace.py       per-step wall time, GPU busy %, gaps between steps, kernel breakdown (--row for one-line output)
    ├── 03_concurrent_decode.py   capture steady-state decode at a given concurrency
    ├── 04_option_overhead.sh     trace size / stop time / overhead of profiler options
    ├── 05_sweep_concurrency.sh   concurrency sweep with archived traces
    └── traces/                   reference traces (open in https://ui.perfetto.dev/)
```

## Scope and limitations

- Single-node, single-GPU (TP=1) measurements for vLLM; no multi-GPU communication (NCCL) kernels, no MoE.
- **Mixed steps** (prefill and decode in the same step) were not captured; the statement that attention issues two kernels per layer in that case is inferred from the source.
- **Nsight Systems (nsys)** is described from the official documentation and the vLLM source only; it was not available in the pod and was not run.
- The 8 TB/s HBM bandwidth used in roofline estimates is a hand-entered peak, not an official specification; estimates are meant for order-of-magnitude checks.

## License

[MIT](LICENSE)
