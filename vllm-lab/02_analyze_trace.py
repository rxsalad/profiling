"""§4 解析 vLLM torch trace(.pt.trace.json[.gz]): 每个 engine step 的 GPU 时间、CPU 提交、GPU 空洞.
用法: python3 02_analyze_trace.py <trace file> [--row]   (--row 额外输出一行 TSV, 供扫描脚本汇总)"""
import collections, gzip, json, re, sys

path = sys.argv[1]
op = gzip.open if path.endswith(".gz") else open
ev = json.load(op(path, "rt"))["traceEvents"]
ev = [e for e in ev if e.get("ph") == "X"]
by_cat = collections.Counter(e.get("cat") for e in ev)
print("事件类别:", dict(by_cat.most_common()))

# vLLM 给每个 step 打了 gpu_user_annotation: execute_context_<prefill reqs>(<tokens>)_generation_<decode reqs>(<tokens>)
steps = sorted((e for e in ev if e.get("cat") == "gpu_user_annotation"
                and e["name"].startswith("execute_context")), key=lambda e: e["ts"])
kern = sorted((e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")), key=lambda e: e["ts"])
import statistics as st
rows = collections.defaultdict(list)
for i, s in enumerate(steps):
    t0, t1 = s["ts"], s["ts"] + s["dur"]
    ks = [k for k in kern if t0 <= k["ts"] <= t1]
    rows[s["name"]].append((s["dur"], sum(k["dur"] for k in ks), len(ks)))
print("\n%-44s %5s %10s %8s %8s" % ("step annotation (按类型聚合)", "n", "wall(ms)", "busy%", "#kern"))
for name, r in sorted(rows.items(), key=lambda x: -len(x[1]))[:8]:
    print("%-44s %5d %10.3f %7.1f%% %8d" % (name[:44], len(r), st.median(x[0] for x in r) / 1e3,
          100 * st.median(x[1] / x[0] for x in r), st.median(x[2] for x in r)))
gaps = [(b["ts"] - (a["ts"] + a["dur"])) / 1e3 for a, b in zip(steps, steps[1:])]
if gaps:
    print("step 间 GPU 空洞(ms): median %.3f  p90 %.3f  max %.3f" %
          (st.median(gaps), sorted(gaps)[int(len(gaps) * .9)], max(gaps)))

# kernel 按类别归并
def klass(n):
    # 顺序有讲究: "reshape_and_cache_flash" 含 "flash", 必须先于 Attention 判断, 否则 KV 写入会被算进 Attention
    n = n.lower()
    for key, c in (("nvjet", "GEMM"), ("gemm", "GEMM"), ("cutlass", "GEMM"), ("splitkreduce", "GEMM"),
                   ("reshape_and_cache", "KV write"),
                   ("fmha", "Attention"), ("flash", "Attention"), ("attn", "Attention"),
                   ("nccl", "Comm"), ("allreduce", "Comm"),
                   ("triton", "Triton fused(norm/act/rope)"), ("rms", "Norm"), ("memcpy", "Memcpy")):
        if key in n:
            return c
    return "Other"
agg = collections.defaultdict(lambda: [0, 0.0])
for k in kern:
    c = klass(k["name"]); agg[c][0] += 1; agg[c][1] += k["dur"]
tot = sum(v[1] for v in agg.values())
print("\n%-30s %8s %10s %7s" % ("kernel 类别", "count", "GPU(ms)", "share"))
for c, (n, d) in sorted(agg.items(), key=lambda x: -x[1][1]):
    print("%-30s %8d %10.3f %6.1f%%" % (c, n, d / 1e3, 100 * d / tot))

# CPU 侧: cudaGraphLaunch / cudaLaunchKernel 次数
rt = collections.Counter(e["name"] for e in ev if e.get("cat") == "cuda_runtime")
print("\ncuda_runtime Top:", rt.most_common(6))

if len(sys.argv) > 2 and sys.argv[2] == "--row":      # 最常见的 step 类型的一行汇总
    name, r = max(rows.items(), key=lambda x: len(x[1]))
    n_all = len(steps)
    share = lambda c: 100 * agg[c][1] / tot if c in agg else 0.0
    per_step = lambda c: agg[c][1] / 1e3 / n_all if c in agg else 0.0
    gap_us = 1e3 * st.median(gaps) if gaps else 0.0
    print("ROW\t%s\tn=%d\twall=%.3fms\tbusy=%.1f%%\tgap=%.0fus\tGEMM=%.1f%%\tAttn=%.1f%%\tKV=%.1f%%\tTriton=%.1f%%\tGEMM/step=%.2fms\tAttn/step=%.3fms\tKV/step=%.3fms" % (
        name, len(r), st.median(x[0] for x in r) / 1e3, 100 * st.median(x[1] / x[0] for x in r), gap_us,
        share("GEMM"), share("Attention"), share("KV write"), share("Triton fused(norm/act/rope)"),
        per_step("GEMM"), per_step("Attention"), per_step("KV write")))
