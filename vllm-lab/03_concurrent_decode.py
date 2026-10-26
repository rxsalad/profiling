"""§5 并发 decode: C 个并发请求, 只抓稳态 decode 的一小段 (profiler_config.max_iterations 控制).
用法: python3 03_concurrent_decode.py <C> [n_in] [n_out]"""
import json, os, random, sys, threading, time, urllib.request
B, MODEL = "http://localhost:%s" % os.environ.get("VLLM_PORT", "8000"), "Qwen/Qwen3-8B"   # 端口: 环境变量 VLLM_PORT
C = int(sys.argv[1]); n_in = int(sys.argv[2]) if len(sys.argv) > 2 else 512
n_out = int(sys.argv[3]) if len(sys.argv) > 3 else 512

def post(path, body=None):
    req = urllib.request.Request(B + path, data=json.dumps(body or {}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=900) as r:
        r.read(); return r.status

def gen():
    p = " ".join(str(random.randrange(100000)) for _ in range(n_in // 6))
    return post("/v1/completions", {"model": MODEL, "prompt": p, "max_tokens": n_out,
                                    "temperature": 0, "ignore_eos": True})

def burst():
    ts = [threading.Thread(target=gen) for _ in range(C)]
    t = time.time(); [x.start() for x in ts]; return ts, t

for _ in range(2):                       # warmup: 同样并发度, 触发对应的 CUDA graph / 编译
    ts, t = burst(); [x.join() for x in ts]
ts, t = burst()
def gauge(name):
    txt = urllib.request.urlopen(B + "/metrics").read().decode()
    return sum(float(l.split()[-1]) for l in txt.splitlines() if l.startswith(name))
t_end = time.time() + 30                 # 轮询 /metrics: 全部进入 running 且无排队 = prefill 已过, 稳态 decode
while time.time() < t_end and not (gauge("vllm:num_requests_running") >= C
                                   and gauge("vllm:num_requests_waiting") == 0):
    time.sleep(0.02)
print("start", post("/start_profile"))
[x.join() for x in ts]
print("e2e %.2fs" % (time.time() - t))
print("stop", post("/stop_profile"))
