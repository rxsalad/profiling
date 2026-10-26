"""§3 抓一次 trace: warmup -> /start_profile -> 1 个请求 -> /stop_profile.
用法: python3 01_profile_basic.py [n_in] [n_out]   (需要 server 以 --profiler-config 启动)
注意: prompt 每次随机生成, 否则 prefix cache 命中后 prefill 只剩几个 token."""
import json, os, random, sys, time, urllib.request
B, MODEL = "http://localhost:%s" % os.environ.get("VLLM_PORT", "8000"), "Qwen/Qwen3-8B"   # 端口: 环境变量 VLLM_PORT
n_in = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
n_out = int(sys.argv[2]) if len(sys.argv) > 2 else 32

def post(path, body=None):
    req = urllib.request.Request(B + path, data=json.dumps(body or {}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        r.read()
        return r.status, time.time() - t

def gen(n_in, n_out):
    prompt = " ".join(str(random.randrange(100000)) for _ in range(n_in // 6))  # 随机数串; Qwen 逐位切分, 每个数约 6 token
    return post("/v1/completions", {"model": MODEL, "prompt": prompt, "max_tokens": n_out,
                                    "temperature": 0, "ignore_eos": True})

for i in range(3):
    print("warmup  ", "%.3fs" % gen(n_in, n_out)[1])
print("start   ", post("/start_profile"))
print("request ", "%.3fs" % gen(n_in, n_out)[1])
print("stop    ", post("/stop_profile"))
