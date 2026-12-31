import json
import urllib.request
import urllib.error
import subprocess
import sys
import time

BASE = "http://localhost:10110"

def req(method, path, data=None):
    data_bytes = json.dumps(data).encode() if data else None
    req = urllib.request.Request(f"{BASE}{path}", data=data_bytes, headers={"Content-Type": "application/json"}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:200]
    except Exception as e:
        return "ERR", str(e)

print("=== Starting service check ===")

# Test 1: /health
print("GET /health")
try:
    with urllib.request.urlopen("http://localhost:10110/health", timeout=5) as r:
        data = json.loads(r.read())
        print(f"Status: {r.status}")
        print(f"Router enabled: {data.get('router_enabled')}")
        print(f"Primary: {data.get('primary')}")
        print(f"Fallback: {data.get('fallback')}")
        if data.get('models'):
            for m in data.get('models', []):
                print(f"  Model: {m.get('slug')} | score={m.get('score')} | enabled={m.get('enabled')} | samples={m.get('probe_count')}, success={m.get('success_count')}")
except Exception as e:
    print(f"/health FAILED: {e}")

# Test 2: POST /v1/chat/completions with model="free"
print("\n=== POST /v1/chat/completions (model=free) ===")
try:
    payload = json.dumps({"model": "free", "messages": [{"role": "user", "content": "Say hello in one word"}]})
    req = urllib.request.Request("http://localhost:10110/v1/chat/completions", data=payload.encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read())
        print(f"Status: {r.status}")
        print(json.dumps(data, indent=2))
except Exception as e:
    print(f"/v1/chat/completions FAILED: {e}")