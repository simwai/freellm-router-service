"""Smoke test for freellm-router-service microservice."""

import json
import urllib.request
import urllib.error

BASE = "http://localhost:10110"

def req(method, path, data=None):
    """Make an HTTP request and return (status, body)."""
    data_bytes = json.dumps(data).encode() if data else None
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(f"{BASE}{path}", data=data_bytes, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:500]
    except Exception as e:
        return "ERR", str(e)

results = []

# Test 1: GET /health
print("=== GET /health ===")
s, b = req("GET", "/health")
print(f"Status: {s}")
print(json.dumps(b, indent=2))
results.append(("/health GET", s == 200))

# Test 2: GET /models
print("\n=== GET /models ===")
s, b = req("GET", "/models")
print(f"Status: {s}")
print(json.dumps(b, indent=2))
results.append(("/models GET", s == 200))

# Test 3: GET /v1/models
print("\n=== GET /v1/models ===")
try:
    with urllib.request.urlopen("http://localhost:10110/v1/models", timeout=5) as r:
        data = json.loads(r.read())
        print(f"Status: {r.status}")
        print(json.dumps(data, indent=2))
        results.append(("/v1/models GET", r.status == 200))
except Exception as e:
    print(f"FAILED: {e}")
    results.append(("/v1/models GET", False))

# Test 4: POST /chat_json
print("\n=== POST /chat_json ===")
try:
    payload = json.dumps({"model": "free", "messages": [{"role": "user", "content": "Say hello in one word"}]})
    req = urllib.request.Request("http://localhost:10110/chat_json",
                                 data=payload.encode(),
                                 headers={"Content-Type": "application/json"},
                                     method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read())
        print(f"Status: {r.status}")
        print(json.dumps(data, indent=2))
        results.append(("/chat_json POST", r.status == 200))
except Exception as e:
    print(f"FAILED: {e}")
    results.append(("/chat_json POST", False))

# Test 5: POST /v1/chat/completions
print("\n=== POST /v1/chat/completions ===")
try:
    payload = json.dumps({"model": "free", "messages": [{"role": "user", "content": "Say hello in one word"}]})
    req = urllib.request.Request("http://localhost:10110/v1/chat/completions",
                                 data=payload.encode(),
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read())
        print(f"Status: {r.status}")
        print(json.dumps(data, indent=2))
        results.append(("/v1/chat/completions POST", r.status == 200))
except Exception as e:
    print(f"FAILED: {e}")
    results.append(("/v1/chat/completions POST", False))

print("\n" + "="*50)
print("SMOKE TEST SUMMARY")
print("="*50)
for name, ok in results:
    status = "PASS" if ok else "FAIL"
    print(f"  {status}: {name}")
all_passed = all(ok for _, ok in results)
print(f"\nOverall: {'ALL PASSED' if all_passed else 'SOME FAILED'}")