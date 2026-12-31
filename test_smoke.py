import subprocess, time, json, urllib.request, os, sys

env = dict(os.environ)
env['SERVICE_PORT'] = '8081'

proc = subprocess.Popen([sys.executable, '-m', 'freellm_router_service.main'],
                       cwd=r'C:\Users\Simon\Desktop\freellm-router-service',
                       env=env)
time.sleep(3)

try:
    # Test /health
    try:
        with urllib.request.urlopen('http://localhost:8081/health', timeout=5) as r:
            data = json.loads(r.read())
            print('=== /health ===')
            print(json.dumps(data, indent=2))
    except Exception as e:
        print(f'/health FAILED: {e}')

    # Test /models  
    try:
        with urllib.request.urlopen('http://localhost:8081/models', timeout=5) as r:
            data = json.loads(r.read())
            print()
            print('=== /models ===')
            print(json.dumps(data, indent=2))
    except Exception as e:
        print(f'/models FAILED: {e}')

    # Test /v1/models
    try:
        with urllib.request.urlopen('http://localhost:8081/v1/models', timeout=5) as r:
            data = json.loads(r.read())
            print()
            print('=== /v1/models ===')
            print(json.dumps(data, indent=2))
    except Exception as e:
        print(f'/v1/models FAILED: {e}')

    # Test POST /v1/chat/completions
    try:
        payload = json.dumps({
            'model': 'free',
            'messages': [{'role': 'user', 'content': 'Reply with exactly: {"ok": true}'}]
        }).encode()
        req = urllib.request.Request('http://localhost:8081/v1/chat/completions',
                                     data=payload,
                                     headers={'Content-Type': 'application/json'},
                                     method='POST')
        with urllib.request.urlopen(req, timeout=30) as r:
            result = json.loads(r.read())
            print()
            print('=== /v1/chat/completions ===')
            print(json.dumps(result, indent=2))
    except Exception as e:
        print(f'/v1/chat/completions FAILED: {e}')

finally:
    proc.terminate()
    proc.wait()
    print()
    print('Service stopped.')
