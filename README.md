# freellm-router-service

HTTP microservice wrapping [`freellm-router`](https://pypi.org/project/freellm-router/) for
cross-project LLM fallback routing.

Other projects call this service over HTTP instead of embedding the router in-process,
giving you a single shared pool of free-tier LLM providers (NIM primary, OpenRouter
fallback) with stats-based auto-selection and shared health telemetry.

## Performance note on FastAPI

FastAPI is not the fastest raw Python web framework. For an LLM router microservice that
does not matter: every routed call makes an outbound provider API call that takes
**seconds**, while FastAPI adds **milliseconds** of request overhead. The framework is
well under 1% of total latency. If you ever need to squeeze more, the transport layer is
thin and swappable — the router itself (freellm-router) has zero web dependency.

## Install

```bash
pip install freellm-router-service
```

## Run

```bash
# With environment variables
NIM_API_KEY=... OPENROUTER_API_KEY=... \
pdm run serve   # or: uvicorn freellm_router_service.main:app --host 0.0.0.0 --port 8080

# With config file
cp config.example.yaml config.yaml
# edit config.yaml, then:
pdm run serve --config config.yaml
```

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/chat` | Route a chat completion (returns body or null on exhaustion) |
| `POST` | `/chat_json` | Route and parse JSON (422/503 on exhaustion) |
| `GET` | `/health` | Service + provider health |
| `GET` | `/models` | Configured model slugs |
| `POST` | `/maintenance` | Trigger registry refresh + probe sweep |

## Docker

```bash
docker build -t freellm-router-service docker/
docker run -p 8080:8080 -e NIM_API_KEY=... -e OPENROUTER_API_KEY=... freellm-router-service
```
