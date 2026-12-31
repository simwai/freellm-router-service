FROM python:3.10-slim

WORKDIR /app

# Install runtime dependencies
COPY pyproject.toml ./
RUN pip install --no-cache-dir -e .

# Copy service code
COPY src/ ./src/

# Create directory for health sidecar and registry
RUN mkdir -p /app/data

ENV HEALTH_PATH=/app/data/model_health.json
ENV REGISTRY_PATH=/app/data/openrouter_registry.json

EXPOSE 8080

CMD ["python", "-m", "freellm_router_service.main"]
