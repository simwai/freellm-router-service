"""Uvicorn entry point for freellm-router-service."""

from __future__ import annotations

import uvicorn

from .config import ServiceConfig


def main() -> None:
    """Run the service via uvicorn."""
    config: ServiceConfig = ServiceConfig.from_env()
    uvicorn.run(
        "freellm_router_service.app:app",
        host=config.host,
        port=config.port,
        workers=config.workers,
    )


if __name__ == "__main__":
    main()
