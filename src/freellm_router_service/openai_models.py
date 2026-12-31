"""OpenAI-compatible API models (Pydantic v2).

Exposes /v1/chat/completions and /v1/models so any OpenAI client library can
use freellm-router-service. The ``model`` field accepts any slug the router
knows (e.g. ``"free"``) and routes it through the existing FreeLlmRouter
primary+fallback logic with stats-based auto-selection.

Images are supported via OpenAI's multimodal content format::

    {
        "role": "user",
        "content": [
            {"type": "text", "text": "What's in this image?"},
            {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}}
        ]
    }
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ImageUrl(BaseModel):
    """An image URL for multimodal input."""

    model_config = ConfigDict(str_strip_whitespace=True)

    url: str
    detail: str | None = None  # "low", "high", or "auto"


class ContentItem(BaseModel):
    """A single content item in a multimodal message."""

    model_config = ConfigDict(str_strip_whitespace=True)

    type: str  # "text" or "image_url"
    text: str | None = None
    image_url: ImageUrl | None = None


class ChatMessage(BaseModel):
    """A single chat message in OpenAI format."""

    model_config = ConfigDict(str_strip_whitespace=True)

    role: str
    content: str | list[ContentItem]


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    model: str
    messages: list[ChatMessage]
    temperature: float | None = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=1500, ge=1)
    response_format: dict[str, Any] | None = None
    stream: bool | None = Field(default=False)


class ChatCompletionChoice(BaseModel):
    """A single choice in an OpenAI chat completion response."""

    model_config = ConfigDict(str_strip_whitespace=True)

    index: int
    message: ChatMessage
    finish_reason: str | None = "stop"


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible chat completion response."""

    model_config = ConfigDict(str_strip_whitespace=True)

    id: str = "chatcmpl-freellm"
    object: str = "chat.completion"
    created: int = 0
    model: str
    choices: list[ChatCompletionChoice]
    usage: dict[str, int] | None = None


class ModelObject(BaseModel):
    """A single model object in OpenAI format."""

    model_config = ConfigDict(str_strip_whitespace=True)

    id: str
    object: str = "model"
    created: int = 0
    owned_by: str = "freellm-router-service"


class ModelsListResponse(BaseModel):
    """OpenAI-compatible models list response."""

    model_config = ConfigDict(str_strip_whitespace=True)

    object: str = "list"
    data: list[ModelObject]


__all__ = [
    "ChatMessage",
    "ChatCompletionRequest",
    "ChatCompletionChoice",
    "ChatCompletionResponse",
    "ModelObject",
    "ModelsListResponse",
    "ImageUrl",
    "ContentItem",
]
