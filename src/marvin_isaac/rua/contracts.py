"""Open-RUA (uni-robot-agent) aligned tool schemas, outputs, and episode outcome contracts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

RUAToolProfile = Literal["direct", "hybrid", "full"]


@dataclass(frozen=True)
class ToolSchema:
    """JSON-Schema tool definition exportable to both Open-RUA and OpenAI/Qwen function calling."""

    name: str
    description: str
    parameters: dict[str, Any]
    exclusive_resource: str | None = "episode"

    def to_open_rua_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "exclusive_resource": self.exclusive_resource,
        }

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolOutput:
    """Result of executing one RUA tool call (distinct from official episode task_success)."""

    success: bool
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    images: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "error": self.error,
            "extra": self.extra,
            "images": self.images,
        }


@dataclass(frozen=True)
class EpisodeOutcome:
    """Authoritative episode outcome matching `uni_robot_agent.integrations.base.EpisodeOutcome`."""

    success: bool | None
    accepted: bool = True
    retryable: bool = False
    failure_category: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.retryable and self.accepted:
            raise ValueError("retryable outcome must not enter the evaluation denominator")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
