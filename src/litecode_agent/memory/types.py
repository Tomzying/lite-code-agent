from typing import Annotated, Any, Protocol

from pydantic import BaseModel, Field, StringConstraints, model_validator

MemoryItem = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class MemoryConfig(BaseModel):
    enabled: bool = False
    max_tokens: int | None = Field(
        default=None,
        ge=1_000,
        description="Resolved model context capacity used internally by working memory",
    )
    reserve_output_tokens: int | None = Field(
        default=None, ge=1, description="Compaction headroom; defaults to 16384, scaled for small windows"
    )
    safety_margin_tokens: int | None = Field(
        default=None, ge=0, description="Request safety headroom; defaults to 4096, scaled for small windows"
    )
    keep_recent_tokens: int | None = Field(
        default=None, ge=1, description="Preferred recent-history budget, constrained by available input"
    )
    summary_input_max_tokens: int | None = Field(
        default=None, ge=1, description="Total summary request input ceiling, including instructions and prior summary"
    )
    summary_output_max_tokens: int | None = Field(
        default=None, ge=1, description="Provider-enforced summary generation cap"
    )

    @model_validator(mode="after")
    def resolve_budgets(self):
        capacity = self.max_tokens or 64_000
        reserve = (
            self.reserve_output_tokens
            if self.reserve_output_tokens is not None
            else (16_384 if capacity >= 32_768 else capacity // 10)
        )
        margin = (
            self.safety_margin_tokens
            if self.safety_margin_tokens is not None
            else (4096 if capacity >= 32_768 else capacity // 20)
        )
        available = capacity - reserve - margin
        if available <= 0:
            raise ValueError("output reservation and safety margin must leave input capacity")
        output = self.summary_output_max_tokens or max(1, reserve * 4 // 5)
        if output + margin >= capacity:
            raise ValueError("summary output reservation must leave input capacity")
        for field, value in {
            "reserve_output_tokens": reserve,
            "safety_margin_tokens": margin,
            "keep_recent_tokens": self.keep_recent_tokens or min(20_000, available),
            "summary_output_max_tokens": output,
        }.items():
            object.__setattr__(self, field, value)
        return self

    compact_at: float = Field(default=1.0, gt=0, le=1)
    keep_recent_turns: int | None = Field(default=None, ge=1, le=100)
    max_tool_output_chars: int = Field(default=12_000, ge=1_000)
    summary_max_chars: int | None = Field(default=None, ge=500)


class MemoryState(BaseModel):
    goal: str = Field(default="", max_length=4000)
    summary: str = ""
    plan: list[MemoryItem] = Field(default_factory=list, max_length=50)
    completed: list[MemoryItem] = Field(default_factory=list, max_length=50)
    findings: list[MemoryItem] = Field(default_factory=list, max_length=50)
    changes: list[MemoryItem] = Field(default_factory=list, max_length=50)
    tests: list[MemoryItem] = Field(default_factory=list, max_length=50)
    failures: list[MemoryItem] = Field(default_factory=list, max_length=50)
    next_step: str = Field(default="", max_length=2000)
    execution_blocks: list[dict[str, Any]] = Field(default_factory=list, max_length=30)


class Memory(Protocol):
    state: MemoryState

    def reset(self, goal: str = "") -> None: ...

    def update(self, values: dict[str, Any]) -> None: ...

    def observe_tool(self, name: str, arguments: dict[str, Any], result: Any) -> None: ...

    def render(self) -> str: ...

    def build_context(self, messages: list[dict], memory_message: dict, summarizer: Any = None) -> list[dict]: ...

    def serialize(self) -> dict: ...


__all__ = ["Memory", "MemoryConfig", "MemoryItem", "MemoryState"]
