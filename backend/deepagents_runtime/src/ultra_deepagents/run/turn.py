"""One turn of the agent."""

from __future__ import annotations

from dataclasses import dataclass, field


def empty_usage() -> dict[str, int]:
    return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


@dataclass(frozen=True)
class TurnResult:
    final_text: str = ""
    streamed_text: str = ""
    text_after_tools: str = ""
    usage: dict[str, int] = field(default_factory=empty_usage)
    model: str = ""
    delegation: dict[str, int] = field(default_factory=dict)

    @property
    def written_text(self) -> str:
        """All that the model wrote for the user in this attempt."""
        texts = (
            self.final_text,
            self.text_after_tools,
            self.streamed_text,
        )
        return "\n".join(text for text in texts if text)
