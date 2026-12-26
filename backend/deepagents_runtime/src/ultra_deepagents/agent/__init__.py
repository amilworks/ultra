"""The agent of one run.

``surface`` decides which tools and helpers it gets, from what ``routing`` reads in the request;
``subagents`` is the table of the helpers. ``sections`` is the list of the parts of its system prompt,
with the texts from ``prompts``, and ``run_context`` is what the request adds to it. ``build`` puts
all of this together. A run about the user's Notes has an agent of its own, in ``notes``.
"""

from ultra_deepagents.agent.build import build_research_agent

__all__ = ["build_research_agent"]
