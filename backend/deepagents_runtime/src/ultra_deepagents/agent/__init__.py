"""The agent of one run.

``build`` puts it together. ``routing`` reads from the request what the run needs, ``surface`` says
which tools and helpers it gets, and ``subagents`` is the table of the helpers. ``sections`` is the
system prompt, part by part, with the texts from ``prompts``; ``run_context`` is what the request adds.
"""

from ultra_deepagents.agent.build import build_research_agent

__all__ = ["build_research_agent"]
