from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AgentRunContext:
    assistant_id: str
    org_id: str
    user_id: str
    project_id: str
    thread_id: str
    run_id: str
    goal: str = ""
    # What the user wrote in the thread so far, this request included.
    user_messages: tuple[str, ...] = field(default_factory=tuple)
    # The name and the kind of each file on the messages before this one.
    earlier_files: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    model_profile: str = "vllm"
    remote_mutation_intents: tuple[str, ...] = field(default_factory=tuple)
    selected_file_ids: tuple[str, ...] = field(default_factory=tuple)
    selected_resource_uris: tuple[str, ...] = field(default_factory=tuple)
    selected_dataset_uris: tuple[str, ...] = field(default_factory=tuple)
    allowed_tool_packs: tuple[str, ...] = field(default_factory=tuple)
    knowledge_context: dict[str, Any] = field(default_factory=dict)
    selection_context: dict[str, Any] = field(default_factory=dict)
    workflow_hint: dict[str, Any] = field(default_factory=dict)
    reasoning_mode: str = "auto"
    benchmark: dict[str, Any] = field(default_factory=dict)
    runtime_facts: dict[str, Any] = field(default_factory=dict)
    run_metadata: dict[str, Any] = field(default_factory=dict)
    resource_descriptors: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    # What the run has to do without: the run brief names these files and papers.
    arxiv_papers_not_loaded: tuple[str, ...] = field(default_factory=tuple)
    arxiv_papers_not_read: tuple[str, ...] = field(default_factory=tuple)
    uploads_not_read: tuple[str, ...] = field(default_factory=tuple)
    budget: dict[str, Any] = field(default_factory=dict)
    auth_claims: dict[str, Any] = field(default_factory=dict)
    artifact_root: str = "/outputs"
    workspace_root: str = "/workspace"
    sandbox_policy: dict[str, Any] = field(default_factory=dict)
    run_lease_worker_id: str = field(default="", repr=False, compare=False)
    run_lease_token: str = field(default="", repr=False, compare=False)
