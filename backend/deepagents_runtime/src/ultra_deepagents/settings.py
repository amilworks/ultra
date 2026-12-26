"""The settings of the workers: each with its default, its limits and the variables it comes from.

A program reads them once, when it starts. A value that cannot be right ends the start, and the
message names the variable. A new variable has to be in one of the example files as well, see
tests/test_environment_examples.py.
"""

from __future__ import annotations

import contextlib
import os
import re
from pathlib import Path
from socket import gethostname
from typing import Annotated, Any, Self

from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)

# The client of a model insists on a key. A server without keys ignores it.
_NO_KEY = "EMPTY"


def setting(default: Any, *variables: str, **limits: Any) -> Any:
    """A setting that comes from the first of these variables that is set."""
    return Field(default, validation_alias=AliasChoices(*variables), **limits)


class Settings(BaseModel):
    """A program makes them with ``from_env``, and a test by hand, with the names of the fields."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        validate_by_name=True,
        validate_by_alias=True,
        hide_input_in_errors=True,  # the value can be a secret
    )

    @classmethod
    def from_env(cls) -> Self:
        # Compose hands over the variables that nobody has set as blanks.
        given = {name: value.strip() for name, value in os.environ.items() if value.strip()}
        return cls.model_validate(given, by_name=False, extra="ignore")


class QueueSettings(Settings):
    """Where every worker finds its jobs."""

    # The address can hold a token.
    nats_url: str = setting(
        "nats://127.0.0.1:4222", "ULTRA_NATS_URL", "ULTRA_CONTROL_NATS_URL", repr=False
    )
    nats_stream: str = setting("ULTRA_RUNS", "ULTRA_NATS_STREAM", "ULTRA_CONTROL_NATS_STREAM")


def _provider(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", value):
        raise ValueError("must be a non-secret stable provider identifier")
    return value


def _hosts(value: Any) -> Any:
    """``github.com, gitlab.com`` as a list."""
    return value.lower().replace(",", " ").split() if isinstance(value, str) else value


def _folders(value: Any) -> Any:
    """``/data/uploads:/data/more`` as a list."""
    if not isinstance(value, str):
        return value
    return [folder.strip() for folder in value.split(os.pathsep) if folder.strip()]


# A path that may begin with "~".
Folder = Annotated[str, AfterValidator(os.path.expanduser)]


class RuntimeSettings(QueueSettings):
    """The settings of the chat worker. The training worker needs some of them too."""

    # --- Model ---
    openai_base_url: str = setting("http://localhost:8001/v1", "OPENAI_BASE_URL")
    openai_model: str = setting("deepseek_v4", "OPENAI_MODEL")
    openai_api_key: str = setting(_NO_KEY, "OPENAI_API_KEY", repr=False)
    # Stands in the records of used tokens, so an address with a password must not get in here.
    model_provider_id: Annotated[str, AfterValidator(_provider)] = setting(
        "openai-compatible", "ULTRA_DEEPAGENTS_MODEL_PROVIDER_ID"
    )
    model_supports_multimodal: bool = setting(False, "ULTRA_DEEPAGENTS_MODEL_SUPPORTS_MULTIMODAL")
    # The context window of the served model. The agent sums up older messages when 85 % of it are
    # full, so with a number that is too high the model overflows first. With 0 it sums them up at
    # a fixed length.
    model_max_input_tokens: int = setting(0, "ULTRA_DEEPAGENTS_MODEL_MAX_INPUT_TOKENS", ge=0)
    # Of one request. 0 sets no limit.
    request_timeout_seconds: float = setting(0.0, "ULTRA_DEEPAGENTS_TIMEOUT_SECONDS")
    max_retries: int = setting(1, "ULTRA_DEEPAGENTS_MAX_RETRIES")
    # Adds to the token counts how large the parts of a request were, without their content.
    trace_lens_inputs_enabled: bool = setting(False, "ULTRA_DEEPAGENTS_TRACE_LENS_INPUTS")

    # --- Runs that hang, repeat themselves or stop too early ---
    # A run without an event for this long has lost its connection, and starts the turn again. Slow
    # work keeps sending events. 0 turns this off.
    model_stream_idle_timeout_seconds: float = setting(
        3600.0, "ULTRA_DEEPAGENTS_MODEL_STREAM_IDLE_TIMEOUT_SECONDS", ge=0
    )
    # The same for an answer that has begun, while no tool is at work. 0 turns this off.
    model_output_idle_timeout_seconds: float = setting(
        120.0, "ULTRA_DEEPAGENTS_MODEL_OUTPUT_IDLE_TIMEOUT_SECONDS", ge=0
    )
    model_stream_idle_max_recoveries: int = setting(
        2, "ULTRA_DEEPAGENTS_MODEL_STREAM_IDLE_MAX_RECOVERIES", ge=0
    )
    # How often a run may start a turn again whose text holds control tokens of the model server.
    # Nobody gets to see such a text: with 0 the run fails. This has a count of its own, because
    # the same run can also have lost its connection.
    model_protocol_max_recoveries: int = setting(
        1, "ULTRA_DEEPAGENTS_MODEL_PROTOCOL_MAX_RECOVERIES", ge=0
    )
    # After such a text, or reasoning that goes in circles, the run goes on without thinking
    # (deepseek_v4 only): both faults come from the part of the served template that makes it think.
    degeneration_thinking_fallback: bool = setting(
        True, "ULTRA_DEEPAGENTS_DEGENERATION_THINKING_FALLBACK"
    )
    # The turn ends, and the agent is told why, after so many commands in a row that it had run
    # before and that printed the same again. Healthy runs stay far below 12. 0 turns this off.
    progress_stall_threshold: int = setting(12, "ULTRA_DEEPAGENTS_PROGRESS_STALL_THRESHOLD", ge=0)
    # After so many of these turns the run ends with what it has.
    progress_stall_max_recoveries: int = setting(
        2, "ULTRA_DEEPAGENTS_PROGRESS_STALL_MAX_RECOVERIES", ge=0
    )
    # A helper for papers, vision or OCR is given up after this time, and the run goes on without
    # its answer. They need up to 22 minutes when all is well. The helpers that run code can need
    # more than an hour, so they have no limit. 0 turns this off.
    subagent_task_timeout_seconds: float = setting(
        1800.0, "ULTRA_DEEPAGENTS_SUBAGENT_TASK_TIMEOUT_SECONDS", ge=0
    )
    langgraph_recursion_limit: int = setting(1000, "ULTRA_DEEPAGENTS_RECURSION_LIMIT", ge=1)
    # How often a run is told to go on when it stops before its work is complete.
    completion_max_continuations: int = setting(
        8, "ULTRA_DEEPAGENTS_COMPLETION_MAX_CONTINUATIONS", ge=0
    )
    # A run with an .html file is complete once a browser has shown that page without an error.
    render_proof_required: bool = setting(True, "ULTRA_DEEPAGENTS_REQUIRE_RENDER_PROOF")
    # The agent sees its list of tasks with every request, and is asked to bring it up to date after
    # so many results of tools.
    todo_reminders_enabled: bool = setting(True, "ULTRA_DEEPAGENTS_TODO_REMINDERS")
    todo_stale_after_tool_results: int = setting(
        12, "ULTRA_DEEPAGENTS_TODO_STALE_AFTER_TOOL_RESULTS", ge=1
    )

    # --- Titles of chats ---
    title_generation_enabled: bool = setting(True, "ULTRA_DEEPAGENTS_TITLE_GENERATION_ENABLED")
    title_generation_timeout_seconds: float = setting(
        8.0, "ULTRA_DEEPAGENTS_TITLE_GENERATION_TIMEOUT_SECONDS", ge=0
    )
    # Thinking alone can take longer than the timeout.
    title_thinking_disabled: bool = setting(True, "ULTRA_DEEPAGENTS_TITLE_THINKING_DISABLED")
    title_max_tokens: int = setting(96, "ULTRA_DEEPAGENTS_TITLE_MAX_TOKENS", ge=0)

    # --- Vision model ---
    # Without an address or a key, no run gets the vision and OCR helpers.
    qwen_vlm_enabled: bool = setting(False, "QWEN_VLM_ENABLED")
    qwen_vlm_base_url: str = setting("", "QWEN_VLM_BASE_URL")
    qwen_vlm_model: str = setting("Qwen3.6-27B", "QWEN_VLM_MODEL")
    # Or from a file, see _fall_back.
    qwen_vlm_api_key: str = setting(_NO_KEY, "QWEN_VLM_API_KEY", repr=False)
    # The tables of a paper are read only when this file says which model is served and how, and
    # has this SHA-256. The two names below are compared with it, but prove nothing.
    qwen_vlm_deployment_attestation_path: str = setting("", "QWEN_VLM_DEPLOYMENT_ATTESTATION_PATH")
    qwen_vlm_deployment_attestation_sha256: str = setting(
        "", "QWEN_VLM_DEPLOYMENT_ATTESTATION_SHA256"
    )
    qwen_vlm_model_revision: str = setting("", "QWEN_VLM_MODEL_REVISION")
    qwen_vlm_runtime_identity: str = setting("", "QWEN_VLM_RUNTIME_IDENTITY")
    # The context window. Images, question, thinking and answer have to fit into it.
    qwen_vlm_max_input_tokens: int = setting(131072, "QWEN_VLM_MAX_INPUT_TOKENS", ge=0)
    qwen_vlm_max_tokens: int = setting(32768, "QWEN_VLM_MAX_TOKENS", ge=256)
    # Larger images are made smaller before they are sent. The server brings all of them to one
    # size, so more pixels only cost time, unless its max_pixels is raised too.
    qwen_vlm_client_max_edge: int = setting(1280, "QWEN_VLM_CLIENT_MAX_EDGE", ge=256)
    qwen_vlm_request_timeout_seconds: float = setting(
        180.0, "QWEN_VLM_REQUEST_TIMEOUT_SECONDS", ge=1
    )
    # Calls of one run at a time: as many as the server works on at once (its max-num-seqs).
    qwen_vlm_max_concurrency: int = setting(4, "QWEN_VLM_MAX_CONCURRENCY", ge=1)
    # Calls of all runs at a time. Those that hang count too, because their threads cannot be
    # stopped. It is far above what runs need, so only such threads use it up.
    qwen_vlm_max_inflight_workers: int = setting(64, "ULTRA_QWEN_VLM_MAX_INFLIGHT_WORKERS", ge=1)
    # The server refuses more (its --limit-mm-per-prompt).
    qwen_vlm_max_images_per_call: int = setting(4, "QWEN_VLM_MAX_IMAGES_PER_CALL", ge=1)

    # --- Sandbox for code ---
    # A limit of 0, or without a value, is none.
    sandbox_image: str = setting("bisque-ultra-codeexec:py311", "ULTRA_DEEPAGENTS_SANDBOX_IMAGE")
    sandbox_network: str = setting("none", "ULTRA_DEEPAGENTS_SANDBOX_NETWORK")
    sandbox_cpus: float = setting(0.0, "ULTRA_DEEPAGENTS_SANDBOX_CPUS")
    sandbox_memory: str = setting("", "ULTRA_DEEPAGENTS_SANDBOX_MEMORY")
    sandbox_pids_limit: int = setting(0, "ULTRA_DEEPAGENTS_SANDBOX_PIDS_LIMIT")
    # Such as "8g". With the 64 MB that Docker gives, parallel work (torch, joblib, OpenCV) ends
    # with a "Bus error".
    sandbox_shm_size: str = setting("", "ULTRA_DEEPAGENTS_SANDBOX_SHM_SIZE")
    # Such as "all". Without the NVIDIA runtime in Docker, no command starts with this.
    sandbox_gpus: str = setting("", "ULTRA_DEEPAGENTS_SANDBOX_GPUS")
    # With a Docker from snap, no command starts with this.
    sandbox_no_new_privileges: bool = setting(True, "ULTRA_DEEPAGENTS_SANDBOX_NO_NEW_PRIVILEGES")
    # Of one command. Six hours are enough for long scientific work, and one that hangs still ends.
    sandbox_timeout_seconds: int = setting(21600, "ULTRA_DEEPAGENTS_SANDBOX_TIMEOUT_SECONDS")
    sandbox_output_limit_bytes: int = setting(0, "ULTRA_DEEPAGENTS_SANDBOX_OUTPUT_LIMIT_BYTES")
    # While a command runs, people see its last line, so often and up to this length.
    sandbox_progress_interval_seconds: float = setting(
        5.0, "ULTRA_DEEPAGENTS_SANDBOX_PROGRESS_INTERVAL_SECONDS", ge=0
    )
    sandbox_progress_max_line_chars: int = setting(
        1200, "ULTRA_DEEPAGENTS_SANDBOX_PROGRESS_MAX_LINE_CHARS", ge=80
    )
    # Commands of all runs of this worker at a time. Set it where several workers share one Docker,
    # or a burst of work can use up the memory of the machine.
    sandbox_max_concurrency: int = setting(0, "ULTRA_DEEPAGENTS_SANDBOX_MAX_CONCURRENCY", ge=0)
    # How long a command waits for its turn. 0 waits until it comes.
    sandbox_queue_timeout_seconds: float = setting(
        120.0, "ULTRA_DEEPAGENTS_SANDBOX_QUEUE_TIMEOUT_SECONDS", ge=0
    )
    # Containers that were left behind are removed when the worker starts and then this often (0:
    # only at the start). They are left behind when they are older than their time limit and this
    # grace, which has to be more than the clocks of Docker and the worker can differ.
    sandbox_reaper_interval_seconds: int = setting(
        300, "ULTRA_DEEPAGENTS_SANDBOX_REAPER_INTERVAL_SECONDS", ge=0
    )
    sandbox_reaper_grace_seconds: int = setting(
        600, "ULTRA_DEEPAGENTS_SANDBOX_REAPER_GRACE_SECONDS", ge=0
    )
    sandbox_reaper_max_per_sweep: int = setting(
        200, "ULTRA_DEEPAGENTS_SANDBOX_REAPER_MAX_PER_SWEEP", ge=0
    )
    # Runs find prairie dogs with the RareSpot weights that were promoted last, not with those in
    # the image. The control plane reads this variable too.
    rarespot_serves_promoted: bool = setting(False, "ULTRA_RARESPOT_SERVING_RESOLVER")

    # --- Git repositories ---
    # The worker fetches them, and their code runs in the sandbox. Unless sandbox_network is
    # changed, it cannot send anything out from there.
    git_staging_enabled: bool = setting(True, "ULTRA_DEEPAGENTS_ENABLE_GIT_STAGING")
    git_staging_allowed_hosts: Annotated[tuple[str, ...], BeforeValidator(_hosts)] = setting(
        ("github.com",), "ULTRA_DEEPAGENTS_GIT_STAGING_ALLOWED_HOSTS", min_length=1
    )
    git_staging_max_bytes: int = setting(
        2 * 1024**3, "ULTRA_DEEPAGENTS_GIT_STAGING_MAX_BYTES", ge=0
    )
    git_staging_timeout_seconds: int = setting(
        600, "ULTRA_DEEPAGENTS_GIT_STAGING_TIMEOUT_SECONDS", ge=0
    )
    git_staging_depth: int = setting(1, "ULTRA_DEEPAGENTS_GIT_STAGING_DEPTH", ge=1)
    # Of all runs of this worker. Each clone can take git_staging_max_bytes of a shared disk.
    git_staging_max_concurrent_clones: int = setting(
        4, "ULTRA_DEEPAGENTS_GIT_STAGING_MAX_CONCURRENT_CLONES", ge=1
    )

    # --- Queue and worker ---
    nats_jobs_subject: str = setting(
        "ultra.runs.jobs", "ULTRA_NATS_JOBS_SUBJECT", "ULTRA_CONTROL_NATS_JOBS_SUBJECT"
    )
    nats_events_subject: str = setting(
        "ultra.runs.events", "ULTRA_NATS_EVENTS_SUBJECT", "ULTRA_CONTROL_NATS_EVENTS_SUBJECT"
    )
    nats_event_partitions: int = setting(
        64, "ULTRA_NATS_EVENT_PARTITIONS", "ULTRA_CONTROL_NATS_EVENT_PARTITIONS", ge=1, le=256
    )
    nats_cancel_subject: str = setting(
        "ultra.runs.cancel", "ULTRA_NATS_CANCEL_SUBJECT", "ULTRA_CONTROL_NATS_CANCEL_SUBJECT"
    )
    nats_worker_durable: str = setting(
        "ultra-deepagents-worker", "ULTRA_CONTROL_NATS_WORKER_DURABLE"
    )
    worker_max_concurrency: int = setting(64, "ULTRA_DEEPAGENTS_WORKER_MAX_CONCURRENCY", ge=1)
    # The queue gives a job to another worker when this one shows no sign of life for this long.
    # It gives one at least twice in that time.
    worker_ack_wait_seconds: float = setting(300.0, "ULTRA_DEEPAGENTS_WORKER_ACK_WAIT_SECONDS")
    worker_ack_progress_interval_seconds: float = setting(
        60.0, "ULTRA_DEEPAGENTS_WORKER_ACK_PROGRESS_INTERVAL_SECONDS"
    )
    worker_max_deliver: int = setting(5, "ULTRA_DEEPAGENTS_WORKER_MAX_DELIVER", ge=1)
    worker_id: str = setting(
        f"ultra-deepagents-worker@{gethostname()}:{os.getpid()}", "ULTRA_DEEPAGENTS_WORKER_ID"
    )
    worker_kind: str = setting("deepagents", "ULTRA_DEEPAGENTS_WORKER_KIND")
    worker_heartbeat_interval_seconds: float = setting(
        30.0, "ULTRA_DEEPAGENTS_WORKER_HEARTBEAT_INTERVAL_SECONDS", ge=0
    )

    # --- Control plane ---
    control_base_url: Annotated[str, AfterValidator(lambda url: url.rstrip("/"))] = setting(
        "http://127.0.0.1:8000", "ULTRA_CONTROL_BASE_URL"
    )
    control_worker_token: str = setting("", "ULTRA_CONTROL_WORKER_TOKEN", repr=False)
    control_status_timeout_seconds: float = setting(
        2.0, "ULTRA_DEEPAGENTS_CONTROL_STATUS_TIMEOUT_SECONDS"
    )
    # How often a worker asks whether its run was canceled. 0 leaves it to the queue to say so.
    control_status_poll_interval_seconds: float = setting(
        30.0, "ULTRA_DEEPAGENTS_CONTROL_STATUS_POLL_INTERVAL_SECONDS"
    )
    # So long a run belongs to the worker that has renewed its lease last.
    control_run_lease_ttl_seconds: float = setting(
        600.0, "ULTRA_DEEPAGENTS_CONTROL_RUN_LEASE_TTL_SECONDS", ge=1
    )
    # With this, a worker does not start unless it is told where the control plane is.
    control_run_lease_required: bool = setting(False, "ULTRA_DEEPAGENTS_REQUIRE_CONTROL_RUN_LEASE")

    # --- Checkpoints ---
    # With the database of the control plane, a long run goes on where it was after a restart.
    control_database_url: str = setting("", "ULTRA_CONTROL_DATABASE_URL", repr=False)
    checkpointer_enabled: bool = setting(True, "ULTRA_DEEPAGENTS_CHECKPOINTER_ENABLED")
    # A finished run removes its own. Those of the others are removed after this time. 0 keeps them.
    checkpoint_retention_seconds: int = setting(
        72 * 3600, "ULTRA_DEEPAGENTS_CHECKPOINT_RETENTION_SECONDS", ge=0
    )
    checkpoint_gc_interval_seconds: float = setting(
        3600.0, "ULTRA_DEEPAGENTS_CHECKPOINT_GC_INTERVAL_SECONDS", ge=60
    )

    # --- Folders ---
    workspace_root: Folder = setting(
        "data/deepagents/workspaces", "ULTRA_DEEPAGENTS_WORKSPACE_ROOT"
    )
    # The working folders of runs hold nothing that people are given. 0 keeps them.
    workspace_retention_seconds: int = setting(
        7 * 24 * 3600, "ULTRA_DEEPAGENTS_WORKSPACE_RETENTION_SECONDS", ge=0
    )
    memory_root: Folder = setting("data/deepagents/memory", "ULTRA_DEEPAGENTS_MEMORY_ROOT")
    artifact_root: Folder = setting(
        "data/artifacts", "ULTRA_ARTIFACT_ROOT", "ULTRA_CONTROL_ARTIFACT_ROOT", "ARTIFACT_ROOT"
    )
    # Without a value, the skills that come with the package.
    skills_root: Folder = setting("", "ULTRA_DEEPAGENTS_SKILLS_ROOT")
    # What an organization tells its agents. Without a value, the folder "policies" in memory_root.
    policies_root: Folder = setting("", "ULTRA_DEEPAGENTS_POLICIES_ROOT")
    # Where uploaded files of all kinds are. Or from older variables, see _fall_back.
    rarespot_upload_roots: Annotated[tuple[str, ...], BeforeValidator(_folders)] = setting(
        ("data/uploads",), "ULTRA_RARESPOT_UPLOAD_ROOTS", "ULTRA_UPLOAD_ROOTS", min_length=1
    )

    @property
    def paper_library(self) -> Path:
        """The papers that runs have indexed, for later runs: ``<org>/<user>/<paper>`` in here."""
        return Path(self.memory_root) / "papers"

    @model_validator(mode="before")
    @classmethod
    def _fall_back(cls, given: dict[str, Any]) -> dict[str, Any]:
        """The two settings that can also come from variables with another content."""
        if file := given.get("QWEN_VLM_API_KEY_FILE"):
            # A file that cannot be read only costs the vision helpers.
            with contextlib.suppress(OSError):
                key = Path(file).expanduser().read_text(encoding="utf-8").strip()
                given = {"QWEN_VLM_API_KEY": key or _NO_KEY, **given}
        older = [
            given[name] for name in ("UPLOAD_STORE_ROOT", "SESSION_UPLOAD_ROOT") if name in given
        ]
        if older:
            given = {"ULTRA_UPLOAD_ROOTS": (*older, "data/uploads"), **given}
        return given

    @model_validator(mode="before")
    @classmethod
    def _refuse_the_old_name_of_the_queue(cls, given: dict[str, Any]) -> dict[str, Any]:
        """It would not count, and the worker would open a second queue."""
        old, new = "ULTRA_DEEPAGENTS_WORKER_DURABLE", "ULTRA_CONTROL_NATS_WORKER_DURABLE"
        in_use = given.get(new, cls.model_fields["nats_worker_durable"].default)
        if given.get(old, in_use) != in_use:
            raise ValueError(f"{old} must be renamed to {new}, which has another value")
        return given

    @model_validator(mode="after")
    def _require_an_address(self) -> Self:
        # The default is this machine. A worker on another one would wait there for nothing.
        told = self.control_base_url and "control_base_url" in self.model_fields_set
        if self.control_run_lease_required and not told:
            raise ValueError(
                "ULTRA_DEEPAGENTS_REQUIRE_CONTROL_RUN_LEASE needs ULTRA_CONTROL_BASE_URL"
            )
        return self
