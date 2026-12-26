import pytest
from ultra_deepagents.config import RuntimeSettings
from ultra_deepagents.rarespot.config import RareSpotConfig


def test_runtime_settings_load_vllm_defaults(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8003/v1")
    monkeypatch.setenv("OPENAI_MODEL", "deepseek_v4")
    monkeypatch.setenv("ULTRA_DEEPAGENTS_MODEL_PROVIDER_ID", "self-hosted-vllm")

    settings = RuntimeSettings.from_env()

    assert settings.openai_base_url == "http://127.0.0.1:8003/v1"
    assert settings.openai_model == "deepseek_v4"
    assert settings.model_provider_id == "self-hosted-vllm"
    assert settings.openai_api_key == "EMPTY"
    assert settings.sandbox_network == "none"
    assert settings.model_supports_multimodal is False


def test_runtime_settings_reject_unsafe_provider_identity(monkeypatch):
    monkeypatch.setenv("ULTRA_DEEPAGENTS_MODEL_PROVIDER_ID", "https://user:secret@example.test")

    with pytest.raises(ValueError, match="stable provider identifier"):
        RuntimeSettings.from_env()


def test_runtime_settings_can_enable_multimodal_model(monkeypatch):
    monkeypatch.setenv("ULTRA_DEEPAGENTS_MODEL_SUPPORTS_MULTIMODAL", "true")

    settings = RuntimeSettings.from_env()

    assert settings.model_supports_multimodal is True


def test_runtime_settings_default_to_no_hidden_long_run_caps(monkeypatch):
    for name in (
        "ULTRA_DEEPAGENTS_TIMEOUT_SECONDS",
        "ULTRA_DEEPAGENTS_SANDBOX_CPUS",
        "ULTRA_DEEPAGENTS_SANDBOX_MEMORY",
        "ULTRA_DEEPAGENTS_SANDBOX_PIDS_LIMIT",
        "ULTRA_DEEPAGENTS_SANDBOX_SHM_SIZE",
        "ULTRA_DEEPAGENTS_SANDBOX_GPUS",
        "ULTRA_DEEPAGENTS_SANDBOX_TIMEOUT_SECONDS",
        "ULTRA_DEEPAGENTS_SANDBOX_OUTPUT_LIMIT_BYTES",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = RuntimeSettings.from_env()

    assert settings.request_timeout_seconds == 0.0
    assert settings.sandbox_cpus == 0.0
    assert settings.sandbox_memory == ""
    assert settings.sandbox_pids_limit == 0
    # shm/gpu are opt-in: empty by default (no GPU in-sandbox; Docker-default /dev/shm).
    assert settings.sandbox_shm_size == ""
    assert settings.sandbox_gpus == ""
    # A generous finite ceiling (6h) is armed by default so a hung/zombie sandbox call
    # cannot await forever; long scientific batch work is allowed up to it. (Was 0 = unbounded.)
    assert settings.sandbox_timeout_seconds == 21600
    assert settings.sandbox_output_limit_bytes == 0


def test_runtime_settings_load_sandbox_shm_and_gpus(monkeypatch):
    monkeypatch.setenv("ULTRA_DEEPAGENTS_SANDBOX_SHM_SIZE", "8g")
    monkeypatch.setenv("ULTRA_DEEPAGENTS_SANDBOX_GPUS", "all")

    settings = RuntimeSettings.from_env()

    assert settings.sandbox_shm_size == "8g"
    assert settings.sandbox_gpus == "all"


def test_runtime_settings_arm_idle_watchdog_by_default(monkeypatch):
    # The idle/stall watchdog is now ARMED by default (1h) so a stalled tool call cannot
    # wedge a run/worker forever (it did, for 1h43m, when this defaulted to 0). An explicit
    # env 0 is still honored as the operator escape hatch.
    monkeypatch.delenv("ULTRA_DEEPAGENTS_MODEL_STREAM_IDLE_TIMEOUT_SECONDS", raising=False)
    assert RuntimeSettings.from_env().model_stream_idle_timeout_seconds == 3600.0

    monkeypatch.setenv("ULTRA_DEEPAGENTS_MODEL_STREAM_IDLE_TIMEOUT_SECONDS", "0")
    assert RuntimeSettings.from_env().model_stream_idle_timeout_seconds == 0.0


def test_runtime_settings_load_model_stream_liveness_guard(monkeypatch):
    monkeypatch.setenv("ULTRA_DEEPAGENTS_MODEL_STREAM_IDLE_TIMEOUT_SECONDS", "12.5")

    settings = RuntimeSettings.from_env()

    assert settings.model_stream_idle_timeout_seconds == 12.5


def test_runtime_settings_bound_dead_open_model_output_by_default(monkeypatch):
    monkeypatch.delenv("ULTRA_DEEPAGENTS_MODEL_OUTPUT_IDLE_TIMEOUT_SECONDS", raising=False)
    assert RuntimeSettings.from_env().model_output_idle_timeout_seconds == 120.0

    monkeypatch.setenv("ULTRA_DEEPAGENTS_MODEL_OUTPUT_IDLE_TIMEOUT_SECONDS", "0")
    assert RuntimeSettings.from_env().model_output_idle_timeout_seconds == 0.0


def test_runtime_settings_load_model_output_idle_guard(monkeypatch):
    monkeypatch.setenv("ULTRA_DEEPAGENTS_MODEL_OUTPUT_IDLE_TIMEOUT_SECONDS", "12.5")

    settings = RuntimeSettings.from_env()

    assert settings.model_output_idle_timeout_seconds == 12.5


def test_runtime_settings_default_to_model_stream_idle_recoveries(monkeypatch):
    monkeypatch.delenv("ULTRA_DEEPAGENTS_MODEL_STREAM_IDLE_MAX_RECOVERIES", raising=False)

    settings = RuntimeSettings.from_env()

    assert settings.model_stream_idle_max_recoveries == 2


def test_runtime_settings_load_model_stream_idle_recoveries(monkeypatch):
    monkeypatch.setenv("ULTRA_DEEPAGENTS_MODEL_STREAM_IDLE_MAX_RECOVERIES", "4")

    settings = RuntimeSettings.from_env()

    assert settings.model_stream_idle_max_recoveries == 4


def test_runtime_settings_default_to_one_model_protocol_recovery(monkeypatch):
    monkeypatch.delenv("ULTRA_DEEPAGENTS_MODEL_PROTOCOL_MAX_RECOVERIES", raising=False)

    settings = RuntimeSettings.from_env()

    assert settings.model_protocol_max_recoveries == 1


def test_runtime_settings_load_model_protocol_recoveries(monkeypatch):
    monkeypatch.setenv("ULTRA_DEEPAGENTS_MODEL_PROTOCOL_MAX_RECOVERIES", "3")

    settings = RuntimeSettings.from_env()

    assert settings.model_protocol_max_recoveries == 3


def test_runtime_settings_default_progress_stall_guard_armed(monkeypatch):
    monkeypatch.delenv("ULTRA_DEEPAGENTS_PROGRESS_STALL_THRESHOLD", raising=False)
    monkeypatch.delenv("ULTRA_DEEPAGENTS_PROGRESS_STALL_MAX_RECOVERIES", raising=False)

    settings = RuntimeSettings.from_env()

    assert settings.progress_stall_threshold == 12
    assert settings.progress_stall_max_recoveries == 2


def test_runtime_settings_progress_stall_guard_env_overrides(monkeypatch):
    monkeypatch.setenv("ULTRA_DEEPAGENTS_PROGRESS_STALL_THRESHOLD", "0")
    monkeypatch.setenv("ULTRA_DEEPAGENTS_PROGRESS_STALL_MAX_RECOVERIES", "5")

    settings = RuntimeSettings.from_env()

    assert settings.progress_stall_threshold == 0  # 0 disables the guard
    assert settings.progress_stall_max_recoveries == 5


def test_runtime_settings_builder_disabled_by_default_opt_in(monkeypatch):
    # Cleanup candidate: OFF by default after a live A/B; opt back in with env=1.
    monkeypatch.delenv("ULTRA_DEEPAGENTS_BUILDER_ENABLED", raising=False)
    assert RuntimeSettings.from_env().builder_enabled is False

    monkeypatch.setenv("ULTRA_DEEPAGENTS_BUILDER_ENABLED", "1")
    assert RuntimeSettings.from_env().builder_enabled is True


def test_runtime_settings_tool_program_is_bounded_and_opt_in(monkeypatch):
    monkeypatch.delenv("ULTRA_DEEPAGENTS_TOOL_PROGRAM_ENABLED", raising=False)
    assert RuntimeSettings.from_env().tool_program_enabled is False

    monkeypatch.setenv("ULTRA_DEEPAGENTS_TOOL_PROGRAM_ENABLED", "1")
    monkeypatch.setenv("ULTRA_DEEPAGENTS_TOOL_PROGRAM_MAX_OPERATIONS", "9")
    monkeypatch.setenv("ULTRA_DEEPAGENTS_TOOL_PROGRAM_MAX_CONCURRENCY", "3")
    settings = RuntimeSettings.from_env()

    assert settings.tool_program_enabled is True
    assert settings.tool_program_max_operations == 9
    assert settings.tool_program_max_concurrency == 3

    monkeypatch.setenv("ULTRA_DEEPAGENTS_TOOL_PROGRAM_MAX_OPERATIONS", "999")
    monkeypatch.setenv("ULTRA_DEEPAGENTS_TOOL_PROGRAM_MAX_CONCURRENCY", "999")
    clamped = RuntimeSettings.from_env()
    assert clamped.tool_program_max_operations == 64
    assert clamped.tool_program_max_concurrency == 16


def test_runtime_settings_default_to_higher_autonomous_continuation_guard(monkeypatch):
    monkeypatch.delenv("ULTRA_DEEPAGENTS_COMPLETION_MAX_CONTINUATIONS", raising=False)

    settings = RuntimeSettings.from_env()

    assert settings.completion_max_continuations == 8


def test_runtime_settings_default_to_vllm_worker_slot_capacity(monkeypatch):
    monkeypatch.delenv("ULTRA_DEEPAGENTS_WORKER_MAX_CONCURRENCY", raising=False)

    settings = RuntimeSettings.from_env()

    assert settings.worker_max_concurrency == 64


def test_runtime_settings_load_worker_max_concurrency(monkeypatch):
    monkeypatch.setenv("ULTRA_DEEPAGENTS_WORKER_MAX_CONCURRENCY", "4")

    settings = RuntimeSettings.from_env()

    assert settings.worker_max_concurrency == 4


def test_runtime_settings_default_to_high_langgraph_recursion_limit(monkeypatch):
    monkeypatch.delenv("ULTRA_DEEPAGENTS_RECURSION_LIMIT", raising=False)

    settings = RuntimeSettings.from_env()

    assert settings.langgraph_recursion_limit == 1000


def test_runtime_settings_load_langgraph_recursion_limit(monkeypatch):
    monkeypatch.setenv("ULTRA_DEEPAGENTS_RECURSION_LIMIT", "2500")

    settings = RuntimeSettings.from_env()

    assert settings.langgraph_recursion_limit == 2500


def test_runtime_settings_load_completion_continuation_guard(monkeypatch):
    monkeypatch.setenv("ULTRA_DEEPAGENTS_COMPLETION_MAX_CONTINUATIONS", "6")

    settings = RuntimeSettings.from_env()

    assert settings.completion_max_continuations == 6


def test_runtime_settings_load_control_status_poll_interval(monkeypatch):
    monkeypatch.setenv("ULTRA_DEEPAGENTS_CONTROL_STATUS_POLL_INTERVAL_SECONDS", "7.5")

    settings = RuntimeSettings.from_env()

    assert settings.control_status_poll_interval_seconds == 7.5


def test_runtime_settings_load_control_run_lease_options(monkeypatch):
    monkeypatch.setenv("ULTRA_DEEPAGENTS_WORKER_ID", "worker-prod-1")
    monkeypatch.setenv("ULTRA_DEEPAGENTS_WORKER_KIND", "deepagents-gpu")
    monkeypatch.setenv("ULTRA_DEEPAGENTS_WORKER_HEARTBEAT_INTERVAL_SECONDS", "12.5")
    monkeypatch.setenv("ULTRA_DEEPAGENTS_CONTROL_RUN_LEASE_TTL_SECONDS", "900")
    monkeypatch.setenv("ULTRA_DEEPAGENTS_REQUIRE_CONTROL_RUN_LEASE", "true")

    settings = RuntimeSettings.from_env()

    assert settings.worker_id == "worker-prod-1"
    assert settings.worker_kind == "deepagents-gpu"
    assert settings.worker_heartbeat_interval_seconds == 12.5
    assert settings.control_run_lease_ttl_seconds == 900.0
    assert settings.control_run_lease_required is True


def test_runtime_settings_load_data_agent_worker_and_queue_defaults(monkeypatch):
    monkeypatch.delenv("ULTRA_CONTROL_NATS_DATA_AGENT_JOBS_SUBJECT", raising=False)
    monkeypatch.delenv("ULTRA_CONTROL_NATS_DATA_AGENT_WORKER_DURABLE", raising=False)
    monkeypatch.setenv("ULTRA_DATA_AGENT_WORKER_ID", "data-agent-prod-1")
    monkeypatch.setenv("ULTRA_DATA_AGENT_WORKER_KIND", "data-agent-gpu")
    monkeypatch.setenv("ULTRA_DATA_AGENT_CONTROL_LEASE_TTL_SECONDS", "900")
    monkeypatch.setenv("ULTRA_DATA_AGENT_REQUIRE_CONTROL_LEASE", "true")

    settings = RuntimeSettings.from_env()

    assert settings.data_agent_nats_jobs_subject == "ultra.data_agent.jobs"
    assert settings.data_agent_nats_worker_durable == "ultra-data-agent-worker"
    assert settings.data_agent_nats_ack_wait_seconds == 300.0
    assert settings.data_agent_nats_ack_progress_interval_seconds == 60.0
    assert settings.data_agent_worker_id == "data-agent-prod-1"
    assert settings.data_agent_worker_kind == "data-agent-gpu"
    assert settings.data_agent_control_lease_ttl_seconds == 900.0
    assert settings.data_agent_control_lease_required is True


def test_runtime_settings_load_rarespot_defaults(monkeypatch):
    monkeypatch.delenv("YOLOV5_RARESPOT_WEIGHTS", raising=False)
    monkeypatch.delenv("PRAIRIE_FIXED_CONF_THRESHOLD", raising=False)
    monkeypatch.delenv("PRAIRIE_FIXED_IOU_THRESHOLD", raising=False)
    monkeypatch.delenv("PRAIRIE_FIXED_IMGSZ", raising=False)

    settings = RuntimeSettings.from_env()

    assert settings.rarespot_tile_overlap == 0.25
    assert settings.rarespot_conf_threshold == 0.25
    assert settings.rarespot_iou_threshold == 0.45
    assert settings.rarespot_imgsz == 512
    assert settings.rarespot_weights_path == "data/models/yolo/RareSpotWeights.pt"

    config = RareSpotConfig.from_settings(settings)
    assert config.tile_size == 512
    assert config.tile_overlap == 0.25
    assert config.stride == 384


def test_runtime_settings_allow_rarespot_tile_env_override(monkeypatch):
    monkeypatch.setenv("PRAIRIE_FIXED_IMGSZ", "1280")
    monkeypatch.setenv("ULTRA_RARESPOT_TILE_OVERLAP", "0.25")

    settings = RuntimeSettings.from_env()
    config = RareSpotConfig.from_settings(settings)

    assert settings.rarespot_imgsz == 1280
    assert config.tile_size == 1280
    assert config.stride == 960
