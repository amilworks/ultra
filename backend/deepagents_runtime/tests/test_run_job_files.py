"""The files of a run: which become its artifacts, and which it has to make before it ends."""

from __future__ import annotations

from pathlib import Path

import pytest
from fake_agent import AgentCall, FakeAgent, Published, answer, run_job_with, text_delta
from PIL import Image
from ultra_deepagents.settings import RuntimeSettings

_PNG = b"\x89PNG\r\n\x1a\nplot"


def _write_files(call: AgentCall, files: dict[str, bytes]) -> None:
    """Save files in the run's workspace, as a tool of the turn would."""
    for name, content in files.items():
        path = Path(call.context.workspace_root, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def test_run_job_publishes_artifacts_from_explicit_outputs_directory(tmp_path: Path):
    async def plot(call: AgentCall):
        _write_files(
            call,
            {
                "outputs/plot_squared.py": b"print('plot')\n",
                "outputs/plot_squared.png": _PNG,
                "outputs/frame_006.png": b"\x89PNG\r\n\x1a\nframe",
                "matplotlibrc": b"savefig.dpi: 300\n",
                "frame_007.png": b"\x89PNG\r\n\x1a\nframe",
            },
        )
        yield text_delta("Created plot.")

    events = Published()

    result = run_job_with(
        FakeAgent(plot),
        events,
        "Create a plot.",
        settings=RuntimeSettings(artifact_root=str(tmp_path / "artifacts")),
    )

    assert result == "Created plot."
    assert events.kinds == [
        "run.started",
        "message.delta",
        "artifact.created",
        "artifact.created",
        "run.completed",
    ]
    artifact_payloads = [event["payload"] for event in events.of("artifact.created")]
    assert [payload["path"] for payload in artifact_payloads] == [
        "outputs/plot_squared.png",
        "outputs/plot_squared.py",
    ]
    assert [payload["kind"] for payload in artifact_payloads] == ["figure", "code"]
    for payload in artifact_payloads:
        copied = tmp_path / "artifacts" / "run-1" / payload["path"]
        assert copied.exists()
        assert payload["relative_path"] == payload["path"]
        assert payload["source_path"] == str(copied)
        assert payload["storage_uri"] == f"file://{copied}"
        assert payload["sha256"]
        assert payload["size_bytes"] == copied.stat().st_size
    assert not (tmp_path / "artifacts" / "run-1" / "outputs" / "frame_006.png").exists()
    assert not (tmp_path / "artifacts" / "run-1" / "frame_007.png").exists()


def test_run_job_collects_top_level_workspace_deliverables_without_frames(tmp_path: Path):
    async def save_at_top_level(call: AgentCall):
        _write_files(
            call,
            {
                "plot_squared.py": b"print('plot')\n",
                "plot_squared.png": _PNG,
                "frame_007.png": b"\x89PNG\r\n\x1a\nframe",
            },
        )
        yield answer("Created root-level deliverables: plot_squared.png and plot_squared.py.")

    events = Published()

    run_job_with(
        FakeAgent(save_at_top_level),
        events,
        "Create a plot.",
        settings=RuntimeSettings(artifact_root=str(tmp_path / "artifacts")),
    )

    artifact_payloads = [event["payload"] for event in events.of("artifact.created")]
    assert [payload["path"] for payload in artifact_payloads] == [
        "plot_squared.png",
        "plot_squared.py",
    ]
    assert [payload["kind"] for payload in artifact_payloads] == ["figure", "code"]
    assert (tmp_path / "artifacts" / "run-1" / "plot_squared.png").exists()
    assert (tmp_path / "artifacts" / "run-1" / "plot_squared.py").exists()
    assert not (tmp_path / "artifacts" / "run-1" / "frame_007.png").exists()


def test_a_script_beside_the_outputs_is_an_artifact_when_the_answer_names_it():
    async def analyze(call: AgentCall):
        yield text_delta("The analysis is in final.py.")
        _write_files(call, {"final.py": b"print('final')", "scratch.py": b"print('scratch')"})

    events = Published()

    run_job_with(FakeAgent(analyze), events, "Analyze the table.")

    created = events.of("artifact.created")
    assert [event["payload"]["path"] for event in created] == ["final.py"]


def test_run_job_deduplicates_same_file_saved_in_workspace_root_and_outputs(tmp_path: Path):
    async def save_everything_twice(call: AgentCall):
        files = {"plot_squared.py": b"print('plot')\n", "plot_squared.png": _PNG}
        _write_files(call, files)
        _write_files(call, {f"outputs/{name}": content for name, content in files.items()})
        yield text_delta("Created plot.")

    events = Published()

    run_job_with(
        FakeAgent(save_everything_twice),
        events,
        "Create a plot.",
        settings=RuntimeSettings(artifact_root=str(tmp_path / "artifacts")),
    )

    artifact_payloads = [event["payload"] for event in events.of("artifact.created")]
    assert [payload["path"] for payload in artifact_payloads] == [
        "outputs/plot_squared.png",
        "outputs/plot_squared.py",
    ]
    assert not (tmp_path / "artifacts" / "run-1" / "plot_squared.png").exists()
    assert not (tmp_path / "artifacts" / "run-1" / "plot_squared.py").exists()


def test_run_job_collects_markdown_reports_with_markdown_mime_type():
    async def write_report(call: AgentCall):
        report = b"# RareSpot report\n\nMetrics table.\n"
        _write_files(call, {"outputs/rarespot_combined_report.md": report})
        yield text_delta("Saved report.")

    events = Published()

    run_job_with(FakeAgent(write_report), events, "Write a combined research report.")

    [artifact_payload] = [event["payload"] for event in events.of("artifact.created")]
    assert artifact_payload["path"] == "outputs/rarespot_combined_report.md"
    assert artifact_payload["kind"] == "report"
    assert artifact_payload["mime_type"] == "text/markdown"


def test_run_job_preserves_collected_plot_bytes_and_reports_source_ppi(tmp_path: Path):
    async def low_dpi_plot(call: AgentCall):
        output_dir = Path(call.context.workspace_root) / "outputs"
        output_dir.mkdir()
        Image.new("RGB", (600, 400), "white").save(output_dir / "low_dpi_plot.png", dpi=(72, 72))
        yield text_delta("Created plot.")

    events = Published()

    result = run_job_with(
        FakeAgent(low_dpi_plot),
        events,
        "Create a publication-quality plot.",
        settings=RuntimeSettings(
            workspace_root=str(tmp_path / "workspaces"), artifact_root=str(tmp_path / "artifacts")
        ),
    )

    assert result == "Created plot."
    [artifact_payload] = [event["payload"] for event in events.of("artifact.created")]
    copied = tmp_path / "artifacts" / "run-1" / artifact_payload["path"]
    source = tmp_path / "workspaces" / "run-1" / "outputs" / "low_dpi_plot.png"
    with Image.open(copied) as image:
        dpi = image.info.get("dpi")

    assert dpi is not None
    assert dpi[0] == pytest.approx(72.0, abs=0.5)
    assert dpi[1] == pytest.approx(72.0, abs=0.5)
    assert copied.read_bytes() == source.read_bytes()
    quality = artifact_payload["metadata"]["figure_quality"]
    assert quality["minimum_ppi"] == 300
    assert quality["dpi_metadata_normalized"] is False
    assert quality["meets_minimum_ppi"] is False
    assert quality["original_ppi"] == pytest.approx([72.0, 72.0], abs=0.5)
    assert quality["final_ppi"] == pytest.approx([72.0, 72.0], abs=0.5)


def test_run_job_ignores_leading_whitespace_and_falls_back_to_saved_outputs():
    async def save_a_script_and_say_nothing(call: AgentCall):
        _write_files(call, {"outputs/plot_x_squared.py": b"print('plot')\n"})
        yield text_delta("\n\n")
        yield answer("\n\n")

    events = Published()

    result = run_job_with(
        FakeAgent(save_a_script_and_say_nothing),
        events,
        "Create a plot.",
        settings=RuntimeSettings(completion_max_continuations=0),
    )

    assert result == (
        "Saved durable outputs:\n- Code: Plot X Squared "
        "([`outputs/plot_x_squared.py`]"
        "(/v2/artifacts/artifact_run_1_5d21e99b3940252f/download))"
    )
    assert events.kinds == [
        "run.started",
        "trace.model.terminal",
        "artifact.created",
        "run.completed",
    ]
    assert events[-1]["payload"]["response_text"] == result


def test_run_job_continues_when_explicit_plot_request_only_saves_code():
    async def save_only_the_script(call: AgentCall):
        _write_files(call, {"plot_x2.py": b"plt.savefig('/workspace/plot_x2.png')\n"})
        yield answer("Saved the script plot_x2.py.")

    async def save_the_figure(call: AgentCall):
        _write_files(call, {"plot_x2.png": _PNG})
        yield answer(
            "Executed the plotting script and saved the code (plot_x2.py) and figure (plot_x2.png)."
        )

    fake_agent = FakeAgent(save_only_the_script, save_the_figure)
    events = Published()

    result = run_job_with(
        fake_agent,
        events,
        "Create a matplotlib plot, save the code and plot as durable outputs.",
        settings=RuntimeSettings(completion_max_continuations=1),
    )

    [_, continuation] = fake_agent.calls
    # Terminal assembly stitches the pre-continuation answer in front of the
    # continuation's delta reply — the guard must not erase attempt 1's answer.
    assert result == (
        "Saved the script plot_x2.py.\n\n"
        "Executed the plotting script and saved the code (plot_x2.py) and figure (plot_x2.png)."
    )
    assert "missing requested durable outputs" in continuation.prompt
    assert "figure" in continuation.prompt
    assert "execute" in continuation.prompt
    assert events.kinds == [
        "run.started",
        "trace.message.delta",
        "artifact.created",
        "artifact.created",
        "run.completed",
    ]
    artifact_payloads = [event["payload"] for event in events.of("artifact.created")]
    assert [payload["kind"] for payload in artifact_payloads] == ["figure", "code"]
    assert {payload["path"] for payload in artifact_payloads} == {"plot_x2.png", "plot_x2.py"}


def test_run_job_continues_when_training_request_omits_model_weights():
    async def train_without_saving_the_model(call: AgentCall):
        _write_files(
            call,
            {"outputs/train_unet.py": b"print('train')\n", "outputs/training_curves.png": _PNG},
        )
        yield answer("Saved the training script and training curves.")

    async def save_the_model(call: AgentCall):
        _write_files(call, {"outputs/best_model.pth": b"model weights"})
        yield answer("Saved the trained model weights, code, and figures.")

    fake_agent = FakeAgent(train_without_saving_the_model, save_the_model)
    events = Published()

    result = run_job_with(
        fake_agent,
        events,
        "Train a UNet model, save the trained model weights, save plots, "
        "and save the training code as durable outputs.",
        settings=RuntimeSettings(completion_max_continuations=1),
    )

    [_, continuation] = fake_agent.calls
    # Attempt 1's answer survives the completion-guard continuation.
    assert result == (
        "Saved the training script and training curves.\n\n"
        "Saved the trained model weights, code, and figures."
    )
    assert "missing requested durable outputs" in continuation.prompt
    assert "model" in continuation.prompt
    assert "execute" in continuation.prompt
    trace_events = events.of("trace.message.delta")
    assert [event["payload"]["missing_artifact_kinds"] for event in trace_events] == [["model"]]
    artifact_payloads = [event["payload"] for event in events.of("artifact.created")]
    assert {payload["kind"] for payload in artifact_payloads} == {"code", "figure", "model"}
    assert {payload["path"] for payload in artifact_payloads} == {
        "outputs/best_model.pth",
        "outputs/train_unet.py",
        "outputs/training_curves.png",
    }


def test_run_job_continues_when_requested_explanation_is_missing():
    async def save_files_and_say_nothing(call: AgentCall):
        _write_files(
            call,
            {"outputs/plot_x_squared.py": b"print('plot')\n", "outputs/plot_x_squared.png": _PNG},
        )
        return
        yield  # pragma: no cover

    fake_agent = FakeAgent(
        save_files_and_say_nothing,
        [
            answer(
                "The plot demonstrates quadratic growth: y = x^2 rises slowly near zero "
                "and faster as x increases."
            )
        ],
    )
    events = Published()

    result = run_job_with(
        fake_agent,
        events,
        "Use Python to create a small matplotlib figure showing y = x^2 "
        "for x = 0..5. Save the plotting code and plot as durable outputs, "
        "and briefly explain what the plot demonstrates.",
        settings=RuntimeSettings(completion_max_continuations=1),
    )

    [_, continuation] = fake_agent.calls
    assert "quadratic growth" in result
    assert "Saved durable outputs:" not in result
    assert "missing requested final response" in continuation.prompt
    assert "explain" in continuation.prompt
    trace_events = events.of("trace.message.delta")
    assert [event["payload"]["missing_artifact_kinds"] for event in trace_events] == [["response"]]
    artifact_payloads = [event["payload"] for event in events.of("artifact.created")]
    assert {payload["kind"] for payload in artifact_payloads} == {"code", "figure"}
