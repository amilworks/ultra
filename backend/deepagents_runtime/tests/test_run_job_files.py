"""The files of a run: which become its artifacts, and which it has to make before it ends."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fake_agent import AgentCall, FakeAgent, TitleModel, answer, text_delta
from PIL import Image
from ultra_deepagents.run.job import run_job
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings


@pytest.fixture(autouse=True)
def _no_title(monkeypatch):
    """For the runs that get no title model from their test."""
    monkeypatch.setitem(
        run_job.__kwdefaults__, "title_model_factory", lambda _settings: TitleModel()
    )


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

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
        )
        job = RunJobEnvelope(
            run_id="run-1",
            thread_id="thread-1",
            user_id="researcher-1",
            goal="Create a plot.",
            messages=[{"role": "user", "content": "Create a plot."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: FakeAgent(plot),
        )
        return result, published

    result, events = asyncio.run(scenario())

    assert result == "Created plot."
    assert [event["event_kind"] for event in events] == [
        "run.started",
        "message.delta",
        "artifact.created",
        "artifact.created",
        "run.completed",
    ]
    artifact_payloads = [
        event["payload"] for event in events if event["event_kind"] == "artifact.created"
    ]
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

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
        )
        job = RunJobEnvelope(
            run_id="run-1",
            thread_id="thread-1",
            user_id="researcher-1",
            goal="Create a plot.",
            messages=[{"role": "user", "content": "Create a plot."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: FakeAgent(save_at_top_level),
        )
        return published

    events = asyncio.run(scenario())

    artifact_payloads = [
        event["payload"] for event in events if event["event_kind"] == "artifact.created"
    ]
    assert [payload["path"] for payload in artifact_payloads] == [
        "plot_squared.png",
        "plot_squared.py",
    ]
    assert [payload["kind"] for payload in artifact_payloads] == ["figure", "code"]
    assert (tmp_path / "artifacts" / "run-1" / "plot_squared.png").exists()
    assert (tmp_path / "artifacts" / "run-1" / "plot_squared.py").exists()
    assert not (tmp_path / "artifacts" / "run-1" / "frame_007.png").exists()


def test_a_script_beside_the_outputs_is_an_artifact_when_the_answer_names_it(tmp_path: Path):
    async def analyze(call: AgentCall):
        yield text_delta("The analysis is in final.py.")
        _write_files(call, {"final.py": b"print('final')", "scratch.py": b"print('scratch')"})

    events: list[dict[str, Any]] = []

    async def publish(event):
        events.append(event)

    settings = RuntimeSettings(
        openai_base_url="http://example.test/v1",
        openai_model="deepseek_v4",
        workspace_root=str(tmp_path / "workspaces"),
        artifact_root=str(tmp_path / "artifacts"),
    )
    job = RunJobEnvelope(
        run_id="run-1",
        thread_id="thread-1",
        user_id="researcher-1",
        goal="Analyze the table.",
        messages=[{"role": "user", "content": "Analyze the table."}],
    )

    asyncio.run(
        run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: FakeAgent(analyze),
        )
    )

    created = [event for event in events if event["event_kind"] == "artifact.created"]
    assert [event["payload"]["path"] for event in created] == ["final.py"]


def test_run_job_deduplicates_same_file_saved_in_workspace_root_and_outputs(tmp_path: Path):
    async def save_everything_twice(call: AgentCall):
        files = {"plot_squared.py": b"print('plot')\n", "plot_squared.png": _PNG}
        _write_files(call, files)
        _write_files(call, {f"outputs/{name}": content for name, content in files.items()})
        yield text_delta("Created plot.")

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
        )
        job = RunJobEnvelope(
            run_id="run-1",
            thread_id="thread-1",
            user_id="researcher-1",
            goal="Create a plot.",
            messages=[{"role": "user", "content": "Create a plot."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: FakeAgent(save_everything_twice),
        )
        return published

    events = asyncio.run(scenario())

    artifact_payloads = [
        event["payload"] for event in events if event["event_kind"] == "artifact.created"
    ]
    assert [payload["path"] for payload in artifact_payloads] == [
        "outputs/plot_squared.png",
        "outputs/plot_squared.py",
    ]
    assert not (tmp_path / "artifacts" / "run-1" / "plot_squared.png").exists()
    assert not (tmp_path / "artifacts" / "run-1" / "plot_squared.py").exists()


def test_run_job_collects_markdown_reports_with_markdown_mime_type(tmp_path: Path):
    async def write_report(call: AgentCall):
        report = b"# RareSpot report\n\nMetrics table.\n"
        _write_files(call, {"outputs/rarespot_combined_report.md": report})
        yield text_delta("Saved report.")

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
        )
        job = RunJobEnvelope(
            run_id="run-1",
            thread_id="thread-1",
            user_id="researcher-1",
            goal="Write a combined research report.",
            messages=[{"role": "user", "content": "Write a combined research report."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: FakeAgent(write_report),
        )
        return published

    events = asyncio.run(scenario())

    [artifact_payload] = [
        event["payload"] for event in events if event["event_kind"] == "artifact.created"
    ]
    assert artifact_payload["path"] == "outputs/rarespot_combined_report.md"
    assert artifact_payload["kind"] == "report"
    assert artifact_payload["mime_type"] == "text/markdown"


def test_run_job_preserves_collected_plot_bytes_and_reports_source_ppi(tmp_path: Path):
    async def low_dpi_plot(call: AgentCall):
        output_dir = Path(call.context.workspace_root) / "outputs"
        output_dir.mkdir()
        Image.new("RGB", (600, 400), "white").save(output_dir / "low_dpi_plot.png", dpi=(72, 72))
        yield text_delta("Created plot.")

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
        )
        job = RunJobEnvelope(
            run_id="run-1",
            thread_id="thread-1",
            user_id="researcher-1",
            goal="Create a publication-quality plot.",
            messages=[{"role": "user", "content": "Create a publication-quality plot."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: FakeAgent(low_dpi_plot),
        )
        return result, published

    result, events = asyncio.run(scenario())

    assert result == "Created plot."
    artifact_payload = next(
        event["payload"] for event in events if event["event_kind"] == "artifact.created"
    )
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


def test_run_job_ignores_leading_whitespace_and_falls_back_to_saved_outputs(tmp_path: Path):
    async def save_a_script_and_say_nothing(call: AgentCall):
        _write_files(call, {"outputs/plot_x_squared.py": b"print('plot')\n"})
        yield text_delta("\n\n")
        yield answer("\n\n")

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            completion_max_continuations=0,
        )
        job = RunJobEnvelope(
            run_id="run-1",
            thread_id="thread-1",
            user_id="researcher-1",
            goal="Create a plot.",
            messages=[{"role": "user", "content": "Create a plot."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: FakeAgent(save_a_script_and_say_nothing),
        )
        return result, published

    result, events = asyncio.run(scenario())

    assert result == (
        "Saved durable outputs:\n- Code: Plot X Squared "
        "([`outputs/plot_x_squared.py`]"
        "(/v2/artifacts/artifact_run_1_5d21e99b3940252f/download))"
    )
    assert [event["event_kind"] for event in events] == [
        "run.started",
        "trace.model.terminal",
        "artifact.created",
        "run.completed",
    ]
    assert events[-1]["payload"]["response_text"] == result


def test_run_job_continues_when_explicit_plot_request_only_saves_code(tmp_path: Path):
    async def save_only_the_script(call: AgentCall):
        _write_files(call, {"plot_x2.py": b"plt.savefig('/workspace/plot_x2.png')\n"})
        yield answer("Saved the script plot_x2.py.")

    async def save_the_figure(call: AgentCall):
        _write_files(call, {"plot_x2.png": _PNG})
        yield answer(
            "Executed the plotting script and saved the code (plot_x2.py) and figure (plot_x2.png)."
        )

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            completion_max_continuations=1,
        )
        job = RunJobEnvelope(
            run_id="run-1",
            thread_id="thread-1",
            user_id="researcher-1",
            goal="Create a matplotlib plot, save the code and plot as durable outputs.",
            messages=[
                {
                    "role": "user",
                    "content": "Create a matplotlib plot, save the code and plot as durable outputs.",
                }
            ],
        )
        fake_agent = FakeAgent(save_only_the_script, save_the_figure)
        published = []

        async def publish(event):
            published.append(event)

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: fake_agent,
        )
        return result, published, fake_agent

    result, events, fake_agent = asyncio.run(scenario())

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
    assert [event["event_kind"] for event in events] == [
        "run.started",
        "trace.message.delta",
        "artifact.created",
        "artifact.created",
        "run.completed",
    ]
    artifact_payloads = [
        event["payload"] for event in events if event["event_kind"] == "artifact.created"
    ]
    assert [payload["kind"] for payload in artifact_payloads] == ["figure", "code"]
    assert {payload["path"] for payload in artifact_payloads} == {"plot_x2.png", "plot_x2.py"}


def test_run_job_continues_when_training_request_omits_model_weights(tmp_path: Path):
    async def train_without_saving_the_model(call: AgentCall):
        _write_files(
            call,
            {"outputs/train_unet.py": b"print('train')\n", "outputs/training_curves.png": _PNG},
        )
        yield answer("Saved the training script and training curves.")

    async def save_the_model(call: AgentCall):
        _write_files(call, {"outputs/best_model.pth": b"model weights"})
        yield answer("Saved the trained model weights, code, and figures.")

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            completion_max_continuations=1,
        )
        job = RunJobEnvelope(
            run_id="run-1",
            thread_id="thread-1",
            user_id="researcher-1",
            goal=(
                "Train a UNet model, save the trained model weights, save plots, "
                "and save the training code as durable outputs."
            ),
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Train a UNet model, save the trained model weights, save plots, "
                        "and save the training code as durable outputs."
                    ),
                }
            ],
        )
        fake_agent = FakeAgent(train_without_saving_the_model, save_the_model)
        published = []

        async def publish(event):
            published.append(event)

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: fake_agent,
        )
        return result, published, fake_agent

    result, events, fake_agent = asyncio.run(scenario())

    [_, continuation] = fake_agent.calls
    # Attempt 1's answer survives the completion-guard continuation.
    assert result == (
        "Saved the training script and training curves.\n\n"
        "Saved the trained model weights, code, and figures."
    )
    assert "missing requested durable outputs" in continuation.prompt
    assert "model" in continuation.prompt
    assert "execute" in continuation.prompt
    trace_events = [event for event in events if event["event_kind"] == "trace.message.delta"]
    assert [event["payload"]["missing_artifact_kinds"] for event in trace_events] == [["model"]]
    artifact_payloads = [
        event["payload"] for event in events if event["event_kind"] == "artifact.created"
    ]
    assert {payload["kind"] for payload in artifact_payloads} == {"code", "figure", "model"}
    assert {payload["path"] for payload in artifact_payloads} == {
        "outputs/best_model.pth",
        "outputs/train_unet.py",
        "outputs/training_curves.png",
    }


def test_run_job_continues_when_requested_explanation_is_missing(tmp_path: Path):
    async def save_files_and_say_nothing(call: AgentCall):
        _write_files(
            call,
            {"outputs/plot_x_squared.py": b"print('plot')\n", "outputs/plot_x_squared.png": _PNG},
        )
        return
        yield  # pragma: no cover

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            completion_max_continuations=1,
        )
        job = RunJobEnvelope(
            run_id="run-1",
            thread_id="thread-1",
            user_id="researcher-1",
            goal=(
                "Use Python to create a small matplotlib figure showing y = x^2 "
                "for x = 0..5. Save the plotting code and plot as durable outputs, "
                "and briefly explain what the plot demonstrates."
            ),
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Use Python to create a small matplotlib figure showing y = x^2 "
                        "for x = 0..5. Save the plotting code and plot as durable outputs, "
                        "and briefly explain what the plot demonstrates."
                    ),
                }
            ],
        )
        fake_agent = FakeAgent(
            save_files_and_say_nothing,
            [
                answer(
                    "The plot demonstrates quadratic growth: y = x^2 rises slowly near zero "
                    "and faster as x increases."
                )
            ],
        )
        published = []

        async def publish(event):
            published.append(event)

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: fake_agent,
        )
        return result, published, fake_agent

    result, events, fake_agent = asyncio.run(scenario())

    [_, continuation] = fake_agent.calls
    assert "quadratic growth" in result
    assert "Saved durable outputs:" not in result
    assert "missing requested final response" in continuation.prompt
    assert "explain" in continuation.prompt
    trace_events = [event for event in events if event["event_kind"] == "trace.message.delta"]
    assert [event["payload"]["missing_artifact_kinds"] for event in trace_events] == [["response"]]
    artifact_payloads = [
        event["payload"] for event in events if event["event_kind"] == "artifact.created"
    ]
    assert {payload["kind"] for payload in artifact_payloads} == {"code", "figure"}
