"""The answer of a run: where it comes from, and what it has to say before the run ends."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fake_agent import (
    FakeAgent,
    TitleModel,
    answer,
    graph_state,
    model_finished,
    text_delta,
    tool_failed,
    tool_finished,
    tool_started,
)
from langchain_core.messages import AIMessage, HumanMessage
from ultra_deepagents.run.job import run_job
from ultra_deepagents.schemas import RunJobEnvelope
from ultra_deepagents.settings import RuntimeSettings


@pytest.fixture(autouse=True)
def _no_title(monkeypatch):
    """For the runs that get no title model from their test."""
    monkeypatch.setitem(
        run_job.__kwdefaults__, "title_model_factory", lambda _settings: TitleModel()
    )


def test_run_job_uses_deepagents_v3_final_values_when_no_delta_stream(tmp_path: Path):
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
            goal="Say hello.",
            messages=[{"role": "user", "content": "Say hello."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: FakeAgent([answer("Hello from final state")]),
        )
        return result, published

    result, events = asyncio.run(scenario())

    assert result == "Hello from final state"
    assert [event["event_kind"] for event in events] == ["run.started", "run.completed"]
    assert events[-1]["payload"]["response_text"] == "Hello from final state"


def test_run_job_prefers_final_values_answer_over_process_stream(tmp_path: Path):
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
            goal="Change the plot color.",
            messages=[{"role": "user", "content": "Change the plot color."}],
        )
        published = []

        async def publish(event):
            published.append(event)

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: FakeAgent(
                [
                    text_delta("Let me recreate the script."),
                    answer(
                        "Updated the plot to use a green line and saved the revised code and figure."
                    ),
                ]
            ),
        )
        return result, published

    result, events = asyncio.run(scenario())

    assert result == "Updated the plot to use a green line and saved the revised code and figure."
    assert events[1]["event_kind"] == "message.delta"
    assert events[1]["payload"]["text"] == "Let me recreate the script."
    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["payload"]["response_text"] == result


def test_run_job_ignores_prior_assistant_when_followup_final_state_has_no_new_answer(
    tmp_path: Path,
):
    agent = FakeAgent(
        [
            text_delta("Updated the plot with a dashed y=10 reference line."),
            graph_state(
                HumanMessage("Create the first plot."),
                AIMessage("Created the first plot."),
                HumanMessage("Add a reference line."),
            ),
        ]
    )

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
            goal="Add a reference line.",
            messages=[
                {"role": "user", "content": "Create the first plot."},
                {"role": "assistant", "content": "Created the first plot."},
                {"role": "user", "content": "Add a reference line."},
            ],
        )
        published = []

        async def publish(event):
            published.append(event)

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: agent,
        )
        return result, published

    result, events = asyncio.run(scenario())

    assert agent.calls[0].prompt == "Add a reference line."
    assert result == "Updated the plot with a dashed y=10 reference line."
    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["payload"]["response_text"] == result


def test_run_job_continues_when_only_process_text_precedes_final_tool(tmp_path: Path):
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
            goal="Can you explain more of the theory?",
            messages=[
                {"role": "user", "content": "Write code and visualize how bubble sort works"},
                {"role": "assistant", "content": "Created code and visualizations."},
                {"role": "user", "content": "Can you explain more of the theory?"},
            ],
        )
        fake_agent = FakeAgent(
            [
                text_delta("Let me inspect the script and fix the visualization."),
                tool_started("edit_file", "call-edit-1", {"file_path": "/workspace/analysis.py"}),
                tool_finished("call-edit-1", "Successfully replaced 1 instance."),
            ],
            [
                answer(
                    "Bubble sort works by repeatedly comparing adjacent elements, swapping "
                    "inverted pairs, and shrinking the unsorted suffix after each pass."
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
    assert "missing requested final response" in continuation.prompt
    assert "repeatedly comparing adjacent elements" in result
    assert "Let me inspect" not in result
    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["payload"]["response_text"] == result
    trace_events = [event for event in events if event["event_kind"] == "trace.message.delta"]
    assert [event["payload"]["missing_artifact_kinds"] for event in trace_events] == [["response"]]


def test_run_job_recovers_empty_response_for_generic_visible_prompt(tmp_path: Path):
    prompt = "Can you provide some real computations on how delta attention is computed"

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            completion_max_continuations=2,
        )
        job = RunJobEnvelope(
            run_id="run-empty-recovery",
            thread_id="thread-empty-recovery",
            user_id="researcher-1",
            goal=prompt,
            messages=[{"role": "user", "content": prompt}],
        )
        agent = FakeAgent(
            [model_finished()],
            [
                answer(
                    "Delta attention updates its fast-weight matrix with the prediction error "
                    "before reading the next output."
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
            agent_factory=lambda *_args, **_kwargs: agent,
        )
        return result, published, agent

    result, events, agent = asyncio.run(scenario())

    assert len(agent.calls) == 2
    assert "Delta attention updates" in result
    assert "missing requested final response" in agent.calls[1].prompt
    assert [
        event["payload"]["missing_artifact_kinds"]
        for event in events
        if event["event_kind"] == "trace.message.delta"
    ] == [["response"]]
    terminal_traces = [event for event in events if event["event_kind"] == "trace.model.terminal"]
    assert [event["payload"]["output_classification"] for event in terminal_traces] == ["empty"]
    assert terminal_traces[0]["payload"]["finish_reason"] == "stop"
    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["payload"]["response_text"] == result


def test_run_job_fails_closed_when_visible_response_recovery_is_exhausted(tmp_path: Path):
    prompt = "Can you provide some real computations on how delta attention is computed"

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
            completion_max_continuations=8,
        )
        job = RunJobEnvelope(
            run_id="run-empty-exhausted",
            thread_id="thread-empty-exhausted",
            user_id="researcher-1",
            goal=prompt,
            messages=[{"role": "user", "content": prompt}],
        )
        agent = FakeAgent([], [])
        published = []

        async def publish(event):
            published.append(event)

        with pytest.raises(RuntimeError, match="without a user-visible response"):
            await run_job(
                job,
                settings,
                publish_event=publish,
                agent_factory=lambda *_args, **_kwargs: agent,
            )
        return published, agent

    events, agent = asyncio.run(scenario())

    assert len(agent.calls) == 2
    assert not [event for event in events if event["event_kind"] == "run.completed"]
    assert events[-1]["event_kind"] == "run.failed"
    assert events[-1]["payload"]["error_type"] == "AgentEmptyResponseError"
    assert [
        event["payload"]["output_classification"]
        for event in events
        if event["event_kind"] == "trace.model.terminal"
    ] == ["empty", "empty"]


def test_run_job_preserves_empty_completion_for_explicit_internal_run(tmp_path: Path):
    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
        )
        job = RunJobEnvelope(
            run_id="run-internal-empty",
            thread_id="thread-internal-empty",
            user_id="researcher-1",
            goal="Perform the internal tool handoff.",
            messages=[{"role": "tool", "content": "Internal tool handoff."}],
            metadata={"internal": True, "visible_in_thread": False},
        )
        agent = FakeAgent([])
        published = []

        async def publish(event):
            published.append(event)

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: agent,
        )
        return result, published, agent

    result, events, agent = asyncio.run(scenario())

    assert result == ""
    assert len(agent.calls) == 1
    assert not [event for event in events if event["event_kind"] == "run.failed"]
    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["payload"]["response_text"] == ""


# --- Rigor results-contract enforcement (Intelligence: Pro) -----------------


def test_run_job_enforces_rigor_contract_with_one_continuation(tmp_path: Path):
    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
        )
        job = RunJobEnvelope(
            run_id="run-rigor-e2e",
            thread_id="thread-rigor-e2e",
            user_id="researcher-1",
            goal=(
                "Simulate the Duffing oscillator and classify dynamical regimes from "
                "Lyapunov exponents and Poincare sections."
            ),
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Simulate the Duffing oscillator and classify dynamical regimes from "
                        "Lyapunov exponents and Poincare sections."
                    ),
                }
            ],
            workflow_hint={"id": "pro_mode"},
        )
        agent = FakeAgent(
            [answer("Only A=1.5 is chaotic. Saved everything.")],
            [
                answer(
                    "Classification table: ICs=3, seeds=2, durations=500 and 1000 periods, "
                    "step size h=T/200. lambda = 0.112 ± 0.005, classified by the "
                    "decision rule |lambda| > 3× spread with independent Poincare "
                    "discriminator agreement; otherwise label the row marginal.\n\n"
                    "Limitations: finite observation window."
                )
            ],
        )
        published = []

        async def publish(event):
            published.append(event)

        await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: agent,
        )
        return agent, published

    agent, events = asyncio.run(scenario())

    assert len(agent.calls) == 2
    assert "results contract" in agent.calls[1].prompt
    completed = next(event for event in events if event["event_kind"] == "run.completed")
    assert "±" in completed["payload"]["response_text"]
    assert "Limitations" in completed["payload"]["response_text"]


def test_run_job_does_not_force_dynamics_rigor_for_nph_prompt(tmp_path: Path):
    response = (
        "The measured Evans index is 0.34 on the selected axial slice. "
        "That measurement can support ventriculomegaly, but it does not by itself "
        "establish normal-pressure hydrocephalus; clinical correlation is required."
    )

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
        )
        prompt = (
            "Quantitatively assess this CT, estimate the Evans index, and classify NPH; "
            "the radiology report mentions a bifurcation in the disease course."
        )
        job = RunJobEnvelope(
            run_id="run-nph-e2e",
            thread_id="thread-nph-e2e",
            user_id="researcher-1",
            goal=prompt,
            messages=[{"role": "user", "content": prompt}],
            workflow_hint={"id": "pro_mode"},
        )
        agent = FakeAgent([answer(response)])
        published = []

        async def publish(event):
            published.append(event)

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: agent,
        )
        return result, agent, published

    result, agent, events = asyncio.run(scenario())

    assert len(agent.calls) == 1
    assert not [event for event in events if event.get("node_name") == "completion_guard"]
    assert result == response
    completed = next(event for event in events if event["event_kind"] == "run.completed")
    assert completed["payload"]["response_text"] == response


def test_run_job_does_not_force_dynamics_rigor_for_lorenz_literature_review(
    tmp_path: Path,
):
    response = (
        "The reviewed sources use the Lorenz system as a canonical example of deterministic "
        "chaos and discuss sensitivity to initial conditions. This is a literature summary, "
        "not a new numerical regime classification."
    )

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
        )
        prompt = "Run a literature review of the Lorenz chaos study."
        job = RunJobEnvelope(
            run_id="run-lorenz-literature-review",
            thread_id="thread-lorenz-literature-review",
            user_id="researcher-1",
            goal=prompt,
            messages=[{"role": "user", "content": prompt}],
            workflow_hint={"id": "pro_mode"},
        )
        agent = FakeAgent([answer(response)])
        published = []

        async def publish(event):
            published.append(event)

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: agent,
        )
        return result, agent, published

    result, agent, events = asyncio.run(scenario())

    assert len(agent.calls) == 1
    assert not [event for event in events if event.get("node_name") == "completion_guard"]
    assert result == response
    completed = next(event for event in events if event["event_kind"] == "run.completed")
    assert completed["payload"]["response_text"] == response


def test_run_job_does_not_force_dynamics_rigor_for_hrv_with_lorenz_citation(
    tmp_path: Path,
):
    response = (
        "The HRV feature summary shows an oscillatory component in the measured signal. "
        "The cited Lorenz example is contextual and does not turn this into a new "
        "dynamical-system regime experiment."
    )

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
        )
        prompt = (
            "Compute HRV metrics and classify oscillatory regimes while citing the "
            "Lorenz system chaos study."
        )
        job = RunJobEnvelope(
            run_id="run-hrv-lorenz-citation",
            thread_id="thread-hrv-lorenz-citation",
            user_id="researcher-1",
            goal=prompt,
            messages=[{"role": "user", "content": prompt}],
            workflow_hint={"id": "pro_mode"},
        )
        agent = FakeAgent([answer(response)])
        published = []

        async def publish(event):
            published.append(event)

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: agent,
        )
        return result, agent, published

    result, agent, events = asyncio.run(scenario())

    assert len(agent.calls) == 1
    assert not [event for event in events if event.get("node_name") == "completion_guard"]
    assert result == response
    completed = next(event for event in events if event["event_kind"] == "run.completed")
    assert completed["payload"]["response_text"] == response


@pytest.mark.parametrize(
    "prompt",
    [
        (
            "Simulate the Lorenz system for illustration, and compute HRV metrics and "
            "classify oscillatory regimes."
        ),
        ("Simulate the Lorenz system, then inspect HRV metrics and classify oscillatory regimes."),
    ],
)
def test_run_job_does_not_force_dynamics_rigor_across_same_sentence_task_switch(
    tmp_path: Path,
    prompt: str,
):
    response = (
        "The Lorenz simulation is illustrative only. The HRV calculation reports the "
        "requested signal metrics without treating them as a Lorenz-regime experiment."
    )

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
        )
        job = RunJobEnvelope(
            run_id="run-cross-object-task-switch",
            thread_id="thread-cross-object-task-switch",
            user_id="researcher-1",
            goal=prompt,
            messages=[{"role": "user", "content": prompt}],
            workflow_hint={"id": "pro_mode"},
        )
        agent = FakeAgent([answer(response)])
        published = []

        async def publish(event):
            published.append(event)

        result = await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: agent,
        )
        return result, agent, published

    result, agent, events = asyncio.run(scenario())

    assert len(agent.calls) == 1
    assert not [event for event in events if event.get("node_name") == "completion_guard"]
    assert result == response
    completed = next(event for event in events if event["event_kind"] == "run.completed")
    assert completed["payload"]["response_text"] == response


def test_run_job_does_not_force_rigor_or_artifacts_for_negated_code_debug_prompt(tmp_path: Path):
    response = (
        "Findings: the function divides by zero for empty or zero-sum rows "
        "and has unclear input validation.\n\n"
        "Corrected implementation:\n"
        "```python\n"
        "def normalize_rows(rows):\n"
        "    out = []\n"
        "    for row in rows:\n"
        "        total = sum(row)\n"
        "        if total == 0:\n"
        "            raise ZeroDivisionError('row sum is zero')\n"
        "        out.append([x / total for x in row])\n"
        "    return out\n"
        "```"
    )

    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
        )
        prompt = """Pro mode debug request. Analyze this Python function for correctness.
Do not run a numerical experiment and do not create plots or CSVs.

```python
def normalize_rows(rows):
    totals = [sum(row) for row in rows]
    return [[x / totals[i] for x in row] for i, row in enumerate(rows)]
```

Please answer with findings and a corrected implementation."""
        job = RunJobEnvelope(
            run_id="run-code-debug-negated",
            thread_id="thread-code-debug-negated",
            user_id="researcher-1",
            goal=prompt,
            messages=[{"role": "user", "content": prompt}],
            workflow_hint={"id": "pro_mode"},
        )
        agent = FakeAgent([answer(response)])
        published = []

        async def publish(event):
            published.append(event)

        await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: agent,
        )
        return agent, published

    agent, events = asyncio.run(scenario())

    assert len(agent.calls) == 1
    assert not [event for event in events if event.get("node_name") == "completion_guard"]
    completed = next(event for event in events if event["event_kind"] == "run.completed")
    assert "Corrected implementation" in completed["payload"]["response_text"]


def test_run_job_requires_failed_task_delegation_fallback_disclosure(tmp_path: Path):
    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
        )
        job = RunJobEnvelope(
            run_id="run-delegation-fallback",
            thread_id="thread-delegation-fallback",
            user_id="researcher-1",
            goal="Run a simulation and verify the classification.",
            messages=[
                {"role": "user", "content": "Run a simulation and verify the classification."}
            ],
            workflow_hint={"id": "pro_mode"},
        )
        study = (
            "Classification table: ICs=3, seeds=2, durations=500 and 1000 periods, "
            "step size h=T/200. lambda = 0.112 ± 0.005. Decision rule: classified "
            "only when |lambda| > 3× spread and an independent Poincare discriminator "
            "agrees; otherwise label the row marginal.\n\nLimitations: finite observation time.\n\n"
        )
        agent = FakeAgent(
            [
                tool_started(
                    "task",
                    "task-call-1",
                    {
                        "subagent_type": "code-runner",
                        "description": "Verify the Lyapunov estimate.",
                    },
                ),
                tool_failed("task-call-1", "subagent stream closed"),
                answer(study + "Delegated verification confirms the chaotic classification."),
            ],
            [
                answer(
                    "Task delegation failed, so I used local fallback verification instead. "
                    f"{study}"
                    "The local fallback verification confirms the chaotic classification."
                )
            ],
        )
        published = []

        async def publish(event):
            published.append(event)

        await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: agent,
        )
        return agent, published

    agent, events = asyncio.run(scenario())

    assert len(agent.calls) == 2
    assert "task delegation failed" in agent.calls[1].prompt.lower()
    [task_failed] = [event for event in events if event["event_kind"] == "tool_call.failed"]
    assert task_failed["payload"]["tool_name"] == "task"
    assert task_failed["payload"]["error"] == "subagent stream closed"
    completed = next(event for event in events if event["event_kind"] == "run.completed")
    response_text = completed["payload"]["response_text"]
    assert "Task delegation failed" in response_text
    assert "local fallback verification" in response_text


def test_run_job_treats_invalid_subagent_task_output_as_failed_delegation(tmp_path: Path):
    async def scenario():
        settings = RuntimeSettings(
            openai_base_url="http://example.test/v1",
            openai_model="deepseek_v4",
            workspace_root=str(tmp_path / "workspaces"),
            artifact_root=str(tmp_path / "artifacts"),
        )
        job = RunJobEnvelope(
            run_id="run-invalid-subagent-fallback",
            thread_id="thread-invalid-subagent-fallback",
            user_id="researcher-1",
            goal="Analyze this debug workflow and verify the delegation handling.",
            messages=[
                {
                    "role": "user",
                    "content": "Analyze this debug workflow and verify the delegation handling.",
                }
            ],
            workflow_hint={"id": "pro_mode"},
        )
        agent = FakeAgent(
            [
                tool_started(
                    "task",
                    "task-call-invalid",
                    {
                        "subagent_type": "missing-agent-fallback-probe",
                        "description": "Intentional invalid subagent probe.",
                    },
                ),
                tool_finished(
                    "task-call-invalid",
                    "We cannot invoke subagent missing-agent-fallback-probe because it does not "
                    "exist; the only allowed types are `code-runner`, `data-analyst`.",
                ),
                answer("Delegated verification confirms the debug workflow is safe."),
            ],
            [
                answer(
                    "Task delegation failed, so I used local fallback verification instead. "
                    "The tool output says the requested subagent type does not exist."
                )
            ],
        )
        published = []

        async def publish(event):
            published.append(event)

        await run_job(
            job,
            settings,
            publish_event=publish,
            agent_factory=lambda *_args, **_kwargs: agent,
        )
        return agent, published

    agent, events = asyncio.run(scenario())

    assert len(agent.calls) == 2
    assert "task delegation failed" in agent.calls[1].prompt.lower()
    task_completed = [
        event
        for event in events
        if event["event_kind"] == "tool_call.completed" and event["payload"]["tool_name"] == "task"
    ]
    assert task_completed[0]["payload"]["delegation_failure"] is True
    completed = next(event for event in events if event["event_kind"] == "run.completed")
    response_text = completed["payload"]["response_text"]
    assert "Task delegation failed" in response_text
    assert "local fallback verification" in response_text
