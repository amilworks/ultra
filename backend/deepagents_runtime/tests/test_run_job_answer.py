"""The answer of a run: where it comes from, and what it has to say before the run ends."""

from __future__ import annotations

import pytest
from fake_agent import (
    FakeAgent,
    Published,
    answer,
    graph_state,
    model_finished,
    run_job_with,
    text_delta,
    tool_failed,
    tool_finished,
    tool_started,
)
from langchain_core.messages import AIMessage, HumanMessage
from ultra_deepagents.settings import RuntimeSettings

PRO_MODE = {"workflow_hint": {"id": "pro_mode"}}


def test_run_job_uses_deepagents_v3_final_values_when_no_delta_stream():
    events = Published()

    result = run_job_with(FakeAgent([answer("Hello from final state")]), events, "Say hello.")

    assert result == "Hello from final state"
    assert events.kinds == ["run.started", "run.completed"]
    assert events[-1]["payload"]["response_text"] == "Hello from final state"


def test_run_job_prefers_final_values_answer_over_process_stream():
    agent = FakeAgent(
        [
            text_delta("Let me recreate the script."),
            answer("Updated the plot to use a green line and saved the revised code and figure."),
        ]
    )
    events = Published()

    result = run_job_with(
        agent,
        events,
        "Change the plot color.",
        settings=RuntimeSettings(completion_max_continuations=0),
    )

    assert result == "Updated the plot to use a green line and saved the revised code and figure."
    assert events[1]["event_kind"] == "message.delta"
    assert events[1]["payload"]["text"] == "Let me recreate the script."
    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["payload"]["response_text"] == result


def test_run_job_ignores_prior_assistant_when_followup_final_state_has_no_new_answer():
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
    events = Published()

    result = run_job_with(
        agent,
        events,
        "Add a reference line.",
        job={
            "messages": [
                {"role": "user", "content": "Create the first plot."},
                {"role": "assistant", "content": "Created the first plot."},
                {"role": "user", "content": "Add a reference line."},
            ]
        },
    )

    assert agent.calls[0].prompt == "Add a reference line."
    assert result == "Updated the plot with a dashed y=10 reference line."
    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["payload"]["response_text"] == result


def test_run_job_continues_when_only_process_text_precedes_final_tool():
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
    events = Published()

    result = run_job_with(
        fake_agent,
        events,
        "Can you explain more of the theory?",
        job={
            "messages": [
                {"role": "user", "content": "Write code and visualize how bubble sort works"},
                {"role": "assistant", "content": "Created code and visualizations."},
                {"role": "user", "content": "Can you explain more of the theory?"},
            ]
        },
        settings=RuntimeSettings(completion_max_continuations=1),
    )

    [_, continuation] = fake_agent.calls
    assert "missing requested final response" in continuation.prompt
    assert "repeatedly comparing adjacent elements" in result
    assert "Let me inspect" not in result
    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["payload"]["response_text"] == result
    trace_events = events.of("trace.message.delta")
    assert [event["payload"]["missing_artifact_kinds"] for event in trace_events] == [["response"]]


def test_run_job_recovers_empty_response_for_generic_visible_prompt():
    prompt = "Can you provide some real computations on how delta attention is computed"
    agent = FakeAgent(
        [model_finished()],
        [
            answer(
                "Delta attention updates its fast-weight matrix with the prediction error "
                "before reading the next output."
            )
        ],
    )
    events = Published()

    result = run_job_with(
        agent, events, prompt, settings=RuntimeSettings(completion_max_continuations=2)
    )

    assert len(agent.calls) == 2
    assert "Delta attention updates" in result
    assert "missing requested final response" in agent.calls[1].prompt
    assert [
        event["payload"]["missing_artifact_kinds"] for event in events.of("trace.message.delta")
    ] == [["response"]]
    terminal_traces = events.of("trace.model.terminal")
    assert [event["payload"]["output_classification"] for event in terminal_traces] == ["empty"]
    assert terminal_traces[0]["payload"]["finish_reason"] == "stop"
    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["payload"]["response_text"] == result


def test_run_job_fails_closed_when_visible_response_recovery_is_exhausted():
    prompt = "Can you provide some real computations on how delta attention is computed"
    agent = FakeAgent([], [])
    events = Published()

    with pytest.raises(RuntimeError, match="without a user-visible response"):
        run_job_with(
            agent, events, prompt, settings=RuntimeSettings(completion_max_continuations=8)
        )

    assert len(agent.calls) == 2
    assert "run.completed" not in events.kinds
    assert events[-1]["event_kind"] == "run.failed"
    assert events[-1]["payload"]["error_type"] == "AgentEmptyResponseError"
    assert [
        event["payload"]["output_classification"] for event in events.of("trace.model.terminal")
    ] == ["empty", "empty"]


def test_run_job_preserves_empty_completion_for_explicit_internal_run():
    agent = FakeAgent([])
    events = Published()

    result = run_job_with(
        agent,
        events,
        "Perform the internal tool handoff.",
        job={
            "messages": [{"role": "tool", "content": "Internal tool handoff."}],
            "metadata": {"internal": True, "visible_in_thread": False},
        },
    )

    assert result == ""
    assert len(agent.calls) == 1
    assert "run.failed" not in events.kinds
    assert events[-1]["event_kind"] == "run.completed"
    assert events[-1]["payload"]["response_text"] == ""


# --- Rigor results-contract enforcement (Intelligence: Pro) -----------------


def test_run_job_enforces_rigor_contract_with_one_continuation():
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
    events = Published()

    run_job_with(
        agent,
        events,
        "Simulate the Duffing oscillator and classify dynamical regimes from "
        "Lyapunov exponents and Poincare sections.",
        job=PRO_MODE,
    )

    assert len(agent.calls) == 2
    assert "results contract" in agent.calls[1].prompt
    [completed] = events.of("run.completed")
    assert "±" in completed["payload"]["response_text"]
    assert "Limitations" in completed["payload"]["response_text"]


def test_run_job_does_not_force_dynamics_rigor_for_nph_prompt():
    response = (
        "The measured Evans index is 0.34 on the selected axial slice. "
        "That measurement can support ventriculomegaly, but it does not by itself "
        "establish normal-pressure hydrocephalus; clinical correlation is required."
    )
    prompt = (
        "Quantitatively assess this CT, estimate the Evans index, and classify NPH; "
        "the radiology report mentions a bifurcation in the disease course."
    )
    agent = FakeAgent([answer(response)])
    events = Published()

    result = run_job_with(agent, events, prompt, job=PRO_MODE)

    assert len(agent.calls) == 1
    assert not [event for event in events if event.get("node_name") == "completion_guard"]
    assert result == response
    [completed] = events.of("run.completed")
    assert completed["payload"]["response_text"] == response


def test_run_job_does_not_force_dynamics_rigor_for_lorenz_literature_review():
    response = (
        "The reviewed sources use the Lorenz system as a canonical example of deterministic "
        "chaos and discuss sensitivity to initial conditions. This is a literature summary, "
        "not a new numerical regime classification."
    )
    prompt = "Run a literature review of the Lorenz chaos study."
    agent = FakeAgent([answer(response)])
    events = Published()

    result = run_job_with(agent, events, prompt, job=PRO_MODE)

    assert len(agent.calls) == 1
    assert not [event for event in events if event.get("node_name") == "completion_guard"]
    assert result == response
    [completed] = events.of("run.completed")
    assert completed["payload"]["response_text"] == response


def test_run_job_does_not_force_dynamics_rigor_for_hrv_with_lorenz_citation():
    response = (
        "The HRV feature summary shows an oscillatory component in the measured signal. "
        "The cited Lorenz example is contextual and does not turn this into a new "
        "dynamical-system regime experiment."
    )
    prompt = (
        "Compute HRV metrics and classify oscillatory regimes while citing the "
        "Lorenz system chaos study."
    )
    agent = FakeAgent([answer(response)])
    events = Published()

    result = run_job_with(agent, events, prompt, job=PRO_MODE)

    assert len(agent.calls) == 1
    assert not [event for event in events if event.get("node_name") == "completion_guard"]
    assert result == response
    [completed] = events.of("run.completed")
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
def test_run_job_does_not_force_dynamics_rigor_across_same_sentence_task_switch(prompt: str):
    response = (
        "The Lorenz simulation is illustrative only. The HRV calculation reports the "
        "requested signal metrics without treating them as a Lorenz-regime experiment."
    )
    agent = FakeAgent([answer(response)])
    events = Published()

    result = run_job_with(agent, events, prompt, job=PRO_MODE)

    assert len(agent.calls) == 1
    assert not [event for event in events if event.get("node_name") == "completion_guard"]
    assert result == response
    [completed] = events.of("run.completed")
    assert completed["payload"]["response_text"] == response


def test_run_job_does_not_force_rigor_or_artifacts_for_negated_code_debug_prompt():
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
    prompt = """Pro mode debug request. Analyze this Python function for correctness.
Do not run a numerical experiment and do not create plots or CSVs.

```python
def normalize_rows(rows):
    totals = [sum(row) for row in rows]
    return [[x / totals[i] for x in row] for i, row in enumerate(rows)]
```

Please answer with findings and a corrected implementation."""
    agent = FakeAgent([answer(response)])
    events = Published()

    run_job_with(agent, events, prompt, job=PRO_MODE)

    assert len(agent.calls) == 1
    assert not [event for event in events if event.get("node_name") == "completion_guard"]
    [completed] = events.of("run.completed")
    assert "Corrected implementation" in completed["payload"]["response_text"]


def test_run_job_requires_failed_task_delegation_fallback_disclosure():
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
    events = Published()

    run_job_with(
        agent,
        events,
        "Run a simulation and verify the classification.",
        job=PRO_MODE,
    )

    assert len(agent.calls) == 2
    assert "task delegation failed" in agent.calls[1].prompt.lower()
    [task_failed] = events.of("tool_call.failed")
    assert task_failed["payload"]["tool_name"] == "task"
    assert task_failed["payload"]["error"] == "subagent stream closed"
    [completed] = events.of("run.completed")
    response_text = completed["payload"]["response_text"]
    assert "Task delegation failed" in response_text
    assert "local fallback verification" in response_text


def test_run_job_treats_invalid_subagent_task_output_as_failed_delegation():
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
    events = Published()

    run_job_with(
        agent,
        events,
        "Analyze this debug workflow and verify the delegation handling.",
        job=PRO_MODE,
    )

    assert len(agent.calls) == 2
    assert "task delegation failed" in agent.calls[1].prompt.lower()
    [task_completed] = events.of("tool_call.completed")
    assert task_completed["payload"]["tool_name"] == "task"
    assert task_completed["payload"]["delegation_failure"] is True
    [completed] = events.of("run.completed")
    response_text = completed["payload"]["response_text"]
    assert "Task delegation failed" in response_text
    assert "local fallback verification" in response_text
