"""What a run still owes after a turn, and how the agent is asked for it."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fake_agent import BARE_RUN, FakeAgent, Published, run_of
from ultra_deepagents.context import AgentRunContext
from ultra_deepagents.run.completion import missing_kinds, requested_artifact_kinds
from ultra_deepagents.run.prompts import completion_prompt
from ultra_deepagents.run.results_contract import missing_rigor_kinds
from ultra_deepagents.run.turn import TurnResult

DYNAMICS_REQUEST = (
    "Simulate the Duffing oscillator and classify dynamical regimes from "
    "Lyapunov exponents and Poincare sections."
)
WHOLE_CONTRACT = [
    "rigor:uncertainty",
    "rigor:sampling",
    "rigor:step_size",
    "rigor:decision_rule",
    "rigor:discriminator",
    "rigor:limitations",
]


def _context(goal: str = DYNAMICS_REQUEST, mode: str = "pro_mode") -> AgentRunContext:
    return replace(BARE_RUN, goal=goal, workflow_hint={"id": mode})


def _output(path: str, kind: str) -> dict[str, Any]:
    return {"payload": {"path": path, "kind": kind, "title": path}}


def test_all_that_is_missing_comes_in_a_fixed_order(tmp_path: Path):
    context = replace(
        _context(f"{DYNAMICS_REQUEST} Plot the regimes and save the code."),
        workspace_root=str(tmp_path / "workspace"),
        artifact_root=str(tmp_path / "artifacts"),
    )
    run = run_of(FakeAgent(), Published(), context=context)
    page = _output("page.html", "report")
    remark = TurnResult(streamed_text="The subagent confirmed it.", delegation_failed=True)

    assert missing_kinds(run, remark, [page]) == [
        "figure",
        "code",
        "response",
        "render_proof",
        "delegation:failed_task_fallback",
        *WHOLE_CONTRACT,
        "rigor:artifact_references",
    ]


def test_a_requested_file_is_missing_until_there_is_one_of_its_kind():
    run = run_of(FakeAgent(), Published(), context=replace(BARE_RUN, goal="Plot a circle."))
    answered = TurnResult(final_text="Here it is.")

    assert missing_kinds(run, answered, [_output("circle.csv", "table")]) == ["figure"]
    assert missing_kinds(run, answered, [_output("circle.png", "figure")]) == []


@pytest.mark.parametrize(
    ("text", "missing"),
    [
        ("The subagent verified it.", ["delegation:failed_task_fallback"]),
        ("Task delegation failed, so I verified it locally without the subagent.", []),
        ("I verified it.", []),
    ],
)
def test_an_answer_does_not_claim_the_work_of_a_subagent_that_failed(text, missing):
    run = run_of(FakeAgent(), Published())

    assert missing_kinds(run, TurnResult(final_text=text, delegation_failed=True), []) == missing
    assert missing_kinds(run, TurnResult(final_text=text), []) == []


def test_the_results_contract_asks_for_all_that_an_answer_leaves_out():
    bare = TurnResult(final_text="Only A=1.5 is chaotic. Done.")
    assert missing_rigor_kinds(_context(), bare, []) == WHOLE_CONTRACT

    satisfied = TurnResult(
        final_text="Classification table: ICs=6, seeds=2, durations=500 and 1000 periods, "
        "step size h=T/200. lambda = 0.112 ± 0.005. Decision rule: classified "
        "only when |lambda| > 3× spread and an independent Poincare discriminator "
        "agrees; otherwise label the row marginal.\n\nLimitations: finite observation time."
    )
    assert missing_rigor_kinds(_context(), satisfied, []) == []


def test_the_results_contract_wants_values_and_not_only_the_words():
    keyword_only = TurnResult(
        final_text="Classification table: ICs and seeds were considered across durations. "
        "The step size was documented. lambda = 0.112 ± 0.005. Decision rule: "
        "use the 3× spread threshold. Poincare section. Limitations: finite time."
    )

    assert missing_rigor_kinds(_context(), keyword_only, []) == [
        "rigor:sampling",
        "rigor:step_size",
        "rigor:decision_rule",
        "rigor:discriminator",
    ]


def test_the_results_contract_reads_a_row_with_all_values():
    structured = TurnResult(
        final_text="Decision rule: definitive chaotic only when |lambda| > 3× spread and "
        "the independent Poincare discriminator agrees; otherwise marginal.\n\n"
        "| A | ICs/seeds | durations | step size | lambda ± spread | discriminator | class |\n"
        "| 1.50 | 3 initial conditions | 80 and 160 drive periods | h=T/200 | "
        "0.112 ± 0.005 | Poincare section agrees | chaotic |\n\n"
        "Artifacts: /outputs/metrics.csv and /outputs/report.md.\n\n"
        "Limitations: finite observation time and limited IC coverage."
    )

    outputs = [_output("outputs/metrics.csv", "table")]
    assert missing_rigor_kinds(_context(), structured, outputs) == []


def test_the_results_contract_reads_the_sampling_from_the_columns_of_a_table():
    answer = TurnResult(
        final_text="Classification table:\n\n"
        "| A | N_obs | ICs | lambda +/- spread | discriminator | class |\n"
        "|---|---|---|---|---|---|\n"
        "| 1.35 | 6T | 3 | -0.241 +/- 0.004 | Poincare agrees 0/3 | marginal |\n"
        "| 1.50 | 9T | 3 | 0.120 +/- 0.033 | Poincare agrees 3/3 | chaotic |\n\n"
        "Step size h = T/80. Decision rule: definitive chaotic only when "
        "|estimate| > 3× spread and an independent discriminator agrees; "
        "otherwise label marginal.\n\n"
        "Artifacts: /outputs/metrics.csv and /outputs/report.md.\n\n"
        "Limitations: finite observation time and small IC coverage."
    )

    assert missing_rigor_kinds(_context(), answer, [_output("metrics.csv", "table")]) == []


def test_the_results_contract_wants_the_files_named():
    outputs = [_output("metrics.csv", "table")]
    text = (
        "Classification table: ICs=6, seeds=2, durations=500 and 1000 periods, "
        "step size h=T/200. lambda = 0.112 ± 0.005. Decision rule: classified "
        "only when |lambda| > 3× spread and an independent Poincare discriminator "
        "agrees; otherwise label the row marginal.\n\nLimitations: finite observation time."
    )

    unnamed = missing_rigor_kinds(_context(), TurnResult(final_text=text), outputs)
    assert unnamed == ["rigor:artifact_references"]
    named = TurnResult(final_text=f"{text}\n\nArtifacts: /outputs/metrics.csv")
    assert missing_rigor_kinds(_context(), named, outputs) == []


@pytest.mark.parametrize(
    "goal",
    [
        "Say hello.",
        "Analyze this Python code and debug the workflow.",
        "Analyze the attached bifurcation diagram for the Lorenz system.",
        "Quantitatively assess this CT, estimate the Evans index, and classify NPH; "
        "the radiology report mentions a bifurcation in the disease course.",
        "Simulate the Lorenz system, then inspect HRV metrics and classify oscillatory regimes.",
        "Simulate the Lorenz system, then process RNA-seq data and classify stable regimes.",
        "Simulate the Lorenz system, then interpret the attached paper and classify "
        "its chaotic regimes.",
        "Simulate the Lorenz system, then evaluate the CT and classify stable regimes of NPH.",
        "Simulate the Lorenz system, then inspect an attached bifurcation diagram "
        "and classify its regimes.",
        "Simulate the Lorenz system, then inspect an HRV Poincare map and classify "
        "oscillatory regimes.",
        "Simulate the Lorenz system, then inspect ECG Lyapunov exponents and classify "
        "oscillatory regimes.",
        "Simulate the Lorenz system, then inspect a bifurcation diagram from the "
        "attached paper and classify its regimes.",
        "Simulate the Lorenz system, then inspect Poincare maps from an HRV recording "
        "and classify oscillatory regimes.",
        "Simulate the Lorenz system, then inspect Lyapunov exponents from an ECG "
        "recording and classify oscillatory regimes.",
        "Simulate the Lorenz system, then analyze Lyapunov exponents from the attached "
        "article and classify chaotic regimes.",
        "Simulate the Lorenz system, then measure Lyapunov exponents for this ECG signal "
        "and classify oscillatory regimes.",
        "Simulate the Lorenz system, then inspect the Duffing oscillator from the "
        "attached paper and classify chaotic regimes.",
    ],
)
def test_the_results_contract_is_only_for_studies_of_a_dynamical_system(goal: str):
    assert missing_rigor_kinds(_context(goal), TurnResult(final_text="Only one."), []) == []


@pytest.mark.parametrize(
    "goal",
    [
        DYNAMICS_REQUEST,
        "Simulate the Lorenz system, then analyze the Lyapunov spectrum and classify "
        "chaotic regimes.",
        "Simulate the Lorenz system, then measure Lyapunov exponents and classify chaotic regimes.",
        "Simulate the Lorenz system, then compute Lyapunov exponents and Poincare "
        "sections, then classify chaotic regimes.",
        "Simulate the Lorenz system, then analyze its Lyapunov spectrum and classify "
        "chaotic regimes.",
        "Simulate the Lorenz system, then compute Lyapunov exponents from its trajectories "
        "and classify chaotic regimes.",
        "Simulate the Lorenz system, then measure Lyapunov exponents for the Lorenz "
        "attractor and classify chaotic regimes.",
        "Simulate the logistic map, then compute Lyapunov exponents over parameter "
        "values and classify chaotic regimes.",
        "Simulate the logistic map, then measure Lyapunov exponents across the parameter "
        "range and classify chaotic regimes.",
        "Simulate the logistic map, then compute Lyapunov exponents at r=3.9 and "
        "classify chaotic regimes.",
    ],
)
def test_the_results_contract_is_for_every_study_of_a_dynamical_system(goal: str):
    turn = TurnResult(final_text="Only one.")

    assert missing_rigor_kinds(_context(goal), turn, []) == WHOLE_CONTRACT
    assert missing_rigor_kinds(_context(goal, mode=""), turn, []) == []  # only in Pro
    assert missing_rigor_kinds(_context(goal), TurnResult(), []) == []  # there is no answer yet


def test_requested_artifacts_ignore_code_blocks_and_negated_plot_requests():
    prompt = """Pro mode debug request. Analyze this Python function for correctness.
Do not run a numerical experiment and do not create plots or CSVs.

```python
def normalize_rows(rows):
    totals = [sum(row) for row in rows]
    return [[x / totals[i] for x in row] for i, row in enumerate(rows)]
```

Please answer with findings and a corrected implementation."""
    assert requested_artifact_kinds(prompt) == []


def test_requested_artifacts_do_not_treat_inference_inputs_or_tool_names_as_outputs():
    prompt = """Run bulk inference using the attached user-trained YOLO model checkpoint.
Provide a report, predictions, summary, verification, and annotated-image archive as durable
outputs. Delegate implementation review to qwen-code-runner if available, but continue locally
if that tool is unavailable. Do not copy the input checkpoint into the outputs."""

    assert requested_artifact_kinds(prompt) == []


def test_requested_artifacts_require_direct_durable_code_and_model_requests():
    prompt = (
        "Train a UNet, save the training code, and return the trained model weights "
        "as durable outputs."
    )

    assert requested_artifact_kinds(prompt) == ["code", "model"]


def test_the_agent_is_asked_for_files_and_for_better_words_in_different_ways():
    rigor_only = completion_prompt(
        ["rigor:uncertainty", "rigor:limitations", "rigor:step_size"], []
    )
    assert "results contract" in rigor_only
    assert "mean ± spread" in rigor_only
    assert "Limitations paragraph" in rigor_only
    assert "step size" in rigor_only
    assert "missing requested durable outputs" not in rigor_only

    mixed = completion_prompt(["figure", "rigor:decision_rule"], [])
    assert "missing artifact kinds exist: figure" in mixed
    assert "decision rule" in mixed
