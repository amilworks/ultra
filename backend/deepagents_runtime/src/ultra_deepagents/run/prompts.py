"""What the runner tells the model when a turn did not finish the run."""

from __future__ import annotations

from typing import Any

from ultra_deepagents.progress_guard import ProgressStallVerdict

_RIGOR_INSTRUCTIONS = {
    "rigor:uncertainty": (
        "report every decision-relevant estimate as mean ± spread (from multiple "
        "seeds/initial conditions and durations), including clearly-resolved cases"
    ),
    "rigor:sampling": (
        "state the numeric sampling basis for each decision-relevant result: at least "
        "3 initial conditions or seeds and at least two observation durations"
    ),
    "rigor:step_size": (
        "state the actual numerical step size or time-step resolution used for the "
        "decision-relevant estimates"
    ),
    "rigor:decision_rule": (
        "state the classification decision rule verbatim (definitive class only when "
        "|estimate| > 3× its spread and an independent discriminator agrees; otherwise "
        "marginal) and show it applied per row"
    ),
    "rigor:discriminator": (
        "name the independent non-primary discriminator and whether it agrees with each "
        "classification (for example Poincare section, phase portrait, bifurcation, "
        "held-out metric, or other domain-appropriate check)"
    ),
    "rigor:limitations": (
        "include a short Limitations paragraph in the chat answer itself (finite "
        "observation time, integrator artifacts, basin/initial-condition coverage, "
        "absent literature lookup)"
    ),
    "rigor:artifact_references": (
        "reference the durable output artifacts by path in the chat answer so the "
        "user can trace the claims to collected code, data, figures, or reports"
    ),
}
_DELEGATION_INSTRUCTIONS = {
    "delegation:failed_task_fallback": (
        "a task delegation failed and no task call completed successfully; revise "
        "the answer so it does not claim delegated/subagent verification succeeded. "
        "Explicitly state that task delegation failed and, if applicable, that a "
        "local fallback verification was used instead."
    ),
}
_RENDER_PROOF_PROMPT = (
    "An HTML deliverable exists but no passing render proof was found. Load the FINAL "
    "page file in the sandbox's headless Chromium "
    "(PLAYWRIGHT_BROWSERS_PATH=/root/.cache/ms-playwright) with network disabled, and "
    "require all of: zero console errors, zero page errors, and at least one exercised "
    "interaction whose effect you assert (for example a control changes a readout or "
    "canvas pixels). Only when the check passes, save the evidence JSON — at minimum "
    '{"console_errors": [], "page_errors": []} — under diagnostics/report_preview/ in '
    "the workspace (e.g. diagnostics/report_preview/<page>.console.json). If the check "
    "fails, fix the page first; do not write the evidence file for a failing page. "
    "Bound the check with the execute tool's timeout parameter."
)


def completion_prompt(
    *,
    missing_kinds: list[str],
    artifact_events: list[dict[str, Any]],
) -> str:
    rigor_kinds = [kind for kind in missing_kinds if kind.startswith("rigor:")]
    delegation_kinds = [kind for kind in missing_kinds if kind.startswith("delegation:")]
    delivery_kinds = [
        kind
        for kind in missing_kinds
        if not kind.startswith("rigor:") and not kind.startswith("delegation:")
    ]
    if not delivery_kinds:
        prompts = []
        if delegation_kinds:
            prompts.append(_delegation_prompt(delegation_kinds))
        if rigor_kinds:
            prompts.append(_rigor_prompt(rigor_kinds))
        return "\n\n".join(prompt for prompt in prompts if prompt)

    current_outputs = _current_output_summary(artifact_events)
    current_outputs_text = "\n".join(current_outputs) if current_outputs else "- none yet"
    missing = ", ".join(delivery_kinds)
    if delivery_kinds == ["response"]:
        intro = "The previous attempt ended with a missing requested final response."
    else:
        intro = (
            "The previous attempt ended with missing requested durable outputs "
            f"or final response: {missing}."
        )
    prompt = (
        f"{intro}\n"
        "Continue autonomously in the same workspace. If code was written to generate "
        "the missing output, call execute to run it, fix any errors, and verify the "
        "requested files exist with ls or another lightweight file check. Save durable "
        "deliverables under /outputs, /workspace/outputs, or top-level /workspace so "
        "the backend can collect them. Do not treat the task as complete until the "
        f"missing artifact kinds exist: {missing}.\n"
        "If the only missing item is response, do not rewrite files unnecessarily; "
        "write the requested final answer now, including the requested explain, "
        "summary, comparison, interpretation, or limitations text based only on the "
        "verified outputs.\n"
        "Current durable outputs detected:\n"
        f"{current_outputs_text}"
    )
    if "render_proof" in delivery_kinds:
        prompt += "\n" + _RENDER_PROOF_PROMPT
    if delegation_kinds:
        prompt += "\n" + _delegation_prompt(delegation_kinds)
    if rigor_kinds:
        prompt += "\n" + _rigor_prompt(rigor_kinds)
    return prompt


def _delegation_prompt(delegation_kinds: list[str]) -> str:
    requirements = "\n".join(
        f"- {_DELEGATION_INSTRUCTIONS[kind]}"
        for kind in delegation_kinds
        if kind in _DELEGATION_INSTRUCTIONS
    )
    return (
        "The previous answer overstated delegation evidence. Revise the final "
        "answer now:\n"
        f"{requirements}\n"
        "Keep verified local results, but make the delegation status honest."
    )


def _rigor_prompt(rigor_kinds: list[str]) -> str:
    requirements = "\n".join(
        f"- {_RIGOR_INSTRUCTIONS[kind]}" for kind in rigor_kinds if kind in _RIGOR_INSTRUCTIONS
    )
    return (
        "This Pro-intelligence run has a mandatory results contract, and the final "
        "answer is missing required elements. Revise the final answer now (rerun "
        "computations only if a required number was never computed):\n"
        f"{requirements}\n"
        "Keep everything already correct; output the complete revised final answer."
    )


def idle_prompt(
    *,
    timeout_seconds: float,
    artifact_events: list[dict[str, Any]],
) -> str:
    current_outputs = _current_output_summary(artifact_events)
    current_outputs_text = "\n".join(current_outputs) if current_outputs else "- none yet"
    return (
        "The previous Deep Agents model stream went idle after "
        f"{timeout_seconds:g}s with no new events while no tool call was active. "
        "Continue autonomously in the same workspace. Read the existing files and "
        "logs first — do NOT re-run a step whose output already exists. If an output "
        "exists but is empty or invalid, treat that as a KNOWN failure to diagnose "
        "differently: read its error/log, form a new hypothesis, and change your "
        "approach — do not blindly re-run the command that produced it. For a "
        "multi-step rebuild or debug loop, hand the whole loop to a coding subagent, "
        "if this run has one, with a concrete, checkable done-when rather than "
        "re-running steps inline. Then either continue the next genuinely-new step "
        "or, if no further distinct approach remains, finalize the requested answer "
        "honestly with the current results and state clearly what did not converge.\n"
        "Current durable outputs detected:\n"
        f"{current_outputs_text}"
    )


def disconnect_prompt(
    *,
    artifact_events: list[dict[str, Any]],
) -> str:
    current_outputs = _current_output_summary(artifact_events)
    current_outputs_text = "\n".join(current_outputs) if current_outputs else "- none yet"
    return (
        "The previous Deep Agents model stream was cut off by a transient provider "
        "connection drop; the turn's partial output was discarded. Continue "
        "autonomously in the same workspace. Read the existing files and logs first — "
        "do NOT re-run a step whose output already exists. Resume from the last "
        "confirmed tool result and durable workspace state, complete the remaining "
        "genuinely-new steps, and return one complete final answer.\n"
        "Current durable outputs detected:\n"
        f"{current_outputs_text}"
    )


def degeneration_prompt(
    *,
    artifact_events: list[dict[str, Any]],
) -> str:
    current_outputs = _current_output_summary(artifact_events)
    current_outputs_text = "\n".join(current_outputs) if current_outputs else "- none yet"
    return (
        "The previous provider turn was stopped because its generated reasoning entered "
        "a malformed repetitive token loop. Discard that turn's reasoning and restart "
        "from the last confirmed user request, tool result, and durable workspace state. "
        "Do not quote, summarize, or continue the malformed text. Read existing outputs "
        "before running anything again; do not repeat completed work. Then finish the "
        "remaining analysis and return one complete, coherent final answer. If a valid "
        "answer cannot be produced from verified results, say exactly what remains "
        "unresolved instead of emitting partial reasoning.\n"
        "Current durable outputs detected:\n"
        f"{current_outputs_text}"
    )


def protocol_leak_prompt(
    *,
    artifact_events: list[dict[str, Any]],
) -> str:
    current_outputs = _current_output_summary(artifact_events)
    current_outputs_text = "\n".join(current_outputs) if current_outputs else "- none yet"
    return (
        "The previous provider turn was stopped because malformed internal tool protocol "
        "escaped into its visible response. Discard that entire response: do not quote, "
        "summarize, or continue it. Do not call another tool in this recovery. Use only the "
        "original user request, already-confirmed tool results, and durable workspace outputs "
        "to return one complete, self-contained final answer now. Include the substantive "
        "calculations, conclusions, and links to relevant durable outputs; do not mention this "
        "recovery or emit provider control syntax. If the verified state is insufficient, state "
        "the exact limitation in a normal user-facing answer instead of returning protocol text.\n"
        "Current durable outputs detected:\n"
        f"{current_outputs_text}"
    )


def stall_prompt(
    *,
    verdict: ProgressStallVerdict,
    artifact_events: list[dict[str, Any]],
) -> str:
    current_outputs = _current_output_summary(artifact_events)
    current_outputs_text = "\n".join(current_outputs) if current_outputs else "- none yet"
    scope_clause = f" (in {verdict.scope})" if verdict.scope else ""
    repeated_lines = (
        "\n".join(f"- {repeats}x: {command}" for command, repeats in verdict.repeated_commands)
        or "- (commands unavailable)"
    )
    return (
        f"Progress stall detected{scope_clause}: the last {verdict.stall_count} sandbox "
        "executions repeated earlier commands whose output did not change. Repeated most:\n"
        f"{repeated_lines}\n"
        "Stop re-running these. Choose ONE different path now:\n"
        "1. Diagnose differently - read the failing output/logs on disk, form a NEW "
        "hypothesis, and CHANGE the code or inputs before any re-run.\n"
        "2. If waiting on something, replace repeated polling with a single blocking "
        "command that has a timeout.\n"
        "3. If no further distinct approach remains, finalize the requested answer "
        "honestly with the current results and state clearly what did not converge and why.\n"
        "Do not re-run any repeated command unless you changed the code, inputs, or "
        "environment first.\n"
        "Current durable outputs detected:\n"
        f"{current_outputs_text}"
    )


def stall_exhausted_notice(verdict: ProgressStallVerdict) -> str:
    scope_clause = f" (in {verdict.scope})" if verdict.scope else ""
    return (
        f"Progress-stall guard{scope_clause}: corrective re-prompts are exhausted after "
        "repeated non-progressing sandbox executions. Ending the working loop and "
        "finalizing the run honestly with the results produced so far."
    )


def _current_output_summary(artifact_events: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for event in artifact_events:
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        kind = str(payload.get("kind") or "artifact").strip()
        path = str(payload.get("path") or payload.get("relative_path") or "").strip()
        title = str(payload.get("title") or event.get("message") or path or "output").strip()
        if path:
            lines.append(f"- {kind}: {title} ({path})")
        else:
            lines.append(f"- {kind}: {title}")
    return lines
