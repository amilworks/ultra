# Developing Ultra with Codex

These instructions govern development of this repository. The agent prompts and
skills under `backend/deepagents_runtime/skills/` belong to the product; do not
change them merely to configure the coding assistant.

## Working agreement

- Carry an authorized change through implementation and proportionate verification. Infer routine choices from current code and the conversation. Ask when an unresolved choice changes the intended behavior or scope.
- Inspect scoped Git status before editing. Preserve unrelated changes and keep formatting, staging, and commits scoped to the task. Separate concurrent implementation tasks with worktrees; coordinate shared services as well as files.
- Use the smallest useful workflow. A local change rarely needs a formal plan. For a complex change, identify the affected contracts and completion evidence before editing.
- When delegation is requested or enabled, give agents independent questions and concrete outputs. Prefer read-only investigation and review; keep one owner for overlapping code. Inherit the selected model unless the user requests a different one.
- Follow the current user request over defaults in skills or memory. Prepare all authorized work before asking for additional authority. A deploy request can authorize its normal steps; a development task alone does not authorize production mutation.
- Stop when the requested outcome and relevant checks are satisfied. If repeated attempts provide no new evidence, change the diagnosis or report the concrete blocker; do not repeat subjective review loops.

## Read the guidance for the affected area

Read the relevant nested file even when this task starts at the repository root:

| Work | Guidance |
| --- | --- |
| Go control plane, HTTP, store, NATS | [backend/controlplane/AGENTS.md](backend/controlplane/AGENTS.md) |
| Python worker, execution, tools, product agent runtime | [backend/deepagents_runtime/AGENTS.md](backend/deepagents_runtime/AGENTS.md) |
| React, viewer, composer, browser behavior | [frontend/AGENTS.md](frontend/AGENTS.md) |
| Choosing tests, generation, release evidence | [verification guide](.agents/guidance/verification.md) |
| Maintaining this Codex setup | [Codex setup](.agents/guidance/codex.md) |

Use the relevant project skill: [Go/NATS](.agents/skills/go-nats-development/SKILL.md)
for transport/control-plane changes and [shadcn UI](.agents/skills/shadcn-ui/SKILL.md)
for components, charts, and visual tokens. Load only the references needed for the
affected behavior. Personal deployment access stays in local, ignored skills.

## Sources of truth

- Go and PostgreSQL own durable product state. NATS transports at-least-once messages; Python executes leased work; the frontend projects durable truth.
- Trace shared fields from producer through durable consumer, API, frontend normalization, and replay tests. Preserve ownership, idempotency, ordering, lease fencing, and terminal immutability.
- Edit the sqlc sources, then regenerate through `make control-generate`. Generated code is not the source of truth. `backend/controlplane/api/openapi.yaml` is written by hand, and tests read it.
- `backend/shared/` has what several languages must agree on: the statuses, events, queues and headers of a run, the limits of image requests, the special image formats, and the recipes of video exports. A test on each side compares its names and numbers with these files.
- Scientific behavior needs source identity, selectors, units, calibration, and numeric evidence. A plausible image or successful HTTP response alone cannot qualify it.
- Use current code, tests, package manifests, and CI as authority. Local `.claude/napkin.md`, when present, is a short correction index; its topic notes are conditional context, not a task list.

## Completion and review

Choose checks using the [verification guide](.agents/guidance/verification.md).
Report what changed, what actually ran, and any relevant skipped or unavailable
proof. Keep checks tied to the changed behavior; instruction-only edits do not
require a full product build.

## Code Review Rules

- Flag ownership or lease checks bypassed by retries, stale responses, or alternate endpoints.
- Flag a changed wire/schema field whose producer, consumer, generated representation, or replay behavior is inconsistent.
- Flag scientific selectors or units omitted from validation, cache identity, provenance, or a promised sibling view.
- Flag recovery that discards an uncertain mutation or resumable checkpoint before an authoritative receipt.
- Prioritize demonstrable correctness and regression risks. Leave mechanical style checks to tooling.
