# Codex development setup

This setup configures the coding assistant used to develop Ultra. Product runtime
models, prompts, tools, and deployed behavior are separate configuration.

## Instruction layout

- [Root AGENTS.md](../../AGENTS.md) contains the working agreement, authority map, and routing.
- [Go](../../backend/controlplane/AGENTS.md), [runtime](../../backend/deepagents_runtime/AGENTS.md), and [frontend](../../frontend/AGENTS.md) add subsystem guidance. Root-started tasks are told to read the applicable file explicitly.
- Repository skills live in `.agents/skills`. Go/NATS and UI guidance are portable; the production deployment skill is local and ignored because it contains operational access details.
- `.claude/skills` entrypoints, when present locally, forward to the canonical project skills. They are compatibility adapters, not a second maintained rule set.
- Local `.claude/napkin.md` is a short index of corrections and user preferences. Topic notes under `.claude/memory` load only when relevant. Historical snapshots are not current instructions.
- Interactive work inherits the user's selected Codex model, reasoning effort, permissions, and tools.

## Scheduled runs

Ultra's scheduled Codex work uses GPT-6.3 Astra (`gpt-6.3-astra`) with reasoning effort `max`.
The daily UI/UX ratchet and weekly scientific audit store both settings on their schedules.
The weekly instruction evidence audit inherits them from its target chat. Skills and any
requested delegated work inherit the invoking run's selection.

## Working with Codex

- State the outcome, constraints, and evidence needed. Leave routine implementation choices to the model.
- Carry authorized work to completion. Ask about material unresolved decisions, and prepare a reviewable result before requesting additional authority.
- Use skills for non-obvious domain knowledge. Avoid generic development rituals, compulsory plans/review waves, and unverified “open bug” lists.
- When delegation is enabled, use independent investigations or focused review and isolate concurrent writers. Use one agent for sequential or localized work.
- Keep verification proportional. Complete relevant checks and stop when they establish the requested outcome.

## Validation and maintenance

Run `make codex-verify` after changing this setup. It checks that required guidance
exists, skill metadata is present, local Markdown links resolve and are neither
ignored nor outside the repository, `#heading` fragments name a heading in the same
or the linked Markdown file, and ignore rules keep portable guidance discoverable
while excluding private access. It then runs the validator's behavior tests. It is
portable and does not require private config, deployment access, or a model call.
PR CI runs the same target on a clean checkout. A link to an untracked file passes
locally but fails there, so commit new link targets before a local pass means
anything.

This validator checks structure, not the truth of every instruction. When
changing a rule, check its source in current code or tooling and try it against a
representative task. Keep a rule only when it changes a useful decision. Store a
stable invariant near its subsystem; keep short-lived observations out of global
guidance. Do not edit bundled plugin/system skills to customize this repository.

Start a fresh Codex task after changing global configuration or the instruction
chain. Codex loads [AGENTS.md at task startup](https://learn.chatgpt.com/docs/agent-configuration/agents-md);
[skills use progressive disclosure](https://learn.chatgpt.com/docs/build-skills)
and can refresh independently.
