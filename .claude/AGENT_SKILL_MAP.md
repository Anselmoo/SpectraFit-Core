# Agent → Skill mapping

Generated: 2026-05-09. Regenerated: 2026-07-24 (the 2026-05-09 table pre-dated the skill-catalog
consolidation from 28 specialists to 9 consolidated skills — every mapped skill path it named had
gone missing; `python3 .claude/scripts/validate_agent_skill_map.py` now passes clean).

This file defines the canonical mapping from in-repo agents (`.claude/agents`) to
the corresponding skill documentation folders under `.claude/skills`, where one exists. Not every
agent shadows a skill — several of the current agents are standalone cross-cutting utilities
(CI triage, background jobs) with no single-skill owner, and are marked as such below
rather than forced into an inaccurate mapping.

Keep this file updated when adding, renaming, or removing agents or skills. If
an agent maps to an existing skill that covers the same responsibilities, the
canonical skill path is listed below.

| Agent (`.claude/agents`) | Canonical Skill Path (`.claude/skills/`) | Notes |
|---|---:|---|
| schema-migration-auditor | `.claude/skills/python-stream/` | Audits types, nullability, defaults and enum values across the Pydantic↔serde boundary; names are covered by the `pre-merge-schema-sync` hook. |
| ci-triage | (none) | Reports a GitLab pipeline and classifies a failed job; names the stream skill that owns the fix. |
| cloud-batch-analyzer | (none) | Reads the records of detached pytest/poe jobs; cross-cutting, not skill-specific. |

How to maintain
- When you add a new agent under `.claude/agents`, add a corresponding entry in
  this file. If a full skill already exists that covers the agent, point the
  mapping to that skill folder. If the agent is a cross-cutting utility with no
  single-skill owner, mark it `(none)` explicitly rather than omitting it —
  `validate_agent_skill_map.py` treats every agent as required to appear in the
  table (with a skill or an explicit none), and treats every listed skill path
  as required to exist on disk.

Usage by automation
- `.claude/scripts/validate_agent_skill_map.py` parses this table and checks it
  against the real `.claude/agents/*.agent.md` files and `.claude/skills/*/`
  directories, failing (exit 1) if any agent is missing or any mapped skill
  path doesn't exist. Run it after any agent/skill rename or addition.
