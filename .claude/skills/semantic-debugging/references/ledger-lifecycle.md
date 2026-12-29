# Ledger Lifecycle

## Format
One ledger per trunk, `<YYYY-MM-DD>-<trunk-slug>.md`, kept outside this repository
(`CLAUDE.md` says where to look up the place) and written from
`.claude/skills/semantic-debugging/templates/ledger.md`. It carries two fields (on one line):
`**Branch:** <git-branch>   **Status:** open|converged`.

## Scales to complexity (one rule)
Always a ledger; size proportional to the work. A one-DoD trunk is the Trunk + a
single DoD checkbox (~3 lines). A cross-stream trunk gets the full Branch-log table.
No mode switch, no threshold to argue about.

## Lifecycle
- **Born** at Phase 0 (trunk planted), `Status: open`.
- **Lives** outside this repository, never in git, for the trunk's life (may span
  sessions — that is why it is a file, not session-only TodoWrite).
- **Reaped** at Phase 4 convergence: delete the file, and
  graduate its one durable sentence (decision + any invariant added) to the decision log.

## Stale ledgers
Before planting a trunk, read the `Status: open` ledgers in that place. One whose
`Branch:` is merged into main, deleted or absent is stale: reap it. One that marks "merged to
main" done while git disagrees is a lying DoD: correct it. This is what prevents the migration-baseline-h
class of leftover from accumulating.
