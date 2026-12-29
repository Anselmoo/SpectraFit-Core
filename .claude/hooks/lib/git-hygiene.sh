#!/usr/bin/env bash
# git-hygiene.sh — shared library for git/worktree hygiene guards.
#
# Source this file; do NOT execute it directly.
#
# Exported functions:
#   check_branch_freshness  — warn if HEAD is behind upstream or base lags main
#   prune_worktrees         — remove merged worktrees; flag unmerged ones
#
# Environment knobs:
#   GIT_HYGIENE_OFF=1       → whole library no-ops (both functions silently exit 0)
#   GIT_HYGIENE_PRUNE_OFF=1 → prune_worktrees warns but never auto-removes anything
#
# Behaviour contract:
#   • NEVER block (never exit non-zero) — warn to stderr, always exit 0
#   • Fail-open: on any git error / offline / detached HEAD / not-a-repo, exit 0 silently
#   • Key off @{upstream} and local main — do NOT hardcode origin/main
#   (origin is a stale GitHub mirror in this repo; gitlab == local main is canonical)

# Guard against double-sourcing
if [[ "${_GIT_HYGIENE_LIB_LOADED:-}" == "1" ]]; then return 0; fi
_GIT_HYGIENE_LIB_LOADED=1

# ---------------------------------------------------------------------------
# check_branch_freshness
#
# 1. git fetch --quiet (timeout 10 s, fail-open)
# 2. If HEAD is behind @{upstream}: warn "N commits behind <upstream>; pull first"
# 3. If merge-base(HEAD, main) is behind local main: warn "base is M commits behind main; rebase"
# 4. If a `gitlab` remote exists (the actual primary/source-of-truth remote in
#    this repo), fetch it
#    explicitly and compare merge-base(HEAD, gitlab/main) against gitlab/main's
#    tip DIRECTLY — not via local `main`. Check (3) trusts that local `main`
#    already mirrors `gitlab/main`; when local `main` is stale it reports "no
#    drift", and the bare `git fetch` in step 1 fetches `origin` (the GitHub
#    mirror), not `gitlab`. This check queries
#    the remote directly so a stale local `main` can no longer mask real
#    divergence.
# Skips cleanly when: no upstream, detached HEAD, no 'main' branch, not a repo.
# ---------------------------------------------------------------------------
check_branch_freshness() {
    # Global kill switch
    if [[ "${GIT_HYGIENE_OFF:-0}" == "1" ]]; then return 0; fi

    # Must be inside a git repo
    git rev-parse --git-dir >/dev/null 2>&1 || return 0

    # ---- fetch (fail-open: any error → continue) -------------------------
    # Use a short timeout so offline sessions don't stall.
    if command -v timeout >/dev/null 2>&1; then
        timeout 10 git fetch --quiet 2>/dev/null || true
    else
        # macOS gtimeout or just skip; still fail-open
        git fetch --quiet 2>/dev/null || true
    fi

    # ---- check (a): HEAD behind @{upstream} ------------------------------
    local upstream
    upstream="$(git rev-parse --abbrev-ref --symbolic-full-name '@{upstream}' 2>/dev/null)" || upstream=""

    if [[ -n "$upstream" ]]; then
        local behind
        behind="$(git rev-list --count 'HEAD..@{upstream}' 2>/dev/null)" || behind=""
        if [[ -n "$behind" && "$behind" -gt 0 ]]; then
            echo "git-hygiene: HEAD is $behind commit(s) behind $upstream; pull first (GIT_HYGIENE_OFF=1 to silence)" >&2
        fi
    fi

    # ---- check (b): merge-base(HEAD, main) behind local main -------------
    # Only when a local 'main' branch exists.
    local main_branch="main"
    if ! git rev-parse --verify --quiet "$main_branch" >/dev/null 2>&1; then
        # Try 'master' as a fallback
        if git rev-parse --verify --quiet "master" >/dev/null 2>&1; then
            main_branch="master"
        else
            return 0  # no main/master → skip
        fi
    fi

    # Detached HEAD → skip the base-check (no branch to compare)
    local current_branch
    current_branch="$(git rev-parse --abbrev-ref HEAD 2>/dev/null)" || return 0
    if [[ "$current_branch" == "HEAD" ]]; then return 0; fi

    # If we ARE on main, nothing to compare
    if [[ "$current_branch" == "$main_branch" ]]; then return 0; fi

    local merge_base main_head
    merge_base="$(git merge-base HEAD "$main_branch" 2>/dev/null)" || return 0
    main_head="$(git rev-parse "$main_branch" 2>/dev/null)" || return 0

    if [[ "$merge_base" != "$main_head" ]]; then
        local behind_main
        behind_main="$(git rev-list --count "$merge_base..$main_branch" 2>/dev/null)" || behind_main="?"
        echo "git-hygiene: base is $behind_main commit(s) behind main; consider rebasing to work on the latest (GIT_HYGIENE_OFF=1 to silence)" >&2
    fi

    # ---- check (c): merge-base(HEAD, gitlab/main) behind gitlab/main -----
    # Only when a `gitlab` remote is configured (this repo's canonical/primary
    # remote). Explicitly fetch it: the
    # generic `git fetch` in step 1 does not necessarily touch `gitlab`, and
    # local `main` can silently lag it (see the doc comment above).
    if git remote get-url gitlab >/dev/null 2>&1; then
        if command -v timeout >/dev/null 2>&1; then
            timeout 10 git fetch --quiet gitlab main 2>/dev/null || true
        else
            git fetch --quiet gitlab main 2>/dev/null || true
        fi

        if git rev-parse --verify --quiet "gitlab/main" >/dev/null 2>&1; then
            local gitlab_merge_base gitlab_head
            gitlab_merge_base="$(git merge-base HEAD "gitlab/main" 2>/dev/null)" || gitlab_merge_base=""
            gitlab_head="$(git rev-parse "gitlab/main" 2>/dev/null)" || gitlab_head=""

            if [[ -n "$gitlab_merge_base" && -n "$gitlab_head" && "$gitlab_merge_base" != "$gitlab_head" ]]; then
                local behind_gitlab
                behind_gitlab="$(git rev-list --count "$gitlab_merge_base..gitlab/main" 2>/dev/null)" || behind_gitlab="?"
                echo "git-hygiene: WARNING — this branch's base is $behind_gitlab commit(s) behind gitlab/main (the canonical remote), independent of local main's freshness. A concurrent session may have already landed work overlapping yours — run \`git log HEAD..gitlab/main --oneline\` before continuing (GIT_HYGIENE_OFF=1 to silence)." >&2
            fi
        fi
    fi

    return 0
}

# ---------------------------------------------------------------------------
# prune_worktrees
#
# Iterates `git worktree list --porcelain`:
#   • A worktree whose folder is not there → flagged, stays registered: its disk may be away
#   • For each non-current, non-locked worktree:
#       - branch merged into main → `git worktree remove` (unless PRUNE_OFF=1), never with
#         --force: git refuses if a file is changed or untracked, and the worktree stays.
#         Ignored files (.gitignore, .git/info/exclude) do not hold it back
#       - branch without a commit of its own → flagged: its tip is a commit main itself
#         went through, or the branch never moved since it was created here
#       - files hidden from git (assume-unchanged, skip-worktree) or another worktree
#         inside → flagged
#       - branch NOT merged → flagged for review (never auto-removed)
#       - locked → untouched
# Prints summary: "removed M merged, flagged K for review"
# ---------------------------------------------------------------------------
prune_worktrees() {
    # Global kill switch
    if [[ "${GIT_HYGIENE_OFF:-0}" == "1" ]]; then return 0; fi

    # Must be inside a git repo
    git rev-parse --git-dir >/dev/null 2>&1 || return 0

    local prune_off="${GIT_HYGIENE_PRUNE_OFF:-0}"

    # Resolve the current worktree path (to avoid touching it)
    local current_wt
    current_wt="$(git rev-parse --show-toplevel 2>/dev/null)" || return 0

    # Determine main branch name
    local main_branch="main"
    if ! git rev-parse --verify --quiet "$main_branch" >/dev/null 2>&1; then
        if git rev-parse --verify --quiet "master" >/dev/null 2>&1; then
            main_branch="master"
        else
            main_branch=""
        fi
    fi

    # Parse worktree list
    local removed=0 flagged=0

    # Resolve the primary (main) worktree path — always first in porcelain output
    local primary_wt
    primary_wt="$(git worktree list --porcelain 2>/dev/null | awk '/^worktree /{print substr($0,10); exit}')" || primary_wt=""

    # Why a merged worktree has to stay, empty if nothing speaks against its removal.
    _reason_to_keep() {
        local path="$1" branch="$2" tip moves
        tip="$(git rev-parse --verify --quiet "refs/heads/$branch")" || tip=""
        moves="$(git reflog show "refs/heads/$branch" -- 2>/dev/null | wc -l)" || moves=0
        if [[ -z "$tip" || "$moves" -le 1 ]] ||
            git rev-list --first-parent "$main_branch" 2>/dev/null | grep -Fx "$tip" >/dev/null; then
            echo "the branch has no commit of its own"
        elif git worktree list --porcelain 2>/dev/null | grep -F "worktree $path/" >/dev/null; then
            echo "another worktree is inside"
        elif git -C "$path" ls-files -v 2>/dev/null | grep '^[a-zS]' >/dev/null; then
            echo "it has files hidden from git"
        fi
    }

    _process_worktree() {
        local path="$1" branch="$2" locked="$3"

        # Skip the current worktree (where we're running from)
        if [[ "$path" == "$current_wt" ]]; then return; fi
        # Skip the primary/main worktree (first entry — never auto-remove it)
        if [[ "$path" == "$primary_wt" ]]; then return; fi
        # Skip bare worktrees (no branch)
        if [[ -z "$branch" ]]; then return; fi
        # Skip locked worktrees
        if [[ -n "$locked" ]]; then return; fi

        # Its disk may only be away for now, so git must not forget it.
        if [[ ! -d "$path" ]]; then
            echo "git-hygiene: kept worktree '$path' (branch: $branch) — its folder is not there; if it is gone for good, run: git worktree prune" >&2
            flagged=$((flagged+1))
            return
        fi

        # Determine if branch is merged into main
        local is_merged=0
        if [[ -n "$main_branch" ]]; then
            if git branch --merged "$main_branch" --format='%(refname:short)' 2>/dev/null | grep -Fxq "$branch" 2>/dev/null; then
                # Ensure it's not main itself
                if [[ "$branch" != "$main_branch" ]]; then
                    is_merged=1
                fi
            fi
        fi

        local reason=""
        [[ "$is_merged" == "1" ]] && reason="$(_reason_to_keep "$path" "$branch")"

        if [[ -n "$reason" ]]; then
            echo "git-hygiene: kept worktree '$path' (branch: $branch) — $reason" >&2
            flagged=$((flagged+1))
        elif [[ "$is_merged" == "1" ]]; then
            if [[ "$prune_off" == "1" ]]; then
                echo "git-hygiene: merged worktree '$path' (branch: $branch) — would auto-remove (GIT_HYGIENE_PRUNE_OFF=1, skipping)" >&2
                flagged=$((flagged+1))
            else
                if git -c status.showUntrackedFiles=all worktree remove "$path" 2>/dev/null; then
                    echo "git-hygiene: removed merged worktree '$path' (branch: $branch)" >&2
                    removed=$((removed+1))
                else
                    echo "git-hygiene: kept merged worktree '$path' (branch: $branch) — it has unsaved files or git could not remove it" >&2
                    flagged=$((flagged+1))
                fi
            fi
        else
            # Unmerged — flag only
            echo "git-hygiene: worktree '$path' (branch: $branch) has unmerged commits — flagged for review (not auto-removed)" >&2
            flagged=$((flagged+1))
        fi
    }

    # Parse `git worktree list --porcelain` output
    # Format: blank-line-separated stanzas with keys: worktree, HEAD, branch, bare, locked, prunable
    local _path="" _branch="" _locked=""
    while IFS= read -r line || [[ -n "$line" ]]; do
        if [[ -z "$line" ]]; then
            # End of stanza — process it
            if [[ -n "$_path" ]]; then
                _process_worktree "$_path" "$_branch" "$_locked"
            fi
            _path=""; _branch=""; _locked=""
            continue
        fi
        case "$line" in
            worktree\ *)  _path="${line#worktree }"; _branch=""; _locked="" ;;
            branch\ *)    _branch="${line#branch refs/heads/}" ;;
            locked*)      _locked="yes" ;;
        esac
    done < <(git worktree list --porcelain 2>/dev/null; echo "")
    # Process last stanza if file doesn't end with blank line
    if [[ -n "$_path" ]]; then
        _process_worktree "$_path" "$_branch" "$_locked"
    fi

    echo "git-hygiene: worktree sweep — removed $removed merged, flagged $flagged for review" >&2
    return 0
}
