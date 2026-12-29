---
icon: lucide/git-merge
description: GitLab holds the original, GitHub is the public mirror, and a pull request on GitHub is welcome. What happens to it.
tags:
  - Governance
---

# GitHub mirror workflow

SpectraFit-Core is developed on an institutional GitLab instance. The
[repository on GitHub](https://github.com/Anselmoo/SpectraFit-Core) is its public mirror, updated after a
successful pipeline of the main branch on GitLab. You need no account on GitLab to contribute.

## How a pull request lands

1. **Open a pull request against `main` on GitHub**, from a fork, as in any other project. For an idea without
   code, or for a file in a new place, open an issue first: not every folder of the project is on the mirror.
2. **The checks run.** GitHub Actions tests the change. The status `claude-review-gate` belongs to an automated
   review. For a pull request from outside it stays red until a maintainer has looked at it, so a red light there
   says nothing about your change.
3. **A maintainer reviews and merges it** as one commit under your name. Others who committed to the
   pull request are named in it as co-authors.
4. **The commit is carried over to GitLab** with its author, date and message. You have nothing to do for that, and the
   next update of the mirror keeps the change.

A commit on GitHub that comes from GitLab has the author `spectrafit-core-sync[bot]`. It bundles
the work since the last update.

## Next steps

- **Set up the project and run the checks**: [Setup](setup.md).
- **Add a model or a solver**: [Extending SpectraFit-Core](extending.md).
