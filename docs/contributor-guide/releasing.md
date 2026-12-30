---
icon: lucide/rocket
description: Checklist for cutting a release -- the one-time setup of environments and trusted publishers, the version bump, the check of the packed files, the tag on GitLab and then on GitHub, the approval for PyPI, and the Zenodo DOI of a final version.
tags:
  - Governance
  - CI
---

# Cutting a release

This page is the checklist for a release of `spectrafit-core`, in the order in
which a maintainer does it. An alpha, a beta, a release candidate and a final
version all go the same way: from the tag to TestPyPI, and after an approval to
PyPI. Only a final version gets a Zenodo DOI. Which kind of version to choose is
covered in [`pyproject.toml`, explained](project-configuration.md#versioning-rrt).

In short:

1. Bump the version on `develop` and merge `develop` into `main`.
2. Look at the checks of the packed files.
3. Wait until the sync has brought the merge commit to GitHub, then tag it on GitLab.
4. Tag the matching commit on GitHub. This starts the release.
5. Approve the upload to PyPI.
6. Name the next pre-release in `pyproject.toml`.

## Prerequisites (once)

**All of this has to exist before the first tag.** GitHub creates a missing
environment by itself when a workflow names it, and that environment has no
reviewer. The job `pypi-guard` asks GitHub for the setting and stops the run when
`pypi` has no required reviewer. It cannot see whether the reviewer is the right one.

1. **Three GitHub deployment environments** on `Anselmoo/SpectraFit-Core`
   (*Settings > Environments*):
    - **`testpypi-dev`** -- no reviewer, limited to the branch `main`.
    - **`testpypi`** -- no reviewer, limited to tags matching `v*`.
    - **`pypi`** -- one required reviewer (`Anselmoo`), limited to tags matching
      `v*`.
2. **Trusted publishers** for the project `spectrafit-core`, owner `Anselmoo`,
   repository `SpectraFit-Core`:

    | Index | Workflow | Environment |
    | --- | --- | --- |
    | TestPyPI | `testpypi-dev.yml` | `testpypi-dev` |
    | TestPyPI | `release.yml` | `testpypi` |
    | PyPI | `release.yml` | `pypi` |

    No token is stored anywhere. Each publisher accepts only its own workflow
    file in its own environment.
3. **A rule for the release tags** (*Settings > Rules > Rulesets*, a tag ruleset for
   `v*`): *Restrict updates* and *Restrict deletions*, with an empty bypass list. A
   tag that was pushed cannot be moved or removed then. The run checks it once more:
   each upload and the GitHub Release stop if the tag no longer names the commit that
   was built. But without the rule a tag can still be moved after the release.
4. **The deploy key of the mirror** on the machine of the maintainer who sets the
   tags. It is the only access to GitHub that the steps below need.
5. **Enable Zenodo's GitHub integration** before the first *final* tag: sign
   in at [zenodo.org](https://zenodo.org) with the GitHub account that owns
   the mirror, open the GitHub integration page, and flip the toggle for
   `Anselmoo/SpectraFit-Core` to on. Zenodo then watches the repository for
   new, non-prerelease GitHub Releases; nothing further needs to be done
   there. A pre-release does not need it, because Zenodo
   does not archive a GitHub prerelease.

## Development versions

A push to `main` on GitHub that comes from the sync starts the upload of a
development version to TestPyPI, for example `0.2.0a1.dev20270104120000`
(`.github/workflows/testpypi-dev.yml`). Work that was merged on GitHub uploads
nothing, and when several pushes follow each other quickly, GitHub may run only the
last one. The number in front of `.dev` is
`next_prerelease` under `[tool.spectrafit]` in `pyproject.toml`. It is always the
**next** pre-release, because `0.2.0a1.dev...` sorts before `0.2.0a1`. The
workflow refuses to upload when that version is tagged already, or when it leaves
out a number (`0.2.0a3` directly after `0.2.0a1`).

A development version never goes to PyPI. `release.yml` reads the version from
the metadata of every file and refuses anything but a final version, an alpha, a
beta or a release candidate.

## Step 1 -- bump the version

1. Run `rrt bump` with the version in semver spelling. One bump updates the
   metadata of all packages and the changelog:

    | In the source files | In the packages and on the index | Tag |
    | --- | --- | --- |
    | `0.2.0-alpha.1` | `0.2.0a1` | `v0.2.0a1` |
    | `0.2.0-beta.1` | `0.2.0b1` | `v0.2.0b1` |
    | `0.2.0-rc.1` | `0.2.0rc1` | `v0.2.0rc1` |
    | `0.2.0` | `0.2.0` | `v0.2.0` |

    The command also runs `uv lock -U`, which upgrades every locked dependency. To
    leave them as they are, add `--no-update` and run `cargo update --workspace`
    and `uv lock` afterwards.

    It creates the branch `release/v<version>` from the present commit, for example
    `release/v0.2.0-alpha.1`, and commits the bump there. So start from an
    up-to-date `develop`. Everything below goes onto that branch.
2. **For every version**, set `date-released` in `CITATION.cff` and
   `datePublished` in `codemeta.json` to the day of the tag, and use the same day
   in the changelog. If the tag slips to a later day, move all three dates first.
3. Change the sentences on the status in `README.md`, `LIMITATIONS.md`,
   `docs/index.md` and `docs/getting-started/installation.md` by hand. For a
   pre-release they name the stable version too. `tests/meta/test_status_texts.py`
   fails until they fit. Then run
   `tests/integration/benchmark/test_tolerance_default_golden.py` on the machine
   that its reference names. If only the version differs, name the new one under
   `versions` in `fixtures/tolerance_default_golden.json`.
4. Regenerate what names the version:

    ```bash
    uv run poe fair bundle
    uv run --no-sync python scripts/fair.py checksums
    ```

    Then commit what changed, together with the lock files and dates from above.

5. Run `rrt release check`. It confirms that every file has the same version.
6. Open a merge request of that branch into `develop`. After it is merged, open one from
   `develop` into `main`. Its job `guard:backport` is red while work from GitHub
   is still missing on `develop`; bring that back first with the job
   `backport:github`.

    Before that second merge request, `python3 scripts/publish_approval.py review`
    says whether something waits for the maintainer, and shows it as a page. A file
    that becomes public for the first time needs an approval, and so does a file
    with an exception of the private-content check that no longer holds. A changed
    file that is public already passes when that check finds nothing in it.
    `approve COMMIT` writes `PUBLISH_FILES.txt` and the exceptions; both files have
    to be committed and merged into `develop` as well. The sync takes them from `main`.

## Step 2 -- build dry run

Start `release.yml` by hand on `main` of GitHub (the Actions tab, or
`gh workflow run release.yml`). A start by hand never uploads, also not when it is
started on a tag; it builds and compares the packages for all systems.

**This run has to be green before the tag:**

- of the first release that goes this way, and
- of the first release after any change of a runner, of the build workflow or one of
  its actions, or of maturin.

Without it a first fault shows only when the tag is set, and the number is used up.

This exercises the `build`, `compare` and `sbom` jobs (see [job
graph](#job-graph) below) without moving any version target or publishing
anywhere, and is safe to re-run as often as needed while iterating on the
workflow itself.

Most of this is already covered before you get here: the build lives in
`.github/workflows/build-wheels.yml`, which `release.yml` calls, and
`wheel-smoke.yml` runs the same build on every PR and `main` push that
touches the wheel (`crates/`, `python/spectrafit_core/`, `Cargo.*`,
`pyproject.toml`). It installs each wheel where the repository cannot help
it -- the manylinux wheels (x86_64 and aarch64) in bare
`python:3.13-slim`/`python:3.14-slim` containers, the macOS arm64 and Windows
wheels in a fresh virtual environment outside the checkout -- and runs the
README quick start. The Intel macOS wheel is not installed there; only the
architecture of its binary is checked. Each platform has one abi3 wheel, which serves CPython
3.13 and later. A green
`wheel-smoke` on the commit you tag means the wheels themselves were
installed and exercised, not just a `maturin develop` build.

## Step 3 -- look at the packed files

GitHub builds the packages, but the settings of the check for private content are
only on GitLab. So look at both of these before you tag:

- **`check:sdist`** runs in the merge request into `main`, on `main` and on the
  tag. It packs the source distribution and checks every file in it.
- **`testpypi:mirror`** is started by hand in a pipeline of `develop`. That pipeline needs
  two variables:
    - `MIRROR_VERSION`, the development version that belongs to this state;
    - `MIRROR_SHA256`, the `<sha256>  <file name>` lines of its files. They stand in the job
      summary of the run of `testpypi-dev.yml` that uploaded it, under *SHA256SUMS*. For
      a released version, `release.yml` writes them into its summary as well.

  Without `MIRROR_SHA256` the job stops. It
  fetches the wheels and the source distribution from TestPyPI, compares their
  SHA-256 values, and runs the same check on them. It copies them to the package
  registry of GitLab only if there is no finding.

GitHub needs no private setting for its own check. The job `compare` of both upload
workflows refuses a package with a file that the released commit does not explain,
see the [job graph](#job-graph). The same comparison runs on GitLab for the wheel of
every push to `develop`, and for the source distribution in `check:sdist`.

A finding is fixed in the source, on `develop`. It is not possible to repair it
after the upload: PyPI never accepts a second file of the same name.

## Step 4 -- tag on GitLab, then on GitHub

Nothing carries tags from one side to the other. The commits on the two sides
have different hashes, and the tag on GitLab says which state is meant, so it is
set first. But set no tag before all of these hold:

1. **The sync has brought this commit to `main` on GitHub.** It runs only if
   `PUBLISH_HOLD.md` is gone, `PUBLISH_GITHUB` is `true`, and every published file is
   approved and passes the check for private content (step 1). If it refuses, the repair is another
   commit, and a tag that was set too early stays on the wrong one.
2. **The commit on GitHub has the green status `gitlab/full-pipeline`.** The sync sets it when the
   whole pipeline on GitLab has passed. `release.yml` stops at a tag without it.
3. **The start by hand on that commit is green**, when step 2 asks for it.

```bash
# 0. Is the commit on GitHub? The last command prints one line if it is.
git fetch gitlab main
git fetch https://github.com/Anselmoo/SpectraFit-Core.git +main:refs/remotes/github/main
git log --first-parent --format=%B github/main | grep -x "GitLab-Commit: $(git rev-parse gitlab/main)"
```

Go on only if it printed that line:

```bash
TAG=v0.2.0a1; MSG="spectrafit-core 0.2.0a1"

# 1. GitLab: the merge commit on main
git checkout --detach gitlab/main
python3 scripts/release_check.py tag "$TAG" --main gitlab/main
git tag -a "$TAG" -m "$MSG"
git push gitlab "refs/tags/$TAG"
```

Wait until the pipeline of the tag is green.

```bash
# 2. GitHub: the commit of the sync that names the tagged commit
git fetch https://github.com/Anselmoo/SpectraFit-Core.git +main:refs/remotes/github/main
GH=$(python3 scripts/release_check.py mirror "$TAG" --github github/main) && echo "$GH"
```

The last command only reads. It prints nothing and fails if the sync has not
landed, if more than one commit matches, or while `PUBLISH_HOLD.md` exists. Go on
only if it printed a hash:

```bash
# 3. The same name on that commit, with the bot of the mirror as tagger
git -c user.name="spectrafit-core-sync[bot]" \
    -c user.email="334580965+spectrafit-core-sync[bot]@users.noreply.github.com" \
    tag -a "$TAG-github" -m "$MSG" "$GH"
GIT_SSH_COMMAND="ssh -i <path of the deploy key> -o IdentitiesOnly=yes" \
    git push git@github.com:Anselmoo/SpectraFit-Core.git "refs/tags/$TAG-github:refs/tags/$TAG"
git tag -d "$TAG-github"
```

The commits of the sync name no person, and the tag of a release should not either.
Pull requests that are merged on GitHub do keep the name of their author. The name with `-github` only
keeps the two tags apart in one clone.

## Step 5 -- follow the run and approve

The tag on GitHub starts `release.yml`. The run stops at once if the tag is not
on `main` or if the source has another version. The switch `PUBLISH_GITHUB` on GitLab
controls the sync only. Once a sync has landed, the switch does not stop a release from
that commit: the tag alone starts it. `PUBLISH_HOLD.md` stops only the command of step 4
that looks up the commit. To stop a release then, do not push the tag; if it is pushed,
cancel the run or refuse the approval.

Otherwise it builds the files,
uploads them to TestPyPI, and installs them from there on Linux, macOS and
Windows. Then it waits.

**Before you approve**, see that the run belongs to the tag you mean and that all
jobs of `verify-testpypi` are green. Then
approve the environment `pypi` under *Review deployments*. The run uploads the
same files to PyPI, installs them from there, and creates the GitHub Release.
Directly before the upload it looks at the tag and at PyPI once more, because the
approval can come much later than the checks before it.
A pre-release is marked as prerelease. For a final version Zenodo sees the new
release and mints a DOI by itself.

**If a job fails**, use *Re-run failed jobs* and not *Re-run all jobs*. The files
stay the same then. A new build does not have to give the same bytes, and a file
that differs from the one on the index is refused. If a wrong file is on an
index, the number is used up: fix the source and release the next one.

## Step 6 -- name the next pre-release

Right after the tag, set `next_prerelease` in `pyproject.toml` to the next one,
for example from `0.2.0a1` to `0.2.0a2`, in a merge request into `develop`. Until
that is on `main`, the upload of development versions is red. After a final
version, `next_version` moves on as well.

## An urgent repair

A repair that GitHub needs at once, such as a check that fails only on Windows, does not have to
wait for the whole pipeline on GitLab:

1. Merge the repair into `develop` and `main` as usual.
2. In the pipeline of `main`, start `publish:github:fast` by hand with the variable
   `HOTFIX_COMMIT` set to the full hash of the commit. It lets exactly this commit through and
   never starts by itself.

The approval of new files, the check for private content and the required checks on GitHub stay as
they are: the commit lands on `main` of GitHub only when they are green. The pipeline on GitLab goes on
meanwhile. Until it has passed, the commit has no status `gitlab/full-pipeline`, and a tag on it
stops before anything is built. If the tag was too early, run the failed job again after that.

The status needs the permission *Commit statuses: Read and write* of the GitHub App
`spectrafit-core-sync`. Without it `publish:github` is red after the sync.

## A slow step is not a broken one

What earlier runs showed:

- **An index shows a new version late.** The verify jobs wait for it. If one
  gives up although the upload went through, run the failed jobs again
  (`gh run rerun <run-id> --failed`); the upload is not repeated.
- **The `pypi` approval has to be confirmed in the dialog.** Until
  *Approve and deploy* is clicked the run stays `waiting`;
  `gh api repos/Anselmoo/SpectraFit-Core/actions/runs/<run-id>/pending_deployments`
  shows whether an approval is still open.
- **Zenodo can take close to an hour.** Its GitHub page listed the release
  as *Received* for about 45 minutes before the record appeared. *Received*
  is a queue, not an error -- a failed import is listed as *Failed* with an
  *Errors* tab. Do not re-tag, edit the release or press *Create release*
  while it waits; each risks a second record.
- **The DOI resolves later than the record exists.** `doi.org` answers 404
  until Zenodo has registered the DOI with DataCite; the record page and the
  badge work before that.

## After the DOI is minted

1. Zenodo assigns both a **version DOI** (this release) and a **concept
   DOI** (resolves to the latest version, stable across future releases).
   Copy the concept DOI.
2. Add it to `CITATION.cff` under `identifiers`:

   ```yaml
   identifiers:
     - type: doi
       value: "10.5281/zenodo.XXXXXXX"
       description: "Concept DOI: always resolves to the latest archived version."
   ```

3. Add the same identifier to `codemeta.json` as its JSON-LD `@id`
   (`"@id": "https://doi.org/10.5281/zenodo.XXXXXXX"`), alongside the
   existing `identifier` key used for the software name slug -- do not
   overwrite that one.
4. Add a DOI badge to `README.md`, next to the existing status/license/python
   badges:

   ```markdown
   [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
   ```

   These three edits can go either way: as a GitLab MR, which the sync
   carries to GitHub, or as a GitHub PR squash-merged into `main`, which
   `backport:github` carries to GitLab; see [GitHub mirror
   workflow](github-mirror-workflow.md). The version bump itself stays a
   GitLab MR -- `rrt bump` also rewrites lockfiles and the FAIR bundle.

This is a one-time step. SpectraFit-Core's concept DOI is
[`10.5281/zenodo.23043544`](https://doi.org/10.5281/zenodo.23043544), minted
with v0.1.0 (version DOI `10.5281/zenodo.23043545`). Later releases only
add version DOIs under it, so the three places above keep the concept DOI;
`tests/meta/test_citation_metadata_consistency.py` fails if they disagree.

The GitHub repository `Anselmoo/SpectraFit-Core` is never deleted and
re-created again: the Zenodo webhook, the PyPI and TestPyPI trusted
publishers and the DOI record are all bound to it. A restart of the mirror's
history only ever goes through `publish:github:reset`.

## Job graph

```text
provenance -> build -> version-guard -> testpypi-state -> publish-testpypi
  -> verify-testpypi -> pypi-guard -> publish-pypi -> verify-pypi -> github-release
```

`sbom` and `attest` run next to `testpypi-state`; the first upload waits for all three.
`compare` runs right after `build`, and both uploads wait for it.

- **`provenance`** -- refuses a tag that is not on `main` or that has another
  version than the source, or whose commit does not have the status `gitlab/full-pipeline`
  from the bot of the sync, and reads the GitLab commit from the trailer.
- **`build`** -- builds the wheels and the source distribution, once. It hands on
  the number of the artifact and the SHA-256 value of every file. All later jobs
  take the files by that number.
- **`compare`** -- runs `scripts/dist_compare.py`. Every file of a package has the
  same bytes as a file of the commit, or is one of a few generated files that are
  worked out again: the metadata, the list of files, and the list of components. The
  compiled part is searched for paths of a home folder, servers, IP addresses and
  names of private networks. A message names the file and the kind, never the text.
  If a new version of `maturin` writes something else, the job is red until
  `scripts/dist_compare.py` knows it; so its version is fixed in `build-wheels.yml`.
- **`version-guard`** -- reads the version from the metadata of every file and
  fails unless all equal the tag without its `v`. It also says whether this is a
  pre-release.
- **`sbom`** and **`attest`** -- write the list of components and the attestation
  of the build.
- **`testpypi-state`** and **`pypi-guard`** -- compare the index with the build
  before the upload. If the version is there with equal files, the upload is left
  out and the run stays green. If a file differs, the run is red. `pypi-guard`
  also refuses every development version.
- **`publish-testpypi`** and **`publish-pypi`** -- compare the files with the
  SHA-256 values once more and upload them. They run no code of the repository.
- **`verify-testpypi`** and **`verify-pypi`** -- compare every file on the index
  with the build, then install the package on Linux, macOS and Windows and run
  the quick start of the README. The package comes from that one index alone.
- **`github-release`** -- creates the GitHub Release from the tag.
