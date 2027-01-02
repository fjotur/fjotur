[中文](releases.zh-TW.md)

# Versions and releases

Fjotur is a brunna service project, and also the open-source package `fjotur`. Both look at the same version number.

## Version number: `vMAJOR.MINOR.PATCH`

- **Major = the interface version of the brunna service** (`interface` in `brunna-service.yaml`). Only removing or changing the meaning of an existing tool, command, parameter or return field
  raises the major version, and `interface` is raised with it; old callers have to change their code.
- **Minor**: adds new tools, commands, optional parameters or return fields; old callers keep working as before.
- **Patch**: only fixes bugs; behavior seen from outside doesn't change (or goes back to what the documentation says).

The version number is written in one place only, `pyproject.toml`; `fjotur version` and MCP's `serverInfo.version` both read it.

## How to release

Between releases, every change merged into main must be ready to go out as it is, so:

- A change users can see adds a line to "Unreleased" in [CHANGELOG.md](../CHANGELOG.md) and [CHANGELOG.zh-TW.md](../CHANGELOG.zh-TW.md), in the commit that merges it. Once it has run on a real machine, the line ends with "(checked on a real machine)"; a line without that mark has been checked only by tests.
- A feature not yet checked on a real machine stays switched off, out of users' reach, until it has been, so main can be released at any time.
- Only whoever cuts the release changes the version and makes the tag, so two releases are never under way at once.
- What people follow describes the released version: the README, the guides (install-guide, ai-setup, coding-tools) and
  the home page reach them as soon as main does, while they install the latest release. Words that hold only from the
  next version wait on a branch of their own until it is published. The changelog's "Unreleased", and the documents that
  describe the code (web-api, models, host, cores and the like), go with the code.
- A release commit holds the release alone: the version in `pyproject.toml` and `uv.lock`, and the changelog. Fixes to the
  README or other documents that should go out with it are merged before it, each in a commit of its own, and whatever is
  merged after it goes out in the next version.

1. Everything to be released is already merged into main and pushed, every line under "Unreleased" in the changelog is marked as checked on a real machine (where no real machine of that kind is at hand, the line says what it was checked on instead, such as "checked in a virtual machine", and Product decides whether it goes out so), and main has been deployed and runs (sessions open on brunna run main's HEAD directly). Once main is public, run `install-check` on it by hand in the public repository, so that a Mac, Windows, and Linux on x86_64 and Arm each install the wheel built from that commit (`gh workflow run install-check.yml -R fjotur/fjotur --ref main -f checkout=true`); go on only when every job passes, none of them skipped. For now, every test file that needs torch is also run whole, since a merge runs only five of them: here on main, so that a failure is found before the release commit is made, and again on the release commit itself, before its tag (step 3). It is run on a Mac, in a clean export of that commit (`git archive`), with every library the tests use: `uv run --locked --group dev --group torch --group mlx --extra whole --extra front --with openai python -m pytest -q -n 8 -rs tests/` (`python -m pytest`, not `pytest` alone: that one does not see what `--with` adds). Nothing may fail, and none of the reasons it lists for skipping may be "could not import": a test file whose library is missing is skipped, not failed, and has not been run. The ways of computing that only a real card takes are not in this, so the test files of a card's core are also run on a machine with an NVIDIA card, and all must pass; a file skipped whole or stopped by a time limit has not been run and is listed. Tests in such a file that never open a card may be left to the same commit's result on another machine; the release's record then lists them one by one, with the machine that ran them and what it does not show (a Mac says nothing of the compiler on Windows). That is done once, on main's commit before the release commit, after which nothing that changes the program is merged for this version. The release commit is then compared with it (`git diff --stat`): where they differ only in the version (`pyproject.toml`, `uv.lock`), documents, the website (`site/`) and changelogs, the card's tests are not run again. Nor are they where the only other difference is in test files that are not among the card's and that none of the card's imports, the program being the same to the byte; the release's record then names each file that differs. Where anything else differs (the program, what tests share, such as a `conftest.py` or a helper under `tests/`, or a library's version), they are run again. If one fails on the release commit, no tag is made: the fix is merged and the release commit is made anew after it.
2. On a branch, change the version in `pyproject.toml` to the new one and the same line of `fjotur` in `uv.lock` (by hand, then `uv lock --check`: a newer uv's `uv lock` writes the whole file anew, not that line alone), turn the "Unreleased" heading of both changelogs into this version and its date, edit its lines into notes for users, open a new empty "Unreleased" section above it, change nothing else, and merge into main.
3. On that commit (in the public repo, the commit the watcher made of it), make the tag `v<version>` (an annotated tag, whose message states the main points of this version: it becomes the GitHub release notes), and push the tag. A fix merged after the release commit is not tagged into it: it waits for the next version, or, if it can't wait, is released as the next patch version.
4. **A released tag is never moved or deleted.** If a release went wrong, release the next patch version.
5. After the tag is pushed to the public repo (`fjotur/fjotur`), `.github/workflows/release.yml` makes the GitHub release itself: `uv build` builds the wheel,
   `install/release.py` writes the two install scripts (`FJOTUR_SOURCE` pinned to the URL of this version's wheel on the release, `FJOTUR_RELEASE` being this tag,
   `FJOTUR_CHECKER` being the program that checks the signature and installs), and three package lists, `pylock.none.toml`, `pylock.cu126.toml` and `pylock.cu132.toml` (one with no graphics card,
   one per CUDA version, each with every file's URL and sha256, exported from `uv.lock` with the uv version install.sh pins; with the wrong uv version they aren't written), all attached to a **draft** release.
   No one can install a draft.
   The commands in the README, the install instructions and the download page all point to `https://github.com/fjotur/fjotur/releases/latest/download/install.sh`
   (`install.ps1` on Windows), so what gets installed is always the latest release. The release notes are the tag's message, and must be written for users.
   The tag must equal the version in `pyproject.toml`; if they differ, nothing is released. Pushing a tag to the private repo doesn't trigger it. PyPI is not used: `fjotur` there
   only holds the name (0.0.1), and an install script that hasn't been released installs nothing unless FJOTUR_SOURCE names a wheel, so to install the real version, the install script from the release must be used.
6. **The owner checks it, then signs and releases**: on the owner's Mac run `python3 install/sign_release.py v<version> --key <signing key file>`. It downloads the draft's
   files, builds them again itself from a clean export of the tag's commit (the wheel, the source archive and the two install scripts are byte-for-byte the same wherever they are built; hatchling's version and the Python that builds are pinned, see `BUILD_PYTHON` in `sign_release.py`: the source archive is compressed by Python, and 3.14 and 3.15 compress it differently),
   and if a single byte differs it stops and doesn't sign. Only when all match does it write the list `manifest.json` (each file's size and sha256, the version, the release and expiry times),
   ask the owner for the key's password to sign it, check the signature with the installer's own code, and only then attach the list and signature and publish the draft. It needs git, a logged-in gh, ssh-keygen,
   and the uv version install.sh pins first in PATH (with the wrong version, the rebuild doesn't write the package lists). The tag is only on the public repo: while the public repo isn't yet this
   folder's origin, add `--repository <clone of the public repo>`, or gh will look for the draft in the private repo and won't find the tag either. The list's signature expires after 90 days; running the same command again before then (same version, signing again) extends it. Once it has expired, the installer and `fjotur upgrade` refuse the latest release, so nobody new can install. So write the date down with each release, and two weeks before it, either have the next version out or have the owner sign the latest one again.
   **Signing keys** (`release_manifest.TRUSTED`, since 2026-12-13): two password-protected ed25519 software keys; `fjotur-release`, which signs releases,
   is on the owner's Mac, and the private key of the spare, `fjotur-release-spare`, is not kept on the same machine. Later they will be replaced with hardware keys (FIDO2; ssh-keygen needs Homebrew's
   `openssh`, since the one built into the Mac doesn't support it): the new public key is added to `TRUSTED` and that version is signed with the current key, so only machines that installed that version recognize the new key; the old public key
   is removed one version after that.
7. **Installed on clean machines**: publishing starts `install-check` (`.github/workflows/install-check.yml`), on a Mac, a Windows PC and two Ubuntu 24.04 machines (x86_64 and Arm) of GitHub's that have never had Fjotur: the README's install line, a pool of the smallest model (the Mac makes it on the page, the others with `fjotur pool create`), one question through the entry, and `fjotur uninstall --purge --yes`. About 10 minutes; a failure is mailed to the owner. It can also be run by hand on any release (Actions → install-check → Run workflow, with the tag). What it can't see: a browser window opening, a machine stepping aside for its owner, an NVIDIA card. How the page is drawn on Windows is looked at with `page-look`, run by hand (Actions → page-look → Run workflow): Edge without a window draws every screen with made-up data, and the pictures are compared by eye with those `frontend/look/look.py` makes on another system. No release waits for it.
8. **The README, the guides and the home page follow**: merge the branches of words that waited for this version, and take out what it made untrue (known limitations it fixed, ways round them). For the home page, once the install check has passed, set `RELEASE` in `site/template/page.html` to this version and to the sha256 of `install.sh` and `install.ps1` in the signed `manifest.json`, read the page's words again for anything this version made out of date (which systems, models, what is needed), run `python3 site/build.py`, then `node site/devices.mjs`, which opens every language in Chrome at two phone widths and fails if anything is wider than the screen (run it before any change to the site goes out, not only at a release), merge, and sync to the public repo, from which the site deploys by itself; then open it and check the version. Left as it was, people who follow the page's "Check it before running it" install the old version.

brunna's consumers who install with `brunna service add` take the latest tag that has been released for three days; this project's own sessions don't look at tags and follow main's HEAD.

## Release settings only the owner can make (GitHub, before the first public release)

On GitHub the release job runs only after the owner approves it (`environment: release`), and Actions are pinned by commit hash. The three items below are repo settings, not in the code,
and must be set on GitHub (in the web page, or with the gh API with repo admin rights; for v1.5.0 it was the latter). Approval stops a tag pushed by mistake, but not someone holding the owner's gh login
(they can approve through the API just the same); what only the owner can do is signing (6 above). The three settings:

1. **The release environment needs approval**: in the repo's Settings → Environments → New environment, enter the name `release`. Check Required reviewers and add yourself;
   under Deployment branches and tags choose Selected, and add a tag rule `v*`. After that, when a tag is pushed, the job stops at "waiting for approval", and is released only when the owner presses Approve
   on the Actions page.
2. **Protect `v*` tags**: Settings → Rules → Rulesets → New tag ruleset, enter `v*` as the target, check Restrict updates and Restrict deletions. A released
   tag then can't be moved or deleted (point 4 above, now enforced by GitHub).
3. **Protect main**: on the same page, create a branch ruleset, choose the default branch as the target, and check Restrict deletions and Block force pushes.

Once done, push a test tag and confirm the job stops waiting for approval; after confirming, leave that tag unreleased (just reject the approval).
