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

- A change users can see adds a line to "Unreleased" under "Versions" below, in both languages, in the commit that merges it. Once it has run on a real machine, the line ends with "(checked on a real machine)"; a line without that mark has been checked only by tests.
- A feature not yet checked on a real machine stays switched off, out of users' reach, until it has been, so main can be released at any time.
- Only whoever cuts the release changes the version and makes the tag, so two releases are never under way at once.

1. Everything to be released is already merged into main and pushed, every line under "Unreleased" is marked as checked on a real machine (where no real machine of that kind is at hand, the line says what it was checked on instead, such as "checked in a virtual machine", and Product decides whether it goes out so), and main has been deployed and runs (sessions open on brunna run main's HEAD directly). Once main is public, run `install-check` on it by hand in the public repository, so that a Mac, Windows, and Linux on x86_64 and Arm each install the wheel built from that commit (`gh workflow run install-check.yml -R fjotur/fjotur --ref main -f checkout=true`); go on only when all four pass.
2. On a branch, change the version in `pyproject.toml` to the new one, run `uv lock`, turn the "Unreleased" heading into this version and its date, edit its lines into notes for users, open a new empty "Unreleased" section above it, and merge into main.
3. On that commit, make the tag `v<version>` (an annotated tag, whose message states the main points of this version), and push the tag.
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
   folder's origin, add `--repository <clone of the public repo>`, or gh will look for the draft in the private repo and won't find the tag either. The list's signature expires after 90 days; running the same command again before then (same version, signing again) extends it.
   **Signing keys** (`release_manifest.TRUSTED`, since 2026-12-13): two password-protected ed25519 software keys; `fjotur-release`, which signs releases,
   is on the owner's Mac, and the private key of the spare, `fjotur-release-spare`, is not kept on the same machine. Later they will be replaced with hardware keys (FIDO2; ssh-keygen needs Homebrew's
   `openssh`, since the one built into the Mac doesn't support it): the new public key is added to `TRUSTED` and that version is signed with the current key, so only machines that installed that version recognize the new key; the old public key
   is removed one version after that.
7. **Installed on clean machines**: publishing starts `install-check` (`.github/workflows/install-check.yml`), on a Mac, a Windows PC and two Ubuntu 24.04 machines (x86_64 and Arm) of GitHub's that have never had Fjotur: the README's install line, a pool of the smallest model (the Mac makes it on the page, the others with `fjotur pool create`), one question through the entry, and `fjotur uninstall --purge --yes`. About 10 minutes; a failure is mailed to the owner. It can also be run by hand on any release (Actions → install-check → Run workflow, with the tag). What it can't see: a browser window opening, a machine stepping aside for its owner, an NVIDIA card.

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

## Versions

The versions before going public (v1.0.0 to v1.4.0) were used only on the maintainer's own machines, so this starts from the first public version.

### Unreleased

- The front can compute one of the models it serves in another precision on every device (`--compute-dtype WEIGHTS=float32`, or float16 or bfloat16), the same weights set against their own engine's precision. (checked on a real machine)
- On Linux, a machine's AMD graphics cards are listed in its inventory with their name and memory. They are not lent yet: that waits until the card's core has been checked on a real one. A processor's own graphics is not counted as a card.

### v1.9.0 (2026-12-17)

Only the minor version is raised: settings and APIs were added (a unit's `hours`; the batch contract, now 1.3: batches' own token, `GET /api/models`, what a waiting batch lacks, `thought_out`; `kept`, `kept_why`, `context_asked` and `context_back_at` in `pool.json`), nothing existing was removed or changed, and `interface` is still 1. The front now keeps answered conversations by default, with no `--keep`. Changes users see:

- A unit may be lent only in its hours (`hours = "08:00-24:00"` in its settings, by its machine's clock; nights only is `"22:00-07:00"`). Ten minutes before it closes, requests longer than the rest of the pool would hold are refused at once, saying from when they are served again; requests already running are finished first, 20 minutes at most. Outside its hours, its memory goes to command jobs. (checked on a real machine)
- A model whose machines cannot hold the length chosen is served for the longest that they do, instead of not at all, and goes back to the length chosen when they can. (checked on a real machine)
- On the web page, each model has a context-length menu (8K to 128K); each length says how many conversations it keeps at once, or how much memory is short. The API screen shows the length in use. A length that keeps none does not say it keeps 0. (checked on a real machine)
- A length beyond the positions the model's file can read says the most the file can read, instead of a memory shortfall. (checked on a real machine)
- A pool made to serve Qwen3.8-27B gives a request 8,192 positions (2,048 before), room for its thinking. (checked on a real machine)
- Qwen4-35B-A3B's file reads up to 131,072 positions (8,192 before), so its context-length menu reaches 128K. Up to 8,192 positions it computes exactly what the old file did; set against the original model in eight conversations, it chose the same token at 89.5% of the last answers' positions. (checked on a real machine)
- A request longer than its model is served for is refused at once in every API format, saying the most it is served for. (checked on a real machine)
- A request no machine has room for partway through says so in every API format and on the chat page, with how far it was read, and asks the user to start a new conversation. (checked by tests only)
- While a model is still loading, a stream begins at once and reports how far the loading has come; a model is let go after 15 idle minutes (5 before). (checked on a real machine)
- A job that never fits is said so within minutes instead of being read again for an hour. (checked on a real machine)
- Linux machines can join a pool: the host takes stock of the processor, memory, NVIDIA cards and NUMA nodes, and `fjotur install` keeps it running as the user's own systemd service, from boot even with nobody logged in. A server with no screen lends always. With PyTorch for CUDA 13, a card on Linux gets its byte products again. (checked on a real machine)
- On Linux, `fjotur install` also works for a user nobody has logged in as (reached by `su`, or a machine just booted): it lets the user linger, waits for their own systemd, and where the system allows neither, installs nothing and says the line an administrator runs. (checked on a real machine)
- A machine that cannot load half the model to be timed (a card lending less than a big model's half) is timed 12 layers deep instead of being turned away; `--probe` still sets the depth. (checked on a real machine)
- A model that reads a table by its tokens after its first layers (Qwen4) says, when only cards are lent, that its line must begin on a processor, instead of that it fits nowhere. (checked on a real machine)
- On the pool's driver, the owner's keyboard and mouse no longer step its units aside while no other machine of the pool could serve the model: a pool of one machine made on its own page answers its first question at once. Pausing, a full screen and the battery still do. (checked on a real machine)
- The host starts on Windows again: since the Linux desktop's input was watched, it stopped as it began, looking up a user id Windows does not have. (checked on a real machine)
- When a device is started again, the front no longer stops looking for good if it fails once to reach the meeting point (it went on answering, but no device came or went again, and requests waited forever). A round of looking that fails is written to the log with where it failed, and the next round runs. (checked on a real machine)
- A model pinned anew is downloaded beside the one already here, which is served meanwhile; once it has come, the units reading the model stop, the new file takes the earlier one's place, and they start again at once. The pool is out only for that moment, not for the whole download (about 22 minutes for 30 GB before). (checked on a real machine)
- A card's room is weighed for the length a request may fill: a model is no longer laid out on a card that holds its layers but could not make the passes a long prompt needs, which failed only when such a prompt was read. (checked on a real machine)
- A command job stopped because its machine needed the memory back waits 5, then 10, then 20 minutes before it starts again, and after the fourth stop it fails with `memory`, saying how much it held each time, instead of being started again every minute. (checked on a real machine)
- A pool keeps answered conversations by default, so the next turn does not read again what came before: as many as fit beside the model, up to 4, never at the cost of a layer or a seat; `pool.json` says how many (`kept`) and why not more (`kept_why`). Before, only a pool started with `--keep` did, and the host never passed it. The page's Models screen shows how many conversations are kept, and the context menu shows it for each length. (checked on a real machine)
- A device that joins while the model is not served, at the moment a request comes or ends, no longer stops the front for good (the request waited forever and no device was taken in again). (checked on a real machine)
- A machine that lends through MLX (the original floating-point model, on a Mac) serves Qwen3.5 models, and keeps calls to tools to their grammar as the whole-number engine does, so a call can be required of it (`tool_choice` `required`, or a named function). (checked on a real machine)
- On a Linux desktop the machine steps aside for its owner as on a Mac or a Windows PC: while the keyboard or mouse is in use (GNOME on Wayland and X11, KDE on X11), while something fills the screen (X11), and on battery. Where it cannot be told, it lends always, as before. (checked in a virtual machine)
- On an x86 processor, weights stored in blocks (GGUF kinds of 3 to 8 bits) are summed 1.5 to 1.9 times as fast when a call has 16 positions or more, and faster from 2, so a prompt is read faster there (the first 23 layers of the 35B model on an i7-12700K: 1.36 times as fast); every result is bit-identical. (checked on a real machine)
- On an NVIDIA card, weights stored in blocks are read once for up to 16 positions of a pass instead of once for each, so a prompt is read faster there (the first 20 layers of the 27B model on an RTX 4070 Ti: 4,064 tokens in 26 seconds, 45 before); every result is bit-identical. (checked on a real machine)
- On an NVIDIA card, a model whose layers differ in size (Gemma 4) is no longer turned away from a long text after it has written a few tokens while the card still has room, a pass over a long text holds no more of the card than a pass over 2,048 positions does, and a conversation keeps of the layers that look at their last 1,024 positions only those and 256 more, however long it is (a unit with such a model on a card says a kept conversation goes back 256 tokens, where it said any number). (checked on a real machine)
- A front that still answers but no longer looks at which devices are here is started again by its host within two minutes, as one that stopped answering is. (checked by tests only)
- On Windows, `fjotur uninstall --purge` also removes what was installed from a wheel rather than a release, the command with it, instead of leaving `fjotur.exe` behind. (checked on GitHub's Windows machine)
- A program on the pool's driver can hand in batches for several people with a token of its own (`secrets/batches-token.json`, new at every start), which opens only the batches and plans, under names it gives, and never deletes; `GET /api/models` lists the models the pool serves and whether each is loaded, without a token. Every answer about batches says the version of what a program may count on (`X-Fjotur-Batch-API`), the export too. (checked on a real machine)
- Each result of a batch says what computing it took (tokens read and written, seconds), and a batch's progress the sum. (checked on a real machine)
- A plan names the weights it runs: when a model's files change under the same name, a trial's results are no longer taken over for it. (checked on a real machine)
- Each batch's usage is what it computed itself, whichever answer stands for a piece in the end, so a batch that was partly done again keeps what its own tries took. (checked on a real machine)
- A batch waiting because its model does not fit says what would make it fit (how much more a unit would lend, or what a machine not yet in the pool would bring). (checked on a real machine)
- A finished piece with a field not found can be done again another way; done again as it was, it is refused, since the same instruction gives the same answer. Of a piece's answers, the one that found the most fields stands (the newer when they found as many), so doing a piece again never loses what was found, and each piece says which of its answers it shows. (checked on a real machine)
- A piece whose answer limit was spent on the model's thinking before it began to answer says so, and how much room to give (4,096 or more for a model that thinks), instead of only that it reached its limit; the page's batch screen says so too. (checked on a real machine)
- A batch waiting because its model does not fit names each unit that would have to lend more by its machine, the name its owner gave that machine, and what the unit is, so a screen can say "PC's graphics card" instead of `pc.card`.

### v1.8.0 (2026-12-15)

Only the minor version is raised: an option and an API were added (the front's `--context-of WEIGHTS=TOKENS`; the web page's `PUT /api/context`; `context` and `contexts` for each model in the pool's view), nothing existing was removed or changed, and `interface` is still 1. Changes users see:

- Qwen3.5-4B is in the catalog, and a new pool serves it by default when the machine making it lends 7 GiB or more; one that lends less still starts with Qwen2.5-1.5B. What counts is what the machine lends as the pool is made, not how much memory it has. `fjotur pool create` with no `--model` says which one it chose and why.
- Each model can be served for a context of its own: `PUT /api/context` sets it to one of 2K to 128K on the running pool, without restarting or loading anything again, and refuses one that would not fit. The pool's view says what each model is served for now and, for each of 8K to 128K, whether it would fit on the machines here.
- Fixes: on Windows `fjotur uninstall --purge` also removes the fjotur command and its Python a moment after it ends, and ends with 0; a newly made pool no longer fails its first questions while a unit reloads its model; on a machine that is not the driver, the API screen says which machine to open it on.

### v1.7.0 (2026-12-15)

Only the minor version is raised: commands, options and MCP tools were added (`fjotur jobs run`, `room`, `format`, `hash`, `status` with no key;
`fjotur run --canary`, `--effects external`, `--follow`; the tools `job_room`, `job_format`, `hash_path`; the web page's `/api/jobs`; `--busy-after`), nothing existing was removed or changed,
and `interface` is still 1. Changes users see:

- Command jobs: `fjotur jobs run` hands in this folder and a command directly, with no job file to write; `fjotur jobs status` with no key lists the jobs running and queued here; `fjotur jobs room` says how much memory command jobs may have here now, usually and at most.
- A job handed in again with `replaces` takes a queued one's place in line; a job past the memory it asked goes on with a warning and is the first stopped when the memory is needed; a job asked to stop is given time and finds its checkpoint folder when tried again.
- `fjotur run --canary` runs one item first and sizes the rest by what it used; `--follow` shows what the running jobs write as they write it. A folder input is unpacked once per machine and shared by its jobs.
- The web page is redrawn: a side rail of screens, the running model's layers end to end on the overview, a reply's speed shown as it is written, and dark as well as light. It says when a machine is running a command job, with what it uses and how many wait; it fits phones and folding phones; Chinese and Japanese text uses full-width punctuation.
- When the pool is too busy for a chat or coding-tool request to get a seat soon (`--busy-after`, 120 seconds by default), it answers busy with when to try again (`Retry-After`) instead of leaving it waiting; batch jobs still wait. Each streamed piece says how many tokens are written so far.
- A long prompt read beside other jobs is read in pieces, so it no longer holds the others up.
- Fixes: on Windows the page and the LLM entry each have their own port, and removing the service ends every process it started; a unit restarted on its machine takes its name back at once; a reply ends at every end token the model's files name; the API screen is drawn whole on a reload.
- Every published document is in English and Traditional Chinese.

### v1.6.0 (2026-12-13)

Only the minor version is raised: commands and options were added (`fjotur uninstall --purge`, `fjotur connect codex`, `/v1/responses`, the web page's pool creation
`/api/setup`), nothing existing was removed or changed, and `interface` is still 1. Changes users see:

- At the end the installer keeps Fjotur running and opens the local web page in the browser; on a machine with no pool yet, you can create a pool on the web page by picking a model and how much memory to keep for yourself. Other machines still join with `fjotur join`.
- `fjotur uninstall --purge` removes Fjotur entirely, listing each item and its size before asking.
- OpenAI's Responses format (`/v1/responses`) and `fjotur connect codex`; OpenCode also works with small context windows.
- Fixes: when creating a pool and the port is taken by another program, it explains; creating a pool while the host isn't running installs it; the state while stepping aside no longer looks like an error; the host no longer stops when taking stock fails or is incomplete; a rename shows up at once on every machine's page.

### v1.5.0 (the first public version, 2026-12-13)

The first public version follows v1.4.0 and raises only the minor version: the brunna service's interface didn't change (`interface` is still 1). Removing the old environment variable names,
settings folders and service names doesn't count as changing the interface either, because those were only for moving the maintainer's own three machines, and users of the public version never installed them.

What this version can do is written in the README's "Status"; when it was released, the tag's message (that is, the GitHub release notes) was written in English for users from that section,
with the time each of Windows and Mac takes from install to first answer attached (`docs/launch.md` has the measured times).
