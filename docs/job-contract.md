[中文](job-contract.zh-TW.md)

# Job contract (draft)

Last updated: 2026-12-23. Status: the first version of `command` is done; the mapping to the three nouns and the seven things to confirm are in "Mapping to the three nouns" (see "How far the first version goes" at the end), said on 2026-11-30 to be done; the first user is expected to be the research project. Based on the research project's letter of 2026-11-28,
its comments after reading the first draft, and two replies from brunna.

This contract answers: **how another project (or any caller) hands a piece of computation to this system, and once handed in, how it knows it is done and what it gets back.**

It and [unit-contract.md](unit-contract.md) are two layers:

- **This one faces outward**: what a job (`job`) handed in by a caller looks like, and what record it gets back. It is the interface of the outward service; an incompatible change means a new version.
- **The unit contract faces inward**: once a job comes in, how the system cuts it into work chunks and which slots it puts them in. Callers don't see this layer.

The ways of calling (MCP tools, CLI, HTTP, brunna's adapter) are all just entry points to this contract, and none carries rules of its own.

## Turning command jobs on

This is how it is done from 1.11.0 on. In 1.10.1 there is no `fjotur lend commands`: add `[commands]` to `host.toml` by hand
(`threads`, `memory_gib`, `callers = ["owner"]`), start Fjotur again, and give `fjotur run`, `wait`, `get`, `cancel` and
`jobs` the same folder with `--folder <the folder jobs beside host.toml>`.

A pool takes no command jobs until its owner turns them on. On the machine that runs the pool (its driver):

```bash
fjotur lend commands
```

It says what turning them on means and asks: a command runs as you, on your machine, with no sandbox, so it can read,
change and delete whatever your account can, and use the network. `--threads` and `--memory` (GiB) set what they may use
together (by default half the processor threads, and the memory that is free less what you keep); `--off` turns them off.
It works on macOS and Linux. Then, on that machine, from the folder the command works in:

```bash
fjotur run --memory 0.5 --each 'data/*.txt' -- python count.py {each}
```

`{each}` in the command becomes each file in turn. A project with a `pyproject.toml` needs its `uv.lock` beside it.

The same `fjotur lend commands` on another machine of the pool lets that machine run some of the jobs handed in on the
driver: they then run there as you, so do it only where you trust every person and program that can hand jobs in on the
driver. A job too big for one machine goes to one that lends as much.

An assistant connected through MCP cannot hand in a command job as you: it is refused, and says to use `fjotur run`.

Every project named in `callers` can hand a job in, and on another machine that lends itself, the pool's driver can run
programs under that machine's account. Which project is calling is what brunna says.

The command writes `[commands]` in the settings file (`host.toml`), where `callers` says who may hand jobs in (`owner` is
you, at this machine). The jobs are kept in the folder `jobs` beside that file, unless `folder` there names another;
`fjotur run`, `wait`, `get`, `cancel` and `jobs` find it by the same settings.


## Kinds of job

There are two from the start, and there will be more later, so "kind" is a common interface with one implementation per kind, and callers specify it in `kind`:

| `kind` | What it is | First user |
| --- | --- | --- |
| `chat` | A model inference request, in a subset of the OpenAI-compatible chat completions format (what the current entry point takes) | brunna's model calls, another evaluation project |
| `command` | A command, plus input files, producing output files | The research project (cell-eval2 scoring) |

Both share the same set: submission, status, records, cancelling, notification. The shared parts are written first below, then each kind's fields.

## A job

```yaml
v: 1                          # the version of this contract
kind: command                 # chat | command
key: vc-2026-11-29-exp7-p013  # an ID the caller gives: handing in the same key again gets back the same job, not done twice
group: vc-exp7                # jobs in the same group always run to the end with the same environment and the same kind of engine (see "No silent switching")
batch: vc-exp7-scores         # handed in together: looked at together (status can query by it). Only about delivery, doesn't lock execution conditions; a batch can have no group, or be all one group
after: [vc-2026-11-29-exp7-split]   # start only after these are done (used for merging chunked results)
class: batch                  # batch | interactive; command can only be batch
deadline: 2026-11-30T09:00+08:00    # optional; if given and it can't be met, "can't be done" is returned while queueing, not given up halfway
```

### No silent switching

This is the rule the research project cares about most, and also this system's own principle:

- Conditions the caller specifies (which kind of engine, whether a graphics card is wanted, which environment) **fail with a reason when they can't be met**; they aren't switched to another way.
- For jobs in the same `group`, whatever the first one used (which kind of engine, which version of environment, which class of device), the rest follow it. When later jobs can't find a matching device,
  they wait or fail, and don't switch.
  Until the first one has fixed its conditions (started, environment not yet built), the others in the same group wait, and don't start at the same time on another machine, each becoming a "first one".
- What was actually used is always written in the record (see "The record you get back").

### No side effects

As in the unit contract: a job is "inputs go in, outputs come out". A `command`'s command may write only to its own job folder. This is the precondition for "doing the same job twice and throwing one away"
to work; the system relies on it to redo work when a device leaves, and also to spot-check (the hashes of the outputs from two machines should be the same).

## Fields of `command`

```yaml
environment:
  python: "3.12"
  pyproject: {path: /…/research-project/pyproject.toml, sha256: 9a…}   # uv needs both pyproject.toml and uv.lock to build the environment
  lock: {path: /…/research-project/uv.lock, sha256: 3f…}   # both given the same way as inputs (url, path or from); the same pair of hashes is built only once and kept for reuse
  project: in/code/research-project   # optional: where the project itself is (inside some unpacked input); if given, another layer is installed (see below)
workdir: in/code/research-project/experiments/e1b   # optional: where the command runs (inside some unpacked input or folder input); if not given, the job folder
command: [python, -m, cell_eval, score,             # one argument per item, not through a shell
          --pred, "{in:pred}", --real, "{in:real}", --out, "{out:scores}"]
inputs:
  real: {url: https://…/K562.h5ad, sha256: c0…, bytes: 10600000000}   # public data: the device downloads it itself
  pred: {from: vc-exp7-train, output: predictions}                    # the output of another job in the pool: stays on the devices, doesn't go through the caller
  code: {path: /…/research-project/handoff/exp7/code.tar, sha256: 5e…}    # the caller's file on the same machine: give the location, don't move it
outputs:
  predictions: {max_bytes: 400000000}               # kept in the pool for the next job, can be large
  scores: {directory: true, max_bytes: 16000000, return: true}   # to be taken back: at most 16 MB (see below)
resources:
  threads: 8                                        # exactly this many; counts in the engine's identity (see below)
  memory_gib: 40
  disk_gib: 20
  gpu: none                                         # none | cuda
  max_minutes: 120
  stop_grace_s: 60                                  # optional: when it is to stop, SIGTERM first and this many seconds to finish before it is ended (1–300, default 60)
requires:                                           # specified conditions: fail if they can't be met (see above)
  platform: macos-arm64                             # macos-arm64 | windows-x86_64 | linux-x86_64 …; can also be a list
                                                    # [macos-arm64, linux-x86_64]: whichever machine is free (results may differ by platform)
  engine: cpu                                       # the caller's own name, e.g. cell-eval2's cpu or gpudge
seed: 42
deterministic: same-engine                          # same-engine | across-devices | no
notify: info                                        # the kind of letter sent when done: info (default) | request | none
```

- `{in:name}` and `{out:name}` are replaced on the device with paths **relative to where the command runs**, so paths the program writes into its outputs are the same whichever machine it runs on (feedback from the research project on 2026-11-30); a name the job doesn't have is rejected. Without `workdir` the command runs in the job folder, and the paths are `in/name` and `out/name`; with `workdir`, the command runs in that folder (relative paths written in scripts, such as `open("config.yaml")`, are still found), and the placeholders become paths starting from there, such as `../../../../out/name`. `workdir` must be `in/<some unpacked input, or a folder given by path>/…` and can't contain `..`; code can be given as a folder input directly, with no tar to make (from 2026-12-14). An input with `unpack: true` is a tar file, unpacked into a folder for the command (for code).
- **Inputs can keep their original file names** (since 2026-12-05): with `file_name: s1.h5ad` on an input, the file is placed at `in/name/s1.h5ad`, and `{in:name}` becomes that file's path (a lot of scientific data is read by its extension). `file_name` can only be a file name (no folder, not starting with `.`), and can't be used together with `unpack`. Inputs without it are still `in/name`.
- **The environment has two layers** (since 2026-12-05): the shared layer is built once from the hashes of `python`, `pyproject.toml` and `uv.lock` and kept for reuse, with `uv sync --frozen --no-install-project`, without installing the project itself (an environment cached only by the lock that had the project installed would run the old copy when the code changed but the lock didn't). When `environment.project` is given, a thin layer is built on top by "shared layer + hash of the code + project location": it sees the shared layer's packages through `.pth`, and then installs the project with `uv pip install --no-deps` (not editable). Projects with a `src/` layout can be imported, and `[project.scripts]` commands are on `PATH` too (the thin layer first). On the same machine, the same code is installed only once; the package list in the record is both layers together.
- **What a build sees**: a project's own build backend runs while its environment is built. Of the variables on the machine that builds, it is given only where things are (`PATH`, `HOME` and the like), the network's proxy and certificates, the compiler's settings, and those that begin with `UV_` or `LC_`. A password for a package index kept in a `UV_` variable can be read by what is built there.
- **Inputs come from three sources**:
  - **Public URL + hash**: the device downloads it itself, compares the hash after downloading, and fails if it doesn't match; the same hash is downloaded only once and kept on the device.
  - **The output of another job in the pool** (`from` names that job's `key`): that job must have been handed in by the same caller and be finished. Outputs are kept in the pool by hash,
    moved between devices only when needed, and don't go back to the caller. So intermediate products in a pipeline (for example prediction files of hundreds of MB) don't travel back and forth.
  - **The caller's files on the same machine** (`path` + `sha256`; for example its own code, split settings, intermediate files it computed). Based on brunna's reply of
    2026-11-30 (the maintainer's direction: "on the same machine don't move files, give the location"): neither project has a sandbox, so each can already read the other's folders.
    Rules: the caller writes the file in **its own** folder, and after writing renames it into that path (so we never read a half-written file); we verify the sha256 before reading, and if it doesn't match we reject with
    `input_mismatch`; we **don't write into the other side's folders**.
    `path` can also be **a folder** (since 2026-12-13): no packing needed, read in place. Before starting, a copy-on-write clone (APFS `cp -c`) is made for the command,
    so the command changes only that copy and the original folder is untouched; the hash is then verified on the copy. A folder's `sha256` is computed like this: one line per file,
    `<relative path>\0<that file's sha256>\n` (paths use `/`, sorted by path; empty folders don't count), then sha256 over the whole text. You needn't compute it yourself: `python -m fjotur.job hash <path>`
    or the MCP tool `hash_path` gives `sha256` and `bytes`, and with `--files` (in MCP, `files: true`) it also lists each file's sha256, so you can check them yourself.
    A job with a folder input **runs only on the machine where the folder is**, and isn't placed on another machine; if `requires.platform` asks for a platform other than this machine's, it is rejected at submission.
    Before every job starts, it clones first and recomputes the hash. Measured on mini (M4 Pro, 14 cores) with a 5 GB folder, load about 5 at the time with another job running: 50 files of 100 MB, clone 0.01 seconds, hash 2.1–2.3 seconds; 20,000 files of 256 KB, clone 2.1 seconds, hash 7.3 seconds the first time and 2.9 seconds the second (2026-12-13). So a 5 GB input waits about 3 to 10 seconds more before starting.
    A single-file `path` input is moved over by us when the job is placed on another machine (packed and sent, hash verified on arrival). What to do once either side has a sandbox: brunna has a draft
    (its docs/design/shared-data.md: the producer declares readers, the reader is approved by the maintainer), to be followed when the time comes.
- **Outputs you get back**:
  - Small ones (those with `return: true`, at most 16 MB together) come back through `job_result` when it is asked for them by name (`output` in MCP, `--output` on the command line), because MCP tools and `brunna service run` can only carry back that much.
  - Large ones are written in **our own** folder, `jobs/<caller>/<job key>/out/` in the jobs folder (renamed after writing), and the letter on completion carries each output's path, size and the first 12 characters of its sha256 (the whole one is in the record); a caller that wants to keep them
    copies them itself. On the same machine this is how they are handed back; they can all also be inputs to the next job.
- **The thread count is part of a `command` job's engine identity** (the caller's own program; this system's whole-number engine is not: its results don't depend on the thread count, a test comparing 1 and 3 threads is bit-identical, and the hash is decided only by the model file). The research project measured: GEARS with 8 and 14 threads gives different training results; rerunning with the same number gives the same. So
  `threads` is "exactly this many", not a ceiling; on the device, variables like `OMP_NUM_THREADS` are set accordingly at the same time, and recorded.
- **`deterministic` has three levels**:
  - `same-engine`: the same only on the same kind of device with the same engine identity (platform, processor model, thread count, environment, graphics card and driver). Spot checks are done only between two machines with the same identity.
  - `across-devices`: the same on any device (for example cell-eval's scoring, which the research project expects to be so but hasn't verified; it can be the first instance for spot checks).
  - `no`: not guaranteed. No spot checks, and a result redone when a device leaves may differ; the record says which attempt's output it is.
- `notify` defaults to `info`: when done, an info letter is sent to the project that handed it in, which its next session sees at the start. `request` is used only when the other side should "act on receipt",
  and only when whoever handed it in asks for that.
- **Chunking is left to the caller**: cell-eval2 already has "score in pieces, merge at the end", so the caller hands in N chunk jobs plus one merge job whose `after` points at them.
  The system doesn't guess how to cut a command.

## Fields of `chat`

```yaml
model: Qwen/Qwen2.5-14B-Instruct
messages: [{role: user, content: "…"}]
max_tokens: 512
temperature: 0           # 0 by default; above 0, tokens are drawn by a seed, the same on every whole-number device
equivalence: distribution   # distribution | quality (the unit contract's two levels of equivalence)
```

The same as what the current HTTP entry point takes, only with the shared fields added (`key`, `group`, `class` and so on), and it can be handed in and left, to be collected later.

## Status

```
received → queued → running (on which machine) → done | failed | cancelled
```

A failure always carries a reason, chosen from a fixed few, plus a description:

| Reason | Meaning |
| --- | --- |
| `cannot_meet` | No device meets `requires` or `resources`, or the `deadline` can't be met |
| `input_mismatch` | A downloaded input doesn't match its hash, or can't be downloaded |
| `environment` | The environment can't be built from `uv.lock` |
| `exit` | The command ended with a non-zero code, or did not make an output it was to make |
| `timeout` | Exceeded `max_minutes` |
| `memory` | Exceeded `memory_gib`, and was stopped when this machine needed the memory back; or was stopped four times because the machine needed its memory back, even within `memory_gib` (the description says how much it held each time): that machine cannot hold it at this time |
| `output_too_large` | An output exceeded `max_bytes` |
| `device_lost` | The device left midway, and redoing also failed (it is redone automatically first) |
| `refused` | This caller may not hand in this kind of job |
| `unknown` | A job with `effects: external` was interrupted after its command had begun: what it did is not known, so it is not run again (see below) |
| `replaced` | Only on a `cancelled` job: another took its place in line (`replaces`, see below) |
| `runner` | Something went wrong on our side (the command hadn't started, or it is unrelated to the command), with the error in the description; not a problem with the job itself, so it can be handed in again (with a different key) |

### How to resubmit after a failure

A `key` identifies the whole content (the whole JSON, including `resources`). Handing in the same `key` again with not a single character changed doesn't redo it; you get back the current status of the original job, and one that already failed is still that failure.
If the content changed (for example `memory_gib` raised) while reusing the same `key`, it is rejected: `was handed in before with other content: a new job needs a new key`. To change a job that is still queued (for example to raise its memory), hand it in again under a new `key` with `replaces: <old key>` (from 2026-12-14): the old one ends `cancelled` (reason `replaced`, with `replaced_by` the new key), and the new one takes its place in line. If the old one is already running or has ended, this is refused, saying why; a running one is cancelled first, or left to finish.
**`effects`** (from 2026-12-14, optional): `local_outputs` (the default: it writes only its outputs) or `external` (it may change things beyond its outputs, such as writing a database, sending mail or calling an outside service). An `external` job interrupted after its command had begun (the machine dropped off, the owner took it back, the runner restarted, as below) is not run again by the service: it ends `failed` with reason `unknown`, saying what it did is not known; look, then hand it in again under a new `key`. One interrupted before its command began is retried as usual.

So to redo after a failure, always use a new `key` (for example add `-b`, `-c`). Jobs interrupted through no fault of their own (the machine dropped off, the owner took it back, memory was taken by another program,
the runner restarted) are retried by the service itself with the same `key`, with no need to resubmit; the attempt in which the runner was stopped has a `why` saying who stopped it and why (for example a restart to deploy a new version), and no new job starts while a new version is being deployed: queued jobs still say what they really wait for, and only one that could start anyway says "would start now, but …" and until when at the latest; an attempt stopped because its owner needed the memory back (memory) has a `why` giving the reason and the busiest programs then (name, pid, CPU, memory); the record's `attempts` gains one entry, and the waiting message also says the previous attempt was stopped halfway. A job stopped for memory does not start again at once (from 2026-12-16; before, it could be stopped again every minute): it waits 5 minutes after the first stop, 10 after the second and 20 after the third, its state says from when (`not_before`, and the waiting message), and after the fourth stop it fails with `memory` instead of being tried again. While a job runs, `status` gives as its `log` this attempt's output from its start (the `--- attempt N …` line) up to now.

**When a job is stopped, it is asked first and given time to finish (from 2026-12-14).** To stop a running job, its whole process group is sent SIGTERM and given `resources.stop_grace_s` seconds (default 60, at most 300) to end by itself; only then is it sent SIGKILL. Two cases give less time: when its owner needs the memory back, at most 20 seconds (the host waits only 30 seconds for memory to come back), and when the service itself restarts, at most 8 seconds (the system gives the host 20 seconds to stop). The command's environment variable `FJOTUR_CHECKPOINT` is a folder, the same for every attempt of the same job: on SIGTERM, write into it what lets the job carry on, and at the start of an attempt, look at what is in it first. It is deleted once the job ends (done, failed, cancelled). This folder is only on the machine that took the job in; a job sent to run on another machine's program unit has none. A running job is never stopped so that the service can start a new one, and no longer for the machine being busy (high load): it only runs slower. The only stops are: cancelled, over its time, the service restarting, its owner taking the machine back, the host needing the memory back.

### How memory is measured

`resources.memory_gib` is the amount asked: while running it is measured about once a second. When the measurement exceeds it, the job is not stopped at once (from 2026-12-14; before, it failed with `memory` at once): its state gains a `warning`, its log a line of warning, and it goes on; but when this machine needs the memory back, it is the first stopped, and it fails with `memory` and is not retried by itself (retried asking the same, it would only be stopped again): hand it in again with a higher `memory_gib`. This holds on the machine that took the job in; on another machine's program unit only its log warns, and a job stopped for memory is retried, up to the four stops above. What is measured is **the whole process group**
(the command and all the child processes it starts) together:

- **Mac**: the sum of each process's `phys_footprint` (the "Memory" shown in Activity Monitor), including compressed pages and pages put in swap. So it is larger than
  the maximum resident set size of `/usr/bin/time -l`, which covers only one process and doesn't count the compressed part (once measured 17.6 against 18.5 GiB).
- **Linux**: the sum of each process's RSS (`ps -o rss`). Pages shared by several processes are counted once for each, so when several processes share a large array the total is higher than actual.
- **Windows**: the command runs inside WSL, measured the Linux way.
- At the end, the system's recorded peak RSS of a single process (`ru_maxrss`) is also compared once, and the larger is taken; commands too short to be measured get a number too.

Measuring beforehand: run a scaled-down version or a whole one on the same kind of machine, and measure the peak of the whole process group. On a Mac the closest is the "Memory" column in Activity Monitor,
or `footprint -p <pid>` (adding child processes too); on Linux, the Maximum resident set size of `/usr/bin/time -v` (counts only one process;
with child processes, add them up). When handing in, leave at least **20%** more, and no less than **2 GiB**; when the data grows with the input, measure with the largest input.
Each of the `attempts` has its own `peak_memory_gib` (the peak measured), and `memory`: one point every 30 seconds, `[seconds since the start, the highest GiB in those 30 seconds]`, which shows when memory grew (since 2026-12-13; earlier records don't have it). The `peak_memory_gib` on the record as a whole is the last attempt's. The next batch can be adjusted by it.

An attempt that ran on the machine that took the job in also has `room_gib`: what command jobs there could have as it started,
beside the others running (since 2026-12-17). One stopped because the machine needed its memory back says why in its `why`:
the time, and the numbers the stop was decided on, either the system's own word that memory is under pressure or how far
short of what the owner keeps the machine was, with the memory available, kept for the owner, set aside for the model units
and left. The host's log says the same.

## The record you get back

Every job has one, listing as many attempts as were made (redoing and spot checks both count):

| Field | Contents |
| --- | --- |
| `job` | The system's ID, plus the `key` and `group` the caller gave |
| `attempts[]` | Each time: on which device, start and end (by that device's clock), end status, exit code |
| `engine` | The engine and version actually used; for `command`, the platform, processor model, thread count and related environment variables (`OMP_NUM_THREADS` and so on), the version of every package in the built environment, the Python version, and when there is a graphics card its model, driver and CUDA version; for `chat`, which engine, which devices, the numeric specification |
| `command` | The command actually run, after paths were substituted |
| `inputs` | The hash each input was checked against |
| `outputs` | Each output's hash, size and path; the bytes of one marked `return` are fetched by naming it (`output`, `--output`) |
| `log` | The last part of the command's standard output and error; the full ones are fetched separately |
| `checked` | If spot-checked: whether the hash produced by another machine was the same |

## Entry points

| Action | MCP tool | CLI |
| --- | --- | --- |
| Hand in (one job or a batch) | `submit_job`, or `start_job` with `command` | `… submit <file>` (JSON; `-` is standard input; a list is a batch) |
| Look at status (one job, a group or a batch; the environment's package list is left out by default, only how many is said; add `--full` for it) | `job_status` | `… status <key, group or batch> [--full]` |
| Get the record and the outputs to take back (at most 16 MB) | `job_result` | `… result <key>`; `--output <name>` sends back that output's bytes (a folder as tar) |
| Cancel | `cancel_job` | `… cancel <key>` |
| Let go of your jobs that ended more than so many days ago, with their records, logs and outputs. Without `--yes` it only says how many there are and how much they take. One that a job not ended yet reads from, or comes after, stays; `--everyones`, for the machine's owner, takes every caller's. Gone is for good, and the key may be used again | — | `… clear --older-than <days> [--everyones] [--yes]` (from 1.12) |
| The sha256 to give for an input by path: a file's, or a folder's (with each file's too, when asked) | `hash_path` | `… hash <path> [--files]` |
| How a job is written: its fields, states and record | `job_format` | `… format` |
| How much memory command jobs may have on this machine: now (`now_gib`, beside the jobs running, less what they may still grow to), usually (`usual_gib`, what they could have with no command job running, the median of a point a minute over the last day, since `usual_since`), and at most (`most_gib`, with nothing else running on the machine); given an amount, how many jobs asking it fit at once in each | `job_room` | `… room [--memory <GiB>]` (from 2026-12-14) |
| Hand in this folder and a command directly, with no job file to write (the caller is owner, and it runs only here; the folder is given as a folder input and the command runs in a copy; `--out name` is a folder the command writes into as `{out:name}`) | — | `… run --memory <GiB> [--threads N] [--minutes M] [--key K] [--out name] -- <command>` (from 2026-12-14) |
| The jobs running and queued here now, one line each (memory asked, what a running one held at its last point, why a queued one waits; this machine's owner sees every caller's) | — | `… status` (no key; from 2026-12-13) |

**Every action has a CLI**: the caller's programs (for example the research project's `compute.py`) can't call MCP tools, only the CLI (through something like
`brunna service run fjotur -- submit <file>`). Every action returns right away, answering in JSON; a rejection exits with code 2 and carries the reason. Jobs run on the long-running host agent, so they aren't bound by brunna's limit of
15 minutes per call.

**How to know it is done**: the caller can come back and look at the status later; also, a letter is sent according to `notify` (see above). brunna currently has no mechanism for "a letter arriving triggers work on the other side".

**What is packed for a job, and for how long it is kept** (from 2026-12-25): where handing in packs a folder (`… run`, with the folder and what
`--in` names), the pack is a copy in the job service's own folder, named by the hash of what is in it. Once no job that has not ended
names it and it has lain there for **7 days**, it is removed. The host's log then says how many went, how large, and which callers handed them
in, never what was in them. Only these copies are removed: a file or folder a job gives by path is the caller's own and is only read, and a job's
outputs and record are not touched. The same can be handed in again at any time, and is packed anew.

## Who can hand in what

- `command` runs the caller's program on a device, so **only jobs handed in by the maintainer's own projects are accepted**, and they run only on the maintainer's own devices. Strangers' devices don't take
  `command`.
- "Who is calling" is read from the `BRUNNA_CALLER` brunna gives (brunna's reply of 2026-11-30) (the calling project's name; when the maintainer calls from his own terminal it is `owner`). **Limit**: only for projects shut in a sandbox
  is this name decided by the platform from the folder and impossible for the project to change; projects without a sandbox run as the maintainer, and the name is only what they claim. So accepting
  `command` uses an allowlist, knowing that the allowlist only stops projects in a sandbox.
- A command's reach on a device is the same as now: only in that device's dedicated folder, one subfolder per job, cleaned up when done (all that is left is the caches of environments and downloaded inputs). An input to unpack (`unpack: true`) is unpacked once on a machine by its hash, and each job gets a copy-on-write clone of it (APFS on macOS, a Linux file system with reflink; a full copy where neither), so a job that changes its own copy changes no other's. What the cache keeps (downloaded inputs, unpacked folders, environments, projects' layers) is removed once no job has used it for a week and none is using it now (since 2026-12-14).
- When the machine's owner or another project wants to use the machine, the pool steps aside: queued jobs wait, and running ones finish within `max_minutes` or are cancelled and redone.

## Relation to the unit contract

- A `chat` job is the current `request`, chunked the existing way.
- A `command` job is **a new kind of work chunk, `command`**, not cut (the caller does the chunking); it uses no model chunk, and takes the device's cores, memory and
  graphics card. So the capability description must also record these resources for each device, and placement must choose devices by `resources` and `requires`.
- "Doing the same job twice and throwing one away" and spot checks follow the unit contract's rules.

## Not settled yet

- ~~The caller's files reaching another machine~~: done. On the same machine giving the location is enough (see "Inputs"); when a job runs on another machine (for example the PC), files cross in parts and are deleted there when the attempt ends
  (see "Files travel between machines in chunks" below). Before 2026-11-30 this blocked the research project's first batch of jobs (its code is in a private repo, with no public URL); now jobs on the same machine
  are no longer blocked.
- On which machine outputs in the pool are kept, for how long, and how they count in backups (intermediate products of hundreds of MB, GEARS's model folders).
- Each device's memory is different: one GEARS training run on Replogle takes about 35 GB; mini (64 GB) and the PC (63.7 GB) can hold it, the MacBook (16 GB) can't; placement must exclude by
  `memory_gib`.
- ~~How many `command` jobs one device runs at once~~: done on 2026-12-05, counted by the threads and memory lent (see "Done" below).
- ~~`chat` with sampling (`temperature` above 0)~~: done (2026-12-01). The whole-number engine draws by the temperature and the seed, and the same seed gives the same text on every whole-number device, so spot checks still mean something.
- Streaming processing (the research project says data of hundreds of millions of cells will come in the long run).

## Mapping to the three nouns, and what to confirm with the research project (2026-11-30)

[proposed] Following "Extended to all computation" in [structure.md](structure.md) and [unit-contract.md](unit-contract.md): a `command` job is a `program`
work chunk. `environment` is its operator chunk (the environment, whose identity is `python` and the two hashes, including neither the platform nor the code); `inputs` are operand chunks (the code's tar is one too);
`outputs` are the operand chunks it computes. The format callers see doesn't change, except for the few items below. **None of them has changed the code yet; they wait for the research project's reply**; until then, things are done as now.

1. **How far `group` locks.** (The research project answered: no need, keep it as is.) Now the first job of a group locks the platform, processor model, thread count, environment and `requires.engine`, and later ones that differ fail with `cannot_meet`;
   so chunks of the same group **can't** run on mini and the PC at the same time. Proposed: an optional field that relaxes this only when the caller explicitly chooses it; without it, as now:

   ```yaml
   group_rule:
     same: [environment, threads, engine]      # these must agree across the whole group; leaving out platform and processor allows crossing platforms
     platforms: [macos-arm64, windows-x86_64]  # allowed platforms; each job's record states where it ran
   ```

   The system won't relax this on its own because a job says `deterministic: across-devices`.
2. **`requires.engine` is only a name.** It is recorded and counts in the `group`'s consistency, but the system doesn't recognize names like `gpudge` and won't pick a machine with a graphics card because of it; choosing machines
   looks at `resources.gpu` and `requires.platform`.
3. **Graphics card memory is given separately.** `resources` gets `vram_gib`. The PC's 4070 Ti has only 12 GB, and LLM units may be holding it; `memory_gib` is system memory.
4. **How large outputs are handed back.** Now large outputs all stay in mini's jobs folder (only mini runs jobs, so that is handing them back). Once across machines there are three kinds: `return: true`
   (within 16 MB, carried back directly); a new `deliver: true` (moved back to mini's jobs folder, done only once the sha256 is verified, no size limit except `max_bytes`);
   and with neither, intermediate products, kept on the machine that produced them for `from`, moved only when needed.
5. **How results across platforms are compared.** Floating point outputs are almost never bit-identical on mini and the PC, so for "the two machines' results are the same" the caller must say how to compare. Proposed optional field:

   ```yaml
   compare: {output: scores, method: numbers, rtol: 1.0e-6, atol: 1.0e-9}   # or method: sha256 (bit for bit)
   ```

   With it, the system can record "compared, passed or failed" for `across-devices` jobs; without it, it stays "not compared", and results don't stand in across devices.
6. **The environment on Windows.** The same `uv.lock` needs matching packages on Windows, especially the CUDA build of torch, whose source must be specified separately in `pyproject.toml`. For jobs that need a graphics card,
   after building the environment the system first checks whether it can see the graphics card, and fails with `environment` if it can't. Whether the PC uses native Windows or WSL2 (Linux) isn't settled yet.
7. **Stepping aside.** The PC is the maintainer's; as soon as he uses it, the job stops and later reruns from the start (the program has no midway takeover). Stepping aside doesn't count as a failure, but has a limit. Long jobs that can't be cut (for example a two-hour
   GEARS training) are placed on mini first; to place them on the PC, can the program save checkpoints in a folder and continue from there when rerun?

### The research project's answers (2026-11-30)

1. **`group`**: no `group_rule`. Training within the same comparison (including runs that change only the seed) must all use the same platform and the same thread count, because on CPU changing machines changes the result,
   which would be taken as seed noise. So **keep the current locking** (platform counted in the consistency conditions), and `group_rule` isn't done. Independent jobs not in the same comparison may run across platforms, with the record stating where.
   Not mixing CPU and GPU is guarded by `requires.engine`.
2. **`requires.engine` only as a name**: fine; the record also states the actual platform and processor model (already the case).
3. **`vram_gib`**: gpudge hasn't run yet, so its usage is unknown; they will measure it on the PC first. Until then it is treated as unknown, not guessed.
4. **GEARS's model folder (about 13 MB) and prediction file (about 18 MB) both need `deliver: true`**: training takes several hours, and these are results to keep.
5. **`compare` only as a check**: one machine's result doesn't stand in for another's. For cell-eval2's summary scores, tentatively `atol: 0.001`, `rtol: 0` (three decimals are reported, and meaningful differences between methods are about 0.01).
   Without it, it stays "not compared".
6. **Windows**: neither `uv.lock` (the main program and `tools/gears`) has been built on Windows, and the source for the CUDA build of torch isn't specified; GEARS's environment pins torch 2.3.0.
   **WSL2 (Linux) on the PC is more convenient for them**: on Linux, torch from PyPI itself comes with CUDA, so `pyproject.toml` needn't change.
7. **Stepping aside**: GEARS 0.1.2 training has no checkpoints, and continuing while staying bit-identical to running straight through isn't simple, so **long GEARS training goes on mini**. A cell-eval2 scoring run takes about
   30 minutes, and rerunning from the start when interrupted on the PC is acceptable.

So the first cross-machine case is: **cell-eval2's scoring chunks go to the PC** (independent jobs, or the same group but the same platform), and GEARS stays on mini. **On 2026-11-30 it was decided that the PC uses WSL2** (he installs it himself; it needs administrator rights): program jobs on the PC run inside WSL2's Linux (platform `linux-x86_64`), while the host agent stays on Windows (stepping aside still looks at Windows' keyboard and mouse).
  **Installed the same day**: two Windows features (Windows Subsystem for Linux, Virtual Machine Platform), WSL 3.0.5, Ubuntu 24.04, a dedicated user `hetero` (no sudo, with everything only in
  `fjotur-device/` in its home folder), uv 0.13.10 in `bin/` there; `.wslconfig` gives WSL 48 GB of memory and uses mirrored networking. Inside WSL `nvidia-smi` sees the
  4070 Ti (12 GB, driver 617.42), 20 cores, 47 GiB of memory, and it can reach the internet. Right after installing, it **couldn't reach mini on the tailnet** (mirrored networking doesn't carry Tailscale's
  interface, and the route to 100.x went through the LAN gateway); **after the PC rebooted it could**: WSL gained Windows' Tailscale interface (`eth3`, the PC's 100.x address),
  and the route to mini goes through it, with no need to install Tailscale separately inside WSL. Probably before the reboot Tailscale's interface came up later than WSL's virtual machine; whether WSL still sees it after Tailscale reconnects
  hasn't been tried (if it doesn't, the program unit can't reach the meeting point, the log will say so, and the host will keep restarting it).
  So the PC's program unit is entirely inside WSL: the host on Windows starts and watches it with `wsl.exe -d Ubuntu-24.04 -u hetero -- …`, and it connects to
  mini's meeting point with the PC's credential itself; sending and receiving files and running commands all happen inside WSL (stepping aside is still done by the host on Windows watching the keyboard and mouse).

  **On 2026-11-30 the first cross-machine job ran to completion**: a small job with `requires.platform: linux-x86_64` was handed in from mini (building the environment with `pyproject.toml` plus `uv.lock`,
  reading one input, writing one output to hand back); the job service handed it to `pc.programs` through the meeting point, which built the environment inside WSL and ran it to completion, and the output was handed back to mini with its hash verified.
  The record shows device `pc`, platform `linux-x86_64`, processor i7-12700K, and the locations in the command are relative (`in/score`, `out/result`).

  **The same day the research project's first real job also ran to completion on the PC** (`celleval-2`, cell-eval2 scoring, 8 threads): the code, `pyproject.toml` and
  `uv.lock` were the same as the run on mini (`vc-celleval-k562-mini-1`), and the h5ad was given by public URL for the PC to download itself (10.6 GB, about 20 minutes). From submission to completion took 40 minutes,
  with peak memory 12.06 GiB (mini recorded 21.66; Linux measures the resident memory of the process group, the two sides measure differently and can't be compared directly). Compared with mini's result: 101 files
  on both sides, 16 bit-identical; after aligning the CSVs by text fields, the largest difference among 35,507 numbers was 7.1e-15, well within the atol of 0.001 the research project gave. What differed was
  the row order of many CSVs, and two digests in `scored.csv` (the scores the same), which is a matter of their program and has been reported back to them. The first submission, `pc-1`, was rejected because its path input exceeded
  the 2 GiB limit of the time, which is why the public URL was used instead; this limit was later removed (see the next section).

## How far the first version goes (2026-11-30)

The code is in `src/fjotur/job/`. Done:

- **How many jobs each unit runs at once is counted by the threads and memory it lends** (since 2026-12-05; before that, one at a time): mini itself, and each program unit that connects in (now the PC's WSL), split by `requires.platform`. Before a job starts, the threads and memory needed by the jobs already running are deducted first, and it starts only if the rest fits; memory also looks at what is **actually free on this machine now**, minus what the running jobs may still grow by (what they asked for minus what they use now), so memory taken by other programs counts too. A program unit says once in `hello` how many jobs it takes at most (`seats`, by default equal to the threads it lends; `--seats` can set it), and in `alive` reports how much memory each job is using now; older versions that don't say `seats` are treated as one at a time, so old and new can run mixed. On the same machine, building the same environment or fetching the same file at the same time is done by only one, and the others wait for it to finish. When mini's host agent settings have `[commands]` (how many threads and how much memory to lend, which callers to accept), the host agent also starts a
  `python -m fjotur.job work`, watched by it like the front and the job process, and restarted when it crashes. The jobs folder is `jobs/` in the runtime (brunna's suggestion);
  the CLI reads its location from `jobs.toml` (not in version control) where it runs, and uses `~/services/fjotur/jobs` if there is none.
- **Stepping aside when mini is busy** (maintainer, 2026-11-30: "yes, by load"). mini is the driver, and also everyone's machine (agents, the research project's own training); hardly anyone touches its keyboard or mouse,
  so it would never step aside by looking at input alone. Before the job service starts a job on this machine, it looks at the one-minute load: if the load of other work plus the threads this job needs exceeds the number of cores (mini
  has 14), it doesn't start, and the status's `waiting` says "other work keeps a load of N". The load of other work is the load read minus the threads of jobs running on this machine. A job already running
  used to be stopped (recorded as `busy`) when the load stayed too high after five minutes; from 2026-12-14 it is no longer stopped, it only runs slower, since stopping loses what was done while a busy machine only makes it slower. Systems where the load can't be read run anyway, and the log says so once. The cost: the one-minute load still carries a job after it finishes, so consecutive
  jobs wait a little in between; when mini is busy all the time, jobs that can only run on mini (with no platform written) keep waiting, and those with a `deadline` still fail when it is reached. The load is read through a system call,
  not an external program.
- **Files travel between machines in chunks**: inputs handed to another machine and outputs handed back are requested chunk by chunk by the receiving side (4 MiB per chunk, only one chunk on the way at a time), so however large a file is it never has to
  be held whole in memory, and the connection doesn't go silent for a long time because of one large message. The old limit of "inputs given by path at most 2 GiB together" was removed, replaced by the unit first checking its own disk:
  if the inputs to be placed (folders count double: the tar plus the unpacked copy) plus 2 GiB of headroom don't fit, it fails with `cannot_meet`, stating how much is missing. Inputs handed over are, as before,
  kept only until the end of this attempt, and handed over again for the next. Both sides state the protocol version they speak, and units that differ refuse, with the log saying to update. These bytes are relayed through the meeting point on mini,
  the same program as the models' traffic: how much slower each token gets while a large file is being transferred hasn't been measured yet (not measured while GEARS trains on mini).
- Only the long-running side writes job state; the CLI only drops two kinds of request files, "hand in" and "cancel" (renamed after writing), and reads its answers from the existing state, so it returns right away.
  At submission the format is checked first on the CLI side, and a wrong one is rejected right away; the same key with different content is also rejected right away.
- All three kinds of input are done (public URL, path on the same machine, another job's output), always copied first (on APFS a copy-on-write copy, so even large files take no space) and then
  verified by sha256, so later changes the caller makes to the original don't get mixed in. `unpack` unpacks tars with Python's `data` filter (no escaping the folder).
- Environment: built from `pyproject.toml` plus `uv.lock` with `uv sync --frozen --no-install-project`, the same pair of hashes built only once.
- Commands don't go through a shell, and run in a folder of their own per job: `HOME` and `TMPDIR` point to that folder, `PATH` has only the environment's `bin` and the system's (with no environment given, on a system that has `python3` but no `python`, one more folder comes first, in which `python` is the system's `python3`; since 2026-12-14), and the thread variables
  (`OMP_NUM_THREADS` and four others) are set to `threads`, all recorded. Each job is its own process group, and the whole group is stopped on cancel, timeout, exceeding memory when the memory is needed back, or the host agent stopping.
- `memory_gib`: the resident memory of the whole group is measured once a second; past it, the job is warned and goes on, and is the first stopped when the memory is needed back (see above). Before starting it also looks at how much the machine has available,
  and waits if there isn't enough (the status's `waiting` says what it waits for).
- The first job of a `group` records the platform, processor, thread count and environment; later ones that differ fail with `cannot_meet`. If jobs named by `after` and `from` aren't done, it waits;
  if they failed or were cancelled, this job fails. `deadline`: at intake and each time before starting, it works out whether "now plus `max_minutes`" can make it.
- When the host agent is stopped (deployment, reboot), running jobs are stopped as a whole group and go back to the queue, and next time is a new attempt; after being stopped three times it fails with `device_lost`.
- When done, a letter is sent according to `notify` (`brunna send`); if it can't be sent, this is recorded in the status and the host agent's log says so too, not silently. Jobs handed in by `owner` get no letter.

Not done, rejected on receipt or stated:

- The MacBook (no program unit yet), graphics cards (`gpu: cuda` is rejected with `cannot_meet`). When `requires.platform` is a platform the pool doesn't have now, it isn't rejected,
  but queued until a unit of that platform connects in, with the status's `waiting` saying what it waits for; the PC takes `linux-x86_64` jobs through WSL, see the previous section.
- `chat` isn't handed in here yet; it is rejected with a request to use the HTTP entry point instead. (The MCP tools for `command` are done; see [mcp.md](mcp.md).)
- **"May write only to its own job folder" isn't enforced**: commands run as the host agent, not shut in a sandbox; pointing `HOME` and `TMPDIR` at the job folder only makes ordinary programs
  write there. So only callers on the allowlist (the maintainer's own projects) are accepted.
- Spot checks (`checked`) aren't done yet, and the record has no such item; `deterministic` is only recorded.
- YAML: the host agent's environment has no pyyaml, so hand in JSON.
