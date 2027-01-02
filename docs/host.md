[中文](host.zh-TW.md)

# Host agent (host)

Last updated: 2026-12-23. Status: [Settled] the name and the split of roles (maintainer, 2026-11-29: "use host"); the rest was [Proposed] and has been implemented since. What is still missing is said in each section.

This document answers: how a machine joins the compute pool, who keeps it running, who knows what this machine has, and who decides how much it lends.

## Why it is needed

Until today, for a machine to contribute, someone starts one or more `python -m fjotur.serve` by hand and tells each which engine, which card and how much memory to use.
The PC runs two: `pc` (the graphics card) and `pc-cpu` (the processor). This has four problems:

- **Nobody recognizes what the machine has**: the engine, the compute device and the memory all have to be filled in by whoever starts it.
- **The devices on one machine don't know about each other**: both think they have that much memory, while in fact they share the same memory; the processor one's threads fight the graphics card one for cores;
  and the front doesn't know that handing off between them needs no network.
- **Nobody keeps it running**: close the terminal and it stops.
- **Nobody speaks for the machine's owner**: there is no place to set how much to lend, or whether to step aside while the owner is using it.

## Roles

| Program | How many per pool | Who starts it | What it does |
| --- | --- | --- | --- |
| Fjotur's host (host agent) | One per machine | The operating system or brunna, at boot (see "Staying on") | Takes stock of this machine, decides how much to lend by the owner's settings, starts and stops the worker processes under it; the designated machine also starts the front |
| `front` (front) | One | The host agent of the designated machine | Unchanged: meeting point, measuring, placement, queueing, outside entry point |
| Worker process (today's `serve`) | One per compute unit | The host agent | Unchanged: holds the model, computes |
| Process of a `command` job | One per job | The host agent | Runs the command in the job's own environment, cleans up when done ([job-contract.md](job-contract.md)) |

The host agent is the only thing a user installs and keeps running. It starts the worker processes and the front, and the user no longer starts `serve` by hand.
The "device agent" in the architecture document (`DeviceAgent` in `agent.py`) stays in the worker process, with the same name and duties.

What it looks like on one machine:

```
Fjotur host            the only resident program, the only one installed to start at boot
  ├─ front                     only on the designated machine
  ├─ worker process pc.card    graphics card
  ├─ worker process pc.cpu     processor
  └─ command job processes     each in its own environment, cleaned up when done
```

Worker processes are processes, not threads: an error in the graphics card one must not bring down the processor one; different engines need different environments (MLX, the CUDA build of torch, the caller's own
`uv.lock`); and when stepping aside for the owner, stopping or restarting a process is clean.

## What the host agent does

### Taking stock

When it starts, it first looks at what this machine has and writes it down as an inventory:

- Operating system and architecture, processor model, number of cores, which instructions the processor has (for example AVX-VNNI, i8mm, which decide how fast the whole-number engine is), memory size, disk space.
- Each graphics card: model, video memory, driver and CUDA version; Metal on Apple silicon.
- **Which engines can be used, and why the others can't**: only Apple silicon has MLX; NVIDIA cards need the CUDA build of torch; the whole-number engine on the processor needs a C compiler
  (the system's own, such as the Xcode command line tools, or else the one in the ziglang package; on Windows always ziglang's). For those that can't be used, the reason is stated, never skipped silently.

**What the engine knows is asked of the engine, not detected separately**: the whole-number engine's `engines/whole/here.py` (`processor(build)`: compiler, instruction set, how products are computed and why it can't be used; `cards(memory)`: each card's model, memory, and whether the vendor's 8-bit multiply and single-step kernels can be used). `cards(memory=True)` opens the card and holds a few hundred MiB until the process ends, so the resident host agent asks it from a short-lived child process. Only facts about the machine itself (processor model, number of cores, memory, drivers) are asked by the inventory, once per platform.

Each platform asks about hardware in a completely different way (`sysctl` and `system_profiler` on macOS, system queries and `nvidia-smi` on Windows, `/proc` on Linux), and phones will come later,
so the inventory is **one common interface, with one implementation per platform**.

### Deciding how much to lend

The owner's settings (see "Joining and settings") say what to lend and how much; by them the host agent cuts the inventory into a few **compute units** (for example `pc.card`, `pc.cpu`), each
with limits (memory, cores, threads, whether it may run `command`).

Both kinds of device boundary must be supported ([Settled] in the architecture document):

- **Owned**: the whole machine is given to the pool.
- **Borrowed**: the pool steps aside while the owner is using it. The host agent is responsible for seeing that "the owner is using it", then letting queued work wait and running work finish or stop and redo by the job's rules,
  and telling the front that this unit is away for now.

### Managing the worker processes under it

- Starts a worker process per compute unit (that is today's `serve`, with the engine, compute device and memory limit the host agent chose for it); restarts it when it crashes, and when it restarts too many times, stops and says why.
- It keeps the budget of the whole machine: the memory and cores of all worker processes and `command` processes together don't exceed the amount lent.
- Takes `command` jobs: builds the environment by the job contract (the same `uv.lock` is built only once), downloads the inputs and checks their hashes, runs in a subfolder of its own per job, collects logs and outputs, cleans up.
- Caches on the machine: model files, downloaded inputs, and outputs the pool keeps for the next job are all in the host agent's folder, stored by hash.

### Telling the front these units belong to the same machine

When each worker process connects to the front, it also brings a **machine name** (`machine` in the greeting, see [wire.md](wire.md)). A unit's name is "machine.unit" (for example `pc.card`); names may only use letters,
digits, dots, hyphens and underscores, so it is a dot, not a slash. When the front receives it, it prints `CAME pc.card (machine pc)`.

**Units on the same machine hand off directly.** Worker processes "connect outward"; with only that path, a handoff between two units goes through the front's meeting point (on the PC, `pc.card` handing to
`pc.cpu` goes PC → mini → PC). So when the host agent starts two or more worker processes (the `direct` setting, on by default), it picks a local port for each unit:

- Besides connecting outward, each worker process also listens on that port, to the local machine only (`serve --local-port`; it also needs the secret, and what it can do is just as limited).
- Each worker process is told the ports of the other units on the same machine (`--peer pc.cpu=127.0.0.1:<port>`), and hands off to them by connecting directly, not through the meeting point.
- The greeting carries `direct`: the units it hands off to directly (see [wire.md](wire.md)). When both sides list each other in `direct`, the front counts handoffs between this pair at the local cost
  (`front.LOCAL`: 0.2 ms round trip, 10 Gb/s, which is **given**, not measured); the rest are counted as before, as "each side's round trip to the front, added together".
- The ports don't change while the host agent is alive, so a restarted worker process is still where the others think it is. Between picking a port and the worker process starting, another program may take that port first: that worker process
  then fails to start, and is restarted by the "Managing" rules, with the reason stated.

Run for real on the PC (2026-11-29):

- **1.5B, forced to split** (card lends 1.4 GiB, processor lends 3.0 GiB): with the PC idle, each way ran twice; all four times the front placed "processor 12 layers, card 16 layers", and the text written was the same.
  Seconds for 64 tokens (including reading the prompt): direct handoff 3.03, 2.65, 2.60, 2.36 and 3.07, 2.67, 2.61, 2.74; through the meeting point 3.53, 3.23, 3.04, 2.90 and 3.09, 2.93,
  2.68, 2.50. **No difference could be measured**: through the meeting point each token makes an extra trip PC → mini → PC, which on the wired network is a few tenths of a millisecond; over 64 tokens that adds up to less than the variation between runs.
  Direct handoff is useful when the front is far from the worker processes (for example the front is elsewhere, across a home network), which was not measured here.
- An earlier run, while the maintainer was using the PC, placed the two ways differently (2.2 seconds against 6.1 seconds); that record is not used.
- **14B** (card lends 10 GiB, processor lends 12 GiB, direct handoff): with the PC idle it placed "processor 18 layers, card 30 layers", 64 tokens in 17.0 and 15.9 seconds (about 250 ms per token, in line with the 240–300 of the earlier
  manual split). An even earlier run with the same settings disconnected on the first request (the front reading the processor's part exceeded the transport layer's 30-second limit `DEFAULT_TIMEOUT`); the PC may have been in use then,
  or it may have been the first load; the cause was not determined.

Not done yet: the unit contract's "slowing each other down" (the processor one's threads fighting the graphics card one for cores) is filled in per machine and has not been measured.

### Starting the front

On the machine designated as coordinator, the host agent also starts the front and connects its own worker processes to it. Which machine is the front is written in the settings; moving the front to another machine means changing the settings and
restarting the host agents of those two machines.

The front it starts writes a line for each request asked of the pool into `requests/` beside the settings, one file a day,
kept 92 days. A line holds the time, the model, which way the request came in, whether it was a batch request, how it ended,
how long it waited for its first text and took in all, and how many tokens were read, taken from a kept beginning and written. Nothing of what was asked or answered is written, and nothing of who asked beyond
the way in:

| Way in | What it is |
|---|---|
| `openai`, `anthropic`, `responses`, `ollama` | A caller of that API (its own program, or a tool such as Claude Code or Codex) |
| `asks` | The host's asks: its chat page, the MCP server and the agents on this machine |
| `batch` | A batch run |
| `check` | The check of a tool's setup (`fjotur connect`) |

A request turned away is written too, with why in a word: `busy` (every seat taken longer than it may wait), `unserved` (no
device can take it), `outside` (no device it may go to can), `too_long`, `refused` (asked for what is not served), `invalid`
or `key` (a wrong key). These are the requests the pool did not meet.

## Staying on

Keeping the host agent running (starting at boot, restarting after a crash) is the operating system's job, and each operating system does it differently, so **this too is one common interface, with one implementation per manager**:

| Where | Who keeps it running |
| --- | --- |
| The maintainer's mini | brunna (`services:` and `keepalive: true` in its registry entry, running Fjotur's host) |
| The maintainer's PC | Windows Task Scheduler |
| The maintainer's MacBook | launchd (the user's own LaunchAgent, with label `fjotur.host`) |
| A new user | `fjotur install`, which picks the implementation by operating system |

A machine can be given to only one manager; when brunna already manages it, `fjotur install` sees that and refuses, so the two never fight over starting it. On macOS it sees it like this: the launchd jobs brunna writes are named `local.<project>.<service>`, ours is named `fjotur.host`, so the two plists never overwrite each other; before installing, it looks for a host agent already running on this machine (`fjotur.host run`), and refuses if there is one. The host agent itself doesn't know who started it.

## Joining and settings

What it looks like for a new user:

1. Install Fjotur.
2. `fjotur join <invite>`: the invite holds the front's address and the secret for joining.
3. The host agent takes stock and lists "found these, plan to lend these, these can't be used and why"; the owner confirms or changes it.
4. `join` also keeps the host running, so there is nothing more to install: from then on it comes online at boot, and once the front has measured it, work can be placed on it.

The settings file is kept in each operating system's usual settings folder. It holds: where the front is, what this machine is called, which units it lends and their limits, owned or borrowed, whether it may run `command`,
and whether this machine starts the front. **The secret is not written into the settings file**: as today it comes from an environment variable, or the settings file holds only the path of the secret file (file permissions 600).

Commands for the owner: `fjotur status` (inventory, units, what is being done), `fjotur pause` / `resume`
(step aside entirely for now), `fjotur lend` (show what is lent; the amount is changed on the page, `fjotur open`, or in the settings file).

**Who can read it on that machine:** on macOS and Linux the host closes the settings folder Fjotur made to every other account of the machine, at each start, also one from before; on Windows a user's folder is closed to the others already. Where the settings are kept in a folder of your own (`--settings`, `FJOTUR_SETTINGS`), that folder stays as you have it: what is Fjotur's in it is closed by name, its folders (`secrets`, `asks`, `jobs`, `programs`, `requests`; command jobs kept in another folder the settings name are closed there) and its files (the settings, the log, `status.json`, `pool.json` and the like). Where other accounts can come into that folder, `fjotur status` and the log say so. A folder that is a link, or another account's, is left as it is, and the log says so.

## How to use it (what step two delivered)

The settings file (TOML, kept on that machine, not under version control; it holds no secrets):

```toml
machine = "pc"                      # this machine's name; unit names look like "pc.card"
join = "127.0.0.1:47311"            # the front's meeting point
weights = ["Qwen/Qwen2.5-1.5B-Instruct"]   # models the units may load (a unit can also list its own)
whole_models = "../whole-models"    # folder of the whole-number engine's model files
# context = 8192                    # the most positions one request may take (prompt plus answer); the front and every unit on this machine use this number, and every machine in the pool must write the same one

[[unit]]
name = "card"
engine = "whole"
device = "cuda"
memory_gib = 10

[[unit]]
name = "cpu"
engine = "whole"
threads = "8,16"
memory_gib = 16
# one_token_a_pass = true          # only for measuring a unit that holds the whole model: one token per pass, slower, the same text. Leave it out otherwise: a unit that holds part of a model writes that way already
# hours = "08:00-24:00"            # lent only in these hours, by this machine's clock; may run past midnight ("22:00-07:00"); left out: all day
```

- `python -m fjotur.host plan --settings host.toml [--build]`: takes stock of this machine and prints how each unit would start `serve`, plus the units that can't start and why
  (that engine can't be used on this machine, the memory adds up to more than the whole machine, more than the card's capacity, the name breaks the rules, no model folder given for the whole-number engine). When the settings list no units, it **proposes** a few from the inventory
  (what is free on the card, minus 1 GiB; the processor lends a quarter of the machine's memory; MLX on Apple silicon when there is no whole-number engine), but only prints them and doesn't run them: how much to lend is the owner's call.
- `FJOTUR_SECRET=… python -m fjotur.host run --settings host.toml`: starts the worker processes by the plan and reprints their output with the unit name in front; when a worker process ends, it
  waits a little and restarts it (1, 2, 4… seconds, at most 60 seconds), and when one ends more than five times in ten minutes it gives up and says why; when the host agent's standard input closes, it first closes each worker process's input and waits for them to stop,
  and ends only those that won't stop.
- Taking stock is done in a short-lived child process (asking about the card opens the card).
- `context` (since 2026-12-04): the host gives the same number to the front (`--context`) and to every unit on this machine (`serve --context`). The front uses it to plan the memory of each seat and to
  refuse longer prompts; the whole-number engine uses it to decide how long each job's memory is. When the two differ, a larger front makes long prompts fail halfway through reading on the unit, and a larger unit makes
  each job take more memory than placement counted. So it is written only once, and may not also be written into `[front]`'s `args` (the host refuses such settings). When it isn't written, nothing is given, and both sides use
  their own default of 2048. Units of other machines in the pool are started by those machines' own settings, so every machine must write the same number.
  Since 2026-12-04 the front writes this number into every row of the layout (`room`), and the whole-number engine opens each job's memory by it; when a model file's position table is shorter than that, every job for that model is
  refused (the message is "a job on its lane may fill N positions, and this model's file has M"), never silently taking the smaller one. In this version's catalog, Qwen2.5-14B and 32B are served at
  2,048 positions and the other models at 8,192. To raise `context` above what a model file has, the position tables of the model files the pool will use must first be made longer
  (`reference/integer_spec.py` can swap them directly, with no need to export again). The front also checks this before laying out: each unit reports how many positions it can read its model to on its own core (the same file can give different numbers on different cores), and a unit whose number is short of `context` is left out of that model, with the reason in the front's log. A model may also have a context of its own (`--context-of MODEL=TOKENS` in `[front] args`, which the page's `PUT /api/context` writes): the front lays that model out for it and is told a new one while running, with no restart; the units need no change, since the front's layout tells them each row's `room`.
- `hours` on a unit (since 2026-12-16): the unit is lent only in that daily window, by this machine's own clock, written `HH:MM-HH:MM` (`24:00` is midnight at its end; a window may run past midnight, such as `"22:00-07:00"` for nights only). The host's report says for each such unit `hours`, `open`, `closes_at` and `opens_at` (seconds since the epoch). Ten minutes before it closes, the front takes no new request longer than the pool's other devices would hold, and refuses it at once, saying how long a request may be and from when more is served again. At the close it waits for the requests that may still need more, then lays the model out without the unit, and the host holds the unit once it no longer answers, or 20 minutes after the close at the latest. Outside its hours the unit's memory share is not set aside, so command jobs may use it, and a job that fits only then waits for those hours rather than being refused. When its hours begin, it waits until there has been room for its share for two minutes (a job running then is not stopped for it, and no new job takes that room meanwhile), then comes back, and the front lays the model out for the context asked again.
- What the owner lends stays as the owner set it (since 2026-12-25). An amount Fjotur works out itself (when a pool is made or a machine joins one) is written with the same number beside it, `memory_gib_worked_out`; while the two are equal, `fjotur pool create --model <model>` works it out again for the other model, never to less than that model takes however little is free just then, and says the new amount. A `memory_gib` that differs from it, or has none beside it (settings written by an earlier version, or by hand), is the owner's, and is neither raised nor lowered. Where the model needs more than that, the command says how much and how much is lent, and asks; without a yes, or with `--yes` given beforehand, it changes nothing and names the command that does: `--lend-gib <GiB>`. Changing the model on the page never changes what is lent.
- What `[yield]` says of memory (`keep_free_gib`, `lend_at_most_gib` and `short_of_memory`) takes effect within seconds when the file is edited while the host runs, with no restart (since 2026-12-25); what each means is in [web-api.md](web-api.md). The host's log says `SETTINGS taken` with what holds now. A mistake, such as `nan`, `inf`, a negative amount, or `yield` written as a number and not as a section, changes nothing: the log says `SETTINGS not taken` and what is wrong, and what held before holds.
- A model is served for the context asked where the devices here hold it, and otherwise for the longest of 8,192, 16,384, 32,768, 65,536 and 131,072 below it that they do (since 2026-12-16), until they hold it again: a machine that goes away no longer leaves the model unserved when the rest could serve a shorter one.

## Remembering conversations

While the pool still remembers a conversation, its next turn reads only what is new; otherwise every turn reads the whole
conversation again. The pool remembers up to four, as many as fit in memory beside the model, and that can be none: on
our own pool, with a 32K context and set to four requests at once, none fit. To see how many yours remembers, look at the Models
page, which says "Keeps 2 chats", for example, beside the context length, and "Rereads chats" where it is none, or at
`kept` in `pool.json`, beside the settings file on the machine that runs the pool: 0 means every turn is read whole.

How many requests a pool answers at once is, unless you set it, what the device that holds the whole model was measured
to gain from. Since 1.12, where so many would leave no room for a conversation, the pool answers fewer at once: the most
beside which it can remember one. Requests sent at the same moment then take longer until all are answered. Where even
one at a time leaves no room, as can be with the amount a new pool lends by itself, nothing is given up and none is
remembered. To have a number of your own, choose it on the Models page (1 to 4), or, for more than 4, add
`"--seats-of", "MODEL=8"` with the model's name to `args` as below; the pool then keeps to it, whether or not a
conversation fits.

Since 1.12, a pool that answers one request at a time leaves room to remember one conversation. Where it must, it moves
a few of the model's layers off the graphics card to another device for that, as long as it reckons writing at most 10%
slower and a first reading at most 15% slower. This mostly slows pools whose graphics card cannot hold the whole model,
so that a processor or another computer computes part of it. On a Mac mini with an RTX 4070 Ti, after a while of steady
work, 1.12 measured about 8–12% slower than 1.11.3 at a first reading of about 1,000 to 31,000 tokens (54 s instead of
50 s for about 8,700), and by how the model is divided it may be up to 14%; we measured no slower writing. After the
reading of about 8,700 tokens, the first token of the next turn came after 0.6 s instead of 49 s (measured 2026-12-30;
at about 8,700 and 31,000 tokens, only one comparison each was not disturbed by another program).

If you mostly send many documents that have nothing to do with each other, and ask nothing further about them, you can
have the pool remember none; and you can have it always remember one. In the settings file (`host.toml`) of the machine
that runs the pool, add `"--keep", "0"` for none, or `"--keep", "1"` for one, to the list `args` under `[front]`; where
there is no such list, add the line `args = ["--keep", "0"]` there. Then start Fjotur on that machine again: restart the
computer and log in, or run `fjotur uninstall` and then `fjotur install` (never with `--purge`, which deletes the
settings and the models too).

A number above 0 is then kept to: where the model no longer fits beside it, the context gets shorter (from 1.10.1;
1.10.0 may stop serving the model), and where not even 8K fits, the model is not served until you lower the number or
lend more memory.

`host.toml` is in `~/Library/Application Support/fjotur` on a Mac (Finder hides `Library`: choose Go > Go to Folder and
paste that), in `%APPDATA%\fjotur` on Windows, and in `~/.config/fjotur` on Linux (in `$XDG_CONFIG_HOME/fjotur` where
that is set).

Measured on 2026-12-28 with version 1.11.1, installed and started by the system: the whole pool on one PC, its
RTX 4070 Ti lending 11 GiB, and a 64K context set. Each number is the middle one of three starts:

| The PC's processor lends | `--keep` | Context served | Second turn: read again, and first token | Writes |
| --- | --- | --- | --- | --- |
| 16 GiB | not set: remembers none | 64K | all 3,018 tokens; 28.2 s | 12.1 tokens/s |
| 16 GiB | 1 | 32K | 23 of 3,018; 1.1 s | 13.0 tokens/s |
| 24 GiB | 2 | 64K | 23 of 8,018; 1.3 s (the first turn, read whole, took 90.5 s) | 12.0 tokens/s |

Left to itself, with 1.11.1, that PC lending 16 GiB remembered none at any context from 8K to 128K, and neither did a
Mac mini lending 18 GiB together with the card (64K was served; the others are what the pool reckons).

## Staying on on the mini (brunna)

- The resident program runs from a separate copy (`~/services/fjotur/`), not from the development folder; `bin/deploy.sh` fast-forwards it to main on GitHub,
  runs `uv sync`, runs the host agent's tests, restarts the service and waits for the front to answer. So code to be deployed is merged and pushed first. The locations on the machine are written in the development folder's `deploy.env` (not under version control).
- That copy's folder holds the host agent's settings file (`host.toml`) and `secrets/` (two files, permissions 600: the secret shared between devices, and the key for the HTTP entry point), neither under version control.
- brunna's registry entry: `runtime: {deploy: bin/deploy.sh}`; one `services:` entry runs `.venv/bin/python -m fjotur.host run --forever --settings host.toml`,
  `keepalive: true`, with logs written in that copy's folder; two `secrets:` entries. Standard input is `/dev/null`; when stopped it receives SIGTERM, and is forced to end after 20 seconds.
- Since 2026-11-29 it really runs resident on the mini (started by brunna's launchd job; it starts only the front, serves 1.5B, `--anyone`, and doesn't lend the mini's compute). After the first registration the platform took about 30 minutes
  to load it; after that, a new version is deployed by running `bin/deploy.sh` (the first switch, to the version of 2026-11-30, restarted it and the front answered within the health check). The front's defaults: a slow helper opens a copy only when the queue is long enough
  (`--copy-patience 2`), and a batch request that has queued long enough may be given whole to a helper (`--give-batch 1.5`); to turn them off, add `--copy-patience 0` and `--give-batch 0` to the settings' `args`.
  How many requests the main line (and a helper that opens seats by its curve) writes at once is read from the curve the front measures when the device joins: `--token-budget-ms 50` (the default) takes the
  largest number of requests at which each spends at most 50 ms per token, which is the common practice of inference services (settled 2026-12-02). Setting it to 0 goes back to the old rule: each request keeps 65% of its solo speed.
  The old rule always read 1 request on the PC's card, because the card writing one request alone uses its own kernel (9.5 ms), and with two or more each takes over 18 ms; with the 50 ms budget it is 64 requests
  (36 ms), then limited by memory in practice.
  Chat first (2026-12-02): waiting chats are queued ahead of batches; when the main line's seats are all full and a chat is waiting, the batch request that started last steps aside once it finishes the token at hand,
  goes back to the queue with the tokens written so far, and continues later (the whole-number engine is bit-for-bit identical, so the content doesn't change; it keeps no memory, so it reads the prompt and the written tokens again). This is vLLM's priority
  scheduling and Valve's approach; stepping aside is turned on only when the front will continue work (`--carry-wait` greater than 0, default 60 seconds).
  When the front is given `--helper-seats-by-curve` (off by default, see below), a helper that has measured its own "how many requests at once" curve takes as many requests at once as its own curve reads, by the same standard as the main line (by default at most 50 ms per token each), and when memory can't hold them, takes
  the smaller measured number; with no curve, one request at a time. The "how many times slower" that the handoff rule compares is the per-request speed when both sides are full. Simulation (`fjotur_sim.experiments hedging_give_seats`,
  helper by the curve of the PC's processor, main line by the mini's curve): with the helper opening 4 to 8 requests, the mean times of both batch and interactive work are shorter than with one, and interactive work at any load never finishes later than the main line
  alone would; late batch work is at most about 1%. Batch requests must carry `"kind": "batch"`; MCP's `start_job` and `ask_model`'s ask can also give `kind`.
  Why it is off by default (2026-12-02, on the pool): when the PC's processor as helper took 16 batch requests at once, the card and processor units on that same machine were both too slow to answer the meeting point's
  presence check (2 seconds each, asked twice), and both were taken as gone at the same time; when the work taken from them got a new layout, the new main line was a helper still writing the old work, which had too few seats and failed;
  after both came back with the old work, the layout was refused, and the pool did not recover on its own. All three were fixed later (the meeting point counts a device that sent data in the last 10 seconds as present;
  when a device says "no free seat", the continued work waits and retries as it does when waiting for room; when a device comes back, it first lets go of the work in this model no one claims, and when the layout can't be built, it retries every 15 seconds),
  but at the time the mini was also fully busy with other measurements, and the cause was not reproduced in isolation; it stays off by default until it has been measured on the real machines in a quiet period.
- **How other machines reach it** (decided 2026-11-30): through the tailnet. brunna uses `tailscale serve` to open only the meeting point (TCP 47311) to the tailnet; it opens no port to the home LAN
  and doesn't use Funnel; the PC must first install Tailscale and join. Measured (mini to MacBook, Wi-Fi, direct tailnet connection): each trip takes about 0.5–0.9 ms more than a direct LAN connection, far less than Wi-Fi's own
  jitter; bandwidth and the wired PC were not measured. At the time the secret stayed one shared key; since the joining flow was built (step seven), each machine has a credential of its own, issued by the driver.
  **Measured working on 2026-11-30**: brunna set it up (`tailscale serve --tcp 47311`, plain TCP forwarding, to the tailnet only); after the PC joined the tailnet, the PC's host agent connected directly to the mini on the tailnet, without an ssh tunnel, and joined the resident front; both units came (machine pc), answered, and shut down cleanly. The PC's host agent itself was not resident yet (that was done later the same day, in step seven).
- **The long-term shape** (going from personal to crowds): almost every device is behind a router and can only connect outward, so the meeting point has to become something everyone can reach, and the front connects out to it as well (the meeting point split out of the front,
  like BitTorrent's tracker); the meeting point only introduces and relays, with end-to-end encryption; connect directly where possible, relay only where not; identity goes from a shared secret, to invites signed by the owner, to public keys plus reputation for crowds;
  connections go over 443 or WebSocket (mobile networks, browsers). The tailnet is a ready-made version of this shape, suited to individuals and small teams; crowds can't be asked to have strangers join someone's tailnet, so then the connection layer
  is replaced by our own meeting point (connections made a common interface, one implementation per way of connecting). A meeting point everyone can reach is also the hosted coordinator in the monetization plan.

## Relation to brunna

- On the mini, brunna keeps the host agent running; the mini's host agent starts the front.
- The tools for other projects (submitting work, checking progress) talk only to the front and have nothing to do with the host agent ([job-contract.md](job-contract.md)).
- Neither the host agent nor the front knows brunna exists; brunna is only one implementation of "staying on".

## How to build it step by step

Each step is usable once done, and the old manual start keeps working throughout:

1. **Taking stock**: first the macOS and Windows implementations, printing what matches what is filled in by hand today. **Done 2026-11-29**: `python -m fjotur.host.inventory [--build]` (`src/fjotur/host/inventory.py`); what it prints on the mini and the PC matches; on the PC the whole-number engine's processor entry reported "the compiler won't say" at the time, which was a bug in `here.py` on Windows (fixed since: the compiler is now asked with a real source file).
2. **The host agent starts worker processes**: starts today's `serve` from the inventory and the settings (without changing `serve`), restarting on crash; on the PC one host agent replaces the two manual `serve`. **Done 2026-11-29**: `python -m fjotur.host plan|run --settings <file>` (`host/plan.py`, `host/supervise.py`); on the PC one host agent started `pc.card` and `pc.cpu`, the front took both and answered; after `pc.cpu` was killed it restarted within 1 second and the front placed again; when the host agent's input was closed, both worker processes stopped and no process was left on the PC.
3. **The machine name**: worker processes bring it, and the front and placement use it. **The first half done 2026-11-29**: the name goes from the host agent through `serve --machine` and the greeting's `machine` to the meeting point (`MeetingPoint.machine_of`), and the front prints it; run for real on the PC. **The second half is done too**: units on the same machine hand off directly on the local machine, and the front counts such a pair at the local cost (see "Telling the front these units belong to the same machine"); slowing each other down has not been measured yet.
4. **Starting the front**: the mini's host agent starts the front; brunna's `services:` is changed to run the host agent. **Done 2026-11-29** (the maintainer decided to make the front resident, overturning 11-26's "not resident for now"): the settings file can have `[front]`, and the host agent then starts the front first and this machine's units connect to it; a front with no units is fine too; secrets are read from file paths written in the settings file (`secret_file`, `key_file`); `--forever` doesn't watch standard input and stops only on SIGTERM / SIGINT (wrapping up within 12 seconds); `bin/deploy.sh` deploys to the resident copy. On the mini it was stopped with SIGTERM: the front stopped with it, and no process was left on the PC.
5. **Stepping aside**: in borrowed mode, see that the owner is using the machine, and have the work step aside. **Done 2026-11-30**: the settings' `[yield]` lists the units that step aside, and the keyboard and mouse hold them where `input = true` is written, or, where `input` is not written, where `units`, `active_seconds` or `away_minutes` is, which matter only to them; otherwise not, as on a machine just set up, and what the page or making a pool writes in `[yield]` writes `input` out as it is (since 2026-12-20; before, any `[yield]` without `input` counted as `true`, so changing only the memory kept or full screen from the page started holding for every touch of the mouse); when the owner has touched the keyboard or mouse in the last 60 seconds they are stopped (giving back the card's memory; the front sees them leave and places on other machines instead), and they start again only after the owner has been away for `away_minutes` (default 10 minutes); when there is a `pause` file they always stop (`host pause` / `host resume`), and what stops is everything this machine lends, not only what `[yield]` lists: when the owner presses pause, it is to take the machine back, so program units and command jobs stop too (since 2026-12-03; before that, pause stopped only what `[yield]` listed, and while the PC was paused pc.programs was still on the list). Stepping aside the host sees by itself (keyboard and mouse, full screen, on battery) stops only what `[yield]` lists, or everything lent where the keyboard and mouse are not watched, as on a machine just set up, since no list is in force there. On the pool's driver, the keyboard and mouse stop nothing while there is a model that no other machine in the pool could serve. Asking "how long since the last input" has one implementation per platform: GetLastInputInfo on Windows, HID idle time on macOS. It really happened on the PC: the maintainer moved, and both units stopped.

   On Linux it is asked of the owner's desktop over the session D-Bus, through libdbus in the host's own process (about 0.3 ms of processor a second): GNOME's `org.gnome.Mutter.IdleMonitor.GetIdletime`, on Wayland and on X11, else KDE's `org.freedesktop.ScreenSaver.GetSessionIdleTime`, which answers on X11 only (on Wayland KWin says it is not supported there). Whether something fills the screen is read on X11 only, from the window manager's `_NET_ACTIVE_WINDOW` and that window's `_NET_WM_STATE` (through libxcb, which, unlike Xlib, does not end the host when the X server goes away at logout); the display is taken from the user's systemd environment, since the host starts at boot before any login. In a Wayland session neither GNOME nor KDE says to another program what fills the screen, so it cannot be told there; on battery is read from `/sys/class/power_supply`. Whatever cannot be told (a server with no screen, KDE's input on Wayland, another desktop) holds nothing, so such a machine lends always. Checked 2026-12-15 in an Ubuntu 24.04 virtual machine, against the desktops' own programs on virtual displays: GNOME 46 headless on Wayland and on X11, and KDE Plasma 5.27 on X11 and on Wayland; the idle time went back to 0 when the pointer moved (Mutter's remote desktop interface on Wayland, xdotool on X11), and a window made full screen was said under both window managers, and no longer once it was not. Not yet on a physical Linux desktop.
6. **`command` jobs**: building the environment, the input cache, job folders, logs and outputs. **First version done 2026-11-30**: on a machine whose settings have `[commands]` (`threads`, `memory_gib`, `callers`, `folder`), the host agent also starts a `python -m fjotur.job work`, which ran one job at a time (now it runs as many at once as the threads and memory lent have room for); submitting, status, records and cancelling are `python -m fjotur.job submit|status|result|cancel` (other projects go through `brunna service run fjotur -- …`). Only on the mini; what is done and what isn't is at the end of [job-contract.md](job-contract.md).
7. **`install-service` and `join`**: three implementations, launchd, Windows Task Scheduler and systemd, plus invites. **The Windows one done 2026-11-30**: `host install-service --settings <file>` hands "this Python, this code, `run --forever`" to Task Scheduler (starts when the owner logs in, as the owner, without administrator rights, never two copies at once; another trigger fires every 5 minutes from installation, so after the host agent is ended it comes back within 5 minutes at most; Task Scheduler's own "restart on failure" only covers failures to start). The resident program on the Windows PC is kept in a separate folder (apart from the development one), and the settings file is only on the Windows PC. **launchd done the same day**: on macOS `install-service` writes `~/Library/LaunchAgents/fjotur.host.plist` (starts at login, starts again when it ends, at most once every 30 seconds) and hands it to launchd with `launchctl bootstrap gui/<uid>`, without administrator rights; `uninstall-service` first does bootout, then deletes the plist. It runs as an ordinary job (`ProcessType` is `Standard`): launchd's background jobs run only on the efficiency cores, at the lowest priority, and on the MacBook (M1 Pro) the same matrix multiplication took 0.19 seconds against 3.28 seconds, 17 times slower; the owner comes first by stepping aside, not by priority. Measured on the MacBook: it ran once installed, and since the maintainer was using it, it stepped aside from the start (`HOLDING <machine>.cpu: the owner is using this machine (input 15 s ago)`); when the host agent was force-ended, launchd started it again at once; ten minutes after the maintainer left, the MacBook's processor unit joined the resident front on the driver, as the Windows PC's card's helper, and the pool answered. Sending the model file over Wi-Fi broke five times, and only finished after switching to rsync, which can resume. `join` was done afterwards (see [app.md](app.md)).

   **systemd written 2026-12-15**: on Linux `install-service` writes `~/.config/systemd/user/fjotur-host.service` (started again 30 seconds after it ends, never given up on), runs `systemctl --user daemon-reload` and `enable --now`, and asks for `loginctl enable-linger <user>`: without lingering a user's services stop at logout and don't start at boot, which a server nobody logs in to needs. Lingering is asked for first, since it also starts the user's own manager where no login did (a shell reached by `su`, GitHub's machines); `systemctl --user` is pointed at `/run/user/<uid>` where no login set `XDG_RUNTIME_DIR`. Where the system refuses lingering without an administrator and the user's manager runs (an SSH login), the host is installed anyway and the warning says the line an administrator runs (`sudo loginctl enable-linger <user>`); where no manager runs either, nothing is installed and the same line is said. `uninstall-service` disables and removes the unit and leaves lingering as it was. Taking stock on Linux reads `/proc/cpuinfo` and `/proc/meminfo`, counts only the logical processors this process may run on (`sched_getaffinity`: a container's or `taskset`'s) and no more memory and processors' time than its container or service may have (`limits.py`, 2026-12-22; on a machine of several NUMA nodes each unit's threads are still its node's, not bounded by `--cpus`), cards by `nvidia-smi`, and NUMA nodes from `/sys/devices/system/node`, a unit kept on its node by its affinity. A server with no screen lends always: its owner's input and screen cannot be told there (item 5), so only the pause file holds its units. Checked on an AWS g4dn.xlarge (Tesla T4, 4 vCPU, Ubuntu 24.04) on 2026-12-15: it took stock right (2 cores, 4 logical processors, one node, the T4), joined a pool a Windows machine drove, lent its card and its processor and took 24 of the model's layers; as a service it lingered without sudo, came back 30 seconds after it was killed and 10 seconds after a reboot with nobody logged in, and uninstalled clean. There PyTorch for CUDA 13 keeps cublasLt in `nvidia/cu13/lib`, which the card's byte products now look in too.

## Not settled yet

- **Which machine is the front**: for now it is fixed in the settings; whether to let several host agents pick one among themselves waits until it is really needed.
- **Phones**: phones won't install the Python host agent (it will be an app or a browser), so the inventory and joining flow must be defined on the wire format, not tied to the Python program.
