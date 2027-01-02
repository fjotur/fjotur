[中文](app.zh-TW.md)

# The Fjotur app: what users see, and how it is divided inside

Last updated: 2026-11-30. Status: [proposed], written along the direction the maintainer set on 2026-11-30 ("Fjotur is one app, all the details are
wrapped inside it, and users deal only with this app's interface"; "once installed, Fjotur arranges the underlying mechanisms to stay running by itself";
"a machine that already installed Fjotur on its own and later installs brunna: when this is detected, strongly recommend handing it to brunna";
"if the driver stays away, the whole pool can't be used" is not acceptable). The first draft was reviewed separately by models from three different
families and revised once after the review (each issue and its check is at the end). No wording is settled yet.

This document answers: **after a user installs Fjotur, which commands and screens they see, and who sees what; which parts the app has inside and how they
talk; how a platform like brunna plugs in.** How the computation itself is cut (operators, operands, slots) is in [structure.md](structure.md); the inside
of the host agent is in [host.md](host.md).

## Principle

**Fjotur is one app. Users install it and use only its interface; staying running, connections, where things run, which engine is used and where the
models come from are all wrapped inside it.** What the operating system uses to keep it running (launchd, Task Scheduler, systemd), how machines connect
to each other (a tailnet, later our own meeting point) and where commands run (natively, inside WSL) are all chosen by the app itself.

What can't be wrapped is said honestly: for example, until we have our own public meeting point, machines must be able to reach each other (the same
tailnet or the same LAN), and `fjotur pool create` checks this and says what is missing.

## What it looks like on one machine

Every machine installs the same app, and only one process stays running: the **host** (now called the host agent, `host`). Following its settings, it
starts the other processes this machine needs, watches them, restarts them when they crash, steps aside while the owner is using the machine, and
**holds this machine's total budget**: how much this machine lends, and who is using how much right now (see "Resources").

```
Any machine
  Fjotur host (stays running; holds the total budget this machine lends)
   ├─ Compute units    what this machine lends: LLM units (processor, graphics card), program units (other people's programs)
   └─ (if this machine is the driver)
       ├─ Meeting point    registration and introductions for compute units and coordination services
       ├─ Front            coordination of LLM inference: placement, dispatch, execution coordination; HTTP entry point
       └─ Job service      coordination of command jobs: intake, queueing, handing to program units
```

Three things are kept apart:

- **The pool**: a group of machines with its own identity (one pool key).
- **The pool's owner**: the person who creates the pool, sends invites and removes machines. The authority is tied to the pool key.
- **The driver**: the machine that runs the meeting point, the front and the job service. It is **a place of deployment**, not an authority. Which
  machines may be the driver, and in what order, is decided by the pool's owner; when to switch is automatic (see the next section).

### When the driver is away

> **2026-12-01: this section is replaced by [standby.md](standby.md) (second version)**: credentials became a key pair per machine, being reached became a general interface, and no driver lease is needed. What follows is kept as a record.

This project starts from "one more machine makes it a bit faster, one machine leaving breaks nothing": whichever machine leaves, the pool is still there,
and the driver is no exception. The driver does three things, and they differ in how hard they are to move:

| On the driver | What state it keeps | Moving to another machine |
| --- | --- | --- |
| Meeting point | Only who is connected now | Easy: start it on another machine, everyone reconnects there |
| Front | Almost none; when it starts it measures the devices again and places the models again | Easy |
| Job service | Queued jobs, records, outputs | Hard: this data has to go along, or wait for the original driver to come back |

So (after this section was written it was reviewed separately once more and revised after that review; see "Review of the standby driver section" at
the end):

1. **The pool's owner lists several standby drivers, in order** (for example mini first, PC second), signed with the pool key: the list has a version and
   expires, and it holds **each standby's credential**, not address strings (a connection accepts only that credential; addresses are learned and synced
   as each machine normally connects, and both the tailnet name and the LAN address are kept).
2. **Automatic takeover needs a majority to agree, not just "I can't reach it".** A standby whose own network is down also "can't reach the driver"; so
   the next one on the list takes over only when **a majority of the machines in the pool** (itself included) have been unable to reach the driver for a
   while, and each has signed that report. The other way round, the driver goes on dispatching only while it keeps hearing a majority of the machines (a
   lease); when it can't hear a majority, it stops taking and dispatching work, without waiting for someone to replace it. So if mini is fine and only
   the PC's tailnet is down, the MacBook can still reach mini, and nothing switches; a two-machine pool has no majority, so there is no automatic switch,
   only a manual one.
3. **Term**: a takeover carries a new number signed by the majority. Dispatching, cancelling and handing back results all carry the term and the driver's
   identity, and the receiving side rejects an old term. When the original driver comes back, it first acts as an ordinary machine and asks everyone for
   the current term; it doesn't resume dispatching from the old number on its own disk. A standby that is often powered off does the same when it wakes:
   it asks for the latest first.
4. **The list and revocations must be current before taking over**: before taking over, a machine confirms it has the latest version of the list and of
   the revocation list (machines that were removed, HTTP keys that were replaced); if it can't get the latest, it doesn't take over.
5. **When the driver is known to come back, don't rely on a timeout**: before a deployment, `fjotur upgrade` or a reboot, the driver first tells everyone
   "brief restart", and everyone waits for it without switching; when the driver shuts down normally or the owner runs `fjotur pool move`, it first stops
   taking work, waits for what is in flight to finish, and hands over directly to the next machine, so nobody waits in vain.
6. **What callers see during a takeover**:
   - An LLM stream in progress is cut off and reports an error; text rewritten by the new machine is not appended to the old text. Once the standby is
     ready, new requests work as usual.
   - Every machine runs a local entry point that listens only on 127.0.0.1 and forwards to the current driver (or to the single-machine mode below);
     `fjotur endpoint` gives this one by default, so callers don't have to follow the address around.
   - The job service doesn't move in the first version: the job service on a standby only "guards the door". It refuses new jobs (saying the original
     driver is offline, please try later), and when asked about an old job it answers "kept on the original driver, please don't resubmit". It doesn't
     start an empty job service that makes people think their jobs are lost and resubmit them. Later the driver copies the queue to the **next** standby
     in order (and this can be turned off; that machine can then see the job contents, which is the same risk as "the machine's owner can see it", and
     this is written down), so that the standby can take over along with the jobs.
7. **Back to the first in order**: once the first in order (mini) has been back and stable for a while, the driver is moved back to it the same way as
   `fjotur pool move` (stop taking work, wait for what is in flight, hand over), so the driver doesn't stay on the PC, which is powered off at night.
8. **A stand-in driver**: while the PC stands in, the host asks the operating system not to let it sleep, and `fjotur status` says plainly "currently the
   stand-in driver; shutting down will interrupt the pool"; when the owner is using it heavily and another standby on the list is online, it hands over
   on its own.
9. **Falling back to a single machine does the minimum**: a machine that can't reach any driver opens, only for its own owner, an LLM entry point that
   listens only on 127.0.0.1, marked "offline mode"; it doesn't start the job service, doesn't take other people's programs, and doesn't use the pool
   key. When the machine has no network at all, it enters this mode right away; when it has a network but can't reach the driver, it first keeps the
   current models and reconnects for a few tens of seconds (moving to another room at home and reconnecting to Wi-Fi shouldn't make it unload and reload),
   and enters early only if the owner actually sends a request in that time.

No leaderless consensus (such as Raft): for a pool of a few machines at home, the "lease agreed by a majority" above is enough, and the remaining case
(the network splitting into two exactly equal halves) stays in single-machine mode rather than producing two drivers.

### How they talk

| Who | With whom | How | Which path |
| --- | --- | --- | --- |
| Each machine's compute units | Meeting point | Connect outward, using this machine's credential (see "Identity") to say who they are, which role, which version | Over the tailnet or LAN to the driver |
| Front, job service | Meeting point | Also connect outward, using the coordination service's credential; they say "connect me to `pc.card`", and the meeting point joins the two sides | Same machine (on the driver) |
| Two compute units on the same machine | Each other | Connect directly, listening only on 127.0.0.1 (already the case) | Same machine |
| Compute units on two machines | Each other | Relayed through the meeting point (now); later directly when they can | Through the driver |
| Callers | Front, job service | The app's entry points: HTTP (LLM requests, with a key), `fjotur jobs` and MCP (jobs). **Not through the meeting point**; each verifies its callers | See "Entry points" |
| Host | The processes it starts | Parent and child processes: they stop as soon as standard input closes | Same machine |

**The meeting point only does registration and introductions**: it knows who is there, which role, which machine and which version, and connects a side
looking for a name to it. It doesn't compute, doesn't decide and doesn't look at contents. The front and the job service don't know each other. The pool
has only one entry point for compute units (one port), and new kinds of computation, phones and strangers' devices all come in through it later; this is
the first step of "the meeting point split out of the front, like a BT tracker" in host.md's "Long-term shape".

**The cost of relaying must be measured**: handovers between two machines are now all relayed through the meeting point, and large job inputs take this
path too. Relaying must be limited (large files and the round trip of each token don't compete for the same line), and its effect on the latency of each
token measured; the front must know whether a given pair is direct or relayed (it already tracks "who hands over directly to whom").

**Versions**: when compute units and coordination services say hello, they carry the app's version and the version of the connection format; the meeting
point rejects incompatible ones and says why, and both sides' `fjotur status` shows "version too old: this machine X, the pool needs Y, please
`fjotur upgrade`".

**Where things differed from this picture when it was written** (2026-11-30, in the morning; all four have been changed since, in steps 2 and 3): the meeting point is inside the front's process; the job service doesn't connect to the meeting point (it
runs only on mini, so the PC's program units can't connect in yet); names are reported by the compute units themselves, and all machines share one
secret key.

## Users' commands

One command, `fjotur`. The internal entry points (the programs of the compute units, the front and the job service) are also in the app, aren't listed in
the help, and are started by the host.

**The pool's owner** (the first machine):

| Command | What it does |
| --- | --- |
| `fjotur pool create` | Creates the pool: generates the pool key, makes this machine the driver, makes this machine's host stay running; checks whether other machines can reach this one (tailnet, LAN) and says what is missing |
| `fjotur invite` | Generates an invite: where the meeting point is, a one-time join code, an expiry time. It asks whose computer it is for: one of your own can use the pool's API, someone else's can't, and for now is given no part of a model to run (`--role owner` or `--role supplier` says it beforehand) |
| `fjotur pool remove <machine>` | Revokes a machine's credential, so it can't connect in |
| `fjotur pool api [<machine> on\|off]` | Whether another machine's own programs may use the pool's API, as the switch on the driver's API access page; alone, how each machine stands |
| `fjotur pool drivers <machine>…` | (planned, not in the program yet) Sets the list and order of standby drivers |
| `fjotur pool move <machine>` | (planned, not in the program yet) Makes a machine on the list take over as driver right now |

**The machine's owner** (every machine):

| Command | What it does |
| --- | --- |
| `fjotur join` | Joins: first asks for the invite code (pasted in, not put on the command line, so other programs on the same machine can't see it in the process list), saves it next to the settings (readable only by the owner), and the host, when it starts, exchanges it for this machine's own credential, and only after getting it changes the settings (on macOS the host runs inside Fjotur.app, so it asks only once whether Fjotur may find devices on the local network, and the terminal doesn't touch the LAN); `join` waits for the host to say whether the exchange worked, and if it didn't, says why; with `--no-install` there is no host, so `join` exchanges it itself; takes stock of this machine, lists what it plans to lend, and the owner confirms; **also makes the host stay running** (no separate `install` needed). At the end it states the limits clearly, for example "on Windows it comes online only after you log in" |
| `fjotur upgrade` | Upgrades: fetches the manifest of the latest release, verifies the owner's signature, that it is newer than what is installed and that it hasn't expired, checks every file to be installed against the manifest's sha256, installs next to the old one (the old one is kept so it can be rolled back), and moves the running host over. Only an install from the install script can upgrade itself; one installed from a checkout or with uv tool tells you to rerun the install script |
| `fjotur lend` | Shows what this machine lends, and what of it cannot run here and why; it is changed on the page (`fjotur open`) or in the settings |
| `fjotur pause` / `fjotur resume` | Stops lending / resumes (when this machine is the driver, the meeting point and the coordination services keep running; only this machine's compute units take no work) |
| `fjotur status` | This machine's screen (see below) |
| `fjotur logs [unit]` | Recent logs of this machine's host and each process, a file a day (`host.log`, `host-2026-12-26.log`), for 14 days and to 50 MB at most |
| `fjotur leave [--purge]` | Leaves the pool: tells the meeting point to deregister this machine, removes the running service; `--purge` also deletes the credential and the kept state; the settings and the models stay (`fjotur uninstall --purge` takes everything off) |
| `fjotur upgrade` / `fjotur version` | Updates the app and restarts the running host / shows the version |
| `fjotur install --manager <way>` | (planned, not in the program yet) Changes how it is kept running (for example handing it to brunna, see "Staying running"); not normally needed |

**Callers**:

| Command | What it does |
| --- | --- |
| `fjotur endpoint` | Where the LLM HTTP entry point is, which models can be used, where its key is kept (a new key is made on this machine's page) |
| `fjotur connect <tool>` | Makes coding tools (`claude-code`, `opencode`, `codex`) use the pool's models as their own: asks the entry point how long the model's context is, works out how long an answer can be asked for (an eighth of the context, at least 4096, but no more than half the context), and prints what to set. When Claude Code's context is below 8192, it says by itself that the prompt is too long and stops the conversation; then `--check` fails, and the front's `--context` must be raised. When the context is below about 22800 (where Claude Code starts compacting, less than a quarter of the context away), its own compaction would run every turn, so it is turned off (`DISABLE_AUTO_COMPACT=1`), and the answer limit also shrinks to an eighth of the context (at least 1024); when the conversation grows to the context minus the answer limit minus about 3000, it ends, and a new one must be started (`/clear`); `--write` writes into that tool's own settings file (first keeping a copy of the original next to it, merging only its own part, with the file readable only by the owner), `--check` sends one question and one tool call the way that tool sends them; when several models are served, `--model` picks one. When the context is 40960 or less, OpenCode's own prompt (about 11000) doesn't fit, so a separate agent called `fjotur` is written as the default: a short prompt, keeping only the tools that read, edit and run files (about 3400), with the answer limit likewise an eighth (at least 1024); writing again after the context grows removes this agent. OpenCode 1.19.6 ran four turns at 8192, all correct. For Codex a separate profile file `fjotur.config.toml` is written (started with `codex --profile fjotur`, leaving its own config.toml alone), and with a small window it likewise switches to a short prompt and turns off sub-agents and other extra features; Codex 0.177.4 ran four turns at 8192, all correct |
| `fjotur jobs submit|status|result|cancel` | Submits a job, shows its status, gets the result, cancels; the same four actions are also MCP tools |

### Two screens

First made as command output; since then also a web page that opens only on this machine (`fjotur open`, listening only on 127.0.0.1).

- **This machine's screen (`fjotur status`)**: asks this machine's host for its **current** state (it doesn't read the logs); it can be seen even when the
  driver is offline. Contents:
  - Which pool, whether it is the driver, whether it can reach the meeting point (if not, it says "can't reach the driver, last reached X minutes ago");
    whether the version matches;
  - Each compute unit: how much it lends, computing, idle, preparing (downloading or converting a model X%, how much disk is left), stepping aside,
    paused, stalled (with the last error and a suggestion of what to do);
  - Which job is running now (its name and caller), how long it has run, how much it has used;
  - (Not done yet) When it detects that brunna manages this machine and Fjotur hasn't been handed to it yet, it recommends the handover (see "Staying running").
- **The pool's screen (`fjotur pool`)**: asks the meeting point (who is there, whether they can be used), and the job service and the front (queues and
  work in progress) separately; what it can't get is marked "lost contact" or "last known", and old data isn't taken as current. How much detail can be
  seen follows "Who sees what".

Logs are used only for "recent events" and `fjotur logs`, not to piece together the current state: the last line of a log being "owner is using it"
doesn't mean it is still stepping aside now.

## Models

Models (weights, the model files of the whole-number engine) are managed by the app, not moved by hand by users: the pool's owner says which models the
pool serves, and each machine's host downloads them by itself according to the units it lends (from the original source when possible, otherwise from
the driver by hash), resumes downloads, verifies hashes, and keeps them in the app's cache; the status shows progress and disk. `fjotur uninstall --purge`
clears them. (Done since: each host downloads what the pool serves from Hugging Face, and checks it; taking it from the driver is not built.)

## Resources: the host holds this machine's total budget

The front and the job service can each keep their own queue, but **they can't each promise the same resource**: while the front loads a model on the PC,
the job service sends a job that fills the memory; neither side is wrong, but together they exceed what the owner lends. So:

- The total budget this machine lends is in the host's hands; long-lived things (models loaded by LLM units) are deducted when they start, and things
  that come one at a time (program jobs) reserve with the host before they start, and start only when the host agrees.
- The first version follows the current approach: the settings first divide the budget among the kinds of computation (`[[unit]]` and `[commands]`), and
  the host only makes sure the total isn't exceeded; moving it dynamically (an LLM giving up memory for a large program job) comes later (step 5 of
  structure.md). (Since then the host also follows free memory: jobs take only the room there is, and jobs or the model step aside when it runs short.)

## Stepping aside

By default it looks at whether something fills the screen and whether a laptop runs on its battery. It looks at the keyboard and mouse only where the owner turns that on: moved
in the last 60 seconds, it stops; it comes back after 10 minutes away. Controllers are not seen yet.

**The driver also steps aside, but only for computation, not for coordination** (maintainer, 2026-11-30: "the driver can keep scheduling work, but if
someone is using it, maybe it shouldn't run heavy computation"). The meeting point, the front and the job service's scheduling on the driver keep running,
and the pool doesn't stop because the owner sits down at the driver; the part the driver itself lends out for computation steps aside like on any other
machine. The share for command jobs is called `commands` in `[yield]` (when there is `[commands]` and `[yield]` lists no `units`, all that is lent is held, that share included): while the owner is
using the machine, the host writes a `held` file in the jobs folder (its content is the reason), and the job service still hands jobs to other machines'
program units, only it doesn't start new ones on this machine; the ones running on this machine stop and are recorded as stepped aside (not counted as an
attempt, rescheduled later), and once `held` is removed things go back to normal. Model units on the driver (there are none now) are `[[unit]]` anyway and
step aside like ordinary units. "The owner is using it" on the driver looks at the keyboard and mouse like on other machines, except that they alone do not stop a model no other machine here could serve; agents running on the
driver don't count (they don't move the keyboard or mouse), and the case where they fill up mini must be watched separately through the load.

Two gaps must be filled:

- **"In use" that can't be seen**: playing a game with a controller, watching a full-screen video, a video call; the keyboard and mouse don't move. Add
  controller input, full screen, or another program using the graphics card. What can be read differs across platforms, so check first.
- **How to stop depends on the computation**: an LLM unit stops right away (the front dispatches to another machine instead, a matter of seconds); a
  program job first lowers its priority, and stops only after a grace period (a job that has run for three hours isn't wasted because the owner walked by
  and touched the mouse). The grace period and the sensitivity are set in the settings (`[yield]`).

## Identity and entry points

> **2026-12-01: the credential part is replaced by the first section of [standby.md](standby.md)** (on 2026-11-30 it was implemented as a symmetric pre-shared key; the second version went back to issuing them with the pool key).

**This section comes before letting other machines run other people's programs.** (Written on 2026-11-30; each machine has a credential of its own since.) Right now all machines share one secret key, and names are
self-reported (the meeting point takes names at face value, as transport.py states): whoever has the key can claim to be `pc.card` or the front. With only
our own machines this is a known risk; before letting the PC run a research project's programs, or letting a second person join, we first need:

- **One credential per machine**: obtained at `fjotur join` in exchange for a one-time join code, issued with the pool key; it can be revoked and it
  expires.
- **Roles tied to credentials**: compute units, the front and the job service are each one kind; the meeting point accepts only registered ones and
  doesn't let a compute unit claim to be the front.
- **Each entry point verifies its callers**: the HTTP entry point uses a key; for `fjotur jobs` and MCP the caller is stated by the "who is calling"
  adapter (see "brunna"), and **unrecognized means "unrecognized"**, without falling back to `owner`; the job service accepts `command` only from callers
  it recognizes and that are on the allowlist.
- **Program units take work only from an authorized job service**, and the host then decides whether to accept it according to this machine's lending
  policy.
- Direct ports on the same machine listen only on 127.0.0.1 (already the case); the only outward port is the meeting point's.

## Who sees what

Three roles: **the machine's owner**, **the pool's owner** and **the caller**. By the stage the pool has reached (personal → small team → strangers):

| Stage | The pool's owner sees | Other members see |
| --- | --- | --- |
| Personal (all machines are one's own) | Everything | (no other members) |
| Small team (trusting each other) | Each machine's nickname, units, how much it lends, measured speed, whether it can be used | Same as left |
| Strangers | What scheduling needs, but in coarse bands (see below) | Only totals (how much compute the pool has, how long the queue is) |

Screens are cut down according to **the viewer's credential**, not according to the stage the client claims.

**What the driver's scheduling needs**: each compute unit's platform, engine, lent memory and cores, measured speed, and whether it can be used now. At
the strangers stage, these combined can identify which machine it is, so only coarse bands are used, and addresses don't go into the pool's screen.

**What doesn't leave this machine** (at any stage): why it can't be used (the current logs write "the owner touched the keyboard 14 seconds ago", which
lets others know who is at the computer when; the driver only needs "can't be used", and at the strangers stage even the timing of that must be coarse);
the machine's network name (often containing a person's name), local paths, LAN addresses; things the owner hasn't lent.

**Callers' data, said honestly, what can be done**:

- Wherever a job is computed, that machine's owner **can see** its data; the driver **can see** what passes through it (the text of LLM requests passes
  through the front). Not showing it on screens doesn't stop processes, disks or capture.
- The job contract's `requires` (place only on these machines) is enforced by the driver; callers have no way to check for themselves that the job really
  landed only there.
- So: for personal and small-team pools, this is a known risk that is written down, and for small teams the default is "the machine's owner can see what
  is computed on their machine"; for a pool of strangers, **don't submit work you don't want others to see**; until there is real confidential
  computing, the app doesn't claim it can do this. This corresponds to three kinds of trust: results, process, privacy.

## Staying running: the app chooses

`fjotur join` and `fjotur pool create` choose how to keep the host running according to the operating system, one implementation per way (the current
`host/service.py` is this interface):

| System | How | Status |
| --- | --- | --- |
| macOS | The user's own launchd agent | Done |
| Windows | Task Scheduler, starts at login, as the owner, without administrator rights | Done (comes online only after login) |
| Linux | A systemd user service (to run at boot without logging in, lingering must be turned on) | Done (it asks for lingering itself) |
| Machines managed by brunna | Handed to brunna | Not done; on mini it is registered by hand for now |

Each way handles only four things: register, query, start and stop, remove. Changing versions, opening ports to the tailnet and where the program lives
are deployment matters, handled separately. A machine is handed to only one manager: before installing, look at **what is already registered** (not only
whether a process is running; the process may just happen to be stopped); when the host itself starts, a "only one host" lock backs this up (not done yet); removing
removes only what it registered itself.

**Machines that installed Fjotur on their own first and brunna later** (maintainer, 2026-11-30: when detected, strongly recommend handing it to brunna;
Fjotur and brunna are the same ecosystem, and installing brunna means wanting it to manage these things):

- (Not done yet) Every time Fjotur starts, and in `fjotur status`, it checks whether brunna manages this machine; if so, it **clearly recommends** handing Fjotur to it,
  and says what it gains after the handover (restarts, logs, backups, tailnet ports). It doesn't switch silently: a handover that breaks halfway is worse
  than no handover.
- The handover is to be one command (`fjotur install --manager brunna`, not in the program yet), done in order: declare to brunna what Fjotur needs (the running service, the ports to
  open to the tailnet, whether it uses the graphics card, where data lives), **declaring only what is on the list, nothing more**; confirm brunna can
  provide it, and **say clearly first what it can't** (for example, the graphics card can't be used inside brunna's sandbox), going on only when the owner
  agrees; wait until brunna's copy is up and confirmed serving before removing Fjotur's own copy. If any step fails, it goes back to how it was; there is
  never a moment with two copies running or none.
- The other way round too: when brunna is removed, the same command hands Fjotur back to the operating system's own way.
- brunna can also notice first: when it is installed and finds that this machine already has its own running Fjotur, it offers to take it over (this is a
  brunna feature; we have to write to ask it to do this).

## How brunna plugs in

brunna is the platform that runs projects and agents on the maintainer's machines. In Fjotur's picture, **brunna doesn't enter the core; it plugs in at
only two places on the edge, each an adapter**:

1. **Below: one more way of staying running** (previous section). The set written by hand on mini now (`bin/deploy.sh`, another copy of the runtime,
   `services:` in the registry) is the manual version of this implementation, to be folded into the app later.
2. **Above: callers come in through brunna.** brunna's projects (for example a research project) call Fjotur's job interface through brunna
   (`brunna-service.yaml`, CLI and MCP).
   - **Who is calling**: the interface is "who the caller is this time, or unrecognized"; brunna is one implementation (reading the name it gives), and
     calling directly from a terminal is another.
   - **Notify when done**: the interface is "notify the caller"; implementations are brunna's letters and no notification, and later there can be a
     webhook. The notification is sent only after the result is saved; if it can't be sent, only the notification is resent, the job isn't rerun.
   - **As a local model**: brunna's model calls can use Fjotur's HTTP entry point as a local provider. This needs no adapter: the HTTP entry point is the
     outward interface anyway.

### What is wrong in the current code

brunna is hard-coded in the core, and must become an adapter plugged in at the entry point: the tools in `job/here.py` call `brunna send` directly;
(the caller has already become an adapter: `job/callers.py`, brunna's entry reads `BRUNNA_CALLER` and refuses when it can't read it, and what is typed by
hand on this machine is this machine's owner; 2026-11-30) `bin/deploy.sh` and mini's runtime are written along brunna's arrangement.

Also, the research project's first job was recorded as `owner` because of a variable name: brunna gives `BRUNNA_CALLER`, while we read
`BRUNNA_SERVICE_CALLER`, which was written wrongly in a letter from brunna that morning, and when it couldn't be read it fell back to `owner` (brunna
explained and corrected this in a reply on 2026-11-30). Fixed. For projects without a sandbox, this name is decided by the platform from "which folder
the call comes from", not a cryptographic guarantee.

## Steps

Each step is usable when done, and the running front keeps serving. **The users' main path goes through first** (create a pool, join, lend, see the
status), and the internal refactoring follows.

1. **One command and two screens.** (Done on 2026-11-30: `fjotur status`, `pool`, `logs`, `endpoint`, `lend`, `pause`, `resume`, `jobs`, `install`,
   `uninstall`, `version`; every round the host writes the current state into `status.json` next to the settings, the driver's front writes the pool into
   `pool.json`, and `fjotur` reads them, calling ones that are too old "last known"; the settings' location is `--settings`, `FJOTUR_SETTINGS`, what
   `fjotur install` recorded, or this system's usual folder. `fjotur pool` is only on the driver at first; `join`, `invite` and the like are in step 2.)
   `pyproject.toml` adds `Fjotur` (and `fjotur`); `status` asks the local host for its current state (the host gets a query interface only on this
   machine),
   `pool`, `logs`, `endpoint`, `pause`, `resume`, `lend` and `jobs` first wrap what exists. Which fields may leave this machine is settled in this step
   (the table above).
2. **Creating a pool and joining, together with identity.** `pool create`, `invite`, `join` (with staying running), `leave`, `pool remove`; one
   credential per machine, roles tied to credentials, unrecognized callers are unrecognized. Only after this step does letting the PC run other people's
   programs, or letting a second person join, stop relying on a shared secret key.
   **Done on 2026-11-30, and the shared secret key is turned off too**: after the MacBook and the PC got their own credentials with `fjotur join`, only
   the phone still used the shared secret key; the maintainer decided to turn it off (the driver's setting `[pool] accept_shared_secret = false`). From
   then on only machines with their own credentials can get in; the phone waits until its program can also `join` and get its own credential.
3. **Splitting out the meeting point, interface first, then process** (only after this step are standby drivers possible: the meeting point and the front
   must be able to start on another machine). **The first half was done on 2026-11-30**: the meeting point can be its own program
   (`python -m fjotur.meet`), and the front connects to it as a coordinator (`c:front`, its key generated by the host at every start), asks who is there
   and which machine, and asks the meeting point for an introduction when it wants a device; it starts this way only with the setting
   `[pool] meeting_point = "its own"`, and removing it goes back to the meeting point inside the front. mini switched over: the units of all three machines
   connect back through it, and the front places models as usual; there is no measurable difference in the time per token (1.5B on the PC's card, 10.60
   milliseconds before the switch, 10.57 after, with mini's load at about 10 at the time). **The second half was also done the same day**: the job service
   connects to the meeting point as `c:jobs`, program units (`[[unit]]` with `engine = "program"`) wait at the meeting point with their own machine's
   credential, and the job service finds them through the meeting point's introductions; the PC's program unit is inside WSL, and the first
   `linux-x86_64` job was submitted from mini, ran to completion on the PC, and its output was handed back (see [job-contract.md](job-contract.md)).
   First the front changes to using the in-process meeting point through an explicit interface (who is there, which machine, who connects directly to
   whom, going offline and reconnecting); once the interface is stable, the
   meeting point is made a separate process, checked against the existing compute units on another test port, then the old connections are drained and
   it is switched over, keeping a way back. Only after confirming the running front answers as usual are the PC's
   program units let in through the meeting point.
4. **Standby drivers and falling back to a single machine.** The list, terms, takeover; machines that can't reach the driver serve their owner
   themselves; the `command` queue waits at first, and is later copied to the standby.
5. **brunna's adapters.** Notification, caller and staying running are each an interface, with brunna as one implementation; the core no longer mentions
   brunna; the command that hands over to brunna.
6. **Models managed by the app; versions and `upgrade`.** (Done.)
7. **Stepping aside gets controllers, full screen and grace periods; coarse bands for the strangers stage; the local web page.** (Full screen and the web page are done; controllers are not.)

## Not decided (not settled yet)

- **How long a standby driver waits before taking over**: I suggest 3 minutes (deployments and restarts notify first; this time only covers
  disappearing without notice).
- ~~Whether the first version does only manual driver switching, or automatic takeover agreed by a majority~~: **decided on 2026-11-30 to do automatic
  takeover agreed by a majority**, after identity and revocation are done (after step 2 of the steps).
- **In a small-team pool, how much members see of each other**: the table above is a proposal.
- **Small teams default to "the machine's owner can see what is computed on their machine"**; whether the app's screens show the contents: I suggest the
  screens don't show them (only the name and the caller), but the documents and joining
  say plainly "it can be seen".
- **The command's name**: `fjotur`.

## Review

The first draft was reviewed separately once, the reviewers not knowing about each other: A = structure (OpenAI), B = someone with three machines walking
through it from the start (Google), C = the opposing side on security and privacy (xAI). The union of the issues; "Check" says whether it was checked
against the code or documents.

| Issue | Raised by | Check | Handling |
| --- | --- | --- | --- |
| Shared secret key, self-reported names: whoever has the key can impersonate; identity at step 5 is too late | C, A | transport.py states that names are taken at face value: true | "Identity and entry points", moved to step 2 |
| Unrecognized callers fall back to `owner` | A, C | `job/__main__.py` uses `owner` when it can't read one; the research project's job was recorded as `owner`: true | Unrecognized is unrecognized |
| Only joining, no pool creation or invites; revoking, leaving and removing the running service are mixed together | A, B | — | `pool create`, `invite`, `pool remove`, `leave` |
| `join` and `install` as two steps leave a half-done state | B | — | `join` includes staying running |
| Driver, pool owner and pool mixed together; no procedure for switching drivers | A, B, C | — | Three things kept apart; the maintainer, seeing "the pool pauses when the driver is offline" on 2026-11-30, said no; changed to standby drivers taking over automatically, falling back to a single machine when unreachable |
| The meeting point as the only entry point mixes "the compute units' entry point" with "the callers' entry point" | A | — | The entry points row: callers don't go through the meeting point |
| Relaying all cross-machine data through the meeting point competes for the line | A | Cross-machine handovers are now relayed through the meeting point: true | Relaying limited, measured, the front knows direct or relayed |
| The front and the job service each promise the same resource | A | Now divided in the settings beforehand: nothing went wrong, but there is no approval by the host | "Resources" |
| A program job moved to another machine after a disconnect may write twice | A | — | Already handled by "Conditions for redoing" in structure.md (result not confirmed, only rerun what may be rerun); not repeated here |
| Does `pause` also stop the meeting point on the driver | A | — | Only stops lending |
| `status` pieced together from logs takes history as the present | A, B | There is no local query interface now: true | Ask the host for its current state |
| The staying-running adapter decides whether there is a manager only from processes, and may install two copies | A | The current Launchd looks at `pgrep`: true | Look at what is registered, plus a single-host lock |
| The meeting point should split the interface before the process, with a way back | A | — | Step 3 |
| Models unmanaged with no progress; after joining it looks frozen | B | The MacBook's model was copied by hand with rsync: true | "Models" |
| No way to get the LLM entry point's address and key | B | — | `fjotur endpoint` |
| Stepping aside can't detect game controllers or full screen; stopping at any movement ruins long jobs | B | It only looks at the keyboard and mouse now: true | "Stepping aside" |
| When the driver is offline the screen shows errors, and you can't tell who is broken | B | — | `status` says "can't reach the driver, last reached…" |
| No version check or updates | B | hello has no version: true | Versions, `fjotur upgrade` |
| Leaving leaves caches and ghost machines | B | — | `fjotur leave --purge`, `pool remove` |
| No logs or diagnostics | B | — | `fjotur logs`, the last error in the status |
| The order of steps breaks the users' main path in the middle | B | — | Reordered: creating a pool and joining is step 2 |
| Callers can't check "only on these machines"; the driver can see what passes through it | C | — | Say honestly what can be done |
| The facts scheduling needs, combined, are a fingerprint; addresses leak | C | — | Coarse bands at the strangers stage, addresses not on screens |
| Not showing on screen doesn't mean the contents didn't leave | C | — | Small teams default to "can see", and this is written down |
| The permission table has no enforcer: how screens and entry points recognize people | C | — | Cut by credential, each entry point verifies |
| Same-machine direct ports could be bypassed by people on the LAN | C | Listens only on 127.0.0.1 (`local_port` in transport.py): **doesn't hold** | Write down that it already listens only locally |
| Declaring too much when handing over to brunna | C | — | Declare only what is on the list |

### Review of the standby driver section

The first draft of "When the driver is away" was reviewed separately once more: A = correctness of distributed systems (OpenAI), B = how the machines at
home would actually behave (Google), C = the opposing side and security (xAI). **Disagreement**: A and C each said that "take over after failing to
reach it oneself for a few minutes" can't guarantee a single driver; C argued that the first version should do only manual
`fjotur pool move`, leaving automatic takeover until identity and revocation are done; B didn't object to automatic takeover, but listed the cases that
would actually go wrong at home. This version keeps automatic takeover, but changes it to need a majority to agree, and the driver itself must hear a
majority to continue; on 2026-11-30 it was decided to do it this way (not doing only manual first).

| Issue | Raised by | Handling |
| --- | --- | --- |
| A timeout isn't a lease, and there will be two drivers at once; a standby whose own network is down also misjudges | A, B, C | Take over only with majority agreement; the driver stops when it can't hear a majority |
| Who can issue terms; old commands aren't blocked; a standby that is often off brings out an expired number | A, B, C | Terms carry majority signatures; every command carries the term; ask for the latest when coming back |
| The list and revocations are old; a removed machine can still take over; addresses aren't tied to credentials | A, C, B | The list has a version and expiry and holds credentials; the latest revocations are needed before taking over |
| A `command` in flight losing contact doesn't mean it wasn't done; "not lost" depends on where the data is | A | "Conditions for redoing" in structure.md; the job service only guards the door in the first version |
| During a takeover callers can't find their jobs, think they weren't submitted and resubmit | B | The standby's job service only guards the door, saying "please don't resubmit" |
| Callers connect to the old driver's address; streams are cut off | B, A | Each machine's local entry point forwards to the current driver; streams are cut off as they are |
| Deployments and normal shutdowns also wait for a timeout | B | Notify first, hand over directly |
| The driver stays on the PC | B | Move it back when the first in order returns |
| The PC sleeps while standing in, the owner plays games | B | No sleep, written down, hands over on its own |
| A brief Wi-Fi drop on the MacBook makes it unload and reload | B | Wait a few tens of seconds when there is a network |
| Falling back to a single machine lets things run that shouldn't | C | Only the local LLM entry point, no job service, no other people's programs |
| Copying the queue means the standby sees job contents | C | Only to the next in order, can be turned off, written down |
| The benefit of automatic takeover is smaller than the failures it brings | C | Partly accepted: needs majority agreement; whether manual or automatic first is not settled yet |
| Manual switching has no handover point | A | Stop taking work, wait for what is in flight, hand over |
