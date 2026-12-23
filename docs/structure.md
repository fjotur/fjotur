[中文](structure.zh-TW.md)

# The structure of the program: three things cut apart, extended to all computation

Last updated: 2026-11-30 (second version, rewritten after a blind review). Status: a proposal of that day, kept as it was written. Program units on other machines have been built since: see [job-contract.md](job-contract.md).

The first version (same day, in the git history) made `command` a separate block beside LLM inference. The maintainer read it and said the direction was wrong: from the start this project said it would cut three things apart,
and `command` should be the special case of those three things where they are "one big block, not cut apart", not another kind of work. This version is written in that direction. Once written, it was reviewed separately by models from three different families,
and changed once after the review; the opposing side's strongest arguments, every issue and how it was checked are listed at the end.

This document answers: **how the three nouns defined for LLMs in [architecture.md](architecture.md) and [unit-contract.md](unit-contract.md) extend to any computation;
what the research project's work is within them; and in how many steps the code changes.**

## Three nouns, plus the work chunk that binds them together

| What it was called | Extended | What it is | LLM inference | The research project's scoring |
| --- | --- | --- | --- | --- |
| Model chunk | **Operator chunk** | How to compute: a computation process | A whole model, a run of consecutive layers, the small model that guesses | cell-eval2's environment (built from `pyproject.toml` and `uv.lock`) |
| (The work chunk's inputs and outputs) | **Operand chunk** | What to compute: the data to be computed, and the data computed | The prompt, the words already written, intermediate results between layers, the state after reading the prompt | The predicted and reference h5ad files, the split settings, the code tar; the computed scores |
| Slot | **Slot** | Where to compute: a share of memory plus compute on one device | Same | Same |

The three nouns are **three things that can each be put in a different place**. What binds them together is the **work chunk**, which is still the most important one in the contract: **one operator chunk, a few
operand chunks, parameters, and an agreement on the output**, not bound to a slot. Which slot it actually runs in is a matter for that **attempt**; the same work chunk run once each on two machines is two
attempts of the same work chunk (only one is taken), which is different from the caller handing in two jobs. Every start has its own attempt number, so retrying on the same slot doesn't collide either (the unit contract used to identify an attempt by
work chunk plus slot, which collides when retrying on the same slot; this has to change).

Terms: an "operand" is the data being computed, an "operator" is the computation itself. A slot is not only a graphics card's memory: a Mac's shared memory, a PC's system memory
and graphics card memory, and the processor's cores are all resources of a slot.

## One common rule: move the cheap one to where the expensive one is

LLMs and programs look opposite, but they are the two ends of the same rule:

| | Operator chunk | Operand chunk | So |
| --- | --- | --- | --- |
| LLM inference | Expensive: loading weights takes seconds to minutes, then it holds memory all along | Cheap: one word, one intermediate result | Put the operator chunk in place first (placement), send operand chunks to it (dispatch) |
| Research project | Moderate: building the environment once takes a few minutes, and it stays on disk | Expensive: files of hundreds of MB to 10 GB, 35 GB of memory | Wherever the operand chunks are, prefer to prepare the operator chunk there and run there |

**The architecture is shared (the three nouns, the seven components, this rule); the algorithm that makes decisions is one per kind of operator chunk**: the LLM one works out how long each word takes by layer, the program one works out how long moving files takes, whether
a reservation can be had, and whether the environment is there. This is how "a place where there will be several ways of doing it" is done: one interface, one implementation for each way, not two algorithms stuffed into one function.

## What each noun has to keep clear

### Operator chunk

| What has to be clear | The LLM's model chunk (exists now) | Programs (new) |
| --- | --- | --- |
| Who it is | Weights, which part, quantization, compute precision, version | The environment (`pyproject.toml`, the hash of `uv.lock`, which platform it is built for). **The code is not included**: every experiment changes a few lines, so it is a light operand chunk (a tar), not a reason to rebuild the environment |
| Whether it can be cut | By layer | The system can't cut it; later the program can say itself how to cut it (see "Later") |
| Where it is once in place | In the slot's memory, held all along | The environment cache on disk, which several slots can share; it only takes memory while running |
| Who prepares it the first time it is met | Placement issues "load" | Placement sees work in the queue that uses this environment and issues "prepare"; the device reports when it is ready |
| Whether results from two machines can stand in for each other | Tolerance test | The same question, but **a declaration is not proof**: `deterministic: across-devices` is what the caller says, and until a comparison passes, results don't stand in for each other across devices. Also, floating point results are almost never bit-identical across platforms, so comparing hashes is not enough; the caller has to give the comparison method |
| What training produces | Applying updates happens on the one writable side, committed once against the given version, not redone with each attempt | A trained weights file is an **operand**; to use it as an operator chunk, it is bound to "which program, what format, which environment loads it", becoming a new operator chunk, not the same thing changing identity |

### Operand chunk

- **The immutable and the changing are kept apart**: input files and the outputs of an earlier job are immutable, identified by the hash of their content; the state an LLM leaves on a slot (the state after reading the prompt) changes,
  and is bound to the job, the operator chunk's version, its location and an expiry. For programs, this version only handles the immutable.
- **The file store is separate from handoff**: immutable operand chunks go into a store kept by hash, which records which machines hold each one, which jobs pin it (those still running, those a `from` will still use),
  and each machine's disk quota, clearing the least recently used first when it is over. On one machine the same hash is downloaded only once at a time. This differs from the LLM handoff (intermediate results are void when the request ends),
  and is not forced into the unit contract's `valid_until`.
- **Inputs given as paths go into the store when the job is received** (now they are copied when it starts running, which may be hours later).
- **Three kinds of output**: small ones come back directly (up to 16 MB); large files the caller wants are **moved back to the mini that received the job, and only count as done once their hash is checked**; intermediate products stay on the machine that made them for the next job to use,
  and when that machine is a borrowed one, a copy is also stored back on the mini.

### Slot

- **The slots placement divides up are kept apart from each attempt's reservation**: placement decides what stays resident (which memory an LLM's model chunk holds); a program job's 35 GB is **that attempt's** reservation,
  with a time limit, returned when done. Both ledgers live on the host agent and are deducted by **physical resource**: a Mac's processor and graphics chip share the same memory (one pool); a PC has system memory and
  graphics card memory as one pool each; the core count is also a pool (`threads: 8` is exactly 8, and five of them at once is 40 threads fighting over 20 cores).
- **A reservation is an action, not a decision**: dispatch only says "this job can go to these machines and needs this much"; coordination asks that machine's host agent to reserve the whole set of resources at once, starts only if it agrees, and if it doesn't,
  dispatches again with the new situation; the host agent returns it only after confirming the process has stopped. This keeps architecture.md's "decisions and actions apart", and also keeps two 35 GB jobs from being sent to the same machine because both read the same
  "40 left".
- **Isolation is not only about compute, but also about what can be reached**: the LLM engine is ours; someone else's program can reach the whole machine and has to be shut in separately (see "Conditions for redoing").
- **Borrowed slots get taken back**: the owner coming back and the machine stepping aside is counted separately from a device disconnecting; but stepping aside also needs a limit (how many times it is taken back, how long in total it waits, whether it still makes the `deadline`), or else a
  two-hour training run with no checkpoint will start over and over on a PC that is often in use. Long jobs that can't be cut go to machines that are always on first.

## The seven components, in terms of the three nouns

| Component | In terms of the three nouns | LLM (now) | Programs (proposed) |
| --- | --- | --- | --- |
| Entrance | Receives work; **keeps the work and dependencies the caller declared** (`after`, `from`), and cuts into work chunks only within one job | The HTTP entrance | Handing in under the job contract (now `job/`) |
| Device agent | Prepares operator chunks according to the assignment table, and runs attempts of work chunks on slots | `agent.py` plus each engine | The same agent code, **in another process** (each unit is already its own process now), with the commands shut in a sandbox |
| Measurement | How fast an operator chunk is on a slot, how long moving operand chunks takes | Time per layer, connection latency | Records cold start (building the environment), moving files and running separately; nothing that hasn't run has a number, and it can be estimated from records of the same family of programs |
| Placement | Where operator chunks are prepared | One model laid out in a line | Which machines environments are built on (looking at the work in the queue and where its inputs are) |
| Dispatch | Which prepared slot each work chunk goes to | Main line and helpers | The machine where the environment is, the inputs are near, and the resources can probably be reserved; it sees the dependencies of the whole set of work, and moves large shared inputs to the machine that needs them first |
| Coordination | Reserves, sends, moves operand chunks, cancels, redoes when a device leaves; **takes only one result** | The round trip for each word | Moves files by hash; takes a result and releases what is downstream only once the required outputs are in hand and their hashes checked |
| Reconciliation | Reads all attempts, compares cost, checks equivalence; doesn't decide which one counts | Each request, each device | The program's records (engine identity, hashes, logs) are the settlement |

**Two ledgers, one view**: an interactive LLM request records every word and can't wait on a lock; a program job's state has to survive the host agent restarting, and has to count steps aside and failures. Each path has its own ledger,
with one read-only view over them for reconciliation and for the caller; the interactive path never touches the program ledger's lock. The first draft said "the same ledger"; that was changed.

**Guarantee**: "no slower than the fastest single machine" is not promised for program jobs for now. The single-machine baseline has to count until the caller has the output, including cold start and moving files; until enough has been measured, spreading across machines is only
used to share the load, not to claim it is faster. Before running on the same machine as the interactive LLM, first measure whether it slows it down.

## Abstraction and strategy: shared services, one way of doing it per kind of computation

The first draft of this section (in the git history) said "the seven components are shared, and the parts inside each component that differ by kind are swapped out as strategies". The three reviewers each found the same thing on their own:
**a strategy can only swap "which one to choose", not "how to do it"**. An LLM dispatch decision (main line, a helper does a copy first, the small model guesses a few words) has to be carried out by a coordination that understands it;
so does the program's "move the required outputs back to the mini, take the result only once the hash is checked". Left inside a shared component that claims "not to know the kinds", these either make it start branching by kind, or turn it into the union of
both sides' fields. So it is changed to the following: **what is shared is a few services whose subjects are the three nouns; each kind of computation is a plug-in, holding its own placement, dispatch and execution**.
The strategy pattern is still there, only the unit of strategy is "the whole way of doing one kind of computation", and the LLM's existing forms of cooperation are a second layer of strategy inside that one.

### Shared: one service for each of the three nouns, plus the work graph and adoption

| Service | What it manages | Why it is shared |
| --- | --- | --- |
| **Work graph** (entrance) | The work the caller hands in: `key`, `group`, `after`, `from`, and **operands not yet computed** such as "a certain output of a certain job"; each job's state, its number of steps aside and failures, `deadline` | Dependencies and state are visible to the caller and have nothing to do with how the computing is done. **It doesn't cut into chunks on receipt**: how to cut is decided by dispatch at that moment from the assignment table (LLM), or cut by the caller already (programs) |
| **Store** (operands) | Immutable operands (files, the code tar): which machines hold them, pinning, quotas and clearing, the same hash downloaded only once; `ensure(content, place)` returns **the copy whose hash was checked** | Both kinds of computation will have files; the store's endpoints are machines, not slots (receiving and returning both happen in the mini's store, not in some slot) |
| **Resource arbiter** (slots) | **One** ledger of physical resources per machine: each pool (a Mac's shared memory; a PC's system memory, graphics card memory; cores; disk) minus what is resident, minus reservations in progress; a reservation gets a lease, the lease is bound to that attempt's process tree and is returned only once the processes have stopped; **interactive work comes first**, and the headroom it needs is kept for it first | Both kinds of computation compete for the same machine; if each looks at its own ledger, they will both see the same "40 GB left" |
| **Ready or not** (operators) | The state of each operator chunk on each machine: not prepared, preparing, ready, failed (and why); reported by the device | Dispatch can only send to one that is "ready"; placement issuing "prepare" doesn't mean it is ready yet |
| **Evidence of equivalence** | Whether two operator chunks (on which engine, which platform) can stand in for each other: **not compared, passed, failed**, and the comparison method | A declaration is not proof; the comparison itself is an action (run by the executing side), dispatch only reads the result |
| **Adoption** | A work chunk takes only one result: attempt done → required outputs moved back and checked → marked as taken → other copies cancelled, upstream pins released → only then notify outside (send the email) | "Deliver only one result" and "notify only once" are rules of the contract and don't change by kind |

These services know only the three nouns (operator chunk, operand chunk, slot) and jobs and attempts, not LLMs or programs.

### One per kind of computation: plug-ins

```python
class Computation(Protocol):         # the whole way of doing one kind of computation; connected at the entry point by the operator chunk's kind
    kind: str                        # "model" | "environment"
    def identity(self, given) -> OperatorRef: ...        # recognizes the operator chunk from what was handed in
    def placement(self) -> Placement: ...                # where the operator chunk is prepared: returns "the target" and "what to do to reach it"
    def dispatch(self) -> Dispatch: ...                  # which job, how, and where: returns this kind's own **typed plan**
    def execution(self) -> Execution: ...                # carries out the plan: reserves from the resource arbiter, asks the store for inputs, calls the device, finishes up
    def records(self) -> Records: ...                    # this kind's own ledger (an interactive LLM writes one entry per word and can't wait on the program ledger's lock)
```

- **The plan is this kind's own type**: the LLM's are the current `StartMain(guesses, give_up_below, pass_ms)`, `StartCopy`, `StartOnHelper`; the program's are
  "on this machine, with this environment, these inputs, this reservation" and "move this input over first" (moving files reserves no compute, only disk). They are not merged into a shared `Start`.
- **What it looks at is also put together by this kind itself**: LLM dispatch needs the main line's free places, how many times slower the helpers are, the table of guessing costs; program dispatch needs where the environment is, where the inputs are, the whole set of dependencies,
  and whether the reservation is enough. Each reads from the shared services, not through a `view_for` that knows every kind.
- **Cost** is spread by this kind's own dispatch: ten scoring jobs sharing one 8 GB file need to move it only once, not count it once each.
- **LLM execution is the current `coordinate.py` and `jobs.py`**: the round trip for each word, a helper's copy taken only once it has finished, guessing and checking. Program execution is newly written.

| Plug-in | LLM (model chunk) | Programs (environment) |
| --- | --- | --- |
| Identity | Weights, which part, quantization, precision, version | `python`, the hashes of `pyproject` and `uv.lock` (**no platform**; which platform it is built for is a matter for the cache on that machine's disk) |
| Placement | `place.py`: one model laid out in a line, returning the assignment table and what to load and unload | Environments are built on the machines where the inputs of the queued work are; the environment cache's reference count is kept in the host agent's disk ledger, so unloading a slot doesn't delete an environment others still use |
| Dispatch | `HelpTheWaiting`, `GuessAheadForBatch` (second layer of strategy) | The environment is ready, the inputs are near, the reservation can be had; it looks at the whole set of dependencies and moves large shared inputs first |
| Execution | `coordinate.py`, `jobs.py` | Starting and stopping the process tree, the store, the order of adoption |
| Ledger | Each request, each word | Each job, each attempt, engine identity |

### The device side: the LLM engine stays as it is, programs get another interface

The review pointed out: changing the LLM engine to "start, get result, cancel" would lose a current property: in `generate` the calling side asks for one word and only then is one word computed, and cancelling is just not asking any more;
there would also be no place for `place(lanes)`, `bytes_together`, `drop` and `job_bytes`. So:

- **The LLM engine stays the current `Engine`**, split in one place only: the local "step back" and the cross-machine "export and import state" become two capabilities (being able to step back doesn't mean being able to hand the state to another machine).
  `Trainer` stays as it is.
- **The program engine is another interface**: starts a process tree with local inputs already in place, an output folder and a run spec; waits for it to end; stops the whole tree and returns only once it has stopped; reports how much it used.
  It only "prepares" the environment; code and data always go through the store and are not part of preparing.
- **What the two kinds of device share is only at the device agent's boundary**: the start of an attempt and its lease, a typed end (done, cancelled, failed), cancelling that confirms it has stopped, reporting how much it used.

### The shared services don't change; adding a kind of computation means adding a plug-in

Adding a new kind of computation (for example a streaming one, or another kind of engine): add a `Computation` (identity, placement, dispatch, execution, ledger) and its device interface; the work graph, store, resource arbiter,
ready or not, evidence of equivalence and adoption, these six services don't change. The difference from the first draft: the first draft promised "the seven components don't change", which can't be done, because the algorithms inside the components
(the round trip for each word, releasing only once the hash is checked) already differ by kind.

### What in the current code already has this shape

| What already exists | What it is in this design |
| --- | --- |
| The `Dispatch` in `dispatch.py` (`HelpTheWaiting`, `GuessAheadForBatch`) and its action types | The LLM plug-in's dispatch, and its typed plans |
| `place.py`, `coordinate.py`, `jobs.py` | The LLM plug-in's placement and execution |
| `Engine` in `engine.py` (MLX, PyTorch, transformers, the whole-number engine), `Trainer` | The LLM's device interface |
| `Prober`, `IdleClock`, `ServiceManager` in `host/` | How the host agent does it on each operating system (the resource arbiter's physical ledger comes from here) |
| `job/` | The early form of the program plug-in: ledger, execution, the `Tools` for each operating system; its receiving and state will be split out to become the work graph, and its file part will become the store |

## Conditions for redoing

The unit contract says "a work chunk has no side effects" is the premise of "do two copies, throw one away" and "redo on another machine". For programs this has to be split into three separately defined things:

- **Whether it can be rerun**: it reads only inputs already fixed (hashes in the store), and writes to each attempt's own output folder.
- **Whether two copies can run at once**: it first has to be rerunnable, and the two copies must not share anything writable (caches, temporary files).
- **Which copy is taken**: decided once by coordination; outward actions such as notifying (emailing the caller) are done only after a copy is taken, and only once.

Writing only to its own folder doesn't mean it has no side effects (the commands may still connect outside); having no side effects doesn't mean the result is reproducible either (training with `deterministic: no` gives different weights every time).
So until **both the sandbox and the hash-based store are done**, program jobs are **not run as two copies at once and not spot-checked**; they are only rerun on failure, with every attempt recorded.

## Not covered this time

- **Streaming** (input with no end) and **work that waits for an outside response midway during interaction**: there is no moment of "receive the whole thing, then check the hash"; they need numbered segments, how to pause when sending too fast, and where to resume sending.
  This version of programs only takes finite inputs and delivers only when done.
- **Taking over a program midway**: an LLM can export its state to another machine and keep writing there; a program can't, it can only be rerun from the start (or later, from a checkpoint the program provides).

## In how many steps

Every step works when it is done, the tests all pass, and the always-on front keeps serving as usual. The review's consensus was **first give the research project something it can see, then settle the nouns**; the architecture is fixed in the documents first, and the code
is renamed to follow only when there really is a second implementation, with no single big move.

1. **Change the nouns in the contracts, and confirm with the research project.** Change the unit contract and the job contract as above (the two kinds of operator chunk, operand chunks and the store, slots and reservations, attempt numbers, the three
   conditions for redoing). Write to the research project to confirm: the old and new rules for `group` (see "Not decided"), that `requires.engine` is only a name, `vram_gib`, the three kinds of output,
   and the method for comparing floating point results. Documents only.
2. **A program slot on the PC, end to end.** Open a program unit on the PC's host agent (its own process, connecting to the mini over the same connection as the LLM); the host agent's reservation ledger; the hash-based
   store and moving; the three kinds of output; attempt numbers and "take only one". First try building the environment on the PC with the research project's real `uv.lock` and see whether it can reach the graphics card.
   The code in this step is written in terms of the three nouns, but doesn't change the LLM code already running.
3. **Dispatch and placement pick machines by the rule.** Where the environment is prepared, where the inputs are, whether the reservation can be had, the limit on stepping aside. Only after this do the research project's chunks run on the mini and the PC at the same time,
   with those needing a graphics card going only to the PC.
4. **Bring the two sides together.** By then both programs and LLMs are real implementations, and only then are the shared services pulled out (the six in "Abstraction and strategy" above), with the LLM's existing code wrapped as the first plug-in: `ChunkRef` becomes one kind of operator chunk, the engine splits out "step back" and "export and import", `jobs.py`
   and `job/` are renamed, and the current single-machine runner on the mini is replaced by the same system.
5. **Later**: the program says itself how operands are cut and merged (there has to be a merge rule: for example a median can't be put together from the medians of each chunk); on the same machine the LLM steps aside its memory for large
   program jobs; packages are put in folders by noun.

## Not decided (not settled yet)

- **How far the two sides should be brought together** (see the opposing arguments in the next section). On 2026-11-30 it was said to be "abstraction plus strategy". The version after review: six shared services (work graph, store,
  resource arbiter, ready or not, evidence of equivalence, adoption), and one plug-in per kind of computation (identity, placement, dispatch, execution, ledger). What needs looking at is whether this line is drawn in the right place.
- **Whether a sandbox is a hard condition for opening a program slot.** The reviews disagreed: one said that on Windows it is hard to shut commands in while letting them use the graphics card and build virtual environments, and if it were required the PC
  could not open a slot, so it suggested that for the maintainer's own projects only "the whole process tree can be stopped, temporary files and settings are pointed at the job folder" be done first; the other two said that without a sandbox there should be no redoing or spot checks,
  and someone else's program should not be put on a PC holding the maintainer's games and files. My suggestion: for projects on the allow list, don't require a sandbox for now, but don't run two copies at once and don't spot-check; work from strangers
  always needs a sandbox.
- **How to loosen `group`.** It now locks platform and processor, so chunks of the same group can never run on the mini and the PC at the same time. The reviews agreed: it can't loosen itself because a job wrote `across-devices`;
  the research project has to choose a new rule explicitly (for example "allow these platforms, and record where each chunk ran").
- **Native Windows or WSL2 on the PC.** One reviewer said bioinformatics and CUDA packages often lack prebuilt versions on native Windows, and WSL2 (Linux) avoids most of that;
  the cost is that the platform becomes linux, and it has to be installed separately on the PC. Decided since: WSL2 (see [job-contract.md](job-contract.md)).
- **GEARS at 35 GB**: the mini has no LLM unit now and `[commands]` lends 40 GB, so it fits; on the PC an LLM unit holds memory, so until memory can be moved around on the fly the PC takes no job of this size.

## The opposing side's strongest arguments

One reviewer (angle: opposing side) thinks this extension cuts in the wrong place, and argues that programs and LLMs should keep two sets of decisions, two sets of identity and two ledgers, sharing only the resource numbers on the host agent. Their reasons:

- The two sides' cost structures are opposite (LLMs are expensive in the operator, programs in the operand), so the LLM placement code (laying layers out in a line) can't make the decisions programs need;
- Identity, equivalence and "loading" mean different things on the two sides, and a shared interface would become the union of both sides' fields, most of it meaningless to the other side;
- The simulator can only verify LLM decisions; program decisions depend on disk locations and whether building an environment fails, and can't be put into the simulator;
- Merging programs into the same device agent as the LLM is a step back for isolation.

This design accepted several of these: one implementation each for the decision algorithm, two ledgers, programs in their own process, and what training produces bound separately into a new operator chunk. What it didn't accept is "separate the concepts too":
the three nouns and the seven components still make sense for programs (placement is where the environment is prepared, dispatch is where each job goes, handoff is moving files), and the opposite cost structures are exactly the two ends of the same rule. Whether to
accept it this far is the maintainer's decision.

## Review

Three reviewers worked separately, unaware of each other; angles and families: A = is the abstraction right (OpenAI), B = real workloads (Google), C = opposing side (xAI). Below is the union of the issues;
"Checked" says whether it was compared against the code or documents.

| Issue | Raised by | Checked | Handled |
| --- | --- | --- | --- |
| The three nouns can't replace the work chunk; an attempt needs its own number | A | The unit contract identifies an attempt by work chunk plus slot, so retries on the same slot collide: true | "Three nouns, plus the work chunk" |
| The two sides' cost structures are opposite, a shared placement can't make program decisions | C | Compared with place.py: it only lays layers out in a line, true | Common rule + one implementation of the algorithm each |
| Identity, equivalence and loading mean different things on the two sides, a shared interface would become a union | C, A | — | Split the interface by capability |
| Merging programs into the same device agent is a step back for isolation | C | Each unit is already its own process now | Programs in their own process |
| `group` locks the platform; `across-devices` is a declaration, not proof; floating point results won't be bit-identical | A, B, C | `group_identity` locks platform and processor; the contract says cell-eval being the same across devices is "not yet verified": true | Ask the research project; the caller gives the comparison method |
| Reservations belong in coordination, dispatch only produces candidates; deduct by physical resource pool | A, C, B | architecture.md "decisions and actions apart": true | "Slot" |
| Core count has no reservation | B | Now it only checks that `threads` doesn't exceed what is lent; one at a time, so no problem | Core count is a pool |
| The environment cache isn't something inside a slot; who prepares it the first time it is met | A | — | Operator chunk table |
| The code hash bound into the operator chunk means every experiment rebuilds, with no speed records | B | Now the environment only looks at pyproject and lock, and the code is an input: we don't have this problem, but the second version's table had it wrong | Code is an operand |
| The file store has to be separate from handoff, with pinning, copies, quotas and clearing | C, B | The unit contract's `valid_until` is void when the request ends: true | "Operand chunk" |
| Outputs over 16 MB can't be returned when done on the PC | B | True (the first review also raised it) | Three kinds of output |
| Large shared inputs have to be spread over the whole set, and simultaneous downloads should pull only once | B | — | Dispatch looks at the whole set of dependencies; the same hash downloaded only once |
| No side effects ≠ reproducible; notifying has to come after adoption | A, C | Now it sends the email when done; there is no redoing, so nothing has gone wrong yet | "Conditions for redoing" |
| Training outputs don't automatically become operator chunks | A, C | — | Bound separately into a new operator chunk |
| Streaming, interaction and stateful takeover are not just cutting operands smaller | A | The unit contract's "delivery point" and "expected location": true | "Not covered this time" |
| Both the entrance and dispatch were written as responsible for cutting; the caller's work and dependencies have to be kept | A | Job contract: N scoring jobs plus one merge, each with a `key`: true | The entrance row |
| Order of steps: the first few steps have no value for the research project | B, C | — | Order changed |
| A sandbox is hard on Windows; requiring it would keep the PC from opening a slot | B | Not checked | "Not decided" |
| The same `uv.lock` can't install the CUDA version on Windows; consider WSL2 | B | Not checked | Try in step 2 first |
| Windows: process trees, PATH, cp950, path length, falling back to system memory without an error when graphics card memory runs out, spawn using more memory | B | Not checked | Step 2 |
| Stepping aside has no limit, training with no checkpoint keeps starting over | B | The PC runs no programs now, so not yet | Limit on stepping aside |
| One ledger would weld batch rules into the interactive path | C, B | — | Two ledgers, one view |
| Program jobs promised no slower than a single machine, counted until the output is in hand | A | — | "Guarantee" |
| The simulator can't hold program decisions | C | The simulator only simulates the LLM's way of cutting: true | The simulator goes on verifying only LLMs |
| "Every step works" contradicts "first confirm four things" | C | The second version's step 3 changed the execution path before confirming: true | Order changed |

### Review of the "Abstraction and strategy" section

The first draft was reviewed separately once more (A = interface design, OpenAI; B = walking an interactive LLM request and a set of cell-eval2 chunks through it, Google;
C = opposing side, xAI).

| Issue | Raised by | Checked | Handled |
| --- | --- | --- | --- |
| Dispatch actions were reduced to `Start, Wait, CannotMeet`, losing the main line, a helper doing a copy first, guessing a few words; coordination has no strategy, and "how to do it" stays in components claimed not to change | A, B, C | `StartMain` in `dispatch.py` carries `guesses`, `give_up_below`, `pass_ms`, and there are also `StartCopy` and `StartOnHelper`: true | One plug-in per kind of computation, typed plans, execution belongs to the plug-in |
| `cut` on receipt cuts too early; the dependencies (`after`, `from`) disappear; there is no operand of the kind "an output not computed yet" | A, B, C | Job contract: the merge job uses `from` to point at the chunks' outputs: true | Work graph |
| Each kind dispatches on its own, and no one decides when kinds compete for the same machine; the interactive guarantee has nowhere to be written | A, B, C | — | Resource arbiter: one physical ledger, interactive first |
| `Handoff.move` is a strategy doing the moving; the endpoints are not slots; several copies, and storing a copy back on the mini from a borrowed machine, can't be expressed | A, B, C | — | The store's `ensure`; handing over state stays a capability of the LLM engine |
| Changing the engine to "start, get result, cancel" loses the property of computing one word per word asked; `place(lanes)`, `bytes_together`, `drop` have nowhere to go | A, B, C | `engine.py` has these: true | The LLM engine stays as it is; programs get another interface |
| Stepping back is tied to exporting and importing; `Prepares` mixes loading weights, building environments and downloading code into one | A, B, C | — | Split apart; code goes through the store |
| `interchangeable` returns true or false, with no "not compared"; comparing is an action, not a decision | A, B, C | — | Evidence of equivalence, three states |
| What is held and what is to be reserved: the difference when shared weights are involved can't be worked out, nor which pool to deduct; an interactive request takes the reservation lock every time | A, B | `bytes_together` exists precisely so that shared weights are not counted twice: true | Placement returns the target and the difference; requests within a resident slot reserve nothing extra |
| Each job's cost is counted separately, so a large shared file can't be spread; LLM dispatch needs structured numbers | B | `HelpTheWaiting` needs relative speed, `GuessCosts` needs each trip's cost: true | Cost is spread by each plug-in's own dispatch |
| `Environment` includes the platform, contradicting work chunks not being bound to slots | B | — | Identity has no platform |
| Compute was reserved before moving a large file, idling for ten minutes | B | — | A "move it over first" plan reserves no compute |
| There is no "preparing, failed" state; attempts don't carry the number of steps aside and failures; the order of adoption and notifying | B | — | Two services, "ready or not" and "adoption"; the work graph keeps the counts |
| `view_for` makes the shared component understand every kind | C | — | Each plug-in puts it together itself |
| `params: dict` has no types, and reserving and starting each read their own keys | C | — | Resources and the output agreement use explicit types (at implementation) |
| This layer of strategy is premature wrapping; abstract once both sides have real call sites | C | — | Partly accepted: steps stay as they were, the PC's program plug-in comes first, and the shared services are pulled out only in step 4 |
