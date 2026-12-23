[中文](architecture.zh-TW.md)

# Architecture

Last updated: 2026-12-23. Status: the design; every component has an implementation. The "What exists now" column describes 2026-11-25, and only its "Not yet" parts are kept up to date.

This document answers: which components the system is made of, what each component is responsible for, what the components exchange, and who is responsible for each guarantee. (2026-11-30: these seven components are the internal design for the kinds of work whose model the system understands; where `command` jobs, whose contents the system doesn't understand, go, and what the two share, is in [structure.md](structure.md).) It doesn't say how a component works inside; that comes after the architecture is settled.

Each section is marked with a status:

- [settled] Something already decided.
- [assumption] An answer used for now while waiting; nobody has decided it yet.
- [proposed] A design this draft puts forward; nobody has looked at it yet.

About the architecture itself, two things have been confirmed:

- [settled] The assignment table is part of the architecture, not the whole system.
- [settled] The assignment table is **a piece of data**, not a component that does things. What fills in the table is "placement"; what reads it is "dispatch" and "execution coordination".

- [settled] There are seven components: entry, device agent, measurement, placement, dispatch, execution coordination, reconciliation.

On 2026-11-24 the maintainer read this document and the unit contract and broadly agreed. So the places marked [proposed] below are **the version currently adopted**: they can be followed, and changed when measurement or implementation turns up evidence against them, coming back here to update when they change. This is not a confirmation item by item, so the marks stay.

Wherever this document says "can't be done", the "Walls we hit" section says which kind it is: a limit with an argument, a limit of this set of machines, a result someone else measured, not found, or this draft's own reasoning. Only the first kind can be treated as a limit.

The literature behind it is collected in a separate literature report (not public); the numbers aren't repeated here.

## What the system must do

[settled]

- Users face only one entry point and don't need to know how many machines are behind it.
- It is no slower than "the fastest single machine that can hold the whole model". Interactive requests are held to this one by one (no request may finish later), batch work on average.
- Output equivalence has two levels: **same distribution** and **quality within bounds**. The single-machine baseline used for comparison is held to the same level as the system.
- The architecture holds both inference and training. Training is held only to the "quality within bounds" level, and what is guaranteed is the time to reach the target quality. Whether the first version does training is a separate matter, not settled yet.
- Both kinds of device boundary are supported: the system owns the whole device, and the system only borrows the device.
- Existing approaches are absorbed where they work, then integrated into one system.

## The three things cut apart

[proposed] The whole architecture is built on three nouns. The components are defined only in terms of these three nouns, without assuming "one machine runs a whole model to answer one request".

| Noun | Meaning | Examples |
| --- | --- | --- |
| Model chunk | A part of a model that can be loaded on its own. [settled] It carries a version: during inference the version doesn't change; during training every rewrite is a new version, and the optimizer's state goes with it | A whole model, a run of consecutive layers, the small model that guesses, small weights added on top of a base model |
| Work chunk | A piece of work that can be handed to someone else and has a clear output when done. [settled] The output can be an update to a model chunk | A whole request, reading the prompt, generating the next k words, taking an intermediate result through certain layers, checking a guess; in training, computing the update for a batch of data, running several steps locally, running an evaluation |
| Slot | A place on a device that can hold model chunks and take work chunks | See below |

A slot has three properties:

- A memory allowance (which model chunks fit).
- How many work chunks this allowance can take at once.
- How far compute is isolated. This is each device's own fact, recorded in the capability description, not fixed in the definition of a slot.

**On the two test machines we have now, the value of the third property is "not isolated".** This is a limit of this set of machines and operating systems, not a limit of the slot concept: NVIDIA's feature for dividing compute cores among different programs supports only Linux, so the PC would have it after switching to Linux, or a rented Linux graphics card would, but memory bandwidth is still shared on this kind of graphics card; on the Apple side it wasn't found, which doesn't mean it is certain not to exist (the basis and its strength are in row 4 of "Walls we hit").

When there is no isolation, slots on the same device share compute and memory bandwidth and slow each other down. How much they slow each other down is measured, and also recorded in the capability description.

How work chunks hand over to each other depends on where the cut is:

| Where the cut is | What is handed over | Character |
| --- | --- | --- |
| Between words | The text so far | Smallest, independent of the engine; the side taking over must read it again itself |
| Between layers | Intermediate results | Very small per word, but every word needs one round trip |
| Between reading the prompt and generating | The state left after reading the prompt | Very large, and tied to the engine |
| After one or several training steps | Updates to the model chunk | The same order of size as the model chunk (before compression); whether it is accepted is decided by the writable copy |

Which cuts the first version supports isn't settled yet.

## Components

Seven components ([settled] list), plus the four kinds of data flowing between them ([proposed]). The contents of each column in the table below are [proposed].

```mermaid
flowchart TD
    U[User] --> E[Entry]
    E --> D[Dispatch]
    D --> X[Execution coordination]
    X --> A1[Device agent A]
    X --> A2[Device agent B]
    A1 --> X
    A2 --> X
    X --> E
    M[Measurement] --> C[(Capability description)]
    A1 -. live state .-> C
    A2 -. live state .-> C
    A1 --> M
    A2 --> M
    C --> P[Placement]
    C --> D
    P --> T[(Assignment table)]
    T --> D
    T --> X
    P -- load and unload --> A1
    P -- load and unload --> A2
    X -. observation records .-> G[Reconciliation]
    G -. corrections .-> C
    G -. guarantee violations .-> P
```

| Component | Responsible for | Reads | Produces | What exists now |
| --- | --- | --- | --- | --- |
| Entry | Takes work, returns results. [assumption] Users declare for each job whether it is interactive or batch, and which level of equivalence it is held to | Users' requests | Work carrying its class and equivalence level | A first form exists (2026-11-25): `src/fjotur/entry.py`, text in and text out within the same program, recording the times users see. Not yet: training |
| Device agent | One per device. Opens slots on this device according to the assignment table; loads and unloads model chunks through the engine; runs work chunks; applies updates; rolls back the cache; reports live state | Commands to load, unload, start, cancel, apply updates, roll back | Outputs of work chunks, live state | Exists (2026-11-25): `src/fjotur/agent.py`, plus the MLX engine `engines/mlx.py`. Several jobs in the same slot can share each computation (the slot's `batch`, off by default). Jobs in different slots compute at the same time (one thread per slot in the engine). |
| Measurement | Measures how fast each model chunk is on each slot, how much they slow each other down when running together, how long loading takes, how long a round trip between devices takes | Device agents | Capability description | The first function exists (2026-11-25): `src/fjotur/measure.py`, measuring how long each layer takes, the fixed overhead of each pass, how long computing scores takes, the size of the state per word per layer, and the size of intermediate results. There are also concurrency curves (how fast each job is when several run at once, one curve side by side and one batched). Not yet: connection bandwidth (it is given), how much different model chunks slow each other down when running together, how long loading takes |
| Placement | Decides which slots each device is divided into, which model chunk goes into which slot, and when a change is worth it. Each change costs loading time, and this cost is counted in the decision | Capability description, recent workload | Assignment table, load and unload commands to device agents | The first function exists (2026-11-25): `src/fjotur/place.py`, laying a model out as one line: all on one machine, or cut by layer across several, listing every cut and choosing the one predicted fastest; it then picks devices the main line doesn't use that can hold the whole model as helpers, and `assemble.py` hands the result to each machine and starts the queueing loop. Not yet: the cost of changing the table, when a change is worth it |
| Dispatch | For each job that comes in, chooses one of the forms of cooperation the assignment table allows, and decides which work chunks to cut it into and which loaded model chunk each goes to | Assignment table, capability description, current queue | An execution plan for one job | The first rule exists (2026-11-25): `src/fjotur/dispatch.py`, the main line works in arrival order, and a helper with a free place does a copy of a job still waiting in the queue (held back). Second rule: for batch work, when predicted to pay off, the small model guesses first and the main line checks. It was compared one by one with the simulator's hedging policy, and the decisions are the same. Scope: one model, one main line. Not yet: how to choose between taking over and guessing-and-checking, training, several models at once |
| Execution coordination | Sends work chunks out according to the execution plan, collects outputs, handles handovers, checks guesses, cancels, handles devices leaving midway | Execution plan | The final result, observation records | A first form exists (2026-11-25): `src/fjotur/coordinate.py`, six actions: one model laid out over several devices generating word by word, guessing and checking, changing the cut point during execution, taking over, two machines each doing a copy, one machine reading the prompt while another writes; there is also a queueing loop (`jobs.py`) that carries out dispatch's decisions. |
| Reconciliation | Records the actual time each job took, each device's time, and work thrown away; spot-checks whether outputs held their equivalence level; corrects the capability description when predictions turn out wrong | Observation records | Corrected capability description, warnings of guarantee violations | The first function exists (2026-11-25): `src/fjotur/reconcile.py`, accounts per request and per device, the main line's speed against the prediction, an after-the-fact estimate of the one-by-one guarantee (replayed with the measured concurrency curves when the main line has several places). Not yet: correcting the capability description automatically (a correction is reported, not applied), collecting on a schedule. The simulator also has accounting of machine time |

Four kinds of data:

| Data | Contents | Who writes | Who reads |
| --- | --- | --- | --- |
| Unit contract | The formats of model chunks, work chunks and slots; the format of each kind of handover; what each of the two equivalence levels checks | A document, not program output | All components |
| Capability description | A static part (speed, slow-down curves, how far compute is isolated, loading time, round-trip time) and a live part (what is running now, how much memory is left, whether the owner is there) | Measurement, device agents, reconciliation | Placement, dispatch |
| Assignment table | Which model chunk is in which slot. [settled] Each copy records which version it is and whether it can be written; only one copy of the same model chunk can be written at a time. From this, which forms of cooperation are currently available can be derived; which one each job actually uses is decided by dispatch and isn't written in the table | Placement | Dispatch, execution coordination |
| Observation records | Where each work chunk ran, how long it took, whether it was used | Execution coordination | Reconciliation |

### Why placement and dispatch are two components

Their time scales and costs are different. Each change by placement has to load model chunks, measured in seconds to minutes, and the intermediate state that work in progress left at the old place becomes void. Dispatch acts on every job and can't have a loading cost. Once they are apart, "is adding a device worth it" is placement's own question, and can be tested on its own.

### Three things that aren't components of their own

| Matter | Where it goes | Reason |
| --- | --- | --- |
| Devices joining, leaving, the owner coming back | Device agents report it, placement and execution coordination each react | It is a change of state, not a separate responsibility |
| Which machine's disk holds a model chunk's files | The device agent's live state; the time to move files counts in placement's cost | "On disk" and "in memory" are two states of the same model chunk |
| Intermediate state partway through a computation | Stays on the device agent computing it; execution coordination only records where it is | It goes with the device holding those layers, and moving it is a kind of handover |

### Decisions kept apart from actions

Placement and dispatch only make decisions: they read data and compute results, without touching the network, the engine or the clock (time is passed in from outside). All actions are in device agents and execution coordination.

The reason for this split is that the decision logic must be able to run in the simulator. The existing simulator thus has a clear place: it is the test bench for placement and dispatch, driving the same decision logic with fake device agents and a fake clock.

## Places where there will be several ways of doing it

[proposed] The five places below are already known to have two or more ways of doing them, and each is made a common interface with one implementation per way. Nothing else is abstracted in advance.

| Where it varies | Known ways | Which component it falls in |
| --- | --- | --- |
| Engine | The whole-number engine, MLX, PyTorch, transformers (all exist); llama.cpp (not done) | Device agent |
| Form of cooperation | Hand the whole job to one machine, two machines each doing a copy, taking over, a small model guessing and a large model checking, splitting by layer, reading the prompt and generating apart | Dispatch (how to choose) and execution coordination (how to do it) |
| Equivalence level | Same distribution, quality within bounds | Dispatch (which forms of cooperation may be used) and reconciliation (how to spot-check) |
| Device boundary | Owned, borrowed | Device agent (reports whether the owner is there) and placement |
| Class of work | Interactive (one by one), batch (on average), training (time to reach target quality, probabilistic) | Entry (declares) and dispatch |

The form of cooperation is the most important of these. Each form must tell dispatch three things: which model chunks need to be where, which equivalence level it can hold, and **whether it touches the main line**.

## Who is responsible for the guarantees

"Keep everything on the fastest machine" is always one way to fill in the assignment table, so the system can choose the single-machine baseline. But this only guarantees "it can be chosen", not "it won't choose wrong". What each level of guarantee actually rests on must be said separately.

[proposed] The key is that forms of cooperation fall into three classes by "how much the main line is affected". The main line is the path where the fastest machine does this job the single-machine way.

| Class | Meaning | Examples | What keeps each request from getting slower |
| --- | --- | --- | --- |
| Doesn't touch the main line | The main line does the job from start to finish the single-machine way. A helper's work is adopted only if it finishes the whole job first, otherwise it is thrown away | Two machines each doing a copy | The approach itself. This is the only class the simulator has verified |
| The main line uses the helper's results | The main line doesn't redo the part the helper did, but reads it or checks it instead | The helper writes first and the fast machine takes over; the helper guesses and the fast machine checks | A condition that can be measured, see below |
| The main line changes its approach | The main line itself is no longer the single-machine approach | Splitting by layer; giving part of the fastest machine's memory to other model chunks | Only prediction |

The conditions in the second class differ. The one for taking over was measured once (see below); for guessing and checking, the time hasn't been measured yet:

- **Taking over**: the fast machine reading the stretch of words the helper wrote must be faster than writing those words itself. Once the helper's words have been sent to the user, the main line can't avoid using them, so when this condition doesn't hold there is no way back. One measurement on 2026-11-25: with the same 1.5B model on mini, rereading was about 12 times faster than writing; 14B about 8.5 times, 32B about 7 times, all three measured while nobody else was using the graphics chip. This is only the same model on the same machine; the case where the helper is another, slower machine and the text has to be sent over wasn't measured.
- **Guessing and checking**: the share of correct guesses must be high enough that the time checking saves outweighs the time wasted on wrong guesses. One measurement on 2026-11-25: 1.5B guessing for 14B, with 2 per round four questions were 1.2 to 1.55 times faster, with 8 per round two questions were slower, at 0.64 and 0.74 times.

| Guarantee | What it rests on | Who is responsible | What it depends on |
| --- | --- | --- | --- |
| Interactive requests no slower one by one | As in the table above: the first class on the approach itself, the second on measured conditions, the third on prediction | Dispatch (choosing only forms whose conditions hold), execution coordination | Helpers don't take resources from the main line's machine; the second class's conditions have been measured and hold |
| Batch work no slower on average | Prediction: placement and dispatch choose, from the capability description, a way of filling in that beats a single machine | Placement, dispatch | Whether the capability description is accurate; whether the cost of changing the table is counted |
| Wrong predictions can be found | Comparison after the fact | Reconciliation | The single-machine baseline isn't actually running, so it can only be estimated from the measured single-machine speed, or by rerunning samples |
| Outputs hold the equivalence level | Distribution level: the helper's results are adopted only after the fast machine checks them, or the two machines run the same model with the same weights and the same quantization. Quality level: spot checks | Dispatch, reconciliation | When taking over directly without a check, the two machines must have the same weights and quantization; whether different engines' quantization formats count as the same copy isn't confirmed yet. Numerical differences across engines haven't been measured (proposal RQ4). The quality-level tests and thresholds aren't settled yet |

Two known risks:

- **For interactive requests only the first class is certain for now.** The second class waits until its conditions are measured to hold, and the third can only rest on prediction; until then they are used only for batch work. This isn't a limit, just no approach yet; two paths can be seen now, both this draft's own reasoning, not verified (row 7 of "Walls we hit"):
  - As long as the third class uses none of the fastest machine's resources, it can race against the untouched main line, and whichever arrives first counts, which wraps it into the first class. With two machines this is "two machines each doing a copy"; with three or more, two helpers can together split one model to race against the main line.
  - The second class's "guessing and checking" can be made so the main line never waits for the helper: when the helper's guesses arrive they are checked along, and when they haven't arrived it computes as usual. Then every step of the main line produces at least one word, and the only cost left is the extra time spent on "checking a few more words", which is an upper bound that can be measured.
- **Checking after the fact costs resources itself.** The chunk-retrieval report recorded one finding: no-regression checks at run time turn around and hold themselves back when memory is tight. So reconciliation's spot checks must not compete with the main line for resources.

## Walking through it: an interactive request

Situation: both machines can hold the model, and the assignment table has a copy on each; the fastest machine is busy.

1. The **entry** receives the request and marks it interactive, distribution level.
2. **Dispatch** looks at the assignment table and the queue. It puts the request into the fastest machine's queue, and at the same time chooses "the helper writes first, the fast machine takes over". This assumes the condition for taking over has been measured and holds; if not, interactive requests can only choose "two machines each doing a copy".
3. **Execution coordination** tells the helper machine's **device agent** to start generating. The words the helper writes can be sent to the user right away, because these words will be kept.
4. The fastest machine becomes free. Execution coordination hands it the text the helper has written so far; it reads it once and goes on writing. The helper stops.
5. Done. Execution coordination returns the result to the entry, and writes "how much the helper wrote, how long the fast machine took to read, how much earlier or later overall than the single-machine estimate" into the observation records.
6. **Reconciliation** compares this record. If the fast machine took longer to read than the capability description predicted, it corrects the capability description.

"Taking over" is in the second class; its condition (reading is faster than writing) has been measured only once on a single machine, and whether to use it isn't decided yet; it is used here only to complete the walkthrough. Once step 3 has sent the helper's words out, step 4 has no way back; this is a risk particular to taking over.

## Walking through it: a borrowed device whose owner comes back

Situation: the helper machine is borrowed, holds the latter half of a large model's layers, and is processing batch work.

1. The helper machine's **device agent** reports: the owner is here, and the available memory has shrunk.
2. **Execution coordination** reacts first: the work chunks running on that machine are wrapped up according to each form of cooperation's own rules. Intermediate state partway through stays on that machine; if it can't be used, it is void, and another machine recomputes that stretch.
3. **Placement** reacts next: it recomputes from the new live state. Possible results are taking those layers back to the fastest machine (if they fit), or keeping things as they are until the owner leaves. Both must count the time to load again.
4. Placement sends out load and unload commands and updates the **assignment table**.
5. **Reconciliation** records how long this change of the table took and how much work was voided. These numbers are the after-the-fact cost of the decision "add this device".

## Does training fit

[settled] The "four places to change" below have been adopted and written into the definitions in the sections above. The rest (how the three classes of cooperation map, the gap in reconciliation) is still [proposed].

All of this section is derived by comparing against the definitions; there is no implementation, no measurement, and no separate search for it. The proposal's design for training (units, a main line plus candidate updates, a probabilistic guarantee, the speed-up ceiling) is the basis of comparison.

Conclusion: **the skeleton fits; four definitions must change, and one place can't be filled for now.** "The architecture holds training" and "the first version does training" are two separate matters; only the former is discussed here.

What needn't change: the division of the seven components, placement kept apart from dispatch, decisions kept apart from actions, slots, device boundaries, the capability description (measuring a few more things: how fast each step is at each batch size, how much memory training takes).

The four places to change:

| Where | In inference | In training | Change to |
| --- | --- | --- | --- |
| Model chunk | Read-only, contents don't change | Rewritten every step | Model chunks carry a version; the optimizer's state goes with it |
| Assignment table | Records which model chunk is in which slot | When several machines each have a copy, versions diverge | Also record which version each copy is and who can write it. The proposal's design maps to "only the main line's copy can be written" |
| Work chunk output | Text or intermediate results, thrown away after use | Updates to the weights; when split by layer, intermediate results must also be kept until the backward pass comes back | Add "update" to the kinds of handover; intermediate state is kept longer, and a device leaving midway costs more |
| Guarantee | Completion time, one by one or on average | Time to reach the target quality, and only probabilistic (as the proposal writes it) | Add a class of work, "training". [settled] Training is held only to the "quality within bounds" level; "same distribution" isn't used for training |

The three classes of cooperation all have a counterpart in training:

| Class | What it looks like in training |
| --- | --- |
| Doesn't touch the main line | The fastest machine trains the single-machine way; helpers do independent things (evaluation, preprocessing, experiments with another set of hyperparameters) |
| The main line uses the helper's results | Helpers produce candidate updates, and the main line accepts them only if they improve on the validation set (the proposal's design). The condition is who pays for the time "validation" itself takes |
| The main line changes its approach | Data parallelism synchronized every step, training split by layer |

**The place that can't be filled: reconciliation.** In inference, the single-machine baseline can be checked by rerunning a sample. In training, rerunning the baseline means doing the whole training again on one machine, costing as much as the work itself; and training is random, so one comparison doesn't count either. The only thing that comes to mind for now is estimating from the single machine's speed per step, which assumes both sides converge equally fast, exactly the least reliable assumption. This is "no approach thought of", not a limit with an argument.

## Walls we hit

Each wall is classified by **the kind of basis**, not by "whether anyone has done it":

- **Argued**: a limit that can be reasoned about under stated assumptions. Only this kind may be called a limit, and the assumptions must be written out, along with what is gained by relaxing them.
- **Test bench**: caused by this set of hardware, the operating system or the vendor. Change that condition and it isn't there.
- **Measured by others**: someone measured a bad result under particular conditions. Under different conditions, not necessarily.
- **Not found**: searched a few times and found nothing. This doesn't mean it doesn't exist, let alone that it can't be done.
- **Reasoning**: worked out by this draft or the search notes themselves, with no source.

[settled] **Limits caused by the operating system and model architecture don't count as walls.** Operating systems can be changed or developed ourselves; new model architectures can be explored ourselves. So anything whose assumptions say "the current operating system" or "the algorithms of the current kind of model" is classified as **current state**: it describes the conditions in hand today, not the boundary of this project. For rows classified as current state, the last column says "what must change to remove it".

By this standard, only three rows in the table below are argued and don't rest on the operating system or model architecture: row 2 (the speeds of the machines added together), row 9 (the difficulty of optimizing together) and row 11 (the speed-up ceiling of training). Row 8 (memory capacity) is a hardware fact. Each of these four rows also has a way around. Row 28, added on 2026-11-29 (unknown devices can see intermediate values), is also argued, but its two assumptions describe today's hardware and cryptography.

Apart from the additions to rows 3 and 4 and row 14, no row in the table below has been measured by this project itself. These measurements were all on the same mini, with models of one family from 0.5B to 32B. Sources and levels of verification are collected in a separate literature report (not public); that report itself states that most of the limits found are measurements and analytical models, not theorems.

| # | Wall | Kind | Assumption or condition | How to get around it, or the cheapest way to confirm |
| --- | --- | --- | --- | --- |
| 1 | Splitting a model by layer doesn't make a single request faster | Current state (model architecture). Argued under the current architecture (statements in the literature plus this draft's reasoning; nothing written as a theorem was found) | Both assumptions must hold. One, to compute the same result as the original model: a later layer waits for the earlier one, a later word waits for the earlier one, so only one machine computes at a time. Two, the single machine compared against is no slower than the helper on any layer | Three paths. **The second assumption doesn't necessarily hold on this set of machines**: when the model doesn't fit in 12GB, the baseline is mini, and the 4070 Ti may be faster on each layer, so giving it some layers has a chance of beating the baseline; we need to measure each layer's time on both machines and the time for one round trip to know. The other two paths: guess first and verify, with the distribution unchanged; or accept a changed output and compute two adjacent layers at once; the search recorded one result of "1.19 times faster, accuracy down 1.5%", which is allowed at the "quality within bounds" level. More fundamentally, the first assumption comes from the architecture of "one layer after another, one word after another"; with an architecture where layers needn't go in order, or that produces several words at once, this wall isn't there (this direction hasn't been searched) |
| 2 | Total throughput doesn't exceed the speeds of the machines added together | Argued (this draft's own, no source) | The computation each word needs doesn't change | Change the computation needed (a small model guessing first, a quantized version at the quality level); or let one read serve several requests, which changes each machine's own speed |
| 3 | Generation speed is held back by memory bandwidth, so cutting the same chip into more slots doesn't raise the total | Current state (model architecture). The first half is argued under the current architecture, the second half is reasoning. On 2026-11-25 this project measured one related result that doesn't yet reach this reasoning: two different small models computing at the same time on mini finished earlier than computing one after the other. The second half's reasoning compares "the same model cut into several slots" against "merged into one batch". This was later measured directly (a 1.5B model, mini): with two and four jobs, separate slots gave 210 to 230 words per second (the same whether slots were threads or processes), while merged into one batch gave 289 and 455. Then remeasured with 14B and 32B: separate slots were only 14% (14B) and 10% (32B) more than one job after another (the concurrency curves later measured through the engine gave 5% to 7% and 2%; the two methods don't agree), while merging into one batch was 1.9 to 2.6 times (numbers remeasured at noon on 2026-11-25 while nobody else was using the graphics chip). So on this machine and three sizes of this family, the second half holds, and more clearly the larger the model; the way around, "serving several requests at once" (batching), was also measured to work | Each word reads all the weights once, and only one request is served at a time | Serve several requests at once; make each word read less (quantization, models that activate only some experts). No source says "N slots together don't exceed the batch throughput without cutting". To confirm: measure on mini the curve of running 1 to 8 requests at once |
| 4 | These two machines have no mechanism to isolate compute. On the Mac side, measured on 2026-11-25: two processes can use the same chip at the same time with no special mechanism, but still slow each other down, so they can share, not isolate | Current state (operating system and drivers), plus not found and reasoning | GeForce on Windows; macOS | Only half can be got around. NVIDIA's documentation states that the multi-program sharing feature supports only Linux, and the search recorded one system using it on an RTX 2080 Ti under Linux, so switching the PC to Linux or renting a Linux graphics card would separate the **compute cores**. **Memory bandwidth** is still shared: the only thing found that can divide it is a data-center graphics card feature, which GeForce doesn't have on any operating system. Generation is held back exactly by bandwidth (row 3), so whether separating compute cores helps generation has been neither measured by anyone nor ruled out. "Windows can only take turns" is reasoning; for Apple, searched and not found. To confirm: run two programs at once on the PC and measure once |
| 5 | Splitting one layer's computation across machines is much slower than a single machine | Measured by others | Every layer needs a round trip across machines, and on a home network each round trip is counted in milliseconds | The physical lower bound of a round trip is far below this, so what holds it back is the way of connecting. The search recorded reports of Macs of the same model connected directly over Thunderbolt beating a single machine; nothing was found for Mac to PC. To confirm: measure how long one round trip between these two machines takes. **Measured by this project on 2026-11-26** (mini and MacBook Pro, wireless, round trip about 6 milliseconds): split into two halves, each word took 25.8 milliseconds, more than half of it the chip slowing down when idle; with idle prevention 12.6 to 15.8, the extra being about one round trip |
| 6 | The numbers computed on the Mac and the PC won't be identical in every digit | Current state (the compute libraries on both sides), plus reasoning | The two sides compute in different orders, and adding floating point numbers in a different order gives a different result | Already avoided by "not requiring word-for-word identity". Making both sides compute in the same order is possible in principle, at the cost of speed; this sentence is reasoning. How much they differ must be measured |
| 7 | When interactive requests use the second and third classes of cooperation, there is no one-by-one guarantee resting on the approach itself | Reasoning | There just isn't an approach yet | The "Who is responsible for the guarantees" section lists two paths, neither verified |
| 8 | 12GB can't hold a model bigger than it | Test bench | This graphics card; weights uncompressed and all on the graphics card | Quantization (quality level), putting part in main memory (slow), splitting by layer. Each has a cost, and the cost must be measured. **The splitting-by-layer path was measured on 2026-11-26**: 14B (7.7 GiB) on two machines with limits of 6.5 and 5.0 GiB, neither able to hold it alone, together gave about 20 words per second, 74% of a machine that can hold it running alone |
| 9 | The problem of optimizing the three things together can't be solved | Argued, but the argument is about a similar problem | Worst case, large scale | With two or three devices and a dozen or so model chunks, listing everything and comparing is doable. This sentence is reasoning |
| 10 | Cross-machine "small model guesses, large model checks" doesn't pay; on Apple chips guessing and checking even gets slower | Measured by others | Each with particular models, benchmarks and hardware; for one of them only the abstract was read | Measure on these two machines the share of correct guesses and the extra time checking takes. **Measured on these two machines on 2026-11-26**: taking turns on the same machine was 35% faster; taking turns across machines was 11% to 27% slower (when the machines were idle), and after changing to not waiting it was 15% to 21% faster (five runs). Others' finding that "on Apple chips it even gets slower" didn't reproduce with this pair of models |
| 11 | The speed-up ceiling of training is 1 plus the helper's relative speed | Argued (the proposal's own, no source) | The number of samples needed to reach the target quality doesn't change (as the proposal writes it) | Helpers do something different: find better hyperparameters, produce training data. Then the ceiling doesn't apply; this sentence is reasoning |
| 12 | There is no ready-made training synchronization library between Mac and NVIDIA | Current state (software ecosystem) | The current software ecosystem (as the proposal writes it, not checked again) | Approaches with infrequent synchronization can go over an ordinary network |
| 13 | In training there is no cheap way to confirm "no slower than a single machine" | Reasoning | There just isn't an approach yet | See "Does training fit" |
| 14 | For the same words, computing several at once or in several passes gives slightly different scores, and near-ties get flipped. Reading the prompt in pieces, the large model computing several words at once when guessing and checking, computing the final scores only at some positions, rereading at once when taking over, merging several jobs into one batch are all of this kind | Current state (the engine's way of computing). Measured by this project: two small models, three inputs each, scores differed by 0.016 to 0.11; the cause wasn't traced | MLX, 16-bit floating point | Doesn't happen when the cut point is after reading the whole prompt; or let the baseline being compared use the same way of splitting. |
| 15 | Results from two devices of different precision can't stand in for each other (so phones and embedded devices running quantized versions can't be helpers, nor be connected on the same line) | **Current state (a rule this project set itself)**, not a wall. On 2026-11-26 I wrote it as "never allowed", and derived from it that "weak devices can only guess and check"; that was taking our own contract as a boundary | The rule assumes "equivalent = the same model chunk, and precision is part of the model chunk". The only measured fact: on this Mac the 4-bit version is about 20 times further from the reference than the noise at the same precision | Four paths, none tried: one, equivalence uses **measured distance** rather than "classes"; each job declares how far it can tolerate, and devices decide which jobs they can take by their measured distance. Two, **the strong machine computes only the correction**: the weak device computes the low-precision result, and the strong device computes the difference between it and high precision (holds only if the difference is much cheaper; must be measured). Three, train the model so its distribution doesn't change at low precision (quantization-aware training, distillation); these are models we can make ourselves. Four, make checking cheap: spot-check a few positions rather than recomputing every position |
| 16 | Weak devices' share of total compute is drowned out by a few strong devices | Measured by others (volunteer computing, batch scientific computing, counted by total compute; report), plus my reasoning | Assumes every device does the same kind of work, with value counted in compute | Don't let weak devices do the same kind of work. Untried directions: they hold and replay state (the next turn of a conversation needn't be reread), do small-model work such as retrieval and embeddings, do spot-check verification, act as many cheap "guessers" (wrong guesses cost nothing), do data preprocessing and evaluation in training, or we design ourselves an architecture of "many small experts plus one large model" so the small ones really enter the computation. Two measurements on 2026-11-26: with no model at all, guessing only from repetition in the text made 14B 32% faster on requests that repeat their input; with the model's own 4-bit version as the guesser, single guesses hit 84% to 99% |
| 17 | Nobody has solved interactive inference across a network; with one line cut between two machines, each word takes at least two more round trips, so it is "certainly slower" (my own words on 2026-11-26) | Current state (model architecture plus connection), the same matter as rows 1 and 5. "Nobody has solved it" is **not found** (one search report); "certainly slower" is my reasoning, not actually run | Assumes each round trip carries only one word. Measured: a round trip between these two machines is about 6 milliseconds (wireless, through a tunnel), and mini alone writes a word in 5.9 milliseconds | **Let one round trip carry several words**: the guessing side sends k words at once, the checking side looks at them all at once, and the cost of the round trip is spread over the number of accepted words. Further: guess several branches at once (tree-shaped), the main line never waits for the helper (row 7), several jobs share the same round trip. Further still: model architectures that don't write one word after another (the kind that rewrites a whole stretch at once). This project already has the "guessing and checking" components, and now has a second machine, so **it can be measured directly**. **Measured on 2026-11-26**: with the guessing side on the other machine, guessing nonstop and the large model not waiting, 14B was 15% to 21% faster per word than alone (five runs, both orders); taking turns on the same two machines was 11% to 27% slower. **"A line cut between two machines" was also actually run**: 14 layers each, 25.8 milliseconds without idle prevention, 12.6 to 15.8 with it, 5.5 on a single machine; the extra is about one round trip. On requests that repeat their input, guessing and checking across machines was 53% faster; using no model at all, only repetition in the text, was also 32% faster |
| 18 | Moving the state already read to another machine is slower than that machine rereading it itself (1.66 seconds against 0.42 seconds) | Test bench (this wireless connection, about 15 MiB per second) plus current state (the state moved as is, uncompressed) | Measured by this project, one model, one prompt, one connection | Change the connection (wired, Thunderbolt direct, which others report as an order of magnitude lower); shrink it before moving (compression was measured earlier but not wired in); **don't wait until it is needed to move it**: send the state over piece by piece while reading (while the other machine is idle), so it is already there when needed; move only the parts that differ between the two sides |
| 19 | Two machines training together are slower per step than one machine alone | Current state (the plainest approach: synchronize every step, move updates as is, 114 MiB each). The cause wasn't measured apart | Measured by this project, two processes on the same machine, the machine very busy | Run several steps before handing back (low-communication training recorded in the search, with at least two orders of magnitude fewer communications); train only small added weights, so updates are only a few MB; compress updates; helpers don't do the same thing (row 11) |
| 20 | Devices like phones and game consoles need the vendor's permission, which the vendor can withdraw at any time (that is how the PS3 ended) | Current state (vendor policy and operating system), not a wall per [settled] | Others' experience (report) | Paths that don't go through app stores: computing directly in the browser (the kind of interface that lets a web page use the graphics chip); open hardware; our own system. None tried |
| 21 | When the probe measuring per-layer time is too shallow, the whole round of measurement lands in a slower state | **Not found**. On 2026-11-26 a related but different thing was found: the chip drops to a slow state after being idle for about 10 milliseconds, making each word nearly twice as slow, and keeping it busy without pause avoids this. I once thought this was the cause; running the shallow probe while keeping the chip busy still showed the overestimate (the machine was very busy that time and the results were messy), so it is **not confirmed** | MLX, this chip; the 4-layer probe was sometimes fine, sometimes not | The probe was changed to half the model's depth (measured stable). The way around idle slow-down is already built into the engine (`stay_warm`: keep the chip busy only when idle, no burden during continuous work, the cost being power); another is to change the approach so devices don't sit idle (the guessing side guesses nonstop). The cause for the shallow probe must be checked again when the machine has no other work |
| 22 | The tolerance test needs to hold a 64-bit reference, so large models can't be tested | Current state (my approach). **Done on 2026-11-26**: the reference is now computed layer by layer, with only one layer in memory at a time; on 0.5B it agrees with computing the whole model at once | — | What is left: not yet actually run on 7B or 14B; it is slow, and how slow hasn't been measured |
| 23 | The MLX engine can't train; the PyTorch engine can't merge several jobs into one batch | Current state (our own engines aren't written that far yet), not a wall | — | Write them |
| 24 | Devices behind a router can't be reached | Current state. **Half done on 2026-11-26**: devices can connect out to the meeting point, actually run | — | What is left: two devices both behind routers still can't reach each other (can't hand over intermediate results directly) and must be relayed through the meeting point; opening the meeting point to the outside must be declared as a service; waiting connections have no keepalive, and routers and mobile networks quietly drop idle connections; it hasn't run on that kind of network |
| 25 | Different engines computing the same model won't be bit-identical, so only tolerance can be measured | Partly mathematics (floating point rounds at every step, a different order of addition gives a different result; functions like exp and sin are implemented differently by each), partly current state (current models and engines are all written in floating point). **Measured on 2026-11-26**: with whole numbers stored in 32-bit floating point and every sum below 2^24, four engines (counting only two independent implementations of matrix multiplication) on two machines were bit-identical, and a single multiplication took about as long as with real numbers; the speed of the whole chain wasn't compared, so no conclusion; exp, summation, normalization and the current 4-bit weights (each group with a real-number scale) differed | Both machines are Apple chips, another vendor's graphics card wasn't tried; whether answers are good after the model becomes all whole-number wasn't measured by us. The literature has reached the same hash across vendors (0.6B, a single unreproduced result), see the report | **How much answers drop was measured the same day** (0.5B): whole numbers themselves cost almost no precision (with the same 8-bit weights and the rest floating point 0.94 / 1.99, all whole-number 1.09 / 2.19; multiple choice 239 against 234 correct out of 600), but the values entering multiplication need 16 bits and the residual stream 24 bits, and with 8-bit values the model breaks; 16 bits don't fit under 2^24, so values are split into two halves and multiplied twice (measured bit-identical). **The whole model was also run**: a specification was set where every step stays below 2^24, and 0.5B was run through it entirely in 32-bit floating point; numpy, PyTorch (processor and graphics chip) and MLX on two machines matched the specification at every intermediate step, and wrote the same words; the time was 4 to 5 times the usual algorithm (not optimized). What is left: measure CUDA once the PC is connected; models of 1B and above; 4-bit grouped weights; word-by-word reading that keeps state; speeding up. (All of these have been done since: see [cores.md](cores.md).) |
| 26 | The whole-number engine's weights take 4 bytes each while computing, so 4 bits saves no memory | Current state (an engine written with ordinary array operations has only floating point multiplication). **Measured on 2026-11-26**: stored in 1 byte and converted before multiplying, 1.2 to 1.8 times more; stored in half a byte and unpacked before multiplying, 7 to 10 times slower when writing word by word | Matrices of 0.5B size, one mini; memory use wasn't measured accurately | Write for each engine a kernel that multiplies packed whole-number weights directly (MLX with our own graphics chip program; PyTorch with its whole-number multiplication); until then, the whole-number version takes at least 1 byte per weight. (Done since in the whole-number engine: weights of 3 to 6 bits are multiplied as they are kept, see [cores.md](cores.md).) |
| 27 | Phones can't join | Almost all current state, not walls. Ours: the device program is Python, connections use a pre-shared key, the meeting point and the HTTP entry point listen only locally, the HTTP entry point isn't encrypted. The platforms': an iPhone in the background can't use the graphics chip and can't be woken by the network; a browser page freezes as soon as it goes to the background, and a tab's memory is very small; no phone engine exposes "run only certain layers". The only physical ones are heat (sustained computation drops 15% to 50%) and each round trip across devices | The literature plus our own numbers on the Mac (report); **nothing had run on a phone** when this was written. The same day a number needing no phone was measured: 0.5B guessing for 14B got 67% right (1.5B got 76%), writing twice as fast | First measure three numbers on a real phone (speed after heating up, round-trip time to the meeting point, where output differs with the same weights); then follow the report's stages: the source of requests → guessing ahead → a whole small model → checking → a few layers. (Done since: on 2026-11-29 a phone joined the pool with a device program written in Swift, see [joining.md](joining.md) and [measuring_on_a_phone.md](measuring_on_a_phone.md); the HTTP entry point can be encrypted, and other machines can reach the meeting point.) |
| 28 | Devices that don't know each other can see the intermediate values they compute, and intermediate values can be used to recover the input; checking results can only prove they were computed correctly, not that nobody peeked | Argued, but both assumptions describe today's hardware and cryptography (added 2026-11-29) | One, consumer devices have no confidential computing environment that can run models. Two, computing in encrypted form is several orders of magnitude slower (the second point is from memory, not checked) | Keep the first and last few layers on the asker's own device (lowers the risk, doesn't remove it); public pools take only non-sensitive work; look again once consumer hardware has confidential computing environments. The personal and small-team stages aren't affected, since devices are one's own or belong to people one knows. **2026-11-30**: shuffling the order was broken by attacks, and keeping the first and last layers locally doesn't stop recovery; masking that hands out only linear layers works but takes several seconds per word; the three paths and the numbers are in [privacy.md](privacy.md) |
| 29 | People who don't know each other can't be put in the same pool | Current state (the current design), not a wall (added 2026-11-29) | There is only one meeting point; there is no ledger. (When this was written, the meeting point also trusted the names devices report about themselves, and cross-machine traffic went only through ssh tunnels. Since 2026-11-30 each machine has a credential of its own, and the meeting point goes by that; machines now connect over Tailscale or the home network.) | One key per device; there can be several coordinators, each decision leaving a public record; points are issued only for results that pass checks; results are compared by hash along a whole-number line and spot-checked, and when two machines disagree a third recomputes only the first layer where they diverge. |
| 30 | Running work on a stranger's Mac is less isolated than on Windows: using Metal requires running natively on the host, so it can't be put entirely in a virtual machine as with Hyper-V (raised in the review of the monetization plan on 2026-11-29) | Current state (the operating system's and vendor's virtualization interfaces), not a wall per [settled]; not measured | Assumes the work is an arbitrary program. In this system devices run only our own engine, and what buyers send is weights and inputs (data), not programs, so what must be guarded against is the engine going wrong when reading malicious weights or inputs, a narrower scope than "running arbitrary containers" | Use the system's sandbox to limit which files the engine can read and write and which networks it can reach (no virtual machine needed); check whether Apple's virtualization interface lets a macOS guest's graphics chip run Metal inference, and how much slower; treat the places where the engine reads weights and inputs as untrusted input. |

**Addition on 2026-11-26: the rules, contracts and current design this project set for itself, like operating systems and model architecture, count only as current state.** Rows 15 to 24 are things I called "can't be done", "doesn't pay" and "can only" in my reports that day, classified only afterwards. None of them is an argued limit. The project's scope has no set limits (the maintainer's own words: "this project's scope is very large, with no plan to set limits, because the vision is big"), so when meeting a limit of this kind, what to do is research how to change it, not narrow the design around it.

Addition on 2026-11-25, related to rows 5 and 12: MLX's own distributed module lists four communication backends, one going over an ordinary network and one NVIDIA's. Whether Mac and NVIDIA machines can join the same group through it hasn't been tried; until it is, these two rows stay as they are.

Addition on 2026-11-25, measured by others, related to rows 1, 5 and 12. The sources are the documentation of two projects, omarchy-cluster and omarchy-mlx (the same author; read only through an extraction tool; the numbers are the author's own measurements, not checked):

- It lays a model out by layer across several Macs, and machines with macOS (Metal) and Linux (Vulkan) can be in the same ring. This differs from the earlier note that "different builds of MLX can't join each other", so row 12 looks more like current state than a limit.
- Over wired or Thunderbolt connections, the reported cost of handing each word over between machines is under 0.5 milliseconds. Row 5's "cross-machine round trips counted in milliseconds" can be an order of magnitude lower on a good connection.
- A model that fits on a single machine is still slower when split: 68 words per second on a single machine, 46 to 52 split into 26 layers plus 1, and only 6 to 10 split evenly into 14 plus 13. So row 1 also holds on others' machines, and how many layers the slow machine gets matters a great deal.
- Its MLX backend can also drive NVIDIA graphics cards (on Linux, unofficially supported).

There is also a category that isn't a wall: "nobody has put the three axes into the same decision", "no explicit guarantee of being no slower than a single machine was found", "no system for home clusters that chooses the form of cooperation automatically was found". These are all **not found**, each resting on only one to six queries, and they mark room for work.

From now on, every new wall met is added to this table, kind first, then content. Nothing without an argument is called a limit; anything coming from the operating system or model architecture is classified as current state.

## What this draft hasn't decided

| Matter | Which component it affects |
| --- | --- |
| When both machines can hold the model, which form of cooperation interactive requests use, and how the helper's output is delivered (held back, sent directly or taken over) | Dispatch, execution coordination |
| What the main line pays when the table changes | Placement |
| When several kinds of work are present at once, whether guarantees hold for each separately or overall | Dispatch, reconciliation |
| Whether the first version does only inference | All |
| Which cuts the first version supports | Unit contract, execution coordination |
| Which machine runs the entry, placement, dispatch, execution coordination and reconciliation. [assumption] The one that is always on | All |
| Quality-level tests and thresholds | Reconciliation |
| How to confirm in training that it is no slower than a single machine (no approach for now) | Reconciliation |
| What the leeway of training's probabilistic guarantee is; what tests and thresholds the target quality uses | Entry, reconciliation |
| When people who don't know each other use it together, how each of results, process and privacy is done (spot-check rate, arbitration, coordinators that needn't be trusted, device identity) | Entry, dispatch, reconciliation, device agent |

## Relation to the unit contract

[unit-contract.md](unit-contract.md) has been rewritten along this architecture: the formats of the three nouns, seven operations, four kinds of handover, what each of the two equivalence levels checks, the fields of the capability description. The contract decides none of the items in the table above; it only defines everything that each possibility may need.

## Which component comes before which

This isn't a schedule, only dependencies:

- The **unit contract** comes first, because every component reads it.
- **Device agents** and **measurement** next. Without a capability description, placement and dispatch have nothing to work with.
- The decision logic of **placement** and **dispatch** can be written alongside those two, tested first in the simulator with fake numbers.
- **Execution coordination** waits until device agents can run and at least one form of cooperation is settled.
- **Reconciliation** and the **entry** come last.
