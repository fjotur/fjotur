[中文](unit-contract.zh-TW.md)

# Unit contract (draft)

Status: draft, rewritten on 2026-11-24 following [architecture.md](architecture.md). Extended to all computations on 2026-11-30 (see the next section, "Extending to all computations", [proposed], following [structure.md](structure.md); the maintainer agrees with the direction but has not read the clauses yet).

Each clause is marked with its standing:

- [Decided] The maintainer has decided it.
- [Assumed] An answer used for now until it is decided.
- [Proposed] A design this draft puts forward. **All field names and formats are [proposed]**; this is not repeated below for each one. On 2026-11-24 the maintainer read the whole document and broadly agreed, so they are the version in use now: work can follow them, and they change when measurement or implementation shows otherwise. This is not a clause-by-clause confirmation.

Every place that says "cannot be done" points to a row of "Walls hit" in the architecture document, or says right there what kind of grounds it rests on.

## Extending to all computations

[Proposed] (2026-11-30) This contract was first written for LLMs, with three nouns: model chunk, work chunk, slot. After the extension, the three things that are cut apart and can each be put in a different place are:

| Noun | What it is | Kinds in this contract |
| --- | --- | --- |
| **Operator chunk** | How to compute: a computing procedure | **Model chunk** (the "Model chunks" section below, a part of an LLM's weights); **environment** (the Python environment someone else's program needs, see "Environments") |
| **Operand chunk** | What to compute: the data to compute on, and the data computed | **Immutable**: identified by the hash of its content (prompts, files, a tar of code, the output of a job); **changing**: bound to a job, a version of an operator chunk, and a position (the state after reading a prompt) |
| **Slot** | Where to compute: a share of resources on one device | See "Slots" |

A **work chunk** binds them together: one operator chunk, some operand chunks, parameters, and the agreement on outputs. A work chunk is **not bound to a slot**; which slot it runs in is a matter for one **attempt**.

Where the sections below say "model chunk", they mean the LLM kind of operator chunk; clauses added or changed by the extension are marked "(extension)" in each section. How the code is divided (shared services,
one set of plugins for each kind of computation) is not in this contract; see [structure.md](structure.md).

## What this contract is for

The system does not rewrite one unified computing framework. Each device runs in its own fastest native environment (MLX on the Mac, CUDA on the PC, llama.cpp and so on). The contract fixes what the things exchanged between the components look like:

- The format of the three nouns: model chunk, work chunk, slot.
- Which operations a device agent must support.
- What each kind of handoff between work chunks must carry.
- What each of the two levels of equivalence must check.
- The format of the capability description (it is another kind of data in the architecture, and its format is fixed here too).

As long as both sides keep to the contract, placement and dispatch do not need to know what engine runs inside a device.

This contract **does not decide**: which ways of cutting the first version supports, which form of cooperation interactive requests use, or how a helper's output is delivered. It only defines each thing that might be needed.

## Model chunks

[Decided] A model chunk is a part of a model that can be loaded on its own, and it carries a version.

A model chunk is identified by these five things (`chunk_ref`):

| Field | Meaning |
| --- | --- |
| `weights` | Where the weights come from |
| `part` | Which part. Writing only from which layer to which layer is not enough: the table that turns tokens into the first layer's input, and the layer that turns the last layer into scores, are both outside the layers, and in many models the two share the same weights. So it is written as four things: from which layer, to which layer, whether it includes the table that reads tokens, and whether it includes the layer that computes scores (rewritten on 2026-11-25 following the implementation; not decided yet) |
| `quantization` | How it is quantized |
| `compute_dtype` | The compute precision |
| `version` | The version. Fixed during inference; during training, a new one each time an update is applied. The optimizer's state belongs to the same version |

The small model that does the guessing is not a special kind; it is just a model chunk with another `weights`.

Two copies are "two copies of the same model chunk" only when all five are the same. This definition affects equivalence (see "Equivalence").

"Whether it can be written" is not a property of the model chunk itself but of each copy on the assignment table: [decided] only one copy of the same model chunk can be written at a time.

## Environments

[Proposed] (extension) The operator chunk that is someone else's program. The system does not understand its content, so it cannot be cut apart.

| Field | Meaning |
| --- | --- |
| `python` | The Python version |
| `pyproject_sha256`, `lock_sha256` | The hashes of `pyproject.toml` and `uv.lock`. Both are needed: `uv.lock` alone cannot build the environment (tested on 2026-11-30) |

Two copies with the three the same are the same environment. **The platform is not included**: the same environment built once on the mini and once on the PC is the same operator chunk in the disk cache of two machines; whether the results the two compute can
stand in for each other is a question of equivalence (see "Evidence of equivalence"), not of identity. **The code is not included**: the code is one operand chunk (a tar) of each job, so changing a few lines does not rebuild the environment.

Once a model chunk is put in a slot, it keeps taking memory; once an environment is built, it stays on that machine's disk, several slots can share it, and it takes memory only while running. The reference count of an environment is kept in the host agent's disk accounts,
so unloading one slot does not delete an environment others still use.

## Slots

A slot is a place on a device that can hold model chunks and take work chunks.

| Field | Meaning |
| --- | --- |
| `name` | The identifier, unique in its device's table (the records further down refer to it as `slot_id`) |
| `memory_bytes` | The memory allowance |
| `max_concurrency` | How many work chunks it can take at once |
| `chunks` | Which model chunks are in this slot |
| `writable` | Which of those chunks decide here what updates they take (training); of all the copies of a chunk, only one may be writable |
| `room` | How many positions one job in this slot may fill, its prompt and what it writes together; left out, the device's own default |
| `batch` | [Proposed] (added 2026-11-25, not decided yet) Whether the several jobs generating in this slot share each computation. Turned on, the whole slot writes more tokens per second, each job is slower on its own, and a job's scores differ slightly depending on "who it is computed with this time". Off by default |
| `isolation` | How far compute is kept apart: `none` (sharing compute and memory read speed), `compute` (separate compute cores, memory read speed still shared), `full` |
| `pools` | (extension) Which **physical resource pools** this slot takes resources from: on the Mac the processor and the graphics chip share one memory (one pool); on the PC, system memory and graphics card memory are one pool each; the cores are one pool; the disk is one pool. Reservations and charges are counted per pool |
| `reach` | (extension) What the things computed in this slot can reach: `ours` (the engine we wrote, which touches only its weights), `sandboxed` (someone else's program, which can only write its own job folder; not built yet: every program runs `unconfined` today), `unconfined` (someone else's program, which can reach this machine; only for the maintainer's own projects on the allow list) |

On the two current test machines, `isolation` is `none` on both. This is a limit of the test bench; the grounds and the way around it are in row 4 of "Walls hit" in the architecture document.

**Slots are drawn by placement and written on the assignment table, not in the capability description.** The device agent only reports how much memory the machine has in all and up to which level of isolation it supports; measurement measures the numbers for "this model chunk on this device", without assuming how the slots are divided. Placement reads these numbers and decides how many slots a device is split into and how much allowance each gets. That way, nothing placement has to decide appears among its own inputs.

## Work chunks

A work chunk is a piece of work that can be handed to someone else and has a clear output when done.

### No side effects

A work chunk is "input goes in, output comes out", and changes nothing. Tool calls, file reads and writes, and outside connections are all outside the work chunk: the model outputting "I want to call some tool" counts as output; actually making the call does not.

This is what makes "doing the same work chunk in two slots and throwing one away" possible: doing it once or twice must give the same result.

[Proposed] (extension) An LLM work chunk is computed by the engine we wrote, which can keep to this; someone else's program may not. So for `program` it is split into three separate questions:

- **Can it be run again**: it reads only fixed inputs in the store, and writes the output folder of each attempt.
- **Can two copies run at once**: it must be possible to run it again first, the two copies share nothing writable, and the slot is `sandboxed`.
- **Which copy is used**: the run coordination decides once; outward actions such as sending mail happen only after a copy is chosen, and only once.

Writing only its own folder does not mean it has no side effects (a command may still connect outside); having no side effects does not mean the result is reproducible either (training with different weights each time). When the slot is `unconfined`,
`program` does not run two copies at once and is not spot-checked; it is only run again when it fails.

[Proposed] Training also keeps to this. The work chunk that computes an update only **hands back** an update and does not change the model chunk; **applying** the update to the model chunk is a separate operation, done only by the copy that can be written (see "Operations"). That way, when an update a helper computed is thrown away, nothing has been changed.

### Identifiers

Originally one `unit_id` was shared by all copies. Now one job is cut into several work chunks, and a work chunk may be done once in each of several slots, so three levels are needed:

| Field | Meaning |
| --- | --- |
| `job_id` | One job sent by a user. Given by the entry point |
| `chunk_id` | One work chunk within this job. Given by dispatch |
| `attempt` | The copy of this work chunk on one slot. (extension) Each start has **its own number**, and is no longer identified by `chunk_id` plus `slot_id`: when retrying on the same slot, a late report from the old attempt does not overwrite the new one. A work chunk can have only one copy on a slot at a time |

Each work chunk also carries:

| Field | Meaning |
| --- | --- |
| `chunk_ref` | Which model chunk to use (extension: which operator chunk) |
| `operands` | (extension) The operand chunks to compute on: immutable ones identified by hash, or "some output of some job" (one not computed yet is replaced by its hash once that job's result is accepted) |
| `outputs` | (extension) The agreement on outputs: the size limit of each output, and how it is delivered (see the file row in "Handoffs") |
| `class` | `interactive`, `batch` or `training`. Inherited from the job it belongs to |
| `equivalence` | `distribution` or `quality`. Inherited from the job it belongs to; training is always `quality` [decided] |
| `kind` | Which kind of work chunk this is (see the table below) |
| `budget` | The most this work chunk does (a limit on output length, or the number of training steps). Puts a limit on wasted work |

### Kinds

[Assumed] The table below lists every kind we can think of. The "How detailed" column says how far this draft defines it; which kinds the first version actually supports is not decided, and this table does not stand for a decision.

| `kind` | Input | Output | How detailed |
| --- | --- | --- | --- |
| `request` | A complete inference request | The complete answer | Has a format (see below) |
| `continue` | A request, plus the text written so far | The rest of the answer | Works on MLX (using the model directly, not through a server's interface); whether the two native servers' interfaces support it still has to be tested |
| `prefill` | A prompt | The state left after reading the prompt | Works on MLX: one set of keys and values per layer, the number of tokens read, and the first token chosen when reading ends; not tried across engines |
| `layers` | An intermediate result | The intermediate result after these layers | Works on MLX: an array plus its shape and number type; the cross-engine format is not decided yet |
| `verify` | The tokens to read plus a guess | How many tokens the guess got right, and the next token | Works on MLX, all of it text |
| `train_step` | A batch of data (or several batches for several steps in a row), plus some version of the model chunk | An update | A one-step version works on the PyTorch engine (2026-11-26); several steps in a row does not |
| `evaluate` | A set of test data, plus some version of the model chunk | A score | Works: the average loss at each position, see the same section |
| `program` | (extension) An environment, code and input files (operand chunks), a command | Output files | Works on the driver and on other machines' program units (`job/`), as many at once as the threads and memory lent have room for; for the fields see `command` in [job-contract.md](job-contract.md) |

"Only a shape" means: what the input and output are is known, but no format is fixed. For the reason, see "Handoffs".

### The format of `request` and `continue`

Input and output use a subset of the OpenAI-compatible chat completions format, without inventing another. The servers of both llama.cpp and mlx-lm offer this interface (`/v1/chat/completions`, including streaming), so the native servers on both sides can be used directly to do the work.

`continue` needs the engine to be able to go on writing from "an answer already half written". How each of these two servers supports it, and whether what it writes on matches writing it all in one go, has not been checked; it has to be tested when writing the device agent.

## Classes of work and guarantees

[Decided]

| `class` | Guarantee |
| --- | --- |
| `interactive` | No request may finish later than it would when "the fastest feasible single machine handles the same requests alone" |
| `batch` | The average finish time of the whole batch is no longer than on the fastest feasible single machine |
| `training` | The time to reach the target quality, a guarantee in probability; how much slack is not decided yet |

The single-machine baseline used for comparison keeps to the same level of equivalence as the system [decided].

The training guarantee is written in probability; that is how the proposal writes it, the reason being that training is random, so the same setup run twice reaches the target at different times. This is a reasoned guess, not a limit with an argument; whether a stronger guarantee is possible has not been checked.

## Handoffs

What is handed between work chunks depends on where the cut is.

| What is handed over | Appears in | Size | Relation to the engine | Format |
| --- | --- | --- | --- | --- |
| Text | Between `request` and `continue` | Smallest | Not tried across engines yet | Has one: the chat completions messages. The cut point cannot be anywhere: tests found that at about 5% of the positions in Chinese answers, cutting there and turning it into text and back changes it, so the cut must be at a safe position, or token ids are passed instead |
| Intermediate result | Between `layers` | Number of tokens × model width × bytes per number. Large on the pass that reads the prompt, small for each token after that, and each token needs one round trip | Both sides must agree on the definition of "the output of layer n" | Grounded on MLX, not decided across engines |
| State after reading the prompt | Between `prefill` and generation | Number of tokens × number of layers × bytes per token per layer (12,288 bytes per token for the small test model) | Between MLX processes it is a file in a standard format; handing it to another engine has not been tried | Grounded on MLX |
| Update | Between `train_step` and applying | Before compression, the same order of magnitude as the model chunk | Both sides must lay out the weights the same way | Not decided |
| Files | (extension) The inputs and outputs of `program` | Hundreds of MB to 10 GB | Unrelated to the engine | Kept by hash in the **store** (one per machine, recording which machines hold each hash, which jobs pin it, and the disk quota), moved to the machine when needed and checked against the hash after moving. Outputs are delivered in three ways: small ones (within 16 MB) are brought back directly; ones the caller wants are moved back to the receiving machine and count as done only once checked; intermediate products stay on the machine that made them, and when that is a borrowed machine another copy is kept on a machine that stays on. Files are not expired by `valid_until`; they are cleared by pins and quota |

The last three have no fixed format because there are no grounds for one: their format depends on what the engines can actually give, and fixing it before measuring would be a guess. But placement and dispatch need to know three things about each kind of handoff to make decisions, so these three fields are fixed first, filled into the capability description by measurement:

| Field | Meaning |
| --- | --- |
| `bytes` | How much this handoff has to move |
| `producers` and `consumers` | Which engines can give it, and which can take it |
| `valid_until` | When this thing expires. For example, an intermediate result is valid only while that request is still running. An update is computed on some version; whether it can still be used on a newer version is decided by the form of cooperation (doing it in sync at every step takes only updates of the same version; a helper that does several steps before handing back takes older versions), and the contract only requires the update to carry which version it was computed on |

## Operations

A device agent must support the operations below. On 2026-11-25 the device agent was implemented (`src/fjotur/`), and the implementation added three that were not in the table: **export state**, **import state** (the state a job left on a model chunk, by layer number, moved elsewhere to carry on), and **forget a job** (free the memory it takes). These three are not decided yet. "Apply an update" works on the PyTorch engine; an engine that does not train reports a clear error.

Later one more was added: **hand to the next device**. A device that has computed some layers can hand the intermediate result straight to the next device on the list, without going back to the side that gave the command. This is not decided yet either.

The size of a load was changed to "how much more it takes": layers shared by two model chunks of the same model count only once, so moving the cut point by two layers takes only two more layers' worth of memory. For the same reason, **a row of the assignment table no longer says how much memory each model chunk needs** (when shared, sizes cannot be added up); instead the device answers "how much these model chunks need together".

The capability description has to change too: it used to say "tokens per second for each model chunk on each device". What placement actually needs are four finer things: how long each layer takes, the fixed cost of each pass, how long computing the scores takes, and the bandwidth and round-trip time between each pair of devices. With these four, the speed of any way of cutting can be computed, without measuring each way separately. This has not been put into the table above yet.

Each pass gained two fields: the "expected position" in the request (how many tokens the other side should have read) and the "current position" in the reply. If they do not match, it is refused, so that when a reply is lost on the way, resending it is not counted at the wrong place.

As of 2026-11-25, the things added or rewritten after the maintainer read the contract, which he has not seen yet, are (plus: the expected and current positions of a pass, the whole transport layer, "forget a job" being able to stop it at the same time, the new operation "wait until this job has nothing running on this device", and a set of "stop once written" tokens that can be given when generating): the four fields of `part`, export state, import state, forget a job (which can target just one model chunk), hand to the next device, slots not saying the size of each model chunk, and the device reporting "how much it takes in all now" and "how much these chunks need together".

Placement now decides, besides the main line, who acts as a helper (each device the main line does not use that can hold the whole model) and how many seats each has (the number of seats is given for now); this is not decided yet either.

The capability description now has real data and a file format (`src/fjotur/capability.py`), [proposed], not decided yet. It takes only the few items someone currently writes and someone reads: the time per layer, the model size, the concurrency curve, the connections, the cost of guessing, each device's numerics on a model with the result of its tolerance test, and the build fingerprint of the process that was measured; each entry records its source (when, whether the machine was steady, measured or filled in by hand). The other fields in this section's table are not there yet. The device also gained an operation: measuring its own concurrency curve (across a connection, the other end cannot measure it accurately).

The concurrency curve of the capability description (`decode_tps_at`) is [proposed] to become two: one for running each job side by side in a slot of its own, and one for batching; the results of the two are different in nature (the former does not change at all), and one cannot stand in for the other. The first set was measured on 2026-11-25; not decided yet.

One rule about slots changed (said to be done on 2026-11-25): **the same model chunk can be put in several slots**, the weights take only one copy of memory, and jobs each run side by side in a slot. The exception is a slot with batching turned on, whose model chunk cannot be in another slot at the same time. So the engine's operation changed to "which model chunks are in each slot", and computing once and generating gained one more argument saying which slot this job is in.

The device gained one more operation, not decided yet: **hand a job's state straight to another device** (the name can change). The side that gave the command does not handle it.

Two more things are not decided yet either: the class of work (interactive, batch) is now passed to dispatch, and dispatch uses it to decide whether a batch job lets the small model guess first; placement can open one more slot on the main line's device for the small guessing model.

The engine gained an operation, [proposed], not decided yet: the device agent tells the engine "which model chunks can be computed together" (one group per slot). Before this, the work of different slots was actually computed in turns inside the engine.

With the `batch` column added to slots, one original sentence has to change, [proposed]: where sampling says "which token is chosen depends only on the seed and the position, not on what else the device is doing at the same time". In a batching slot this is not fully true: the random numbers still depend only on the seed and the position, but the scores differ by 0.06 to 0.16 depending on who else is in the same batch, and when two tokens are nearly tied the result may differ. Slots that do not batch are not affected.

The implementation also made a choice, [proposed]: with sampling, the random number used at each position depends only on "this job's seed" and "which token this is". This way, split and unsplit runs can be compared token by token, but it changes what "the same" means with sampling, and each job needs its own seed. When moving state, the source is checked to be the same model chunk (weights, quantization, precision, version), and it is refused if not.

| Operation | Given by | Description | Counterpart in the simulator |
| --- | --- | --- | --- |
| Load | Placement | Put a model chunk in a slot | Join |
| Unload | Placement | Take it out and free the memory | None |
| Start | Run coordination | Start a work chunk on a slot | `Start` |
| Cancel | Run coordination | Stop the copy of a work chunk on this slot | `Cancel` |
| Report | Sent by the device agent on its own | Write this device's current state into the live part of the capability description. Placement and dispatch read only that data and do not ask devices directly | The view the policy sees after each event |
| Settle | Automatic | After a work chunk ends (done or cancelled), report what it actually used, written into the observation records | `SimResult.devices` |
| Apply an update | Run coordination | Apply an update to a model chunk, producing a new version. Whether an update is taken is decided only by the copy that can be written | None |
| Rewind | Run coordination | Take a work chunk's cache back some tokens. After a wrong guess both sides must do it; found to be needed when doing "guess and check". Added 2026-11-25, not decided yet | None |

How the read-only copies keep up with a new version can be done in two ways, and the form of cooperation decides which: placement gives a "load" for the new version (moving the whole model chunk, slow), or run coordination sends the same update the writable copy has already taken to them to follow (moving one update). The latter does not break "only one copy can be written": the read-only copies do not decide what to take; they only follow along.

### Cancelling

"Do two copies, throw one away" and "taking over" both rely on cancelling, so it is specified in the most detail.

1. **It can be sent more than once.** Sending cancel again for a copy already cancelled or already done is not an error.
2. **Only one result is delivered.** Run coordination makes sure only one output of a work chunk is used. The device agent does not need to know that there is another copy on another slot.
3. **What is freed.** After cancelling, the run position the work chunk took is given up. The model chunk stays in memory.
4. **What happens to what was already computed.** For the cancelled copy, output already sent stays with run coordination and can be used for a handoff. Intermediate state not yet sent stays on the device until run coordination says to throw it away or it expires on its own (`valid_until`). Whether to carry on with these is decided when dispatch chooses the form of cooperation; the contract does not fix it. The old version said "always thrown away, cannot be taken over", and that has been changed.
5. **How long cancelling takes is measured.** It is recorded in the capability description. The simulator assumes cancelling is instant; whether that holds is answered by tests.

The documents of the two native servers were checked, and neither was seen to say whether a request being generated stops when the client disconnects or cancels (the llama.cpp one is long; only about the first 30% was read in the original, the rest as a summary, so it cannot be ruled out that it is written later on). This is "not found", not "does not stop". Whatever the documents say, it has to be tested when writing the device agent, and the contract does not assume it stops.

## How a helper's output is delivered when output is sent while generating

This section applies to one case only: the same model chunk has a copy in each of two slots, and either side can do the same interactive request. When the model does not fit on one of the devices, this question does not arise.

Real interactive requests are sent out while they are generated. The output of the two copies is not guaranteed to be the same word for word, so once one copy's content has reached the user, it cannot be disowned. The moment the first token reaches the user is called the **delivery point**.

When the helper computes content, there are three rules. Which one to choose is not decided yet; the contract has room for all three.

| | Hold | Send straight | Take over |
| --- | --- | --- | --- |
| How | The helper's output is kept first. If it finishes the whole answer before the request's turn comes on the fast machine, it is handed over at once; otherwise it is cancelled, and the fast machine does it as usual | The helper sends the first token to the user as soon as it computes it, and after that the answer comes only from the helper | The helper's tokens are sent to the user first; when the fast machine is free, it reads these tokens and goes on writing, and the helper stops |
| Work chunks used | Two `request`s | One `request` | The helper does `request`, the fast machine does `continue` |
| Time to first token | No later than a single machine | Earlier than a single machine | Earlier than a single machine |
| Time to finish | No later than a single machine | May be later than a single machine: the helper generates slowly, and a long answer can drag past when the single machine would have finished | Depends on whether the fast machine reads those tokens faster than it writes its own. Measured on a single machine: about 12 times faster for 1.5B, about 8.5 times for 14B, about 7 times for 32B; not measured across machines |
| What the per-request guarantee rests on | The method itself. This is the one the simulator verified | Nothing | A condition that can be measured |
| What the user sees | When the helper wins, the answer appears as a whole block | Appears token by token | Appears token by token, the speed changes partway |
| What equivalence requires | The two copies must be equivalent (see below) | None | The two copies must be equivalent, because the fast machine goes on from the helper's tokens |

[Proposed] The "hold" that was implemented (2026-11-25, `hedged`) decides at the moment "before the fast machine writes its first token", not "before the request's turn comes on the fast machine" as the table above says. The two give the same guarantee (neither the first token nor the last token is later than a single machine), and the former gives the helper some more time: the stretch while the fast machine reads the prompt.

[Assumed] Until it is decided, the examples in the simulation and the documents use "hold", because it is the only one verified. "With hold, the first token is not later than a single machine either" is a reasoned guess; the simulator does not simulate the first token.

## Equivalence: what each of the two levels must check

[Decided] Equivalence has two levels, and neither requires the output to be the same word for word. Each job declares which level it keeps to; training keeps only to the quality level.

The background to not requiring word-for-word sameness: published measurements show that even NVIDIA against NVIDIA, a sizable share of outputs diverge; on the same machine, output can also differ with the number of requests running at once. This comes from "what others measured" plus the order of operations, and is not a limit in principle (row 6 of "Walls hit" in the architecture document).

### Same distribution

Meaning: the probability distribution of each token matches the original model; the actual tokens may differ.

What to check depends on how the helper's work is used:

| How the helper's work is used | What to check |
| --- | --- |
| Used only after the target model checks it (guess and check) | Nothing is required of the helper. The helper can use any model, engine or quantization, because whether something is used depends only on the target model's own distribution; a poor helper only lowers the share of guesses that hit. This follows from the structure of the algorithm; no paper was found that explicitly verifies the cross-engine case |
| Used directly without checking (two copies doing the same request, taking over, splitting by layer) | Both sides must be the same model chunk: `weights`, `quantization`, `compute_dtype` and `version` all the same. Across engines, they must also pass the tolerance test below |

**The second case has a consequence: the two machines in effect have to run the same engine, or both run weights that are not quantized.** As far as I understand (not checked one by one yet; a reasoned guess), MLX's 4-bit and llama.cpp's GGUF Q4 are two different quantization methods, the weights they produce are different, and they do not count as the same model chunk. So the combination of the mini running MLX and the PC running llama.cpp cannot use each other's work without checking at the distribution level. Only these fit:

- Both use llama.cpp, loading the same GGUF file.
- Both use MLX, loading the same weights (the PC on MLX's CUDA backend, which phase 1a is to verify).
- Both run weights that are not quantized. The models that fit on the 12GB PC would be small.

This limit exists only in the one cell "distribution level, without checking". Guess and check is not limited by it, and neither is the quality level.

**How the prompt is read in pieces affects the numbers.** Tested (one small model, three prompt lengths, the same machine and the same engine): reading the prompt in one go, compared with "first reading up to the second-to-last token, then reading the last token", the scores differed by at most 0.05 to 0.11, and twice a different token was chosen where two tokens were nearly tied. With the cut point placed after the whole prompt is read, there is no such difference. So the baseline used for comparison must read in pieces the same way as the system; whether other approaches that keep state (taking over, caching) show the same thing has not been measured yet.

For requests with sampling (temperature above 0), whole-number engines write the same text from the same seed, on any device; across different floating point engines the two copies may differ. There such requests only require the two copies to use the same sampling settings; different output is allowed, because what the user gets is still a valid sample of the same model under the same settings.

### Evidence of equivalence

[Proposed] (extension) Whether two operator chunk copies (on which engine, on which platform) can stand in for each other is recorded as one of three states: **not compared, passed, failed**, plus how and when they were compared.
A declaration is not proof: `deterministic: across-devices` in the job contract is what the caller says, and nothing stands in across devices before being compared. The comparison itself is an action (the run side does it,
for example each of two machines does one copy and they are compared), and dispatch only reads the recorded result. LLMs are compared with the tolerance test below; when the output of a `program` is floating point, it is almost never bit-for-bit the same across platforms, so comparing hashes is not enough,
and the caller must give the way to compare (for example how much each number may differ).

### The tolerance test (needed only at the distribution level, across engines, without checking)

For a slot to declare that it and the same model chunk on another engine can use each other's work, it must pass a fixed set of tests:

1. A fixed set of inputs, covering short and long prompts.
2. Both sides use the same model chunk, with sampling turned off (taking the most likely token at each step).
3. Record three things:
   - The difference in logits at each step.
   - The position where the output first has a different token.
   - At the step where they diverge, the gap in probability between first and second place (when the gap is very small, the divergence is a harmless tie).
4. On the same device, do it once running alone and once running together with other work chunks. The two copies usually run at different concurrency, so this difference must be measured too.
5. Also run many times with sampling, and compare whether the distributions of the two sides' outputs match. There is a precedent for how: the baseline samples a few sets itself, the gap between sets is taken as the size of the random error, and then one looks at whether the method under test goes beyond this range.
   - Both sides must read the prompt in the same pieces, or what is measured is the difference in pieces (see above).
6. Engines that do `continue` are also tested: how much going on from partway differs from writing it all in one go.

The common reference precision goes up to float32 at most, because Metal does not support float64 (this is a fact of the test bench, from the previous round of searching, and was not checked again this time).

**Thresholds (added 2026-11-26):** the first three steps are implemented, and the thresholds use the [proposed] approach: no fixed numbers; instead, how far an independent reference implementation at the same precision is from a high-precision reference is the yardstick, and the one under test may be no more than 1.5 times that. The original explanation is kept below:

**The thresholds are not decided yet.** This draft deliberately writes no numbers: no formally published measurement of Metal against CUDA was found, and a threshold set off the cuff would mean nothing. The thresholds are to be filled in once the cross-engine error has been measured. Until then `numeric_profile.tolerance_suite` is empty, and using work across engines without checking can only be an experiment, not a guarantee that holds. The details and sources are in the RQ4 section of the literature search report.

### Quality within bounds

Meaning: no lower than a threshold on the given tests. Quantized versions, different models, and forms of cooperation that change the output (for example computing two adjacent layers at the same time) are all fine, as long as they pass the threshold.

What to check: a set of tests and a threshold. **Neither is decided yet.** The contract leaves room for them first:

| Field | Meaning |
| --- | --- |
| `quality_suite` | Which set of tests |
| `threshold` | The threshold |
| `measured` | The score this model chunk (or this form of cooperation) got on that set of tests, and when it was measured |

The single-machine baseline is also chosen with the same tests and threshold: the fastest single-machine setup within the threshold [decided].

The "target quality" of training is expressed with the same fields.

## Cost description

Dispatch relies on these numbers to predict how long a work chunk takes on a slot. Each field says where it comes from.

| Field | Unit | Source | Notes |
| --- | --- | --- | --- |
| `prompt_tokens` | tokens | Measurable (can be computed before sending) | Input length, which decides how long reading the prompt takes |
| `cached_tokens` | tokens | Reported by the device | The length of the prefix this slot already has cached |
| `output_tokens` | tokens | **Estimated** | Output length. Not known in advance; only an estimate and a range of uncertainty can be given, with `budget` as the upper limit |
| `chunk_ref` | | Declared | Decides which slots are feasible |
| `handoff_bytes` | bytes | Estimated | How much has to be handed on when done. 0 for `request` |
| `steps`, `batch_size` | | Declared | Used only by `train_step` |

The simulator simplifies the size of a work chunk into a single "amount of work". For a `request`, the amount of work is about the time to read the prompt plus the output length divided by the generation speed.

The estimate of output length is worth one more sentence. The simulation found that when the estimate has errors, policies that dispatch by prediction cannot keep the per-request guarantee; knowing nothing about the length is safer than guessing wrong. So the contract does not require anyone to provide an accurate output length.

## Capability description

This is another kind of data in the architecture, written by measurement, the device agent and reconciliation, and read by placement and dispatch. It has four parts.

### Devices

| Field | Meaning |
| --- | --- |
| `device` | Which device |
| `memory_bytes` | The total memory that can be given to the system |
| `isolation_supported` | Up to which level of isolation this device supports (see "Slots") |
| `engines` | Which engines are installed |
| `boundary` | `owned` or `borrowed` [decided: both are supported]. (extension) A borrowed slot taken back by its owner is recorded separately from a device disconnecting; taking back also has limits (how many times, how long the total wait, whether the deadline can still be met) |

### Each model chunk on each device (static; measured again only when settings change)

| Field | Meaning | Counterpart in the simulator |
| --- | --- | --- |
| `memory_bytes_needed` | How much memory loading it takes, and whether it relies on putting part of it in main memory. Whether it fits in a slot is judged from this | Whether `rates` has this model chunk; `LoadSpec.memory` |
| `prefill_tps` | The speed of reading the prompt (tokens per second) | Merged into `rates` |
| `decode_tps_at` | **Concurrency curve**: when this model chunk does n work chunks at once, the generation speed of each, measured up to the n this device can handle. When the model chunk is a few layers, it means the speed of one token passing through those layers. The slot's `max_concurrency` is chosen by placement within the range of this curve | `rates` times `speed_factor(n)`; `max_concurrency` |
| `load_seconds` | How long from not loaded to usable. When the files are not on this device's disk, the time to move them is added | `LoadSpec.seconds` (the old `join_cost`) |
| `load_interference` | How much things are slowed during loading, in two numbers: the speed factor of the work chunks running on this device, and the speed factor of other devices (1 means not affected). Which is actually the case is known only once measured | `LoadSpec.drag_self`, `LoadSpec.drag_others` (the old `join_drag` is the latter) |
| `cancel_seconds` | How long from cancelling until the position is given up | The simulator assumes 0 |
| `speed_monotone` | When there are fewer work chunks, none of them gets slower. Yes or no | The precondition of the per-request guarantee |
| `numeric_profile` | The engine, the compute precision, and which version of the tolerance test it passed | Decides whom it can use work from at the distribution level |
| `quality_profile` | See "Quality within bounds" | None |
| `train_step_seconds_at` | During training, how long one step takes at each batch size | None |
| `train_memory_bytes` | How much memory training takes | None |

The concurrency curve is the most important item. The simulation found that a single machine running its own concurrency can take most of the load, and a second machine helps only when the single machine is close to saturated; where the saturation point is is decided entirely by this curve.

`speed_monotone` needs explaining. The per-request guarantee relies on one property: when fewer work chunks run at once, each remaining one does not get slower. A server that waits to fill a batch before computing does not meet this. A device must report honestly; a slot holding a model chunk that reports "no" cannot be the main line for interactive requests.

### Effects on each other (static)

| Field | Meaning |
| --- | --- |
| `colocation_slowdown` | On the same device, each one's speed factor when two model chunks are busy at the same time. Measured once for each pair of model chunks to be placed together; must be measured when this device does not support isolation |
| `links` | Between each pair of devices: how long one round trip takes, and how much can be moved per second |
| `handoffs` | (one per device) The `bytes`, `producers`, `consumers` and `valid_until` of each kind of handoff on this device (see "Handoffs") |

`links` is a property of a pair of devices and belongs to neither, so it sits at the outermost level of the capability description, alongside the devices.

### The live part

| Field | Meaning | Counterpart in the simulator |
| --- | --- | --- |
| `loaded` | Which model chunks each slot on the assignment table actually has loaded now; which model chunks' files are on disk | None |
| `prepared` | (extension) The state of each operator chunk on each machine: not prepared, preparing, ready, failed (with the reason). Dispatch dispatches only to "ready" | None |
| `reserved` | (extension) The reservations in progress on each physical resource pool: which attempt, how much, and until when the lease runs. Returned only once the process has stopped | None |
| `running` | Which work chunks are being done now, and how far each has got | `ServerView.running` |
| `free_memory_bytes` | The memory available now | None |
| `device_room_bytes` | The most the device itself can hold (the card's total minus what other programs use), regardless of how much is lent; null when it cannot say | None |
| `device_room_by_context` | The same where jobs are to read long texts, for each model the unit has had open: weights' name → positions of text → bytes; null when the engine says no such thing | None |
| `owner_present` | Whether this device is now taken up by work the system does not manage, and what share is left available | `owner_load`, `available` |
| `measured_at` | When this live data was measured | The simulator assumes it is current |

As soon as the owner shows up, run coordination first wraps up the work chunks on this device, and then placement computes again. The simulator assumes detection is instant; `measured_at` lets the reading side know how old the data is.

### Example

A format for the device agent and measurement to compare against. All numbers are made up.

```json
{
  "devices": [
    {
      "device": "mini",
      "memory_bytes": 51539607552,
      "isolation_supported": "none",
      "engines": ["mlx", "llama.cpp"],
      "boundary": "owned",
      "static": [
        {
          "chunk_ref": {
            "weights": "example-org/example-model-8b",
            "part": "all",
            "quantization": "q4",
            "compute_dtype": "float16",
            "version": "base"
          },
          "memory_bytes_needed": {"bytes": 6442450944, "offload": false},
          "prefill_tps": 900.0,
          "decode_tps_at": {"1": 40.0, "2": 33.0, "4": 24.0, "8": 15.0},
          "load_seconds": 12.0,
          "load_interference": {"self": 0.8, "others": 1.0},
          "cancel_seconds": 0.05,
          "speed_monotone": true,
          "numeric_profile": {"engine": "mlx-metal", "tolerance_suite": null},
          "quality_profile": null,
          "train_step_seconds_at": null,
          "train_memory_bytes": null
        }
      ],
      "colocation_slowdown": [],
      "live": {
        "loaded": [{"slot_id": "mini/0", "chunk_ref_index": 0}],
        "running": [
          {"chunk_id": "j-0001/c-0", "slot_id": "mini/0", "output_tokens_so_far": 128}
        ],
        "free_memory_bytes": 21474836480,
        "owner_present": {"present": false, "available": 1.0},
        "measured_at": "2026-11-24T03:00:00Z"
      }
    }
  ],
  "links": [
    {"between": ["mini", "pc"], "round_trip_ms": 1.5, "bytes_per_second": 100000000}
  ]
}
```

## Preconditions for the guarantee to hold

**This table applies to one form of cooperation only: two slots each do one copy of a `request`, and the helper's work is used only once it has finished the whole answer ("hold").** It is the only one the simulator verified, and belongs to the "leave the main line alone" kind in the architecture document. For what the guarantees of other forms of cooperation rest on, see "Who is responsible for the guarantee" in the architecture document; their preconditions have no table yet.

| Precondition | Who is responsible | When it does not hold |
| --- | --- | --- |
| Work chunks have no side effects | The entry point (work sent in must meet it) | Two copies cannot be done |
| The main line's slot does the main line's work in order of arrival, at the concurrency it would use as a single machine | Dispatch | The per-request guarantee fails |
| The helper uses only capacity the main line is not using, and its copy is cancelled as soon as the main line's work gets its turn | Dispatch, run coordination | The main line's work is slowed down |
| When there are fewer work chunks, none gets slower (`speed_monotone`) | Reported by the device agent | This slot cannot be the main line for interactive requests |
| Cancelling is fast enough (`cancel_seconds` negligible compared with the request's length) | Reported by the device agent, tested | The delay of cancelling has to be counted in the guarantee; there is no model for it yet |
| The two copies are equivalent (the same model chunk; across engines, passing the tolerance test) | Checked by dispatch, spot-checked by reconciliation | These two slots cannot do the same distribution-level request |
| The helper does not take resources from the main line's device | Placement (the two slots are not on the same device, or `colocation_slowdown` is negligible) | No model for it yet |

## Comparison with the simulator

The simulator simulates two kinds of work chunk, `request` and `continue` (the latter being "taking over"), and the model chunks are always the whole model. The comparisons below are all within this range.

**Every field of `ServerSpec` can be filled from the capability description** (approximately: the simulator has only one speed for each kind of work, while the capability description separates reading the prompt from generating, and the ratio between the two differs on each device, so converting needs one combination of prompt and output length fixed first): `rates` comes from `memory_bytes_needed`, `prefill_tps` and `decode_tps_at["1"]`; a slot's `max_concurrency` and `memory` come from the assignment table (the simulator's `Slot`); `sharing` comes from `colocation_slowdown`; `speed_factor` comes from the ratio of each point of `decode_tps_at` to n = 1; `LoadSpec` comes from `memory_bytes_needed`, `load_seconds` and `load_interference`; `read_rates` comes from `prefill_tps` (the speed of reading again when taking over is the speed of reading the prompt; this is a reasoned guess and has to be confirmed by testing); `owner_load` comes from the live `owner_present`.

**The simulator's actions:** start, cancel, load and unload have operations of the same name; "join" is loading at once every model chunk this device can run; giving `resume_from` at start is `continue`; asking again on a timer is internal to dispatch.

**Where the "not accounted for" items listed in the simulator's report go here:**

| The simulator's assumption | In the contract |
| --- | --- |
| Cancelling is instant and free | `cancel_seconds`, tested |
| The helper does not take resources from other devices | The last row of the preconditions table, and `colocation_slowdown` |
| Work can join or leave a running batch instantly | `speed_monotone` covers part of it; the delay of joining a batch has no field, and whether to add one will be decided after testing |
| Detecting the owner is instant | `measured_at` |
| How much the owner is slowed is not measured | Outside the contract's scope; it belongs to the evaluation measures of the "borrowed" boundary |
| The progress of the cancelled copy is all lost | Cancelling, clause 4: it is kept now, and dispatch decides whether to use it. The simulator can already take over |
| Results are handed over only when the request is done | The section "How a helper's output is delivered" |
| Each work chunk's own cost of moving things | `handoff_bytes` and `handoffs` |

**What the simulator already has (extended on 2026-11-24):** model chunks must be loaded before use, memory allowances, loading and unloading, who is slowed during loading, taking over, the assignment table as data (written by placement, read by dispatch, with devices moving toward it), several slots on one device, and interchangeable ways for slots to slow each other.

**What the simulator does not have yet:** versions and writability on the assignment table, model chunks smaller than the whole model and splitting by layer, guess and check, handing over the state after reading the prompt, versions and updates (training), and the transfer time of the handoffs themselves. When the decision logic of placement and dispatch needs these, the simulator has to be extended again.

## What this contract does not cover

- How devices are discovered, and how the components connect to each other.
- The format of the assignment table. To be fixed when placement goes further.

The format of the observation records, [proposed] (set when reconciliation work began on 2026-11-25, not decided yet). There are two kinds, both raw records with no judgment in them:

| Who writes | What one entry is | Fields |
| --- | --- | --- |
| The device agent (settling) | One work chunk | Work chunk number, job name, kind (writing tokens after reading the prompt, or one pass), start and end (on this device's own clock), outcome (done, cancelled, failed), how many tokens handed over, how many tokens read, when the first token came out, sequence number |
| The entry point | One request | Job name, model, class, equivalence level, how many prompt tokens, arrival, first text, end (on the entry point's clock), how many tokens written, whether a helper answered it, outcome |

The name of the helper's copy of a job is the original name plus `/helper`, and reconciliation uses this to join the two sides' settlements to the same request. Times from different clocks cannot be compared with each other.
- The actual format of the three kinds of handoff: intermediate results, the state after reading the prompt, and updates (see "Handoffs").
- Where training checkpoints are kept, and how often they are saved.

## Neighboring existing work

What is new in this contract is that it is not bound to the same code: the two ends can be completely independent implementations. The search found no project that fixes a contract at the inputs and outputs of a unit of work plus a numerical tolerance; existing approaches are all bound to the same intermediate representation, the same protocol version or the same build. This is "not found", and stands only for the queries made. The neighboring work to compare with (ONNX's backend conformance tests, cross-backend differential testing, cross-engine interoperability of the KV cache, cross-vendor collective communication) and how well each was checked are in the "Four claims of contribution" section of the literature search report. No published standard for device capability descriptors was found.
