[中文](simulator.zh-TW.md)

# Queue simulator (fjotur_sim)

Used to check dispatch policies and the guarantee "never slower than the fastest single machine" before touching hardware. The code is in `src/fjotur_sim/` and uses only the Python standard library.

## How to run it

```bash
uv run pytest
```

```bash
uv run python -m fjotur_sim.experiments
```

The second command runs all thirteen experiments, writes the results together with the settings and random seeds to `results/sim/<name>.json`, and prints tables in the terminal. To run only some of them, add their names after it, for example `guarantee noise`. When there were ten, running them all took about seven to eight minutes on one core.

## Model

- **Job**: arrival time, class, amount of work, and which model chunk it needs (`chunk`; if not given, the class name is used). The class decides which guarantee it is held to; the model chunk decides which devices can do it. The amount of work belongs to the job itself, not to the device that runs it, so two policies can be compared job by job on the same jobs.
- **Device (ServerSpec)**:
  - `rates`: the speed for each model chunk (how much work it completes per second when running alone). A model chunk not listed can't run on this device at all.
  - `max_concurrency` and `speed_factor(n)`: when n jobs run at once, each job's speed is multiplied by `speed_factor(n)`.
  - `join_cost`: seconds from deciding to join to being usable.
  - `owner_load`: load the system doesn't control (the owner using this machine, resident services). A series of (time, share); from that time on, the system's work only gets that share of the speed.
  - `join_drag`: while this device warms up, the speed of other devices is multiplied by this value. 1 means joining disturbs no one; 0 means everything pauses (for example when the pipeline must be split again).
  - `memory`, `load`, `initially_loaded`: how much memory this device has; how much memory each model chunk takes to load, how many seconds it takes, and whom it slows down while loading (`LoadSpec`); which are already loaded at the start. Without `memory`, memory is not simulated.
  - `read_rates`: the speed at which this device rereads "content another device has already written", one per model chunk. A model chunk not listed can't be taken over on this device.
- **Assignment table**: which slots each device has; each slot (`Slot`) has a name, how many jobs it can take at once, a memory allowance, and which model chunks it holds. It is data: placement writes it, dispatch reads it (`view.table`).
- **Devices move toward the table**: the simulator plays the device agent, compares "what the table lists" with "what is actually in memory", and loads and unloads by itself:
  - A model chunk newly added to the table starts loading when there is enough memory, in the table's order; otherwise it waits.
  - A model chunk removed from the table takes no new jobs; it leaves memory only after the jobs at hand finish (meanwhile it still takes memory).
  - One removed while still loading finishes loading first, then leaves.
  - One listed in the table again before leaving needs no reload.
- **For a job to start**, its model chunk must be both "in the table" and "loaded"; the slot it is in must also have a free place, and the whole device must not exceed `max_concurrency`.
- **The table must fit**: each slot's model chunks don't exceed the slot's allowance; the allowances of all slots and all model chunks don't exceed the device's memory; the same model chunk can be listed in only one slot on a device. A table that doesn't meet these is refused.
- **How slots slow each other down can be swapped** (`ServerSpec.sharing`): the default is the whole device shared, where any job slows down all other jobs (`shared`, the case of today's two test machines); `isolated` means a job is slowed only by jobs in the same slot.
- The three old actions "let a device join", "load" and "unload" are now shorthand for changing the table; there is no second mechanism.
- **Whom loading slows down is a parameter**: `LoadSpec.drag_others` is the speed multiplier of other devices, `drag_self` the speed multiplier of jobs already running on this device. Both can be set; which one matches reality is known only after measuring. The old `join_drag` equals `drag_others`.
- **Taking over**: a copy can take over from a copy on another device (`Start(..., resume_from=other device)`). It first rereads what the other has already written, at its own `read_rates`, then goes on from there. The copy taken over keeps running until the policy cancels it. When reading is slower than writing, taking over finishes later than a single machine would; the simulator computes this as it is and doesn't block it.
- **What the table doesn't record**: the model chunk's version and "whether it may be written". The architecture settled that the assignment table records both, but training isn't simulated yet, so fields that aren't used are left out for now.
- **Policies see estimates**: the amounts of work and speeds a policy gets are estimates; the engine runs with the true values. How the estimates are made is passed in from outside.
- **There is only one waiting area**: an arriving job stays in the shared waiting area until a policy starts it on some device. A policy that wants to assign a device on arrival remembers its assignment itself.

## Policies

All policies implement the same interface, `decide(view) -> actions`, with seven kinds of action: start a job (optionally naming which device to take over from), cancel a running copy, replace a device's rows in the assignment table (`Assign`), let a device start joining, load a model chunk, unload a model chunk, and ask to be asked again at some time.

Placement and dispatch can be written separately. These two interfaces are not settled yet:

- Placement implements `place(view)`, returning the assignment table it wants (device → slots). It sends no actions, and need not remember what it returned last time.
- Dispatch implements `dispatch(view)`, and can only send start, cancel, and a request to be asked again at a given time.
- `Composed(placement, dispatch)` joins the two into one policy: it compares the table placement wants with the current table and sends only the rows that changed; only when the table is already what placement wants does it ask dispatch.

Policies can see how much memory each model chunk takes on each device and how long it takes to load (`ServerView.est_load`); like speeds, these are estimates and may differ from the true values the engine uses.

The existing policies in the table below are all still written the old way: they treat a device as "joined or not yet", and assume that once joined, all the model chunks this device can run are there.

The same job can run one copy on each of several devices: the copy that finishes first counts, and the rest are cancelled automatically.

The result of each run (`SimResult.devices`) records seven quantities for each device:

| Field | Meaning |
| --- | --- |
| `busy_time` | Seconds this device had work running (counted once however many run at the same time) |
| `useful_work` | The work of the copies that completed a job |
| `wasted_work` | The work already done by cancelled copies |
| `wasted_copy_time` | How long each cancelled copy ran, added up (copies running at the same time are counted repeatedly) |
| `owner_time` | Seconds the owner was using this device |
| `intrusion_time` | Of those, the seconds in which the system's work was running on this device at the same time |
| `reread_time` | Seconds spent rereading another device's content when taking over, added up |

Accounting with takeovers: for the copy that finally completes the job, trace back whom it took over from. For the copy taken over, the work done before the takeover point counts as `useful_work`, and what it kept doing after counts as `wasted_work`; if the copy that took over is later discarded, the part taken over counts as wasted too. The `useful_work` of all devices adds up to the work of all jobs. A copy that was taken over and ended up used doesn't count its time in `wasted_copy_time`.

`SimResult.loads` records every load: which device, which model chunk, when it started, when it became usable.

Work and machine time are two different measures: a slow device gets less work done in the same time, so waste measured in work is smaller than waste measured in machine time. The hedging experiments report both: `wasted` (discarded work as a share of all work), `helper_busy` (the share of time the helper has something running), `helper_discarded` (how much of the helper's work was discarded), and `device_time_ratio` (the busy time of all devices added up, relative to the single-machine baseline).

| Policy | Description |
| --- | --- |
| `SingleServer` | Uses only one device, first come first served. With the fastest feasible device and its best concurrency, this is the baseline T\* |
| `Threshold` | In order (fastest first), a device with a free place takes the earliest job, but only when the number waiting reaches that device's threshold |
| `BindOnArrival(earliest_completion)` | Overflow policy: on arrival, assigned to the device with the earliest predicted completion time |
| `BindOnArrival(shortest_queue)` | JSQ, looks only at the number of jobs |
| `BindOnArrival(shortest_expected_delay)` | SED, looks at the number of jobs and speed, not at the amount of work |
| `BindOnArrival(idle_else_random(rng))` | JIQ, gives it to an idle device if there is one, otherwise at random |
| `Hedge` | Hedging: the main device works in single-machine order, and the other devices run copies of jobs still in the queue. Needs no knowledge of the amount of work |
| `Hedge(respect_owner=True)` | Same as above, but as soon as a helper's owner appears, the copies on it are cancelled, and no new copies are opened while the owner is present |
| `Hedge(patience=p)` | Same as `Hedge`, but a helper s times slower runs copies only for jobs where "the number queued ahead divided by the main device's seats, plus 1" is at least s / p: copies that can't make it in time are not opened. `Hedge(after=a)` is another way of holding back (a copy opens only after the job has waited a times as long as the helper takes for one job); it was compared and was no better (`hedging_patience`) |
| `Hedge(give=[classes], give_margin=m)` | Adds to it: jobs of these classes can be given straight to a helper (the main device doesn't do it), when the number queued ahead divided by the seats, plus 2, is at least s × m. A job given away may finish later than on a single machine, so only classes held to the mean are given; for the other classes, still not one job becomes late (`hedging_give`) |
| `HomeFirstHedge` | Each kind of job has a local device; a device serves local jobs as a single machine would, runs copies for other devices only when it has no local jobs, and cancels the copies as soon as a local job arrives |
| `ActivateAt`, `ActivateOnQueue` | Wrap other policies and decide when to let a device that hasn't joined join |

## How the guarantee is checked

`metrics.compare` compares a policy against the baseline on the same jobs, and reports at three levels:

- **Per job**: the share of jobs that finish later than in the baseline (`late_share`) and the worst delay (`max_lateness`).
- **Mean**: the ratio of mean sojourn times (`mean_ratio`; below 1 means faster).
- **Tail**: the ratios of p95 and p99 sojourn times.

"Never join" makes all three levels exactly equal to 1, so every table must also be checked for ratios strictly below 1.

The guarantee is set separately by kind of work (settled 2026-11-24):

- **Interactive requests are held per job**: no request may finish later than on the fastest feasible single machine. The test is `late_share` being 0.
- **Batch work is held on the mean**: the mean completion time of the whole batch is no longer than on the fastest feasible single machine. The test is `mean_ratio` being no greater than 1.

This matches the proposal's split of inference into two guarantees, "single-stream latency" and "batch throughput".

## Regret (working definition, to be confirmed)

The current definition: the policy's mean sojourn time, minus the mean sojourn time of the best member of the comparison class on the same jobs. The comparison class is "never join" plus "join at time t" (t taken from a fixed set of times).

How this relates to the queue-regret of queueing bandits: queue-regret compares queue lengths, against a genie that knows the service rates in advance, and what is learned is dispatch; here what is compared is sojourn time, against the join time that looks best in hindsight, and the one-time cost of joining (`join_cost`, `join_drag`) is counted in. Both are "the gap to an informed party on the same sample path".

## Known results checked against

The tests (`tests/test_against_theory.py`) confirm that the simulator reproduces the following results, with a tolerance of three times the standard error of the batch means:

- The mean sojourn time of M/M/1.
- M/M/c (Erlang C).
- The mean sojourn time of two servers of different speeds under a fixed threshold (solving the Markov chain by relative value iteration).
- The optimal threshold found by value iteration is also the best in simulation.

## Not done yet

- None of the device speeds are measured values; the experiments sweep speed ratios, load, joining cost and estimate error.
- There is no model of moving costs (KV cache, weights) that vary by job, only a one-time joining cost per device.
- No devices leaving, no preemption, no moving running jobs to another device.
- Cancelling a copy is immediate and free, and copies don't use other devices' resources.
- The owner's presence is detected immediately; how much the owner is slowed down is not modelled.
- Concurrency is fixed by the policy's parameters; there is no policy yet that adjusts it with load.
- The estimate of a running job's remaining work is "estimated work minus work completed". When only the class mean is known, this is not the right estimate for memoryless exponential work; the effect is small for now (those results are almost the same as SED, which doesn't look at the amount of work), and must be changed before switching to another distribution.
