[中文](cores.zh-TW.md)

# The whole-number engine's cores: what each device provides, how bit-identity is checked, how fast they measured

Last updated: 2026-12-23. Status: this page records what is already in the code: the conclusion, the contract, the evidence that each device is bit-identical, sampling, and the current speeds and how they were measured. The "not done yet" and "scope" parts of each section, and the final "Still unknown", record what has not been done or measured yet; "Sources" lists where the literature came from. After the conclusion and the contract, sections are mostly in the order the work was done, and each section name carries its date.

The question: the whole-number engine now has two cores, one for the processor and one for the graphics card, each optimized and maintained on its own, phones run the processor's, and later there will be other graphics chips. Can they be folded into one core?

## Conclusion

- **A single core is not possible, but far less needs to be written per device than now.** The only thing each kind of chip must write itself is the exact sum of "8-bit times 8-bit, added up". It involves no rounding, so however it is added it is the same number, and writing it separately cannot give a different result.
- **What really should not be written separately are the small steps that round** (normalization, narrowing, shift and clamp, rotating positions, attention scores and mixing, activation functions). They now live in four places: the spec, the C core, the graphics card core's separate steps, and the graphics card core's fused steps. In the literature, this is where other people's bugs came from.
- **Most of each core is not duplication**: it is that device's own performance machinery (processor: several product methods and threads; graphics card: record and replay, and fusing). I said earlier that "the whole way a layer is computed was written twice, and only the product has to be written per device", which went too far: what is duplicated is those roughly 320 lines (C) and roughly 250 lines (graphics card) of small steps, not the whole core.

## The contract: what a device must provide itself

**It provides only one thing: the exact sum.** Given weights (8-bit, rows × columns) and the values at some number of positions (8-bit), compute, for each row and each position, "multiply and add up".

- The sum of each run (the spec's `values.run`, at most 1,024 columns) does not exceed 2^24 and fits in 32 bits; however it is grouped and whichever is added first, it is the same number.
- It contains no rounding at all: scaling back, adding the offset, shifting and clamping are not part of it.
- The device may decide how the weights are laid out, how many positions are computed at once, how many threads are used, and which instruction or library is used.

**What it may not write itself: any step that rounds.** Normalization, narrowing, shift and clamp, rotating positions, attention scores and mixing, activation functions all follow the spec (`Reference` in `reference/integer_spec.py`). Among them, "round halves up when shifting", "cut at the limit when over it", the end of the product, and the once-per-row rules in normalization, attention weights and the narrowing scale are now written in one file only (`engines/whole/rounding.h`); the processor core includes it directly, and the graphics card's fused core embeds the same text. What has not been brought in yet is listed in "What the second step did".

**How it is checked.**

- Bit-by-bit against the spec, not "close enough": the tests compare every step's numbers with the spec; before opening a model, the graphics card checks every kind of step and product (once for the layer's, once for the scores') on the card, and does not open the model if they differ.
- The same model must give the same hashes on every kind of core (the real models checked have recorded values).
- Fallbacks must be visible: when some shape or some device cannot take the fast path, the result stays the same, it gets slower, and it says so.

**Existing implementations (all within this contract).**

| Device | How the exact sum is computed |
|---|---|
| Any processor | Plain C (when there are no vector instructions) |
| Arm processor | An instruction doing 16 8-bit products at once; with a matrix unit (M4), 9 positions and up use the matrix unit, and weights stored in blocks also go to the matrix unit from 24 positions up (3-bit ones from 12) |
| x86 processor | An instruction working on 32 bytes at once; weights stored in blocks, from 2 positions up, are laid out with a block's run to each lane of a vector |
| NVIDIA graphics card | 1 position uses its own small kernel; more use the vendor library's 8-bit multiplication, handed to the core from outside (`Card(products=…)`) |

**Asking a machine "what can be done here".** `engines/whole/here.py` answers in plain data (it can be saved straight to JSON), without loading a model:

- `processor()`: which compiler it will use, which instructions the compiler says this processor has (the core is compiled from exactly this answer, so it cannot differ from what the core actually does), and which product methods are available. Without being told to compile (`build=True`) it does not compile, and then "which methods are available" and "how long the matrix unit's vectors are" are answered with "known only after compiling".
- `cards()`: which graphics cards PyTorch can see, each one's name and memory, whether the vendor's 8-bit multiplication can be called, and whether the fused core can be built. Asking about memory makes this process open the card (taking a few hundred MiB on the card until the process ends), so it can be turned off.
- Every "cannot" comes with a one-sentence reason.
- It does not answer what the machine itself is (processor model, how many cores, how much memory, driver version): that is not something the engine knows. How many threads suit it is measured with a model actually loaded (`forward.threads_measured`).
- Both `cards()` and `processor()` have been run on the PC (2026-11-29, a real graphics card and Windows): the card's name, capabilities and memory, being able to call the vendor's 8-bit multiplication, and being able to build the fused core all matched expectations.

There is only one model format: sums take 8-bit values. The earliest format, "sums take 16-bit values directly", is retired; the spec and every core refuse it when opening a model and say why.

## What the first step did (2026-11-29)

- **Each product method was measured on three processors** (reading 300 tokens, milliseconds, by how many positions are read at once; each machine with its usual number of threads):

| Device | Method | 1 | 4 | 16 | 64 | 300 |
|---|---|---|---|---|---|---|
| MacBook (M1 Pro, 6 threads, 0.5B, load 4–5) | The program's own sum | 1415 | 488 | 324 | 281 | 277 |
| | 16 rows at a time | 1580 | 546 | 262 | 189 | 168 |
| | System floating point library | 1816 | 566 | 410 | 516 | 278 |
| PC (i7, 8 threads, 1.5B) | The program's own sum | 10690 | 3910 | 3015 | 2758 | 2902 |
| | 16 rows at a time | 10725 | 2854 | 1071 | 853 | 746 |

  mini (M4 Pro, 8 threads, 1.5B, reading 300 tokens in one go): matrix unit 223, 16 rows at a time 303, system floating point 480, the program's own sum 596.
- **Three methods were removed**: the one through the system floating point library (at each machine's usual thread count it was not the fastest anywhere, and it takes four times the weight memory), and the two made only for 16-bit values. Three remain: the program's own sum (1 position), 16 rows at a time, and the matrix unit.
- **The 16-bit value format was retired**: the spec, the processor core and the graphics card core all refuse a file without `values.run` when opening a model, with the same message, before anything is laid out in memory or handed to C.
- The processor core's C went from 1,713 lines to 1,447, and the Python half from 607 to 575; it no longer links the system's floating point library.
- The three real models' hashes did not change (see the verification below).

**Verification.**

- Tests: 308 passed on the mini (the only one that can compile the matrix unit path), 308 on the MacBook, 791 on the PC (including the graphics card's various cores). There are fewer tests than before because the tests of the 16-bit value format were removed; tests that used it only as "some model" were pointed at the 8-bit format, and "every core and the spec refuse the old format" was added.
- Hashes: 0.5B and 1.5B are the same as previously recorded on the mini's processor, the PC's processor and the PC's graphics card; 14B (PC, first 24 layers on the card; and processor only) is the same. The four "for comparing machines" hashes on the MacBook and the PC are the same before and after the change, and the same between the two machines.
- Time (same settings, before → after): PC processor 0.5B one token 15.2 → 13.8–14.9 milliseconds, reading 300 tokens 190–197 → 178–181; 1.5B 45–46 → 41–42, 568 → 527–545. MacBook 0.5B reading 300 tokens 168 → 165. 14B processor only 395 → 393–397. The mini was running other training, so no times were measured there.
- One inaccurate number: the first rerun of 14B measured 343–367 milliseconds per token, higher than the earlier 242–299; running again gave 242–301. Taken as something else on the machine at that moment; what it was was not found.

**To know.**

- The conclusion "not the fastest anywhere" holds at each machine's usual thread count. When the MacBook is given only 1 thread, the system floating point library is the fastest from 64 positions up (473 vs 807 milliseconds), because it uses more than one thread itself.
- The MacBook was measured only on 0.5B, and something else was using it at the time (load 4–5).
- On the MacBook at 4 positions, "the program's own sum" is faster than "16 rows at a time" (488 vs 546), but now the latter takes over from 2 positions. This is a question of the threshold needing to be measured per device; it was not touched.
- A few early trial scripts (the 16-bit mode of `integer_engine.py` (an unpublished experiment script), etc.) can no longer run against 16-bit value model files; they were not fixed one by one.

## What the second step did (2026-11-29)

**How.** The rules that round are written as scalar functions in `engines/whole/rounding.h`, in a form that both C and the graphics card compiler accept:

- `shift`: divide by a power of 2, take the nearest whole number, halves up; the power may be negative (then nothing is dropped).
- `clamp`: when over the limit, cut at the limit, the same for positive and negative.
- `summed`: what the sum of products becomes next: add the offset, shift, cut at the limit.

The processor core does `#include` on this file (its own `shift` and `clamp` were removed, and about twenty call sites now all go through it). The graphics card's fused cores are separate functions each and cannot include other files, so the same text is embedded into the core unchanged (wrapped as a set of functions inside the core), and the six cores that use these two rules (`summed`, `normed`, `turned`, `scored`, `under`, `mixed`), which each had their own copy of the formula, now call it. Only these two rules were brought in by this change; the once-per-row rules were brought in next (see below). A test (run on every machine) checks that the C core has no functions of its own for these two, and that every core that should use them carries this text and has no line of its own left.

**One first, then the rest.** Only `summed` was swapped first: on the PC the core compiled, the pre-open check against the separate steps passed, and the hashes and speed did not change; only then were the other five swapped.

**Verification.**

- Hashes: 0.5B and 1.5B unchanged on the mini's processor, the PC's processor and the PC's graphics card; 14B (PC, first 24 layers on the card) unchanged; 1.5B's eight texts of varying length unchanged; when batched, the tokens each job writes are still the same as when written alone.
- Tests: 792 passed on the PC (including the graphics card's various cores), 309 on the MacBook, 309 on the mini.
- Speed unchanged: PC graphics card 0.5B 6.9 milliseconds per token, reading 300 tokens 38–41; 1.5B 13.5 and 90–91; batching 16 jobs 552 tokens/second. PC processor 0.5B 13.7–15.0 milliseconds, 1.5B 41–42 (before the change 13.8–14.9, 41–42). MacBook reading 300 tokens 162 milliseconds (before the change 165). No times were measured on the mini.

**After this.**

- The merge gate (no graphics card) can now test the text of these few lines of arithmetic used by the graphics card, because they are the very lines the processor core runs. It cannot test "what the graphics card's compiler compiles this text into": that half still relies on the check on the card before opening a model, and on tests run by hand on the PC.
- The embedding uses a PyTorch interface whose name starts with an underscore, and has been tried only on the version on the PC.
- The graphics card's "separate steps" copy (written with PyTorch operations) was deliberately left alone: it is what the fused core is checked against before opening a model, and must stay independent. The spec is another independent copy too.

**Brought in next: the once-per-row rules** (later the same day; only the processor core was touched)

- Normalization: how many bits a whole row must first be shrunk by to fit in 14 bits, how many bits the sum of squares must be moved to use 22 bits, and 2^22 divided by its root (12 bits).
- Attention: how many bits the total exceeds 12 bits by, 2^23 divided by the shrunk total, and how much each key takes.
- Narrowing: the scale of a run of values (the smallest whole number that brings the largest value within 127; computed once per run).
- These are computed only once per row (or per head, or per run), so changing them to call the shared functions does not affect speed, and no times were measured; the processor core's tests and the 0.5B and 1.5B hashes on the mini did not change, and neither did the tests and comparison hashes on the MacBook. The x86 half was not run on the PC at the time (only compiled on the mini with the same compiler as the PC, targeting Windows); it was later run on the PC, see after the next point.
- **The graphics card was then switched too** (the same day, after the PC's card was free): the four cores `squared`, `normed`, `step` and `weighed` now call these rules, and the graphics card now embeds the whole shared file. In between, the graphics card embedded only the first part of the file, and the text of its twelve cores was word for word the same as in the previous change (compared by a program), so the processor change could be merged first without touching the card.
- After the graphics card was switched, on the PC: the core compiled and the pre-open check passed; the 0.5B, 1.5B and 14B hashes did not change, 1.5B's eight texts of varying length did not change, and when batched the tokens each job writes are still the same as when written alone; 792 tests passed. Speed unchanged (0.5B 6.9 milliseconds per token, reading 300 tokens 38–40; 1.5B 13.5 and 90–94; batching 16 jobs 553 tokens/second).
- The PC's processor also actually ran the previous change's C for the first time this time: hashes unchanged, 0.5B 14.8–14.9 milliseconds per token, 1.5B 41.8–41.9 (the same as before the change).

**Done later** (2026-11-30, the PC's graphics card): the graphics card's `narrow` core used to compute the scale again by itself; it now uses the shared rule (`step_of`). The 0.5B and 1.5B hashes on the graphics card did not change; the old and new versions were run in turn under the same conditions and speed did not differ (0.5B one token 6.91–6.94 vs 6.93–6.94 milliseconds, 1.5B 13.59–13.65 vs 13.58–13.61; at the time a desktop program was taking over a fifth of the graphics card); on the PC, 792 tests in two test files passed. Now every core that computes "the scale of a row or a run" uses the shared text, and the test no longer has named exceptions.

**Not done yet.**

| Item | Where it stands now | What it needs |
|---|---|---|
| The per-value division in narrowing | C uses a floating point reciprocal and then corrects it (on x86 its speed depends on that), the graphics card uses whole-number division; the two are two ways of writing the same rule | Pick one; it affects the processor's speed and must be measured on the PC and the MacBook |
| The parts of the processor written with vector instructions: the three steps of normalization per number, the end of 16 rows at a time, the cut in the activation function | Another way of writing the same rule, for speed | How much slower the shared scalar version would be must be measured on the MacBook |
| The end of the matrix unit method (adding the offset, shifting) | Same as above, written inside the product method | Only the mini can compile this path; measure it when the mini is free |

So the contract "a device provides only the exact sum" is still not fully met in a few places in the processor core (the last two rows of the table): they add the offset, shift or cut with vector instructions. They all have bit-by-bit tests against the spec.

## Measured

**Where the time for one token goes** (1.5B, 28 layers)

| Device | Writing one token | Of which products | Reading 300 tokens | Of which products |
|---|---|---|---|---|
| mini processor (8 threads, load 2–4) | 7.7 milliseconds | 90% | 223 milliseconds | 76% (attention 13%, the rest 11%) |
| PC graphics card | 13.5 milliseconds | about 25% (computed from the separately measured product time times the number of layers, not timed per part) | 90 milliseconds | not broken down |
| PC processor (8 and 16 threads) | 45–46 milliseconds | not broken down | 568 milliseconds | not broken down |

On the processor the small steps take only about a tenth, so writing them a little plainer and sharing one copy costs very little. The graphics card is the opposite: about three quarters of the time goes into launching many small steps (counted for 0.5B on 11-28: even after fusing, about 2,650 per position; 1.5B was not counted separately). On the PC, with the same floating point products, the small steps done separately take 35.8 milliseconds per token and fused 24.5; for 0.5B, 16.9 and 9.2. On the graphics card, how the small steps are fused matters more than how fast the products are.

## The Mac's graphics chip: what was checked (2026-11-30)

Run on a Mac mini:

- **The existing graphics card core computes correctly without changing a line.** `Card("mps")` (PyTorch on Metal, computing step by step) ran 0.5B: the four hashes of the scores, the tokens written, their scores and the state kept are the same as on the other devices.

## Processor core: several jobs share one pass (2026-11-30)

The graphics card core could already let several jobs being written at the same time share one pass, while the processor core computed each job on its own. Now the processor core can do it too (`step_together` in `forward.c`, `Whole.together` on the Python side; the engine and the front need no change, since `--seats N --share-passes` already asks the core "how many fit in one pass").

- **How it was done**: a pass used to be "several consecutive positions of the same job". Now each position may belong to a different job: the products (nine tenths of a pass's time) never cared whose they were and are still computed together; only two steps need to know whose a position is, writing this position's keys and values and looking back at the earlier text, and they now each look at their own memory and use their own positions. A pass holds at most 16 jobs, and each job's memory may be a different size.
- **What each job gets is bit-identical to computing it alone**: the tokens written, every score, the keys and values kept. The tests run 30 rounds each under three model formats, every product method this machine has, and one and several threads, changing the batch of jobs sharing each round, and every count from 2 to 16 was run twice. If any job has no room left, a token is not a token, the same job appears twice, or there are more than 16, the whole pass does not count and nobody's memory is touched. The same set of tests also passed on the PC's x86 processor (there, from 2 positions it goes "16 rows against 4 positions"; after the second method below was added it was run again, together with that method's own tests). The code was deliberately broken in six ways, and the tests failed for each one (in the "does not check room" one it wrote out of bounds and the whole test process crashed).
- **The C entry point is flat** (model, the memories of several jobs, one token each), so devices that do not use Python (phones) can call it directly later; the Swift side is not connected yet.

**Measured** (1.5B, this Mac mini, 6 and 8 threads; at the time another training run was taking 8 cores, load 30 to 48, so the numbers are on the slow side and are for comparing methods)

The core alone, each job having read a thousand tokens first (`processor_jobs_together.py` (an unpublished experiment script)):

| Jobs | Sharing one pass | Total tokens per second | Each on its own, total per second |
|---|---|---|---|
| 1 | 13.0 milliseconds | 77 | 77 |
| 2 | 16.3 milliseconds | 123 | 80 |
| 4 | 16.9 milliseconds | 237 | 78 |
| 8 | 19.8 milliseconds | 404 | 79 |
| 12 | 26.2 milliseconds | 457 | 73 |
| 16 | 29.0 milliseconds | 551 | 74 |

Through the front (one processor device as the main line, short questions, at most 120 tokens per question, asking without pause for 75 seconds; the one-at-a-time row is 60 seconds):

| Method | Total tokens per second | Each answer's own speed (median) |
|---|---|---|
| One question at a time | 88 | 89 |
| 8 at once, `--seats 8`, each on its own | 92 | 11.5 |
| 8 at once, `--seats 8 --share-passes` | 317 | 40 |
| 16 at once, `--seats 16 --share-passes` | 514 | 32.5 |
| 8 at once, shared, after adding the "second method for fewer positions" below | 353 | 44 |
| 6 at once, `--seats 6 --share-passes`, same as above | 340 | 57 |

Under every method the answer text of the 16 questions was the same, and no request failed. The first four rows were measured before the second method was added.

**Why 3, 5, 6 and 7 jobs used to be slower than 4 and 8, and the fix**: on this machine the products for "many positions" go to the matrix unit, with a threshold of 8 positions; below 8 they take the "few positions" method, which computes four positions (or two) at a time, and the remainder has to be computed separately. So a pass of 7 jobs takes 32 milliseconds and 8 takes only 20: one more job is actually faster. In the same measurement, with the threshold lowered to 2, each of the three methods ran one pass (milliseconds):

| Jobs | Few-positions method | Matrix unit | 16 rows against 4 positions |
|---|---|---|---|
| 2 | 16.4 | 16.4 | 13.6 |
| 3 | 21.0 | 17.9 | 14.1 |
| 4 | 17.1 | 19.1 | 14.9 |
| 5 | 23.1 | 18.9 | 16.4 |
| 6 | 25.5 | 19.6 | 17.4 |
| 7 | 30.9 | 19.4 | 17.4 |
| 8 | 23.8 | 20.2 | 17.9 |
| 16 | 47.7 | 30.0 | 31.8 |

The fix (done the same day): besides "which method for many positions", a model can also carry "which method for fewer positions than that" (`forward.below_of` finds it itself: a lower threshold, suited to this model, and using the same laid-out weights, so it takes no extra memory). On this machine, that means 2 to 7 positions go "16 rows against 4 positions" and 8 and up still go to the matrix unit. A model written as one file (for devices without Python) carries this setting too, so the file format went up to version 3: files written earlier must be rewritten. Measured again after the change (load 35 to 37):

| Jobs | Before | After | Total tokens per second |
|---|---|---|---|
| 2 | 16.3 milliseconds | 13.5 milliseconds | 148 |
| 3 | 21.7 | 14.1 | 214 |
| 4 | 16.9 | 15.2 | 264 |
| 5 | 21.6 | 17.2 | 290 |
| 6 | 25.9 | 17.2 | 348 |
| 7 | 32.3 | 17.2 | 406 |
| 8 | 19.8 | 19.8 | 405 |
| 16 | 29.0 | 29.9 | 535 |

- This was measured while the machine was very busy. The conclusion for 3, 5, 6 and 7 does not depend on quiet: under the same load, before and after differ by 30% to nearly half, while 1, 8 and 16 (not affected by the change) measured the same both times. (Measured after it was quiet, see "Processor core: looking back split by head, the matrix unit's threshold and end": 2 and 4 hold, and the threshold of 8 was changed to 9.) What had to wait for a quiet machine at the time: 2 and 4 (only 10% to 17% apart), and whether the threshold of 8 should move (at 8 jobs in the table above, "16 rows against 4 positions" 17.9 and the matrix unit 20.2; when busy the two are affected to different degrees, which may not hold when quiet).
- This setting does not only govern sharing a pass: on this machine every model and every call of 2 to 7 positions now goes this way, for example checking the few tokens a small model guessed. Only 1.5B and 0.5B sharing one pass were measured (0.5B: 8 jobs one pass 8.8 milliseconds, 910 tokens per second total, 16 jobs 1196, each on its own about 185); calls of 2 to 7 positions on 14B were not measured.
- The settings on other machines (the MacBook's and the PC's processors) already go "16 rows against 4 positions" from 2 positions, so in principle they have no such remainder; this is inferred from the settings, not measured on those machines. The phone's device program has not connected sharing a pass yet.

**Not measured, not run**: how much faster sharing a pass is on other machines (measured only on this machine's matrix unit); 0.5B and 14B; more than 16 in one pass.

## Processor core: looking back split by head, the matrix unit's threshold and end (2026-11-30)

Measurement conditions: Mac mini (M4 Pro), after another project's training finished, load 5 to 10, not fully idle; old and new versions run alternately with `pass_times.py` (an unpublished experiment script).

**What this round changed** (same numbers; old and new versions run alternately)

| Change | Effect |
|---|---|
| When the number of positions is at most half the number of threads, looking back is split among threads by "head" (it used to be by position, so one token used only one thread) | One token: 1.5B with 1000 tokens before it 13.5 → 9.8 milliseconds, 150 tokens 9.2 → 8.5; 0.5B 1000 tokens 5.8 → 4.1. 2 jobs 0.78 to 0.96 times, 4 jobs 0.90 to 1.00 times. 5 and up are still split by position (splitting by head would be 2% to 8% slower: the narrowing after it falls to a single thread) |
| The matrix unit takes over only from 9 positions (it used to be 8) | 8 jobs: 1.5B 16.1 → 12.9 milliseconds, 0.5B 7.0 → 5.9 |
| The end of each run on the matrix unit is moved outside the unit | 16 jobs 1.5B 23.1 → 20.9 (0.90 times), reading 300 tokens at once 0.97 times; 0.5B did not benefit, five of six readings were 1% to 5% slower |

The threshold was measured when quiet (two models, two or three times per count):

| Jobs | Few-positions method | 16 rows against 4 positions | Matrix unit |
|---|---|---|---|
| 2 | 11.9 | **9.7** | 12.9 |
| 4 | 12.4 | **11.3** | 15.1 |
| 8 | 19.6 | **13.1** | 15.7 |
| 9 | | 17.3 | 17.1 |
| 12 | | 18.7 | 18.8 |
| 13 | | 22.5 | **19.3** |
| 16 | 38.4 | 23.0 | **21.0** |

(1.5B, milliseconds per pass.) "16 rows against 4 positions" reads the weights once per 4 positions, so 9 and 13 each jump a step; the matrix unit reads them only once up to 16, but empty blocks take the same time. The earlier choice made while the machine was very busy, "2 to 7 go 16 rows against 4 positions", holds when quiet; the threshold of 8 was changed to 9.

This round's speedup was measured only on this Mac mini; on the PC's x86 processor only the numbers were confirmed the same (158 processor tests passed), and the MacBook was not run.

An exported whole-number model has as many positions as `--positions` said when it was exported (2048 by default; most models in the list now have 8192), because the position table is exported only that far, and longer contexts cannot be run; this is an export setting, not a limit of the model. The front's `--context` (default 2048) must match it: the entry point uses this number, counting a request's prompt and answer together, rejects a prompt that already fills it, and cuts an answer that does not fit where the context runs out.

## Graphics card single token: one-position products use a hand-written kernel (2026-11-30)

On the graphics card, one 1.5B token used to take 13.4 milliseconds (the PC's RTX 4070 Ti, 12 GB; the resident program paused).

**One-position products use a hand-written kernel** (the same day)

- The method is simpler than first planned: the layout does not need to change. The 32 threads working together compute **the same row**, each step reading 128 contiguous bytes of that row, and at the end the 32 partial sums are added up and one of them does the end (adding the offset, shifting, clamping; using the rounding rules shared by every core). A probe measured this kind of read at 466 GB per second, which is the limit, so no second copy of the weights is needed on the card.
- In one step it replaces the original four (the sum per 16 bytes, adding up, scaling back by each run's ratio, the end). The code is in `engines/whole/card_own.py`; the hand-written kernel can be recorded into a pass and replayed. Where this version of PyTorch cannot compile it (or there are no compiler tools), it automatically takes the original path and says so.
- The card's own check when opening a model (the new step against the original separate steps, on boundary values) passes; the 0.5B and 1.5B hashes all match the records.

| | Before | Now |
|---|---|---|
| 1.5B one token | 13.32 milliseconds | 10.37 milliseconds (0.78 times) |
| 0.5B one token | 6.85 milliseconds | 5.51 milliseconds (0.81 times) |
| 1.5B of which layers | 11.5 | 9.2 |
| 1.5B of which scoring against the vocabulary | 1.49 | 0.73 |
| Steps on the card for one token (1.5B) | 3758 | 2970 |

(The first two rows are two models, with and without this kernel, run alternately in the same process, each taking the fastest of 30, choosing the same tokens; the last three rows are two runs of the same script, before and after.)

- The kernel was deliberately broken in three ways (missing the offset, adding only half of the 32 partial sums, forgetting to scale back by each run's ratio), and the card's own check when opening a model caught all three; the model is not opened.
- On the PC the whole-number engine's full test suite of 980 tests passed, running both the path with this kernel and the one without; another test confirms the card really uses it by default (when it cannot be compiled it warns, and does not quietly take the slow path).

**What has to change is not only the way it is written**

- The card's core is now PyTorch operations plus a few embedded small kernels; to reach the numbers above takes hand-written CUDA kernels (this version of PyTorch can compile them directly: `torch.cuda._compile_kernel`, a private interface whose name starts with an underscore).
- It was first thought that the weights needed a different layout (the card would have to hold two copies); while doing it, a way of reading that needs no change was found, see above.
- That machine does not have the full CUDA installed, so compiling needs an environment variable `CUDA_HOME` (pointing to any folder works; the kernel uses no header files).
- Measured only on this one card.

## Weights laid out only once (2026-11-30)

The processor core used to keep every weight twice: one copy as is (row after row), read when computing only one position; one laid out as "every 4 columns, 16 rows side by side", read for two positions or more. Now only the side-by-side copy is kept, and one position reads it too.

| | Before | Now |
|---|---|---|
| 0.5B memory on the processor | 1.05 GiB | 0.59 GiB |
| 1.5B | 3.10 GiB | 1.66 GiB |
| 14B | 26.80 GiB | 13.77 GiB |
| Model file for phones, 0.5B | 1.05 GiB | 0.59 GiB |
| Model file for phones, 1.5B | 3.10 GiB | 1.66 GiB |

(0.5B, 1.5B and 14B are what the engine reports when it actually loads them; the model files were actually laid out and measured.)

**The computed numbers did not change.** With the merged version, the 0.5B and 1.5B comparison was run once each on the Mac mini and on the PC's x86 processor (the scores after reading 300 tokens, then writing 48 tokens and their scores, the exported memory, the scores of 100 positions), and every hash matched the previously recorded comparison table. This also covers several changes made to the core earlier today, which had previously been checked only with small test models. The sizes the engine reports when actually loading: 0.5B 607 MiB, 1.5B 1703 MiB, the same on both machines.

**14B was checked with a real load** (the Mac mini's processor, the merged version, 6 and 8 threads, load 8 to 15 at the time):

| | Recorded 2026-11-29 | Now |
|---|---|---|
| Scores after reading 300 tokens, then the scores of writing 12 tokens (hashes) | `7c61b59e6668` / `ace42b415120` | Same |
| Memory taken by the engine | 26.81 GiB | 13.77 GiB |
| The whole process at most | Not recorded (the system squeezed part of it out at the time; what stayed in memory jumped between 8 and 23 GiB) | 16.3 GiB |
| Loading | 38 seconds | 26 seconds |
| Writing one token, fastest / median / slowest | 99 to 101 / 121 to 173 / 858 to 2073 milliseconds | 77 to 81 / 88 to 94 / 153 to 157 milliseconds |
| Reading 300 tokens | 4.1 to 4.4 seconds | 2.2 to 2.4 seconds |

The time rows were not measured on the same day or under the same load, and all of these two days' changes to the core came in between, so they cannot all be credited to this item; the hash and memory rows belong to this item. The process at most takes 2.5 GiB more than the engine reports: temporary use while loading, reading layer by layer from the file and laying it out, plus Python itself.

**Speed did not suffer; it is slightly faster.** Old and new versions run alternately (new ÷ old time):

| Case | Mac mini, 1.5B | Mac mini, 0.5B | PC x86, 1.5B | PC x86, 0.5B |
|---|---|---|---|---|
| One token, 200 tokens before it | 0.96 | 0.93 | 0.99 | 0.97 |
| One token, 1000 tokens before it | 0.93 | 0.96 | | |
| 2 jobs | 0.98 | 0.94 | 0.98 | 1.00 |
| 3 jobs | 0.98 | 0.92 | 0.97 | 0.98 |
| 8 jobs | 1.02 | 0.97 | 1.00 | 1.00 |
| 16 jobs | 1.00 | 0.99 | 0.99 | 1.01 |
| Reading 32 tokens at once | 1.00 | 0.97 | 1.00 | 0.94 |

(On the Mac mini, the rows for 3, 8 and 16 jobs and for reading 32 tokens were measured before the last fix was added; one token and 2 jobs were measured after. Load 14 to 18 at the time.)

**It was measured before daring to remove it, and it measured slower along the way.** The method that reads the side-by-side copy was originally written for several positions; used directly for one position, it was 3% to 7% slower on the Mac mini. Four causes were found one by one, all of them "what to do for one position" being written only in the old path:

- It always computed 4 positions at a time, repeating the last one when short. It now computes as many as there are (one loop each for 1 to 4), which also stops 2, 3, 5, 6 and 7 positions from computing extra.
- It used the thread count for "several positions". It now uses the count for one position when there is one position.
- When the same values feed two products (k and v, gate and up), it handed them to the threads in two goes, and the two small ones were each judged not worth handing over. Now the two products are handed over at once.
- For one position, the old method gave each thread one whole contiguous range of rows (split into small pieces, one token is a fifth slower; this is a comment in the old code). The side-by-side path did not do this; once added, it went from 5% slower to 4% to 7% faster.

On the PC's x86, side by side was faster from the start (0.93 to 0.96 times): that machine's original row-by-row code was worse.

**Exceptions and costs**

- For models whose scores share one table with the vocabulary, that table still keeps its as-is copy (needed for looking up tokens), taking no extra. The three current models have their own table for scores and are not of this kind.
- Weights that do not fit the side-by-side layout (the number of columns is not a multiple of 4; no current model has these), and processors without an instruction that does "several 8-bit products at once", still have only the as-is copy and are unaffected.
- The model file format went up to version 4, so files laid out earlier must be laid out again (old files are refused with the reason).
- The graphics card core already kept only one copy; it did not change.
- Not checked: the MacBook; a real phone (the phone's device program, compiled and tested on the Mac, passed); 14B on the PC's processor (loaded only on the Mac mini).

## Model files mapped directly: no laying out again at startup (2026-11-30)

The processor core used to do the same thing at every startup: read each layer out of the model's whole-number file (`.npz`) and lay it out in memory the way the core wants. The laid-out form can in fact be written as a file (the phone's device already reads such files). Now devices with Python can do it too: if there is a laid-out file next to the model's `.npz` (same name, extension `.img`), the core maps it into memory and computes from it directly, neither loading nor laying out again.

This item is general: the method uses only "map a file into memory" and "read a file sequentially", which every operating system has; it was checked on Apple's processors (macOS) and on x86 (Windows), with no numbers tuned for any one machine.

**The computed numbers did not change.** Mapping and loading each ran the same comparison once (the scores after reading 300 tokens, then writing 48 tokens and their scores, the exported memory, the scores of 100 positions), and the hashes all matched the previously recorded comparison table: 0.5B, 1.5B and 14B on the Mac mini, and 0.5B and 1.5B on the PC's Windows. 14B was not run on the PC's processor. On the PC, 182 tests related to model files were also run, and all passed.

**Measured** (the same code, differing only in mapping or loading; the Mac mini at load 3 to 6 with other work running; the PC's resident device paused):

| | Loading (before) | Mapping |
|---|---|---|
| Mac mini, 0.5B: the device putting the model into memory | 0.54 seconds | 0.05 seconds |
| Mac mini, 1.5B | 1.60 seconds | 0.14 seconds |
| Mac mini, 14B, file in the system cache | 14.88 seconds | 2.55 seconds |
| Mac mini, 14B, file not in the cache (the case after a restart) | Not measured | 3.54 seconds |
| PC, 0.5B | 0.91 seconds | 0.25 seconds |
| PC, 1.5B | 2.62 seconds | 0.61 seconds |
| Answering "what is in this model file" (`numerics`), 14B | 6.71 seconds | 0.00 seconds |
| Same, 1.5B (Mac mini / PC) | 0.81 / 2.74 seconds | 0.00 seconds |
| The whole process at most, 14B (Mac mini) | 17.11 GiB | 14.80 GiB |
| Same, 1.5B (Mac mini / PC) | 2.84 / 2.14 GiB | 2.25 / 1.99 GiB |
| Same, 0.5B (Mac mini / PC) | 1.38 / 0.89 GiB | 1.10 / 0.89 GiB |
| Writing one token (median), 14B / 1.5B / 0.5B, Mac mini | 67 / 7.9 / 3.0 milliseconds | 65 / 7.9 / 3.0 milliseconds |
| Writing one token (median), 1.5B / 0.5B, PC | 42 / 15 milliseconds | 43 / 14 milliseconds |

- In the loading column the files were all in the system cache (a cold start for loading was not measured; it has to read as much from disk, plus laying out). No cold start was measured on the PC.
- The laid-out file is as large as the memory the engine takes (0.5B 0.59 GiB, 1.5B 1.66 GiB, 14B 13.77 GiB), and the disk has to hold this extra copy. Time to lay out once: Mac mini 1.0 / 2.9 / 24 seconds, PC 3.0 / 9.1 seconds (0.5B / 1.5B).
- The time to write one token is the same both ways (the difference is within measurement noise): after mapping, the core reads the same numbers in the same layout.

**How to use it.** Once a model's file is here and checked, the host lays it out by itself on a machine whose processor computes it, if there is memory and disk enough. By hand it is one command (on each machine separately; while laying out, the whole model must be in memory once):

    python -m fjotur.engines.whole.image <model>.npz ...

Machines without a `.img` behave exactly as before. After laying out, it opens the file once the way the device does; if the file it laid out cannot be used, the command says so and exits with failure. Laying out again while a device is using the old file: on macOS the new file is swapped in, and a running device keeps using the old file it has, using the new one the next time it opens; Windows does not allow a file being mapped to be replaced, so the command fails and says "stop the device first", leaving the old file untouched (both have tests; the Windows one was run on the PC).

**A file that does not fit is not used for computing.** When the core opens a model it compares, and any of the following gives the reason (a `UserWarning`) and then loads from `.npz` as before:

- it is not a laid-out model file, the version differs, or it was laid out for another kind of processor or another build (refused on the C side);
- it is older than the `.npz` (the `.npz` was rewritten);
- it differs from what this machine would lay out now (from how many positions each method starts, the number of layers and widths, each run's scale, how many copies of the weights are laid out); this is done by opening the `.npz` without loading any layer and comparing the two records item by item;
- it does not say which numbers it was laid out from.

**The one kind it cannot block, and how it is seen.** A file laid out from another set of numbers with "the same shapes and scales but different contents" cannot be told apart by looking at the file alone. So the `numerics` the device reports is the hash recorded in the file it is actually computing from: if a file laid out from other numbers is placed beside it, it reports that one's hash, and the front sees the mismatch when comparing devices with each other. Also, if the engine had already read the whole `.npz` and computed its hash before that file appeared, then when opening, if the two hashes differ, the file is not used. Both cases have tests.

If the model is not open yet when `numerics` is asked, the engine opens it first (reading only the records, 13 to 80 milliseconds), and if there is a laid-out file it uses what is recorded in the file, without reading the `.npz` once; the front usually asks this before telling the device to load, so this step decides whether those few seconds are saved at startup (there is a test: when a laid-out model is asked, the function that reads the `.npz` to compute the hash is never called).

**The memory behaves differently, and that should be known.** Mapped pages are not locked in memory. When memory runs short, the system takes them back, and the next pass that reaches them reads them back from the file: such a machine gets slower, but does not compute wrong and does not use swap (the loading method in the same situation goes into swap, or the process is killed). `held` reports "how much these pieces take when all of them are in memory". When a piece is let go, the system is told those pages are not needed for now (this step is not done on Windows; the pages stay in the system cache until the system reclaims them itself). When the same file is mapped by several processes, the system keeps only one copy; this is operating system behavior and was not measured separately.

**The way a piece is read into memory was measured.** At first it was "touch every page", which is fast when the file is in the cache (14B 1.9 seconds), but when it is not, 14B takes 14.65 seconds, as slow as loading. Measured with [reference/map_cold.c](../reference/map_cold.c) on a 1.66 GiB file not in the cache (the Mac mini's built-in SSD):

| How it is read in | GiB/second |
|---|---|
| Touch every page, 1 thread | 1.0 |
| Same, 4 / 8 / 16 threads | 1.9 / 2.1 / 2.2 |
| First tell the system the whole range will be used, then touch | 2.4 |
| First read it once as an ordinary file in big blocks (8 MiB), then touch, 1 thread | 4.2 |
| Same, 4 / 8 / 16 threads | 4.7 / 4.3 / 4.6 |

So now it is read once in big blocks first (one thread is enough; the disk is the limit), then every page is touched. The cost is an extra copy when the file is already in the cache (14B from 1.9 seconds to 2.55 seconds, 1.5B from 0.05 seconds to 0.14 seconds). This comparison was measured on only one kind of disk in one machine; "reading a file sequentially is faster than page by page" is a design shared by all systems, but the ratio varies with the disk.

**Changes in the code.**

- `forward.c`: file mapping gains the Windows calls (there was only POSIX, and on Windows the whole part was not compiled); `image_hold` (read a piece into memory), `image_let_go`, `image_use_pool` (use the core's threads; otherwise the thread count is held to the number at file open, and measuring threads itself would stop working).
- `forward.py`: the original `Whole` is split in two. `Passes` is "reading the model through C's records" (a pass, sharing a pass, a job's memory); `Whole` lays out from the numbers into memory; the new `Mapped` maps a laid-out file. `Processor.open(arrays, beside=file)` decides which to use; `Processor(laid=None)` always loads.
- `image.py`: `lay` (lay out a model and write it next to the `.npz`, writing to another file name first and then renaming) and the command above.
- `engine.py`: hands the model file's location to the core; `numerics` uses the hash the mapped model records itself; on close, the mapped file is given back. The graphics card core receives the file location but does not use it.

**Not done yet.**

- Devices with only the laid-out file and no `.npz` (saving half the disk): for now the `.npz` must still be there, since comparing and falling back both rely on it.
- The graphics card core has no counterpart (its loading time is mainly in sending the weights to the card and recording).
- The MacBook was not run. There is no Linux machine to run on (it uses the same POSIX calls as macOS).
- Paths that are not ASCII also work (there are tests, run on Windows too). The file name is always `.img` next to the `.npz`; when one folder is shared by two kinds of processor, the later layout overwrites the earlier one (the other machine will find it does not fit and fall back to loading).

## x86 single token: the device measures its own thread count (2026-11-30)

Measured on a PC (12th-generation Intel desktop processor, 8 performance cores and 4 efficiency cores, dual-channel DDR4-3200).

That machine computes 8-bit products with the processor's VNNI instructions (used when present; otherwise a two-instruction form), which was already done.

**Something seen while measuring a single token: the thread counts were set for the Mac mini.** At startup the device defaults to "6 for one position, 8 for several positions". On that PC, several positions are fastest at 16 to 20 threads:

| Case (1.5B, PC) | Fixed 6 and 8 | 8 and 16 | Measured by itself |
|---|---|---|---|
| One job, one token | 43.5 milliseconds | 0.98 times | 0.97 |
| Reading 32 tokens at once | 105.4 | 0.71 | 0.71 |
| 4 jobs | 43.9 | 0.97 | 0.98 |
| 8 jobs | 52.1 | 0.88 | 0.89 |
| 16 jobs | 71.2 | 0.77 | 0.78 |

(0.5B on that machine: reading 32 tokens 0.90, 8 jobs 0.90, 16 jobs 0.87, one token 1.02, 4 jobs 1.04. Reading 300 tokens at once, fixed 8 and 20 is 0.65 times 6 and 8; that was measured before the fix below.)

Two things were changed:

- **The device measures its own thread counts.** The project already had code that measures these two numbers on the machine (`forward.threads_measured`); the device just did not use it at startup. Now it can be turned on with `serve --threads measured`: the processor core measures once the first time it gets a whole model (Mac mini 1 to 2 seconds, PC 2.5 to 8 seconds), and every model after that uses the measured counts. A device that gets only part of a model cannot measure and uses 6 and 8. On the PC it measures 4 to 10 for one position and 12 to 20 for several, close to the hand-tuned 8 and 16; on the Mac mini four measurements gave 10 and 10 twice, 6 and 8 once, 8 and 10 once, 2% to 8% faster than 6 and 8. **The default did not change; it is still 6 and 8**: if the machine is busy at startup it measures too few, and the engine cannot do anything else while measuring. Measuring 14B once takes 17.5 seconds (Mac mini, load about 20 at the time, measuring 4 and 8; at that time 4 jobs each writing one token took 75 milliseconds, the same as one job writing one token at 80 milliseconds).
- **A pass's small steps use the same threads as that pass's products.** As soon as the thread count for several positions grew, a flaw showed up: a pass computing only one position handed looking back at the earlier text to the big batch of threads for "several positions", waking them for a little work. On the PC, one 0.5B token was 24% slower because of it; on the Mac mini it could be reproduced by setting several positions to 14 threads (1.5 to 2 times slower). After changing it so that in a pass computing only one position every step uses the one-position thread count, it went back to 1.02 on the PC and 1.03 on the Mac mini.

Not checked, and to know: the measurement is "the machine as it is at that moment"; if the machine is busy at startup it measures too few, and it does not measure again afterwards. The counts measured are not exactly the same each time (on the Mac mini, 6 and 8, 8 and 10, and 10 and 10 have appeared). The MacBook and phones were not run; the phone's Swift device program does not take this path, and its thread counts are still given by settings.

## The structure of a pass: small steps are handed to threads too (2026-11-30)

When several jobs share a pass, the small steps other than products (normalization, narrowing, rotating positions, the activation function, adding back to the trunk) and the final "find the highest-scoring token for each position" used only one thread. The reason was not the machine but the program's own judgment:

- Before handing a small step over, it first estimates "is it worth it". That estimate underrated the small steps' work by about ten times, so steps of 4 to 16 positions were judged not worth it. In fact handing over once takes only 1 to 2 microseconds (measured on both machines), and one step of one position takes 1 to 10 microseconds.
- The scan for the highest score had no estimate; it was simply written as one loop: each position scans 150,000 scores, and 16 jobs take 1.3 milliseconds.
- The estimate for "looking back at the earlier text" was also about four times too low, so small models used only one thread when the context was under 200 tokens.

**The fix, with no new numbers.** Small steps of two or more positions are always handed to threads, with no estimate; the scan for the highest score is split by position; the estimate for looking back went from 2 to 8 (one key against one number is roughly the sum of a few weights); this is the only number in this change, and it was measured only on the Mac mini: 0.5B is 4% to 7% faster at a context of 60 to 200 tokens and 1% slower at 20 tokens, and 1.5B shows no difference. Measured separately first: changing only the small steps' estimate gets the whole gain, while lowering the products' threshold along with it actually hurts (0.5B reading 32 tokens 21% slower), so the products' threshold was not touched. From "estimate times 4" to "always hand over" the results were all the same, on both machines, so "let the device measure the threshold itself" was not done (it was considered; there is no second case that needs it). Both machines were measured with 8 threads; the MacBook and phones with only two or three performance cores were not measured.

**Old and new versions run alternately** (each job first reads 200 tokens; the ratio is new ÷ old time)

| Jobs sharing a pass | Mac mini, 1.5B | Mac mini, 0.5B | PC x86, 1.5B | PC x86, 0.5B |
|---|---|---|---|---|
| 2 | 0.95 | 0.92 | 0.98 | 0.97 |
| 4 | 0.87 | 0.82 | 0.92 | 0.90 |
| 8 | 0.89 | 0.83 | 0.96 | 0.88 |
| 16 | 0.83 | 0.76 | 0.90 | 0.86 |
| One job, one token | 1.00 | 0.91 | 1.02 | 1.00 |
| One job reading 32 tokens | 1.01 | 1.00 | 1.04 | 1.04 |

- This table was measured with the merged version, both machines running at the same time. The Mac mini was quiet (load about 6). The PC's resident program was paused, but that machine had other programs open, and the same case measured 42.7 and 52.8 milliseconds on two occasions; each cell in the table is the fastest of three alternating old/new runs in the same round.
- On the PC, "reading 32 tokens" is 1.04 for both models. In that case the steps were already handed to threads, and this change's judgment did not change; in every round the new version ran after the old one. I did not find the cause; it is listed as it is.
- 0.5B on the Mac mini is 9% faster per token, from correcting the estimate for looking back (a context of 200 tokens used to be judged not worth handing over). The same cell on the PC did not get faster.
- Single-stream writing (1.5B, Mac mini, nine questions): without guessing 0.97 times, with guessing 0.95 times. The guessing path benefits because a pass has to find the highest score for several positions.
- Midway, one version made a single token 5% slower: after the highest-score scan was moved into a function, the loop asked through a pointer every time "should the scores be handed out", and the compiler could not handle it as before. It was changed to ask only once per position. This was seen only by running old and new alternately.

**The previous round's "boundary for splitting by head" was measured again.** Its original reason was "the narrowing after it falls to a single thread"; after this change that reason is gone, so it had to be measured again: 2 to 4 jobs are still better split by head (0.78 to 0.93 times with 1000 tokens before), 5 and 6 the same, and at 8 splitting by head is 3% to 11% slower. The boundary stays at "at most half the thread count". Measured only on the Mac mini.

**A test added along the way.** When two tokens have the same score, the one with the smaller number is taken: this rule had no test guarding it (reversing it, every test still passed). Now every kind of core tests it, including sharing a pass; it was also run on the PC's real graphics card (the graphics card and the processor choose the same).

## More tokens for one read of the weights: guessing from the text (2026-11-30)

A single token is already up against the memory wall; to go faster, one read of the weights has to yield more than one token. This item looks at neither the machine nor the model: it is at the level of the algorithm, and the tokens written are exactly the same as before.

**How.** When a job writes on its own (not sharing a pass with others), it takes the last few tokens and looks in the text (the prompt plus what has been written) for where they last appeared; the tokens that followed there are the guess. These guesses are read into the same pass together with the last token; a pass tells what the model writes after each position, so correctly guessed tokens need no pass of their own, and wrong ones are rolled back as if never read. No other model is needed. The code is in `engines/guessing.py` (independent of the kind of engine), and the whole-number engine's `generate` turns it on by default (`WholeEngine(…, guesses=None)` turns it off; adding `--one-token-a-pass` at device startup also turns it off, used when measuring device speed).

**Two rules, neither a hard-coded number.**

- How many to guess at once is earned: if the whole of the last pass was guessed right it doubles (at most 16), otherwise it is the number guessed right plus one. Text that cannot be guessed reads at most one extra position per pass.
- Whether reading a few more positions pays off is measured by the device itself: the engine records how long a pass of each length takes (only the computation itself, not waiting for other jobs; a length is trusted only after three measurements, taking the lower median of the last nine), and guesses only when "the tokens expected to be written in addition" outweigh "the cost of this pass getting longer". The hit rate is learned separately by "how many tokens matched".

**From outside it looks the same as one token per pass.** When a pass writes several tokens, the engine has in fact already read a few more positions. The engine keeps track of how many extra positions each job has read: when someone asks it how far it has read, exports its state, rewinds it or drops it, the extra ones are rolled back first; the same if the caller stops listening midway. So the existing ways of handing over, taking over and spot checks need no change.

**A number independent of the machine: tokens written per pass** (letting the model write its own answers and replaying them, `reference/guess_from_text.py`; the replay uses rules a little simpler than those finally put in the engine: matching at most 3 tokens, not counting cost)

| Kind of answer | 1.5B | 0.5B |
|---|---|---|
| Short Q&A (4 questions) | 1.2 | 1.2 |
| Summarizing a passage | 3.3 | 8.3 |
| Fixing a few typos and handing the whole passage back | 2.6 | 3.8 |
| Renaming one variable and handing the whole program back | 1.9 | 1.7 |
| Translation | 1.03 | 1.04 |

**Measured through the engine** (on and off run alternately; the tokens written were the same every time; `guess_in_engine.py` (an unpublished experiment script))

| Kind of answer | PC x86 processor, 0.5B | PC x86 processor, 1.5B | Mac mini, 0.5B | Mac mini, 1.5B | PC graphics card, 0.5B | PC graphics card, 1.5B |
|---|---|---|---|---|---|---|
| Short Q&A | 1.14 times | 1.16 | 1.06 | 1.08 | 0.99 | 1.01 |
| Summary | 4.28 | 2.82 | 2.91 | 2.41 | 3.23 | 2.11 |
| Picking out sentences | 5.73 | 1.38 | 4.14 | 2.10 | 4.88 | 1.06 |
| Changing a program | 1.54 | 1.83 | 1.13 | 1.23 | 1.23 | 1.68 |
| Fixing typos | 3.14 | 2.62 | 3.29 | 1.93 | 2.40 | 1.77 |
| Translation | 1.00 | 1.02 | 0.96 | 0.94 | 0.98 | 0.99 |
| Total | 1.50 | 1.38 | 1.32 | 1.25 | 1.31 | 1.20 |

- The PC was measured when quiet (resident program paused). The Mac mini was taken by another project at the time (load 35 to 55), and timing was unsteady; translation being 4% to 6% slower was measured under those conditions, while on the quiet PC it was flat. The same holds when two jobs write each on their own at the same time on one engine (1.32 times in total, translation 0.96).
- **Ordinary Q&A is only 1.0 to 1.16 times.** The total of 1.2 to 1.5 times comes from tasks that copy the prompt (summaries, fixing typos, changing a program, picking sentences); the 9 questions were written by me, and how much each of these kinds makes up in real use decides the actual ratio.
- The two graphics card columns were measured before "one-position products use a hand-written kernel". After that, one position got cheaper and several positions did not change, so the benefit of guessing on the card will be a little less than in the table; not measured again.
- **On the graphics card it first measured no speedup**, because the card's core has to record each new length the first time it meets it, those few passes are especially slow, and once the engine measured them it stopped guessing. After the "trust" rule was changed so those passes cannot skew it (trust only after three measurements, take the lower median), the card benefits too. This rule was changed because of how the card behaved, but the rule itself does not mention the card: it applies to any device whose "first pass is slower".

**Not done, not checked**

- The MacBook was not run. Phones do not benefit yet: the phone's device program is written in Swift, has its own writing loop, and does not have this feature yet.
- 14B was not run; model families other than Qwen2.5 were not run.
- No guessing when several jobs share a pass: there it would overlap with the front's "small model guesses first, big model checks", which has to be agreed with whoever is in charge of the front first.
- It only looks for repeated pieces in the text.
- (2026-12-08) Models with layers that keep a matrix (Qwen3.5 onward) used to not guess; the processor core now does, see "Processor core: layers that keep a matrix can guess ahead too".

## Graphics card: many jobs share one pass (2026-12-01)

On the same RTX 4070 Ti with 1.5B, the whole-number engine's batching was best at 16 jobs with 558 tokens per second, and above 16 it actually dropped to around 280. This section finds the causes, changes what can be changed, and records how far it got. All measured on that card (resident program paused, no other work on the card; each job first reads its own earlier text, then writes 64 tokens each, taking the faster of two rounds). Scripts: `whole_card_throughput.py` (an unpublished experiment script), `whole_card_shared.py` (an unpublished experiment script).

**Causes (measured before the change)**

- **Only 16 seats, 1 GiB.** Jobs sharing a pass have to sit side by side in the same block of memory on the card (a recorded pass has the tensors' addresses written in, so what each job remembers has to be moved into that block). Each job takes memory as large as "the most it can read" from the start (59 MB for 2048 positions), 1 GiB seats only 17, and the program hard-coded at most 16. With 32 jobs, every pass swaps half of them out and moves the other half in: a pass goes from 30 milliseconds to 58.
- **Looking back (attention) is computed as "number of jobs × how far back".** The old method copied what each job remembers, converted it to wide numbers, and then did many small matrix products: about 90 nanoseconds per job, per position, per layer. The 8-bit products themselves are done by the vendor's library and are much faster (256 positions, seven products in one layer, 0.44 milliseconds in total).
- **A pass has a fixed cost of about 20 milliseconds** (about 2,800 small steps), regardless of the number of jobs.

**What changed**

- **Memory grows with how much is read.** A job first takes memory for 64 positions, doubling when it reads past that, up to the most it can read. Most jobs read only a small part of the limit.
- **Seats are made as needed, at most 256 jobs per pass** (`card.TOGETHER` is seven sizes from 4 to 256), and how far back is split into six levels (64 to 2048).
- **Looking back is now a kernel of our own that reads in place.** It reads what each job remembers directly (16-bit, as is), only as far as that job has read, and the scores, the fraction each position gets and the weighted sum are all done inside the kernel with the spec's rounding. When opening a model the card compares it with the original separate steps on boundary values, and does not open if they differ. Where this version of PyTorch cannot compile the kernel, it takes the original path as before.
- **A seated job is stored only once.** After a job moves into a seat, its own copy is let go; when it leaves the seat (to grow, to be computed alone, to be read out) a new copy is made and moved out. When the card cannot hold both old and new copies, what is being moved is first put in the machine's memory and moved back (a few seconds each time, see below).
- **The core decides which jobs share a pass.** A kernel that reads in place lets jobs of different lengths share a pass (the short ones do not have to look as far back as the long ones); the condition is that every job has memory as large as the longest one's, which is done only when the card can hold it, otherwise passes are split by memory size.
- **"How much is left on the card" is now computed honestly.** It used to be "the free the driver reports plus what PyTorch keeps unused". This card's driver borrows system memory without an error once the card is full, and from then on the free it reports never reaches zero, so this number would never show a shortage; in reality, once it borrows it is tens of times slower. Now it is "the card's own total minus what other programs use, minus what we use", and when the cache PyTorch keeps unused is about to fill the card, it is given back. A job that does not fit is **refused in words** (for example "the card has no memory of its own left for a job to remember 1024 positions"), and the other jobs go on as usual.
- A pass that could not be made records how much was left on the card at the time, and is not tried again until there is more than that (trying once costs several passes' time and throws away everything recorded).

**How bit-identity was checked**

- `whole_card_shared.py` (an unpublished experiment script), 1.5B: 36 jobs with 5 to 1500 tokens of earlier text, each writing 24 tokens, 900 positions in all. At each position the scores of all 151,936 tokens are hashed and compared three ways: sharing a pass (all 36 in the same pass), each computed alone on the same card, and the processor core. **All three are the same everywhere.** Split passes (by memory size, 3, 6 and 9 per pass, with 15 times in between where a job grew and changed seats) were checked too, and were likewise all the same.
- 0.5B (whose head width and way of sharing memory differ from 1.5B), likewise 36 jobs and 900 positions, all three the same everywhere.
- The six hashes of a single 1.5B job match the records. The two test files were run in full on the card (see "Tests" below).

**Measured** (tokens per second, all jobs together; in brackets the card's wattage at the time)

| Jobs at once | 1 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| Before the change (short earlier text; that time each job wrote 128 tokens) | 94 (61) | 558 (129) | 269 (110) | 277 (118) | — | — |
| Short earlier text (7 tokens) | 102 (48) | 762 (84) | 1,576 (83) | 2,306 (94) | 2,709 (113) | 2,705 (125) |
| Earlier text 500 tokens | — | 640 | 1,115 | 1,478 | 555 ※ | Refused |
| Earlier text 1500 tokens | — | 491 | 775 | 633 ※ | Refused | — |
| Mixed lengths (7 to 1500 in turn) | — | 588 | 346 ※※ | Refused | — | — |

- ※ These two cells are where more than half the memory is used: when jobs sit down (and when the 500-token jobs reach their 12th token and all move up to the next memory level together), the card cannot hold both old and new copies, so they have to be moved through the machine's memory, about three to five seconds each time. Each job writes only 64 tokens, so these seconds take most of the time. During this round, other programs on the card took 1.3 to 1.7 GiB; two hours earlier, when they took only 0.5 GiB, these two cells did not need such moves and measured 1,723 and 986. In other words, that is the speed while writing steadily, and sitting down and changing level cost a few extra seconds: in the same round, changing 500 tokens × 128 jobs to write 256 tokens each gives 1,146 tokens per second in total (likewise with 5 moves).
- The cells with numbers in the table were measured in the same round with the final code (mixed lengths at 64 and 128 in a later round); the two "Refused" cells for 256 × 500 and 128 × 1500 were measured at the previous commit (after which only returning the cache and the conditions for splitting passes changed).
- "Refused" means individual jobs are refused in words: 256 jobs of 500 tokens each need 7 GiB of memory, which with the model's 2.3 GiB and what other programs take does not fit on this 12 GB card. Before the change and halfway through it, this case got stuck entirely.
- ※※ Mixed lengths: 16 jobs in one pass, 588 (131 when split by memory size). For 64 jobs to share a pass, each must take the longest one's memory (59 MB, 3.8 GiB in total, and twice that when sitting down); during this round the card could not hold it and fell back to five passes split by size, 346; when the card was emptier (other programs taking only 0.5 GiB), 64 in one pass measured 1,345. 128 jobs were refused in words in the second round. **Mixed lengths with many jobs is this structure's weakest point**, see the next section.

**How much one job takes, how many fit** (1.5B; per position per layer, 2 memory heads × 128 numbers × keys and values × 2 bytes × 28 layers = 28,672 bytes)

| Positions read | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|
| One job's memory | 1.9 MB | 3.7 MB | 7.4 MB | 14.7 MB | 29.4 MB | 58.7 MB |

The card's 12 GB, minus the model's 2.3 GiB, other programs (0.5 to 1.7 GiB while measuring) and recorded passes (passes for reading earlier text and shared passes, 1 to 3 GiB in total, given up when short), leaves about 6 to 8 GiB for jobs; and sitting down is best with twice the room, or it has to go through the machine's memory. Measured to fit without such moves: 64 jobs at 500 tokens or less, 32 jobs at 1500 tokens.

**Tests**

- On the mini (no card; the card's core computed by PyTorch on the processor): 1,366 unit tests and 527 at the whole-number engine level all pass. The new tests cover: 40 jobs in one pass, taking turns when there are fewer seats than jobs, the results unchanged before and after memory grows, a seated job stored only once, restoring the original state when seats cannot be made, different lengths in one pass and split by size, recorded passes counting only the token-choosing memory, passes that could not be made not being tried again, recorded passes stepping aside, and how the card's free is computed (with a fake driver, including after it lends). Seven deliberately broken versions of the seating were all caught by the tests.
- On the card (RTX 4070 Ti): the two test files for the whole-number spec and the whole-number engine were run in full, 1,248 passed (38 skipped, for things that machine does not have). The first time on the card, 20 failed, because a method I added clashed in name with an existing attribute in the recorded-graph core; the card's subclass can only be reached on a real card, so the mini cannot catch this kind of error.

## Graphics card: memory read and written in place, the products' end merged into one step (2026-12-01, later the same day)

The problems left by the previous section (sitting down needs twice the room, changing level together, mixed lengths needing every job to take the largest memory) all come from "a pass knows only one block of tensors, so jobs sharing a pass have to move into the same block of seats". This section removes that, and also merges the end after the products. Measurement conditions as in the previous section (the same card, 1.5B, each job writing 64 tokens; other programs on the card taking 1.3 to 1.5 GiB).

**What was done**

- **A pass is told where each job's memory is (its address) and reads and writes in place.** What each job remembers stays in its own tensor; a pass gets a table of addresses (one address per layer, per keys and values, per memory head). The addresses are data handed to the kernel, not pointers written in at recording time, so the same recording can be used for any job. The looking-back kernel reads by address; a new kernel writes this pass's keys and values by address. Positions that only fill up the pass are written to a block of memory nobody reads.
  - No seats, no moving in and out: jobs of different lengths always share one pass, with nobody's memory enlarged; a pass holds at most 256, depending only on whether the card can hold each job's own memory.
  - Passes that read earlier text also read and write in place, and recording no longer records one copy per memory size.
  - This path is taken only when there are our own kernels (cards where this version of PyTorch can compile them). Where they cannot be compiled, as before: jobs sit in seats, a pass copies out what is remembered, and passes are split by memory size.
- **The products' end is merged into one kernel.** The library gives a 32-bit sum per run; it used to be converted to 64 bits, multiplied by each run's ratio, summed over runs and then rounded, four steps all moving large 64-bit tensors. Now one kernel takes the 32-bit sums directly and finishes. At 256 jobs, each product's end went from about 190 microseconds to 21, and a pass's step count from 6,730 → 5,548.
- **"This machine has no room right now" is its own kind of refusal** (`NoRoom`): it is thrown when there is no memory on the card for some job, and the front can use it to switch to another line or wait for room; a job reaching its own limit is still an ordinary refusal.

**Measured** (tokens per second in total)

| Jobs at once | 1 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| Previous section (when merged) short earlier text | 102 | 762 | 1,576 | 2,306 | 2,709 | 2,705 |
| Now short earlier text | 103 | 861 | 1,919 | 2,808 | 3,819 | 4,103 |
| Previous section earlier text 500 tokens | — | 640 | 1,115 | 1,478 | 555 | Refused |
| Now earlier text 500 tokens | — | 704 | 1,281 | 1,635 | 1,918 | Job 232 refused |
| Previous section earlier text 1500 tokens | — | 491 | 775 | 633 | Refused | — |
| Now earlier text 1500 tokens | — | 533 | 815 | 993 | At the edge: see below | — |
| Previous section mixed lengths | — | 588 | — | 346 | Refused | — |
| Now mixed lengths | — | 653 | — | 1,553 | 1,915 | — |

- With no seats to move, using more than half the memory no longer drops: 500 tokens × 128 jobs 1,918 (previous section 555), 1500 tokens × 64 jobs 993 (previous section 633).
- 500 tokens × 256 jobs: the first 231 fit, and the 232nd was refused in words (`NoRoom`) halfway through writing, when its memory had to grow to 1024 positions. That is roughly this card's limit at the time: 231 × 29.4 MB = 6.6 GiB, plus the model's 2.3 GiB, other programs' 1.4 GiB and recorded passes of about 1 GiB. **The measuring script stops at the first refused job, so whether the other 231 can still share a pass as usual after the refusal was not seen**: their next pass needs a new recording, and the jobs' memory can grow until only 256 MB is left on the card, so it may fail and fall back to splitting in half or running each alone. This is the first thing to check next.
- 1500 tokens × 128 jobs (7.5 GiB of memory) is right at the edge: in the first round of measuring all 128 fit, and in the second round the 123rd job was refused in words while reading earlier text (I guess the passes recorded in the first round were still taking room; not verified). Likewise only seen up to the first refusal.
- Mixed lengths are now one pass: 64 jobs 1,553 (previous section five passes split by size, 346), 128 jobs 1,915 (refused in the previous section; they actually need only about 3.6 GiB, and the card used at most 6.27 GiB).
- The memory taken on the card at the same time also went down: short earlier text with 256 jobs at most 3.93 GiB (previous section 5.12).

**Bit-identical**

- `whole_card_shared.py` (an unpublished experiment script): 1.5B and 0.5B, 36 jobs of different lengths each in one pass, 900 positions, shared = alone on the same card = processor core, all the same. On this path, the two sides of "shared = alone on the same card" go through the same set of kernels and do not count as independent evidence; what counts is the comparison with the processor.
- 14B's first 24 layers on the card (a slice of the model, giving no scores), reading 32 positions and then 8 one at a time: the output hashes are the same as before the change.
- When opening a model the card compares one more thing itself: the kernel that writes by address against writing directly (two separately placed blocks of memory of different sizes, the first, last and a middle slot of each memory head, including numbers at the limits). Writing to the wrong address gives no error message at all, so if it does not match the model is not opened.

**How the card's kernels are tested on a machine without a card**

The card's kernels are CUDA source text, which used to run only on the card; on the mini only a Python rewrite of them could be tested. Now `tests/kernels_on_a_processor.py` compiles **the same source text** for the processor with a few dozen lines of stand-ins: a block of threads is that many real threads, and "wait until everyone arrives" in the kernel really waits. (From 2026-12-04, on systems that allow the choice, they take turns on the same system thread instead; see the end of this part.) So:

- Every kernel can be checked against the spec on the mini (one-position products, the end for several positions, looking back, writing by address).
- These kernels can be handed as injected kernels to "the card core on the processor", so the whole engine's tests (jobs not affecting each other, rolling back and re-reading, sharing a pass, moving state to another machine…) all run one more time on the "read and write by address" path. The first run caught an error (in the stand-in itself: the tensor handed to the kernel was a temporary copy, reclaimed right after its address was taken).
- Deliberately broken checks: 12 in the kernel source (including a race from one missing wait), 8 in how the address table and positions are computed, 2 in writing by address, all caught in the end. Two were not caught at first (addresses in the wrong order with several memory heads, still using the old address after memory grew), and tests were added.

**Tests**: on the mini, 1,601 unit tests and 759 at the whole-number engine level passed (the latter including all tests parametrized by kernel being run with the processor stand-ins for the two "read and write by address" kernels, about six and a half minutes). On the card: the two test files were run in full, 1,252 passed (38 skipped). The processor stand-ins are very slow on Windows (every block of threads opens real threads), so machines with a card do not run the stand-in versions of those two kernels, and the real card runs the same path; the stand-ins' own four kernel tests pass on that machine too.

**The stand-ins changed to take turns (2026-12-04)**

- Why: the whole-number engine level tests ran for 2,027 seconds on a busy mini, over the 30-minute limit for merging. Measuring a single test, 30 of 31 seconds were in the stand-ins: in the kernel for weights stored in blocks, one row is 32 threads passing numbers to each other, so 256 rows × 3 positions is over twenty thousand real threads, and every pass of a number has all of them switch through the system scheduler; the busier the machine, the slower the switching.
- The fix: the threads of one block all run on the same system thread, and each one, on reaching a point where it must wait, hands the processor to the next one that has not finished; by the time it comes back around, every other one has reached the same waiting point (or finished), which is exactly "wait until everyone arrives". Switching does not go through the system scheduler, measured at 0.44 microseconds each time, and is no longer affected by how busy the machine is. Neither the kernel source nor the way it is called changed.
- The order of turns is fixed, so an error from one missing wait might happen to be hidden by the order (the one that writes first is always ahead), so odd-numbered blocks start in reverse. Removing each of the 12 waits in the kernels one at a time, the tests go red for every one; the 13 earlier breakages of the kernel for weights stored in blocks are all still caught.
- The real-thread method is kept (compile with `-DREAL_THREADS`; Windows has no switchable contexts and always uses it), and one test checks that the two methods give the same results.
- Trimmed along the way: the tests of the kernel for weights stored in blocks used to run once for each of the model's two kinds of score table (it does not touch scores), and now run once; each product tries only the first 20 rows (every kind of row more than twice, and the last block not full; with the original 256 rows every block was full, so "a block that is not full must not write out of bounds" was in fact not tested). This group went from 340 seconds in total to 1.2 seconds.
- Measured (the same mini, load around 4): the group for the layer that keeps a matrix on the card core 19 → 4 seconds; the group for guessing the next few tokens 235 → 23 seconds. Not rerun on Windows, where the path did not change; cross-compiling from the mini with zig for Windows and Linux both succeed.

## Graphics card: when the card is full (2026-12-01, afternoon)

The first thing left by the previous section: when the card is given more jobs than it can hold, apart from the refused jobs, the rest must still share a pass as usual. The earlier measurement stopped at the first refusal, so nobody had seen what happens after a refusal. This section measures first, then changes. Script: `whole_card_edge.py` (an unpublished experiment script) (after jobs read their earlier text, they write round by round; refused ones are left alone and the rest continue; a few new jobs come at the quarter mark; each round reports how many are writing, how passes are split, and how long it takes). Conditions as before (the same card, 1.5B, other programs on the card taking 1.3 to 1.5 GiB).

**Measured first: what happens without keeping room** (running the same script on the version merged in the previous section)

- 160 jobs each reading 1500 tokens: 130 finish reading, 30 are refused. After that **every round is split in half into two passes** (65 + 65): the jobs' memory fills the card until only 256 MB is left, and the pass with all 130 together cannot be made. 757 tokens per second in total.
- 256 jobs of 500 tokens each, and 300 of mixed lengths: after the refusals the rest go on in one pass as usual. In these two cases the card still has room to spare.
- An error was also seen (see below): when 256 jobs reached their 13th token and their memory had to grow together, 170 were refused at once.

**What changed**

- **A job's memory must first leave room for the passes that will use it.** When a job is created, or its memory has to grow, besides what it needs itself the card must also have room left for: a pass for reading earlier text (used by newly arriving jobs), the pass of these jobs together (sized by the number of jobs, and how far back by the one that has read the most), and what choosing tokens needs on each replay. Passes already recorded are counted in. If the room is not there, that job gets `NoRoom` (when it cannot even be created, the message is "the card has no memory of its own left for another job"). A job holding only a slice of the model neither shares nor gives scores, and keeps room only for its own pass.
- **"How much a pass uses" is estimated again from what was measured on the card.** (This formula was later measured to be off on other models and was replaced by what the card reports: see the section "The room kept follows what the card itself says".) How much each recorded pass actually takes was measured: the layers pass at 16/64/256 positions is 24/48/134 MiB, the scoring pass 42/174/618 MiB, and a pass reading 256 positions of earlier text at once 134 to 162 MiB. The formula was split in two: layers = 20 MiB + 60 × feed-forward width × positions; scores = 20 MiB + 18 × vocabulary size × positions needing scores. This is the estimate used for "refuse in words first", and it was checked only on this card with this model.
- **When recorded passes step aside for each other, start from the least recently used and stop once there is enough.** It used to be that when the card went over the line after a new recording, all the others were thrown away; and when a recorded pass had to replay and there was not enough room, it simply failed.
- **An error: after a job grew, its old memory was not given back to the card right away.** To compute the address table, I kept "the tensors and their addresses" together; after a job switched to new tensors, the old ones were held by this record and let go only at its next pass. When many jobs grew together in the same round, each temporarily took two copies, and the card was falsely full. It was changed so the record is cleared as soon as the memory changes.
- **Each job's memory is now one whole block.** It used to be one tensor for the keys and one for the values per layer, 56 small tensors for 28 layers; now it is one block, and each layer takes its slice. This only took the jobs that could grow from 62 to 77, not much help, but it saves many small allocations, so it stays.

**Measured** (the same script; "after" is the total tokens per second after the last refusal)

| Case | Not keeping room (the previous section's version) | Now |
|---|---|---|
| 256 × 500 tokens (all growing together at the 13th token) | 86 grow, 170 refused (mainly the "old memory not freed" error, not the lack of kept room); after that 94 in one pass, 2,022 | 164 grow, 92 refused; after that 164 in one pass, 2,067 |
| 160 × 1500 tokens | 130 finish reading; after that every round split in half, 757 | 125 finish reading; after that one pass, 1,097 |
| 300 of mixed lengths | After that 205 in one pass, 2,197 | After that 200 in one pass, 2,213 |

- Now all three cases have: no splitting in half, no running each alone, and no pass recorded again after the last refusal; jobs arriving midway are taken if they fit (recording one more pass for reading earlier text for them) and refused if not, without affecting the other jobs.
- 1.5B and 0.5B are bit-identical to the processor (36 jobs of different lengths each), and the hash of the 14B slice did not change. Short earlier text with 1/16/64/256 jobs = 105/884/3,031/4,642, no slower (this set was measured at the commit before the "old memory not freed" fix; after it only that spot and the refusal when moving state in changed). The two test files were run in full on the card, 1,254 passed.
- The cost: the room kept is on the conservative side. At 256 jobs it keeps about 2 GiB, while the measured recording sizes need about 1.35 GiB; converted, that is about twenty-some fewer jobs reading 1024 positions (this is computed; the same cell was not measured again with room-keeping turned off).
- A refused job still holds what it has already remembered (the 92 in the 256 × 500 cell take about 1.3 GiB in total): its state is still there and can be moved to another machine; after it is moved away or given up, it has to be forgotten on this machine before the card frees up.
- A job's state moved to a card that cannot hold it is likewise `NoRoom`, and this machine keeps nothing of it.

## Sampling: every machine draws the same token (2026-12-01, early evening)

Up to here, the whole-number engine could only take the highest-scoring token; when a request carried a temperature it answered "not offered", and the front answered with the highest score instead and said so. Now it draws by temperature and seed, and **on any device, any core, however a pass is cut, it draws the same token**: the processor, the graphics card, the phone device written in Swift; writing token by token, rereading a whole passage, guessing and checking, many jobs sharing a pass, all the same. So another device can recompute an answer that was sampled and compare it token by token, and a job switching to another machine to keep writing does not take a different path.

**How it draws** (the spec is "choosing a token by chance" in `reference/integer_spec.py`, all whole numbers):

1. **The number drawn depends only on the seed and the position.** Philox4x32 with ten rounds, the key is the seed and the counter is the position (the position where the scores are, counted from 0; the same definition as the floating point engine), taking the first two words to make 64 bits. It does not include the job name and does not look at who else is in the same pass: so any position can be redrawn on its own. Our own version matches the three sets of answers published by the authors.
2. **The temperature is taken to 1/1024** (halves rounded up), at least 1/1024 and at most 1024. Comparing from a 64-bit floating point number, multiplying by powers of two, adding a half and dropping the fraction are all exact, so every machine given the same number gets the same whole number. Anything that is not a positive finite number is refused, not quietly treated as 0.
3. **A token's weight**: how far below the highest score it is, divided by the temperature, taken to 1/4096 (halves rounded up), and looked up in a table giving exp(−x/4096), accurate to 2⁻⁴⁰. The table itself is built with whole numbers only (exp(−1/4096) computed to 200 bits from the exact fractions of the series, then multiplied repeatedly, dropping everything past 200 bits each time), 116,405 entries; weights below that are 0 and can never be drawn. The table's hash is written in the tests, and it differs from floating point exp by at most half a unit.
4. **Draw**: add up the weights in token number order; the token drawn is the first whose running sum exceeds "the number drawn × the total ÷ 2⁶⁴ (dropping the fraction)". No division by the total, no fractions.

The first version has only temperature and seed (the contract's `Sampling` has just these two). Keeping only the top few, or only the top share of cumulative probability (top-k, top-p), is not in it: engines apply them in different orders, and which one to match had to be decided first. (Added on 2026-12-06: see the next section.)

**Written four times, checked against each other.** The spec (Python's big integers), the one the processor core uses (`engines/whole/chance.py`, numpy), the one the graphics card uses (`card.Card.drawn`, adding up with 64-bit integers on the card), and the one the phone device uses (`phone/device/Chance.swift`, the table built with 200-bit repeated multiplication in four 64-bit words, checked against the spec's table by hash when enabled, refusing to draw if they do not match). The tests compare all sorts of scores (several tokens with the same score, gaps far beyond the weighted range, both ends of 32 bits), temperatures from lowest to highest, and both ends of seeds and positions, and the four draw the same token; at the engine level, for every kind of core, "drawing token by token", "rereading a whole passage", "the guessing path" and "six jobs in one pass each with its own seed and temperature, two of them taking the highest score" are compared, and all equal what the spec draws from the spec's scores. On real models (the PC's card, 0.5B and 1.5B): 12 jobs of different lengths (reading 5 to 505 tokens) sharing a pass, 8 of them sampling, wrote token for token the same as the processor core writing each on its own.

**How far the drawn probabilities are from the original model** (`sampling_distance.py` (an unpublished experiment script); 12 texts with 427 positions in all, computing the probabilities exactly at each position and comparing, not relying on sampling; the numbers are total variation distance, that is, how much the probability of any set of tokens can differ at most):

| | 0.5B | 1.5B |
|---|---|---|
| The sampling step's own error (against a floating point softmax of the same whole-number scores), temperature 0.3 / 0.7 / 1.0 / 1.5, mean | 8e-5 / 1e-4 / 9e-9 / 2e-5 | 6e-5 / 8e-5 / 1e-8 / 2e-5 |
| Same, maximum | 4e-4 | 4e-4 |
| Of which, after removing "temperature taken to 1/1024" (the reference softmax using the same rounded temperature), maximum | 3e-5 | 3e-5 |
| From the softmax of the original model's (floating point) scores, mean over the four temperatures | 0.08 to 0.13 | 0.09 to 0.15 |
| Positions where the highest-scoring token is the same as the original model's | 90.9% | 90.2% |

So the sampling step adds almost no error (within four ten-thousandths, mainly from the temperature's grid); the tenth away from the original model is the gap from making the model whole-number itself, already there when taking the highest score (last row), not something sampling brings.

**The cost, and why sampling is in the core.** The first version put sampling at the engine's upper level: the core handed over the whole row of scores and the engine drew with numpy. The spec was right, but on the card it was expensive: a row is 151,936 numbers (608 KB), moved off the card for every token and then added up on the processor (about 1 millisecond per row, about the same measured on the mini and the PC). And as soon as one job in a pass wants to sample, the scores of every job in the whole pass have to be moved. After measuring, it was changed to **draw in the core**: the engine hands the temperature and seed to the core, the processor core draws in the machine's memory, the graphics card draws on the card, and only two numbers go back and forth per pass, "each row's total" and "the token drawn".

The PC's graphics card, each job first reading 7 tokens, the median of 32 rounds (each round one more token per job), tokens per second (other programs on the card taking 1.4 GiB):

| 1.5B | 16 jobs | 64 | 256 |
|---|---|---|---|
| All take the highest score | 942 | 3,643 | 6,085 |
| One samples, the rest take the highest score | 916 | 3,506 | 5,986 |
| All sample | 897 | 3,081 | 4,847 |
| (First version, moving off the card to draw) one samples | 685 | 1,736 | 1,928 |
| (First version, moving off the card to draw) all sample | 441 | 587 | 669 |

| 0.5B | 16 jobs | 64 | 256 |
|---|---|---|---|
| All take the highest score | 2,035 | 6,363 | 12,127 |
| One samples, the rest take the highest score | 1,787 | 6,204 | 11,727 |
| All sample | 1,918 | 5,099 | 7,990 |
| (First version) all sample | 546 | 561 | 602 |

- Drawing 256 rows on the card adds about 10 milliseconds, the same for both models (it depends only on vocabulary size and the number of rows). So the smaller the model and the faster a pass, the larger the share taken by sampling: for 1.5B, all sampling is 80% of taking the highest score; for 0.5B, two thirds.
- This table's "all take the highest score" is higher than the numbers in the section "many jobs share one pass" above (256 jobs 6,085 vs 4,642). The two were measured differently (there each job writes 64 tokens, measured with the pool's concurrency; here jobs are shorter and only the median of each round is taken); I suspect the difference is there, but it was not measured separately. Each table can be compared within itself; do not compare the two with each other.
- In the 0.5B, 16-job cell, "one samples" (1,787) is slower than "all sample" (1,918); this is measurement noise (a round is only 8 milliseconds, and the difference is under 1 millisecond), not really slower.
- The room kept for choosing tokens changed along with it: sampling does 16 rows at a time, so a big pass needs no extra room; a pass of 21 jobs or fewer keeps less than 20 MB extra. This number is computed from tensor sizes, not fitted to measurements on some card.

**Scope and not done yet**

- The cost was measured only on one card, with two models, and with short jobs that come and go together; long text and jobs arriving and leaving over time were not measured. On the processor core the only cost figure is "about 1 millisecond per row"; a whole pass was not measured (a processor pass of 4 jobs is about 40 milliseconds, estimated at a tenth more; this is an estimate).
- The app on the phone has to be rebuilt in Xcode to get sampling (the project file already includes the new file, but it cannot be built and verified here); the device built on the Mac from the same Swift source was checked.
- The floating point engines (torch, MLX) each have their own way of drawing, and draw different tokens from the whole-number engine; "the same seed gives the same token on every machine" holds only among whole-number engines.
- Keeping only the top few and cumulative probability (top-k, top-p) are not there (added on 2026-12-06: the next section).

## Sampling: keeping only the top few, cumulative probability, penalizing tokens already written (2026-12-06; spec, token chooser, engine and choosing on the card all done, checked and measured on a real card; phones not yet)

**Why.** The sampling settings recommended by the model card could not get through the entry point then: Qwen3.6-35B-A3B with thinking on recommends temperature 1.0, top_p 0.95, top_k 20, presence_penalty 1.5 (thinking off 0.7 / 0.80 / 20 / 1.5, coding 0.6 / 0.95 / 20 / 0; Qwen4-35B-A3B with thinking on has presence 0). The entry point accepted only 1 for top_p and only 0 for the two penalties, and had no top_k (it takes them all now). Two sides had to change: the token-choosing rules and the state of cores and jobs on the core side; the extra fields the contract carries, the wire and the entry point on the entry point side.

**The rules** (a to i of "choosing a token by chance" in `reference/integer_spec.py`; all whole numbers, and leaving a field out means the original behavior). The token after position p is chosen like this:

1. **Count the tokens written.** The job says from which position to count (`counted_from`, which the entry point sets to the prompt's length), and c[t] is how many times t was read between position counted_from and p. Only tokens written by this answer count: the prompt does not, nor do answers from earlier turns in the prompt; tokens written while thinking and tokens filled in by a forced grammar do count.
2. **Penalize.** s'[t] = s[t] − presence × (c[t] > 0) − frequency × c[t]. The two penalties are taken to 1/4096 (the unit of scores, halves rounded up), positive or negative, and the engine accepts ±8. Everything after this uses s', temperature 0 included.
3. **Allowed tokens** (constrained writing) are masked as before.
4. **Temperature 0**: among the remaining tokens, the one with the highest s', ties going to the smaller number; the steps below do not apply.
5. **Ranking**: by s' from high to low, ties with the smaller number first.
6. **top_k**: keep the first k in the ranking (keep all if there are fewer than k). Exactly k, never more.
7. **Weights**: from the original table, with the highest score being the token ranked first.
8. **top_p** (taken to 1/65536, halves rounded up; only 1.0 itself means "keep all"): from the first in the ranking downwards, take the shortest run whose weights add up to at least ceil(top_p × total ÷ 65536), where the total is everything kept by step 6. The token at which it is reached is kept, the next one is not.
9. **Draw**: add up the weights of the kept tokens by token number (not by ranking); the number drawn is the same as before.

That is, temperature first, then top_k, then top_p (the share computed among the temperature-adjusted weights of the top k).

**Why this order.** These settings were published for servers of the vLLM, SGLang and transformers kind, which use this order; llama.cpp by default puts top_k and top_p before the temperature (keeping more tokens when the temperature is not 1), and its penalties count the prompt too and look only at the last 64 tokens. At temperature 1 the two orders are the same; at 0.7 and 0.6 they differ, and the former kind is followed. Two places deliberately differ from vLLM's floating point method: on ties, it keeps everything tied with the k-th (floating point ties are rare), while here penalties are whole numbers and create ties, so it is set to exactly k, smaller numbers first.

**Checked by several models** (The Crucible: GPT-6.2 Astra, Gemini 4 Carbon, Grok 4.7, each checking the source code online, without seeing each other; before starting). All three agreed on the order and on "only count the tokens written this time", and all pointed out the following, which have been put into the spec:

- top_p × total can exceed 64 bits (2¹⁶ × about 2⁵⁸). The spec states an equivalent computation: floor(total ÷ 65536) × top_p + ceil((total mod 65536) × top_p ÷ 65536), staying within 64 bits throughout; a test checks the two computations agree. Penalized scores can exceed 32 bits (frequency × count up to 2³³), so 64 bits are used throughout.
- Which tokens are kept follows the ranking, while drawing follows token numbers: two different orders; on the card, after sorting, it has to be put back in token number order before adding up, or top_p set to 1 would draw a different token than before.
- A top_p very close to 1, like 0.99999, becomes 65536 (the same as not set) with halves rounded up. It was changed so that only 1.0 itself is 65536, and everything else is at most 65535.
- Counting the tokens written from the start every time is quadratic in the answer's length. The job's state keeps a list by position (cut at the end on rollback, the front part copied on fork, carried along when moved), plus a running count kept up while writing.
- An explicit "same as not set" (top_p 1.0, penalty 0, top_k no smaller than the vocabulary) has to take the original fast path, without sorting on the card for it; many clients send the default values as they are.
- Taking the top k on the card: which one `topk` returns on ties is not guaranteed, so a key that never ties is used instead, "score × 2¹⁸ + (2¹⁸ − 1 − token number)" (proposed by one model, seconded by another; used in the implementation).

Raised by only one model, which I think holds and followed or noted: with top_p taken to 1/65536, 20 tokens with the same score and top_p 0.8 keep 17 rather than 16 (0.8 rounds up to 52429/65536, a little more than 0.8; this example is in the tests); presence 1.5 makes quotes and commas that a forced grammar has filled in less likely to appear again, and identifiers mentioned while thinking are penalized in the answer too; vLLM is the same, so it is followed with no special exception, but whether to send presence when there are tools or JSON is wanted is the front's business.

Which I checked against the source myself and which not: vLLM's presence and frequency use only output tokens (`apply_penalties`: `logits -= frequency_penalties × output_bin_counts`, `presence_penalties × output_mask`; the prompt mask is used only for repetition), its top_p is computed on the softmax after the top_k mask, and the token at which the share is reached is kept (`apply_top_k_top_p_pytorch`); for these I had an agent fetch the source files and quote them line by line. The order "penalize first, then temperature, then top_k/top_p, with temperature 0 branching off first" was found the same by each of the three models separately, but I did not get that file myself (its path changed). That Qwen4 with thinking on has presence 0 on the model card was looked up by two models; I did not open it separately.

**To be decided on the entry point side**: how to accept top_p 0 and top_k 0 or −1 (OpenAI's format allows top_p 0; vLLM treats top_k 0 and −1 as not set); turning the decimals into whole numbers follows the spec's `top_p_of` and `penalty_of` (both exact operations on 64-bit floating point numbers); the verification record has to carry counted_from and the exact tokens, or an answer with penalties cannot be redrawn; whether tokens travel with hidden regardless of penalties (history exists only when a job forks into a job with penalties).

**How the engine's first version did it** (2026-12-06, whole-number engine; where token choosing happens changed later, see "Second version" below):

- **Token choosing is done at the engine level.** For a pass carrying these fields, the core computes scores as before and hands the rows needing a choice back to the engine, which chooses with the processor's token chooser (`engines/whole/chance.py`); it is the same path as constrained writing, so every core chooses the same token. In the shared-pass way of writing, such jobs each take their own pass. Settings that amount to not set (top_k no smaller than the vocabulary, top_p 65536, both penalties 0, and top_k and top_p at temperature 0) take the original fast path, with the core choosing itself.
- **Tokens written** (`chance.Written`) go with the job: a list by position from counted_from, plus a running count kept while writing. Before each pass uses it, it is cut back to "how far had been read before this pass began", so it is right however the job was rolled back (wrongly guessed tokens, rewind, the caller no longer listening midway); when a pass chooses at several positions, each position uses the counts up to itself. `JobState.written` carries it (counted_from and the list), and it follows when the state moves to another machine or forks.
- **A slice that is not the first machine** (receiving only hidden): when there are penalties, the tokens for each position in this pass come along with hidden and are used only for counting; if they are not carried, it refuses. A slice that only passes hidden down needs nothing.
- **When it refuses**: if a job's earlier tokens were not counted from counted_from (those passes carried no penalties, or the state was moved in without the list) and it wants penalties midway, it refuses, before touching the job; reading again from counted_from fixes it. If a pass runs out of memory halfway (NoRoom), the tokens already read are not counted, and it will likewise refuse until it is read again.
- **Other engines** (the floating point torch and MLX) draw only by temperature and seed; receiving these fields they answer "not offered" (`NotOffered`), and do not treat them as absent. The whole-number engine says it can with the attribute `draws_narrowed`.
- **The constrained-writing record** (the three numbers in `Output.unmasked`) holds the penalized scores when there are penalties; `with_scores` still gives the model's original scores.
- **Tests**: every kind of core (the processor, the card's several paths, two mixture-of-experts models) times nine settings, one token at a time (with allowed tokens in between), rereading a whole passage, `generate` alone and shared, rolling back and writing again, moving state away, fork, cutting into two slices, all choose the spec's token; the guessing path is checked separately by writing 30 tokens each with "all guesses right, all wrong, one wrong in every three". Eight deliberate breakages at the engine level, seven caught; the remaining one (not clearing the list on drop) does not affect the result; five breakages in the token chooser all caught.

**The first version checked and measured on a real card** (the PC's graphics card and x86, 2026-12-06 11:55 to 12:07, resident unit paused; `experiments/whole_card_sampling.py` (not published)):

- **The tokens chosen are the same.** All 313 token-choosing tests passed on the PC (the real card's five paths all included). In addition, 1.5B and 0.5B with 40 jobs each (prompts of 5 to 505 tokens, 16 carrying these fields, each writing 12 tokens) wrote while sharing on the card, token for token the same as the processor core writing each on its own.
- **How much slower.** Each job first reads 7 tokens, the median of 32 rounds (other programs on the card taking 1.5 GiB):

  | 1.5B, tokens per second | 16 jobs | 64 | 256 |
  |---|---|---|---|
  | All take the highest score | 928 | 3,593 | 6,105 |
  | All sample by temperature (the core draws on the card) | 858 | 3,062 | 4,727 |
  | One samples by the official recommendation, the rest take the highest score | 534 | 2,058 | 4,560 |
  | All sample by the official recommendation | 83 | 82 | 84 |

  | 0.5B, tokens per second | 16 jobs | 64 | 256 |
  |---|---|---|---|
  | All take the highest score | 2,002 | 6,532 | 11,945 |
  | All sample by temperature | 1,854 | 5,151 | 7,345 |
  | One samples by the official recommendation, the rest take the highest score | 1,072 | 3,802 | 8,267 |
  | All sample by the official recommendation | 137 | 139 | 132 |

  "Sampling by the official recommendation" is temperature 1.0, top_k 20, top_p 0.95, presence_penalty 1.5.
- **How to read it.** A job sampling this way runs a pass of its own for each token and then hands a row of scores back to the engine to choose, about 12 milliseconds per token for 1.5B (a round going from 17.5 to 30.0) and about 7 milliseconds for 0.5B. So with only one or two such jobs there is almost no difference (a pass of its own takes around 10 milliseconds anyway, and the extra is the millisecond or two of moving scores and choosing); but such jobs are not batched, so there are as many passes as there are jobs, and when all sample this way the total speed is held to 83 tokens per second (1.5B) and 137 (0.5B), regardless of how many jobs there are at once. At 256 jobs it is 1/56 of sampling by temperature.
- **So**: for a home with one or two people at a time, the first version can go live; to serve many jobs calling with the model card's settings at once, token choosing has to move back onto the card and such jobs have to be batched. How: penalize on the card for that row (each job only has the tokens it has written to penalize), take the top k with a key that never ties (score × 2²⁰ + the complement of the token number), and then the weights, share and drawing for the at most k remaining tokens involve only k numbers, whether finished on the card or after moving them off. This is the next step.

**Second version: token choosing handed back to the core, such jobs batched** (2026-12-06 midday; rerun on the PC's real card 12:23 to 12:35).

- **The core is told the whole way of choosing.** For each pass the engine first computes "which tokens' scores are penalized by how much" (tokens written, including those being read in this pass), and hands it to the core together with the temperature, seed, top_k and top_p (`chance.narrowed`); in the shared-pass way of writing, such jobs are batched in the same pass as other jobs. Tokens written are now computed first and recorded only when that pass reads successfully, so a failed pass leaves nothing half done.
- **On the card** (`Card.drawn`): penalizing is done once for the batch of rows; the top k are taken with `topk` using a key that never ties (score × 2²⁰ + the complement of the token number), only those k numbers are moved off, and the weights, share and drawing by adding up in token number order are done on the processor over those k numbers; temperature 0 with penalties takes the first highest score on the card; penalties alone use the card's original way of drawing. The processor core uses the same entry point (`chance.one`).
- **Still handing the whole row to the processor's token chooser**: top_p given without top_k (the whole row has to be ranked); top_k over 1,024; positions with allowed tokens. (The case where one pass chooses at several positions and has penalties was also handed to the core on the afternoon of 2026-12-06: the engine computes what each position should be penalized by, and the core uses one copy per position; guessing and rereading a whole passage therefore no longer move the whole row off. This small step was checked against the spec only on the mini, for every kind of core, and was not rerun separately on the real card; it goes through the same `Card.drawn`.)
- **Checked**: all 423 related tests passed on the PC (the real card's five paths all included); on every kind of core, jobs with eleven ways of sampling shared seven passes at once, each writing the spec's tokens, and really batched in one pass; `Card.drawn` checked directly against the spec on 222 rows; 1.5B and 0.5B with 40 jobs each (16 carrying these fields) writing shared on the card match the processor. Ten deliberate breakages were all caught.
- **Speed** (the same measurement; the two "by the official recommendation" rows are the first and second versions):

  | 1.5B, tokens per second | 16 jobs | 64 | 256 |
  |---|---|---|---|
  | All take the highest score | 953 | 3,478 | 6,091 |
  | All sample by temperature | 906 | 3,202 | 4,929 |
  | All sample by the official recommendation, first version | 83 | 82 | 84 |
  | All sample by the official recommendation, second version | 746 | 2,525 | 3,365 |
  | One samples by the official recommendation, the rest take the highest score, second version | 860 | 3,459 | 5,943 |

  | 0.5B, tokens per second | 16 jobs | 64 | 256 |
  |---|---|---|---|
  | All take the highest score | 2,047 | 6,730 | 12,156 |
  | All sample by temperature | 1,832 | 5,399 | 7,559 |
  | All sample by the official recommendation, first version | 137 | 139 | 132 |
  | All sample by the official recommendation, second version | 1,578 | 3,658 | 4,458 |

- **How to read it.** All sampling by the official recommendation is now 70% to 80% of sampling by temperature (1.5B: 82%, 79%, 68%; 0.5B at 256 jobs 59%), and no longer independent of the number of jobs. The extra time over sampling by temperature, about 24 milliseconds per round at 256 jobs (1.5B 76 vs 52), is about the same for both models, so it is not on the card: it is the small part where each job finishes over its k numbers on the processor (about 0.1 milliseconds per row, done row by row for now). Writing that part to handle a whole batch at once is something that can be won back later.
- Not measured: how much more it costs on a model like 35B that runs one job at a time (expected to be only that small part); the speed when only top_p is given, or top_k is over 1,024 (still the first version's path); the speed of guessing with penalties.

**Not done yet**:
- The phone's `Chance.swift` has not caught up; until then the phone's device does not declare `draws_narrowed`, and the front will not send such jobs to it.
- The extra fields the contract carries, the wire (including `JobState.written`) and the entry point side have been done since. Before the wire carried `JobState.written`, a job with penalties moving to another machine could only reread from counted_from (with the same sampling settings and tokens).

## Graphics card: the room kept follows what the card itself says, not a factor fixed on one model (2026-12-01, evening)

The formula the section "When the card is full" uses for keeping room (layers = 20 MiB + 60 × feed-forward width × positions …; scores = 20 MiB + 18 × vocabulary size × positions) has factors fitted on one card with 1.5B. Whether it still holds for another model was not measured at the time. This section measures first, then changes.

**Measured** (`whole_card_room.py` (an unpublished experiment script): makes each kind of pass the core would keep once, and prints how much it takes once recorded and how much the formula says; the same card, with other programs on it):

| Model | Layers pass: actual ÷ estimate | Scores pass: actual ÷ estimate |
|---|---|---|
| 0.5B (width 896, feed-forward width 4864) | 0.74 to 1.21 | 0.54 to 0.97 |
| 1.5B (width 1536, feed-forward width 8960) | 0.81 to 1.21 | 0.54 to 0.97 |
| 14B (width 5120, feed-forward width 13824; only 16 layers loaded) | **1.04 to 1.74** | Not measured (the whole model does not fit) |

- On the model the factors were fitted on and its little brother, the error is around 20%; on the much wider 14B, **a pass actually takes 396 MiB while the formula says 227**. The formula has the feed-forward width but not the width, and 14B's width is relatively much larger, so it is underestimated. Factors checked on only one model are off on another model; this is an instance of it.
- Forgetting the same pass and making it again takes the same every time (seven to twelve passes remade on each of the three models, exactly the same). So measuring once is enough to keep using it.
- How much it takes does not depend on how many layers are loaded: 1.5B with only 14 layers loaded and with all 28 takes the same for every pass.
- The most taken while making a pass is measured by the core itself at recording time: in 135 of 137 rows it equals what it takes once recorded; 14B has two passes that take more (380 vs 302, 390 vs 382 MiB). At first I measured from outside with the measuring script and got "while making it, at most 1.5 times what it is after"; that number included other things: the script's numbers are 0 to 160 MiB more than the core's own, and I suspect the extra is mainly the job's own memory growing within the same call (1.5B at most 58 MiB apart, computed as 58.7; 14B at most 160 apart, computed as about 128, not an exact match); not broken down and checked item by item.
- The room for choosing tokens (the formula computed from tensor sizes, not fitted) is actually used at 0.7 to 0.85 times per round: on the conservative side; not touched.

**What changed**

- **For passes already made, use what the card says.** Each time a pass is kept, the two numbers the card reports are recorded under that pass's name: how much it takes, and the most it took while being made. They are remembered after the pass is let go (remaking it takes the same). When keeping room, needed passes that are already kept are not counted again, and ones made before but let go are counted by their last numbers.
- **For passes not made yet, the estimate is only corrected upwards.** The original formula is used, multiplied by the ratio by which "the pass in the same class that exceeded its estimate the most" exceeded it; passes measured below their estimate do not pull the others down (keeping too much only means taking one job fewer, keeping too little means the pass for all jobs cannot be made). The smallest passes (estimated at under twice the base) are not used for correcting: what they take is the base every pass has.
- **Names have only one source.** The name a pass is kept under is decided by one set of functions, and the room-keeping code uses them to look it up; otherwise it would not find the measurements, and those few factors would still be deciding.
- **The check before making a shared pass now includes the room for choosing tokens** (it used to count only the pass itself; nothing went wrong because the room kept when accepting jobs did include choosing tokens).
- The formula is still there, but only as a starting point: **the first one or two passes** of each class on a new model are still estimated by it, covered by the 256 MB kept unused.

Measured on the card again after the change, looking in the order they were made at how much "the estimate before making" was below "what it actually takes": 14B's first pass (64 positions) 31 MiB below, the second size (256 positions) after one correction still 71 MiB below (169 without correcting), and no pass after that was below; 0.5B at most 13 MiB below, 1.5B at most 11 MiB below. All within the 256 MB kept unused.

**Whether fewer jobs are taken after the change** was compared twice with the version before merging. The first time there was another process on the card (about 4 GiB), and only one of three cells really compared anything: 160 × 1500 tokens, both versions took 79, after that 991 vs 1,004 tokens per second; at 256 × 500 tokens, when all had to grow at the 13th token, both versions refused nearly all (the card was already full at the time), and in the third cell both ran into what is described below. The second time the pool's device on this machine was paused and there was no other process on the card (only the desktop's about 0.8 GiB), and the two versions were run alternately ("after" is the total tokens per second after the last refusal):

| Case | Version before merging | This version |
|---|---|---|
| 256 × 500 tokens, 8 arriving midway (the command for the previous section's table) | After that 167 in one pass, 2,072 | 168, 2,073 |
| 160 × 1500 tokens, 4 arriving midway (same) | 125, 1,100 | 125, 1,122 |
| 300 of mixed lengths, 8 arriving midway (same) | 200, 2,216 | 200, 2,299 |
| 256 × 500 tokens (each run twice) | 166, 167; 2,081, 2,082 | 166, 167; 2,084, 2,083 |
| 160 × 1500 tokens (each run twice) | 125, 125; 1,097, 1,098 | 125, 125; 1,121, 1,121 |
| 300, earlier text of 100, 500 and 1500 tokens in turn (each run twice) | 82, 82; 985, 984 | 84, 84; 1,034, 1,030 |

- The previous section's table had 164 / 125 / 200; now both versions have 167, 168 / 125 / 200: no fewer taken. In all eighteen runs there was no splitting in half, no running each alone, and no re-recording in the counted rounds.
- The "found the driver under-reporting" number was 0 at every printed point in this version's nine runs (before writing, each round where a job was refused, at the end): with nobody else on the card it does not misjudge (the cost of misjudging is taking fewer from then on, so this could not be merged if it were not 0).
- This version let go of 2 to 6 more kept passes each time (0 to 1 before merging): when keeping room, it counts "passes kept but not used by this batch of jobs" as able to step aside, and later they really did.
- In the last two cases this version is 2% to 5% faster, the same on rerunning; the cause was not looked into.

**When sharing a card, the driver under-reports what others take** (ran into while measuring; the original version has it too)

This measurement did not pause the pool's device on this machine, so there was one more process on the card (holding 1.5B, about 2 GiB). In the card-full case, one cell was stuck for over 12 minutes with no output; after adding a time limit and step-by-step printing of numbers (`--limit`, `--watch`), this is what was seen:

- The free space the driver reports counted only 1.3 GiB for the others; however much I took, it went down by that much. When I had taken about 8.4 GiB, it went **in one step from "2.8 GiB left" to "0"**; when I gave a block back, it said 2.8 GiB again. A script that computes nothing and only takes blocks one by one and gives them back one by one (`card_free_as_told.py` (an unpublished experiment script)) reproduces it completely. I suspect the other process's memory was moved aside by the system (I had squeezed it a little earlier), and the driver did not count it as "used" until there was no room left; I did not verify the moving aside itself, and what was measured is only "under-reporting" and "dropping to zero in one step".
- The core used to update "how much others take" only while the driver still said there was room, so when this gap appeared it did not update, kept taking jobs on the old books, went into borrowed system memory, and slowed to the point of looking frozen. This is exactly what the earlier "compute what is left honestly" was meant to prevent, only coming in from another direction.
- **The rule added**: when the driver says there is none left while the books still show some, "what others take" is recorded at that level; if it then says there is room again, it is not adjusted back; only when the driver itself shows that amount (within 64 MB counts) does it go back to following what the driver says, up or down. The "go back" part has only run with the fake driver in tests; it has not been seen happening on the card.
- The same cell after the change: the gap was found while reading the 201st job, the remaining 99 were refused at once (`NoRoom`), reading finished in 60 seconds, and the whole run completed. Because about 2.5 GiB of jobs too many had already been taken when it was found, the remaining jobs had to be split into two passes each round (506 tokens per second). That is, it went from "frozen" to "slower the first time it is hit, and no more taken after that".
- Jobs through the front are not crammed in by the hundreds like the script does: the front gives 8 seats at a time on this card, and the device lets go of a refused job's memory at once (measured by the side in charge of the front).

**Scope and not done yet**

- Everything was measured on only one card (12 GB, Windows); three models, of which 14B had only single-job passes. Scores passes and shared passes were checked on only two models, and the vocabulary size never changed. Whether the driver under-reports on Linux was not tried.
- Under-reporting is only known once hit, so the first time it still takes too many; after the other process leaves, the room is given back only after the driver has shown that amount.
- The estimate for scores passes is on the high side (small passes up to nearly double): not dangerous, but slightly fewer jobs are taken before the first pass is made.
- After this section's code was settled, the two test files were run in full on the card (1,291 passed, 38 skipped, no failures), and 1.5B with 36 jobs of different lengths is bit-identical to the processor, and computing together equals computing each alone.
- The "give the room back after the other process leaves" part has still not been seen on the card: it only happens when another process squeezes the card into the gap and then leaves, and the checks above were done with nobody else on the card. Its wrong direction is taking fewer jobs, not computing wrong.

## Processor core: the same C file compiled for other processors (2026-12-02)

**What was done in the processor core this time**

- `forward.c`, as it is, handed to the compiler that comes with ziglang, compiles for: 64-bit RISC-V (with and without the vector extension), 32-bit RISC-V, x86-64 without AVX2, x86-64 with AVX2, 64-bit Arm (with and without dot product instructions), 32-bit Arm. This is a test (`tests/test_integer_forward.py`, compiling once per target; it runs only when the ziglang package is in the environment and is skipped otherwise). **It only checks that it compiles**; none of those processors has actually been run on.
- An error fixed: Arm with vector instructions but without dot product instructions (older 64-bit Arm) did not compile, because the vector instruction header was only included when there was a dot product. Now the core has a name of its own for it (`NEON`: 64-bit Arm's vector instructions), separate from the dot product (`DOT8`). The "vector instructions without dot product" build was added to the tests' list of builds (`WITHOUT_BYTE_SUMS`) and is bit-identical to the spec on Apple chips. 32-bit Arm takes the plain C path.
- Controllers without a C library still do not compile (the core itself uses memory allocation, threads, file mapping and floating point square root). Not touched.

## Processor core: how much whole work 14B can do in one night (2026-12-02)

The question to answer is "put a batch of short jobs (translation, say) in for a night: how many can one machine finish". `processor_jobs_together.py` (an unpublished experiment script) measures only the pass where "each job writes one more token"; a whole job also has to read its prompt first, and the longer it writes, the further it looks back. `processor_jobs_whole.py` (an unpublished experiment script) runs whole jobs to the end: k jobs each read their own prompt, then write together, sharing one pass each round.

**Measured** (the Mac mini's processor, 14B, 6 and 8 threads; each job reads 200 tokens and writes 200; 1, 4 and 16 each run once in order and once in reverse, giving the range of the two; no other heavy work on the machine at the time, load 3 to 4, about 10 with this program itself)

| Jobs at once | Tokens per second while writing (all jobs together) | Counting reading the prompt | Jobs done in 8 hours | Tokens written in 8 hours |
|---|---|---|---|---|
| 1 | 14.5 to 14.8 | 13.4 to 13.6 | about 1,950 | about 390,000 |
| 4 | 52 to 54 | 40 to 41 | about 5,800 | about 1.17 million |
| 16 | 114 to 117 | 68.5 to 69.5 | about 9,900 | about 1.99 million |

- Time per pass: 1 job 67 to 69 milliseconds, 4 jobs 75 to 77, 16 jobs 137 to 140. Measuring only that pass (each job having read 200 tokens, fastest of seven) gives 65, 70 and 129 milliseconds, that is, 15, 57 and 124 tokens per second.
- **Reading the prompt is only about 170 to 176 tokens per second, and does not change with how many jobs there are at once**: prompts are read one job at a time, and the others wait meanwhile. At 16 jobs, reading prompts took 40% of the time (18.6 seconds vs 27.5 for writing). Reading and writing cost about the same per position (reading 5.8 milliseconds a token; 16 writing together 8.7), because both are "one read of the weights does at most 16 positions".
- So this machine's ceiling for running 14B is about 120 to 180 positions per second (reading and writing together).
- **Reading several jobs' prompts together does not raise this number** (I said so at first, without grounds): reading a 200-token prompt is already 16 positions at a time, already full; combining only helps very short prompts.
- The first pass after opening the model takes 2 to 6 seconds (bringing in the file's pages); the measuring script runs one pass first and does not count it. The "reading" in the table above is already the speed after that.
- This is the core's own speed: the prompts are numbers, not text, and did not go through the front, the queue or the network; measured twice. The pool running 14B on this machine will not be faster than this. It is slower when someone is using the machine; whether it slows down from heat when running for 8 hours straight was not tried (this machine is a desktop).
- A "token" is the model's token, not one Chinese character or one English word; converting needs counting real documents with the model's tokenizer.
- The PC, and the two machines together, have not been measured yet: someone was using the PC at the time.

**The same script, two other models** (the same machine, each reading 200 and writing 200 tokens)

| Model | Jobs at once | One pass (milliseconds) | Tokens per second (including reading the prompt) | Tokens written in 8 hours |
|---|---|---|---|---|
| 1.5B | 1 | 7.8 | 116 | about 3.35 million |
| 1.5B | 4 | 9.3 | 327 | about 9.4 million |
| 1.5B | 16 | 18.6 | 522 to 532 | about 15.2 million |
| 32B | 1 | 155 to 160 | 5.6 | about 160,000 |
| 32B | 4 | 166 to 168 | 17.9 | about 510,000 |
| 32B | 16 | 285 to 327 | 31.4 | about 900,000 |

- 1.5B was run once in order and once in reverse, load 3.5 to 5; reading prompts about 1,320 to 1,430 tokens per second.
- 32B was run only once (in the order 16, 4, 1), with more other work on the machine at the time (load 5 to 13); reading prompts 76 to 80 tokens per second, loading 33 seconds. Both its writing and reading are 2.1 to 2.2 times slower than 14B, in proportion to the size of the weights.

**Another machine** (x86 processor with 8 and 16 threads, a 12 GB NVIDIA card; the pool's device on this machine paused; each reading 200 and writing 200 tokens, once in order and once in reverse)

| Model, where computed | Jobs at once | One pass (milliseconds) | Tokens per second (including reading the prompt) | Tokens written in 8 hours |
|---|---|---|---|---|
| 1.5B, graphics card | 1 | 10.2 | 66 to 76 | about 1.9 to 2.2 million |
| 1.5B, graphics card | 4 | 12.8 | 232 to 239 | about 6.7 to 6.9 million |
| 1.5B, graphics card | 16 | 19.0 to 19.2 | 573 to 611 | about 16.5 to 17.6 million |
| 1.5B, processor | 1 | 40.9 | 23.5 | about 680,000 |
| 1.5B, processor | 4 | 41.6 | 82 | about 2.37 million |
| 1.5B, processor | 16 | 55.3 to 55.6 | 192 | about 5.53 million |

- On the graphics card the first pass of each round takes 330 to 450 milliseconds (recording), included; the first prompt read is slower, and after that about 5,000 tokens per second.
- 14B on this machine's processor (each reading 200 and writing only 40 tokens, run once): one pass 357 milliseconds for 1 job, 348 for 4, 430 for 16, writing 2.8, 11.5 and 37 tokens per second; reading prompts only 66 tokens per second. Extrapolating these numbers to reading 200 and writing 200 (not measured directly): 16 jobs about 24 tokens per second, about 690,000 in 8 hours.
- 14B does not fit whole on the 12 GB card, and with only the first 24 layers on the card several jobs cannot share a pass, so there is no "14B on the card" curve of this kind; the batch speed of the whole line (card plus processor) has to be measured through the pool.

**Qwen2.5-32B turned into a whole-number model** (2026-12-02)

- `reference/integer_spec_large.py --run 1024 --mix 64`, done on this machine in about 20 minutes (other work was running at the time too); the original weights are 61 GiB, the whole-number file 30.57 GiB, 64 layers, width 5120, feed-forward width 27648. The spec's digest is `5da954b8a98d2161`.
- Checks at export: after a short question, the highest-scoring token of the original model and the whole-number model is the same, and so are the top five.
- One question was asked on this machine's processor (how a bridge holds up the weight of cars), and it wrote a fluent explanation in English. It was not compared token by token with the original model, and no quality evaluation was done.
- A machine with 64 GiB of memory can hold the whole model; a 12 GB graphics card cannot. Running it on the two machines together was not tried.
- It was not in the model list then: the list needs the hash of a file placed outside, and the whole-number file had not been put up. It is in the list now.

**How far 32B's whole-number version is from the original model** (2026-12-02 early evening; `reference/integer_quality_large.py`: the original model computed layer by layer in 32-bit floating point, holding only one layer at any time; the whole-number version read by the pool's engine on the processor; the same 300 multiple-choice questions as 1.5B and 14B, plus the scores for 8 positions after each of 17 short prompts)

| | 0.5B | 1.5B | 14B | 32B |
|---|---|---|---|---|
| Score difference (median / worst, 136 positions) | 0.917 / 2.953 | 1.464 / 3.285 | 3.584 / 7.022 | 1.754 / 4.145 |
| Distance between the two distributions (median / worst) | 0.0062 / 0.1430 | Not recorded | 0.0001 / 0.4900 | 0.0000 / 0.2088 |
| Best token differs (out of 136 positions) | 3 | Not recorded | 3 | 3 (the lead given up at most 0.30) |
| Multiple-choice correct: original → whole-number | 235 → 227 (600 questions) | 165 → 159 | 223 → 221 | 238 → 238 (79.3%) |
| Choosing the same letter as the original model | 551 / 600 | 277 / 300 | 278 / 300 | 290 / 300 |

- 32B is the closest of the four to its original model: the same number of correct answers, the same letter on 290 of 300 questions, and a score difference only half of 14B's. The noise on 300 questions is about plus or minus 5 percentage points, so "the accuracy did not drop" by itself cannot tell fine differences apart; what can tell them apart are the number of same-letter questions and the score difference.
- The questions ask only for the first token of a multiple-choice answer, with no examples given, so they cannot be compared with others' published results; long generation was not measured.
- Time taken (the processor of the same machine, run at low priority): the original model, 17 prompts writing 7 tokens and then reading again, 742 seconds, and 300 questions 1,265 seconds (mostly reading each layer's weights from disk); the whole-number version, 136 positions 21 seconds and 300 questions 481 seconds (reading 39,786 tokens, about 83 per second). After loading the whole-number version the process takes 30.3 GiB, and this 64 GiB machine's available memory ran down to the bottom at the time (relying on the system reclaiming the file cache); the pool's front was not affected.
- The whole-number file's sha256 is `64d73f24e8c720c99efa8297ef741a4005acc8ceb1b8835cc3e61a2f0eb9f479`, and this is the very file measured.

## After letting go of a model, is the memory given back to the system (2026-12-02)

To "not keep a model when idle and load it only when used", first look at how much the process still takes after letting go. What was measured is macOS's `footprint` (memory the process itself has dirtied, which the system cannot take back), on an Apple processor, 1.5B.

| How the model gets into memory | Time to load | After loading | After letting go | Load again, let go again |
|---|---|---|---|---|
| Read from the numbers file and laid out in memory (when the model folder has only `.npz`) | 1.6 seconds | 2,232 MB | 1,062 MB | 2,236 → 1,066 MB |
| Laid-out file mapped directly (a `.img` made by `python -m fjotur.engines.whole.image` next to the `.npz`) | 0.14 seconds | 40 MB | 40 MB | Same |

- **The 1 GB left over is not the engine failing to let go.** The engine's own count of what it takes is 0 after letting go; what is left is all "large mallocs". With the system allocator's large-block cache turned off (environment variable `MallocLargeCache=0`), running the same script: 1,721 MB after loading (the engine's own count is 1,703), 24 MB after letting go. That is, the system's allocator keeps freed large blocks for later use and does not give them back to the system; the extra 500 MB while loading is also it (arrays used temporarily while reading the file, freed after use but still kept in the process). Asking the allocator to give back what it keeps (`malloc_zone_pressure_relief`) did not help; it reported giving back 0.
- **The mapping path does not have this**: the weights are the file's pages, not going through malloc; letting go just means no longer mapping. Loading is also ten times faster. The physical memory it takes counts toward the system's file cache, which the system can take away directly when short of memory.
- So to make "let go" really give memory back, every machine's models should have laid-out files, rather than dealing with each system's allocator. The cost is disk: the laid-out file is as large as the numbers file (1.66 GiB more for 1.5B), taking 2.7 seconds to make once (1.5B). The laid-out file follows the processor and engine versions and must be laid out again when they change; when it is missing or out of date the engine reads from the numbers file as before, only slower and with the 1 GB above.
- Measured only on macOS. The allocators on Linux and Windows each have their own rules on how much they keep, not measured; the mapping path does not go through them on any of the three systems.

**A mapped model also has a piece that stays: each pass's scratch space.** After the model is mapped, what the process takes is the scratch space for a pass's computation (a dozen or so pieces requested at the start of each pass and returned at the end). After being given back to the system's allocator, it likewise stays:

| Most positions read by one pass in this process | 1 | 16 | 300 | 1,200 | 2,000 |
|---|---|---|---|---|---|
| What the process takes afterwards (not reduced by dropping jobs or letting go of the model) | 38 MB | 96 | 146 | 330 | 670 |
| With the allocator's large-block cache turned off | 24 | 24 | 24 | 24 | 25 |

- Turning off the allocator's cache is no solution: every pass has to request memory anew, and a pass shared by 16 jobs is 7% slower (22.2 → 23.8 milliseconds).
- **Changed so the core manages it itself.** Scratch space of 256 KB or more is requested directly from the system (not through the allocator), and kept by the core between passes for reuse; when any piece of the model is let go, or the core is closed, all of it is given back to the system. Sizes are always rounded to a power of 2, so that passes of different lengths can share them; at most 48 pieces are kept, and when full, the least recently used piece goes back to the system.
- **What jobs remember is the same**: a job's memory (each layer's keys and values) used to be ordinary arrays, and after the job ended it was likewise kept by the allocator (830 MB for 16 jobs that had read 1,800 positions). Large ones are now requested directly from the system and given back as soon as the job is dropped.
- Measured after the change (1.5B, mapped; prompts of 60, 250, 900 and 1,800 tokens, each run with 1, 4 and 16 jobs, four rounds in a row): the first round requested 22 pieces from the system, and the next three rounds did not request a single one more; while warm the process takes 532 to 540 MB (of which kept scratch space 526 MB), and 49 MB after letting go of the model. The same flow before the change: 1.3 to 1.4 GB warm, 906 MB after letting go.
- Speed: passes of fixed size, measured alternately with the version before the change for three rounds, the same (1 job one pass 8.0 milliseconds, 16 jobs 19.3 to 19.6, reading 1,340 to 1,445 tokens per second); the four rounds of mixed lengths above took 59 to 61 seconds each, with no slowing down over the runs.
- Only the dozen or so pieces requested at the start of each pass, the product methods' work area and jobs' memory changed; each thread's small pieces and the looking-back work area still go through the allocator.
- On Windows and Linux, a warm unit now keeps this scratch space (those two systems' allocators might have given it back right away); how much is taken while warm there was not measured.
- The phone's device program: when a piece of the model is let go, the C side gives the scratch space back, but jobs' memory is allocated on the phone's side itself, and was not changed.

**Graphics card** (a 12 GB card, Windows; the desktop already took 1,529 MiB on the card; `experiments/card_load_unload.py` (not published))

| | 1.5B whole | 14B's first 24 layers |
|---|---|---|
| Loading (files in the system cache) | First time 3.9 to 4.3 seconds (including about 1 second opening the card), after that 3.2 seconds | 12.6 to 13.1 seconds (7.1 GiB, about 560 MiB per second) |
| Card usage after loading | 4,048 to 4,528 MiB | 9,000 to 9,164 |
| After letting go, before the change | 4,048 (PyTorch still holds 2,270, actually using only 41) | 9,164 |
| Then telling PyTorch to give it back (`empty_cache`) | 1,836 | 1,928 |
| After letting go, after the change | 1,836 | Not measured again |

- Originally, after letting go of a model nothing at all was given back on the card: PyTorch keeps freed memory for later use. **Changed**: when the model's last piece is let go, the card core itself tells it to give it back.
- The 300 to 400 MiB more than originally is this process's fixed overhead for opening the card, which is not given back until the process ends.
- **Where the 3.1 seconds of loading go** (1.5B, `experiments/card_load_profile.py` (not published)): reading the numbers file about 1.4 seconds (of which the compressed file format's checksum 0.6, reading the file 0.35), laying it out on the host the way the card wants about 0.9, converting types 0.3, actually sending it to the card 0.34. That is, sending to the card takes only a tenth. This was changed later; see the next section.

**Loading progress**: `WholeEngine.load(ref, progress=...)` reports "bytes already in memory, total bytes" each time a piece is put in. Opening the file comes before the first report; the processor core measuring its own thread counts the first time it gets a whole model (a few seconds) comes after the last report.

## Graphics card loading: weights mapped from the file, laid out on the card (2026-12-02)

The previous section measured that nine tenths of the time to put a model on the card is spent on the host: reading each array out through the compressed file format (copying once, computing a checksum once), then moving the bytes into the layout the card wants. Neither of these needs to be done on the host.

- **In the file, the weights are already 8-bit as they are** (the numbers file is an uncompressed zip), so without going through zip, the part of the file holding each array is mapped in directly (`engines/whole/stored.py`). The checksum is no longer computed: the whole file was checked when it came in, and checking again at every load is of no use.
- **The layout is done on the card.** Laying out the way the card wants is only moving bytes (cutting into runs, padding each row to a whole block), so the weights are sent to the card as they are in the file, and the card moves them itself. At the moment of moving, the card holds two copies of the weights of the same product; before loading each piece it checks whether the card has room for that, and if not, falls back to laying it out run by run on the host before sending, so when the card is nearly full it refuses no more pieces than before.
- The tensors put on the card (type, shape, every number) are the same as before the change, checked by a test; compressed files, or numbers not coming from a file, are read as before.
- **No separate laid-out file is made for the card.** The processor needs a laid-out file because its layout differs by processor and laying out once takes the whole model's memory; the card's layout is only moving bytes, which the card does itself in a few tenths of a second. The last row of the table below is how far a "laid-out file" could go at most: writing what is on the card as it is into a file, and after mapping sending it directly without doing anything. The current method is 0.1 to 0.5 seconds from it, not worth an extra file's disk space and staleness checks.

Loading time (a 12 GB card, Windows; files already in the system cache; each cell is the second load in the same process, with the first in brackets, the extra being this process compiling the card's small kernels for the first time; `experiments/card_load_unload.py` (not published), two rounds each):

| | 1.5B whole (2,101 MiB on the card) | 14B's first 24 layers (7,133 MiB on the card) |
|---|---|---|
| Before the change: read through zip, laid out on the host, then sent | 3.2 seconds (3.9 to 4.3) | 12.6 to 13.1 seconds |
| Only the layout moved to the card, weights still read through zip (`--read-through`) | 1.72 to 1.79 (2.35 to 2.43) | 6.2 to 6.4 (7.0 to 7.6) |
| **Weights mapped, laid out on the card (now)** | **0.86 to 0.96** (1.72 to 1.75) | **3.14 to 3.15** (4.26 to 4.32) |
| What is on the card saved as it is into a file, sent directly after mapping (`--laid`) | 0.78 to 0.91 | 2.66 to 2.88 |

- **Almost all the time left is the "sending" itself.** Timing each step separately (waiting for the card to finish after each step): of 14B's 3.57 seconds, sending to the card is 2.3 to 2.5 seconds and laying out on the card about 0.6 to 0.8 seconds; of 1.5B's 0.90 to 0.99 seconds, sending is 0.50 to 0.56 seconds. Sending runs at about 3 GiB per second, the speed of sending from ordinary (not pinned) memory to the card.
- **No extra card memory is taken while loading.** The most PyTorch holds during loading is exactly what it holds after loading (1.5B 2,434 to 2,632 MiB, 14B 7,264 to 7,290 MiB; the engine's own counts are 2,101 and 7,133), and the extra copy while moving is given back before the next piece. Measured only with weights stored as bytes (the card's default); temporary use when stored as floating point, or both, was not measured.
- **Something stepped on on Windows**: mapping a file moves "whoever has this file open" back to the start of where they were reading. The first version borrowed the file opened by the one reading the numbers to do the mapping, and its next array was then read from the wrong place (not on Apple's systems, so only the tests on the card's machine caught it). Now each array is mapped with a file it opens separately, closed right after mapping; if the file is no longer the one whose positions were looked at, it gives nothing and falls back to reading as before.
- Not measured: when the file is not in the system cache (the first time after a restart), both methods have to add the time to read the disk; Linux; other cards.
- **Cold start through the pool** (measured after deployment; 1.5B, main line on this card, a 16-token question): from sending to finishing the answer, it used to be about 5 seconds (of which loading about 4.2 seconds), and is now 2.2 seconds (loading 1.4 seconds, the only helper being the processor of the same machine) to 3.5 seconds (loading 2.7 seconds; that time two other processor units were loading at the same time). It is more than the 0.9 seconds in the table above because a request waits for every machine on this line to finish loading, not just the card.

## The end of each run on the matrix unit (2026-12-02)

On the matrix unit path, each run of a product has to be finished when it is done: read the blocks out, scale back by that run's ratio, add up.

**Three changes** (numbers unchanged: on two real models the old and new versions' tokens and every position's scores are bit-identical, `experiments/pass_hashes.py` (not published))

| Change | How |
|---|---|
| Finishing one beat later | Each thread keeps two sets of read-out numbers: while the unit does this run, the previous run is being finished; only the last run of the whole thing is finished on the spot. This is done only when a single batch of 16 positions is read out at a time: with more positions, several batches are read out at once, and only the last batch has just been written, and it is already finished last |
| No table for finishing | Every product used to allocate three arrays every time and compute each row's addend and shift amount. Now finishing computes directly from the product's offset and shift amount: the processor has an instruction that is exactly the spec's "shift, rounding when going down" |
| Rewriting how values are arranged | The layout the unit wants is "every 4 columns, 16 positions side by side". Originally one thread was responsible for one position, so in each 64-byte slot sixteen threads took turns writing 4 bytes each, fighting over the same piece of memory; now one thread is responsible for a range of columns and writes the whole slot itself, four positions times four groups of columns transposed at once with vectors |

**Time for a whole pass** (old and new versions run alternately, milliseconds, fastest of nine; 6 and 8 threads; each job first reads 200 tokens; machine not quiet, load 3 to 11, most of it the measurement itself)

| 1.5B (three rounds) | Before | Now |
|---|---|---|
| 16 jobs each writing one token | 17.5 to 17.6 | 14.7 to 15.0 |
| 9 jobs each writing one token | 15.3 to 15.4 | 13.1 to 13.4 |
| Reading 16 tokens at once | 16.1 to 16.3 | 13.6 to 14.1 |
| Reading 32 tokens at once | 28.6 to 29.4 | 24.1 to 25.9 |
| Reading 300 tokens at once | 232 to 247 | 206 to 218 |
| 1, 2, 4, 8 jobs (not using the matrix unit) | 7.7 to 8.0, 8.5 to 8.9, 9.3 to 9.7, 12.1 to 12.7 | 7.7 to 8.0, 8.6 to 8.7, 9.4 to 9.7, 12.7 to 12.8 |

| 14B (two rounds) | Before | Now |
|---|---|---|
| 16 jobs each writing one token | 128.5 to 128.8 | 115.4 to 116.4 |
| Reading 16 tokens at once | 123.5 to 125.5 | 108.4 to 109.9 |
| Reading 300 tokens at once | 1,748 to 1,753 | 1,662 to 1,667 |

- 1.5B's 16 jobs, adding one item at a time: 17.5 → 16.6 (finishing one beat later) → 15.8 (no table) → 14.7 (arranging values). Reading 300 tokens at once only benefits from the third item: with many positions there was no need to be a beat later anyway, and the amount of arranging values is proportional to the number of positions. 14B with only the first item is 124.0 to 124.4.
- This path is compiled only on processors with this kind of matrix unit (here, the M4); the code compiled for other Arm and x86 did not change.
- The table in "Processor core: how much whole work 14B can do in one night" is from before the change and was not rerun.

## Matrix unit: weights stored in blocks read many positions at once (2026-12-04)

- **Why**: 27B's 4-bit file took over two hundred seconds on the processor to read a 4,064-token prompt, while the 8-bit file took only sixty or seventy. Weights stored in blocks (the four kinds that come from GGUF) used to have only a row-by-row path, the same however many positions came at once.
- **Measured first, rather than copying the 8-bit path.** What was measured is 27B's first 8 layers, 1,024 positions, 8 threads (mini, load 5 to 9). The 4-bit file 5.51 seconds, of which products 5.16 seconds; the 8-bit file through the matrix unit 1.33 seconds, products 0.89 seconds. Then three guesses were ruled out:
  - It is not the weights being reread too many times. Raising the number of positions handled across all rows at once from 8 to 16, 32 and more gave 5.5, 6.1 and 7.7 seconds: bigger was slower.
  - It is not unpacking being slow. The time per weight is the same for the 4-bit kind that needs unpacking (1.4 to 2.0 picoseconds) and the 8-bit kind that does not (1.5 to 2.0).
  - Nor can the existing matrix unit path be used directly. The 8-bit file's values were changed to runs of 32 columns and measured again (looking only at time; the numbers are no longer the model's), with the products' seconds as follows. At runs of 32 columns, the matrix unit path is slower even than row by row.

| Columns per run of values | Matrix unit | 16 rows against 4 positions | Row by row |
|---|---|---|---|
| 1,024 (the 8-bit file's original) | 0.89 | 1.87 | 4.29 |
| 256 | 1.43 | 2.45 | 5.93 |
| 64 | 3.52 | 3.93 | 5.39 |
| 32 | 6.58 | 10.66 | 4.33 |

- **The slowness is in finishing every run.** Weights stored in blocks have their own ratio every 32 columns (one kind every 16), and the values also have one ratio every 32 columns, so for every row, every position and every run, that run's sum has to be multiplied twice before it can be added up. The 8-bit file finishes only once every 1,024 columns. This is a cost of the format itself, which cannot be avoided, only made cheap. The original matrix unit path wrote the sum back to each position's own place every time it finished (far apart from each other), and once the runs were short, all the time went into that.
- **How** (a new path, called `unit, in runs` in the code):
  - A group of 64 rows of weights is unpacked and laid out the way the unit wants only once, kept in this thread's own memory (0.3 to 1.1 MB per group for 27B), and then used for all positions of this call.
  - 128 positions at a time (16, 32, 64, 128 at a time: 4.35, 3.28, 3.26, 3.08 seconds). Every 256 columns go into the unit once, reading out the blocks of every run of these positions in these 256 columns; inside the unit there are only its own instructions.
  - Finishing is done on the processor's own vectors: a run's sum is first multiplied by that position's ratio for that run (fits in 32 bits), then by each row's ratio for that run into 64 bits. For the two formats with an offset, the offset term is first added up over a whole super-block in 32 bits and multiplied only once at the end. The sums stay in a small array of 128 × 64 numbers, and only after all columns are done are the offset added, the shift done and the results written out.
  - Finishing does 16 rows at a time, with a sum per four rows. The first version did only four rows at a time, and each sum had to wait for the previous multiplication to finish, so finishing took over 70% of the time; after changing to 16 rows a whole pass went from 4.2 seconds down to 3.3.
  - The four formats share the same code, differing only in columns per run and whether there is an offset. Each expert's products in a mixture of experts also take this path (when it gets enough positions).
- **Measured** (the same 8 layers and 1,024 positions as above, seconds):

| | Before (row by row) | Now | 8-bit file through the matrix unit |
|---|---|---|---|
| Whole pass | 5.51 | 3.08 | 1.33 |
| The attention products (8-bit, runs of 32 columns) | 0.91 + 0.72 | 0.39 + 0.32 | 0.16 + 0.13 |
| gate and up (4-bit) | 2.09 | 1.29 | 0.41 |
| down (4-bit) | 1.44 | 0.68 | 0.21 |

  - Time on the new path (all threads together; measured at 64 positions at a time, whole pass 3.26 seconds): laying out weights 0.4 seconds, the unit 6.9 seconds, finishing 14.2 seconds. The unit part is about the same as the 8-bit file's whole products; the rest is finishing, which is now limited by how many multiplications the processor can do per cycle.
  - Threads from 8 up to 10, 12 and 14: 3.08 → 2.81, 2.69, 2.62 seconds.
- **The whole prompt** (4,064 tokens, all 64 layers on the mini's processor, 8 threads, measured one after another in the same period, load 7 to 13):

| | Finishing reading the prompt | One position | Writing one token at a time afterwards |
|---|---|---|---|
| 27B 4-bit file, before | 207.7 seconds | 51.1 milliseconds | 107 milliseconds |
| 27B 4-bit file, now | 119.2 seconds | 29.3 milliseconds | 108 milliseconds |
| 27B 8-bit file | 61.6 seconds | 15.2 milliseconds | 144 milliseconds |
| 35B-A3B (mixture of experts), before | 27.7 seconds | 6.8 milliseconds | 22 milliseconds |
| 35B-A3B, now | 17.1 seconds | 4.2 milliseconds | 22 milliseconds |

  The two 35B-A3B rows were measured a little later (load 4 to 7). The 4-bit file reads prompts 1.7 times faster, still twice as slow as the 8-bit file: the 8-bit file does not have to finish every 32 columns.
- **From how many positions it is used**: every call has to lay out each group of rows' weights once (about 70 milliseconds for 27B's 8 layers), which does not pay off with few positions. On the same 8 layers, the new path against row by row: 16 positions 0.97, 17 0.94, 24 1.18, 32 1.36, 48 1.65, 64 1.78, 128 1.99 (load 12 to 14 while measuring). The threshold is set at 24 positions; calls below it, including writing one token at a time and several jobs sharing a pass, are as before.
- **Verification**: every step of the small models is bit-identical to the reference implementation (four formats, two kinds of layer, mixture of experts, both sides of the threshold); a single product on its own under all sorts of shapes matches the reference computation (rows short of 64 or 16, positions short of 16 or 128, columns short of 256, ratios and small numbers all taken to their maximum). The new path was deliberately broken in 24 places, and 21 turned some test red; of the other 3, two do not affect the result (one of them a redundant check, now removed), and one was a missing test (a model without this kind of weight should not be put on this path), now added. Three real models (27B, 35B-A3B, 4B) each read 700 positions, and the new path's scores are bit-identical to row by row.
- **Scope**: only processors whose matrix unit vectors are 512 bits can compile this path (here, the M4). On x86 and Arm without a matrix unit the computation did not change (only the sum of the offset term was moved into a function shared by the two paths), and weights stored in blocks are still computed row by row on those machines. When the machine survey (`here.processor`) asks whether this path can be used, it asks about the 32-column runs that go with weights stored in blocks, not the 1,024 columns of ordinary models.
- **What else could be done** (not done): have the unit compute the offset term too (finishing the two 4-bit kinds could do a quarter fewer multiplications); on x86 and ordinary Arm, do "unpack a group of rows once, keep the sums in registers for finishing" with their own instructions (estimated 1.3 to 1.7 times, not measured).

## Graphics card: when jobs need memory, recorded passes step aside (2026-12-04)

- **What was seen**: in the measurement with 27B split across two machines, after the card's unit had read a 4,000-token prompt a few times, the card held about 3.5 GiB more than the model, and the jobs that came next were refused even to remember 128 positions (`NoRoom`), until the unit was restarted. The extra was passes recorded for replay (up to 4 GiB kept).
- **Cause**: recorded passes only stepped aside for "the pass about to be computed". When a job's memory had to grow or a new job came in, these two paths simply refused when short, at most first clearing seats nobody was in, without asking recorded passes to step aside. The passes left by reading long prompts (looking back thousands of positions) were of no use to new jobs, yet kept blocking.
- **Changed to**: these two paths share one judgment. When the card is short, first clear seats nobody is in; then have "passes these jobs will not use next" step aside, starting from the least recently used and stopping once there is enough; refuse only if all of them stepping aside is still not enough, and in that case not a single one is thrown away (recording a pass costs several passes' time; it is not thrown away for nothing). Passes the jobs will use next are not touched: throwing them away would take as much memory again to re-record, freeing no room.
- **Verification**: with the stand-in on the processor (a card that counts how much of it is taken). For both paths, a job coming in and a job growing, each does "one byte short, fits after stepping aside" and "not enough even if all step aside"; the tokens written are the same as on a card with no limit. This part was broken in 8 places, and the tests went red for all (one of them had no test before: a newly arriving job must be counted in the number of jobs sharing a pass; added).
- **On a real card** (a 12 GB card, the desktop taking 1.2 GiB; 4-bit 27B's first 20 layers, 6.3 GiB, on the card; not through the pool, using the core directly): asking in the order of that measurement, a short prompt three times, writing 200 tokens in a row three times, a 4,064-token prompt three times, then four more short prompts, keeping all the earlier jobs without letting them go.
  - Before the change: the third long prompt was refused (`to remember 4096 positions`), and after that all four jobs were refused (`to remember 128 positions`, `for another job`, the same as the messages that time); the 11 recorded passes took 2.35 GiB, and not one stepped aside.
  - After the change: no job was refused. At the third long prompt 2 stepped aside (2.35 → 1.90 GiB), with no change in reading time (44 seconds); the first short prompt after that took 2.4 seconds (one pass re-recorded), the rest 1.1 seconds.
  - When the earlier jobs are let go after use, this scenario was not refused before the change either (the core computed 0.75 to 0.82 GiB left). In the pool, jobs are let go once answered, so in that measurement it was not jobs not being let go: that time the desktop took 1.6 GiB (1.2 this time) and the card held 6.85 GiB (6.3 this time), and the extra is exactly what was left this time. Here the jobs were kept only to produce the same shortage under this time's conditions.
  - Card usage (after the change, all jobs kept): with only the model, 7.56 GiB of the card taken; after reading the second long prompt it once reached 11.99 (full), with the core computing 0.29 GiB left; the last round 11.5 GiB with 0.48 GiB left. What this process takes outside PyTorch (for recording) grows: the card's taken amount minus what PyTorch holds went from 1.24 GiB to 2.4 GiB, so the reported "how much the card itself can still hold" went from 10.40 GiB down to 9.33 GiB.
  - The engine's whole test suite on this PC (including the real card's various cores): 1,197 passed, 33 skipped, taking 32 minutes: slow because on Windows the stand-ins running the card kernels still use real threads.
- **The placement side**: when the device reports "how much the card itself can still hold", it does not subtract the recorded passes, because they step aside; the room a pass needs while computing currently relies only on the 10% margin placement keeps, and whether that is enough will be looked at together with the real-card check.

## Graphics card: saying how much it can hold (2026-12-04)

Before laying out the placement, each device is asked "at most how much can weights plus jobs' memory take", and the card's answer used to be "total − what others use − 256 MiB never taken". Two problems: no room was kept for computing a pass; and this number drops by itself after use (the same card said 10.40 GiB right after starting and 9.33 after reading a long prompt), while the layout reads it only once at the start, so it lays out too much from the start.

- **First, how much each recorded pass takes was measured** (a 12 GB card; PyTorch's own count, and what the driver says):

| | Passes recorded | PyTorch's count | Extra on the driver's side | Total |
|---|---|---|---|---|
| 27B's 20 layers, single job (short prompt, writing 200 tokens, a 4,064-token prompt) | 11 | 2.35 GiB | 1.17 GiB | 3.52 GiB |
| 1.5B whole model, single job (long prompt of 1,900 tokens) | 11 | 0.82 | 0.21 | 1.03 |
| 1.5B, 64 jobs sharing a pass | 6 | 0.49 | 0.08 | 0.57 |

  - A pass reading 256 positions takes 0.35 to 0.44 GiB each for 27B (larger the further it looks back), 0.13 each for 1.5B; passes reading 1 position take almost nothing.
  - **Each recording also takes 16 to 57 MB more on the driver's side**, which is not visible in PyTorch's numbers (for 27B, one took 0.77 GiB more at once). The core's limit for recordings did not count this part.
  - When recordings are thrown away, PyTorch's part is given back for each; the driver's side gives back almost nothing (27B still kept 0.51 GiB after all were thrown away, 1.5B gave back nothing at all), but later recordings reuse it, and it does not grow further.
  - The driver's "how much is taken" cannot tell who took it (on Windows, how much each process takes cannot be asked), so this part was always counted as "what others use". This is why the reported number drops by itself.
- **The computation now**: how much it can hold = total − what others use − 256 MiB − what is kept for passes.
  - "What others use" is taken as measured when the core has just started, and adjusted upward only when others are seen to really use more. The driver's numbers are looked at before and after recording a pass, and the extra in between counts as our own; anything that drops later is also first taken as our own (better to say others use more than less).
  - "What is kept for passes" is set from the start: three tenths of the card's total (3.6 GiB on this card). Later, it is adjusted upward only when the recorded passes plus the driver's extra together exceed this amount; measuring less does not adjust it down, because a longer prompt may not have come yet.
  - The engine's own computation of "does it fit right now" did not change.
- **The three-tenths ratio was measured only on this one card with these two models**, and 27B's 3.52 GiB falls just under it. Other cards and other models may be off, and the two directions differ: too large only means holding less; too small means the first layout already goes too far, because the layout is done before there are any passes, and adjusting the number down later does not trigger a new layout; it can only be corrected when the engine itself refuses, or at the next layout for some other reason. 27B measured only 0.06 GiB under this amount; one more length of pass would exceed it.
- **Acceptance on a real card**: each of the two models was used in the order short prompt, writing 200 tokens, long prompt twice, short prompt again, and finally all recordings were thrown away, asking once at each stage. 27B's 20 layers: 6.95 (nothing put in yet), 6.91, 6.91, 6.91, 6.92, 6.92, 6.90, 6.90 GiB; 1.5B: 6.95, then 6.91 at every stage after. Before the change, the same process dropped from 10.40 to 9.33. 27B's passes took at most 3.54 GiB in total, just under the 3.60 kept.
- **Result**: this card now says 6.9 GiB from the start (with the desktop taking 1.2 GiB), and after placement's 10% discount, 6.2. The usual pool (1.5B, 5.6 GiB as placement computes it) fits by this computation, but the margin went from 3.4 GiB to 0.6: if "what others use" is above about 1.9 GiB when the unit starts, not all layers fit, and this number is measured again only when the unit restarts. This was computed from numbers; the placement code has not actually laid it out yet; 27B would get 19 layers on the card instead of 20 (with 20 layers plus a few long jobs, the card had only 0.29 GiB left, which was too tight anyway).
- After the change, the engine's whole test suite was run only on the mini (stand-ins); on the real card only the acceptance above was run, not the whole suite again.
- Not done yet: counting the driver's extra in the recording limit; after jobs and recordings are all let go, the card still keeps 0.18 GiB of tensors more, and what they are was not looked into.

## How many positions a job can remember follows the layout (2026-12-04)

- The whole-number engine used to fix "at most how many positions one job reads" when the unit started (`--context`, default 2,048), set separately from the number the front uses for its layout. In the 27B measurement, the front laid out for 8,192 while the unit accepted 2,048, and a 4,000-token prompt was refused as soon as it came in.
- Now this number comes from the layout's rows (placement fills in the front's context on every row, brought into the engine by `place(lanes, running, rooms)`). When the engine builds a job's memory, it takes the largest among the rows its slice is in; only when no row says anything does it use its own startup number. Jobs already started do not change.
- When a row says more than the model file's position table, the job does not start, and it says both numbers and what to do (rewrite the model file with a longer position table, or set the pool's context to what the file has). It does not quietly take the smaller one: then each device would fail at a different position, and it would not be clear whose setting it was.
- Neither core takes memory up front because this number is large: the processor core requests a whole block from the system at once, counted only when used (Windows counts it toward committed memory up front); the card core starts small and doubles each time.

## Graphics card: mixture of experts (2026-12-04)

- **Before**: when the graphics card core opened a model whose feed-forward is a mixture of experts, it refused outright, and such models (the 35B-A3B kind) could only be put on the processor.
- **Why the processor core's method cannot be followed**: the processor core does "one expert computes all positions that chose it at once", and how many positions each expert gets depends on the data. A pass on the card is recorded with a fixed shape and replayed, and the shape cannot change with the data. So the card does it the other way round: each position always goes through "the few experts one position goes to", and each (position, expert) sums against that expert's own rows. A position's result depends only on itself, and whole numbers add up the same however they are added, so the two ways give the same numbers.
- **How it is stored**: all the experts' gates in a layer are stacked into one tall matrix, treated as one product (one to expand, one to shrink back), and put on the card as they are in the file (those stored in blocks stay packed). The product gets one more parameter: which matrix in the stack each position uses. With this parameter, a position sums only against that matrix's rows, and the rows' own offsets and shifts are also taken from those rows. 8-bit weights (both storage forms, floating point and bytes) and the four kinds of blocks all use the same parameter, and the product itself knows nothing about "experts". The experts of a layer must have the same shape and the same storage (all 8-bit, or all the same kind of block); if not, it refuses outright when putting them on the card. All files seen so far comply: GGUF stores a layer's experts as one tensor, so they are always the same kind.
- **Which ones to choose**: the router is an ordinary product. When choosing, each expert's score and number are combined into one number (the smaller number being larger), and then the largest few are taken; this way no two numbers are equal, and "ties go to the smaller number" does not depend on the order any library uses when taking the top few. How the chosen experts are weighted is a table, picked by the number written in the model file (softmax only over the chosen ones, or over all and then take the chosen); a file with a number not in the table is refused outright when opened.
- **The shared expert** (the one every position goes through) is a set of ordinary products, with its own curve and scale, multiplied by the sigmoid of its own row of scores.
- **The card's own kernels**: the kernel for weights stored in blocks (`runs_ended`) gained "each position reads the rows of its own matrix"; 8-bit byte weights have another kernel that reads the same way (`product_of_each`). Without the card's own kernels it takes the library steps: each position gathers its rows, unpacks them to floating point and multiplies, the same numbers, ten times slower (numbers below), and the gathered copy stays taken in the recorded pass.
- **Shift amounts**: the mixture of experts' own ones (the router, the experts' three products, the 6 extra bits kept when shrinking back, the shared expert's own scale) were moved into `shifts.py`, both cores read them from there, and the processor core's loading code no longer adds them itself.
- **Verification**: four kinds of small model (two makers' layouts, with or without a shared expert, two kinds of weighting, values in runs or mixed), on five paths that need no card and four paths on a real card, every position's scores are bit-identical to the reference implementation; tied experts are chosen the same; two kinds of layer plus mixture of experts, and GGUF-sourced mixture of experts stored in blocks, the same too; a single "each position uses its own matrix" product on its own matches the reference implementation under every kind of block, every storage form, batched and unbatched, with and without a limit. For the real 35B-A3B's first 4 layers, the card (RTX 4070 Ti) and the PC's processor core read the same 192 tokens (call sizes 1, 1, 2, 60, 128), and the resulting streams are bit-identical. 28 places were deliberately broken (the order of choosing experts, swapping the weighting methods, each shift off by one, the shared expert using the wrong curve, removing the cut, a position getting another's rows or another's values, several in each of the two cores…), and the tests go red for every one; at first 3 were missed (relying on the library's top-few order on ties, two cuts never reached), and two tests were added: "switch to a method that takes the later one on ties, and the result does not change" and "an expert computes a number over the limit".
- **Measured** (the real 35B-A3B, RTX 4070 Ti, after the passes were recorded; the card measured alone, not through the pool. The PC's resident pool was paused, the desktop took another 1.2 GiB on the card, and no other work was running on the PC; each number is the second and third of three runs, which differ by less than 1%):

| | Library steps | The card's own kernels |
|---|---|---|
| 4 layers, reading 256 tokens | 1.29 seconds | 0.13 seconds |
| 4 layers, writing one token | 9.4 milliseconds | 5.7 milliseconds |
| 12 layers (6.23 GiB), reading 122 tokens | | 0.29 seconds |
| 12 layers, reading 522 tokens | | 0.81 seconds |
| 12 layers, reading 4,022 tokens | | 6.7 seconds (8.4 seconds the first time, including recording passes) |
| 12 layers, writing one token | | 15 to 20 milliseconds |

  The same 12 layers on the PC's processor: writing one token 22.5 milliseconds (measured), reading 4,022 tokens about 21 seconds (extrapolated). After reading the long prompt, the card used 10.7 GiB (12 GiB in all, 10 passes kept).
- **Where the time goes** (8 layers, one pass of 256 positions, timing each step after waiting for it to finish, 41.8 milliseconds per layer): the kernel of the layers that keep a matrix, 13.8 milliseconds, is the largest item and has nothing to do with the mixture of experts (within one job it has to update the matrix position by position); the experts' gates and expansion 7.2 and shrinking back 5.2, together three tenths; the two per-head normalizations 3.1; the other dense products about 6.4; the router 1.0, the shared expert's row 0.7. In the expert steps each (position, expert) rereads that expert's rows, measured at about one and a half to two times the card's memory read speed, so this way of reading is about at its limit.
- **Not done**: positions choosing the same expert sharing one read (within a fixed shape, arranging (position, expert) by expert, so a block of threads reads the weights once and computes several positions); dense models have the same problem, and worse (27B 4-bit, 20 layers on the same card, takes 43 to 44 seconds to read 4,064 tokens, 2.2 seconds per layer, exactly the speed of "each position rereads the whole layer's weights"). Writing one token takes about 1.3 milliseconds per layer, of which reading weights is only a small part; most is the launch time of dozens of small steps, not yet fused. Mixture of experts passes take more memory than dense models', and the `_said` estimate only multiplies in the number of experts one position goes to, not calibrated on this model. Files whose experts in a layer are stored inconsistently are not accepted (no such file has been seen). The whole path through the pool, joined with the mini, was measured the same evening, with the numbers in `docs/newer-models.md` (not published) under "Through the pool: the PC's card, the PC's processor and the mini": 4,022 tokens in about 21 seconds, writing 38.5 tokens per second.

## Processor core: 35B reading a long prompt, the mini's slice measured step by step (2026-12-04, evening)

Through the pool, 35B was measured to take 21 seconds to read 4,022 tokens (`docs/newer-models.md` (not published)). At the time, how much each of the three slices took was pieced together from numbers measured elsewhere; here the largest slice (the mini's processor, 29 layers) was measured on its own and broken down to every step.

- **How it was measured**: Qwen3.6-35B-A3B's whole-number file stored in blocks, the first 29 layers (22 layers that keep a matrix, 7 attention layers, the same layers the mini gets in the pool), mini (M4 Pro) with 8 threads, not through the pool or the engine, just the core; the prompt is the kind used in the pool's measurement, 4,022 tokens; each way of reading twice. Load 2.6 before starting (another project's work on this machine was not running at the time), rising to 4 to 8 while measuring, which was these 8 threads themselves. The seconds for each step are summed by the core itself (`spent`); this time a separate cell was split off for "the chosen experts", which used to be counted together with routing and the shared expert.

| How it is read | Seconds (two runs) | Per position per layer |
|---|---|---|
| All at once | 12.07, 11.91 | 103 microseconds |
| 2,048 positions per slice | 12.34, 12.21 | 105 |
| 1,024 per slice | 12.65, 12.60 | 108 |
| 512 per slice (how the front reads now) | 12.90, 13.10 | 111 |
| 256 per slice | 13.91, 13.93 | 119 |

- **So the mini's slice is 13 seconds, not the pieced-together 12.4.** Slicing itself costs about 1 extra second: at 512 per slice, each slice takes 1.42 to 1.84 seconds, slower the later it is (the earlier text attention looks back at grows); the smaller the slice, the fewer positions each expert gets in it: reading all at once, each expert gets over a hundred positions on average and 4,344 products cannot take the matrix unit's fast path (taken only from 24 positions), while at 512 per slice it is 58,298.
- **Where the 13 seconds at 512 per slice go** (average of two runs):

| Step | Seconds | Share |
|---|---|---|
| The chosen experts (8 per position) | 4.45 | 34% |
| Looking back: the matrix steps of the 7 attention layers and the 22 layers that keep a matrix | 3.8 | 29% |
| The big products in and out of each layer (the q, k, v, o kind) | 3.05 | 23% |
| Normalization, curves and other small steps | 1.2 | 9% |
| Routing and the shared expert | 0.43 | 3% |

  The core did not split those 3.8 seconds of looking back further; extrapolating from each slice taking 0.07 seconds more, attention's looking back is about 2.2 seconds and the matrix-keeping steps about 1.6 seconds (extrapolated, not measured separately).
- **Counting multiply-adds**: the big products run at about 1.2 trillion multiply-adds per second (8 threads together), the experts at 0.66 to 0.8 trillion per second. If the experts were as fast as the big products, 1.2 to 2 seconds would be saved. Attention's looking back runs at about 0.2 trillion per second; it is in fact also a matrix product (this slice's queries against the earlier text's keys), now computed head by head with ordinary vector instructions; handing it to the matrix unit is estimated to save around 1.5 seconds, and would help more on models where every layer is attention. Both of these are estimates.
- **Conclusion**: no step in the mini's slice is broken; the three largest items each take around a third, and one of them (the big products) is already this core's fastest speed. Doing both items above would only take it from 13 seconds to about 10, not to the "down to 5 seconds" said earlier.
- **What the whole path would do**: only the mini's 13 seconds was measured. The other two slices are extrapolated: the card's 10 layers about 5.6 seconds (scaled by layers from the card's 6.7 seconds for 12 layers alone; remeasured late at night, sliced reading is also 0.55 seconds per layer, see below), the PC processor's 1 layer about 1.75 seconds (extrapolated from a small 128-position measurement), and about 1 second on the way. By these numbers, the reading speed per layer is 0.45 seconds on the mini, 0.56 on the card and about 1.75 on the PC's processor: when reading prompts, the card is not faster per layer than the mini's processor (it rereads the weights for every position), and the x86 processor is four times slower (it has no fast path for reading many positions at once).
- **The card's slice was remeasured late the same night, because it was found that the PC had not really been freed during the afternoon measurement**: the PC's host has a "pause", used to stop the resident units when borrowing the PC for measuring. Since 2026-11-30 this pause had in fact not stopped any unit (the host still reported paused; fixed at 21:45 that day), so every measurement on the PC that afternoon and early evening had the resident card unit and processor unit still running, with one to two GiB on the card not belonging to the measurement. After the fix (the host's record had STOPPED this time), 35B with 4,022 tokens was remeasured on the card alone:

| Layers on the card | All at once | 512 positions per slice | Card usage when done reading (12 GiB in all) | Writing one token afterwards |
|---|---|---|---|---|
| 12 | 6.67 seconds | 6.68 seconds | 9.6 GiB | 10.7 milliseconds |
| 14 | 7.73 | 7.74 | 10.7 | 12.3 |
| 16 | 8.81 | 8.82 | 11.8 | 14.4 |
| 18 | Fits (9.35 GiB), but there is no memory left for a job of 4,086 positions, and the core refuses | | | |

  So: the card holds 16 layers (very full), not the 12 written earlier; sliced reading is as fast as reading all at once, 0.55 seconds per layer, regardless of how many layers are on it; the time for 12 layers is exactly the same as measured in the afternoon (6.68 seconds), so the afternoon timing on the card was not disturbed by the resident copy; what was affected was "how many layers fit". In the early-evening run through the pool, placement put only 10 layers on the card, and I first thought the resident copy was taking the room; checked back the same night, it was not: with the card empty (a card unit started after the pause), placement still put only 10 layers. The cause is that the card core's own report of "how much it can hold" is conservative: the memory it keeps for recorded passes and jobs has not been calibrated for mixture of experts models; this needs to change, noted in "Still unknown".
- **Remeasured through the pool after overlapped reading was done** (the same night; overlapped reading: each unit reads a different slice, and as soon as it hands one slice on it reads the next). The layout was the same as in the early evening (PC processor 1 layer, mini 29 layers, card 10 layers), and the PC's resident units really were stopped this time. Measured twice; only the second was clean:

| 4,022 tokens to the first token | Early evening (not overlapped) | Overlapped, another project's work on the mini (23:08) | Overlapped, mini quiet (23:33) |
|---|---|---|---|
| First round | 20.8 to 21.9 seconds, p90 21.8 | 15.8 to 19.3 seconds, p90 19.2 | 13.4 to 14.5 seconds, p90 14.3 |
| Second round | 20.8 to 21.4 seconds, p90 21.3 | 14.6 to 19.1 seconds, p90 18.5 | 13.5 to 13.8 seconds, p90 13.8 |
| Continuous writing, average per second | 38.5 tokens | 23.5 tokens | 38.0 tokens |
| The mini's load | 4 to 8 | 6.9 to 15.8 | 1.5 to 8.5 |

  During the first measurement another project's four processes on the mini were running the whole time (I wrote asking it to stop; its background work does not receive letters), and the mini's slice was slowed by 40% to double, so the numbers only show that overlapped reading has an effect. Afterwards that project provided a stop file (create it and it pauses, delete it and it continues); before the second measurement the file was created and measuring began only after its processes were seen to stop, and after measuring the file was deleted and it was seen to resume. **The clean result is 13.8 to 14.3 seconds (p90), 7.5 seconds less than without overlapping**, the same as computed from "after overlapping, the slowest slice decides, and that is the mini's 13 seconds". Continuous writing and short prompts (p90 for 22, 122, 272 and 522 tokens: 0.19, 0.68, 1.38 and 2.47 seconds) are the same as in the early evening: prompts read in one slice do not benefit from overlapping. 132 jobs over the two runs, with no failures at the front.
- **How far this goes**: after overlapped reading, the time is decided by the slowest slice; with the current layout (mini 29 layers) it measured 14 seconds. With 16 layers on the card and 24 on the mini, per-layer speeds give the mini about 10.8 seconds (computed). The card's conservative report of its room was changed afterwards (see "The memory kept for passes is computed per model"): with the new numbers placement can fit 13 layers, the mini then having 26 or 27 layers, about 12 seconds; this is to be measured together once placement balances by prompt reading. Beyond that, the PC's processor has to take layers from the mini, and how fast x86 is once it has a fast path has not been measured; tuning the mini itself is estimated to save another two or three seconds. So "the entry-level combination reading a brand-new 4,000-token prompt cannot reach the 6 seconds in the threshold table" is still my judgment, not a conclusion: what was measured is 14 seconds, the measured per-layer speeds support "9 to 11 seconds once the card is full", and no path within 6 seconds has been seen. What is sure to get within 6 seconds is the case that needs no rereading (the same opening already read, reading only the newly added tokens), which needs "keeping the opening already read", not done yet.
- **The core's computation did not change this time**; only that one timing cell was added. The two items above (experts, attention's looking back) are not done for now: Qwen4's attention looks only at selected tokens for each position, so the looking-back part will be rewritten then, and changing it once for 3.6 now does not pay off; the experts item saves little.

## Graphics card: the memory kept for passes is computed per model, no longer a flat three tenths (2026-12-05, small hours)

- **The problem**: for 35B (mixture of experts) on an empty 12 GiB card, placement put only 10 layers by the room the card reported, while the card alone can hold 16. Before any pass has been recorded, the card always reported three tenths of the card (3.6 GiB) as being for passes; this three tenths was set on 12-01 with one card and two dense models (27B's 20 layers, with passes taking 3.5 GiB).
- **Only measuring showed what was off** (the card alone, 35B's 12 layers, reading 4,022 tokens and then writing, printing "the core's estimate" and "what it actually takes" for every pass): the core's estimate for each pass was already accurate: five passes of 256 positions each, looking back 256 to 4,086 tokens, estimated at 242 to 301 MiB, actually 238 to 302 MiB (0.88 to 1.00 times). The same estimate applied to 27B gives 2.52 GiB, while 2.35 was measured on the card on 12-01. Only the "three tenths" was off: a mixture of experts model moves only a quarter as many numbers in and out per position as a dense model of the same size, its passes take only 1.2 GiB in total, plus the 0.5 the driver takes outside PyTorch, 1.7 GiB, yet 3.6 was kept.
- **The fix**: once a model has been opened on the card, it says itself how much its passes will reach: at the longest length this model reads, one pass for each looking-back length, plus the one-position pass, added up by the core's estimate (using the actual numbers for passes already recorded), plus a half (what the driver takes outside PyTorch: 0.50 times for 27B, 0.40 times for 35B). What the card keeps for passes is this number, at most the original three tenths; if several models have been opened on the same card, the largest is taken; before any model has been opened, it is three tenths as before; if the actual passes exceed what was said, the actual ones are used. This number is remembered after the model is unloaded, because placement lays out the layout after the device has tried the model and unloaded it (the original code computed it only while the model was open, so placement would not get it). How much passes take does not depend on how many layers are on the card (a pass goes layer by layer, using the same space), so it can be said without knowing the layout.
- **Checked on a real card** (RTX 4070 Ti 12 GiB, resident units stopped, the card already having 1.2 GiB for the desktop and CUDA):

| When | The card says it can hold | Kept for passes |
|---|---|---|
| No model opened yet | 6.95 GiB | 3.60 (three tenths) |
| 35B opened (it says passes will reach 2.05 GiB, computed for 8,192 positions) | 8.46 | 2.05 |
| After the model is unloaded | 8.46 | 2.05 |
| After putting 14 layers (7.27 GiB), reading 4,022 tokens and writing 32 tokens | 8.45 | 2.05 (actually reached 1.77) |

  In the end the card used 10.7 GiB (of 12). Placement takes 90% of 8.46, 7.6 GiB, and after subtracting the output score table, computes that 13 layers fit (previously 10); it has not actually been laid out through the pool yet.
- Dense models are unaffected: 27B by this computation is 2.52 plus a half = 3.78 GiB, over three tenths, so three tenths is still kept, as before.
- This code was deliberately broken in nine ways (no limit, adding several models together, not adding the driver's half, missing the one-position pass, counting only the longest looking back, the card not knowing a model was opened…), and the tests caught them all; "remembered after the model is unloaded" has its own test.

## Graphics card: where the new kinds of layer are slow per layer (2026-12-07, small hours, the PC's RTX 4070 Ti)

The question to answer: our card core takes about 1 millisecond per layer (4B whole on the card measured 0.8 to 1.0, Qwen4's layers 1.55), while on the same card Strata takes about 0.22 milliseconds per layer (unpublished measurement notes). Where does the time go?

The method is `experiments/card_layer_time.py` (not published): the model's layers are put on the card the way a unit would, one job reads 200 positions and then writes one token at a time (recorded and replayed passes, the way it normally runs), while reading the card's clocks every 100 milliseconds; then the same token is computed step by step without recording, counting how many steps there are on the card and who launched each. The PC's resident unit was paused (00:24 to 00:31, 00:34 to 00:39), and the desktop took about another 1 GiB on the card.

| | Qwen2.5-1.5B (whole) | Qwen3.5-4B (whole) | Qwen4-35B-A3B layers 29 to 39 |
|---|---|---|---|
| One token | 10.1 milliseconds | 24.0 milliseconds | 13.4 milliseconds (10 layers) |
| One layer | 0.36 milliseconds | 0.75 milliseconds | 1.34 milliseconds |
| Steps on the card for one token (per layer) | 2,413 (86) | 10,162 (318) | 10,067 (1,007) |
| Of which the core's own / the library's | 762 / 1,651 | 797 / 9,365 | 422 / 9,645 |
| The card's clocks while measuring | P2, memory 10,251 MHz | Same | Same |

("One layer" for 1.5B and 4B includes the pass for the vocabulary and scoring; the Qwen4 column is layers only.)

- **It is not the clocks.** All three were measured with the card at full speed (P2, memory clock 10,251 MHz).
- **It is the number of steps.** The new kinds of layer (layers that keep a matrix, gated attention, mixture of experts, Qwen4's four streams) have three hundred to a thousand steps per layer, 95% of them the library's small steps (an add, a shift, a compare each count as one step); the old kind of layer (1.5B), after its chains of small steps were each written as one kernel on 11-28, has 86 per layer. In a recorded replay, a step takes at least 0.84 microseconds, and a small operation about the size of one layer's takes about 1.45 microseconds (measured separately with a pass of fake small steps); multiplying this by the number of steps, Qwen4's 10 layers come to 8.4 to 14.5 milliseconds, and the whole token measured 13.4 milliseconds. This is "number of steps times a separately measured unit price", not a direct measurement of how long each of these steps takes, but the order of magnitude is clear: most of the time of Qwen4's layers on the card is the fixed cost of launching small steps, not computing.
- **Which steps.** The library's small steps split by "which of the core's functions launched it" (6,382 for Qwen4's 10 layers, 6,266 for 4B; one small step may be more than one step on the card, so the numbers are smaller than in the table above):

  | Function (what it does) | Qwen4 per layer | 4B per layer | 1.5B per layer |
  |---|---|---|---|
  | `_over_root` (divide each row by the root of its sum of squares) | 342 | 84 | None |
  | `_shift` (shift and round) | 105 | 31 | 3 |
  | `_product_of` (before and after a product) | 70 | 29 | 7 |
  | `_norm`, `_narrowed`, `_read`, `_matrix_kept`, `_length_one` etc. | 5 to 24 each | 4 to 11 each | 4 to 8 |
  | `_in_runs` (before and after summing weights stored in blocks) | 9 | 4 | 20 |
  | The mixture of experts' own (`_shares`, `_mixture`, `_chosen`, `_softmax`) | 17 in total | None | None |

  In Qwen4's layers, the one function `_over_root` takes more than half, and the first three together 80%. `_over_root` is a dozen or so lines of number-by-number operations (finding the number of digits, sum of squares, correcting after the root, dividing, shifting), about twenty steps per call, called a dozen or so times per layer; it is exactly the kind of thing [card_fused](../src/fjotur/engines/whole/card_fused.py) should take in, "a chain of small steps written as one kernel"; 1.5B's normalization (`normed`) is already done this way, but when the new layers were added on 12-03 and 12-04 these functions stayed as separate steps.
- **Clocking down is also real, but only when the card has to wait a long time.** In the same measurement the card was left idle between tokens: idling 5 and 20 milliseconds made no difference (4B 23.5 and 23.8 milliseconds; Qwen4's layers 16.5 and 16.6, this set including scoring); idling 60 milliseconds dropped it to P3 with a memory clock of 5,001 MHz, one token taking 37.7 milliseconds (4B) and 34.3 milliseconds (Qwen4's 11 layers, 3.1 milliseconds per layer). The latter is exactly the card's 3.1 to 3.3 milliseconds per layer measured on the night of 12-06 with "processor 29 layers plus card 11 layers": for every token the card waits for the processor's 59 milliseconds. So in that arrangement, fixing the power setting can win back half of the card's slice (about 1.5 milliseconds per layer), not all of it. With a synthetic workload, idling 2 to 10 milliseconds already slows it (unpublished measurement notes); real passes did not slow down within 20 milliseconds.
- **How long the fix takes, how fast it can get** (what is on record and what is guessed written separately):
  - On record: writing chains of small steps as kernels, checking them one by one against the separate steps before opening a model, took a little over three hours on 11-28 from the card core's first run (16:52) to the commit (20:06); after the 1.5B kind of layer was done it was the table's 86 steps and 0.36 milliseconds per layer (including scoring).
  - My estimate: this time five or six functions need to be taken in (`_over_root`, `_shift`, `_length_one`, `_read_to_length_one`, the `_norm` Qwen4 uses, the mixture of experts' four small functions); half a day to write and check, half a day remeasuring on the real 4B, 3.6, 3.8 and Qwen4, about a day in all.
  - Guessed: how fast each layer will be once they are taken in. 1.5B's 0.36 milliseconds is the record of "layers already fused" on the same card, but its layers are smaller and simpler; I guess Qwen4's layers will land at 0.3 to 0.5 milliseconds (now 1.34), and 4B at 0.35 to 0.5 (now 0.75). On 11-30 "nearly three times" was extrapolated the same way and not actually reached, because part of the small steps is real computation; so this range only counts once it is done and measured.
- **What it means for the PC alone.** Once these functions are taken in, the card's 11 layers go from 16 milliseconds to about 4 to 6, but the processor's 29 layers are still 59 milliseconds, so a token only goes from 95 to around 65 milliseconds. To get much faster, more layers have to stay on the card: the card at 0.3 to 0.5 milliseconds per layer against the processor's 2.0, each layer moved saves 1.5 milliseconds. That is, the estimate table I gave Product on the night of 12-06 (taking the card as a fixed 1.0 to 1.55 milliseconds per layer, so "storing experts separately is not key to speed") no longer holds after this measurement: once the card's layers get faster, moving layers onto the card (smaller files, experts stored separately) becomes a lever for speed again. That table will be redone once this is done and measured.

### After fusing them (2026-12-07 00:52 to 02:00, the same card)

Following what was found above, the chains of small steps in the new kinds of layer were fused into kernels, in two rounds, each remeasured on the card:

| Time per layer (card at full speed) | Before | First round | Second round |
|---|---|---|---|
| Qwen4-35B-A3B layers 29 to 39 | 1.34 milliseconds | 0.90 | 0.69 |
| Qwen3.5-4B (whole, including vocabulary and scoring) | 0.75 milliseconds | 0.64 | 0.52 |
| Qwen2.5-1.5B (already fused) | 0.36 milliseconds | 0.36 | 0.35 |

- **First round**: "divide each row by the root of its sum of squares" (`_over_root`) and "shift and round" (`_shift`) were each written as one fused kernel.
- **Second round**: (1) a hand-written kernel of the card's own narrows the positions' values to 8 bits: a run (at most 32 columns) is handed to 32 threads working together, which compute at once the narrowed values, each run's step size, and the step size times that run's sum; the products for weights stored in blocks read the three things it gives directly, and the dozen or so library small steps before and after each product are gone. (2) Normalization with "an extra number added under the root", bringing a row to length one (small rows doubled first), and the kind used after reading out of the layers that keep a matrix each went from twenty or thirty steps to three (finding the minimum and maximum, the sum of squares, one kernel).
- **Every number stayed the same.** Before opening a model, all these kernels are first checked against the separate steps with extreme values (the check that was already there; this time it caught an error: the first version of the narrowing kernel treated every run as a fixed 32 columns, while the small test model has 16 columns per run). They were also checked on real files: 4B whole reading 112 positions, 27.56 million scores, and Qwen4 layers 29 to 39 reading as many positions, 910,000 numbers; the card and the same machine's processor core give the same value for every number. The card's tests (against the spec) passed 123 on the real card, and the ones that run with stand-ins when there is no card passed on the mini.
- **Fixed per pass and per layer.** Qwen4's layers with 1, 5 and 10 layers placed, measured once each (after the second round): 0.88, 3.45 and 6.61 milliseconds, that is, about 0.64 milliseconds per layer plus about 0.24 milliseconds per pass.
- **Still three times from Strata's 0.22 milliseconds per layer.** Before fusing in the small hours of 12-07 I guessed it would land at 0.3 to 0.5 milliseconds; it is actually 0.69. The library's small steps went from 965 per layer to 134 (Qwen4; 4B from 293 to 48), and the time saved works out to about 0.8 to 0.9 microseconds per small step; at that unit price, fusing all the remaining 134 would save at most another 0.11 milliseconds, so fusing small steps alone cannot get below 0.55. What remains is what the kernels themselves do (mainly reading the experts' weights and summing), and only a separate measurement of "a pass with only products" can tell whether that part can get faster.
- **Not fused yet** (the library's small steps per layer for Qwen4): finding minimum and maximum and summing around normalization 22, reading the mixing of the several streams (`_read`) 12, products 12, matrix keeping (`_matrix_kept`) 11, mixture of experts (`_mixture`, `_shares`, `_chosen`, `_softmax`) 18, the rest a few each, about 134 in total.
- **Once the card is faster, waiting for other machines costs more** (02:13, the same 10 layers, the card left idle between tokens):

  | Idle before each token | One token (10 layers) | Card state |
  |---|---|---|
  | No idle | 6.6 milliseconds | P2, memory clock 10,251 MHz |
  | 30 milliseconds | 12.8 milliseconds | Dropped to P3, 5,001 MHz |
  | 40 milliseconds | 40.6 milliseconds | P5 and P8, 810 MHz |
  | 50 milliseconds | 42.2 milliseconds | Same |

  Shorter intervals measured later at 04:22 the same day (the same 10 layers, once each; a separate start):

  | Idle before each token | One token (10 layers) | Card state |
  |---|---|---|
  | No idle | 6.55 milliseconds | P2, 10,251 MHz |
  | 10 milliseconds | 6.92 milliseconds | P2, 10,251 MHz |
  | 20 milliseconds | 11.27 milliseconds | Jumping between P2 and P3 (P3 in 31 of 37 readings), 5,001 MHz |
  | 30 milliseconds | 16.60 milliseconds | P3, 5,001 MHz, graphics clock dropping to 982 MHz |

  So the boundary is between 10 and 20 milliseconds: idling 10 milliseconds is still full speed, idling 20 milliseconds is already 1.7 times slower. The 30-millisecond point measured 12.8 and 16.6 in the two runs; in this range each measurement differs by a few milliseconds.

  Before fusing, a pass took a dozen or so milliseconds, idling 20 milliseconds did not clock down, and idling 60 milliseconds doubled it; now a pass takes only 6.6 milliseconds, the card is idle a larger share of the time, idling 30 milliseconds doubles it, and idling 40 milliseconds or more drops it to the lowest levels, so a pass takes 40 milliseconds, slower than before fusing. So whenever the card has to wait tens of milliseconds for another machine for each token (on the night of 12-06, "processor 29 layers plus card 11 layers" waited 59 milliseconds), tonight's gain from fusing small steps is eaten by clocking down in that arrangement, or even reversed; arrangements with the whole model on the card, writing one token after another, are unaffected. This was measured with "idling a fixed time"; the actual arrangement through the pool has not been remeasured. On 12-07 it was decided not to change the power setting for now; this table was measured after that.
- **How many layers the card holds is decided by the weights, not the jobs' memory.** Qwen4's layers take 0.529 GiB per layer on the card (4-bit file), while a job keeping memory for 8,192 positions takes only 0.005 GiB per layer (0.048 GiB for 10 layers; 0.30 GiB for 4B's 32 layers). On 12-06 I worked backwards from "9B does not fit" to 0.14 to 0.4 GiB of job memory per layer; that reasoning was wrong. Also, Qwen4's first layer has to read the vocabulary by token, which the card core cannot compute yet, so the first two layers are always on the processor.
- **Other models**: 3.6-35B-A3B layers 30 to 40 (including scoring, 27.56 million numbers) and 3.8-27B's first 6 layers (570,000 numbers) open with the new kernels, and the card and the processor core give the same value for every number.
- **Measurement conditions**: the PC driver's power setting was not touched; the resident unit was paused (00:52 to 02:00, 02:10 to 02:17); the desktop took about another 1.2 GiB on the card.

### The room the card keeps for recorded passes: estimated higher than actually used (2026-12-07 02:29 to 02:32, measured; changed the same morning, see the next section)

Placement gave the 12 GiB card only 11 layers of Qwen4 (6.4 GiB), and said 9B whole (5.5 GiB) does not fit. What blocks it was found to be the room the card itself reports (`Card.room_bytes`): the card's memory minus other programs, minus the 256 MB never taken, minus a piece kept for recorded passes; and placement then multiplies by 0.9 once more. How much is kept for passes is estimated from a formula when the model opens (`passes_to_come`). All these files have 8,192 positions, so it is not that the positions are reported too large; it is the formula itself estimating high. On the card, one job actually read 256 per pass up to 7,936 positions and then wrote 20 tokens, to see how much the passes really take:

| | Formula estimate | Actual (the passes' own / taken additionally by the driver) | Kinds of pass made |
|---|---|---|---|
| Qwen4-35B-A3B (layers 29 to 39) | 3.22 GiB | 1.23 (1.13 / 0.10) | 6 |
| 3.6-35B-A3B (layers 30 to 40 and scoring) | 2.05 GiB | 1.51 (1.37 / 0.14) | 8 |
| Qwen3.5-9B (whole) | 2.87 GiB | 1.71 (1.57 / 0.14) | 8 |

- For one pass (256 positions) the formula estimates 242 to 478 MiB, actually 198 to 342; Qwen4 is the furthest off (estimated 402 to 430, actually 230), because the terms the formula adds for "several streams" and "keeping a matrix" were set on other models.
- For "recording also takes the driver's memory" the formula always adds 50%; this time it measured around 10%. When the 50% was set on 12-05 a pass had several thousand steps; after tonight's fusing of small steps a pass has fewer steps, and recording takes less along with it. The old kind of layer (1.5B, 27B) was not remeasured on this item tonight.
- 9B whole (32 layers, vocabulary, scoring) was actually put on the card in this measurement and read all 7,936 positions, and after measuring the card still had 2.9 GiB free. So on the night of 12-06, "9B does not fit on this card" was the reserve and placement computations saying it does not fit, not it really not fitting; at the time I explained it as "4-bit doubling on the card" and "the jobs' memory being too large", both wrong.
- Resetting the formula from the actual numbers plus a little margin, and having the placement side multiply by 0.9 only once, this card could go from 11 layers to around 16 on the current 4-bit file (Qwen4; computed, not tried). What has to change is an estimate used by every card and every model, and the cost of keeping too little is every job having to remake its passes, so it should be set after measuring all kinds of layer (1.5B, 27B, 3.6, Qwen4, 4B, 9B); not changed tonight.

### The room the card keeps for recorded passes: measured on six models, reset (2026-12-07 09:07 to 10:02, the same card)

The previous section measured only three models and one usage, so first the measurement was completed (`experiments/card_passes_kept.py` (not published)): six models (1.5B, 4B and 9B whole on the card; 3.6's 12 layers, 27B's 12 layers, and 16 and 19 layers of Qwen4's 3-bit file), three kinds of job (reading 256 per pass up to the position limit, then writing 20; reading 57 and then writing 2,100; reading 60 per pass up to 7,900, like many rounds of short conversation), plus, for the small models whole on the card, 4, 16 and 64 jobs sharing a pass; all rerun two to three rounds, to see what happens when squeezed-out passes are remade. The card is 12 GiB, the desktop and this process's own runtime take 1.2 GiB, and there was no other work on the card while measuring (one round of 1.5B collided with hashing and does not count).

**Five things measured**

- **How much a pass takes does not depend on how many layers are on the card.** 9B with the first 16 layers, the last 16 layers, or all 32: every pass is the same size (238 to 342 MiB for 256 positions). So the approach "a model can say how much its passes need as soon as it opens" stands.
- **The memory the driver takes additionally depends on "how many recordings are kept", not on a ratio of the passes' size.** Per recording: dense layers, 12 to 32 layers, 9 to 19 MiB; mixture of experts, 12 layers, 22 MiB; Qwen4 (mixture of experts plus four streams) 16 layers 28 MiB, 19 layers 26 MiB (up to 33 for the 256-position passes). Once 16 are kept it grows no further: the same jobs rerun three rounds, passes remade dozens of times, 1.5B stays at 0.29 GiB and Qwen4 19 layers at 0.41 GiB. When passes are squeezed out this piece is not given back to the card, and remaking them takes no more. The original computation was "what the passes take plus 50%", which undercounts on small models (for 1.5B it is actually 30% of the passes) and overcounts on large ones.
- **What is kept are the 16 most recently used passes, not the 16 largest.** After 4B made 22 kinds of pass, the 16 kept took only 0.20 GiB; the big 256-position passes had long been squeezed out by "keep at most 16". So keeping room for "the 16 largest passes" would not make passes remade less often, only make the card hold fewer layers (computed that way, what 3.6 can hold actually drops from 8.50 to 7.60 GiB); not adopted.
- **Squeezing passes out and remaking them shows no measurable cost.** With Qwen4 at 19 layers (the card almost full), the three kinds of job in turn, each round 7 passes stepped aside for lack of memory and were remade later; across three rounds each job took the same time (28, 35, 27 seconds), with no memory errors, and the driver's reported free space at its lowest was 0.24 GiB, right against the 256 MB never taken.
- **Every term of the estimate for a pass is too large.** When the factors were set on 12-05 a layer had several thousand small steps; after fusing (see "After fusing them" above) each pass takes 30% to 40% less, and mixture of experts differs a lot from ordinary layers, so they cannot share one factor.

**What changed** (`engines/whole/card.py`)

- **The estimate for a pass** (`_said`) was reset from 98 kinds of pass on six models, on the condition that no pass actually takes more than its estimate: a fixed 22 MiB per pass; inner numbers 52 bytes per position (mixture of experts 128); looking back 4 per head per position; layers that keep a matrix 40 per number (was 100); several streams an extra 12 per number (was 80). Passes of 64 positions and up actually take 0.66 to 0.99 of the estimate; some of the smallest passes take only 2 MiB, estimated at 23. Mixture of experts has only two models, with the same expert size, and several streams only Qwen4, so these two terms were in effect set by one model; if they estimate too little, passes not yet made are estimated upward by the ratio by which made passes exceeded their estimate (the existing method).
- **The model says how much its passes need** (`passes_to_come`): the passes a long conversation will make (256 positions, one pass for each looking-back length, plus one one-position pass) added up by the formula above, plus "32 MiB per recording times 16". The small passes of short rounds and passes shared by several jobs are not included: the card keeps them if there is room, and otherwise squeezes out the least recently used first.
- **The room the card reports no longer shrinks because other kinds of pass are kept** (`room_bytes`). It used to be that as soon as the kept passes added up to more than was said in advance, the reported room dropped and never came back, and at the next layout this card held fewer layers; yet those passes could step aside at any time. Now it drops only when "the piece the driver takes additionally and never gives back" exceeds what was kept for it in advance.

| | One 256-position pass: actual | Estimated before | Estimated now | Model says passes need (before → now) | This card can hold (before → now) |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | 118 to 130 MiB | 154 to 175 | 139 to 160 | 0.98 → 1.10 GiB | 9.56 → 9.45 GiB |
| Qwen3.5-4B | 188 to 280 | 309 to 433 | 203 to 327 | 2.54 → 1.93 | 8.01 → 8.61 |
| Qwen3.5-9B | 238 to 342 | 354 to 478 | 242 to 366 | 2.87 → 2.16 | 7.68 → 8.38 |
| Qwen3.6-35B-A3B | 198 to 326 | 242 to 366 | 230 to 354 | 2.05 → 2.09 | 8.50 → 8.45 |
| Qwen3.8-27B | 280 to 472 | 481 to 667 | 329 to 515 | 3.93 (capped at three tenths, 3.60) → 2.79 | 6.95 → 7.76 |
| Qwen4-35B-A3B (3-bit file) | 230 to 264 | 402 to 430 | 254 to 282 | 3.22 → 1.83 | 7.33 → 8.71 |

- 1.5B and 3.6 went up a little because the driver's piece is now counted in full for 16 recordings (1.5B used to be undercounted).
- **Against the actual peaks** (passes plus what the driver takes, not including jobs' own memory): Qwen4 16 layers, the first two kinds of job, 1.77 GiB (said 1.83); 3.6's 12 layers 1.83 (said 2.09); 27B's 12 layers 2.21 (said 2.79); 1.5B counting only single-job passes 0.96 (said 1.10). When all three kinds of job come it goes over: Qwen4 19 layers 1.85 in the first round and 1.97 after, the extra being the "squeezed out and remade" described above. 1.5B with passes shared by 4 to 64 jobs reached 1.33; shared passes were never in this number, and fitting them is checked separately when accepting jobs.
- **Qwen4's 3-bit file on this card**: 0.40 GiB per layer, and the scoring piece together with what the process itself takes extra about 0.81 GiB (both inferred from the driver's reported free space). A room of 8.71 GiB holds 19 layers plus scoring (8.41) and one job reading up to 8,192 (0.11); the verification above was run with this arrangement. The old 7.33 held only 16 layers.

**Not changed, to know**

- **The room the card reports drops by 0.04 to 0.13 GiB when the model opens and the weights are put on, only this once; passes being squeezed out and remade do not make it drop further.** Two models were measured broken down (Qwen4 measured additionally 11:40 to 11:45): 1.5B drops 0.04 GiB; Qwen4 with 19 layers drops 0.04 when opening the model and another 0.08 when putting the weights on, 0.13 in all (8.71 → 8.58 GiB). After that, three kinds of job in three rounds with passes squeezed out 16 times, the reported room stayed at 8.58 (plus or minus 0.003). The missing piece is the growth of this process's own runtime, which the driver counts together with other programs, so it is counted as "others using more"; it really cannot be used for weights. The layout uses the number from before putting things on, so it is that much too optimistic: Qwen4 on this card gets 19 layers laid out with 8.71, but only 18 with 8.58 (and when actually placed through the pool it was 18), and only the 256 MB never taken kept it from going wrong. To have it say the right number before putting things on, the size of this piece must be known first (it seems to depend on how much is put on); not done.
- **Several jobs sharing a pass save less on large models, and nothing at all at 2 jobs** (11:45 to 11:47, 9B and 1.5B whole on the card, each writing after reading 57 tokens):

  | Jobs per pass | 9B one pass | 9B total per second | 1.5B one pass | 1.5B total per second |
  |---|---|---|---|---|
  | 1 | 28.2 milliseconds | 35 tokens | 12.2 milliseconds | 82 |
  | 2 | 56.4 | 35 | 15.5 | 129 |
  | 4 | 54.9 | 73 | 12.3 | 324 |
  | 8 | 99.3 | 81 | 16.8 | 476 |

  The smallest shared pass is 4 seats, so 2 jobs compute a 4-seat pass; and with 9B alone the card is already 90% busy (every position has to read the weights once; a pass reading 256 is also 9.3 milliseconds per position), so one more position is one more share of work, unlike 1.5B alone, where the card is only half busy and most of it is launch overhead. If the front, measuring the sharing curve, stops when 2 jobs show no gain, it would miss more than double at 4 and 8 on this kind of model. What could be done and was not: add a 2-seat pass; have the card's kernels read the weights once for several positions (a big job, and with mixture of experts each position picks different experts, so it only helps ordinary layers).
- The "three tenths before any model has been opened" cap was not reset.
- Measured only on this one card (Windows). Other cards, Linux, and cards without the hand-written kernels (passes then have to gather the jobs' memory first; that item was not remeasured) were not measured. Large models do not fit whole, so passes shared by several jobs were measured only on 1.5B, 4B and 9B.
- Several jobs each reading up to 8,192 positions at once with all seats full has to be tested in the pool together with the placement side (multiplying by 0.9 only once); not done in this section.

## Processor core: it actually takes more than it reports, and what it lets go is not fully given back (2026-12-07 midday, mini; changed to mapping the same afternoon, see the end of this section)

Seen when actually placing on two machines: when the Mac's unit held the vocabulary and 21 layers of Qwen4's 3-bit file, it reported 9.30 GiB loaded, while macOS counted it as actually taking 11.4 GiB (11,629 MB), more than the 11 GiB lent. Reproduced on the mini by opening the processor core directly with the same file (not through the pool; the mini's swap was using 9.6 GB at the time, so only the two sets that measured steadily are listed):

- **A clean load already takes about 0.9 GiB more.** Right after putting the vocabulary and 21 layers: the core's own count 9.297 GiB (the sum of the arrays' sizes, i.e. the number reported), the process actually 9.71; after one job reads 1,280 tokens and writes 100, 10.2. The extra is Python and the file's directory (this file has 167,000 arrays, and the directory alone is three or four hundred MB), a pass's scratch space and the job's memory, and other bits. None of these were ever counted in "loaded".
- **Layers let go are not all given back to the system.** Putting 40 layers and then letting go of 19, the process keeps about 3 GiB more than when putting only 21; putting 14 and letting go of 6 keeps 1.4 GiB more. Python's side really did free everything (with tracing on, after letting go it is back to the original number); what keeps it is the system's allocator, and asking it to give back (`malloc_zone_pressure_relief`) reports 0. The 12-02 work ("After letting go of a model, is the memory given back to the system") dealt with each pass's scratch space and the large-block cache; this time it is the weights themselves: in a mixture of experts file each expert is a block of a few hundred KB, and over a hundred thousand blocks are put and let go. Whether the part of that unit's 11.4 GiB beyond 10.2 came about this way (whether it put other layers before settling at 21) is still being looked into.
- **How to solve it**: the weights are now read from the file into the allocator's memory, so they are dirty, get swapped out when memory is tight, and are not fully given back when let go. The file is an uncompressed npz, and each array is contiguous in the file, so it can be mapped in directly (the older models already have a mapping method; this kind, stored in blocks, does not yet). After mapping, the process takes only scratch space, and the weights are clean pages that can be dropped and read again; for a 16 GB Mac this matters more than tightening placement's margin.

**Changed to mapping** (2026-12-07 12:40 to 13:00; `Together` in `engines/whole/stored.py`, `_in_runs` in `forward.py`)

- **How**: when a model is opened from a file, the whole file gets one read-only mapping, and the arrays the block-stored matrices use take that part of the mapping directly, without copying. Only arrays where "the type in the file is the same as what the C side wants, and the start lines up" are taken: the small numbers (`small`), the runs' multipliers (`run.scale`) and `run.less` are all single bytes and all qualify, 16.4 GiB of the 17.5 GiB body of Qwen4's 3-bit file; the blocks' multipliers are 32-bit, only a quarter of whose starts in the file happen to be aligned, and the unaligned ones are read in as before. Read-only so that any error writing to the weights crashes right away in the tests, instead of quietly dirtying pages.
- **Once placed it is still as good as in memory**: when a piece is placed, every page of the mapped arrays is touched once, so measuring per-layer time or the sharing curve afterwards does not measure the disk.
- **Measured** (mini, Qwen4's 3-bit file, vocabulary plus 21 layers):

  | | Before | After |
  |---|---|---|
  | Once placed, what the process itself takes | 9,948 MB | 697 MB |
  | Then running one job reading 1,280 tokens and writing 100 | about 10,450 MB | 1,116 MB |
  | Putting 6 more layers and letting them go, three rounds in a row | Each round keeps a bit more (putting 14 and letting go of 6 keeps 1.4 GiB more) | Always back to 680 to 695 MB |
  | Clean file pages (can be dropped and read again) | 0 | 9,423 MB |

  The core's own count of what is loaded did not change (9.297 GiB, of which 8.932 GiB is now in the mapping). The 0.7 GiB the process itself takes is Python and the file's directory, the unaligned 32-bit arrays and assorted small tables.
- **Numbers unchanged**: Qwen4's comparison files (`experiments/hashes/`) on the mini, whole 12 lines and cut into five slices 15 lines, all the same; writing 21 milliseconds per token, no slower (not measured on a quiet machine, so it can only be said it is no slower). The 1,080 related tests pass on the mini; the two mapping tests pass on Windows. The PC's x86 also ran it with the real 28 GiB file (13:15 to 13:20, the PC's resident unit paused): whole 12 lines and cut into five slices 15 lines all the same, putting 40 layers 25 seconds, writing 90 milliseconds per token (88 this morning without mapping). 4B (the kind with layers that keep a matrix) on the mini, whole and cut into four slices, is the same too.
- **Not done, to know**:
  - The unit's reported "loaded" is still counted by array size. These pages are now clean, and when memory is tight the system drops them and reads them from disk when used, without swapping out; but to compute fast they still have to be in memory, so whether placement should treat them as "taken", and whether to also report "how much of it is mapped", has not been settled with the placement side. Checks that look at how much the process takes with `footprint` will no longer see the weights.
  - A model file cannot be overwritten in place while it is mapped (it would crash); to swap files, stop the unit first, or write to another file name and rename. The vocabulary was already mapped, so this limit is not new.
  - How long placing a piece takes when cold (file not in the system's cache) was not measured; the clean pages of layers let go stay in the cache, and the system is not actively told to drop them.
  - 1.5B, 0.5B and 14B are not stored in blocks and were not touched this time; mapping them needs the separately written method (`image.py`).

**Checked on the pool's unit, and another piece found: computing the file content hash read the whole file into memory** (2026-12-07 13:37 to 14:30)

- Measured on the pool's Mac unit (the mini lending 11 GiB, 22 layers): after a round of jobs, the process itself takes 1,094 MB, plus about 10 GB of clean pages of the mapped file, consistent with measuring the core directly above. But after the front had measured and laid out and before the first job, the process itself took 2,210 MB, of which 1,875 MB was the allocator's large blocks.
- The cause was reproduced locally by following the front's steps (2,206 MB, likewise 1,875 MB of large blocks): it is not measuring layer time, nor trying to place the whole model (that step is refused before placing), but **the step where the engine answers "what does this model's file hold"**. To compute the hash, it read every array in the file into memory and went over it, including the 9.5 GiB large vocabulary; after letting go, the system's allocator still kept 1.8 GB. At the moment of reading it takes even more: on a 16 GB Mac lending 11 GiB, this step alone pushes the machine into swapping.
- Changed (`engines/whole/holds.py`): the hash is computed directly on the mapped arrays, the same bytes and the same result (`8273d159d573e496`), without reading into the process's own memory. After computing, the process itself takes 485 MB (was 2,206), and the time went from 25 seconds to 15. The "file content" line of `experiments/device_hashes.py` uses the same method now too.
- This step has not been remeasured on the pool's unit yet (waiting for deployment).

**Hashing changed to read as a file, not through the mapping** (2026-12-13 early evening; `ReadThrough` in `engines/whole/stored.py`, `holds.py`)

- **What was seen**: when the processor unit on the PC loaded Qwen4, the process's working set rose from 11.6 GiB to 31.7 GiB within 15 seconds, while the process's own (private) stayed at about 1.2 GiB throughout. The 20 GiB increase was the file pages read through the mapping while hashing: once mapped pages are read, they are counted against this process until the mapping is let go, the machine's available memory goes down by that much, and other work on the same machine is told to step aside. The 12-07 change (the previous part) solved "reading into the process's own memory", not this.
- **How**: hashing now reads from the file piece by piece (8 MiB per piece, one reused buffer), and the pages read are the system's file cache, not this process's. The bytes are the same as before, so the hash does not change. Two-dimensional arrays stored by column (whose byte order in the file differs from how they are read in) are read into memory and computed as before; Qwen4's file has no such arrays.
- **A piece fixed along the way**: finding where each array lies in the file (`where_they_lie`) also used to map the whole file to read the headers, touching one page for each of 167,000 arrays (a page is 16 KiB on macOS), so the process took about 2 GiB more until it was done. It now opens a separate reader that reads from the file; time went from 2.6 seconds to 2.8.
- **Measured** (mini, Qwen4's 3-bit file of 28.3 GiB, the file in the system cache; the machine was still downloading another model at the time, so the times are only approximate):

  | | Through the mapping (before) | Reading as a file |
  |---|---|---|
  | Hash | `8273d159d573e496` | `8273d159d573e496` |
  | Time | 15.3 to 15.5 seconds | 14.8 seconds (35.9 seconds with the file not in the cache) |
  | Most the process took (resident) | 27.6 GiB | 0.32 GiB (2.0 to 2.1 GiB with only the hashing changed, before finding positions was changed) |

- **Not done**: the processor core's own mapping (of placed layers) is unchanged; placed layers should be in memory anyway; after a layer is let go its pages stay until the system reclaims them itself, and the system is not actively told to drop them. Not measured on Windows (waiting for deployment to the PC).

## Weights stored in blocks: one more kind, 3-bit (2026-12-07)

- **Why**: the first version is to switch to a source file smaller than 4-bit (unpublished measurement notes), whose experts are GGUF's Q3_K: 256 weights in 16 runs, 3 bits per weight (-4 to 3), a block's small numbers taking 96 bytes (32 bytes of top bits, then 64 bytes of the low two bits). For measuring quality it was first put into the 6-bit kind (each weight taking twice the bits), and this kind was done only after the quality passed.
- **What was done**: one more kind of block (number 4). Like the 6-bit kind it is "16 runs of 16 each", so the summing path is fully shared, and the only new thing is "how to unpack a block":
  - Three in the processor core (plain C, Arm 16 bytes at a time, x86 32 at a time), and `runs_sixteens` accepts one more kind; the matrix unit path already unpacks by kind and needs no change.
  - The card's core: one more in the hand-written `runs_ended` (of a block's 32 threads, two share one "low two bits" word, taking two runs each), and one more in the step-by-step path (`_unpacked`).
  - The reader hands Q3_K over as it is in the file (no copying, no widening); the whole-number spec already expands it by the kind's description and needs no change.
- **Verification**: the tests that already run for "every kind of block" automatically run this kind too (unpacking against the spec, multiplying out whole rows, the sum with every number at its limit, each position on the card against its own matrix), plus a small mixture of experts model (the experts' down stored as Q3_K) exported from the source file and checked against the spec on both cores. On the mini the processor and the card stand-ins all pass; on the PC the x86 one and the real card's kernels passed 268 (07:10 to 07:18).
- **Not there yet**: Q4_0 (4 bits minus 8, runs of 32) has no kind of its own and is read into the 8-bit kind; in the main model only the large vocabulary is Q4_0, and the large vocabulary does not take this path (it has its own storage, `N.table.even`). Q5_0 (5 bits minus 16, runs of 32) is treated the same way: its matrices are read into the 8-bit kind, and a large vocabulary kept so has its own storage, `N.table.five`. The phone's core does not recognize weights stored in blocks, and this kind is no different.

## Graphics card: a few positions also get passes of their own size (2026-12-08)

- **Why**: the card's core used to record passes of only three sizes, 1, 64 and 256, and 2 to 64 positions were always padded to 64. And the cost of a pass depends on the size it was recorded at, not on how many positions are really read: for 3-bit Qwen4 layers 21 to 39, one position takes 14.8 milliseconds, and two positions (padded to 64) take 105 milliseconds. Guessing a few tokens ahead and checking the tokens a small model guessed are both two or three positions at a time, so on the card they did not pay off (`absorb.md` (not published), "Measured alone on the card and on x86").
- **What was done**: four more sizes, 2, 4, 8 and 16, and a given number of positions uses the first size that fits.
  - **When to record**: recording a pass takes around half a second, about the same for any model; but how much it saves each time after recording varies a lot (Qwen4 saves about 88 milliseconds each time, 1.5B only a few milliseconds, because its big passes were never much more expensive than one position). So it does not look at how many times it was used, but at time: it records only when the extra time spent over one position by the times that had no pass of their own and had to pad to a big pass adds up to more than recording a pass takes. This way the worst case costs about twice "knowing in advance whether to record", and a few positions that come only once cost nothing extra at all. The clock is handed to the card's core when it is created (`clock` of `Card`).
  - **Who steps aside first**: at most 16 recorded passes are kept. A small pass can always be replaced by a big pass, while passes of 1, 64 and 256 positions cannot, so when slots or memory run short, small passes go first; a new small pass squeezes out other kinds of pass only when fewer than 4 small passes exist, and otherwise squeezes out the least recently used small pass.
- **The tokens written are unchanged**: on the card, Qwen4 (19 layers plus output), every size and every position's scores, old and new the same; 1.5B (all 28 layers) was compared on the previous version (differing only in "when to record, who steps aside first", with how a pass is computed untouched), and is the same too.

Measurement (the PC's RTX 4070 Ti, 2026-12-08 00:04 to 00:12, resident unit paused, the card's utilization 0% before and after measuring; 3-bit Qwen4, layers 21 to 39 plus output, only the last position's scores wanted):

| Positions per pass | 1 | 2 | 4 | 8 | 16 | 17 | 64 |
|---|---|---|---|---|---|---|---|
| Padded to 64, milliseconds | 14.8 | 105.0 | 107.3 | 111.5 | 121.3 | 122.3 | 171.9 |
| Pass of its own size, milliseconds | 14.7 | 17.0 | 21.9 | 31.6 | 51.9 | 122.2 | 173.9 |
| Pass of its own size as a multiple of one position | 1 | 1.15 | 1.49 | 2.14 | 3.52 | 8.28 | 11.79 |

(The 2-position cell is from the "in turn" job below, the median of 98; the other cells are the medians of 6 rounds measuring all lengths in turn. 17 and up have no size of their own and are still padded to 64 or 256.)

- Each additional position is about 2.5 milliseconds, 0.17 times one position, about the same as the x86 processor's 0.17 to 0.22 times.
- **Run with the actual rules**: after one job reads 57 positions, it reads 1, 2, 1, 3 positions in turn, 420 times in all (reading up to position 789, like writing while guessing ahead). Before 30.0 seconds, now 20.1 seconds, with the same scores written every time. Split by how far it has read (seconds, before → now): 64 to 128 is 3.1 → 3.6, 128 to 256 is 5.5 → 4.3, 256 to 512 is 9.8 → 5.5, 512 to 789 is 10.7 → 6.0. The first stretch is too short for recording to pay back in time; this is the worst case mentioned above.
- **Half the time now goes to recording passes**: of 20.1 seconds, 9.4 are recording (17 times; before, 5.2 seconds, 9 times), because every time the looking-back length doubles, every size has to be recorded again. Without recording it is 10.7 seconds against 24.8. This is the next thing to save.
- **Small models did not get slower**: on 1.5B five kinds of job in turn, two rounds each (`experiments/card_passes_kept.py` (not published)), each kind's time differs from before by at most 1 second (recorded only to whole seconds: 15, 8, 17, 28, 4 seconds; of ten, once 1 second more and once 1 second less), recordings went from 37 to 41. A fixed rule tried first (record on the 6th time) recorded 71 times here, and the "read 5 positions each time" job went from 4 seconds to 8, so it was not used.
- **Where the time for each extra position goes** (the same run; computed step by step, timing each step after waiting for the card to finish, so the absolute values are on the high side; look only at which steps grow with the number of positions): 64 positions take 161 milliseconds more than 1, of which the weights' products 92 milliseconds (57%), the matrix-keeping step 53 milliseconds (33%), and the rest together a tenth. At 16 positions it is 41% and 20%. So changing the products to "read a row of weights once, compute several positions" can touch at most 40% to 60%, and that is an upper bound; each position's own multiply-adds cannot be saved. The library's products (weights unpacked once for all positions) are 5 to 20 times slower than the current kernels, not a way out.
- **Not there yet**: jobs sharing a pass are still at least 4 per pass, and 2 jobs have no size of their own. The front's table for estimating the cost of guessing (`Costs` in `engines/guessing.py`) cannot tell which times were padded to a big pass, and takes those times as the cost of that length; to be handled together when guessing is connected to layers that keep a matrix. The "in turn" job ran the old version first and then the new one in the same process; a freshly started process takes longer to record the first time, so the threshold is a little higher (it only records a bit later); not measured separately. The processor core was not touched.

## Processor core: layers that keep a matrix can guess ahead too (2026-12-08)

- **Why**: models from Qwen3.5 on (3.5, 3.6, 3.8, Qwen4) have three things that keep only "how they are now", instead of one entry per position like ordinary layers: the layers that keep a matrix (each head's matrix, its weight and its coarseness, plus the last few positions the short convolution reads), the last few tokens the vocabulary step keeps, and the running sums of the position-picking layers for a group not yet full. When a guess is wrong, there is no way to roll back only the wrongly guessed positions, so these models used not to guess at all (the section "guessing from the text" above helped only on Qwen2.5).
- **What was done**: before reading a pass, it can first say "after the last N positions it may have to roll back" (N at most 64). Before the core computes the first of these N positions, it copies the three things above as they are at that moment into the job's own buffer, and records the rows each of these N positions brings in. Later, to roll back to any one of these positions, it first restores that copy, then redoes the positions to be kept from the recorded rows (only the matrix-keeping step, without rereading weights). Before the job reads its next pass it can roll back and forth: roll back and then forward again, roll back all and then change its mind. Passes that did not say so in advance, and passes shared with other jobs, can still only roll back whole or not at all.
  - The first version copied at the start of a pass; then all guesses wrong cost 3.07 milliseconds, a quarter of a pass; changed to copy only when the first position that may roll back is reached, all guesses wrong need no position redone, down to 0.70 milliseconds.
- **Engine**: when a job writes on its own and a pass wants the scores of several positions, it says in advance that it may roll back; the number guessed at once does not exceed how many the core can roll back. Nothing changes from outside: before others ask how far it has read, export it, rewind it or hand it over, the engine still first rolls back the extra positions read, so a job taken over from elsewhere does not carry "how many it can roll back".
- **The tokens written are unchanged; how it was checked**:
  - After rolling back, every array the job remembers, and what its next pass reads out, are the same as for a job that never read those positions (each of the three kinds of state tested separately, also with the layers cut into front and back slices each done on its own, rolling back then forward, rolling back all then changing its mind, exactly 64, and nothing kept when over 64). It can still roll back after layers are let go.
  - The core was deliberately broken in 22 places (redoing one position too few, not restoring one kind of state, copying at the start of a pass rather than at the boundary, missing a head when splitting among threads, not carrying the kept rows over when enlarging the rows' space, etc.), and some test failed for every one. Of these, "not restoring the matrix's coarseness" was not caught by any test at first: in the small test model the matrix never gets large enough to become coarser. So another test was added that enlarges the matrix by hand so it becomes coarser between the positions that may roll back.
  - On the real 3-bit Qwen4 file, layers 0 to 20: reading 20 positions, then 9 more (8 of them able to roll back), rolling back 6, is the same as a job that read only 23, in what it remembers and in what the next pass reads out.
  - The whole Qwen4, with guessing on and off, wrote nine answers each (table below), and every answer's tokens are the same.
- **Looked at by three makers' models** (GPT, Gemini, Grok, each unable to see the others' answers): none of the three found an indexing error in the redo part. The two points they raised in common were checked against the code, really hold, and have been fixed: restoring must not request memory halfway (if it does not get it, the job stops halfway), and the number the engine guesses must be limited by how many can be rolled back (it used to look only at the job's remaining room, so guessing more than 64 and being wrong could not roll back).

**What rolling back costs** (Mac mini, 3-bit Qwen4 layers 0 to 20: 16 layers that keep a matrix, 5 looking-back layers; 10 threads; 2026-12-08 small hours; the script is an unpublished experiment script)

| | First version: done by one thread | After: split among threads head by head |
|---|---|---|
| When measured | Three times, load 26 to 34 | 02:52, load 5 to 6 |
| A pass of one position, milliseconds | 11.8 to 20.2 | 13.2 |
| All guesses wrong, rolling back all, milliseconds | 0.70 (3.5% to 6% of a pass) | 0.31 (2.3% of a pass) |
| Each extra correctly guessed position kept when rolling back, milliseconds | about 2.5 | about 0.23 |
| Extra cost of the pass that says in advance it may roll back | Not measurable (40 each in turn, the fastest differing by −1.8% and +1.9%) | Not measurable (−0.4% and +1.3%) |

(The last row is the two methods measured 40 times each in turn, taking the fastest. In the same measurement, the medians of all lengths measured in a fixed order gave +9.6% and +5.5% for passes of 2 and 3 positions, and within ±2% for 5 and up; with a fixed order the effect of going first or second is mixed in, so the in-turn measurement is taken as the reference. In principle the extra is just copying that matrix, about 0.3 milliseconds, around 2% of a pass.)

- In the first version restoring and redoing were on one thread: 8 correct guesses meant redoing 8 positions, about 20 milliseconds, the same as paying for another pass. Each head's matrix is independent of the others, so it was changed to split among threads head by head, the same as when reading the pass, each restoring and then redoing on its own; 8 correct guesses now take about 2 milliseconds, 16 about 4. Redoing still computes the query products it does not need; not trimmed further.
- The job's memory went from 53.5 MiB to 96.9 MiB. The extra 32 MiB is that copy of the matrix, and the rest is the rows each position brings in: about 0.67 MiB per position, with room kept for as many positions as needed (at most 16 needed in this measurement), doubled when short, up to 64. At first room for 64 was always kept, which came to 128.1 MiB, the rows larger than the matrix itself, so it was changed. It is allocated the first time such a pass is read and kept from then on.

**The whole Qwen4, with guessing on and off** (Mac mini, processor core, all 40 layers; 2026-12-08 02:53 to 02:56, load 4.3 to 9.0; `guess_in_engine.py` (an unpublished experiment script), each answer run twice with each method in turn, taking the faster; prompts in Qwen4's chat format, no thinking, at most 200 tokens written. This machine does not have Qwen4's tokenizer, so the prompt tokens were laid out in Qwen4's format with 3.6's tokenizer and then handed to the script; the two should give the same tokens on these texts, see `newer-models.md` (not published), "The chat encoding checked against the official code")

| Kind of answer | Tokens written | One token per pass, per second | Guessing, per second | Ratio | When redoing was still on one thread (02:10) |
|---|---|---|---|---|---|
| Short Q&A (4 questions) | 527 | 37.6 | 37.9 | 1.01 | 1.01 |
| Summary | 155 | 35.8 | 36.1 | 1.01 | 1.03 |
| Picking out sentences | 87 | 36.5 | 63.6 | 1.74 | 1.61 |
| Changing a program | 168 | 36.7 | 49.5 | 1.35 | 1.30 |
| Fixing typos | 66 | 37.3 | 49.2 | 1.32 | 1.31 |
| Translation | 104 | 38.0 | 37.6 | 0.99 | 0.99 |
| Total | | | | 1.10 | 1.09 |

- Both times, every answer's tokens were the same as without guessing.
- The guessing side wrote 1.23 tokens per pass on average, with 417 of 657 guesses right (the previous time 1.22 tokens, 406 of 618; whether to guess is decided by measured time, so the number of guesses differs between the two).
- As with Qwen2.5, the benefit shows only in answers that copy the prompt; ordinary Q&A and translation are flat. The nine questions were written by me, and thinking was turned off; with thinking on, the first large part is the model's own reasoning, and less can be guessed from the text; not measured.
- Each time was a single round, each answer twice, on a machine that was not quiet; read the ratios for direction, not as precise numbers. How much of the difference between the two times (1.61 and 1.74) comes from redoing getting faster and how much from measurement noise cannot be told apart.

**Not there yet**

- **The graphics card's core**: the method is written and checked in simulation on the processor, but has not run on a real card, so Qwen4 on the card still does not guess. See the next section.
- **Two machines joined into one line**: lines made only of processor units now guess. Every station on a line receives the same "this pass asks for the last few positions, the next pass rolls back so many", so each slice of the processor core already keeps its own positions able to roll back (test: a model with layers that keep a matrix cut into two slices, each in its own engine, a pass asking for the last four positions and the next rolling back three; both slices' state is the same as never having read them). What blocked it was the front: it looked at "can the job roll back any number at any time", which layers that keep a matrix never can. After the engine gained a way to report "how many a pass can roll back" (`given_back`: any number, a given number, or zero), the front was changed the same day to take the minimum over every machine on the line, not guessing when the minimum is zero, and otherwise guessing no more per pass than that (tests on the front side: the same model cut across two processor engines joined into a line, with guesses all right, wrong at the first, wrong at the third, all writing the same tokens as writing one by one). Lines with a graphics card (Qwen4 in production) still wait for the card's core to be turned on. This used to say "later units have to roll back to before this pass began, and can only roll back whole", which was written without reading the coordination side's code, and was wrong.
- Scoring passes reading 2 to 65 positions at once also say in advance that they may roll back, so the job always carries an extra copy of the matrix. Placement's "how much each job takes per layer" is computed from the exported state and does not include this copy; the engine now reports how much more at most a job takes for rolling back (`take_back_bytes`, equal to the extra when rolling back a full 64 positions, checked by a test), and the measuring side counts it in since.
- **This step has not been compiled or run on the x86 processor**: the tests and the numbers above are all on the Mac mini. The code uses nothing that machine lacks, but not run is not run.
- The model's own extra layer (MTP) was not connected then. It has been since (`guesses_itself`), but no model in the list comes with a file of such a layer yet.

## Graphics card core: layers that keep a matrix can roll back a few positions too (2026-12-08; not yet run on a real card, so it still reports "cannot roll back")

- **Why**: the previous section let the processor core's Qwen4 guess ahead, but the card's core still cannot; production Qwen4 has a slice on the card, so the whole line still does not guess.
- **The method differs from the processor core's**. The processor core copies the state when it reaches the first position that may roll back, and on rolling back only redoes the matrix-keeping step. To do that on the card would mean changing the card's kernel code, the layer that launches it, and the processor version used in tests, all at once, and also touching the recorded and replayed passes, none of which can be checked against a real card on the Mac mini. So the card first uses a method that does not touch the kernel code:
  - **Copy first**: once a pass has said "after the last N positions it may roll back", then before the pass containing those positions begins, the things that keep only how they are now are copied on the card (each layer that keeps a matrix: the matrix, its weight, its coarseness and the last few positions; plus the running sums of the position-picking layers for a group not yet full; the card's core does not compute the vocabulary step, so there is no third kind), and what that pass read in is kept (the tokens, or the rows handed over by the previous slice).
  - **Rolling back is only restoring**: to roll back to any of those positions, the copy is copied back. The positions to be kept have not yet been recomputed into the matrix at that point, and are recorded as "owed".
  - **What is owed goes into the next pass**: the next time the job reads, the owed positions are computed together, ahead of the new positions. On the card, a few more positions in a pass cost little (the table in "Graphics card: a few positions also get passes of their own size" above: about 2.5 milliseconds per extra position, while a one-position pass is 14.7 milliseconds), so a wrong guess does not need an extra pass. When together they exceed 16 positions (the largest small pass), the owed ones first run a pass of their own.
  - **Settled first when someone wants to look at its memory**: before exporting, handing over, or sharing a pass with another job, the owed positions first run a pass of their own. This pass has to read weights, so if those layers happen to have been let go, it says clearly which layers are missing, and the job itself does not change (the processor core does not read weights when redoing, so it has no such limit).
  - **Long passes are cut at the boundary**: when many positions are read at once and only the last few may roll back (asking for the last few positions right after reading a prompt), that pass ends before the positions that may roll back, and those few get another pass, so that rolling back does not mean rereading the whole prompt.
- **The rules seen from outside follow the processor core**: it can roll back only as far as the agreed N positions; before the job reads its next pass it can roll back and forth (roll back then forward again, roll back all then change its mind); N is at most 64, and over that nothing is kept; passes that did not say so in advance and shared passes can only roll back whole or not at all. The room for the copy is allocated the first time a pass asks for this, and counted in the memory the job takes.
- **How it was checked** (all on the Mac mini, with the card's kernel code compiled into a processor version; both step-by-step and recorded replay tested):
  - The sets of tests used for the processor core were used as they are on the card's core: after rolling back, every array the job remembers, what the next pass reads out, and what it remembers after reading the next pass, are the same as for a job that never read those positions. The whole model, only the front half and only the back half were each tested; both orders after rolling back, "look at the memory first, then read" and "read directly" (owed positions going into the next pass), were tested; the case of the matrix becoming coarser between the positions that may roll back was tested too.
  - Also compared byte by byte with the processor core: simulating a stretch of guessing (each pass one certain position plus three guessed, wrong guesses being really wrong tokens, a dozen or more wrong guesses in a row), without looking at memory along the way, what is remembered at the end is the same as the processor core reading the same text; each pass really runs the card's computation only once, with one extra pass only the time the owed positions exceed 16.
  - Position-picking models (layers that keep a matrix plus position-picking layers, and only position-picking layers) were tested the same way, including rolling back within a group and across groups.
  - The engine level: the card's core does not report that it can roll back for now, so the tests tell the engine directly "it can roll back", and then run the processor core's set: guesses all right, wrong at the first, wrong at the third, guessing from the text, all writing the same tokens as one token per pass, and the state exported after writing is byte for byte the same too. The halfway cases were also tested with the processor core's set: the listener no longer listening midway, someone exporting midway and importing into another job, forking after writing, someone rewinding midway (rolling back if it can, refusing if it cannot, and in both cases going on to write the same tokens), dropping the job midway, and writing until full when there is room only for a few positions.
  - The card's core was deliberately broken in 24 places (not restoring one kind of state, one owed position missing, positions folded in not removed from the output, long passes not cut, not settling before sharing a pass, not carrying the rolled-back positions when memory moves, etc.). 22 had a failing test the first time. 1 did not: missing the matrix's coarseness when copying. The cause is the same as with the processor core, with one more layer: on the card the copy is made before the pass begins, and in the test the matrix had not yet become coarser at that point, so missing it could not be seen; after changing the test to first read two positions so the matrix becomes coarser and then read the pass that may roll back, this one also had a failing test. The remaining 1 does not affect the result when changed (an extra condition checked when judging "the copy at hand is how it is now", which is in fact guaranteed by another condition); it is kept because written this way it can be seen to be right at a glance.
- **Three things changed along the way**:
  - When a pass shared by several jobs ran out of memory halfway, the card's core reset the jobs that have layers keeping a matrix to zero and said so (some layers' matrices may have changed and others not). But the engine, on receiving this, handled it like "this pass is too big" and had each job rerun a pass on its own, so the reset job read the next token as its first token, writing wrong tokens without anyone knowing. Now when the engine sees a job reset it does not rerun it, reports that it does not fit, and says how far it has read now. The test makes the shared pass pretend once, at the last step, that memory ran out: before the fix the two jobs each wrote a token, after it both are refused. This error was there before this work, and was seen while checking whether the next item could cause the same thing.
  - For a job with only position-picking layers and no layers that keep a matrix, running out of memory halfway through a pass used to be treated as "this pass was not read"; but the running sums of the earlier layers had already added these positions, and rereading would add them again. Now, as with jobs that keep a matrix, it is reset to zero and said clearly. This was seen by reading the code, and has not been reproduced with real memory running out.
  - When a job's memory grows and moves, it used to move only up to the positions read; now it also moves the positions "rolled back but still able to be taken back".

**Not there yet**

- **Not run on a real card**, so the card's core still reports "a pass can roll back 0", and neither the engine nor the front will ask this of it. These tests have to be run and measured on the PC's card first before turning it on; the number it reports also has to be decided then (with small passes of at most 16 positions, reporting 64 makes no sense).
- **A wrong guess costs more on the card than on the processor**; this is inferred from the table above, not measured: on the processor core, all guesses wrong costs only 2% of a pass more; on the card, because the copy is made before the certain position, all guesses wrong still means rereading that one position, one more position in the next pass. Pass sizes go up in steps of 2, 4, 8, 16, so the extra position sometimes costs nothing (3 becomes 4) and sometimes pushes the next pass up a step (4 becomes 5, 21.9 becomes 31.6 milliseconds). With wrong guesses in a row, owed positions keep piling up until 16 before being settled. If this measures as not paying off, the next step is to copy only when reaching the boundary inside the card's kernel code (what the three makers' models originally suggested), so that all guesses wrong needs no rereading.
- The front's table for estimating the cost of guessing (`Costs`) records time by pass length; passes on the card are padded to stepped sizes and may now also take in owed positions, so the times for the same length will be more scattered. To be handled together before turning it on.
- The model's own extra layer (MTP) was not connected then. It has been since (`guesses_itself`), but no model in the list comes with a file of such a layer yet.

## Shift amounts derived only once, and both cores read them from there (2026-12-02)

`engines/whole/shifts.py` derives every shift amount once from the model file's scales (for each layer, the amount each of the seven products adds to the row scale, the two shifts of the two normalizations, looking back's scores and mixing, curves, residuals, and at model level the vocabulary, the final normalization and the scores). Both cores now read it: the graphics card core no longer has its own scale table and those two constants, and looking back's shift amounts went from three places to one; the processor core's loading code at the time had only the mixture of experts' own few still computed in place (moved in too on 2026-12-04, see "Graphics card: mixture of experts"). Numbers unchanged (the whole card test suite on the graphics card and the whole-number engine level on the processor pass), and there is no reason for speed to change; not measured. Besides "the core hands it down as it is", the tests also use artificial scales that no model has to check against what the spec says: in real models two scales are often exactly equal (for example the mixing shift is 16 in almost every layer), so taking the wrong scale would not show.

## Several jobs sharing a pass: how long the leader waits (2026-12-13)

When several jobs being written at the same time share a pass, who is in the same pass is decided on the engine side (`engines/gathering.py`): each job's reader takes a token and comes back for the next one, the first to come asking leads, waits for the jobs of the previous pass to all come asking again, and then computes those that have arrived together. The question is how long "wait" should be. The whole-number engine used to wait at most 50 milliseconds; the MLX engine had its own separate copy of the same logic, waiting at most 2 milliseconds. When the front does not add `--seats`, passes are shared anyway, so both engines' production setups go through this part. This 50 milliseconds has nothing to do with the seat budget's "50 milliseconds per token", but when the two add up, one token can go from 50 milliseconds to 100.

**How it was measured** (`experiments/shared_pass_waits.py` (not published); this Mac mini, processor core, 6 and 8 threads; 2026-12-13 14:17 to 14:43, the machine also having two processes each taking one core, load 2 to 5; "with load" means opening another 8 idle-spinning processes alongside, load 9 to 19): several jobs write at the same time, each going through a device on a local address, taking tokens the way the front does, and the device goes back for the next one each time it sends out a token. For each pass, it records how many jobs were served, how long the leader waited, and whether it gave up waiting; for each job, the interval from getting a token to asking again. In addition, one job's reader is made to take extra time on every token, as when a connection cannot send. Every way of waiting wrote the same tokens.

**When all readers are normal, every way of waiting is the same.** The previous pass's jobs all come back within a millisecond or two, and the wait is never used up. The interval before asking again is proportional to the number of jobs (each thread waking in turn), and has nothing to do with how long a pass takes:

| Jobs | Median interval | Maximum | With load: median | With load: maximum |
|---|---|---|---|---|
| 4 (1.5B, a pass 9 milliseconds) | 0.23 milliseconds | 0.4 | 0.3 | 0.6 to 1.6 |
| 4 (Qwen4, a pass 48 milliseconds) | 0.21 milliseconds | 0.4 | 0.4 | 0.8 to 4 |
| 8 | 0.40 milliseconds | 0.75 | Not measured | Not measured |
| 16 | 0.73 milliseconds | 1.3 | 1.5 | 2.5 to 10 |
| 32 | 1.42 milliseconds | 2.9 | 3.2 | 8 to 13 |

**When one reader is slow, waiting 50 milliseconds drags every job down to its speed.** 4 jobs, one of which has a slow reader; the total tokens per second written by the other three (around 310 with nobody slow, around 60 for Qwen4):

| Model | How much slower the reader is | Wait at most 50 milliseconds | Wait at most 2 milliseconds | Wait at most "previous pass's time × absent ÷ arrived" |
|---|---|---|---|---|
| 1.5B | 6 milliseconds | 196 | 278 to 280 | 265 to 268 |
| 1.5B | 18 milliseconds | 108 to 115 | 298 to 308 | 283 to 287 |
| 1.5B | 34 milliseconds | 63 to 69 | 307 to 328 | 305 to 314 |
| 1.5B | 90 milliseconds | 142 to 153 | 354 to 379 | 356 to 369 |
| Qwen4 | 5 milliseconds | 51 | 59 to 60 | Not measured |
| Qwen4 | 17.5 milliseconds | 45 to 46 | 62 to 63 | 47 to 48 |
| Qwen4 | 45 milliseconds | 33.5 | 67 to 69 | 54 to 55 |
| Qwen4 | 80 milliseconds | 41 | 68 to 72 | 61 to 63 |

- **Who pays.** Waiting means every job is slowed along with the slow one; not waiting means the slow one misses this pass and has to wait until the pass being computed ends before its turn (it ends up getting one token every two passes). Counting only the time while the other jobs are still writing (not the stretch where the slow job writes alone at the end), tokens per second per job:

| Model (one pass) | How much slower the reader is | Wait 50 milliseconds: each on-time job, the slow one, all four together | Wait 2 milliseconds: each on-time job, the slow one, all four together |
|---|---|---|---|
| 1.5B (9 milliseconds) | 6 milliseconds | 65, 64, 261 | 93, 47, 326 |
| 1.5B | 18 milliseconds | 37, 36, 147 | 101, 33, 336 |
| 1.5B | 34 milliseconds | 22, 22, 88 | 106, 24, 341 |
| 1.5B | 90 milliseconds | 49, 10, 158 | 122, 10, 377 |
| Qwen4 (48 milliseconds) | 5 milliseconds | 17.1, 16.8, 68 | 19.8, 9.9, 69 |
| Qwen4 | 18 milliseconds | 15.2, 14.9, 60 | 20.9, 10.4, 73 |
| Qwen4 | 45 milliseconds | 11.2, 10.9, 44 | 22.5, 8.0, 76 |
| Qwen4 | 80 milliseconds | 13.8, 6.9, 48 | 23.4, 7.5, 78 |

  So not waiting is not good for everyone: when the reader is slower by less than a pass, the slow job itself loses 30% to 40% (at most down to half, because it gets a token only every two passes), while the on-time ones gain 50% to more than double. The total is the same either way when the reader is slower by only a tenth of a pass (Qwen4 slower by 5 milliseconds), and in the other cases not waiting gives 20% more to three times. Not waiting is chosen because one job's slow reader should not be paid for by other jobs; and the slow one is at most halved, while waiting slows every job with no floor.
- **The wait should not scale with a pass's time.** The third column is that method, and no row is better than a fixed 2 milliseconds: the time waited until giving up is wasted, and the longer it waits the more is wasted. The question left on 12-12 (should the 50 milliseconds follow a pass's time) has the answer no.

**But a fixed 2-millisecond wait breaks a pass apart once there are many jobs.** With many jobs, the last one back is already later than 2 milliseconds (the first table above). Total tokens per second with nobody slow, with load:

| Jobs | Wait at most 50 milliseconds | Wait at most 2 milliseconds | Wait at most 0.5 milliseconds | Start after 2 quiet milliseconds (changed to this) |
|---|---|---|---|---|
| 16 | 812 to 851 | 773 to 779 (24 to 28 of 64 passes gave up waiting) | Not measured (without load it already drops from 1,000 to 880) | 824 to 851 |
| 32 | 852 to 872 | 796 to 798 (55 to 59 passes) | Not measured | 846 to 863 (no pass gave up waiting) |

(When the 16-job row was measured the load rose to 16; in a round a little earlier at a load around 10, a fixed 2 milliseconds had only 1 to 7 passes give up waiting, 871 to 898 tokens per second, the same as waiting 50 milliseconds at 892 to 896. That is, a fixed 2 milliseconds at 16 jobs is right at the edge.)

**The method changed to: keep waiting as long as jobs keep coming to ask, and start only once no job has come to ask for more than 2 milliseconds.** Normal jobs come back one after another, less than a millisecond apart; a slow reader comes after a long gap. So what is looked at is "how long since the last job came to ask", not "how long it has waited in total". This does not break down as the number of jobs grows, and a slow reader makes everyone wait at most 2 to 3 milliseconds more. The same set of measurements (total tokens per second):

| Case | Wait at most 50 milliseconds | Start after 2 quiet milliseconds |
|---|---|---|
| 4 jobs, one reader 18 milliseconds slower, with load | 151 to 160 | 316 to 338 |
| 16 jobs, one reader 18 milliseconds slower | 494 to 513 | 894 to 918 |
| 32 jobs, one reader 18 milliseconds slower | 657 to 664 | 934 to 942 |
| 32 jobs, one reader 18 milliseconds slower, with load | 639 to 649 | 843 to 865 |
| 32 jobs, nobody slow, with load | 852 to 872 | 846 to 863 |

Quiet intervals of 2, 1 and 0.5 milliseconds were tried: 1 and 0.5 give a few percent more when a reader is slow and a few percent less at 16 jobs with load (0.5 milliseconds gives 726 to 787), so 2 was taken. After the change, another round was measured with the engine's actual code (not the copies of the waiting methods in the measuring script): 32 jobs with load 903 to 918 (waiting at most 50 milliseconds in the same round gave 923), with one slow reader 837 (670); Qwen4 with 4 jobs and nobody slow 72.6 (73.4), and with one reader 45 milliseconds slower the other three together 59 to 61 (33).

**Newly started jobs need not count among those "to wait for".** Every round had all jobs start at the same time (the worst case for this), and the result was always the first two passes being 1 job and then the rest, and all together after that: a new job misses at most one pass.

**The MLX engine now uses the same copy.** `engines/mlx.py` used to keep track itself of who had come to ask, who was writing and who was in the previous pass; now it hands this to `Gathering`. Where a pass runs is told to it by the engine: in the whole-number engine the leading job does it on its own thread, and in the MLX engine the whole pass (waiting included) is handed to the chunk's lane, as before. The first version had the leading job finish waiting before handing the computation to the lane, which measured two extra thread handoffs per pass, 2% to 3% slower on this small model, so it was changed back to doing the whole pass in the lane. Measured (0.5B 4-bit MLX file, through a device on a local address, each job 64 tokens, total tokens per second; before and after run in turn three times each, load 2 to 3):

| Case | Before (wait at most 2 milliseconds) | After |
|---|---|---|
| 8 jobs | 1,240 to 1,247 | 1,237 to 1,269 |
| 16 jobs | 1,514 to 1,665 | 1,612 to 1,658 |
| 8 jobs, one reader 18 milliseconds slower | 756 to 864 | 757 to 856 |
| 16 jobs, one reader 18 milliseconds slower | 1,188 to 1,222 | 1,129 to 1,203 |

That is, on this machine with up to 16 jobs, the MLX engine shows no difference before and after the change (the last row is 1% to 2% lower, the small extra wait of the new method when a reader is slow). It used to wait a fixed 2 milliseconds, which, by the whole-number engine's measurements, breaks a pass apart at 32 jobs on a busy machine; the MLX engine was not measured in that case (in these rounds with 16 jobs every pass was complete), so this point is inferred.

**Tests.** `tests/test_gathering.py` (new; this module had no tests of its own): a single job computes at once, the previous pass's jobs are waited for, jobs that have stopped writing are not waited for, a slow reader misses this pass and is not waited for again until it comes back, jobs coming back one after another at long intervals still all arrive (switching back to "how long in total" fails it), each job's own errors and the whole pass failing, a pass running where the engine says, and different chunks not waiting for each other. The cases that wait until time runs out use a 1-second wait, and with 24 idle-spinning processes alongside (load 37) they passed 20 runs in a row. MLX's `tests/test_mlx_batch.py` and `tests/test_mlx_slots.py` were run once before and once after the change, 24 passing each time (the merge gate does not run these two files; they have to be run by hand on a machine with MLX).

**Not measured.** Windows: there the timer's tick defaults to 15.6 milliseconds, so when the "2 quiet milliseconds" wait runs out it may actually be a dozen or so milliseconds (it only runs out when a reader is slow, and is still shorter than 50 milliseconds), and there are no numbers for how large the interval before asking again is on Windows. The card's core: everything measured is the processor core; the interval is a matter for the Python side and should not depend on the core, but it was not measured on the card. Over a real local network: a device sends a token without waiting for a reply, so the interval should be the same as on a local address; not measured.

## Processor core: a dense Gemma 4, step by step (2026-12-14)

- **Why**: Gemma 4's file of whole numbers is written in forms no earlier model used, and the core read none of them. A layer has its own number of heads and head width; some layers look only at their last few positions; a position's stream is kept to 32 bits, not 24; attention divides each head's query, key and value by the root of its squares; what each step makes is normalised before it is added to the stream; and the model bends its scores towards a limit before it gives them out.
- **Each core says what it computes.** A file says which forms it is in, and a core now declares which of them it computes (`shifts.Computed`). A file in a form the core does not declare is refused in words when it is opened, never read as if it were in the first form. The processor core declares all of the above; the graphics card's core declared none of them when this was written and refused such a file (it has since come to compute all of them: the six sections from "Graphics-card core: a model whose layers have sizes of their own" to "Graphics-card core: experts beside a dense step" below).
- **What was done, a form at a time**, each set against the spec on a small model before the next was started:
  - A layer's own sizes (heads, key and value heads, head width, how many columns are turned, which table of turnings) and its own window. What a job remembers is laid a layer after another, each as wide as it is; for a model whose layers are all of one size, nothing moves and what is handed to another device is the same bytes as before.
  - The stream to 32 bits, the original's small number under every root, gains with a scale to each column, a row divided by its root and multiplied by its gains with one rounding, and the feed-forward step's inner values on a grid of each position's own. Each of these was first put alone on a small model of the earlier family, then all together.
  - Gemma's attention and the way back to the stream. Both go through one division: a row over the root of its squares and the small number, times its gains, rounded once.
  - The scores' bending. The core goes on giving the scores its steps end in and the best token by them. The table goes with the model (also in a file laid out, `.img`), and whoever gives the scores out or draws a token bends them first. A penalty comes off a bent score and a weight goes by how far a bent score is under the best; of tokens whose bent scores are equal, the one that scored better before bending stands first, then the lower number. So with no temperature and no penalty the token chosen is the one the core already said.
- **How it was checked**:
  - A small Gemma 4 made by the library (six layers, two that look at their last 5 positions to one that looks at all, heads of two widths, values taken from the keys' sums in the layers that look at all): every whole number of every step is the spec's, read a token at a time and many in a call, several jobs in a pass, by every way of taking the sums, on one thread and several, handed to another device, cut in two at three places, loaded and mapped.
  - Where a small random model does not come: the same file with its numbers pushed (what a step makes past 24 bits in every layer and past 32 in two, a number that counts under every root), and the division alone against the spec on rows of every size.
  - Bending: rows made to be full of equals (where the table makes one number of two neighbours, past its end, under 0), and the small Gemma with its own table and with two that bend so hard that the best few tokens of most positions score the same, on the core and through the engine (a token at a time, positions with a set of allowed tokens, read again in one pass, written alone and sharing passes).
  - The code was broken on purpose in 60 places across the slices after the first two, one at a time; 59 made some test fail in the end. Nine of those did not at first, all of one kind: a number the small test model never reaches (the small numbers under a key's and a value's root, what a step makes past 24 bits, a largest product exactly on a power of two, columns whose scales differ). The pushed file, the test of the division alone and rows made by hand were added for those. The one never caught is the check that a file laid out says the same limit of the stream as the loader would: no two files differ in that alone, because whether its rows are wide is compared too and says the same.
- **The phone's device** bends scores by the same table, which it has in the file laid out for it, and answers as the Python device does for a small model with a table. It does not open a model whose layers have sizes of their own: it sizes what a job remembers by the first layer.
- **Refused, because there is nothing to set it against**: Gemma's attention without its way back to the stream, or either beside layers of another kind; a 32-bit stream with a mixture of experts (a dense step with experts beside it came later: the section after the next) or a table read by tokens; a layer for guessing at tokens to come on a model that bends its scores.
- **A file laid out** (`.img`) is version 14: the records changed. A device with an older one refuses it and loads the model from its numbers until it is laid out again.
- **Not done, not checked**: the graphics card's core (added since: the sections on the graphics-card core below); a real phone; speed. The real 31B is in the next section.

## Processor core: the real Gemma 4 31B (2026-12-14)

- **What was run**: `google/gemma-4-31B-it` (60 layers, 5,376 wide, 262,144 tokens, scores bent towards 30), written as whole numbers from its own files and read on the processor's core, on the mini (M4 Pro, 64 GiB; a job there is given about 29 GiB).
- **The file**: 29.97 GiB in 1,352 arrays, `whole numbers 19d448e889911d21; arithmetic 2`. Values are mixed in blocks of 64 and scaled a run of 1,024 columns at a time; the grids were chosen on a calibration text of 557 tokens; every layer keeps its attention scores to 10 bits. Written twice from the start, its numbers came out the same both times.
- **The core against the spec**: after a short text of 18 tokens, all 262,144 scores the core gives are the spec's. The best token is the original's too, and so are the five best, in the same order.
- **Against the original**, on the eight conversations (1,762 positions; the report is `results/measured/gemma-4-31b-it.json` (not published)):

  | | Positions | The same best token | Distributions apart (nats, mean) | Middle | Most |
  |---|---|---|---|---|---|
  | All positions | 1,762 | 1,707 (96.9%) | 0.0091 | 0.0004 | 0.728 |
  | The last answers | 1,358 | 1,337 (98.5%) | 0.0035 | 0.0002 | 0.297 |

  Where the best token of an answer differs, the original's best had led its second by 0.78 at most, and by under 0.35 everywhere but once.
- **Beside the simulation**: the same form simulated in floating point on the same texts (values on their grids, the weights left as they are) had given 98.9% and 0.0025 over all positions, 99.2% and 0.0011 over the answers (it counted 1,350 positions as answers, the report 1,358). The file is 0.0066 further over all positions. What the simulation leaves in floating point is the weights in 8 bits and the steps that only whole numbers have (roots, the table of exponentials, the curve's table); how much each of them costs was not taken apart. On Qwen2.5-14B the file had been 0.007 further than its simulation too (0.386 against 0.379), which at that distance says little.
- **How it fits a machine that gives a job 29 GiB**:
  - Writing: each array goes into the file when it is made and is read back from where it lies there; a matrix is made whole numbers some rows at a time (the token table alone is 11 GiB as the 64-bit numbers it is made of, and each step made another of them); the original lets go of its samples and weights before the arrays are read back. 41 minutes (05:43 to 06:24), 35 of them the original reading the calibration texts one after another; 26.1 GiB at most.
  - The first run was stopped at 35.8 GiB with its file written, and the file went with the run. Three things had stayed in memory that nothing needed any more (the matrices under 64 MiB, 6 GiB of them; the calibration samples; the original's weights). The run itself had said 20.5 GiB all along: the most it had resident, which leaves out what the system had compressed. It now says what the system counts as its own. Those three do not account for all of it: about 8 GiB of that run is not explained, and in the run that succeeded what the system counted rose from 9 GiB to between 19 and 22 while the file's digest was taken, when the arrays are only read from the file. Whether those are the file's own pages counted to the process was not found out, so a model of this size has 2 to 3 GiB to spare on this machine and no more.
  - Reading on the core: there is no room on the disk for a file laid out (`.img`) beside the file of numbers (31 GiB free), and held from its numbers the model is 30 GiB. So the engine held a third of the layers at a time, every text going through a part before the next was held, as the devices of a pool each hold a part. 13.9 GiB at most for the short text (50 seconds), 20.2 GiB for the eight texts (94 seconds; reading the 1,762 tokens took 33 of them on 8 threads, with the machine's load not looked at, so this is not a speed).
  - The original reading the eight texts in one pass over its weights: 6 minutes, 21.5 GiB at most.
- **Not done, not checked**: the model held whole in one process, or mapped from a file laid out; a token written at a time (on the real weights only reading in one pass was run; writing was checked on the small model); speed; the graphics card's core (added since and checked on a small model, not on these weights: the sections on the graphics-card core below); a phone. The model is not in the list of models and has not been given out.

## Processor core: a dense step with experts beside it (2026-12-14)

- **Why**: Gemma 4's model with experts (26B-A4B) does not put a mixture of experts in the place of a layer's feed-forward step, as the Qwen models with experts do. A layer keeps its dense step, and a router and experts stand beside it; each half is normalised on its own, the two are added, and the sum goes back to the stream the way every step of a Gemma 4 does. The spec computed this already; the core refused such a file.
- **What the core computes now**, in the order of the step:
  - The dense step, as a dense Gemma 4's, its last sums onto a grid of its own.
  - What the router reads: the stream itself over the root of its squares and a small number, through the router's own gains, kept to 26 bits. Every other reading is a 16-bit row, and every other product takes its values narrowed to 8 bits a run of columns; the router's 8-bit rows are summed against its reading as it is, exactly, in 64 bits. The spec says why (a stream has a few columns hundreds of times the rest, the router's gains do not bring them down, and narrowed with them the small columns, which are the ones a router weighs, would be gone).
  - The best few experts by those scores (of equals, the lower number), each weighted by a softmax over the chosen ones' own scores.
  - What the experts read: the stream again, through gains of their own, a 16-bit row. An expert has the experts' own curve and grids, its inner values on each position's own grid as the dense step's are; what an expert makes is cut off at a limit of its own, weighted, and added to the others'.
  - Each half over the root of its squares and a small number of its own, times gains of its own, rounded once; the two added; and the sum joined to the stream as a dense Gemma 4's step is.
- **How it is built**: a step of its own beside the dense one and the mixture's, taken by what the file says (its "feed"). It shares with the mixture what was there: experts handed out to threads by the positions that chose them, and one expert going over its positions. Its shifts are derived in `shifts.py`, where both cores read theirs. The graphics card's core does not declare the form and refuses such a file.
- **How it was checked**, all of it on a small model (six layers, eight experts, three to a position, a dense step of 48 inner values and experts of 12), because the real weights are not on this machine yet:
  - Every whole number of every step is the spec's: a token at a time and many in a call, several jobs in a pass, by every way of taking the sums, on one thread and several (experts handed out to threads or taken in turn), in both builds of the core. So too for the file written as a large model is (its values scaled a run at a time, and mixed in blocks before they are narrowed).
  - Where a small random model does not come: the same file with its numbers pushed. What the router reads reaches its 26 bits, more experts stand at the scores' limit than a position goes through (so their numbers choose), an expert's sums pass their limit, what each half makes passes 32 bits, and a number that counts stands under each of the four roots, each its own. In the file as written none of these happens; in the pushed one each happens at some places and not at most.
  - The router alone: its reading of rows no text brings (the largest a stream can hold, a row far under the small number, a few columns far larger than the rest), and its sums of the largest reading there can be, signed so that every product adds up.
  - A job handed to another device, and the model cut in two at three places.
  - The three sizes a pass's room goes by, in other orders. The small model's dense step is wider inside than the model and its experts narrower; three more small models have both under the width (the real 26B-A4B's order: 2,112 and 704 under 2,816), the experts' above the dense step's and the width, and both above the width. The tests of every step, of these sizes and of handing over were also run once with every piece of memory the core asks for ended at a guarded page (the system's Guard Malloc), where writing past a piece's end stops the program: none did. That run does not see arrays on a thread's stack.
  - The code was broken on purpose in 56 places, one at a time (31 in the C core, 12 in the loader, 13 in the shifts); every one made a test fail. The pushed file and the router alone were written before that round, for the kind of number the earlier slices' rounds had found a small model never reaches.
  - The tests of the earlier models that the change touches pass as before (655 on the core's steps, and those of files laid out, the phone's device, the engine and guessing ahead): their numbers did not move.
- **Refused, because there is nothing to set it against**: such a step in a file of any other forms than a Gemma 4's (rows on a grid of their own, inner values on a grid of the layer's, another weighting of the experts, an expert every position goes through, several streams); a file that says such a step without saying its experts or without the router's small number; a router kept in runs of small whole numbers. A mixture alone in a file of Gemma's forms is still refused.
- **A file laid out** (`.img`) is version 15: a layer's record has one more field. A model with experts is not laid out in a file yet, of either kind, so this one is loaded from its numbers; how much a piece takes was set against what it holds, on the small model.
- **Not done, not checked**: the real 26B-A4B (not written as whole numbers when this was written; it has been since: the section on the real 26B below); speed; the graphics card's core (added since: the section "Graphics-card core: experts beside a dense step" below); a phone.

## Processor core: layers that look at their last positions keep only those (2026-12-14)

- **Why**: Gemma 4 31B has 60 layers, and 50 of them look only at the last 1,024 positions. Until now a job kept every position it had read for every layer; the numbers were right, but the memory grew with the text: a job that can read 8,192 positions took 6.875 GiB.
- **What is kept now**: such a layer keeps as many rows as "the positions it looks at, less one, plus the positions a pass can be given back" (1,023 + 64 = 1,087 rows for the 31B), written round and round; a layer that looks at every position keeps every position as before. The table gives the bytes a job is given, by the sizes of the layers in the real 31B's file (no weights were loaded, and no text this long was read on the real model):

  | Most positions a job reads | Every position kept (before) | The last ones kept (now) | Only what is looked at (the least) |
  |---|---|---|---|
  | 2,048 | 1.719 GiB | 0.986 GiB | 0.938 GiB |
  | 8,192 | 6.875 GiB | 1.454 GiB | 1.406 GiB |
  | 32,768 | 27.500 GiB | 3.329 GiB | 3.281 GiB |

  Nearly all of what is left is the 10 layers that look at every position, which still grow with the text.
- **The numbers do not change**: "every position kept" is the definition, and this only puts them elsewhere. The row a position lies at is its own number modulo the number of rows; how a position is turned and which positions it looks at still go by the position's own number, and only "where to fetch it" goes by rows. The keys a position looks at are two runs of rows at most (to the last row, and from the first), and they are summed from the earliest position to the latest, as before.
- **A pass of many positions**: a pass of 64 positions or fewer writes its keys and values first and then looks, and what it writes over is what no position looks at any more. A longer pass that wrote first would write over what its own first positions still look at, so that layer's keys and values lie apart for the pass (the positions before the pass that its first position looks at, then the pass's own, a row a position), and its last ones are written into the ring after it has looked. One layer at a time uses that room, 24.0 MiB for the 31B reading 512 positions in a pass.
- **What cannot be seen is refused in words**: every layer keeps the number of the earliest position it still has. Before a pass reads anything, the C core asks whether, from where the job stands, the earliest position each layer would look at is still there; if not the whole pass is refused, and nothing is read or written. When a job is taken back, the job itself refuses first by the same rule, and says how far back it can go. The rule uses only what the job itself remembers, because a job is also taken back while the model's layers are out of memory.
- **So taking back has a limit**: such a job could be taken back any distance before. Now it is at most 64 positions from the furthest it has read, or all the way to the start; further gives `CannotTakeBack`, and the job stays as it was. When a device measures itself, "can be taken back any number of tokens" now goes by what the engine says, so such a model cannot; it says how many instead. The places where the front takes a job back, one by one:
  - Guessing ahead: the main line never guesses more in a pass than the device says a pass can be given back, and for such a model that is now 64 (it was any number). The small model that guesses for another must be taken back any number of tokens, so a Gemma 4 cannot be that model.
  - A copy of a kept job taken back to an earlier place (`fork` with `upto`): out of reach, the device refuses and leaves no new job, and the front reads the whole text instead.
  - When a job is stopped, a device that has read further takes back what the others have not read. While writing that is one token, or with guesses one and the guesses of the pass, which can be taken back unless a pass carried all 64 guesses. Stopped halfway through reading a prompt (512 positions a pass at most), the first part of a model cut in two may be more than 64 ahead; that cannot be taken back, and the front does not keep the job.
  - **Conversations of several turns**: a device says how many tokens a job at rest can be taken back, counted from the furthest it has read (64 here; any number where every position is kept; none where a layer keeps a matrix), and the front goes by the least its devices say. For such a model it keeps each job as it stood when its prompt was read as well as when it was answered, and starts a later turn from a kept one where the new prompt shares all of it but that many tokens. Two turns laid out with the model's own template show what that is for. With thinking asked for, the whole prompt is the beginning of the next one (all 23 tokens alike). Without thinking (the default), the prompt ends with 4 tokens, an empty stretch of thinking the template writes for the model, that the next prompt does not have (21 of 25 tokens alike); the prompt as it was read is taken back over them, and only what follows is read. Run through a queue on the engine with the small model: after a prompt of 154 tokens ending with four the next turn does not have, the next turn started from 150 tokens already read and wrote what a device that remembers nothing writes; after one ending with 66 such tokens it read everything. What remains of the cost: a job that kept every position could be taken back from its end to anywhere, and now a turn that parts from what is kept more than 64 tokens before its end (an earlier turn edited, an answer written back much changed) reads everything. And the number counts from the furthest read, which the front does not know where a job had been taken back before: the device then refuses, the turn reads everything, and that kept job is used only whole from then on.
- **Handing a job to another device**: such a layer hands over the last positions it still has, and the shape says how many. The receiving side needs at least what the next position looks at; one that receives fewer than its own rows can go back only as far as those that came still reach. What a device that keeps every position hands over is taken as it is (only the last rows of use are kept). Code that knows only "every position is there" refuses the shorter one by its shape (`docs/wire.md`, section 5).
- **What did not change**: the core's own job (the one set against the spec), jobs on the phone and the graphics card's core still keep every position; the card did not open a Gemma 4 then anyway (it does since: the sections below; it kept every position until 2026-12-16). The version of a laid-out file (`.img`) did not move.
- **How it was checked**, on small models (six layers, four of them looking at their last 5 positions; and one of three layers where one looks at 5 and one at 40):
  - The same number for number as a job that keeps every position: every score at every position, and the keys and values each layer still has. Rings of 5, 6, 7 and 11 rows; passes of one position, of the whole 300 at once, of one fewer than can be given back, as many, one more, two more, and long and short mixed; 1 and 3 threads; both builds of the core. The text goes round the ring 27 to 60 times. The positions where the window first cuts the text short are also set against the spec directly.
  - Several jobs sharing a pass, each with a ring of another size and standing elsewhere on it.
  - Taking back: exactly the most there is, one more (refused, and the job goes on as before), back, a little read, back again (counted from the furthest read), back to the start and read from there, taken back and remembered again, marked and gone back to; a draft rejected whole and in part just where it fills the ring.
  - Hand-over: to a job with as many rows, more, fewer, and every position, and the other way; refused when too few positions came or more than were read; a job that received fewer goes back only as far as they reach; a job copied; the model cut in two at three places, with one pass a position longer than can be given back.
  - With the job's own check passed by, the C core asked directly to read from where it cannot see: it refuses, and nothing is changed. The place one position off was tried too.
  - The code spoiled on purpose at 48 places, one at a time (24 in the C core, 19 in the loader, 4 in the engine, 1 in the measuring); every one makes the new tests fail.
  - The new core tests also ran once with an unreadable page after every block of memory (Guard Malloc): nothing reads or writes past its end.
  - The existing tests this touches (core, engine, hand-over, guessing ahead, phone, laid-out files, measuring, placing, front, queue; 27 files) all pass: 2,294 passed, 34 skipped. The front's and the queue's tests run on lines with no window, so of "the places where the front takes a job back" above only the conversation of several turns was run on the engine; the others were read from the code.
  - How far a job at rest goes back, from the engine to the front: the engine's answer for a chunk of such layers, of layers that keep a matrix and of neither; what a device measures and sends; what is written out and read back, and an entry without it read as none; the least over the devices that hold the model. A queue on a device that counts from the furthest read: a turn within reach, one past it (no copy is asked for), and one refused because the job had been taken back before. Spoiled on purpose at 28 places, one at a time; every one makes a test fail.
- **Older models**: on the real Qwen2.5-0.5B file, 1,500 positions read and then 200 one at a time, the hash of all the scores at the 200 positions is the same before and after. Speed, three runs each in turn (the machine was busy, load 3.3 to 4.7): a position takes 3.98 to 4.01 ms after and 3.96 to 4.00 ms before; the pass of 1,500 positions 0.995 to 1.114 s after and 1.030 to 1.142 s before. The difference is within this machine's noise at the time, and says nothing of faster or slower.
- **What others do**: llama.cpp likewise keeps only the positions in the window for such layers (`--swa-full` keeps them all), and reads the whole prompt again when taken back past what is kept.
- **Not done, not checked**:
  - A line that guesses ahead does not keep a job as its prompt was read (the same holds for models that keep a matrix); there a Gemma 4 turn without thinking still reads everything unless the answer before it was short. And no pool has yet held a real Gemma 4 conversation.
  - The real 31B has not read a text longer than its window. The eight conversations it was set against the original on are 292 positions at the longest, so on the real weights the window (however the memory lies) has never cut anything; on small models the window was set against the spec, and the spec against the library.
  - What a pass longer than 64 positions costs in laying apart and writing back was only counted in size (for the 31B each layer first copies 1,023 positions, 16.0 MiB, and writes the pass's positions back after reading), not timed on a real model.
  - What a job is weighed as when a model is placed was every layer growing with the text; a device now counts a layer that keeps its last positions as the most it comes to hold, and by the token only the layers that keep every position. By the real 31B's layer sizes that comes to 1.454 GiB for a job of 8,192 positions, where it was 6.875 GiB; on the small model what is weighed and what a job's memory takes on the engine are the same but for rounding. It says too much for a text shorter than the rows, never too little. Two things not checked: no device has measured the real 31B with this (the figure is counted from sizes), and the probe weighs the model by the mix of layers it holds (half the model unless told otherwise, which is the 31B's own mix), so a probe of another mix weighs the model wrongly, either way.
  - Making "how many positions can be given back" something to set (it is now the 64 shared with the other layers that keep only how things stand).

## Graphics-card core: a model whose layers have sizes of their own (2026-12-14)

Gemma 4's layers come in two sizes. The processor core already computes them, and the graphics-card core refused such a file as soon as it saw one. This section is the first thing the card core gained; the rest wasn't there yet, so a card still didn't open Gemma 4, and said so (the rest has been added since: the five sections after this one).

- **What was done.** The card core now computes a file whose layers have sizes of their own (the file's `layout`): each layer's own number of heads, head width, number of heads remembered, number of columns turned, and table of turnings.
  - A job's memory is still one piece on the card, with each layer's keys and values laid one after another in that layer's own size. For a model whose layers are all the same size the layout is what it was.
  - Within a pass, cutting into heads, turning and looking back are done a layer at a time by that layer's sizes; when several jobs share a pass, the seats side by side are each layer's own size too.
  - How much a job takes, and how much a position takes, are summed from each layer's own size, and are the same byte counts the processor core gives.
- **The card's own kernels aren't used for such a model yet.** The set that fuses a run of small steps into one kernel, and the set that reads and writes a job's memory directly, both know only "every layer the same size". So a model whose layers differ goes by the library's steps, with the same numbers, only slower; how much slower wasn't measured. A model whose layers are all the same size uses the kernels as before.
- **How it was checked.** The comparison is the same small model the processor core's section used: three layers, the middle one with 3 heads, head width 32, 1 head remembered, only 8 columns turned, and the second table of turnings.
  - Identical to the spec number for number: a text read in several lengths, several jobs each reading their own and then sharing a pass, and the model cut before and after the middle layer. The tests open the model once in each of the card core's nine settings (five on the Mac mini's processor, four more on the PC's card, an RTX 4070 Ti), 20 passing in all; but such a model uses no kernels, so several of those are the same path, and the paths that really differ are five: on the processor step by step, passes kept, and weights stored as bytes, and on the card recorded and played back, and step by step.
  - Hand-over: a job moved from the processor core to the card core, and from the card to the processor, goes on to write scores identical to the spec in both directions; taken back 3 tokens after the move and read again, it is still identical; and a layer's memory swapped for one of another layer's size is refused. A model cut in two, with each half on one kind of core, is identical too.
  - 12 places were broken on purpose (memory laid out by the whole model's size, cut by the whole model's size when brought in, seats side by side in the first layer's size, the first table of turnings for every layer, and so on), and the tests caught all of them.
  - The tests that were already there, on the Mac mini: all of `tests/test_integer_forward.py`, and 1,533 in eleven files about the engine, the card and Gemma, pass; at the last commit the card's cases of `tests/test_integer_forward.py` and `tests/test_whole_engine.py` were run again, 961 passing.
  - The same on the PC's card, for the models whose layers are all of one size (the path the pool serves by, with the card's own kernels): the recorded cases of `tests/test_integer_forward.py`, 54 passing; and of `tests/test_whole_engine.py`'s card cases, 1,090 passing and none failing, about three quarters of them, when the run was stopped. By then the pool's own unit had loaded a model and the card had 11.5 of its 12.3 GiB in use, and the run had stood at one test for ten minutes (what jobs remember leaving the card room for a pass, in the setting that runs the card's kernels on the processor). That the card's load was the reason was a guess, and a wrong one: the next section's run stood at the same test with the card idle. What ran: reading and writing, cuts, a job handed between every pair of the card's settings, a model cut between two devices, a job forked, jobs sharing passes, what is held in memory. What did not run there on this code: 23 of the file's test functions, among them the five that set each of the card's kernels against the separate steps, the choosing of positions, and the ones about how much a card can hold.
  - The first-layer's table is not the only one looked at when a file is opened: each layer's table of turnings must have a row for every position and a column for every pair of columns the layer turns, or the file is refused in words. Every real file on the Mac mini (eleven, of every family exported so far, the 31B Gemma 4 with its two tables among them) passes that check by its shapes.
- **Checked on the real card along the way: who comes first among equal scores.** On 1,152 rows with many equal scores (vocabularies of 1,000, 151,936 and 262,144, whole numbers and floating point), the library's "take the largest" returned the lowest-numbered one on every row, and "take the top few" on none. The card core already picks tokens by "one key made of the score and the number", not by the library's order; the score limit (which makes more ties) has to do the same.
- **Not done, not verified**:
  - When this was written the card computed none of Gemma 4's other forms, and said so when given one: layers that look at only their last positions, the stream's new forms, the new attention and values taken from the key's sum, head width 512 (above 257 was refused), the score limit, and experts beside a dense step. All have been added since: the five sections after this one.
  - Kernels for a model whose layers differ in size.
  - Speed. The real Gemma 4 hasn't been put on a card.

## Graphics-card core: the forms a stream is kept and read in (2026-12-14)

This is the second thing the card core gained for Gemma 4: the five forms a file can say its stream is kept and read in. Gemma 4 uses all five together, but each is the file's own to say, so each was first put alone on a small model of the earlier family, as it was for the processor core. When this was done a card still didn't open Gemma 4, and said so: its attention, its windows, its score limit and its experts beside a dense step weren't there yet (all added since: the sections after this one).

- **What was done.** The card core now computes a stream kept to 32 bits, the original's small number under every root, gains with a scale to each column, a row divided by its root and multiplied by its gains with one rounding, and the feed-forward step's inner values on a grid of each position's own.
  - The stream's limit is the file's wherever a stream is cut off: a token's row as it enters, every step added, and a stream handed in from another part of the model. The scores keep their own limit of 24 bits however wide the stream is.
  - Where a row is rounded once, its one shift is the row's own count of bits plus the column's scale, and no file is kept from saying any scale. The spec says what happens past 62 bits and when a doubled number would pass the limit; the card follows it step for step rather than leaving it to the library, whose shifts of 64 bits and more aren't defined.
  - Where each position has its own grid, a position's inner values are halved as often as its largest needs, and the last product's sums are shifted a position by its own amount. That holds within a pass several jobs share: each position is halved on its own, whoever's it is.
  - The two steps that can go more than one way (how a row goes to its gains, and where the inner values stand) are each one small interface with an implementation to a form, chosen once by the file's number when the model is opened, as the spec has them.
- **The kernels that fuse a run of small steps aren't used for such a model.** They know the first form of each step only, so a model in any other form goes by the library's steps, with the same numbers, only slower; how much slower wasn't measured. The kernels that read and write a job's memory where it lies are used as before, because attention doesn't depend on how the stream is kept; so layers that keep a matrix are computed in these forms too.
- **How it was checked.**
  - The small models and forms are the ones the processor core's tests use. Each form alone, and all five together, is identical to the spec number for number in each of the card core's settings: a text read in several lengths, several jobs each reading their own and then sharing passes, and the model cut in two.
  - Other models in these forms, identical too: one with a mixture of experts (three of the forms; a file that keeps such a model's stream to 32 bits is refused in the words the processor core has), one whose token table is kept in runs (all five), and ones whose layers have gated attention or keep a matrix (each form, and all five).
  - Each reading of the stream on its own, on rows no text brings: nothing, the limit either way, a single column, and every size up to the limit. The same again with column scales pushed far each way, so that one column's shift passes 62 bits and another's doubling passes the limit: the card core, the processor core and the spec give the same numbers.
  - Inner values: gates and ups chosen so that a position's largest product falls just under, on and just over every power of two from 2^15; and the last product's sums with given halvings, so that a position's shift is downward, nothing and upward.
  - Hand-over: a job moved from the processor core to the card core, and from the card to the processor, goes on to write scores identical to the spec. A model cut between the two hands its stream on past 24 bits where the file keeps 32, and gives what one core gives. A stream past the file's limit is refused.
  - Scores past their own limit (made so by moving the scale of the rows they are summed against) are cut off at 24 bits on both cores, as the spec has it, whether the stream is of 24 bits or 32.
  - 13 places were broken on purpose (no saturation where a row is doubled, shifts past 62 bits not cut, no small number under the root or another layer's, one scale for every column, the join or a token's row cut off at 24 bits, a wide row brought down or divided as a narrow one, a position's halvings not taken off or one too few, a stream one past its limit taken, scores cut off at the stream's limit), and the tests caught all of them.
  - On the Mac mini: `tests/test_readings_of_the_stream.py`, 182 passing; the card's cases of `tests/test_integer_forward.py` and `tests/test_whole_engine.py`, 961 passing, the same count as before the change; and eleven files about the card, layers for guessing and Gemma, 445 passing.
  - On the PC's card (an RTX 4070 Ti, idle at the time, 1.8 of its 12.3 GiB in use): the card's cases of the same file, 163 passing and none failing. 56 of them are on the card itself: recorded and played back, recorded with the steps apart, recorded without the kernels that read a job's memory where it lies, and step by step; the rest are the card core on the PC's processor. The cases not selected there open the card core on a processor only, so the card adds nothing to them.
  - The kernel path, on the same card. Models in the first form of every step still go by the kernels, and this change touched two things they use. As first written it broke that path twice: the feed-forward step handed its last product an argument the kernels' product didn't take, and the new choice of grid was kept under the name the core already used for the step's inner size, which the kernels' own checks read. Neither showed on the Mac mini, where no model is opened with kernels, nor in the PC run above, where every model is in a new form; a review before merging found the first, and the rerun on the card found the second (43 of 54 recorded cases failing). After both fixes: the recorded cases of `tests/test_integer_forward.py`, 54 passing; and of `tests/test_whole_engine.py`'s card cases, 1,090 passing and none failing when the run was stopped, at the same test as last time. That test (in its setting that runs the card's kernels on the PC's processor) takes 3.8 seconds on the Mac mini and was still computing after seven minutes on the PC, with the card idle; why it is that slow there wasn't known then. The 23 test functions after it hadn't run on a card on this code either. (Both were settled later: the next section says why that test is slow on the PC, and there the whole file's card cases ran.) A test that runs anywhere now holds every kernel step to the parameters of the library step it replaces.
- **Not done, not verified**:
  - A layer for guessing whose stream is in one of these forms is refused on a card. No exporter writes one, so the refusal itself has no test.
  - Kernels for these forms, and speed.
  - What Gemma 4 still needed on a card when this was written: layers that look at only their last positions, the new attention with values taken from the key's sum and head width 512, steps normalised before they are added to the stream, the score limit, and experts beside a dense step (all added since: the sections after this one).

## Graphics-card core: layers that look at their last positions only (2026-12-14)

This is the third thing the card core gained for Gemma 4: layers that look at only their last positions (the file's `layout` gives each layer's count, the position itself among them). When this was done a card still didn't open Gemma 4, and said so: its attention, its score limit and its experts beside a dense step weren't there yet (all added since: the sections after this one).

- **What was done.** The card core computes such a layer by not showing a position the places before the ones it looks at. Nothing else about the layer changes.
  - A job on a card keeps every position of such a layer, as it does of any other. The processor core keeps only the last ones (the section "Processor core: layers that look at their last positions keep only those" above); the card didn't yet when this was written. So on a card such a layer's memory grew with the text, a job read there could be taken back any number of tokens, and the card named no layer as keeping only its last positions when it was asked. (Done since, on 2026-12-16: a card keeps those positions and 256 more; see the section "Graphics card: what a pass of the Gemma 4 31B holds, and room said by the length of text".)
  - Which places are hidden is worked out inside the pass, from where each position stands, once for each count the model's layers have. A recorded pass therefore serves wherever the job stands, and a position that isn't real (what fills a pass of a fixed size) still looks at one place.
  - When several jobs share a pass, each job's position is hidden what lies before its own last positions, in each layer by that layer's count.
- **Hand-over with a core that keeps only the last positions.**
  - From a card to a processor: the job gives every position, and the processor keeps of them what it keeps.
  - From a processor to a card: the job comes with what the processor still had of such a layer, which is at least what the next position looks at (the engine checks that before anything is taken). The card's job puts those at their own places and notes the earliest place it has of each such layer. From then on it gives out only what it has; it is taken back no further than a position whose every layer still has the earliest place it looks at, and refuses past that in words (`CannotTakeBack` on the wire); a copy of it, and the job put back where a mark of it was taken, are held to the same; and taken back to nothing, or left at nothing by a pass that failed, it is a job that has every position again.
  - So "any number of tokens" is what a card says of a job it read itself, and a job brought from a processor can be refused past what came. The coordinator already reads that refusal as "read it whole" (it meets the same where a kept job had been taken back before), and `docs/wire.md` now says a moved job can meet it too.
- **The card's kernels aren't used for such a model.** Both sets take a position to look at every place up to its own; the set that reads a job's memory where it lies is told the last place a position looks at, never the first. So a model with any such layer goes by the library's steps, even where its layers are all of one size and every step is in its first form, which is the one case the kernels would otherwise have taken. A test opens exactly that model in every setting and holds it to the library's steps.
- **How it was checked.**
  - A model of three layers of their own sizes, one looking at every position, one at its last 5 and one at its last 40, is identical to the spec number for number in each of the card core's settings: a text of 70 tokens read in several lengths (so both counts are passed), several jobs each reading their own and then sharing passes, and the model cut before and after the middle layer.
  - A model of layers alike, each looking at its last 5: a text of 17 tokens read a position at a time, at once, and in passes that end just before, at and just after the place where a position first has one it isn't shown; and six jobs that have read 1, 3, 4, 5, 6 and 13 tokens sharing three passes. That the count matters was checked too: the same file saying "every position" gives the same scores up to the fifth position and other scores at every position after it.
  - Hand-over, a job at a time: a processor's job that kept the last 7 and the last 42 positions of the two layers, 60 tokens read, goes to a card's job, which goes on identical to the spec, gives out 22 and 57 positions of those layers once it has read 75, and goes on from there to processor jobs with fewer rows, more, or one for every position. It is refused at 56 tokens read (it goes back to 57), taken back to 57 and read on; a job made to stand as it is refused the same, and so is that job put back where a mark of it was taken after being taken back to nothing; taken back to nothing it reads 70 tokens and goes back 69. Fewer positions than the next one looks at, a layer that looks at every position short of one, and more positions than were read are each refused in words. The last 4 and the last 39 alone are enough to read on from.
  - Hand-over through the engine, both ways, with 100 tokens read: the processor hands over 68 of the 100 positions of the layer that looks at its last 5, the card all 100. On the card the moved job goes on identical to the spec, is copied, is refused 69 tokens back and taken 68 back, goes to a processor again, and after being taken back to nothing reads 90 tokens and goes back 80. A model cut between the two kinds of core gives what one core gives.
  - 20 places were broken on purpose (a position shown one place more or fewer, no hiding at all, every layer hidden by another layer's count, for one job and for jobs side by side, the kernels given a model of layers alike that looks at its last positions, what came put at the first places, the earliest place not noted, too few or too many positions taken, taken back one further or never refused, given out from the first place, a copy or a mark forgetting what it lacks, and so on), and the tests caught all of them. Three places where a pass that fails leaves a job at nothing clear what it lacks too; those are reached only by a model that has both such a layer and a layer that keeps a matrix, which no exporter writes, so only the one step they share is tested.
  - On the Mac mini: `tests/test_layers_of_their_own_sizes.py` and `tests/test_layers_that_keep_their_last_positions.py`, 70 passing; eleven files about the card, layers for guessing and Gemma, 455 passing; the card's cases of `tests/test_integer_forward.py` and `tests/test_whole_engine.py`, 961 passing, the same count as before the change.
  - On the PC's card (an RTX 4070 Ti; 2.4 to 2.9 of its 12.3 GiB in use when looked at): `tests/test_layers_of_their_own_sizes.py`, 47 passing. 12 of those are on the card itself, the three models each recorded and played back, recorded with the steps apart, recorded without the kernels that read a job's memory where it lies, and step by step; there the model of layers alike is held to the library's steps on a card that has both sets of kernels.
  - The kernel path on the same card, which this change must leave as it was: the recorded cases of `tests/test_integer_forward.py`, 54 passing; and every card case of `tests/test_whole_engine.py` but one, 1,439 passing and none failing, in 59 minutes. That is the first time the whole of that file's card cases has run on a card since the card core began to change for Gemma 4; the runs of the two sections above stopped at about three quarters.
  - The one case left out is the test both earlier runs stood at. Run by itself on the PC and asked where it was after 100 seconds, it was inside the stand-in that runs the card's kernels on a processor, reading the first prompts of the test. On Windows that stand-in gives every kernel thread a thread of the system (Windows has no contexts to switch between), which its own description calls much slower, and this test reads nine prompts of 100 tokens through it; the same case takes 3.8 seconds on the Mac mini. So the likeliest reading is that the test is slow there because of the stand-in and not stuck in the engine, but it was never seen to end on the PC, and how long one prompt takes through the stand-in there wasn't timed.
  - The marks and the places where a job is left at nothing were made to carry what a job lacks after those runs, and a mark is something every model's jobs take when a layer guesses ahead for them, the kernel path's too. So the runs were made again on that code: on the Mac mini the 961 card cases and the six files that take marks (164 passing); on the PC's card `tests/test_layers_of_their_own_sizes.py` (47 passing), the 54 recorded cases, the engine's card cases (1,439 passing, none failing, in 61 minutes) and the 20 cases of `tests/test_guessing_card.py` that are on the card itself. The rest of that file goes through the stand-in on the PC and wasn't run there: two of its cases took four minutes.
- **Not done, not verified**:
  - A card keeping only the last positions of such a layer (done since, on 2026-12-16). Until then, a long text took more of a card's memory than of a processor's, and how much a job takes was reckoned as growing with the text in every layer.
  - Kernels for such a model, and speed.
  - Such a layer of the new attention (normalised queries and keys): that kind of layer was the next thing to add when this was written, and has been added since (the next section).
  - What Gemma 4 still needed on a card when this was written: the new attention with values taken from the key's sum and head width 512, and steps normalised before they are added to the stream (both added since: the next section); the score limit, and experts beside a dense step (added after that: the two sections that follow it).

## Graphics-card core: heads brought to length one, and heads of 512 columns (2026-12-14)

This is the fourth thing the card core gained for Gemma 4: its kind of attention, and its way of adding what a step makes to the stream. When this was done a card still didn't open a real Gemma 4, and said so: the model bends its scores towards a limit before it gives them out, which a card didn't do yet (it does now: the section after this one), and the 26B also has experts beside a dense step (added since too: the section after that).

- **What was done.**
  - Each head's query, key and value is divided by the root of its squares and the layer's small number. A query and a key are then multiplied by their gains, a value by none, and each is rounded once onto its 16-bit grid. A layer that has no matrix for values takes the key's sum as the value, as it stood before the key was divided. These are the spec's steps and the processor core's, in 64-bit whole numbers, and nothing in them is summed in floating point.
  - What each of a layer's two steps makes is cut off at 32 bits and divided by the root of its squares and the layer's small number. Each column is multiplied by its own gain and rounded once onto the stream's grid by that column's own shift, and the result is added to the stream.
  - A layer of this kind that looks at its last positions only is not shown the earlier ones, the same way as in the section above.
- **A head of 512 columns.** A score is the sum, over a head's columns, of a query's number times a key's, 16 bits each. The card takes each number as two halves and makes four products in 32-bit floating point, which is exact below 2^24. Half a number is at most 255, so the largest of the four sums holds 258 columns (258 × 255 × 255 = 16,776,450) and not 259. Until now the card refused a wider head. In the real models the layers that look at everything have heads of 512 columns, so a head is now summed 258 columns at a time and the pieces are added in whole numbers. A head no wider is one piece, computed as before.
  - This lets a model of the earlier kinds of attention with wide heads through too. None is in the catalogue; a test holds one to the spec.
- **No kernels for such a model.** The card's kernels are told one size for every layer, sum a head's scores in one piece, and were written for the earlier kinds of attention. So a model of this kind, and any model with a head wider than 258 columns, goes by the library's steps, even where its layers are all of one size and look at everything. Tests open both such models on a card that has kernels and hold them to the library's steps. One of them is a model of this kind with its stream kept and read in the first form of each, so that nothing but its attention and its way back to the stream stands between it and the kernels; the card core is identical to the spec on that combination too.
- **A check the refusal used to stand in for.** A file whose `layout` gave a layer sizes its matrices aren't of was caught only because the test for it used a head of 512, which was refused for being wide. Now that a wide head is computed, the card core checks every layer's matrices against the sizes the file gives it when the model is opened, and refuses in words.
- **How it was checked.**
  - Three files of a small Gemma 4 (six layers, two that look at their last 5 positions to one that looks at everything, heads of two widths, values taken from the key's sum in the layers that look at everything), each without the table its scores are bent by: as it is written; with what each step makes pushed past 24 and 32 bits and a number of the rows' own size under every root; and with heads of 512 columns in the layers that look at everything. Each is identical to the spec in each of the card core's settings: a text of 70 tokens read in several lengths, several jobs each reading their own and then sharing passes, and the model cut after the first, third and fifth layer. Written as a large model is (values mixed in blocks, scaled a run at a time), three ways, the same.
  - Rows no text brings, against the spec: a row over its root rounded once, for rows of nothing, of every size up to 16, 24 and 32 bits and of a single column, with a number under the root far over the row, far under it and none, gains of either sign and none, a shift for each column, shifts past what 64 bits hold, cut off at 16 bits and at 32. More than ten thousand of the numbers compared are cut off, more than ten thousand come to nothing, and more than ten thousand lie between.
  - A head's scores against sums in 64-bit whole numbers, for heads of 1 to 1,024 columns, with rows at the ends of their 16 bits. A head of all −1 has every half as large as a half gets; one sum over 512 such columns in floating point is wrong, and the test says so.
  - Hand-over through the engine, both ways, on all three files: a job goes from a processor's core to a card's or back and goes on identical to the spec past what the layers that look at their last 5 look at; a job that has read 100 tokens comes from the processor with fewer than 100 positions of those layers and from the card with all of them, and goes on either way; and the model cut between the two kinds of core, in three places, gives what one core gives.
  - 33 places were broken on purpose (a head summed in one piece, a piece one column too wide, the pieces not added up, the number under the root not counted as part of the row or not doubled with it, a small row not doubled, a result rounded twice or onto a grid a bit off, a query, key or value given another's gain, grid or small number, a value taken from the divided key, what a step makes not cut off or cut off too early, the second step given the first's gains, shifts or small number, another layer's gains, either kind of model given to either set of kernels, a layer's matrices not checked, a file that bends its scores taken), and the tests caught all of them. Two of the 33 are guards of the kernels made of runs of small steps, which only a real card uses, and were broken and caught on the PC's card. One was missed at first, a last product whose columns aren't the heads', and a case was added for it. A piece one column too wide is caught only by the test of sums on rows made for it: the three whole models don't notice it, because their halves are nowhere near 255 in every column.
  - On the Mac mini: `tests/test_gemma4_on_a_cards_core.py`, 48 passing; thirteen files about the card, layers for guessing and Gemma, 521 passing; the card's cases of `tests/test_integer_forward.py` and `tests/test_whole_engine.py`, 961 passing, the same count as before the change.
  - On the PC's card (an RTX 4070 Ti; 2.0 of its 12.3 GiB in use and nothing else running on it when looked at): `tests/test_gemma4_on_a_cards_core.py`, 65 passing. On the card itself each of the three files is recorded and played back, recorded with the steps apart, recorded without the card's own kernels, and read step by step; the rows no text brings and the heads' sums are computed there too. The model with its stream in the first forms was added after that run; its cases and the wide heads' then ran there, 27 passing.
  - The kernel path on the same card, which this change must leave as it was: `tests/test_layers_of_their_own_sizes.py`, 47 passing; the recorded cases of `tests/test_integer_forward.py`, 54 passing; the 20 cases of `tests/test_guessing_card.py` that are on the card itself; and every card case of `tests/test_whole_engine.py` but the one that crawls through the stand-in on Windows (the section above), 1,439 passing and none failing, in 60 minutes.
- **Not done, not verified**:
  - Scores bent towards a limit, on a card: added next (the section after this one). Until then a real Gemma file was refused, and no real Gemma weights have been on a card.
  - Experts beside a dense step (the 26B): added since, two sections below.
  - What a pass of such a model takes of the card's memory. The card core's reckoning was set on models whose queries are as wide as the stream; in the 31B a layer's queries are three times as wide (16,384 numbers against 5,376). The reckoning is raised by what passes turn out to take, but the first passes of a real model haven't been made.
  - Kernels for such a model, and speed. Everything here goes by the library's steps.
  - A card still kept every position of a layer that looks at its last positions only (changed since, on 2026-12-16: it keeps those and 256 more).

## Graphics-card core: scores bent towards a limit before they are given out (2026-12-14)

This is the fifth thing the card core gained for Gemma 4, and with it a card's core computes all of a dense Gemma 4 (the 31B's kind). The 26B's kind wasn't opened there yet when this was done: it has experts beside a dense step, which the next section adds.

- **What the model does.** A Gemma 4 bends each score towards a limit before it gives it out (tanh of the score over 30, times 30). The file carries that as a table, for every whole number a score's size can be what it is bent to, and no engine computes a tanh (the section "Processor core: a dense Gemma 4, step by step" above).
- **What was done.**
  - A pass on a card still ends in the scores before bending, and the best token is the best of those, as on a processor. Whoever gives scores out bends them; the engine already did that for any core.
  - A token drawn on the card is drawn from the bent scores. The model's table lies on the card with what turns the stream into scores, and a row is bent there by reading the table at each score's size, in whole numbers. What was written already comes off the bent score.
  - Bending makes equals of scores that were not. The rule is the spec's: a token stands by its bent score, of equals by its score before bending, and of those equal too by the lower number. For a plain draw (a temperature and a seed) that changes nothing, since equals weigh alike. For the best after a penalty, the card takes of the equal bent scores the one that was best before bending.
  - For the best few, a bent score, the score before and a token's place don't go into one 64-bit number, which is how the card told the few apart until now. So for such a model the card finds the last of the few by bent score, takes every token that scores at least that (at most 4,096 of them), and hands those to the machine with both scores; the machine puts them in order and draws. A row with more equals than that goes to the machine whole, as a row asked for a share of the chance alone already did.
  - A layer for guessing at tokens to come is not opened for a model that bends its scores, on a card as on a processor: no such model has one.
- **How it was checked.**
  - Rows made for it, against the machine's chooser (which is set against the spec's own words on the same kind of rows): scores a step apart where the table makes equals of about one in three, scores past the table's end, the same under 0, and rows of anything; a plain draw, the best, the best few (under, at and over the row's length), a share, both, each with and without what was written taken off, mixed in one call the way jobs sharing a pass have them. The scores before bending decide more than twenty of the "best" cases and more than twenty of the "best few" cases; by tokens' numbers alone those come out otherwise. Rows with more equals at the last of the few than the card hands over, and more "best few" than it finds, go to the machine and give the same token.
  - The small Gemma 4 with its own table, and with tables bent towards 1 and towards a half (so that most positions' best scores are one number): each way a card's core can go, the scores are the spec's before bending, every way of choosing gives the spec's token for many positions in a call and for several jobs in a pass, and the model's pieces take the room worked out for them, the table among them.
  - A model of the first kind of attention with layers alike, which a card with kernels reads by them, with a table its scores pass several times over: the same.
  - Through the engine on a card's core: a token at a time with sets of allowed tokens at some positions, read again in one pass, written alone and sharing passes, several jobs each their own way; the scores given out are the bent ones.
  - The tests of the section above now read the files with their tables (they had it taken out while a card refused it), so hand-over between the two kinds of core and the model cut between them are checked with bent scores too.
  - 26 places were broken on purpose (a size past the table's end read one short of its last, a score under 0 bent to over 0, scores asked for more not bent or bent with the ones before forgotten, a plain draw or plain rows beside others not bent, the best's equals not stood by the scores before or the best taken by the scores before of every token, the best few told apart by tokens' numbers alone, the last of the few taken one too high, the near handed over with their bent scores as the ones before, with scores read at other places, not cut to the few, or put in order without the scores before or with the higher place first, a row handed to the machine without its scores before, a row of many equals not handed to the machine, the table's room not counted, the scores on the card taken as they lie, a job's or a shared pass's draw not told how the model bends, the table not read from the file, a layer for guessing of such a model opened, choosing reckoned as for scores given as they are, a core that says it does not bend), and the tests caught all of them.
  - On the Mac mini: `tests/test_scores_bent_on_a_cards_core.py`, 58 passing; fifteen files about the card, layers for guessing and Gemma, 602 passing; the card's cases of `tests/test_integer_forward.py` and `tests/test_whole_engine.py`, 961 passing, the same count as before the change, and their other cases 661.
  - On the PC's card (an RTX 4070 Ti that other programs were using at the same time: about 6 of its 12.3 GiB in use when looked at): `tests/test_scores_bent_on_a_cards_core.py`, 111 passing; `tests/test_gemma4_on_a_cards_core.py`, 74; the model whose layers have sizes of their own, 47; the recorded cases of `tests/test_integer_forward.py`, 54; the layer for guessing, 20; the card's cases of `tests/test_whole_engine.py`, 1,439. Two of the 111 failed the first time in a statement of the test's own, not of the engine: on a real card a model of the first kind is read by the card's kernels when it is recorded or read step by step too, and the test had said only one way was. It was corrected and both passed there.
- **Not done, not verified**:
  - Real Gemma weights on a card. The 31B doesn't fit the PC's card whole (12 GiB); what a card would do with it is some of its layers, in a pool. What a pass of such a model takes of the card's memory hasn't been measured (see the section above).
  - Experts beside a dense step (the 26B): the next section.
  - Speed. Everything of this kind of model goes by the library's steps, and the best few of a bending model go to the machine and back as a few thousand numbers at most.

## Graphics-card core: experts beside a dense step (2026-12-14)

This is the sixth thing the card core gained for Gemma 4, and the last the plan had: a card's core now opens a Gemma 4 with experts (the 26B's kind) and computes it identical to the spec. What the step is, is in the section "Processor core: a dense step with experts beside it" above; this one is what a card needed for it.

- **The router's sums.** The router reads the stream kept to 26 bits and sums that against rows of 8-bit weights, exactly. On a card a sum is a product in 32-bit floating point, which is exact below 2^24, so one product can't hold it.
  - The reading goes a byte at a time: its three lower bytes, each from 0 to 255, and what is above them, which carries the sign. The rows go in pieces of 514 columns. A byte times a weight is at most 255 × 128, so a piece's sum is at most 514 × 255 × 128 = 16,776,960, under 2^24, and one column more would pass it.
  - Each piece's sum is made a whole number, and the pieces and the bytes are added up in 64 bits. For the 26B's 2,816 columns that is six pieces and four bytes: 24 small products against a layer's 128 rows.
  - It is one path on every kind of card. A product in 64-bit floating point would hold the sum in one go, but one kind of card has none, so it is used nowhere.
- **Three divisions by a root that are not alike.** The router's reading and the experts' are of the row as it is, with the file's number under the root. What each half makes is of a row doubled first where it is small, always of up to 32 bits, and cut off at 32 bits before the division and after. The card had both ways already, for the stream's readings and for what a step makes; here each goes where the spec has it.
- **The experts** are computed as a mixture's are on a card: every position against the rows of each expert it goes through, the layer's experts kept as one tall matrix. Beside a dense step they are on grids and a curve of their own, and a position's inner values are on a grid of its own for each expert it goes through, which no model had asked of a card before (the mixtures until now had a layer's grid). They are weighted by the softmax of their own scores, and of equal scores the lower-numbered expert goes first.
- **Kernels.** Such a model goes without the card's own kernels, as every Gemma 4 does: its stream isn't kept in the first forms.
- **Room.** A layer's room on the card counts the experts' matrices, the router's rows (as floating point, in whole pieces) and the experts' curve, and every piece holds what was worked out for it. What a pass holds while it works is reckoned from the larger of the dense step's inner size and that of the experts a position goes through, with the number a mixture's pass was measured to take. No pass of a real model of this kind has been made, so that number is only where the card's own count starts (it is raised by what passes turn out to take).
- **How it was checked**, on a small model of six layers, eight experts, three to a position: as written, and pushed (what the router reads, its scores, an expert's sums and what each half makes past their limits; more experts at the scores' limit than a position goes through; a number of the rows' own size under each root).
  - Each way a card's core can go: a text read in calls of several sizes, several jobs sharing passes and a job read in two parts of the model, cut in three places, give the spec's scores, and a token chosen on the card is the spec's.
  - Every station of the step, not the scores alone: what the router reads, every expert's score, the experts chosen, what the experts read, what they make together before it is cut off, and each half over its root.
  - Rows no text brings, over each of the roots: the largest there can be, a row of a few small numbers, nothing at all, a few columns far above the rest. With the file's numbers under the roots no row is small enough to be doubled, so the same rows also go through a file with nothing under the readings' roots.
  - The router's sums on rows made for them, of 513, 514, 515, 1,542 and 2,816 columns: readings whose every byte is 255 against rows of −128 with −127 among them (so that a piece one column too wide has an odd sum past 2^24, which floating point no longer has), the largest reading either way, and any; against what whole numbers of any size give.
  - Written as a large model is (values mixed in blocks, a run at a time), and with the dense step's inner size, an expert's and the model's width in three orders.
  - Through the engine: `generate` on a card's core writes what the spec chooses, by the best and by a temperature and a seed; a job read on a card goes on on a processor's core and back on the card, to the same scores.
  - 38 places were broken on purpose (a piece one column wider, the reading summed as one number, its top byte without its sign, the pieces not added up, a byte a place too high, the router's reading doubled where small, cut at 16 bits, without the number under its root, through the experts' gains or as rows of 24 bits, a score not cut off, a row's shift without the layer's, a half not cut off, not doubled, over the other half's number, through its gains, by its shifts or as rows of 24 bits, the experts reading what the dense step reads, through the router's gains or its number, through the dense step's curve or on its grids, without a position's own halvings, weighted over all experts or on another grid, the higher-numbered of equals, an expert's sums not cut off or cut off too early, the experts' total on a grid a bit off, the dense half left out or normalised as the other, the room of a pass, of the router and of the curve, a core that says it doesn't compute the step, a router in runs or not of the stream's width opened), and the tests caught all of them. One was missed at first: the router's reading doubled where small, which no row showed until the file with nothing under the roots was added. A piece one column wider is caught only by the sums on rows made for it.
  - On the Mac mini: `tests/test_gemma4_experts_on_a_cards_core.py`, 32 passing; sixteen files about the card, layers for guessing and Gemma, 634 passing; the card's cases of `tests/test_integer_forward.py` and `tests/test_whole_engine.py`, 961 passing, the same count as before the change, and their other cases 661.
  - On the PC's card (an RTX 4070 Ti; 1.9 of its 12.3 GiB in use when looked at): `tests/test_gemma4_experts_on_a_cards_core.py`, 59 passing; `tests/test_gemma4_on_a_cards_core.py`, 74; the model whose layers have sizes of their own, 47; the recorded cases of `tests/test_integer_forward.py`, 54; the layer for guessing, 20; the card's cases of `tests/test_whole_engine.py`, 1,439.
- **Not done, not verified**:
  - The real 26B on a card. Its file is 24 GiB and the PC's card has 12, so a card would hold some of its layers, in a pool; none of that was run.
  - What a pass of a real model takes of the card's memory (above), and speed. Everything of this kind of model goes by the library's steps, and the rows of the experts a position goes through are gathered as floating point for each position.
  - Quality is the file's and no core's: the section on the real 26B below.

## Processor core: the real Gemma 4 26B, and why it is not in the list (2026-12-14)

- **What was run**: `google/gemma-4-26B-A4B-it` (30 layers, 2,816 wide, 262,144 tokens; in every layer a dense step with 128 experts beside it, of which a position goes through 8; scores bent towards 30), written as whole numbers from its own files and read on the processor's core, on a Mac mini.
- **The file**: 24.34 GiB in 23,854 arrays, `whole numbers fc5e9d1b65b1ae4f; arithmetic 2`. Values are mixed in blocks of 64 and scaled a run of 1,024 columns at a time; the grids were chosen on 12 calibration texts; every layer keeps its attention scores to 10 bits. Writing it took 36 to 40 minutes and 22 to 28 GiB as the job service counted it. A layer's two sets of experts' weights are 5.67 GiB, and the run needs room for that much of the original at a time: given 5 GiB it was still reading the calibration texts after 78 minutes.
- **The core against the spec**: after a short text of 18 tokens, all 262,144 scores the core gives are the spec's. The best token is the original's too, and the five best are the same five, the second and third the other way round.
- **Against the original**, on the eight conversations (1,762 positions; the report is `results/measured/gemma-4-26b-a4b-it.json` (not published)):

  | | Positions | The same best token | Distributions apart (nats, mean) | Middle | Most |
  |---|---|---|---|---|---|
  | All positions | 1,762 | 1,621 (92.0%) | 0.1354 | 0.0024 | 13.141 |
  | The last answers | 1,358 | 1,301 (95.8%) | 0.0421 | 0.0011 | 9.131 |

  The 31B on the same texts is at 96.9% and 0.0091 (the section "Processor core: the real Gemma 4 31B" above). Where the best token differs here, the original's best had led its second by as much as 11.27 over all positions and 4.39 in the answers: at some positions what is computed is far off, which is more than two close scores changing places.
- **A baseline, before a verdict.** The original itself was read with every value a step hands on rounded to bfloat16, its sums left exact. That is less than a library running wholly in bfloat16 changes, so it is a lower bound on what 16-bit values cost this model.

  | | Positions | The same best token | Distributions apart (nats, mean) |
  |---|---|---|---|
  | All positions, values rounded to bfloat16 | 1,762 | 1,691 (96.0%) | 0.0383 |
  | The last answers, values rounded to bfloat16 | 1,358 | 1,329 (97.9%) | 0.0141 |

  So this model moves under small differences of arithmetic by itself, as another model with experts was found to earlier (the library running it in bfloat16 changed its best token at 13.9% of the positions). The whole-number file changes the best token at about twice as many positions as that rounding does, and is 3 to 3.5 times as far.
- **Where the distance comes from: which experts a position goes through.** Three of the eight texts were taken apart, on the file as it was first written (the next point):

  | Text | Positions | The whole numbers, their own picks | The whole numbers through the original's picks | The original through the whole numbers' picks | The original through bfloat16's picks |
  |---|---|---|---|---|---|
  | 清單與格式 | 144 | 121 the same, 0.338 | 133, 0.079 | 130, 0.223 | 137, 0.029 |
  | 兩種語言的摘要 | 162 | 138, 0.357 | 148, 0.092 | 141, 0.236 | 149, 0.109 |
  | a function, written | 240 | 233, 0.081 | 230, 0.018 | 235, 0.036 | 237, 0.008 |

  - Made to go through the experts the original chose, the whole-number model is about a quarter as far from it.
  - The other way round, the original made to go through the whole numbers' picks moves 0.04 to 0.24 from itself, at the same positions. So the scores go off because a position went through other experts, and the experts themselves are computed as closely as the rest. The last layer's picks alone are 0.03 to 0.16 of it.
  - Why the picks differ: the eight experts a position goes through weigh nearly alike (0.09 to 0.24 each) and the 128 scores lie close together. On the first text the eighth and the ninth are 0.03 to 0.09 apart (the middle, by layer), and the whole numbers' router scores are off by 0.010 to 0.030. Left to its own picks, a layer has 8 to 63 of the 144 positions going through another expert than the original's; with values rounded to bfloat16 it is 5 to 38.
  - The router's own arithmetic is not where to mend it. Its scores are off by 0.006 to 0.008 from its own sums over 8-bit rows, and by 0.006 to 0.028 from the stream it reads, more the deeper the layer. Counted with every earlier layer made to go the original's way, the whole numbers' router picks another expert at 660 of the 4,320 pairs of layer and position, and the original's floating-point router, given the whole numbers' stream, at 564: a more exact router would take away 96 at most, about 15% (65 to 58 in the last layer). That isn't worth another form of file, and it is what had been measured on that other model.
- **One defect found on the way, and mended in the exporter.** The grid of the last reading of the stream, before the scores, was chosen on samples from each calibration text's last position only, where every other reading is sampled at every position. On this model the grid came out too fine for the other positions: on the eight texts the last reading was cut off at 299 of the 1,762 positions (132 of the 237 of one text). The 31B's is cut at none.
  - The exporter can now sample that reading at every position (`--last-reading-everywhere`). The extra samples are drawn apart from the others, so a file written with the option differs from one written without it in that reading's grid alone. Held on five small models (the first family plain and mixed, a mixture of experts, layers of two kinds, a Gemma 4), and on the real one: of the two files' 23,854 arrays only that grid differs (9 bits after the point became 8).
  - On the file written with it the last reading is cut at none of the 1,762 positions. The distance over all positions went from 0.1453 to 0.1354 and over the answers from 0.0461 to 0.0421; the same best token at 1,621 positions both times (1,300 and 1,301 of the answers). The tables of the whole-number file above are of this second file. So it was a defect, and it is not what the distance is made of.
  - Without the option the exporter writes what it wrote before, to the bit, and the files already given out were written without it. Whether their last reading is cut was measured only for the 31B.
- **Where it stands.** The 26B computes on the processor's core, identical to the spec. Its whole-number file is not in the list of models and has not been given out: it is 3 to 3.5 times as far from the original as rounding to 16 bits alone, for a reason that is known and not mended.
- **Not done, not checked**:
  - What would bring the picks nearer. What moves them is the error the stream has gathered by the late layers, and nothing has been tried against that yet (more bits where the late layers' sums are made, or grids chosen for the router's reading).
  - Quality by the multiple-choice ruler; only the distance from the original on the eight texts was measured.
  - The model held whole in one process, or mapped from a file laid out; a token written at a time on the real weights; speed; a phone.
  - The real 26B on a graphics card's core. The core computes this kind of model, checked on a small one (the section above); the real file is 24 GiB and the PC's card has 12, so a card would hold some of its layers, in a pool, and none of that was run.

## Processor core: weights stored in blocks on x86, a run to a lane (2026-12-16)

On x86 the core had one way to sum weights stored in blocks (the GGUF kinds of 3 to 8 bits): a row at a time, each row's
block unpacked again for every four positions, every position's values given the weights' signs first (the instruction
takes one side without a sign), and the eight lanes of a vector, four columns each, added up into the block's runs
afterwards. Reading a prompt on the PC's processor spent most of its time there: timed on 2026-12-15 with the first 23
layers of the 35B model, 512 tokens at a time, the processor took 7.3 to 7.8 milliseconds a token (the Mac mini 3.5),
of which the products of weights stored in blocks were about two thirds.

The new way (`lanes, in runs` in `forward.c`) lays the columns out so that a lane is a run: of the eight vectors that
256 columns take, each holds four columns of every run (or of every second run, where a run is 16 columns). The
instruction then adds straight into the runs' sums, with nothing to add up afterwards. A call's values are laid out so
once; a row's 256 columns once for 16 positions, staying in registers meanwhile. The weights go in without a sign by being
counted from the least their kind can be, and what that adds to a run's sum (the least times the sum of the run's
values, the same for every row) is prepared with the values. The sums are the same whole numbers added in another
order, so every result is bit-identical.

Timed on the PC (i7-12700K, inside WSL, which showed no other load; `experiments/time_runs_ways.py` (not published): made-up matrices
of 2048x2048, 2048x5376 and 1344x21504, nanoseconds for 256 columns of a row against one position, the median of the
three shapes at 16 positions and more):

| Kind of block | 1 thread, before | after | 8 threads, before | after |
|---|---|---|---|---|
| 4 bits (runs of 32) | 5.67 | 3.78 | 0.96 | 0.62 |
| 5 bits (runs of 32) | 6.02 | 3.88 | 0.99 | 0.68 |
| 6 bits (runs of 16) | 6.17 | 3.42 | 1.01 | 0.58 |
| 8 bits (runs of 32) | 5.24 | 3.16 | 0.88 | 0.57 |
| 3 bits (runs of 16) | 6.23 | 3.40 | 0.98 | 0.57 |

- So 1.5 to 1.9 times as fast from 16 positions up. With fewer it is still the faster: 1.2 to 1.5 times at 2 to 4
  positions, 1.05 to 1.3 at one. It takes over from 2 positions; one position (a token being written) is left to the old
  way until its time in a pool has been taken.
- Built as for a processor without the 256-bit instruction that sums four products at once (AVX-VNNI: Intel before
  Alder Lake, AMD before Zen 5), on the same PC: 1.5 times for 4 and 5 bits, 1.8 for 3 and 6 bits; 8-bit blocks stay with the old way there (a byte
  counted from its least does not fit the two-products instruction), so they are level.
- Summing against 8 or 32 positions at a time instead of 16 made no difference beyond the noise (about a tenth).
- The same in every one of the 600 settings timed (the sums are compared while they are timed), and the 209 tests about
  such weights that the PC could run pass there (those that put every kind's numbers at their most, in both builds).
- **A real model, on the PC's own program** (Windows, not WSL; 2026-12-16 01:36 to 01:39, `experiments/core_read_pieces.py` (not published):
  the first 23 layers of the 35B model, 512 tokens a call, six calls, 8 and 16 threads; the resident units were up
  and unasked, the machine about a fifth busy). Every call's hash is the same by the new way, by the old one
  (`--own-sums`) and as on 2026-12-15. A token took 5.5 to 6.0 milliseconds against 7.4 to 8.1 (medians 5.79 and 7.87:
  1.36 times as fast). By kind of step, milliseconds a token, old then new: the experts 2.61 and 1.63, q and o 1.19
  and 0.72, k and v 0.94 and 0.56, the two products between streams 0.65 and 0.48; looking back (1.36 and 1.38) and
  the rest do not change, and are now nearly half the time.
- **Through a front, in the pool as it serves** (the mini and the PC, the PC on the new way; 2026-12-16 09:37 to 09:39,
  timed by the session that runs the machines, the middle of three new conversations each, the mini's load 1.3 to
  2.4): 522 tokens read in 4.43 seconds to the first piece written (118 a second), 1,975 in 11.84 (167 a second),
  3,922 in 23.08 (170 a second); 65 to 70 milliseconds between pieces written. No call of the same kind was timed
  before the change (2026-12-15's 5.75 seconds was 480 tokens added after 2,984 kept), so this is not set against one.

## Graphics card: weights kept in runs, a row read once for several positions (2026-12-16)

**What it was.** The card's kernel for weights kept in runs (`runs_ended` in `card_own.py`, 2026-12-03) gives the
32 threads that work together one row against one position. A pass of 256 positions therefore reads every row 256
times, and reading its weights is nearly all a product costs a card: this is the 2026-12-04 figure, the first 20
layers of the 27B model reading 4,064 tokens in 43 to 44 seconds, 0.54 milliseconds a position a layer, close to
the 0.43 the card takes to read a layer's weights (about 200 MB, at the 466 GB a second it reads its memory) once.

**What is written.** `card_several.py`: the 32 threads take one row against a few positions at once (2, 4, 8 or
16; a kernel for each count, the count in its text so that the positions' sums stay in registers). A super-block's
small numbers are read and unpacked once and summed against each position's values. Within a position the sums are
taken in the same order as before, so the numbers are the same. All five kinds of run are written. A pass of one
position, and positions each summed against a matrix of its own (a layer's experts), stay with the kernel for a
position at a time. The kernels' text is compiled by itself and not with the card's other kernels (which are all
compiled from one text), so a line a card's compiler turns away costs this path alone; where they cannot be made
the sums go as they went.

**What is checked** (the mini, the kernels' text compiled for a processor by `tests/kernels_on_a_processor.py`):
every kind, every count of positions at once, passes of one position fewer than the count, just the count, one
more, and twice the count and three, rows with every number at its most, with a bias and without, with a limit
and without: each gives the reference's product, and the numbers the kernel for a position at a time gives.

**On a card** (the PC's RTX 4070 Ti, PyTorch 2.15.0 for CUDA 13.2, the resident unit stopped; the first 20 layers
of the 27B model, 190 products kept in runs: 60 of four bits with scales, 130 of whole bytes; 2026-12-16 10:14 to
10:22, `experiments/card_several_positions.py` (not published), run by the session that runs the machines). Every product gave
the same numbers by both kernels at every width and every count of positions at once, and every pass and the
long read left the same hashes by both. Milliseconds a pass of one job, kept and played back, by its positions:

| Positions a pass | 1 | 2 | 4 | 8 | 16 | 64 | 256 |
|---|---|---|---|---|---|---|---|
| A position at a time | 21.2 | 31.4 | 52.2 | 94.1 | 178.6 | 686.6 | 2,759.7 |
| 16 at once | 20.9 | 25.8 | 36.6 | 57.2 | 101.4 | 383.6 | 1,559.9 |
| Times as fast | 1.01 | 1.22 | 1.43 | 1.64 | 1.76 | 1.79 | 1.77 |

One job reading 4,064 positions in one call: 45.1 seconds before, 25.9 after (the first of three calls, which
makes the passes, 55.1 and 31.1). The products alone, 256 positions: 2,435 milliseconds a position at a time
(the card reading 519 GB a second of weights), 1,848 at 2 at once, 1,529 at 4, 1,340 at 8, 1,235 at 16. By
kind: the four-bit ones 2,166 down to 971 at 16, still falling with each doubling; the whole bytes 269 down to
181 at 8, and 264 at 16, no better than before. So the count is by kind (16, and 8 for whole bytes), and the
card maker's own kernels now come with this one before them (`makers.Nvidia.own_kernels`): it is what a unit
on an NVIDIA card uses.

What was expected was wrong by much: reading the weights once did not take most of a wide pass away, it took
under half. With the weights read once the sums themselves are what a product takes (two products of four bytes
and a 64-bit product for every thread, position and super-block), and they are four fifths of a pass (1,235 of
1,560 milliseconds); a position still costs a layer 0.30 milliseconds, about half what the mini's processor
takes (0.56, at 32 positions).

**Not done.** The kind of run is read by the kernel as it runs; a kernel written for each kind would spare the
four-bit ones two of their four products of bytes, and has not been tried. Kinds 1, 2 and 4 have run on no
card (the 27B file has none): they go the way the four-bit ones go. Only one card and one model were timed. A
whole model cannot go this way on a machine without a card, since the core that calls these kernels is made by
the card's compiler: that check is the script's, on a card.

**Which models it is for.** Only the core made of the card's own kernels calls either kernel, and only for weights
kept in runs. Of the files on the mini (read 2026-12-16): the 27B model's is such a file (every layer laid out
alike, no window, weights in runs). The Gemma 4 31B file is not: its weights are whole 8-bit matrices, its layers
are of two layouts (a window of 1,024 positions in some) and in later forms, so the card computes it by the
library's steps, whose product already reads the weights once for a pass. Nothing here changes what Gemma takes
on a card; where its time goes there has not been measured.

## Graphics card: what a pass of the Gemma 4 31B holds, and room said by the length of text (2026-12-16)

**What was found.** A unit holding ten layers of the Gemma 4 31B on the PC's card (12 GB) turned away every job
that read past 2,048 positions. Three runs on that card (RTX 4070 Ti, the resident unit stopped, 2026-12-16
10:23, `experiments/card_passes_kept.py` (not published), layers 30 to 39 and 33 to 36) give what each pass of 256 positions
held, by PyTorch's count, beside what the core's sum had said it would:

| Places looked back over | 256 | 512 | 1,024 | 2,048 | 4,096 | 8,192 |
|---|---|---|---|---|---|---|
| Held (MiB) | 1,184 | 1,184 | 1,226 | 1,676 | 2,196 | 4,246 |
| The sum said (MiB) | 343 | 391 | 487 | 679 | 1,063 | 1,831 |
| Times over | 3.45 | 3.03 | 2.52 | 2.47 | 2.07 | 2.32 |
| The sum says now (MiB) | 1,214 | 1,314 | 1,514 | 1,914 | 2,714 | 4,314 |

Four layers held what ten did: a pass's memory does not go by how many layers it is of. Making a pass took no
more than it then held. The sum's numbers had been set by six models that are all in the first form of each step,
whose heads read what a job remembers where it lies; this file is in later forms, its passes are made of the
library's steps, and what the job remembers is gathered for each pass.

**What turned the jobs away.** The core takes a pass not made yet to take what its sum says, raised by as much
as the worst pass made so far was over its own sum. The worst was the smallest (3.45 times), so the pass over
4,096 places, which holds 2.2 GiB, was taken to need 3.6. Replayed with the file's sizes through the core's own
rule (no card: what is free given, and the least found at which the job is let in), with the two passes kept
that the card's memory then had room for (those over 1,024 and 2,048 places, 2.83 GiB; the earlier ones had
given way while the last was made): by the old sum the job is turned away while less than 1.59 GiB is free, and
the driver said 1.28 was; by a sum that says what the pass holds it is let in from 0.66 GiB free. How many
passes were kept at that moment was not printed: two is what the card's memory comes to (the weights of the ten
layers are 4.52 GiB, the job remembered 0.30, and in the run of four layers, where only one pass can have been
kept, PyTorch held about 1.5 GiB beside weights, memory and that pass). With one kept the new sum would still
turn the job away (1.86 GiB wanted free). The script now says, when a job is turned away, the card's own
figure for what is free, what it is made of and how many passes are kept.

**What is changed.**

- The sum for a pass has numbers of its own for a file in later forms (`card.HELD`): the least that none of the
  six passes held more than. It is over by up to a quarter in the middle (2,714 for 2,196). It is set by passes
  of 256 positions over up to 8,192 places of one model on one card; narrower passes and longer texts have not
  been looked at, and the last step measured (4,096 to 8,192) grew faster than the sum's line does, so past
  8,192 it may say too little.
- One worst ratio for every pass of the layers is as it was. With the sum near what was held it raises
  nothing here; a pass of few positions far over its sum would still raise every wide one.
- A card says its room by the length of text (`Engine.room_by_length`, sent by a unit as
  `device_room_by_context`): for each model it has had open, from 2,048 positions, each length twice the last,
  to the most the model reads. What is said for the passes is a share of the card (three tenths) or what the
  model's kept passes come to; a read cannot do without the largest pass it makes, and where that is more than
  the share, the room is less by the difference. A layout made by the one figure for every length filled the
  card so that no long read fitted. On a card of 11.99 GiB with 1.20 used by others, by the sums (GiB):

| Positions of text | 2,048 | 4,096 | 8,192 | 16,384 | 32,768 | 131,072 |
|---|---|---|---|---|---|---|
| Gemma 4 31B: a read takes | 2.37 | 3.15 | 4.71 | 7.84 | 14.09 | 51.59 |
| Gemma 4 31B: room for weights and memory | 6.94 | 6.94 | 5.83 | 2.70 | 0 | 0 |
| 27B: a read takes | 0.86 | 0.91 | 1.00 | 1.19 | 1.57 | 3.82 |
| 27B: room for weights and memory | 6.94 | 6.94 | 6.94 | 6.94 | 6.94 | 6.72 |

**A layer that looks at its last positions has only those before it (later the same day).** A pass gave every
layer all the places the job remembers and hid from a layer that looks at its last 1,024 the ones before them.
Such a layer is now given the stretch its positions can see between them: its count and the pass's positions
less one (1,279 places for a pass of 256; 1,024 for positions that are each of a text of its own), whatever the
text's length. Where the stretch begins is reckoned from the place the job stands at by the card's own steps, so
a recorded pass serves wherever it is played. What comes out is the same numbers: the places left out were
hidden from every position of the pass. The sum goes by the layer that has the most before it, which past
2,048 places is one of the ten that look at every place (half as much to remember of a place). By the sums, on
the same card (GiB):

| Positions of text | 2,048 | 4,096 | 8,192 | 16,384 | 32,768 | 65,536 |
|---|---|---|---|---|---|---|
| Gemma 4 31B: a read takes | 2.12 | 2.49 | 3.40 | 5.21 | 8.84 | 16.09 |
| Gemma 4 31B: room for weights and memory | 6.94 | 6.94 | 6.94 | 5.33 | 1.70 | 0 |

Checked on the mini: `tests/test_layers_of_their_own_sizes.py` and
`tests/test_layers_that_keep_their_last_positions.py` (71 passing; the models of layers that look at their last
5 and 40, read in several lengths, a position at a time, side by side, handed over), with a test of the stretch
itself over 310 cases of place, width and count (in 237 of them it is shorter than all the places); with those
two files, the whole of `tests/test_whole_engine.py`, `tests/test_guessing_card.py` and the three files of
Gemma's forms on a card's core: 1,399 passing. Six places were broken on purpose (the stretch a place late,
a place early, a place short, not held within what is remembered, every job given the first job's, one job
given the first places): each is caught. The mini makes no recordings: that a recorded pass reads the right
stretch when played elsewhere has not run anywhere.

**A layer that looks at every place takes many of them a stretch at a time (later again).** Such a layer has
all the job remembers before it, and gathering that for a pass is what grew with the text. Where it has more
than 2,048 places before it, attention by the library's steps now takes them 1,024 at a time, read as they are
remembered (16 bits a number), and goes over them three times: for each row's best score, for the sum of what
each place then weighs, and for the values weighed and added up. A row's weights are its scores under the best
of them all over the sum of them all, so neither can be had from one stretch; a stretch's sum of weighed values
is a whole number below 2^24, as the sum of all is, so the stretches' sums add as whole numbers. The numbers
that come out are the same. The core whose own kernels attend takes the places as they are handed over, as
before. By the sum a pass of 256 positions of the Gemma 4 31B is then said to hold 1.6 GiB over any number of
places past 2,048 (the layers of last positions have the most before them), a read to take 2.1 GiB, and the
card to have its 6.94 GiB for weights and memory at every length to 131,072.

Checked on the mini: the step held against the one that takes every place at once, on numbers as large as
they come, stretches of 7, 16 and 31 places with a last one that is short, and one stretch; the model of
layers that look at every place, at their last 5 and at their last 40 held against the spec with such
stretches, one job's positions and several jobs' side by side; eight places broken on purpose (the best, the
sum or the values of the last stretch only; keys, values or what is hidden taken from the first stretch; never
in stretches), each caught; the engine's tests, these layers', the guessing layer's and this model's on a
card's core, 1,411 passing. It costs time that has not been
measured: such a layer's product of queries and keys is taken three times.

**On the card again (the same card, 12:15 to 12:32, two versions side by side).** The version before the
stretch for layers of last positions, and the one with it (not yet the one that takes places a stretch at a
time):

- The tests of such layers that record passes on the card and play them back: 82 passing before, 83 with it
  (the new one), none failing. A recorded pass reads the right stretch wherever it is played.
- With the stretch, a job of ten layers read one size of memory further before it was turned away (at 8,192
  positions where it was 4,096; a job reading 2,048 and writing 4 at 4,096 where it was 2,048).
- Narrower passes, measured for the first time (MiB held, every layer having all the places before it):

| Places looked back over | 64 | 128 | 256 | 512 | 1,024 | 2,048 | 4,096 |
|---|---|---|---|---|---|---|---|
| A pass of 1 position | 156 | 154 | 152 | 154 | | | 1,118 |
| A pass of 64 positions | 320 | 280 | 316 | 316 | 316 | 592 | |

  The smallest hold some 150 MiB whatever they look over; the sum took them for 47 to 110, the worst was 3.3
  times over, and with that every pass not made yet was taken to be 3.3 times its sum: a job that read a
  position at a time was turned away at 1,024 positions with 4.28 GiB of the card free. The sum for such a
  file now has a least of its own (160 MiB, with 196 bytes for each inner number): none of the 17 passes
  measured is over it, the middle ones are under it by up to 2.4 times.
- One pass with the stretch held more than without: 256 positions over 4,096 places, 2,508 MiB where it had
  been 2,196, and 1.23 times its sum. Why is not known. It is the only pass measured whose layers have
  different numbers of places before them, and the 17 above were all made the old way: a pass taken a stretch
  at a time (that one is now said to hold 1,688) has been on no card. Should it hold what it did, every pass
  not made yet is taken to be one and a half times its sum again.
- What turned these jobs away was a card that was full, by a count that was right. When a job was turned away
  PyTorch held 9.7 to 10.2 GiB of the card and its tensors were 7.1 to 7.4; in every run the difference (0.64
  GiB in the run of passes of one position, 2.4 to 2.7 in the others) is what the kept passes held, to 0.1
  GiB: a recording keeps for itself the memory its pass took, and that is not a tensor. Kept passes give way
  to a job only where all that could go, with what is free, is enough for what the job is to remember and
  the passes it then needs, and it was not: of 11.99 GiB others used 1.5 to 1.75, the ten layers 5.1 to 5.5
  by the driver's figures (4.95 by the core's own count), and the rest was the first job's memory, the second job's, the
  seats recorded passes are made on (a copy of a job's memory for each size) and the passes. Which of those
  takes how much has not been told apart; the script now says, when a job is turned away, what holds the
  tensors alive. (For a few hours this document called the difference memory PyTorch had taken and was not
  using. It is not.)

**A job remembers of such a layer its last positions only (later the same day).** A layer that looks at its
last 1,024 positions has places in a job's memory for the 1,023 before the one that is read and 256 more, as
many as a pass reads at the most, however long the text; a position lies at the place its number leaves when
divided by the places there are, as on the processor's core, so nothing is moved as the job reads on. What a
pass writes goes over positions that nothing still to be read looks at. The job says the earliest position it
still has of each such layer, hands over what it has from there, and is taken back as far as 256 positions
from the furthest it has read and refused past that; a mark of it is refused once more than that has been
read since. A unit with such a model on a card now says so (`goes_back` and `given_back` 256, where it said
any number; `keeps_last` for what the layout counts as fixed). For layers 30 to 39 of the Gemma 4 31B (nine
that look at their last 1,024, one that looks at every position) a job's memory at 32,768 positions comes to
0.43 GiB where it was 4.75, and for all sixty layers to 3.5 GiB where it was 27.5; the seats and places that
recorded passes are made on, copies of that memory, shrink with it.

Checked on the mini, with a pass made to read 4, 8 or 32 positions at the most so that a text of 160 goes
round the places many times (with 32, the layer that looks at 40 first has a place for every position and
then not): the spec's scores, each way a card's core goes without a card, read in calls of several sizes and
by jobs sharing passes after texts shorter and longer than what is kept; what is handed over is to the byte
what a job that keeps every position has of those positions; jobs brought from a processor's core that keeps
fewer or more, and to one; a job that stands as another; marks; taking back at the edge and one past it. A
call that reads many positions is several passes, and one that finds no memory half way has written in the
layers it came through: the job says what a pass will write over before the pass begins, so a call that fails
in its first pass leaves the job where it began, and one that fails later, having written over what the
position it began at looks at, leaves it at nothing read and says so (the engine tells the caller where the
job stands). Seventeen places broken on purpose, each caught. The engine's tests, these layers', the guessing
layer's, this model's on a card's core, the unit's and the contract's: 1,572 passing. A recorded pass now reckons each place from
the tensor that says where the job stands, with one more step (a remainder): what the mini cannot run, and a
card did the same afternoon (below).

**On the card with all of it (the same card, 14:14 to 14:50).** The stretch for layers of last positions, the
places a stretch at a time, the least of the sum and the job that keeps its last positions, together:

- The tests of such layers, recorded passes among them: 146 passing, none failing (the 59 skipped are the
  cases of a model whose layers all look at every position, in tests that are of the others).
- A job of ten layers (30 to 39) read 65,536 positions, 256 at a time, and was turned away when it came to
  grow for 131,072; the same morning it was turned away at 4,096, and at noon at 8,192. A job that read 2,048
  and wrote 4, and one that read 4,096 and wrote 4 after it, were not turned away; nor were they a position
  at a time, which at noon was turned away at 1,024 with 4.28 GiB of the card free (the most a pass was over
  its sum then: 3.3 times; now none is over).
- What a pass holds no longer grows with the text (MiB held; the sum's word beside it):

| Places looked back over | 256 | 512 | 1,024 | 2,048 | 4,096 | 8,192 | 16,384 | 32,768 | 65,536 |
|---|---|---|---|---|---|---|---|---|---|
| A pass of 256 positions | 1,184 | 1,184 | 1,226 | 1,484 | 1,228 | 1,230 | 1,230 | 1,188 | 1,218 |
| ... by the sum | 1,289 | 1,389 | 1,589 | 1,737 | 1,689 | 1,689 | 1,689 | 1,689 | 1,689 |
| A pass of 1 position | 154 | 154 | 186 | 346 | 218 | 218 | | | |
| ... by the sum | 248 | 332 | 500 | 501 | 500 | 500 | | | |

  The largest is the one over 2,048 places, the most a layer that looks at every place is given at once; past
  that it has them a stretch at a time. The pass over 4,096 places that held 2,508 MiB at noon holds 1,228.
  The sum is over what is held by up to 1.4 times, and by 2.7 for a pass of one position over 1,024 places.
- What a job remembers: 0.21 GiB at 2,048 positions and 0.24 at 4,096 (0.59 at noon), 0.68 at 65,536, as
  reckoned.
- When the job was turned away at 131,072 the card's tensors were 8.35 GiB: the model's pieces 4.95, what the
  job remembered 0.68, seats 2.30, anything else 0.40. The seats are the copies of a job's memory that
  recorded passes are made on, one for each size the job has been: the one in use is 0.68, and the 1.6 GiB of
  the sizes the job has grown out of are kept though no job is of them any more.

**Not done.** The seats of sizes no job is of are not let go (1.6 GiB of a 12 GB card by the time a job has
read 65,536 positions). The sum for a pass of 256 positions is over what such passes hold by 1.1 to 1.4 times, room kept
for nothing. A layer that looks at every place is given up to 2,048 of them at once, and that pass is the
largest a read makes; a stretch at a time from 1,025 on would make it some 250 MiB smaller. What it costs in
time to go over the places three times has not been set beside going over them once (the job of ten layers
read 65,536 positions in under 618 seconds). The ten layers are 4.95 GiB on the card by the core's own count;
the driver's figures gave 5.1 to 5.5, and what others were taken to use rose from 1.20 to 1.55 GiB in the same
runs, so the difference is most likely what the process takes beside its tensors.

## Processor core: a 3-bit run's scale goes into its weights (2026-12-16)

**What it was.** The matrix unit's way for weights kept in runs reads a square out of the unit at the end of every
run of weights and ends it on the processor's own vectors (a multiplication by the position's step, one by the
row's scale for the run into 64 bits). Timed part by part (`experiments/time_runs_ways.py --parts` (not published), 8 threads, 512
positions), two thirds of the way's time is that ending and a third the unit's own squares; unpacking 3-bit weights
is 2%. What the ending waits for is reading what the unit has only just written (see "The end of each run on
the matrix unit"). Weights kept 3 bits each lie in runs of 16 columns, the other kinds mostly in runs of 32, so they
were read out twice as often, and that was why they ran at 0.76 million million products a second where 8-bit
weights ran at 1.05.

**What is written.** A 3-bit small number is -4..3 and, in a file of such weights, a run's scale is 6-bit
(-32..31). Their product is within -124..128, and with its sign turned within -128..124, which 8 bits hold. So
where every scale of a group of 64 rows is within that range, each run's scale (with the other sign) is multiplied
into its small numbers as the rows are laid out; the unit then takes a whole run of values, 32 columns, at a stay,
half as much is read out and ended, and what is left of a row's scale for those columns is the super-block's, with
the other sign too. A run's sum is at most 128 x 127 x 32 and, times the step (at most 259), stays within 32 bits
as before. A group of rows with a larger scale goes as it did, and the choice is made for each group as it is laid
out, from the scales it reads anyway: nothing is looked at when a model is loaded, and neither the file nor the
engine's interface changes. Which kinds can go this way is in the table of kinds (`runs_kinds`).

Such weights are also taken by the unit's way from half as many positions as the others (12, where the others'
number is 24): laying a group of rows out is paid back sooner when half as much is read out. On one thread
against the own sums, 3-bit weights of 512 x 2048 and 2048 x 512: level at 8 positions, 1.2 times as fast at 10,
1.3 at 12, 1.5 to 1.7 at 16, 1.8 to 2 at 24; 4-bit weights, which cannot go this way, are level at 16 to 20.

**Checked.** Two tests: scales at both ends of what fits and one past each end, in every row of a group and in
one, groups that fold beside groups that do not, a last group of fewer than 64 rows, every sum against the
reference's; and a call of 12 positions going by the unit's way, one of 11 by the own sums, another kind only
from 24. Seventeen wrong lines were put in one at a time; sixteen were caught, and the one that was not makes
nothing fold, which gives the same sums more slowly. With the sign wrong, a test of a whole model whose file keeps
its experts in 3 bits fails too.

**Timed** (Mac mini, M4 Pro; Qwen4-35B-A3B, all 40 layers, pieces of 512 tokens, a new prompt; other sessions
were using the machine, load 7 to 10 in the run before and 4 to 9 in the one after):

| Tokens | Before | After |
|---|---|---|
| 8,192 | 54.1 s | 49.2 s |
| 16,384 | 105.8 s | 97.9 s |
| 32,768 | 208.8 s | 193.7 s |
| 65,536 | 419.2 s | 391.3 s |

Every one of the 128 pieces gives the hash it gave before. The experts take 1.42 milliseconds a token where they
took 1.83 (83% of their products are 3-bit); the products that were not changed took 1.25 in both runs. Only the
matrix unit's way is changed: an x86 processor and a card compute as they did.

## Graphics card: what a model reads from a table by its tokens (2026-12-19)

**What it is.** Qwen4 reads rows of a large table by each token and the one or two before it, and adds what they give to its streams before its second layer (`integer_spec.Table`; on the processor, `table_step` in `forward.c`). Only the processor's core computed that step (`computes_table`), so the first stage of such a model had to be a processor: a machine with graphics cards alone (four T4s were tried on 12-16) could not be given the model at all. The card's core now computes it where it is given that layer. **It does not say so to a pool**: `computes_table` is false on a card, so the line of such a model still begins on a processor. The step has run on a real card (below); a pool whose line begins on a card has not, and a pool chooses its layout by itself, so it is said once one has.

**How the card does it.**

- **The table stays on the machine.** In Qwen4's 3-bit file it is 10.7 GiB, of which a position reads 16 rows, each from a different page. The machine finds the rows by the tokens and reads them from the file where they lie (`table.py`, the same code the processor's core uses), and a pass is handed them with its tokens: positions x the table's width, as whole numbers. Nothing of the table is on the card.
- **The step is the reference's steps in the card's own operations** (`OnCard._table_step`): the rows narrowed and through two products (a key for every stream, a value for all); each stream and its key brought to length one with their gains; the root, with its sign, of their sum of products, through the sigmoid's table, says how much of the value the stream is given; what was given, brought to length one again, summed with the same of the positions before by 8-bit weights, through the curve. It reuses the products, the normalisation and the shifts every other step on the card uses, so it runs in each of the card's ways (step by step, in passes that are kept, with its own kernels) without a way of its own.
- **What a job remembers** is what the processor's job remembers, to the byte: what the step added at the last positions (nine of them in Qwen4, on the card) and the last tokens read (on the machine). A job therefore moves between a processor and a card in the middle of a text. It is kept as it stands only, like a matrix: taken back all or none, or of a pass read to be taken back, for which it is copied first.
- **A pass that is kept** reads the rows and that memory from tensors of its own, which are filled before it is played and read back after; a pass several jobs share has each job's side by side. Positions that only fill a pass out leave nothing in what is remembered.

**Checked** (tests, on a processor standing in for the card, two of the card's ways: step by step and in kept passes, both with the kernels that read memory where it lies): the reference's scores for a text read at once, a token at a time, and in calls shorter and longer than the nine positions; the reference's streams after the table's layer; what the job remembers equal to the processor's after every call, in kind and in every number; a job handed card to card, card to processor and back; seven jobs sharing passes; positions given back. Six ways of breaking it were each seen to fail the test (the memory not written, written from positions that are not real, counted at a text's first position, not brought back from a kept pass, of several jobs not written, the last tokens not those of the position gone back to).

**On the real Qwen4 file** (Mac mini, 17:04 to 17:06, the card's core on the processor, both of those ways; `experiments/card_table_step.py --device cpu` (not published)): the token table and layers 0 and 1 held by both cores, 200 positions read in calls of 1, 1, 5, 1, 32 and 160. The streams after layer 1 and what the step remembers were equal to the processor's core's after every call, and the card's job, handed to the processor's core, read 30 positions more to the same streams. The layer with the step takes 0.51 GiB of a card, as it is said to.

**On a real card** (2026-12-20, an RTX 4070 Ti on Windows, PyTorch 2.15.0+cu132, the real Qwen4 file; the same script with `--device cuda`, once as a pool opens the core, with passes recorded, runs of small steps made one kernel each and the card's own kernels, and once with `--step-by-step`): the same 200 positions in the same calls. Both times the streams after layer 1 and what the step remembers were equal to the processor's core's after every call, and the card's job, handed to the processor's core, read 30 positions more to the same streams; the layer with the step took 0.51 GiB of the card. Three things are reached only on a card, and were: the fused shift by a column's own amount over positions x columns, a recorded pass writing what the step remembers into a tensor it also reads, and the key's product of 8,192 rows, which is not among the products a fused core checks when a layer is held. The tests' small model with a table ran on the same card as well: through the engine (the whole model, in passes and a token at a time, and the layers after the table's from the streams the processor's engine hands on), and the core's own test of the step with passes recorded and step by step. Since these runs the card's core says to a pool that it computes the step (`computes_table`).

**Not checked.** A pool whose first stage is a card has not served a request, and while `computes_table` is false on a card none is laid out: the real file ran on the card's core, given the rows by the script as the engine gives them, and the engine itself on the tests' model only. A long text (8,000 positions and more) has not been read through the step on a card. Speed is not measured. The machine's memory the table takes while its rows are read (the file's pages, up to 10.7 GiB) is counted by nobody, as on a processor; and with those pages cold, the first timing of a card that begins the model would time the disk. A job's memory counts what the step remembers (147 KB in Qwen4); the room a kept pass is said to take does not count the rows it reads: its positions x 2,048 numbers of 8 bytes (8 MB for 512 positions).

## Graphics card: layers that keep a matrix, and attention choosing the places it looks at, without the card's own kernels (2026-12-20)

**What it is.** Two steps were computed on a card only by the card's own kernels (`card_own`), which read and write what a job remembers where it lies: the steps of a layer that keeps a matrix which go position by position in a job's own order (models from Qwen3.5-4B on; 24 of that model's 32 layers), and the steps by which Qwen4's attention chooses the places it looks at once a text is past the 2,048 positions it always looks at. So a maker whose runtime compiles no kernel written by hand (Intel), or a card on which the kernels could not be made, refused every model with such a layer, and a text of Qwen4 ended there at 2,051 positions. The card's core now computes both with nothing but the library's operations (`card_matrix.py`, `card_chosen.py`), behind two switches, `Card.matrix_without_kernels` and `Card.choosing_without_kernels`, kept off until the path had run on a real card and on now. On a card that has the kernels this path is only what the core falls back to where they could not be made; on a maker with none it is the only path.

**How the card does it.**

- **The matrix's steps are the reference's, as tensors of the jobs' memories side by side** (`card_matrix`). What a position does to a matrix depends on what the one before left, so a position after another is a turn of a loop, over every job and head at once; the sums over the positions before take a pass's positions at once. Nothing is written where it lies: each function gives what a job remembers afterwards, and the core copies it back.
- **Choosing is two steps, neither of which goes a position after another** (`card_chosen`). A group's key is the sum of its positions' small keys, whole numbers added in any order. A group's score is summed exactly in floating point of 32 bits (none of 64 is asked for, which a card need not have) and put over the group's number, so that no two groups are alike and `topk` gives the same ones on any device. Looking back, the core goes over every place of the text with the places not chosen hidden: the same numbers, slower the longer the text.
- **Room.** What a pass is said to take has 64 bytes more for each number of a job's matrices of one layer and, where places are chosen, 36 bytes for each position x small query x group and 14 for each number of a job's groups' keys. They were measured on a Mac's graphics chip at the real models' sizes, not on a card.
- **What a job remembers** is what it remembers where the kernels compute these steps, and what the processor's job remembers, to the byte. So a job moves between such a card and a processor in the middle of a text, and of a group. A pass of such a job is not recorded.

**Checked** (tests, on a processor standing in for the card): the 3 steps of the matrix and the 2 of choosing against the reference on the cases the kernels' tests use. Through the core, in three ways without kernels: a model with both kinds of layer gives the reference's scores read in calls of several sizes, in passes jobs share and in two parts of the model; what a job remembers is the processor's core's to the byte at every count of tokens; a job is handed from either core to the other. A model that chooses 16 positions in groups of 4 gives the reference's scores over a text of 90, read whole, in pieces cut in the middle of a group, and a position at a time. Of 14 lines of the matrix's steps made wrong one at a time, 12 failed a test at once and one after a case was put right; the last showed something no test covered, the kernels' and the processor's among them (how many times a matrix is halved for what a position writes: 3 at most in the cases there were, where it can be 4), and the case added for it is run by the kernels' test too. Lines of choosing's steps were made wrong likewise.

**On a real card** (2026-12-20; an RTX 4070 Ti on Windows, PyTorch 2.15.0+cu132). `experiments/other-makers/ops_compared.py <Qwen3.5-4B file> --device cuda --layers 2 --without-kernels` (an unpublished experiment script): the model's first 2 layers, both of which keep a matrix; 18,321 calls of 54 kinds of operation on the card, each done again on the processor from the same numbers and compared bit for bit: none differed, and the streams after 2 layers were the processor's core's on each of five paths, the first three of which computed those layers by the library's operations. The card's tests of a layer that keeps a matrix (32, with the card's own kernels and without) and of attention choosing (9, likewise), run on the card with every operation compared so (the pytest plugin `experiments/other-makers/compared_in_tests.py`, unpublished too): 7,258,586 calls of 79 kinds of operation and 3,153,527 of 93, none differing; 79 calls of `topk` gave equal numbers in another order, which PyTorch leaves open and the core does not go by. The first run found one thing in the core: CUDA's library divides floating point by one number for all as multiplying by one over it, and the last place of a quotient differed from a processor's in 14 of 18,585 calls. The step taken from it was always the same; the core now takes that step in whole numbers, and a test holds it to asking for no such division.

**Speed, measured on the same card (2026-12-20).** The whole of Qwen3.5-4B (32 layers), each way in a process of its own, a prompt read in one call and then 30 tokens written one a call, the best of three goes, nothing else computing on the card (`experiments/card_without_kernels_time.py`, an unpublished experiment script):

| Prompt | | Read, tokens/s | Written, tokens/s |
|---|---|---|---|
| 200 tokens | the card's own kernels | 542.6 | 47.44 |
| 200 tokens | without them | 13.7 | 4.16 |
| 1,000 tokens | the card's own kernels | 536.5 | 45.24 |
| 1,000 tokens | without them | 13.3 | 4.09 |

Without the kernels a prompt takes 40 times as long to read (39.6 and 40.3) and a token 11 times as long to write (11.4 and 11.1); the tokens written are the same both ways, at both lengths. Reading goes no faster for a longer prompt on this path (13.7 and 13.3 tokens a second), as its form says: the layers that keep a matrix go a position after another, in many operations each, and no pass is recorded.

**Not checked.** No AMD or Intel card has run any of this, and the core computes nothing on their cards yet, so the speeds above are one card's. Choosing has run on the real card only in the tests' model: Qwen4's own file has not been read past 2,051 positions this way on any card. Of the real models only Qwen3.5-4B has gone through the card whole this way (the runs timed above), and there only what it wrote was compared, not every operation.

## Graphics card: a job's memory grows without lying beside what it had, and a read's room counts what the model ends in (2026-12-21)

**What happened.** On a card of 12 GiB (an RTX 4070 Ti) holding the last 18 of Qwen4-35B-A3B's 40 layers, a
prompt of 64K tokens was turned away in the middle of being read. A job's memory doubles as it reads, and at the
doubling from 32,768 positions to 65,536 the card was 66.2 MiB short: the 346.6 MiB the job had was still on the
card beside the 666.6 MiB it was to get. Whoever lays a model out counts a job's memory once, at the length it
may read; for the moment the last doubling takes, the card had to hold half as much again.

**Growing.** Where the card has room for the larger memory once but not beside the smaller, a job whose memory
lies in tensors of its own has it put aside in the host's memory while the larger is made, and brought back from
there. A job seated among others is not put aside (its place is not its own to give up) and grows as before.
What the refusal says now includes what was weighed with the smaller put aside.

Where the larger cannot be made after all (the card's memory went to another meanwhile):

- the job has again what it had, of the size it was, and the pass is refused;
- where the card has no room even for that, the job stands at nothing read and can be read again from its first
  token;
- where it has none for the memory a job starts with either, the job is gone from the card. The engine lets go
  of what it kept under the job's name (its guesses, the tokens counted for a penalty, what it had read ahead),
  and the name asked for again is a new job. Before, every later pass of that name was refused as a job with no
  room left, whatever memory the card had by then.

**What a read takes.** A card says its room by the length of text from what a read of that length takes
(`OnCard.reading_takes`): the largest pass it makes and what is kept beside passes. The core, opening a job or
growing one, also wants room for the scores of one job and for choosing its token where the part ends the model
(22.0 MiB and 7.6 MiB for this model on that card). So a card filled to its own word turned a job away as it was
opened. Both are counted now.

**Room for the pass that is made.** Before a job is opened or grows, the core keeps room for the pass the job
then needs, and it named that pass as one looking over every place the job remembers. On the core that reads and
writes a job's memory where it lies, a model that chooses the places it looks at makes a pass over the chosen and
no more, however long the text (2,052 places for this model: 282.1 MiB for 16 of its layers, by the core's sums),
and what a card says a read takes goes by that pass. A pass over 131,072 places would be 2,298.0 MiB. So with 16
layers on the card, a text of 128K tokens was read to 65,536 and refused there with 1,566.0 MiB free, where the
memory to grow into was 1,048.6 MiB. Room is kept now for the pass that is made.

**How it is checked without a card.** A stand-in card that counts its bytes is given exactly what the card says
it can hold of a model's weights and one job's memory at the model's longest length, and a text of that length
is read through, each pass compared with a card that has room to spare. With growing as it was, the read is
refused at the last doubling, short by what the job had; with a read said as it was, the job is refused as it is
opened; with both changes it reads to the end. It runs on the core whose passes are given a job's memory as
tensors and on the one that reads and writes it where it lies, with a model that looks at every place and with
one that chooses the places it looks at: with room kept for a pass over every place, the job of the choosing
model is refused at its first doubling where its memory is read where it lies. The core whose steps are one
kernel computes only on a card.

**On the card.** With growing and a read's room changed (and the pass's room not yet), the same card with the
same 18 layers read the prompt of 64,456 tokens through in 442 s and wrote after it, where it had been refused
at 603 s; the driver showed at most 10,959 MiB of the card's 12,282 in use. A prompt of 127,916 tokens, laid out
with 16 layers on the card, was the one refused at 65,536 for the pass's room; with that changed it was read through once and answered, the
first token after 1,194 s, and the driver showed at most 11,120 MiB in use. The prompt of 64,456 tokens, read again
then, took 436 s to its first token (11,144 MiB at most).

## Still unknown

- The phone's processor has been measured (`docs/measuring_on_a_phone.md` section three: the C core compiled over as it is, same hashes, 0.5B about 52 tokens per second when cold and about 37 when hot); there are no numbers at all for the phone's graphics chip yet.
- 1.5B on the MacBook, and the ranking of product methods when the machine is quiet (only 0.5B was measured, at load 4–5); each machine's threshold for "from how many positions to switch methods".
- The mini's numbers were measured at load 2 to 4; after that the mini started running other training and was not measured again.
- Graphics card batching was measured only on one card, one model (1.5B), with each job writing 64 tokens, and for 0.5B only in the table of the "Sampling" section; how seats are used when jobs come and go over time (not all arriving and leaving together), 14B, and other cards, were not measured.
- The graphics card driver borrowing system memory has been seen only on this Windows machine; whether Linux reports an error directly or also borrows was not tried.
- The cost of sampling with long text, with jobs coming and going over time, for a whole pass on the processor core, and on 14B was not measured (see the scope of the "Sampling" section).
- How long the leader waits when sharing a pass: not measured on Windows, on the card's core, or over a real local network (see "Several jobs sharing a pass: how long the leader waits").

## Sources

The scripts used for measuring and the original notes looked up are only in this work's scratch area and did not go into the repository; below are the main sources in the literature.

- Cores diverging "after the sum": arXiv 2608.13756, 2609.00363, 2609.16085.
