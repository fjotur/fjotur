[中文](measuring_on_a_phone.zh-TW.md)

# Measuring two numbers on a phone first

Before writing any program for the phone, first find out which side of the threshold this phone falls on. This page is the steps to follow, about forty minutes, with no programming needed and no port opened on the local network.

Background and thresholds: a small model guessing ahead for 14B still saves over 20% when it writes 50 words per second, saves 10% at 39 per second, and almost nothing at 30 per second; every extra 50 milliseconds of waiting on each restart turns over 20% into under 10%.

These steps **have not actually been gone through on any phone**; the apps were picked from their App Store descriptions, and I haven't installed them. Where a step differs from what is written, just note it down.

## 1. How many words per second the small model writes on this phone (about thirty minutes)

Two numbers are wanted: the speed at the start (cold), and the speed after running continuously for twenty minutes (hot). Guessing ahead is a continuous load, so the latter is what counts.

Preparation:

- Plug the phone into a charger (it will also be plugged in when it really acts as the guesser later). Note whether it has a case on.
- Turn off Low Power Mode (Settings → Battery); Low Power Mode slows it down.
- The phone needs at least 2 GB of free space.

Which app to install (pick one; doing both is better, because the engines differ):

| App | Engine | Why it was picked |
|---|---|---|
| On Device LLM | MLX | The same engine family as the one we use on the Mac; its description says it has built-in speed tests (words per second, time to first word, memory, heat) |
| PocketPal AI | llama.cpp | Open source; has a built-in speed test; models can be chosen from Hugging Face |

Model: choose a **Qwen 0.5B-class, 4-bit** one (with `Qwen2.5-0.5B` or `Qwen3-0.6B` in the name, and `4bit` or `Q4`). The file is about 300 to 500 MB. This phone has 4 GB of memory, of which an app can use only about 2 GB, so **don't choose 3B or larger**, or the system will close it. If there is time to spare, also measure a 1.5B-class one (about 1 GB).

How to measure:

1. Right after installing, while the phone is cool, run the app's built-in speed test, or ask it a question that needs a long answer (for example "write a 500-word essay on why seawater is salty"). Note the words per second it shows (the generation or decode tokens per second, not the prompt one). Do it three times.
2. Then **don't stop**: keep asking the same long question, asking again as soon as the answer ends, for twenty minutes. Keep the screen on and the app in the foreground.
3. At minutes 5, 10, 15 and 20, note the words per second of the answer at that moment.
4. Note how warm the phone feels (not hot, warm, hot), and whether the app was closed partway or became very sluggish.

## 2. Round trip time from the phone to this Mac (about five minutes, mostly done by me)

You only need to do one thing: **tell me the phone's address on the home Wi-Fi** (Settings → Wi-Fi → tap the ⓘ to the right of the network it is connected to → the "IP Address" line, something like `192.168.x.x`).

I will measure round trip times to it from the Mac, for a minute each in two situations:

- The phone's screen on, staying in the app from step one (the situation when it acts as the guesser later).
- After the phone's screen has been off for a minute (to see how much power saving adds to the latency).

Please place the phone in these two situations while I measure; I'll say when to switch. If it can't be measured (the phone doesn't respond), install a latency tool on the phone instead and measure to the Mac's address.

## 3. What to tell me

Just fill this in:

```
App and version:
Model (full name):
iOS version:
Case: yes / no
Cold, three times:    /    /    (words per second)
Minute 5:
Minute 10:
Minute 15:
Minute 20:
Temperature and anything else:
The phone's IP address:
```

## 4. How to read the results

Go by the speed at **minutes 15 to 20**:

| Per second once hot | Meaning | Next |
|---|---|---|
| 50 words or more | As a device guessing ahead it still gives about a 20% benefit | Worth writing the Swift device; install Xcode first, and try the handshake on the phone |
| 30 to 50 | A benefit of around 10%, gone as soon as latency is high | Decide after seeing the latency from step two; only consider it under 10 milliseconds |
| Under 30 | No benefit as a guesser (it won't slow things down either) | This phone acts as "the one asking" for now; the computing roles wait for another approach or another phone |

Whichever cell it falls in, the phone can act as the one asking; what holds that side up is that the HTTP entrance needs encryption first, and whether to open a port on the local network, which has nothing to do with how fast the phone is.

## What this page doesn't cover

- How many positions the chosen words differ at when the phone and the Mac use the same weights. That needs our own test program installed on the phone (requiring Xcode and Apple ID signing). It was done later, in "Measuring with our own kernel" below: they differ at none, the hashes are the same.
- Whether it can still compute with the screen off, in the background. iOS's current rules say no; this page measures only the foreground.

## 3. Measuring with our own kernel (no other app installed; needs Xcode)

2026-11-29. The previous two sections use ready-made apps, and what they measure is someone else's engine. This section puts the whole-number engine's processor kernel on the phone, measures its own speed, and confirms that what the phone computes is bit-identical to other devices.

**The phone has no Python, so two more things were made (both already checked on the Mac)**

- **A model file laid out in advance** (`engines/whole/image.py`, `image_open` in `forward.c`): "how the model is laid out in memory" used to be done by Python. Now it can be laid out on a machine that has Python and written to a file; the C side maps the file into memory and can use it, with no loading program needed. 0.5B laid out is 1,077 MiB, written in 0.2 seconds. The file is written in the C structures of the machine that wrote it, so it is only for the same kind of processor (for a 64-bit Arm phone, written on a 64-bit Arm Mac); the header carries the size of the structures, and a mismatch is refused with the reason.
- **A check that runs on the phone** (`phone/check.c`): a small piece of C without Python. It opens the model file, reads a fixed 300 words, then writes 48 words one by one, and prints three hashes and the times. The hashes are worked out the same way as in the other devices' reports.

**Checked on the Mac** (compiled as an ordinary program, not through Python)

- 0.5B: the three hashes are `d48d43aa9742`, `4db785b0474f`, `17c38865f19f`, the same as recorded by the processor kernel and the graphics card kernel on every machine. These three are what the phone should show.
- Tests (run by the merge gate): files laid out by every kind of multiplication compute the same as loading directly; broken files (incomplete, not this kind of file, different structure size, different version) are each refused with the reason; the check program's three hashes are the same as those computed from the loaded model.
- The same C also builds for Arm Linux (never run), so this path isn't only for this phone.

**The phone app's shell** (`phone/app/`)

One screen: shows how big the model file is, how many cores, how much memory, and how much space the phone has left; press "Once" to run one round, and "For 20 minutes" to run continuously; "Join" puts the phone to work for the pool instead. Each round first records the temperature the phone reports, the battery level, whether it is plugged in, and whether it is in Low Power Mode, then prints the check program's report; the report is also written to the app's own folder (`Documents/report.txt`). The model file is not put in the app, but copied over a cable into the same folder (`Documents/model.img`). It can also be started with launch arguments (`once`, `minutes 20`, or `join`), so a Mac connected by cable can start it without anyone tapping.

The Xcode project file is written by hand (one target, nine source files), without a generator. Who signs it is up to each person and is not put in version control: `Signing.xcconfig` only includes the `Local.xcconfig` beside it, which isn't in version control, and holds one line, `DEVELOPMENT_TEAM = <your own ten characters>`.

**How to install and run it**

1. Connect the phone to the Mac with a cable, trust this computer, and turn on Developer Mode (Settings → Privacy & Security → Developer Mode, which restarts the phone).
2. On the Mac's screen, open `phone/app/WholeCheck.xcodeproj` in Xcode, choose the phone, and press Run. **Signing uses the login keychain, which a session connected remotely (SSH) can't do**, so this step needs a person at the screen to press it; don't change the Team drop-down in Xcode, or the signing identity gets written into the project file. An app installed with a free account needs to be run again after seven days.
3. The rest can be done from the command line (a remote connection works too; the phone has to be unlocked with the screen on):

       xcrun devicectl device copy to   --device <phone> --domain-type appDataContainer --domain-identifier com.fjotur.wholecheck --source 0.5B.img --destination Documents/model.img
       xcrun devicectl device process launch --device <phone> --terminate-existing com.fjotur.wholecheck minutes 20
       xcrun devicectl device copy from --device <phone> --domain-type appDataContainer --domain-identifier com.fjotur.wholecheck --source Documents/report.txt --destination report.txt

**Measured on the phone** (2026-11-29; a phone with 6 cores and 3,684 MiB of memory, plugged in to charge, battery at 100%, Low Power Mode off; 0.5B, model file 1,077 MiB; the reports the phone printed, as they were, are in `results/phone/` (not published))

- **It computes the same**: the three hashes are `d48d43aa9742`, `4db785b0474f`, `17c38865f19f`, the same as every other device. In 20 minutes of continuous running it did 107 rounds, and every round, with 2 threads and with 6 threads, was the same, including when the phone was hot.
- **When cool** (the phone reported cool, one round only):

  | Threads | Reading 300 words | Writing one by one (fastest / median / slowest) |
  | --- | --- | --- |
  | 2 | 834 ms | 18.1 / 19.4 / 29.9 ms per word (median about 52 words per second) |
  | 6 | 588 ms | 20.3 / 23.7 / 38.4 ms per word |

- **Running continuously for 20 minutes**: after one minute the phone reported hot, and stayed hot from then on. The table below is the median of each stretch's rounds.

  | Minutes | 2 threads: read 300 | 2 threads: write one word | 6 threads: read 300 | 6 threads: write one word |
  | --- | --- | --- | --- | --- |
  | 0–1 (warm) | 995 ms | 20.6 ms | 544 ms | 19.6 ms |
  | 1–6 | About 1,220 ms | 25.9 ms | About 625 ms | 24.3 ms |
  | 6–10 | About 1,360 ms | About 30 ms | About 790 ms | About 26 ms |
  | 10–15 | 1,365 ms | 31.2 ms | 829 ms | 26.3 ms |
  | 15–20 | 1,400 ms | 35.5 ms | 913 ms | 26.9 ms |

- **How to read it** (each thread count compared with itself; "cold" uses the minute 0–1 row, the median of seven rounds):
  - Writing words: 2 threads slowed from 20.6 ms to 35.5 ms (1.7 times); 6 threads from 19.6 ms to 26.9 ms (1.4 times).
  - While the phone isn't hot yet, 2 and 6 threads write about the same (about 20 ms, about 50 words per second; in the single-round run 2 was faster, in the seven-round median 6 was faster, so neither clearly wins). Once hot, 6 threads is clearly better, steady at about 37 words per second. My guess is that the fast cores are slowed down more than the slow cores; this wasn't checked separately.
  - Reading a passage (many positions computed together) is faster with 6 threads at any time.
  - So on this phone, always using all the cores loses nothing; using only the fast cores loses once it is hot.
- **By the table in section four**: going by minutes 15 to 20, this phone with our own kernel does about 37 words per second (6 threads), which falls in the "30 to 50" cell: as a device guessing ahead it gives a benefit of around 10%, gone as soon as latency is high. These are the whole-number engine's numbers; other engines (the two apps in section one) were not measured on the same phone.
- For comparison (not a strict comparison): the same check program running **1.5B** with 2 threads on the Mac mini writes one word in 19.9 ms (that machine had other work at the time). That is, this phone running 0.5B when cold is about the same as the Mac mini running 1.5B on two cores.

**1.5B not measured: not enough space on the phone**

1.5B laid out is 3,175 MiB (on the Mac, the same check program confirmed the hashes are `e744da813cd1`, `9c08aab33cd2`, `5d164ca24673`). This phone had only about 1.5 GB left at the time: both copies broke off at around 1.5 GB, with a no-space error (POSIX 28). So whether "a 3.2 GB model file mapped into memory on a phone with 3.7 GB of memory can run" is still unknown; the phone first needs about 4 GB cleared.

Pitfalls hit, noted down:

- `devicectl` can't ask how much space the phone has left, so there is no way to check before copying a large file. The app now shows the remaining space on screen and in the report (this change was added after measuring and hasn't been run on the phone yet).
- Once the space is full, the half-copied file left behind can't be overwritten with another file (even opening a file says there is no space), and `devicectl` has no command to delete files. The fix is to copy an **empty folder** to `Documents` with `--remove-existing-content true`, which empties the whole folder.
- Reading back the report got the previous round's report (which already said "done"). The app now replaces the report file first thing (also not yet run on the phone).
- The app can't be started while the phone's screen is locked (it reports Locked). While running, the app keeps the screen on, but once done it leaves it alone.

**Not done yet**

- 1.5B on the phone (see above).
- Numbers without the charger and with Low Power Mode on.
- The phone joining the pool: done; this phone has acted in the pool as a helper, served alone, and been the one that only guesses (see the "Phones" section of [joining.md](joining.md)). iOS only lets apps in the foreground compute, so it will be a device "on a charging stand, with the screen on".

## 5. What each role in the pool is worth for a phone (method and rehearsal; not measured on this phone)

2026-11-29. Section three and [joining.md](joining.md) showed that a phone **can** do it: serve alone, act as a helper, be used for rereading, guess ahead. This section asks which of them is **worth it**. The method is settled and rehearsed on the Mac; the step of measuring properly on the phone didn't get done, for the reason at the end.

**Method**

One front per role, using `asked_for_a_while.py` (an unpublished experiment script) to keep asking (at most 120 words per question, 80 for the 14B stretch; temperature 0), recording words per second minute by minute:

| Role | How it is arranged | Compared with what |
|---|---|---|
| Serving alone | Only the phone, one request at a time, ten minutes (from cool to hot) | The numbers from the phone running by itself in section three |
| Helper | The Mac's whole-number device plus the phone, two requests at once | Only the Mac's device, likewise two at once |
| Checker | As above, `--check-share 1`, one at a time | How many words per second the phone rereads, against how many the main line writes per second |
| Guesser | The main line is a larger model, the phone guesses with 0.5B; in the same front, requests "with guessing" (batch) and "without guessing" are asked in turn, swapping which kind goes first each round | The two kinds of request over the same period, under the same load |

The baseline machine mustn't be held back: the Mac's device uses the thread settings it normally serves with. The machine is shared, so the load at the time is recorded for every stretch.

**For the guesser, work it out before measuring.** Guessing ahead only helps if the guessing machine **writes faster than the main line**. Once hot, this phone writes 0.5B at about 27 milliseconds per word; this Mac writes 1.5B at about 10 milliseconds and 14B at about 75 milliseconds. So the phone guessing for this Mac's 1.5B can't help (in the rehearsal it was measured 11% slower instead), and only guessing for 14B might.

**Rehearsal** (the Swift device program standing in for the phone on this Mac, limited to 1 thread, writing 0.5B alone at about 77 words per second; the Mac's load at the time was 3 to 7, and the stand-in competed with the main line for the same processor. **These are not the phone's numbers**; they show the mechanism and the order of magnitude)

| Role | Measured | How to read it |
|---|---|---|
| Main line alone (Mac writing 0.5B) | One at a time: 289 words per second; two at once: 278 | A processor kernel computes one thing at a time, so two at once gives no more |
| Helper | The pool in total 256 words per second, **no increase** | The stand-in wrote 111 times, 2,381 words in all, and its longest run was thrown away after 30 words; not one 120-word answer was finished by it (whether it finished a few very short answers first, the records can't tell) |
| Checker | In 45 seconds the main line wrote 114 answers (11,821 words); the stand-in did 114 rereads, reading 16,078 words in 45.8 seconds (351 words per second); before stopping, the front printed "agree 111", with no disagreement | **Just at full load**: a reread has to read the question as well, so it reads 1.36 times the words the main line wrote; the stand-in hardly stopped in the 45 seconds |
| Guesser, main line 1.5B | Without guessing 98.7 words per second, with guessing 87.8 (**11% slower**) | As worked out above |
| Guesser, main line 14B | Without guessing 13.3 words per second, with guessing 17.2 (**29% faster**), and the text was the same both ways for all 16 questions | The stand-in writes 0.5B at about 18 milliseconds per word, the main line at 75 milliseconds |

**What the rehearsal shows**

- **A slow device as helper writes for nothing when the queue is short.** The way the front uses helpers (`jobs.py`) is: a request in the queue first gets a copy written on a helper, and the main line also writes it itself when free; the copy is taken only if it is finished in full before the main line starts writing that request. When the main line is several times faster and only one or two are queued ahead, copies almost never make it in time. **This was dealt with later; see "Helpers writing for nothing: what changed" below.**
- **Rereading looks like the best value role for a weak device** (this is a lead, not yet measured). Reading many positions computed together is much faster than writing one by one: on this phone running by itself, once hot, reading 300 words took about 0.9 seconds (around 330 per second), about the same as the stand-in's 351 per second. Rereading an answer reads 1.36 times the words the main line wrote (including the question), so reading 330 words per second roughly keeps up with a main line writing 240 words per second: 80% to 90% of this Mac writing 0.5B, **not all of it**; only spot checks (`--check-share` under 1) can keep up. Not actually checked on the phone; the phone can only hold 0.5B, so this also only holds for 0.5B answers.
- **Guessing ahead only helps for combinations where "the main line is much slower than the phone".** Guessing for 14B, the stand-in brought 29%; a real phone once hot is slower than the stand-in (27 against 18 milliseconds), so the benefit would be somewhat smaller; not measured.
- 14B on this Mac needed 26.8 GiB (the weights plus a second copy laid out for computing fast; without that copy, since 2026-11-30, it is 13.77 GiB). With the device's memory limit at 30 GiB the front said it couldn't fit however it was cut, and only at 36 GiB could it be placed; once placed, the front said it counted 27.18 GiB. The reason 30 didn't work: when laying things out, each device counts only 90% of its memory (`headroom` in `place.py`), and 90% of 30 GiB is 27.0, slightly less than 27.18.

**Why it didn't get measured on the phone**

This phone's 64 GB of storage had only about 1 GB left. The laid-out 0.5B file is 1.05 GB: putting it in brought the space to zero, and the new version of the app couldn't be installed (installing needed 0.7 MB, and the phone reported 0 available). The machine's owner couldn't clear space and plans to get a new phone, so the proper measurement is left for the next one. What this phone taught: **the first limit a weak device hits may be storage, not compute**.

When the next phone comes:

- The order is to install the app first, then put the model on (the other way round fills the space and the app can't be installed); `devicectl` can't ask for the remaining space, but the app's screen and records show it.
- The connection goes over the tailnet instead (decided on 2026-11-30, see the "Phones" section of [joining.md](joining.md)): the meeting point is no longer opened to the local network for the phone; this path hasn't been run on a phone yet.
- The app already records temperature changes in its records (one entry a minute), and the device's records note how many words each read covered; both have only been compiled, not yet run on a phone.
- If there is enough storage, first try whether 1.5B (1.66 GiB laid out now) fits, and whether it runs mapped into memory; a processor with a matrix unit needs a separate file laid out for it (the current file is laid out for processors without that unit).

**Helpers writing for nothing: what changed** (2026-11-29, later the same day)

The rule used not to look at speed: whenever a request was queued and a helper had a free place, it started a copy. It was changed so that a helper's threshold for starting a copy follows how many times slower than the main line it is (`patience` in `dispatch.HelpTheWaiting`, the front's `--copy-patience`, default 2): a helper s times slower starts copies only for requests where "the number queued ahead divided by the main line's number of places, plus 1 (the one being written counts as a whole one)" is at least s / 2. That is:

- A helper less than twice as slow as the main line behaves exactly as before;
- One four times slower needs one or more queued ahead, and one eight times slower (this phone against this Mac) needs three or more.

The guarantee "never later than the main line alone" is not affected: starting fewer copies can't make any request start later. What is given up are the copies where "a very short answer happens to get finished".

**How the constant was chosen.** The simulator (`hedging_patience` in `fjotur_sim`, results in `results/sim/hedging_patience.json` (not published)) swept helpers 1 to 8 times slower, loads from 30% to 90%, and two distributions of job length, comparing three approaches: start at once, start only once enough are queued ahead (patience), and start only once the request has waited long enough (as I recall, the usual restraint for hedged requests; this is from memory, and I didn't go back to find the source this time). What it shows:

- No approach made any job later.
- "Start once enough are queued" and "start once it has waited long enough" save about as much wasted work and keep about as much benefit, the former slightly better, and it needs no timing; so the former was adopted.
- With a helper eight times slower and job lengths distributed like an exponential: starting at once is on average only 3% faster at 30% load, while the helper spends 8% of its time writing; patience 2 brings the helper's busy time down to 0.4% (and the benefit goes too); at 90% load the average is 33% faster against 31%, with the helper busy 75% against 55%.
- **The cost has to be stated clearly**: when job lengths vary a lot (a long tail), "starting at once" with a slow helper is actually very useful, cutting the average time by 30% at 30% load (short jobs stuck behind long ones get rescued by the helper); patience 2 keeps only 17%. So this flag is a trade-off, not free: when the helper's time is worth nothing (a plugged-in desktop), set it to 0 (start at once); when it is worth something (a phone that heats up and eats its battery), keep it. For now it is one value for all, not settable per device; so the default of 2 also makes slow desktops start fewer copies (see [joining.md](joining.md)).
- **The threshold is too high when the main line has several places.** The threshold is multiplied by the main line's number of places, which assumes the more places, the faster the queue moves; when a processor is the main line, more places don't write more, and the queue doesn't actually move faster, so the threshold is about "number of places" times too high. This only means fewer copies are started (it makes no one later), but gives up benefit. All the tests and reruns used one place; not fixed.

The counterpart in the literature: with two servers of different speeds, using the slow one only when the queue goes over a threshold is the shape of the optimal policy (Lin and Kumar, 1984; that is about giving the job to the slow one, not starting copies, so what is borrowed is the shape, not the values). MapReduce's LATE doesn't put backup tasks on slow nodes, and Mantri starts a new copy only when it is likely to finish first (the details of these two were read from secondary sources, not checked against the originals).

**Rerun on this Mac with the stand-in** (again the stand-in, on the same processor, load 2 to 9, looking only at the mechanism):

| Arrangement | Copies started | Used | Thrown away | Stand-in's time spent writing |
|---|---|---|---|---|
| 2 at once, old way (`--copy-patience 0`) | 110 | 7 | 103 | 45.1 seconds out of 45 |
| 2 at once, new way | 0 | 0 | 0 | 0 |
| 8 at once, old way | 29 | 24 | 5 | 47.9 seconds |
| 8 at once, new way | 29 | 26 | 3 | 47.1 seconds |

- Writing for nothing with a short queue is gone; with a long queue copies are still started, and most get used: with 8 at once the pool in total did 298 words per second, against 258 with only the main line.
- The front's estimate that "the stand-in is 4.1 times slower than the main line" (worked out from each measuring its own time) is close to the measured 3.75 times (289 against 77 words per second). Once a phone is hot this factor grows by another 1.4 to 1.7 times, which the front won't know; the factor is worked out once, when laying things out.
- What was written earlier, "a copy never won once", is wrong: under the old way 7 of 110 were used (very short answers). The new way gives up these 7.
- The front now prints the copy numbers from time to time (`COPIES of … started, used, thrown away`), and the layout description also says how many have to be queued before each slow helper starts a copy. Before, nothing reported the wasted writing, so it was never seen.

Fixed along the way: with 8 requests at once, one connection was reset outright (the same with only the main line and no helper). The cause was that the library the HTTP entrance uses lets only 5 connections queue to be accepted by default; it was changed to 256, and a test with 48 people asking at once was added.

**A second main line: giving batch work straight to helpers** (2026-11-29, later still)

A copy only saves one request's waiting; to make two devices together write more, the helper has to write a request by itself and the main line not write it. That request might then finish later than the main line alone would, so it is only done for **batch requests** (decided on 11-24: interactive requests keep "every one no later than the main line alone", and batch work keeps "on average no slower than the main line alone"); interactive requests still only get copies, and not one is given away.

The rule (`give_margin` in `dispatch.HelpTheWaiting`, the front's `--give-batch`, default 1.5, 0 means none are given): a helper s times slower is given a batch request only when "the number queued ahead divided by the main line's number of places, plus 2 (the one being written and itself)" is at least 1.5 s; a helper with a free place first looks for one it can be given, and starts a copy only if there is none. That is:

- A helper as fast as the main line: any queued batch request can be given to it, and the two machines each write their own;
- Twice as slow: one has to be queued ahead; four times slower: four; eight times slower (this phone against this Mac): ten.

**Where the 1.5 in the threshold comes from.** The simulator (`hedging_give`, results in `results/sim/hedging_give.json` (not published); half interactive, half batch, helpers 1 to 8 times slower, loads from 30% to over full):

- Not a single interactive request became later in any cell.
- With a margin of 1 (giving when it is expected to be just not late), a helper twice as slow made over 10% of batch jobs later at low load, and the average was also worse than only starting copies. With 1.5, the batch jobs' average was no worse than only starting copies in every cell, and fewer than 0.6% became later.
- The benefit is clearest at high load with a helper not too slow: with a helper four times slower at 90% load, the batch jobs' average time is 0.42 of a single machine's (0.48 with only copies); with a helper of equal speed at 60% load, 0.46 against 0.52. At low load there is almost no difference (there isn't much queuing anyway). Copies already got most of the benefit, so this is "somewhat better", not double.

**Run on this Mac with the stand-in** (same processor, looking only at the mechanism; 8 batch requests at once):

| Arrangement | Given to the stand-in to write | Copies | Pool in total |
|---|---|---|---|
| Main line only | – | – | 285 words per second |
| Copies only (`--give-batch 0`) | – | 29, 24 used | 295 |
| Given to the helper | 28, all 28 finished | 2 (both thrown away) | 303 |

**Found and fixed along the way: requests fail when a helper comes or goes while busy.** Making the stand-in disappear partway through writing (8 requests at once): 13 to 14 requests failed (HTTP 500, the main line reporting "no free place"). This has nothing to do with giving to helpers; it happens with copies only too, and is a problem that was already there: when a helper came or went, the front switched to a new queue, and both the new and old queues treated the main line's only place as their own. Changed to: when the main line hasn't changed and only helpers come and go, the existing queue keeps being used, and only the list of helpers is replaced (`JobQueue.set_helpers`). After the fix, the same situation had 0 failures; the request the stand-in was halfway through writing was taken over by the front and finished on the main line. Devices like phones coming and going is normal, so this item matters more than the two above.

**Limits**

- Answers a helper writes by itself are not checked by rereading (now only helpers reread; the main line doesn't).
- For a request given away, when the helper's connection drops partway through writing, the front takes over, rereads the part already written and carries on writing on the main line (seen once in the rehearsal, successfully). When a helper **refuses to write from the start** (no free place, that chunk no longer there), nothing of the request has been handed over yet, so it goes back to its original place in the queue, is written by the main line, and is not given to any helper after that. Only when a helper reports an error itself **after writing a few words** does the error go straight back to the asker: before this, no request ever failed because of a helper (if a copy broke, the main line answered anyway), and now batch requests do in this one case.
- How many times slower is still worked out once, when laying things out, and once hot a phone is slower than the front thinks; the 1.5 margin covers only part of it (this phone once hot is 1.4 to 1.7 times slower).
- When the main line has several places, both thresholds are too high (for the reason given in the previous part).
- All of this has only been checked with the stand-in on the same machine, not measured on two real machines for how much more they write together.
