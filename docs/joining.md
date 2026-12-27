[中文](joining.zh-TW.md)

# Letting devices join, letting people use them

This page is about "how to get things running". A machine normally only needs its host agent (Fjotur's host), which `fjotur pool create` or `fjotur join` keeps running and which starts the programs below; how it works is in [host.md](host.md). What follows is how to start them by hand. To write a device yourself in another language, the connection format is in [wire.md](wire.md).

## Which programs there are

| Program | What it does | Where it runs |
| --- | --- | --- |
| `python -m fjotur.front` | The front: opens the meeting point and waits for devices, measures, places, runs the queue, takes HTTP requests | One machine (the one that coordinates) |
| `python -m fjotur.serve` | The device process: holds the model, does the computing | Every machine that contributes |

Both programs take their secrets from environment variables, with no defaults; without them they don't start:

- `FJOTUR_SECRET`: the secret shared between the devices and the front. It is not needed where each machine comes in with a credential of its own (`serve --credential-file`, `front --members`).
- `FJOTUR_KEY`: the key a caller of the HTTP entrance has to bring (only the front needs it).

## The front

```bash
FJOTUR_SECRET=… FJOTUR_KEY=… uv run --group mlx python -m fjotur.front --model mlx-community/Qwen2.5-1.5B-Instruct-4bit --layers 28 --device mini --device laptop --meet-port 47301 --http-port 47302
```

- After it prints `MEETING <port>`, devices can come; each time one comes it prints `CAME <name>`; once all are there and placement is done it prints `PLACED …` and `READY <port>`.
- By default both ports listen only on the local address.
- To encrypt the HTTP entrance, add `--http-cert <certificate file> --http-key <private key file>`; it is then HTTPS (it prints `ENTRY is HTTPS`). To let the entrance listen on an address other than the local one (`--http-bind`, `--allow-non-loopback`), a certificate is required, and without one it doesn't start: unencrypted, the key and the content would cross the network in plain text.
- Devices that come to the meeting point hand work to each other through the meeting point, so a model that fits on none of them can be cut between them. With `--whole-only` it only puts the model whole on one machine (the others as helpers), and refuses if it doesn't fit.
- The front holds no model itself, but it needs that model's tokenizer to turn text into token numbers.

Every few seconds (`--look-every`) the front checks whether the named devices are there. When a device leaves or comes back, it rearranges the model over the ones still there and prints `LEFT`, `CAME`, `PLACED`; when all are gone or the rest can't hold it, it prints `CANNOT SERVE`, and requests are refused until devices come back. Requests being done on a device when it leaves fail; later requests use the new arrangement.

On the same home network, without Tailscale (since 2026-12-03; the default since 2026-12-09): `fjotur pool create` and `fjotur setup` with no options use the local network; to use Tailscale add `--network tailnet`. Pools created earlier follow what their settings file says, and one whose settings file says nothing counts as tailnet. The meeting point listens on every address of this machine, but connections not from the local network segment (private addresses, link-local addresses) are closed before anything is read; the invite holds the driver's name on the local network (on a Mac, the local hostname under "System Settings → General → Sharing" plus `.local`), and the other machines have the system resolve the name to the current address on every connection, so it is still found when the router changes the address; a driver on Windows or Linux puts its IP there instead. A Mac as driver with Windows as a member has been tested, and so has a Mac as a member (since 2026-12-10: the host runs inside Fjotur.app, which macOS's local network permission lets connect once the owner allows it); Windows as driver hasn't been tried. Details and experiments are in [home-network.md](home-network.md).

A device slowing down (since 2026-12-03): a device is measured only once, when it joins. After that, if another program runs on the same machine (for example the shared Mac mini training), it gets slower while serving, and the whole line slows with it. The owner using their own computer is not this case; that makes it step aside (see [host.md](host.md)). The front watches how long the main line takes to write each word, looking only at the periods when the main line has one request, because writing several at once is slower anyway. The baseline it compares against is the speed this arrangement predicted; if it actually writes faster than predicted at first, the actual speed is used instead; if it is slower than predicted from the start, that is not taken as normal. The longer the prompt, the more positions each word has to look back over, so it writes slower anyway; so each stretch is grouped by the position its words are written at: up to 1,024 is one group, then one group for each doubling, and each stretch is compared only with its own group. The first group's baseline is as described above; the later groups' baseline is the speed first seen in that group, because the prediction was measured with short probes. A stretch is counted every 60 seconds; stretches with too few words, or with the words crowded into a few seconds, don't count, and only when two counted stretches in a row are 1.5 times slower or more does the line count as slowed down.

Finding which machine slowed down: if the model is whole on one machine, it is that one. When it is cut over several, what is compared is each machine's own time for one pass, measured on the device's own clock and before handing on, so it doesn't include the network. That time is compared with its time when first seen in the same group, and the one that has grown the most, and by at least 1.3 times, is it. What is compared is what it actually did, not what measurement predicted it should take: a prediction may be far off for one machine from the start, so that machine would always look slowest, and the one really slowing down would be let off (when measuring 27B on 2026-12-04, the graphics card's prediction was three times too fast, the Mac mini was fully taken by another program, and the front judged the card to have slowed down). If every machine is as fast as before, what slowed down is the path between devices, and rearranging won't help, so the front prints `SLOWER LINE …` and leaves the arrangement alone. Once it has found which machine, it first checks whether that machine was also doing other work of ours during that time (another model's requests, measuring and so on); if that work took more than a tenth of the time, the slowness is our own doing, the machine hasn't slowed down, and the front only prints a line saying so, without counting it against the machine. Otherwise the front prints `SLOWER <device>: …`, and for the next 10 minutes arranges as though that machine were that many times slower, letting placement decide whether to move; if it moves it prints `PLACED …`, and if there is no faster arrangement it prints `laid out as before`. While the main line still has requests being written it doesn't move at once, but prints `laid out again once no job is being written`, and rearranges only after the requests in hand are written and none is being written, because the layers under a request being written can't be swapped out. The measured numbers themselves are not changed, nor written into `--capabilities-file`. When the time is up it prints `FORGIVEN <device>` and arranges again by what was originally measured; if it slows down again within an hour of being forgiven, the next time counts twice as long, up to 80 minutes, so that the model isn't moved away as soon as the machine gets hot, moved back when it cools, then moved again when it heats up. After moving a model because one machine slowed down, it won't move a second time for slowing down within 10 minutes. When several models share devices, one machine slowing down counts for every model. The state file `fjotur pool` reads has `slower`, listing the devices currently treated as slower.

Not done yet: it doesn't look when the main line writes several requests at once; on a cut line running several jobs at once, it doesn't look at each machine's own time; the machine with the small model that guesses is not watched separately. When the model is whole on one machine, it can't tell whether that machine slowed down or its network to the front did; both are counted against that machine. When another device on the same machine (for example the PC's processor as a helper with the graphics card as main line) is busy, it also looks like that machine slowed down, because that is another process's record, not visible here. A stretch needs 16 words to count, so a model that normally takes nearly 2 seconds per word wouldn't show even a twofold slowdown. If the main line always has requests being written, the rearrangement waits forever. Forgiving goes by time only, without measuring once first to confirm it really recovered; a long training run makes the model move away and back once each, with longer and longer gaps after that.

Letting a small model guess first: add `--guesser <small model's weights> --guesser-layers <number of layers>` to the front, and the devices' `--weights` also have to list that small model (devices that don't list it serve as usual, they just don't guess).
A request has to carry `"kind": "batch"` for guessing to be used. The front prints which machine the small model is on and in which way; it also says when it was put on but isn't being used.

Taking devices that weren't named: add `--anyone` to the front (no `--device` needs to be given; those given are still waited for first). Devices that come with the secret are all measured and put into the arrangement; with no devices, requests are clearly refused.
**This lets anyone holding the secret change everyone's arrangement**, so give the secret only to trusted devices. A name belongs to only one device process at a time: a second one reporting the same name is turned away,
the front prints `TURNED AWAY …` and that device prints `CANNOT JOIN: …`; the name `front` can't be used, and names may only contain letters, digits, dots, hyphens and underscores.

When the device writing an answer leaves partway through: the front checks at once, rearranges, rereads the part already written on the new arrangement and carries on writing (at temperature 0 the text is usually the same as if nothing had happened; the exception is a position after the takeover point where two words have exactly the same score, where it may pick the other one), and the request is usually answered in full, with a pause in between (measured at 1 to 2 seconds when the device taking over already had the model loaded; if it has to wait for a device to come back, it is the time until it comes back). When it can't carry on: three disconnects in a row, no arrangement within the waiting time, or the device taking over computes differently from the original; then it fails as before and says why. The asking side gets an error, not a finished answer: a whole answer returns 503 with error code `interrupted`, `interrupted` gives the reason and which machines their owners took back, and `written` is the part already written; a stream ends with an error event carrying the same content, without sending `[DONE]`. Previously this returned 200 with `finish_reason` set to `length`, and clients took the half answer for a complete answer that reached the limit; OpenAI's clients retry on their own when they get 503. The host's asking (`ask_model`) still takes the part already written, with `finish_reason` set to `interrupted`. When no device had room for the request for as long as it may wait (say a card that cannot remember more positions than it has read), the error code is `no_room` instead, and `interrupted.no_room` gives, as far as the device said, how many positions it was to remember and how many tokens it had read (`{"positions": 4096, "read": 2048}`, either `null` when not said); the message is the device's own words without its name, and Anthropic's and the Responses format carry the same message with their overload codes. For a request that was carried on, the front prints `CARRIED …`. `--carry-wait` is how many seconds to wait at most; 0 turns it off.

Serving several models at once: add `--also <weights>:<number of layers>` to the front (can be repeated), and the devices' `--weights` have to list every model they are willing to load. Models take space in order, the later ones taking what the earlier ones left; a request names which one it wants with `"model"`. Two models landing on the same device slow each other down (measured: the small one slowed to under a third).

Spot-checking answers: add `--check-share 0.1` to the front (0 to 1, no checking by default). An answer that is picked is reread by a helper after it has been handed over; when the two machines pick different words the front prints `CHECKED …`, and prints the running total from time to time (`CHECKS … so far`). This only says the two machines differ, not which is wrong, and the front doesn't kick a device out because of it. Without a helper it can't check, and the front says so.

Helpers' copies: for requests in the queue, a helper writes a copy first, and if it finishes before the main line gets to the request, the copy is used. A slow helper can't finish when the queue is short, so by default (`--copy-patience 2`) the front lets a helper s times slower than the main line start copies only for requests with at least s / 2 − 1 queued ahead of them (one eight times slower needs three queued; one less than twice as slow works as before); 0 means copies are started however slow. This default applies to every helper, a plugged-in desktop included: among the machines this project has measured, the PC's processor writes five to six times slower than the Mac mini, so as the Mac mini's helper it now needs two queued ahead before starting a copy; the PC's graphics card is less than twice as slow and is not affected. The front prints `COPIES of …` from time to time: how many were started, used and thrown away. The trade-offs and the basis for them are at the end of section five of [measuring_on_a_phone.md](measuring_on_a_phone.md).

Giving batch requests to helpers: a request marked batch, when the queue is long enough that giving it to a helper is not expected to finish later than waiting for the main line, is written by a helper directly and not by the main line (`--give-batch 1.5`, the default; 0 means none are given). A helper as fast as the main line is a second main line; one s times slower needs 1.5 s − 2 queued ahead. Interactive requests are never given away. The front prints `GIVEN to helpers …` from time to time, and every time it lays things out it also writes each helper's two thresholds. When helpers come and go but the main line stays the same, the existing queue keeps being used, and requests in progress are not affected.

A device that can't hold the main model can still only guess: its `--weights` need only list the small model. The front takes it, puts only the small model on it and prints `holds the guesser only`; only a device that will load neither the main model nor the small model is refused.

Not done yet: guessing for ordinary (non-batch) requests; remembering conversations written with guessing.

Things to watch: the front doesn't measure how fast data moves between devices and assumes 1 Gb/s by default (`--link-gbps`); on one wireless network it measured 0.12. A sleeping laptop looks connected, and handing over to it takes a full 30 seconds to report back.

## Devices (connect out themselves, no port to open)

```bash
FJOTUR_SECRET=… uv run --group mlx python -m fjotur.serve --name laptop --join <front host>:47301 --weights mlx-community/Qwen2.5-1.5B-Instruct-4bit --memory-gib 8 --stay-warm 2
```

- `--name` has to match the name given in the front's `--device`.
- The name a device reports is taken as it is, and devices that come to the same meeting point can hand work to each other: whoever holds the secret is trusted. Don't give the secret to devices you don't trust.
- `--weights` are the weights this device is allowed to load, and can be given several times; the front can only tell it to load the ones listed here.
- `--memory-gib` is the limit on memory given to this system.
- `--stay-warm` keeps the chip from going idle during work (MLX engine; the cost is power).
- To use another engine: `--engine torch --device cpu|mps|cuda --dtype float32|float16|bfloat16`.
- `--engine transformers` (with the same `--device` and `--dtype`) has the transformers library compute a model's original weights, for setting them beside our own file of the model. It runs the whole model on one device, alone in its pool, one request at a time; nothing is timed beforehand, so the only speed shown is that of the answers it has written. It fetches nothing: the model's files have to be on the machine already (`hf download <model>`), and the transformers installed has to be 5.24 or later and know the family (it says so where it does not), and the weights pass through the machine's own memory on their way to a card. From the repository: `uv run --group torch --extra front python -m fjotur.serve …`.
- While the terminal is open it is serving, and closing it stops it. Both programs stop when standard input ends, printing `STOPPING: standard input has ended`; when running in the background, keep standard input open (for example by putting `tail -f /dev/null |` in front).

## Asking a question

```bash
curl -s http://127.0.0.1:47302/v1/chat/completions -H "Authorization: Bearer $FJOTUR_KEY" -H "Content-Type: application/json" -d '{"model": "mlx-community/Qwen2.5-1.5B-Instruct-4bit", "messages": [{"role": "user", "content": "Name the capital of France."}], "temperature": 0, "max_tokens": 32}'
```

The format is a subset of OpenAI-compatible chat completions; `"stream": true` answers word by word.

## What has been run and what hasn't

- **Run** (2026-11-26): front on the mini, two devices each connecting in (one process on the mini itself, one MacBook Pro through a reverse SSH tunnel), the model whole on the mini and the other as helper; the `curl` above got answers both all at once and streamed, and without the key it returned 401.
- **Run** (late night 2026-11-26): devices leaving and coming back. Front on the mini, one device on the mini and one on a MacBook Pro (each connected to the meeting point), 1.5B. With both able to hold it, the model went on the mini with the MacBook as helper; stopping the MacBook's device, a few seconds later it printed `LEFT laptop`, rearranged with no helper, and questions were still answered; when it came back it printed `CAME laptop` and the helper was added back; then stopping the mini's device, the model moved to the MacBook and questions were still answered. Another time the mini couldn't hold it (0.7 GiB): when the MacBook left it printed `CANNOT SERVE`, requests got a clear error message, and it recovered when the MacBook came back. "A device leaving partway through an answer", not tried then, was done later (see below).
- **Run** (2026-11-27): `--guesser`. 14B with 1.5B: about 35% to 40% faster with everything on the mini, about 19% faster cut between two machines, with the same text;
- **Run** (2026-11-27): `--anyone`. The front came up first, with no devices; the mini's device came and was taken; the MacBook joined partway through an answer, with the text unchanged; devices with a duplicate name or a reserved name were turned away; the MacBook's device, after restarting, was treated as a new device and measured again.
- **Run** (2026-11-27): stopping the writing device partway through an answer. The other machine wrote the rest, and at temperature 0 the text was exactly the same as if nothing had happened, with a pause of about 1.7 seconds;
- **Run** (2026-11-27): `--also`. 1.5B and 14B served at the same time; asked at the same time, the texts were the same as asking each alone; stopping the mini's device while both were half written, both were carried on and finished.
- **Run** (2026-11-27): `--check-share 1`. With both machines correct, all 16 answers agreed; with the writing device changing 1 in every 20 words, all 16 were marked as disagreeing.
- **Run** (2026-11-28): Windows with an NVIDIA graphics card. Front on the mini, a Windows 11 PC (RTX 4070 Ti 12 GB, the CUDA build of PyTorch 2.15) connected to the meeting point through an SSH tunnel, `--engine torch --device cuda --dtype bfloat16`, all 24 layers of 0.5B on it, and questions were all answered. Details in the "Windows and NVIDIA graphics cards" section below.
- **Run** (evening 2026-11-30): **the model cut between the mini and the PC**. 14B (whole-number model file 14.8 GB, about 13.8 GiB), front and meeting point on the mini (a separate test port,
  leaving the always-on pool alone), one processor device on the mini (limit 11 GiB), one graphics card device on the PC (limit 8 GiB; the card itself is 12 GB and couldn't hold 14B anyway), the PC connected to the meeting point through a reverse
  SSH tunnel. Placement cut it into "first 24 layers on the mini, last 24 layers on the PC's card", actually using 6.89 and 6.97 GiB; asked "capital of France" it answered Paris, and asked why the sky is
  blue it answered correctly. This only shows it can be done; speed was not measured (the mini was running the research project's training then). Two pitfalls: with device limits too tight, the front's measurement (which measures deep by default) blew past the device's limit first,
  so `--probe 4` has to be given; limits of 9 + 7 GiB add up to more than the model, but counting the memory the work needs it still didn't fit, and 11 + 8 did.
- **Run** (early morning 2026-12-07): with the whole-number engine, killing the unit that was writing partway through an answer, and another kind of device taking over (NVIDIA card, Arm, x86 swapping in for one another). Seven times with 4B and twice with Qwen4, the words read were identical piece by piece to undisturbed runs, sampling by seed included; 4B waited 2 to 11 seconds, and Qwen4 waited around a minute because it had to load layers on the spot. When no other machine could take it, the answer stopped halfway, and `interrupted` came after 60 seconds (`finish_reason` still `length`).
- **Not run**: handing over between the PC and a Mac when they use different engines (both sides have to pass the tolerance test). Connecting to the meeting point across machines without an SSH tunnel has been run since: over the tailnet on 2026-11-30 ([host.md](host.md)) and over the home network on 2026-12-03 ([home-network.md](home-network.md)). To do it by hand, the front has to listen on a non-local address, with `--meet-bind` and `--allow-non-loopback`.
- There are three ways to let other machines connect to the meeting point: (1) keep using a reverse SSH tunnel, with the meeting point listening only locally; (2) the meeting point listens directly on the local network address, so machines on the local network can connect (they still need the secret; macOS's firewall may ask once); (3) the joining machines install Tailscale, the meeting point listens only locally, and the platform side forwards that port to the tailnet (that step has to be opened by hand on the platform side by the maintainer). In the long run the third is recommended, with no port opened on the local network. Running it always-on has to be declared as a platform service.
- What to watch for on Windows (checked since; see the sections on Windows below): Python must be 3.13 or later (needed for encrypted connections); environment variables are set differently (in PowerShell it is `$env:FJOTUR_SECRET = "…"`); MLX can't be used, so it goes through the PyTorch engine, where the weights have to be an unquantized version, or through the whole-number engine, which also runs on Windows.

**Serving several at once (2026-12-01)**: when the front isn't given `--seats`, jobs by default share the main line's computing (several computed in one pass). When each device comes, the front asks it to measure itself: at once
1, 2, 4, 8… jobs, doubling until the total words per second grows by no more than 2%, or a job is refused for lack of memory, or 256 is reached; the measured curve is recorded, and when the whole main line is on
this machine, the number of seats is chosen by "each job keeps at least 65% of its speed alone" (if that doesn't fit, the next one down). Where it can't be measured (the whole model doesn't fit on this machine, the engine can't share a pass), it goes one at a time
as before, the line under `CAME` says why, and the device is still taken. From the first version on 2026-11-26 until then, the front never measured this curve, and the always-on pool always ran one job at a time.
Since 2026-12-09, when seats are read from a per-word budget (`--token-budget-ms`, default 50), the front hands the budget to the device along with it: from 4 jobs on, measuring stops at the first count where each job takes longer per word than the budget (that count is still recorded, showing where the budget ends), because from 4 jobs on, adding more doesn't make each one faster, and more jobs couldn't be given seats either. 1, 2 and 4 jobs are always measured, because a card writing one job alone goes through its own kernels and may be slower than 4 sharing a pass. Qwen4 on the PC's processor takes about 100 milliseconds per word alone; measuring up to 32 jobs used to take about 5 minutes, and now only 1, 2 and 4 jobs are measured. Devices of an older version don't know this budget and measure until it stops growing as before, with the same result, only taking longer. The measured curve is kept and not measured again; a curve the budget ended records that budget, and once `--token-budget-ms` is raised the front measures it once more, so seats are not held back by the old curve (since 2026-12-14).

## Whole-number engine devices (2026-11-28)

The device program has one more engine, which computes bit-identically on every processor:

    FJOTUR_SECRET=... python -m fjotur.serve --name mini --engine whole \
        --whole-models <folder of whole-number model files> --weights Qwen/Qwen2.5-0.5B-Instruct --join 127.0.0.1:<meeting point port>

- The model still goes by the original model's name; the file is `<folder>/Qwen--Qwen2.5-0.5B-Instruct.npz` (exported by `reference/integer_spec.py`).
- Only load model files you exported yourself or that Fjotur released.
- At temperature 0 it takes the word with the highest score; at temperature above 0 it samples by temperature and seed (for a request with no seed, the front gives it one and says which in the answer's `seed`), and the same seed samples the same words on every device. top_k, top_p and presence/frequency penalty are also applied when sampling (since 2026-12-06).
- Two devices with the same file are treated as interchangeable (they can spot-check each other, stand in for each other, and be cut on the same line); with floating point engine devices they are not.
- Run: one on the mini; one each on the mini and the MacBook, every answer spot-checked by the other (all 8 agreed).

A device with an NVIDIA graphics card adds `--device cuda`, and the graphics card computes the same whole numbers (no C compiler needed; PyTorch is needed):

    python -m fjotur.serve --name pc --engine whole --device cuda \
        --whole-models <folder> --weights Qwen/Qwen2.5-0.5B-Instruct --join 127.0.0.1:<meeting point port>

- It reports the same hash as devices computing on the processor and is treated as interchangeable: spot-checking each other, handing over, and being cut on the same line all work.
- The model file's sums take 8-bit values (exported by `reference/integer_spec.py --run N`); the earlier kind of file with 16-bit values is no longer computed by any kind of kernel. By default the weights are kept as they are (1 byte each: 0.5B about 0.6 GiB, 1.5B about 2.1 GiB), which is also the fastest way: the multiplications use the 8-bit multiplication in the graphics card vendor's library. `--card-weights both` and `floats` are only useful where that multiplication can't be called. The usage the engine reports counts only the weights; working needs another 1 to 3 GiB (for recording and replaying), so `--memory-gib` has to leave that headroom.
- Reading is fast (faster than the processor for long text), writing words is about the same as the processor (about 7 milliseconds per word for 0.5B, about 14 for 1.5B). The first time a model is opened, it first checks the fast steps one by one on the card (a few seconds), and doesn't open it if they differ.
- Run: the mini, the MacBook (processor) and the PC (graphics card) together, with a processor machine writing and another rereading, all 8 agreed; text written by the PC alone was the same as on the other machines; for 0.5B and 1.5B, essays up to 2000 words had the same hash on the card and on the processor. 1.5B was also run through the front (mini writing, PC rereading, 8 agreed). "The PC's graphics card writes, another device rereads" was later reached with the PC's own processor as the other device (last section).

## Windows and NVIDIA graphics cards (2026-11-28)

**How it connects**. The PC is wired to the same switch (both sides 2.5 Gb). The front and meeting point are on the mini, listening only locally; the mini connects to the PC with SSH and forwards a local port on the PC back to the mini's meeting point (`ssh -R`), and the device program on the PC uses `--join 127.0.0.1:<port>`. The PC's firewall only needs to let the mini through to port 22.

**Why SSH rather than connecting directly**. Python started by a background service on the mini can't reach the local network (macOS's local network privacy; system tools such as `ssh` and `scp` are not restricted), and this way encryption and authentication come along too. The measured cost:

| | Direct | Over SSH |
|---|---|---|
| Bulk data | 283 MiB per second (the line's limit) | 150 to 197 MiB per second |
| One round trip of 64 bytes | Can't be measured from Python on the mini | 0.25 to 0.30 milliseconds |
| One round trip of 600 KB | — | 4.6 to 4.8 milliseconds |

What crosses machines is a few KB per word and a few hundred KB when handing over, so SSH makes almost no difference; only moving whole weights would be slow, so the PC downloads them from the hub itself.

**Three problems that only show up on Windows** (all fixed):

- Text files were read without specifying an encoding: that machine's default is cp950, and reading a UTF-8 document failed.
- When cutting off a stuck device, the thread waiting for its answer wasn't woken. On Windows `shutdown` only notifies the other side, and the thread reading at this end waits for the other side to respond; only `close` wakes it at once. On a Mac both wake it (but on an encrypted connection, close right after shutdown was once measured not to wake it). So "how to wake it" is chosen per system, decided at load time.
- Sending a request on a connection the other side has already cut fails right away on Windows, while on a Mac it is usually only found when reading the answer. Both are turned into the transport layer's own error.

**Speed on the PC** (0.5B and 1.5B, bfloat16; nobody was using the graphics card at the time)

| | PC | MLX on the mini (for comparison) |
|---|---|---|
| Reading 300 words, 0.5B | 21 to 25 milliseconds | 55 milliseconds |
| Writing words, 0.5B | 193 to 198 words per second (previously 51 to 52) | About 2.8 milliseconds per word (4-bit weights) |
| Writing words, 1.5B | 89 to 94 words per second (previously 42 to 43) | — |
| Writing words through the whole system, 0.5B | About 5.8 milliseconds per word (previously about 25) | — |

**Why writing words used to be slow, and how it was changed**. Launching one small operation on the graphics card from Python takes 6 to 20 microseconds, and the engine launches about 1200 of them to write one word; the 13 to 20 milliseconds were almost all launch overhead, and the time was the same for all three number precisions. The fix is the one known in the literature: write the steps for "one position" with everything at a fixed size (each layer's remembered keys and values have a fixed room, and attention looks at the whole room, with a mask marking which positions count), record it once on the graphics card, and replay the whole thing afterwards. Devices without the graphics card replay path compute it as written, computing the same step.

- Every kind of chunk (the whole model, the first half, the second half) goes through this step for one position, so "cut in the middle, the numbers don't change" still holds.
- The size of the room attention looks at is decided only by "how much has been read" (a multiple of 256), so a job that was rewound, or handed over, computes exactly the same as one that wasn't rewound.
- It has to be re-recorded every 256 words. Memory is reclaimed once before recording, and reclaiming is paused during recording; with this added, that re-recording takes about 55 to 86 milliseconds, and 0.5B was measured writing 187 words per second (193 to 198 before this was added; measured only once).

**The numbers change**. This step and the "several positions at once" path compute the same thing mathematically, but add up in a different order, so the last few digits differ. Comparing new and old on the same PC:

| | float32 | bfloat16 |
|---|---|---|
| Score difference (fed the same words) | At most 0.0003 | Median 0.23 to 0.25, at most 0.5 to 1.1 |
| Writing 400 words freely | Exactly the same for both prompts | The same for the made-up prompt; for the real question, 0.5B diverges at the 6th word and 1.5B at the 125th |

The divergences all happen where the first and second scores tie in bfloat16 or differ by only one step. bfloat16 itself is off from float32 by a median of 0.55 and at most 1.0, and the new and old versions are equally far from float32. The decision on 2026-11-28 was to accept it: floating point engines never promised the same last digits across machines anyway; where every machine has to be exactly the same, that rests on the whole-number line, which was connected to the compute pool later the same day (the previous section, "Whole-number engine devices"), and the PC's graphics card can compute it too.

**Not done**

- Tolerance tests on the PC (they need the reference packages installed separately).
- 1.5B at 9.7 milliseconds per word, of which reading the 3 GB of weights once is estimated to take about 6 milliseconds (not measured).
- The whole-number C engine couldn't be used on the PC before; it was connected later (next section).

## The Windows processor computes whole numbers too; one machine as two devices (2026-11-28)

- On Windows, first install `ziglang` in that Python environment (it brings a C compiler; no administrator rights needed). The first start compiles once, and later starts use what was compiled.
- A processor device is simply one without `--device`:

      python -m fjotur.serve --name pc-cpu --engine whole --whole-models <folder> --threads 8,16 \
          --weights Qwen/Qwen2.5-0.5B-Instruct --join 127.0.0.1:<meeting point port>

- `--threads` is "how many for one position, how many for several positions"; without it they are 6 and 8 (set for the Mac mini, not necessarily right for other machines). With `--threads measured`, the device measures once itself the first time it gets the whole model, taking a few seconds; it measures the machine as it is at that moment, so if the machine is busy at startup it will measure too few. Details in [cores.md](cores.md), "A single word on x86".
- One machine can run a graphics card device and a processor device at the same time (with different names), and two with the same file are treated as interchangeable: rereading each other, handing over, and cutting the model between the two all work.
- Run: PC graphics card writing, PC processor rereading (8 agreed); the mini plus the PC's two devices (8 agreed); the model cut into 1 layer on the processor and 23 layers on the graphics card (same text).
- Writing speed is limited by memory (the PC's processor is more than twice as slow as its graphics card), so it suits being a second device or holding layers that don't fit on the card.

### Starting faster: lay out the model first (2026-11-30, optional)

A processor whole-number device lays the model out in memory every time it starts (about 15 seconds for 14B). It can be laid out once and written to a file, and later starts map it directly (about 3 seconds for 14B, with a memory peak more than 2 GiB lower):

    python -m fjotur.engines.whole.image <folder>/<model>.npz

- Run it once on each machine; the file is written beside the `.npz` (same name, `.img`), as large as the model in memory. Keep the `.npz`.
- After that start the device as usual, with no extra options. If the `.npz` was replaced, the layout changed after a program update, or the file is broken, the device says why and loads from the `.npz` as before; just run the command above again (on Windows, first stop the device using that file, or the command fails and says so).
- The `.img` is computed from the `.npz` and needs no backup.
- Details and measured numbers in [cores.md](cores.md), "Mapping the model file directly".

## Models larger than the graphics card (2026-11-28)

- When the model doesn't fit in the graphics card, run a graphics card device and a processor device on the same machine, and the front splits the layers between the two. The graphics card device's `--memory-gib` has to be smaller than the card's capacity (leaving room for recording, replaying and working memory; 7.5 has been run on a 12 GB card). On Windows the driver quietly puts what doesn't fit on the card into system memory, without reporting that it doesn't fit; so the card kernel asks the card itself how much it has left before putting each piece on, and refuses if it isn't enough. The allowance still has to be right for the front to know how to split.
- The front times each device on half the model; a device that can't load that is timed again 12 layers deep (since 2026-12-16; before, it was refused and `--probe 2` had to be given). `--probe` still sets the depth for every device.
- Whole-number files for large models are exported with `reference/integer_spec_large.py` (layer by layer, without reading the whole original model into memory).
- Run: Qwen2.5-14B (13.8 GiB) on the PC, 26 layers on the processor and 22 on the graphics card, about 3.5 words per second; with the mini added the front changed it to 26 layers on the mini and 22 on the PC's graphics card, with the PC's processor rereading to verify, about 7 words per second, and all answers agreed.

## Serving several requests at once (2026-11-29)

- Add `--seats N --share-passes` to the front: the main line serves N jobs at once, sharing a pass where the engine can. The whole-number engine can on both graphics cards and processors (the processor was added on 2026-11-30, with up to 16 jobs per pass), and every job gets exactly the same words as computed alone, so `--check-share` can still be turned on. When a floating point engine shares a pass, the scores differ slightly depending on who else is in the pass, so rereading checks rely on tolerance, not on being exactly the same. `--share-passes` has to be given together with `--seats`.
- Run: 0.5B, PC graphics card writing, PC processor rereading, `--seats 8`: 8 questions asked at once gave 312 words per second (114 asked one at a time), with the same answers, and all rereads agreed.
- When the graphics card computes several jobs at once, the size of a pass is one of a few recorded sizes (`card.TOGETHER`). Originally there were only 4 and 16: five to eight jobs ran filled up to 16 places, and a pass took as long as 16. On 2026-11-30 one more size, 8, was recorded (taking about 0.1 GiB more per model): looking at the engine alone, not through the front, 8 jobs at once went from 259 to 398 words per second for 1.5B (a pass from 30.9 → 20.1 milliseconds), and from 586 to 769 for 0.5B (13.6 → 10.4); 6 jobs benefit the same way, 12 and 16 are unchanged, and every job still writes the same words as alone. The `--seats 8` line above, through the front, was measured before this change and hasn't been measured again.
- Since 2026-12-01 a pass holds up to 256 jobs (seven sizes), a job's memory grows with how much it reads, and a job the card can't hold is refused with a message; numbers and limits in [cores.md](cores.md), "Graphics card: many jobs sharing a pass".
- Processor cores sharing a pass, measured through the front (1.5B, the Mac mini's processor as main line, the machine very busy at the time): 1 asked at a time, 88 words per second; 8 at once each computed separately, 92 in total; 8 at once sharing a pass, 317; 16 at once, 514. The answer texts were all the same. Details in [cores.md](cores.md), "Processor cores: several jobs sharing a pass".

## Phones: a device without Python (2026-11-29)

A phone has no Python, so the device side was written again separately: `phone/device/`, written in Swift, speaking according to [wire.md](wire.md), with the computing calling the same C as the whole-number engine's processor kernel (`engines/whole/forward.c`), and the model a file laid out in advance (`engines/whole/image.py`). The same source code is built into two things: a command-line program on the Mac (for comparison and testing), and the "Join" mode in the phone app (`phone/app/`). Both have been run: first on the Mac against the Python device and the real front, then on a phone.

| File | What it does |
|---|---|
| `Wire.swift` | Reading and writing frames and values; what is read in is checked before it is trusted |
| `Engine.swift` | The engine: which model chunks are loaded, what each job remembers, one pass, moving state (corresponds to `engines/whole/engine.py`) |
| `Device.swift` | The device: the assignment table, places, settlement, measuring its own speed (corresponds to `agent.py` and `measure.time_layers`) |
| `Answers.swift` | How each kind of request is answered, which kinds are refused |
| `Link.swift` | The connection: TLS with a pre-shared key (Apple's Network.framework, no library bundled), keeping three waiting connections at the meeting point, handing over between devices through the meeting point |
| `main.swift` | The command-line program on the Mac |

**The `numerics` it reports are the same as the Python whole-number device's.** The second string is a hash of "what is in the model's whole-number file" (`engines/whole/holds.py`, shared by the engine and the layout program); the laid-out file carries it in its header (so the file format went up to version 2, and old files are refused with the reason), and the phone reports it from there. So the front treats the phone as a device that "computes the same": it can stand in, be a helper, be checked by rereading, and have the model cut between it and other machines. That is also why it **must** be able to do these things, not just write words; all of the below has been checked.

What it can do: `table`, `assign` (including shared-pass rows: processor kernels compute one at a time anyway, with the same result), `size_of` (including holding only a few layers), `numerics`, `live`, `time_layers`, `generate` (including with `at`), `run` (reading words or reading hidden states, `rewind`, `last`, `at`, `with_scores`, `then`), `rewind`, `tokens_read`, `export_state`, `import_state`, `give_state`, `stop`, `drop`, `idle`, `cancel`, `settled_since`. What it can't: `time_concurrency` (returns `NotImplementedError`; the front asks for it when the phone comes, unless it was given `--seats`, and then gives the phone one job at a time), sampling in versions before 2026-12-01 (returns `NotOffered`; the current source samples words by temperature and seed, word for word the same as the Python whole-number device, but the app on the phone needs rebuilding in Xcode to have it), training (returns `AgentError`, with the same wording as the Python whole-number device).

**Checked on the Mac** (the Swift device run as an ordinary program, connected to the real meeting point)

- Comparison: the same series of requests sent to both the Python whole-number device and the Swift device, more than forty kinds of request (normal ones and ones that should be refused), and all the answers were the same: the words written, the bytes of the scores, the bytes of the remembered state, the kind and wording of refusals, the settlement records. On 0.5B both report the same `numerics`, and what `time_layers` returns for "how many bytes one layer remembers per word" (512) and "how many bytes one word's hidden state is" (3,584) is the same. This comparison was written as a test using the tests' small model (`tests/test_phone_device.py`, listed in the whole-number engine's layer of tests; skipped on machines without a Swift compiler).
- The model cut between two machines: first half in Python and second half in Swift, the reverse, and both halves in Swift (it hands to itself through the meeting point); the words chosen and the scores were all the same as the whole model computing.
- Moving state: a job half read by Python handed to Swift to carry on writing, and the reverse, wrote the same words as without moving; what the two sides remember was identical byte for byte.
- The asking side hanging up partway through writing: it stops, gives up its place, and remembers what was already written. Asking it `table` and `live` while it is writing gets an answer at once (the meeting point waits only 2 seconds).
- **The real front** (0.5B, three questions, temperature 0):
  - Only the Swift device: the answer texts were the same as with only the Python device.
  - Both together, every answer reread by the other (`--check-share 1`): the main line on the Python machine, the Swift one as helper, all three checks agreed.
  - Guessing ahead: main line 1.5B on the Python machine, the Swift one holding only 0.5B (the front itself arranged it as "guessing only": `phone holds the guesser only`). The answer texts with and without guessing were the same; it received 45 `generate` and 6 `stop`.
- What the front actually sent it (recorded on the device side over three runs): on arrival, `assign` (clearing), `time_layers`, `size_of` four times (vocabulary only, scores only, both together, all the layers only: each "a part of the model"), `numerics`, `table` twelve times; after that `table` and `live` every few seconds. While serving: serving alone is `generate`, `drop`, `idle`; as a helper being reread it is `run`, `drop`; as the guesser it is `generate`, `stop`, `idle`, `drop`.

**Checked on a phone** (2026-11-29; a phone with 6 cores and 3,684 MiB of memory, plugged in to charge, over Wi‑Fi; 0.5B)

For this test the meeting point was bound to this Mac's own local network address (`--meet-bind` plus `--allow-non-loopback`; the machine's owner agreed to open it for this once only), with a secret made only for this test, and it was closed after the test. First it was confirmed from another machine that the port could be reached, then the phone was let in. The record the phone wrote, as it was, is in `results/phone/joined-0.5B-three-roles.txt` (addresses removed).

- **Handshake and permissions**: Network.framework's pre-shared key handshake works on iOS. In the phone's record the first attempt (at 4.6 seconds) returned "Network is down", and it came at 7.7 seconds; the front printed `CAME phone (machine phone)`. The first failure is presumably the "local network" prompt not yet allowed; I couldn't see the phone's screen, so this wasn't confirmed.
- **As a helper, used for rereading** (main line on the Python whole-number device on the Mac, `--check-share 1`): all three answers were reread by the phone, and the front recorded `agree 3`. The three rereads on the phone took 794, 169 and 170 milliseconds.
- **Serving alone** (stopping the one on the Mac, the front rearranged onto the phone by itself): the answers to four questions were word for word the same as when only the Python device served. Measured from the asker's side (including the HTTP and Wi‑Fi round trips), 120-word answers took 2.3 and 2.8 seconds, 52 and 43 words per second; the phone's own record was 2,304 and 2,773 milliseconds to write 120 words. These are one-off numbers: the phone was cool, 6 threads, the app started with Run in Xcode (with the debugger attached), so they only tell "roughly how fast", not a measurement.
- **Guessing ahead** (another front: main line 1.5B on the Mac, the phone holding only 0.5B): while the front restarted, the phone's connection was refused and it kept trying by itself, rejoined when the front came back, and was arranged as the machine that only guesses. For three questions marked batch, the answers were word for word the same as without guessing (the words were written by the main line, so this shows guessing didn't change the answers). In this stretch the phone received 31 `generate`, 3 of which were stopped by the main line partway through. Whether guessing made the main line faster was not measured (this Mac had other work at the time).
- The device measuring itself (`time_layers`) took 1.08 seconds the first time on the phone, and 0.2 seconds after that.

Not done yet: how it behaves in the pool after running a long time (once hot); the app leaving the screen and coming back; the phone on mobile data (the current way only works within one local network). **From now on the phone comes in over the tailnet, and the meeting point is not opened to the local network** (decided by the machine's owner on 2026-11-30, replacing the previous day's approach of "normally listening only locally, opening to the local network only for that one time when a phone needs to join, with a one-time secret"). The front now runs always-on on this Mac ([host.md](host.md)), and the meeting point still listens only locally; other machines and phones all come in over the tailnet (the platform uses `tailscale serve` to open only the meeting point's port to the tailnet, not to the internet), so in the phone's `join.json`, `host` holds this Mac's name on the tailnet and `port` the meeting point's port. At the time all devices shared one secret. Since the joining flow was built, each machine has a credential of its own (section 2 of [wire.md](wire.md)), and a pool made by `fjotur pool create` doesn't take the shared secret; the phone app still only knows the shared secret, so it can't join such a pool yet. **This path hasn't been run on a phone yet**: everything measured above went over the local network; the handshake passing through tailnet forwarding, and the phone having to join the tailnet before it can connect, are not checked yet.

**How to run it**

On the Mac (the secret comes from an environment variable, with no default):

    cc -O3 -mcpu=native -c -o forward.o src/fjotur/engines/whole/forward.c
    swiftc -O -swift-version 5 -import-objc-header phone/device/Whole.h phone/device/*.swift forward.o -o device
    FJOTUR_SECRET=... ./device --join host:port --name name --weights model-name --image laid-out-file [--threads 2,6] [--memory-gb 3] [--machine machine-name]

On the phone: the model file goes in `Documents/model.img` as before (it has to be laid out again in the current format, which is version 15 now and changes with the program; version 9 on 2026-12-04 added one more field to the kernel's model record; before that, version 5 on 2026-11-30 added the mixture-of-experts fields, and from version 4 on the weights are laid out only once, making the file about half its earlier size: 0.5B 0.59 GiB, 1.5B 1.66 GiB; files of old versions are refused with the reason. The host on a computer lays it out again by itself when it finds the version differs, but the file on the phone was copied there by a person and nobody lays it out again for it: after the app is rebuilt with new code, lay out a copy on a computer with `python -m fjotur.engines.whole.image` and copy it in). Where the meeting point is and the secret are not in the app, nor in `Documents` (which holds the model and reports, and the whole folder gets cleared and replaced), but are copied over a cable into the app's `Library/fjotur/` (not included in the phone's backup): `join.json` (`host`, `port`, `name`, `weights`, optionally `threads`, `memory_gb`, `machine`) and `secret` (one line). Then press "Join", or start it with the launch argument `join`. While it has joined the screen stays on, and each step (where it is connecting to, whether it got there, the reason for a refusal, how long each request took and its result) is written to `Documents/joined.txt`, which can be read back over a cable. When it leaves the screen the system pauses it, and the front treats it as gone.

**Found while doing it**

- The device measuring itself (`time_layers`) always reads words numbered from 1000, so models with a vocabulary of fewer than 1016 words can't be measured (both Python and Swift refuse the same way). Only the tests' small model runs into this.
- [wire.md](wire.md) says `sampling` in `generate` may be left out, but the Python device required it at the time (the front always gives it, so nothing went wrong). This was found in the comparison; the Python side was changed to follow the document the same day.
- The "bytes per model chunk" the phone reports are worked out from each chunk's position in the laid-out file, and differ from the Python side's numbers by about one in a thousand (the scores chunk) to three in ten thousand (the whole model); the whole file is mapped into memory, and parts not used take no physical memory.
