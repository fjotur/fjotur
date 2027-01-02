[中文](models.zh-TW.md)

# Models managed by the app: downloading, pinning versions, resuming, checking hashes

Step 6 of app.md's "In how many steps". The goal is the personal edition's pass mark: a fresh Mac and Windows machine join the pool by following the instructions, pick a model name,
and answer a question, without moving files by hand and without converting whole-number model files by hand.

## The files each role needs

| Role | Files needed |
| --- | --- |
| Front (on the driver) | The original model's config and tokenizer files (`config.json`, `tokenizer*.json`, `vocab.json`, `merges.txt`…), no weights |
| Whole-number engine units (every machine today) | The whole-number model file (`<repo with / replaced by -->.npz`), not the original model |
| mlx and torch units (for measuring and comparison) | The original model's weights (still fetched by the engine itself from Hugging Face by name, with no pinned version; in the personal edition every machine uses the whole-number engine, so this is left alone for now) |

## Pinning versions: the list ships with the app

`src/fjotur/models/catalog.json` is the list: one entry per model, keyed by the name used everywhere today (the Hugging Face repo name,
for example `Qwen/Qwen2.5-1.5B-Instruct`), holding:

- `original`: the repo, `revision` (a commit, not a branch name), and each file's size and sha256;
- `whole`: the whole-number model file's size and sha256, and where it is downloaded from (see "Where the whole-number model files come from");
- `layers`, and the size of the whole-number model file: used by the web page to work out "which models the pool can hold together".
- `context` (optional): for pools newly created with this model (`fjotur pool create`), the most positions one request may take (prompt, thinking and answer together),
  written as the `context` at the top of the driver's settings file; when not written, the front's default of 2,048 is used, which a few turns fill and a coding tool cannot start with, so every entry has one. It is 8,192 (Qwen4's combination table was also measured at this length), except for Qwen2.5 14B and 32B, whose files have positions for 2,048 only and would not be laid out for more. A model the pool changes to later is given its own length the same way (`--context-of`).
  It is a setting of the pool, not of the model itself, so it isn't counted in the fingerprint; it is kept when pinning again.
- `coding` (optional): what was found of writing code with the model from a coding tool. `"no"`: it connects, and could not write code. `"recommended"`: the one to take for it, at most one in the list.
  Not written: not tried, or not enough to say. It is advice, so it isn't counted in the fingerprint; it is kept when pinning again.
- `slow_without_card` (optional): `true` for a model that writes slowly without an NVIDIA card that can hold all of it; the Models page says so beside it. It isn't counted in the fingerprint either, and it is kept when pinning again.
- `chat_format` (optional): how the model's conversations are written, where its text files' own template does not say (Qwen4: `"qwen4"`). Written by hand, and kept when pinning again.
- `retired` (optional): `{"instead": "<a model in this list>"}`. The model is no longer offered: a pool that serves it goes on (after an upgrade too, and on a machine that joins), while a new pool or a change of model is refused it and told the one to use.
  A model is retired this way and never taken out of the list, since a pool that serves a model the list no longer has would wait for its file for ever. It isn't counted in the fingerprint, and it is kept when pinning again. Qwen2.5 32B is retired, for Qwen3.8-27B.

At run time no machine resolves "the latest version": what the list says is the only version. The list is produced by `python -m fjotur.models.pin`
(which asks the Hugging Face API for the size and the LFS sha256; small files that aren't in LFS are downloaded once and hashed locally). Changing the version = changing the list and releasing a new version of the app.
Machines in the same pool must have the same app version (the protocol already enforces this), so the list is the same too; the pool still states the models it serves together with the hashes from the list,
and a machine that doesn't match says "this machine's app pins it differently from the pool's: upgrade the app here", never computing with the wrong file.

## Downloading

- **The source is an interface**: `Source.read(path, offset)` gives a stream of bytes. The first implementation is Hugging Face (`/resolve/<revision>/<path>`,
  resuming from where it broke off with HTTP Range); later "get it from a machine in the pool that already has this file" can be added. A file can have several sources, tried in order.
- **Resuming**: writes to `<file name>.partial`; on restart, it first reads the part already there once to compute the hash, then asks for the rest from the end.
- **Checking hashes**: only when the whole file's sha256 matches the list is it renamed to the real file (a rename within the same folder, so half a file never appears). When it doesn't match, the
  `.partial` is deleted and the next source is tried; when no source matches, it says so and doesn't try again until the host restarts (a 14 GB file isn't fetched over and over). Next to a checked file a marker is left (size and sha256), so the next start doesn't have to recompute several GB.
- **Disk**: before starting it checks whether the space left is enough (the amount still to download plus 2 GiB); if not, it says how much is missing and doesn't start.
- **Only public models are fetched**: no key is sent; models that need a login to download are not supported now, and it says so plainly.
- **Whose word a site's certificate is taken on**: the system's. On Windows (from 1.12) Windows itself checks it, so what Windows trusts, a company's or an antivirus program's own root certificate too, is trusted for downloads and `fjotur upgrade` as it is in other programs there. A model's files are checked against their sha256 besides, and an upgrade against its signature.
- The download location is the app's cache (macOS `~/Library/Caches/fjotur/models`, Windows `%LOCALAPPDATA%\fjotur\models`,
  Linux `XDG_CACHE_HOME`). `fjotur uninstall --purge` removes it, together with the settings and the program (it asks first); `fjotur leave --purge` deletes only the credential and the kept state, and leaves the models here.

## Preferring devices that already have the files

A unit states only the models it has **already checked** (`--weights` lists only those). A model being downloaded doesn't appear to the front, so when the front places models,
it naturally uses only devices that have the files; once the download finishes, the host restarts that unit, the front sees it come back with the new model, and places it by today's rules.
The front doesn't need to estimate separately "how long the download will take". The cost: the unit restarts once for each model it finishes downloading, and the front briefly has one machine fewer and places again (later the unit could be made to state one more model without restarting).

**A new version of a model already here (from 2026-12-16).** When the app pins a new whole-number file for a model whose earlier file is here and was checked, the new one is downloaded beside it (`<name>.npz.next`) while units go on serving the earlier one. Once the new file has come and is checked, the host stops the units that read that model, puts the new file in the earlier one's place, and starts them again at once: the pool is out only while they reload and the front places them again, not for the whole download (before, a unit stopped offering the model as soon as the new version was pinned, and the pool was out for the whole download: about 22 minutes for 30 GB). The files must be swapped with the units stopped, because on Windows a file a process maps cannot be replaced. The disk needs room for both while the new one comes; without it, the download is refused as before and the earlier file is still served. A new version that came before the host stopped is put in place when it starts again.

## Which models the pool serves, and how each machine knows

The pool's owner decides which models the pool serves (the driver's settings `[front] model` and `also`; "Run" on the web page's Models screen changes these too, and "Download" there does not).
When the front starts, it tells the meeting point these, together with the hashes from the list; each machine's host asks the meeting point, with its own certificate, "which models does the pool serve",
and downloads whatever the units it lends need.

## Where the whole-number model files come from

Converting needs the original model and a lot of memory (measured: 0.5B 21 seconds, at most 13 GB; 1.5B 85 seconds, 22 GB); a 16 GB Mac can't convert 1.5B,
so every user can't be asked to convert for themselves. Converting twice on the same machine gives the same hash; when the converter changes, the file changes too, so the file is pinned along with the list.

**Settled (2026-12-02)**: converted files are kept in the `fjotur` organization on Hugging Face, one repo per file
(`fjotur/<model>-integer`; a second file of the same model has a name of its own, with `-4bit` at the end for a 4-bit one), holding the whole-number model file, a description, and the original model's license file, and downloaded the same way as the original model.
The list's `whole` records `repo` and `revision` (a commit), and the file is still recognized by path, size and sha256; where it is downloaded from isn't counted in the list's fingerprint,
so adding a source to a file doesn't make machines that haven't updated stop matching the pool. Uploading uses the `fjotur` organization's token; downloading at run time needs no token.

To publish a new whole-number model file: `uv run --group torch python -m fjotur.models.upload <original model> --revision <commit> --whole <file> --measured <report> (--offered | --not-offered <text>)`
(with `HF_TOKEN_PATH` pointing to the token file). It first reads the license the original model declares at that commit, and doesn't upload if it isn't Apache 2.0 or MIT (Qwen2.5's 3B and 72B are neither); the card declares whichever of the two it is. The card says that Fjotur fetches the file itself only with `--offered`, for a model a released version has in its list; `--not-offered` gives what it says instead;
it then opens a private repo, puts the model card, the original model's LICENSE and the file in one commit, and finally checks the sha256 Hugging Face computed against the file's. The repo and commit it prints
are passed to `python -m fjotur.models.pin ... --whole-repo <repo> --whole-revision <commit>`. Making the repo public is a separate step. An original that declares its license on its model card but keeps no LICENSE file in its repository (Google's Gemma 4 declares Apache 2.0 this way, and some MIT models do the same) goes up with that license's own text instead (for MIT, with the copyright notice the original gives), given with `--license-text <file>`, and its card says so; without that file the upload stops.

How close a file is to the original model is said only of the file that was measured. `reference/integer_quality_positions.py` has the file and
the original read the same conversations and compares them at every position, and its report (`--out`) carries the sha256 of the file it read and says which weights the original read them with (the model's own files, or a GGUF file's). Uploading a file needs
`--measured <report>`, and the model card then gives the counts (at how many positions both gave the same most likely next token, and how far apart the two distributions were), and says which weights read the conversations as the original.
For a file uploaded before it was measured, `--card-only` writes the card again, with the report or with `--not-measured`; with `--not-measured` the card says the file hasn't been
measured, and says nothing about how close it is. Something known of a file that those conversations don't show (tokens the original treats specially and the file
doesn't, say, which none of them uses) goes on the card as a sentence, with `--known "<sentence>"`, once for each, on upload and with `--card-only`. Pinning takes the same
`--measured <report>` and keeps the counts under `whole.measured` in the list, and with them, where the report says it, which weights read the conversations as the original (`original`: the model's own files or a GGUF file's, and those files by name and size). A report whose sha256 isn't this file's is refused by both, pinning a different file drops the earlier
file's record, and the record isn't counted in the list's fingerprint (the file is the same file before and after it is measured). In the list, only the files of Qwen2.5 14B and 32B have no record yet.

If the whole-number file was converted not from the original model's own weights but from a file someone else quantized (GGUF), add `--made-of <that repo> --made-of-revision <commit> --made-of-file <file name>`:
the model card then states that file, its commit and the sha256 Hugging Face reports (asked of that repo, not written from the arguments), and explains which weights were taken as they are and which were converted by the reference implementation;
that repo's license must also be Apache 2.0 or MIT, and where it differs from the original's the card names both. In this case `--revision` is the commit holding the original model's config files and LICENSE. Qwen4-35B-A3B's 3-bit file was published this way (2026-12-07,
from bartowski/Qwen4-35B-A3B-GGUF's Q3_K_M).

Lengthening the position table needs no reconversion: the number of positions only affects the rotation tables (`cos`, `sin`); replacing these two tables in the original file with longer ones and leaving the other arrays as they are gives the same numbers, and only the file hash changes.
The 8,192-position files of 0.5B and 1.5B were made this way (2026-12-07; originally 2,048). The published files of 14B and 32B still have 2,048.

**Past 2,048 positions, 1.5B's whole-number version doesn't drift further from floating point** (2026-12-07 14:10, mini, load 1.1 to 1.7). This range had never been measured before the position table was lengthened, so it was measured:
the whole-number file and its floating point original model (32-bit floating point from Hugging Face, computed on the processor) each read the same two long texts of 8,000 tokens (one Chinese note, one piece of English code, each wrapped as a user message), in chunks of 512, compared position by position.

| Positions | Same top token | How many of floating point's top five are in whole-number's top five | Distance between distributions (mean / median, nats) |
|---|---|---|---|
| 0 to 1,023 | 92.3% (1,891 / 2,048) | 4.59 | 0.019 / 0.011 |
| 1,024 to 2,047 | 93.7% | 4.61 | 0.015 / 0.008 |
| 2,048 to 4,095 | 92.8% (3,801 / 4,096) | 4.63 | 0.014 / 0.009 |
| 4,096 to 6,143 | 93.3% | 4.64 | 0.012 / 0.008 |
| 6,144 to 7,999 | 94.8% (3,519 / 3,712) | 4.64 | 0.011 / 0.005 |

The first two rows are the range already being served, as the baseline. The last three are at the same level, with the distance even slightly smaller. Limits: only two texts; what was measured is "how alike the two compute when reading a given text", not how good the answers each writes are; the positions were all in user messages, not in the model's own answer; 0.5B was not measured.

Another way (not done yet): the machine in the pool with enough memory converts, and the others get it from that machine (which needs a "get it from the pool" source).

## Status

On each round the host writes the download status into `status.json`'s `models` (for each model, by role: `state` is `ready`, `downloading`, `waiting`,
`failed`, `staged` (a new version has come and waits to take the earlier one's place), or `unknown` (not in the list); `done_bytes`, `total_bytes`, `error`).
`disk_free_bytes` stands beside `models`, once for the whole machine.

## Speed, measured

Measured on 2026-12-28 with version 1.11.1 as the [install guide](install-guide.md) leaves it, started by the system, and
Qwen4-35B-A3B, the 3-bit file this release serves: one request at a time, a new text each time, thinking on, so a prompt
counts as read when the first thinking token appears. The first question after a start is not counted. Each cell gives the
time to read the new prompt, then the writing speed: the tokens written over the time it took to write them. Up to 6,186
tokens it is the median of three starts, for the longer prompts of two. The setups with the Mac mini were asked just
after the start and again after 15 minutes of work, and the slower reading and the slower writing are given, which may be
from different times; the longest prompt, and the one PC, were asked just after the start.

| Machines (layers each holds) | 846 tokens | 6,186 tokens | 24,436 tokens | 48,536 tokens | 96,236 tokens |
| --- | --- | --- | --- | --- | --- |
| A Mac mini (M4 Pro) lending 11 GiB to its processor, and an RTX 4070 Ti 12 GB in a Windows PC (21 + 19) | 6.6 s; 26 tokens/s | 33.5 s; 22/s | Does not fit | Does not fit | Does not fit |
| A Mac mini lending 18 GiB to its processor, and the RTX 4070 Ti (21 + 19 or 22 + 18) | | | 151 s; 21/s | | |
| One Windows PC: its processor, lending 16 GiB, and its RTX 4070 Ti (22 + 18 or 21 + 19; 23 + 17 and 24 + 16 for the two longest) | 9.1 s; 13/s | 56.2 s; 13/s | 230 s; 12/s | 499 s; 11/s | 1,111 s; 8.8/s |
| The Mac mini's processor alone, lending 30 GiB and keeping 8 GiB for its owner (40) | | | | | 1,159 s; 18/s |

Shorter prompts on the first setup: 466 tokens in 3.0 s, 1,516 in 8.2 s; on the one-PC setup, 5.1 s and 14.2 s.

Reading a long new prompt is the slow part. While the pool still remembers a conversation, its next turn reads only what
is new: on that PC, the first token of a second turn came after 1.1 s when it was remembered, and after 28 s when it was
read whole. The pool remembers
up to four conversations, as many as fit in memory beside the model, and **as installed that is often none**. The Models
page says how many, beside the context length. How to have it remember one, and what that costs, is in
[docs/host.md](host.md#remembering-conversations).

Only a small result passes between the machines for each token, never the weights. The one-PC setup is slower because
the layers that don't fit on the card run on the PC's processor, which is slower at this than the Mac's.

## How much to lend when a model is split

The table in the [README](../README.md#models) gives what to lend where one machine runs the model alone, estimated for 8,192
tokens with one conversation remembered, and for 2,048 tokens for Qwen2.5 14B and 32B.

Split over several machines, a model needs more than that: for Qwen4-35B-A3B plan for 24 GiB or more in all, 30 GiB or
more for the 4-bit one. At least one machine has to lend main memory, and each that does should lend 8 GiB or more
(estimates). Longer conversations, or more of them, take more; the Models screen says how much is short.

## Split across machines, measured

| Model | Split across machines |
| --- | --- |
| `Qwen/Qwen3.6-35B-A3B` | yes: served with 28 layers on a Mac mini's processor and 12 on an RTX 4070 Ti; whether that text is one machine's has not been checked |
| `Qwen/Qwen4-35B-A3B` | yes |
| `Qwen/Qwen4-35B-A3B-4bit` | served on one Mac mini lending 26 GiB; across two machines not measured yet |
| `ornith-ai/Ornith-1.5-35B-A3B` | yes: served with 35 layers on a Mac mini's processor and 5 on an RTX 4070 Ti; whether that text is one machine's has not been checked |
| `Qwen/Qwen3.8-27B` | yes: served with 45 layers on a Mac mini's processor and 19 on an RTX 4070 Ti; whether that text is one machine's has not been checked. Writes slowly without an NVIDIA card that can hold all of it |
| `Qwen/Qwen3.5-4B` | between two units on one machine (7 and 25 layers), with the same text; across two machines not checked yet |
| `Qwen/Qwen2.5-0.5B-Instruct` | yes |
| `Qwen/Qwen2.5-1.5B-Instruct` | yes |
| `Qwen/Qwen2.5-14B-Instruct` | yes |
| `Qwen/Qwen2.5-32B-Instruct` | not yet (one machine's processor) |

## Same text, measured

For the same model and the same request, these devices gave identical hashes of the scores, of the text written, of
its scores and of the saved state (— means not recorded):

| Model | Apple M4 Pro, processor | x86 processor (Windows) | NVIDIA RTX 4070 Ti | Apple GPU (Metal) |
| --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | not checked yet | not checked yet | not checked yet | — |
| Qwen4-35B-A3B | same | same | same (layers 2 to 39 on the card, in four parts; the rest on the x86 processor) | not supported yet |
| Ornith-1.5-35B-A3B | not checked yet | not checked yet | not checked yet | — |
| Qwen3.8-27B | not checked yet | not checked yet | not checked yet | — |
| Qwen3.5 4B | same | — | — | — |
| Qwen2.5 0.5B | same | same | same | same |
| Qwen2.5 1.5B | same | same | same | — |
| Qwen2.5 14B | same | same | same (24 layers on the card) | — |

How the whole-number model is defined, step by step, is in [reference/integer_spec.py](../reference/integer_spec.py);
every engine core is checked against it bit for bit. Qwen3.5 4B was also run on a rented NVIDIA T4: the card's scores
matched the definition bit for bit, and the text written through the front matched the M4 Pro processor's turn by turn.
Qwen3.8-27B has not been compared between devices yet: on the M4 Pro processor its scores after a short text matched
the definition bit for bit, and that is all that is recorded.

## Close to the original model

Fjotur turns a model's weights into integers once: 8-bit for Qwen2.5 and Qwen3.5 4B; Qwen3.8-27B keeps the bits of the community 4-bit file it is made from; for Qwen4-35B-A3B, so that it fits on home
machines, experts mostly at 3 bits (a few at 4 or 5), its large word table at 4 and the rest at 6 to 8. That makes a model close to the original, not the same. Against
the original model run in 32-bit floating point:

| Model | Multiple-choice answers right: original → whole-number | Same answer as the original |
| --- | --- | --- |
| Qwen2.5 0.5B | 235 → 227 of 600 | 551 of 600 |
| Qwen2.5 1.5B | 165 → 159 of 300 | 277 of 300 |

The questions are answered by their first letter, with no examples, so the numbers can't be compared with published
scores; with 300 questions, a difference under about 5 points is noise. Over eight conversations in the model's own
chat format, the next word the model scores highest is the original's at 94.3% of 1,624 positions for 0.5B and 93.5%
for 1.5B. Qwen3.5 4B, made from the original's own files and read the same way against those weights run in 64-bit
floating point, is the original's at 97.1% of 1,718 positions, and at 97.4% of the 1,332 positions in the answers; its multiple-choice questions have not
been asked yet. The 14B and 32B files are to be made again, and their numbers are left out until then.

Qwen3.8-27B, read the same way against its original weights, is the original's at 92.0% of 2,050 positions over
eight conversations, and at 95.6% of the 1,332 positions in the answers. The community 4-bit file it is made from,
computed in floating point, is itself at 93.7% and 96.1%; against that file, the whole-number model is the same at
98.7% of the answer positions. One known limit: 54 of its 248,320 tokens, and about 900 more slightly, are read
differently from the original (fragments of web-page boilerplate and of rare words, which ordinary prose and code
seldom contain), so a text that has one may be answered differently.

Qwen4-35B-A3B, read the same way against its original weights, is the original's at 86.7% of 1,802 positions over
eight conversations, and at 89.5% of the 1,316 positions in the answers. The community 3-bit file it is made
from, computed in floating point, is itself at 86.8% and 89.4%, so nearly all of that gap is the 3-bit file's; against
that file, the whole-number model is the same at 94.4% of the answer positions. Turning an
earlier community 4-bit file into whole numbers cost nothing that could be measured either: 222 of 300 questions right, and 218 for that file in floating point.

The list has a second file of the same model, Qwen4-35B-A3B-4bit (35.5 GiB in place of 28.3), made from another
community file. It is closer to the original, at 89.5% of the 1,802 positions and 92.5% of the 1,316 in the answers,
but these 350 show no difference between the two: 244 of the 300 questions right where the 3-bit file had 243, and
44 of the 50 checkable tasks where that one did 43. It takes some 6 GiB more: on one Mac mini 26 GiB lent for an 8K
context, where the 3-bit file needs 20. Long answers have not been
measured for any model.

Qwen3.6-35B-A3B, made from a community 4-bit file and read the same way against its original weights, is the original's at 95.9% of 1,718 positions over eight conversations, and at 96.1% of the 1,332 positions in the answers. Ornith-1.5-35B-A3B, made from its publisher's 4-bit file, is at 89.2% and 92.6%; that 4-bit file, computed in floating point, is itself at 88.7% and 91.7%, so its gap is the file's, not the whole numbers'. On both, the scores after a short text matched the definition bit for bit on the M4 Pro processor.

## Limits of these models

- **Models:** only the [models](../README.md#models) in the table, all from one family so far. Qwen4-35B-A3B: a 12 GB card
  can't hold all of it, so the card's column was checked a part at a time; on a Mac it runs on the processor, because
  the Mac GPU core doesn't compute its kinds of layer.
- **Long thinking:** Qwen4-35B-A3B thinks before it answers, and the prompt, the thinking and the answer share the
  context length the pool serves (8K to 128K, chosen on the page). Everyday questions fit in 8K; there, one hard
  counting problem used all of it thinking and gave no answer. The chat
  says when a reply hit that limit; turning Think off there leaves the positions to the answer.
- **"Same text on every device" holds between Fjotur's whole-number engines,** not for floating-point engines such
  as MLX or PyTorch, which a pool can also use.
- **Sampling:** temperature, seed, `top_k`, `top_p`, `presence_penalty` and `frequency_penalty`. A device running an
  older Fjotur than the first computer turns away a request that asks for the last four.

## Device catalog

The device catalog is to show which machines, pooled, run which model, and how fast. From the local page, *Make a device
catalog report* runs one standard test (about a minute, while the pool serves Qwen2.5 1.5B or 14B) and shows the report it would share: each device's kind,
model and memory, the system's major version, the speed and the hash of the answer; never machine names, addresses,
keys or anything you asked. In this release the report stays with you: you can copy it, and nothing sends it anywhere.
Sending opens once the catalog's terms say what is collected, who keeps it, what it is used for and how to have an
entry removed.
