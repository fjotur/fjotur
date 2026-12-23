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
- `guessing` (optional): the layer the model itself uses to guess the next few tokens, in its whole-number version, kept next to the whole-number model file (`<model file name>.guessing.npz`,
  where the whole-number engine looks for it). Written the same way as `whole`: path, size, sha256, optionally with `repo` and `revision` saying where it is downloaded from.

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
- The download location is the app's cache (macOS `~/Library/Caches/fjotur/models`, Windows `%LOCALAPPDATA%\fjotur\models`,
  Linux `XDG_CACHE_HOME`). `fjotur uninstall --purge` removes it, together with the settings and the program (it asks first); `fjotur leave --purge` deletes only the credential and the kept state, and leaves the models here.

## The guessing layer's file

When the model comes with a guessing layer, the host downloads this layer first, then the whole-number model file: this layer is read only when the model loads, so if it arrives first, the unit can use it on its first load.
Whether a unit can start serving the model depends only on the whole-number model file; if the guessing layer fails to download or has no source at all, the model is served anyway, just without drafts,
so in `status.json` it is recorded as `guessing` under the whole-number model file's entry, not counted as one of the model's roles, and the web page won't mark the model as failed because of it.
If the unit has already loaded before the guessing layer finishes downloading, it can use it only after the unit next reloads.

The guessing layer is not counted in the list's fingerprint: every token it guesses must be verified by the model itself before it is kept, so with or without this layer, and whichever copy is used, the text written is the same,
and a machine whose list pins one more guessing layer still matches a machine without it in the pool. But this layer is computed from one particular whole-number model file, and when mismatched the engine only warns and
doesn't load it, so when the list changes the whole-number model file, the guessing layer must be pinned again too. It is pinned with `python -m fjotur.models.pin` plus
`--guessing <file> [--guessing-path <file name in the repo> --guessing-repo <repo> --guessing-revision <commit>]`, which must be given together with `--whole`;
a `chat_format` written by hand in the list is kept when pinning again.

## Preferring devices that already have the files

A unit states only the models it has **already checked** (`--weights` lists only those). A model being downloaded doesn't appear to the front, so when the front places models,
it naturally uses only devices that have the files; once the download finishes, the host restarts that unit, the front sees it come back with the new model, and places it by today's rules.
The front doesn't need to estimate separately "how long the download will take". The cost: the unit restarts once for each model it finishes downloading, and the front briefly has one machine fewer and places again (later the unit could be made to state one more model without restarting).

**A new version of a model already here (from 2026-12-16).** When the app pins a new whole-number file (or guessing layer) for a model whose earlier file is here and was checked, the new one is downloaded beside it (`<name>.npz.next`) while units go on serving the earlier one. Once the new file has come and is checked, the host stops the units that read that model, puts the new file in the earlier one's place, and starts them again at once: the pool is out only while they reload and the front places them again, not for the whole download (before, a unit stopped offering the model as soon as the new version was pinned, and the pool was out for the whole download: about 22 minutes for 30 GB). The files must be swapped with the units stopped, because on Windows a file a process maps cannot be replaced. The disk needs room for both while the new one comes; without it, the download is refused as before and the earlier file is still served. A new version that came before the host stopped is put in place when it starts again.

## Which models the pool serves, and how each machine knows

The pool's owner decides which models the pool serves (the driver's settings `[front] model` and `also`; the web page's "Download" button changes these too).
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
