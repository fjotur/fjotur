[中文](CHANGELOG.zh-TW.md)

# Changelog

What changed in each version of Fjotur, for the people who use it. How versions are numbered and how a release is made
and signed is in [docs/releases.md](docs/releases.md).

The versions before going public (v1.0.0 to v1.4.0) were used only on the maintainer's own machines, so this starts from the first public version.

## Unreleased

- A model's layout over several machines, and whether to cut it at all, is weighed by one typical request, not by writing alone: a new prompt of half the context the pool is laid out for, read 512 tokens a pass, and an answer of 500 tokens; a short context weighs mostly writing, a long one reading. A long prompt is read by every machine of the line at once, piece after piece, so the machine with the most layers sets the time; placed for writing alone, the faster writer took as many layers as it had room for (on 2026-12-17, a Mac mini lending 18 GiB took 33 of Qwen4-35B-A3B's 40 layers and an RTX 4070 Ti 7, and read a 64K prompt in 385 s, the card mostly waiting). Each device now times reading too, 512 positions a pass; where a device was not timed so, or had no room to read so many at once, layouts are weighed by writing alone. (not yet checked on real machines)
- On a processor, Qwen4-35B-A3B reads a very long prompt a little faster: its attention finds the groups of positions it looks at without sorting every earlier group, so the time a token takes grows less with the length (a new prompt of 65,536 tokens on a Mac mini's processor: 419 seconds, 443 before); every result is the same. (checked on a real machine)
- On an Apple-silicon Mac's processor, Qwen4-35B-A3B reads prompts faster: the matrix unit takes its 3-bit weights 32 columns at a time where it took 16, and from fewer positions (a new prompt of 65,536 tokens on a Mac mini's processor: 391 seconds, 419 before); every result is the same. (checked on a real machine)
- A graphics card that turns a job away for lack of memory says the figures it weighed: what the job would remember, the room kept free for each of its passes and whether that was measured or reckoned, what is free, and of the card's memory what this process holds and what others use. Before, it said only that no memory was left. (checked by tests only)
- A graphics card that loads half the model to be timed and then has no memory left for the job that times it is timed 12 layers deep and taken into the pool, as a card that cannot load half the model already was. Before, the pool turned the whole card away ("COULD NOT TAKE ...: measure: the card has no memory of its own left for another job") unless it was started with `--probe 12`. (checked by tests only)
- A Mac serving a model with the MLX engine no longer takes more and more memory with every conversation: what MLX keeps to reuse is held to 1 GiB (it grew by 0.2 GiB a conversation on a 1.5B model, and one long run reached 32 GiB on a model of 8), and writing is as fast. (checked on a real machine)
- A model whose GGUF file keeps its large per-layer vocabulary table 5 bits a weight (Q5_0, as many community Q4_K_M files do) can be made into an integer file: the table stays as it lies in the GGUF file and is read a few rows at a time. Every machine serving such a file needs this version or later; an earlier one says the file was written by a later program. (checked by tests only)
- A command job stopped because its machine needed its memory back says when and the numbers the stop was decided on, in its attempt's `why` and in the host's log, and each attempt says the room there was for jobs as it started (`room_gib`). (checked by tests only)
- The front writes a line for each request asked of the pool, answered or turned away, into `requests/` beside the host's settings (time, model, which way it came in, how it ended, tokens; nothing of what was asked or answered), kept 92 days. (checked by tests only)
- The front can compute one of the models it serves in another precision on every device (`--compute-dtype WEIGHTS=float32`, or float16 or bfloat16), the same weights set against their own engine's precision. (checked on a real machine)
- On Linux, a machine's AMD graphics cards are listed in its inventory with their name and memory. They are not lent yet: that waits until the card's core has been checked on a real one. A processor's own graphics is not counted as a card.
- A batch waiting because its model does not fit names each unit that would have to lend more by its machine, the name its owner gave that machine, and what the unit is, so a screen can say "PC's graphics card" instead of `pc.card`.
- Qwen3.6-35B-A3B can be served whole: its whole-number file (21.96 GB, made from ggml-org's 4-bit GGUF) gives the same best token as the original at 1,280 of 1,332 positions where the last answers are written (96.1%), and the list gives it 8,192 positions. (checked on a real machine)
- Ornith-1.5-35B-A3B can be served whole: its whole-number file (22.38 GB, made from ornith-ai's 4-bit GGUF) gives the same best token as the original at 1,233 of 1,332 positions where the last answers are written (92.6%; the 4-bit file itself gives 91.7%), and the list gives it 8,192 positions. (checked on a real machine)
- Qwen4-35B-A3B also comes as a 4-bit file, listed as `Qwen/Qwen4-35B-A3B-4bit` beside the 3-bit one, which keeps its name: 38.16 GB, made from bartowski's 4-bit GGUF, it gives the original's best token at 92.5% of the positions where the last answers are written (the 3-bit file 89.5%), and on one Mac mini it needs 26 GiB lent where the 3-bit file needs 20. A unit must be of this version or later to read it.
- Gemma-4-31B can be served whole: its whole-number file (30.06 GiB, tables of turnings for 131,072 positions) is listed as `google/gemma-4-31B-it`, with 8,192 positions to a request, and gives the original's best token at 98.5% of the positions where the last answers are written. It is larger than one Mac mini lends alone, so it is to be served from a Mac mini and a graphics card together; that has not been checked on real machines yet.
- On the web page's Models screen, a downloaded model has a Run button that makes the pool serve it in place of the one it serves now. It is refused, with nothing changed, while the pool has work or the model does not fit; a model that cannot be loaded gives way to the one before.

## v1.9.0 (2026-12-17)

Only the minor version is raised: settings and APIs were added (a unit's `hours`; the batch contract, now 1.3: batches' own token, `GET /api/models`, what a waiting batch lacks, `thought_out`; `kept`, `kept_why`, `context_asked` and `context_back_at` in `pool.json`), nothing existing was removed or changed, and `interface` is still 1. The front now keeps answered conversations by default, with no `--keep`. Changes users see:

- A unit may be lent only in its hours (`hours = "08:00-24:00"` in its settings, by its machine's clock; nights only is `"22:00-07:00"`). Ten minutes before it closes, requests longer than the rest of the pool would hold are refused at once, saying from when they are served again; requests already running are finished first, 20 minutes at most. Outside its hours, its memory goes to command jobs. (checked on a real machine)
- A model whose machines cannot hold the length chosen is served for the longest that they do, instead of not at all, and goes back to the length chosen when they can. (checked on a real machine)
- On the web page, each model has a context-length menu (8K to 128K); each length says how many conversations it keeps at once, or how much memory is short. The API screen shows the length in use. A length that keeps none does not say it keeps 0. (checked on a real machine)
- A length beyond the positions the model's file can read says the most the file can read, instead of a memory shortfall. (checked on a real machine)
- A pool made to serve Qwen3.8-27B gives a request 8,192 positions (2,048 before), room for its thinking. (checked on a real machine)
- Qwen4-35B-A3B's file reads up to 131,072 positions (8,192 before), so its context-length menu reaches 128K. Up to 8,192 positions it computes exactly what the old file did; set against the original model in eight conversations, it chose the same token at 89.5% of the last answers' positions. (checked on a real machine)
- A request longer than its model is served for is refused at once in every API format, saying the most it is served for. (checked on a real machine)
- A request no machine has room for partway through says so in every API format and on the chat page, with how far it was read, and asks the user to start a new conversation. (checked by tests only)
- While a model is still loading, a stream begins at once and reports how far the loading has come; a model is let go after 15 idle minutes (5 before). (checked on a real machine)
- A job that never fits is said so within minutes instead of being read again for an hour. (checked on a real machine)
- Linux machines can join a pool: the host takes stock of the processor, memory, NVIDIA cards and NUMA nodes, and `fjotur install` keeps it running as the user's own systemd service, from boot even with nobody logged in. A server with no screen lends always. With PyTorch for CUDA 13, a card on Linux gets its byte products again. (checked on a real machine)
- On Linux, `fjotur install` also works for a user nobody has logged in as (reached by `su`, or a machine just booted): it lets the user linger, waits for their own systemd, and where the system allows neither, installs nothing and says the line an administrator runs. (checked on a real machine)
- A machine that cannot load half the model to be timed (a card lending less than a big model's half) is timed 12 layers deep instead of being turned away; `--probe` still sets the depth. (checked on a real machine)
- A model that reads a table by its tokens after its first layers (Qwen4) says, when only cards are lent, that its line must begin on a processor, instead of that it fits nowhere. (checked on a real machine)
- On the pool's driver, the owner's keyboard and mouse no longer step its units aside while no other machine of the pool could serve the model: a pool of one machine made on its own page answers its first question at once. Pausing, a full screen and the battery still do. (checked on a real machine)
- The host starts on Windows again: since the Linux desktop's input was watched, it stopped as it began, looking up a user id Windows does not have. (checked on a real machine)
- When a device is started again, the front no longer stops looking for good if it fails once to reach the meeting point (it went on answering, but no device came or went again, and requests waited forever). A round of looking that fails is written to the log with where it failed, and the next round runs. (checked on a real machine)
- A model pinned anew is downloaded beside the one already here, which is served meanwhile; once it has come, the units reading the model stop, the new file takes the earlier one's place, and they start again at once. The pool is out only for that moment, not for the whole download (about 22 minutes for 30 GB before). (checked on a real machine)
- A card's room is weighed for the length a request may fill: a model is no longer laid out on a card that holds its layers but could not make the passes a long prompt needs, which failed only when such a prompt was read. (checked on a real machine)
- A command job stopped because its machine needed the memory back waits 5, then 10, then 20 minutes before it starts again, and after the fourth stop it fails with `memory`, saying how much it held each time, instead of being started again every minute. (checked on a real machine)
- A pool keeps answered conversations by default, so the next turn does not read again what came before: as many as fit beside the model, up to 4, never at the cost of a layer or a seat; `pool.json` says how many (`kept`) and why not more (`kept_why`). Before, only a pool started with `--keep` did, and the host never passed it. The page's Models screen shows how many conversations are kept, and the context menu shows it for each length. (checked on a real machine)
- A device that joins while the model is not served, at the moment a request comes or ends, no longer stops the front for good (the request waited forever and no device was taken in again). (checked on a real machine)
- A machine that lends through MLX (the original floating-point model, on a Mac) serves Qwen3.5 models, and keeps calls to tools to their grammar as the whole-number engine does, so a call can be required of it (`tool_choice` `required`, or a named function). (checked on a real machine)
- On a Linux desktop the machine steps aside for its owner as on a Mac or a Windows PC: while the keyboard or mouse is in use (GNOME on Wayland and X11, KDE on X11), while something fills the screen (X11), and on battery. Where it cannot be told, it lends always, as before. (checked in a virtual machine)
- On an x86 processor, weights stored in blocks (GGUF kinds of 3 to 8 bits) are summed 1.5 to 1.9 times as fast when a call has 16 positions or more, and faster from 2, so a prompt is read faster there (the first 23 layers of the 35B model on an i7-12700K: 1.36 times as fast); every result is bit-identical. (checked on a real machine)
- On an NVIDIA card, weights stored in blocks are read once for up to 16 positions of a pass instead of once for each, so a prompt is read faster there (the first 20 layers of the 27B model on an RTX 4070 Ti: 4,064 tokens in 26 seconds, 45 before); every result is bit-identical. (checked on a real machine)
- On an NVIDIA card, a model whose layers differ in size (Gemma 4) is no longer turned away from a long text after it has written a few tokens while the card still has room, a pass over a long text holds no more of the card than a pass over 2,048 positions does, and a conversation keeps of the layers that look at their last 1,024 positions only those and 256 more, however long it is (a unit with such a model on a card says a kept conversation goes back 256 tokens, where it said any number). (checked on a real machine)
- A front that still answers but no longer looks at which devices are here is started again by its host within two minutes, as one that stopped answering is. (checked by tests only)
- On Windows, `fjotur uninstall --purge` also removes what was installed from a wheel rather than a release, the command with it, instead of leaving `fjotur.exe` behind. (checked on GitHub's Windows machine)
- A program on the pool's driver can hand in batches for several people with a token of its own (`secrets/batches-token.json`, new at every start), which opens only the batches and plans, under names it gives, and never deletes; `GET /api/models` lists the models the pool serves and whether each is loaded, without a token. Every answer about batches says the version of what a program may count on (`X-Fjotur-Batch-API`), the export too. (checked on a real machine)
- Each result of a batch says what computing it took (tokens read and written, seconds), and a batch's progress the sum. (checked on a real machine)
- A plan names the weights it runs: when a model's files change under the same name, a trial's results are no longer taken over for it. (checked on a real machine)
- Each batch's usage is what it computed itself, whichever answer stands for a piece in the end, so a batch that was partly done again keeps what its own tries took. (checked on a real machine)
- A batch waiting because its model does not fit says what would make it fit (how much more a unit would lend, or what a machine not yet in the pool would bring). (checked on a real machine)
- A finished piece with a field not found can be done again another way; done again as it was, it is refused, since the same instruction gives the same answer. Of a piece's answers, the one that found the most fields stands (the newer when they found as many), so doing a piece again never loses what was found, and each piece says which of its answers it shows. (checked on a real machine)
- A piece whose answer limit was spent on the model's thinking before it began to answer says so, and how much room to give (4,096 or more for a model that thinks), instead of only that it reached its limit; the page's batch screen says so too. (checked on a real machine)

## v1.8.0 (2026-12-15)

Only the minor version is raised: an option and an API were added (the front's `--context-of WEIGHTS=TOKENS`; the web page's `PUT /api/context`; `context` and `contexts` for each model in the pool's view), nothing existing was removed or changed, and `interface` is still 1. Changes users see:

- Qwen3.5-4B is in the catalog, and a new pool serves it by default when the machine making it lends 7 GiB or more; one that lends less still starts with Qwen2.5-1.5B. What counts is what the machine lends as the pool is made, not how much memory it has. `fjotur pool create` with no `--model` says which one it chose and why.
- Each model can be served for a context of its own: `PUT /api/context` sets it to one of 2K to 128K on the running pool, without restarting or loading anything again, and refuses one that would not fit. The pool's view says what each model is served for now and, for each of 8K to 128K, whether it would fit on the machines here.
- Fixes: on Windows `fjotur uninstall --purge` also removes the fjotur command and its Python a moment after it ends, and ends with 0; a newly made pool no longer fails its first questions while a unit reloads its model; on a machine that is not the driver, the API screen says which machine to open it on.

## v1.7.0 (2026-12-15)

Only the minor version is raised: commands, options and MCP tools were added (`fjotur jobs run`, `room`, `format`, `hash`, `status` with no key;
`fjotur run --canary`, `--effects external`, `--follow`; the tools `job_room`, `job_format`, `hash_path`; the web page's `/api/jobs`; `--busy-after`), nothing existing was removed or changed,
and `interface` is still 1. Changes users see:

- Command jobs: `fjotur jobs run` hands in this folder and a command directly, with no job file to write; `fjotur jobs status` with no key lists the jobs running and queued here; `fjotur jobs room` says how much memory command jobs may have here now, usually and at most.
- A job handed in again with `replaces` takes a queued one's place in line; a job past the memory it asked goes on with a warning and is the first stopped when the memory is needed; a job asked to stop is given time and finds its checkpoint folder when tried again.
- `fjotur run --canary` runs one item first and sizes the rest by what it used; `--follow` shows what the running jobs write as they write it. A folder input is unpacked once per machine and shared by its jobs.
- The web page is redrawn: a side rail of screens, the running model's layers end to end on the overview, a reply's speed shown as it is written, and dark as well as light. It says when a machine is running a command job, with what it uses and how many wait; it fits phones and folding phones; Chinese and Japanese text uses full-width punctuation.
- When the pool is too busy for a chat or coding-tool request to get a seat soon (`--busy-after`, 120 seconds by default), it answers busy with when to try again (`Retry-After`) instead of leaving it waiting; batch jobs still wait. Each streamed piece says how many tokens are written so far.
- A long prompt read beside other jobs is read in pieces, so it no longer holds the others up.
- Fixes: on Windows the page and the LLM entry each have their own port, and removing the service ends every process it started; a unit restarted on its machine takes its name back at once; a reply ends at every end token the model's files name; the API screen is drawn whole on a reload.
- Every published document is in English and Traditional Chinese.

## v1.6.0 (2026-12-13)

Only the minor version is raised: commands and options were added (`fjotur uninstall --purge`, `fjotur connect codex`, `/v1/responses`, the web page's pool creation
`/api/setup`), nothing existing was removed or changed, and `interface` is still 1. Changes users see:

- At the end the installer keeps Fjotur running and opens the local web page in the browser; on a machine with no pool yet, you can create a pool on the web page by picking a model and how much memory to keep for yourself. Other machines still join with `fjotur join`.
- `fjotur uninstall --purge` removes Fjotur entirely, listing each item and its size before asking.
- OpenAI's Responses format (`/v1/responses`) and `fjotur connect codex`; OpenCode also works with small context windows.
- Fixes: when creating a pool and the port is taken by another program, it explains; creating a pool while the host isn't running installs it; the state while stepping aside no longer looks like an error; the host no longer stops when taking stock fails or is incomplete; a rename shows up at once on every machine's page.

## v1.5.0 (the first public version, 2026-12-13)

The first public version follows v1.4.0 and raises only the minor version: the brunna service's interface didn't change (`interface` is still 1). Removing the old environment variable names,
settings folders and service names doesn't count as changing the interface either, because those were only for moving the maintainer's own three machines, and users of the public version never installed them.

What this version can do is written in the README's "Status"; when it was released, the tag's message (that is, the GitHub release notes) was written in English for users from that section,
with the time each of Windows and Mac takes from install to first answer attached (`docs/launch.md` has the measured times).
